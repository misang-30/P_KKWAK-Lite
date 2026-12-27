"""Immutable, cumulative-transition snapshots of complete GPU PPO updates."""
import json
import shutil
import tempfile
from pathlib import Path

import torch

SNAPSHOT_INTERVAL = 1_000_000


def crossed_milestones(before, after):
    """Return thresholds crossed by a completed update (never fake exact counts)."""
    if before < 0 or after < before:
        raise ValueError('Invalid cumulative transition range')
    return range((before // SNAPSHOT_INTERVAL + 1) * SNAPSHOT_INTERVAL,
                 after + 1, SNAPSHOT_INTERVAL)


def save_step_snapshots(output, payload, milestones):
    """Publish a complete directory atomically; never replace a published snapshot.

    The caller supplies the same checkpoint payload used for ordinary resume.
    Assumes one trainer per output directory, as does the ordinary checkpoint.
    """
    milestones = list(milestones)
    if not milestones:
        return []
    root = Path(output) / 'snapshots'
    root.mkdir(parents=True, exist_ok=True)
    created = []
    actual = int(payload['transitions'])
    for threshold in milestones:
        if threshold <= 0 or threshold % SNAPSHOT_INTERVAL or threshold > actual:
            raise ValueError('Invalid snapshot threshold')
        dest = root / f'step_{threshold:09d}'
        if dest.exists():
            if not all((dest / name).is_file() for name in ('checkpoint.pt', 'actor.pt', 'snapshot.json')):
                raise RuntimeError(f'Incomplete existing snapshot: {dest}; inspect before resuming')
            continue
        temp = Path(tempfile.mkdtemp(prefix='.pending_', dir=root))
        try:
            torch.save(payload, temp / 'checkpoint.pt')
            torch.save(payload['actor'], temp / 'actor.pt')
            meta = {'milestone_transitions': threshold, 'actual_transitions': actual,
                    'update': int(payload['update']), 'overshoot_transitions': actual - threshold,
                    'anchor_sha256': payload['anchor_sha256'],
                    'hardware_profile': payload['hardware_profile']}
            (temp / 'snapshot.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
            # Directory rename within the same filesystem publishes all 3 files together.
            # With the single-writer assumption the destination is still absent.
            temp.rename(dest)
            created.append(dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    return created
