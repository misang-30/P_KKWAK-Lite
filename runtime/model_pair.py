"""Verify the exact joint checkpoint pair before any inference or motion."""
from pathlib import Path
import hashlib
import json

def digest(path):
    with path.open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

def verify_pair(path):
    path=Path(path).resolve()
    actor=path/'actor.pt';observer=path/'observer.pt'
    meta=json.loads((path/'pair.json').read_text(encoding='utf-8'))
    if not isinstance(meta,dict) or meta.get('actor_sha256')!=digest(actor) or meta.get('observer_sha256')!=digest(observer):
        raise ValueError('Joint model pair hash mismatch; stop training and export a complete pair.')
    return actor,observer
