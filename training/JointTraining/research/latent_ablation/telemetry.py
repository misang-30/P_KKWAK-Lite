"""Read-only model/plant sampling; no training RNG or parameter mutation."""
import json, time, os
from pathlib import Path


def atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    # Windows file scanners/readers can temporarily hold the destination open.
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 2: raise
            time.sleep(.025)


def phase(out, name, **extra):
    try: atomic(out/'phase.json', {'phase':name,'timestamp':time.time(),**extra})
    except (OSError, ValueError) as exc: print('Dashboard phase unavailable:',exc,flush=True)


def sample(out, model, collector, steps):
    import numpy as np
    import torch
    e=collector.e
    h,t,pose,valid=collector.cached
    def arr(x):
        a=x.detach().cpu().numpy()
        return np.where(np.isfinite(a),a,0).tolist()
    with torch.no_grad():
        truth=torch.cat((e.position[:1],e.yaw[:1,None]),dim=1)
        length=int(e.length[0].item());layout=int(e.layout_id[0].item());age=int(e.elapsed[0].item())
        trace=arr(torch.stack(collector.preview_trace)) if collector.preview_trace else []
        # Each trace point belongs to the same world slot; filter resets, even if layout repeats.
        trace.append([layout,age,*arr(truth[0])]); segment=[];last=-1
        for p in trace:
            if int(p[0])!=layout or p[1]>age:segment=[];last=-1;continue
            if p[1]<=last:segment=[]
            segment.append(p[2:4]);last=p[1]
        data={'timestamp':time.time(),'steps':steps,'variant':model.variant,'world_slot':0,'layout_id':layout,'episode_tick':age,'grid':arr(e.grid[0]),'route':arr(e.route[0,:length]),'waypoint_index':int(e.index[0].item()),'truth_pose':arr(truth[0]),'estimated_pose':arr(pose[0]) if bool(valid[0]) else None,'valid':bool(valid[0]),'trace':segment,'motor_applied_normalized':arr(e.previous[0]),'joint_angle_deg':arr(e.qpos[0,e.joint_qpos].rad2deg()),'latent':None,'attention':None}
        if model.variant in 'ACDE':
            # Bounded deterministic sample of active camera-valid worlds; no random sampling.
            ids=valid.nonzero().flatten()[:128]
            if len(ids):
                _,mu,lv,w,sw,support=model.rep.encode(h[ids],t[ids]);a=mu[:,-1].detach().cpu().numpy();sigma=(.5*lv[:,-1]).exp().detach().cpu().numpy()
                if np.isfinite(a).all() and np.isfinite(sigma).all():
                    center=a.mean(0);centered=a-center;_,s,vh=np.linalg.svd(centered,full_matrices=True);basis=vh[:2].T
                    projected=centered@basis;spread=np.sqrt(sigma**2@(basis**2));den=float((s*s).sum())
                    data['latent']={'points':projected.tolist(),'spread':spread.tolist(),'explained_pct':float(100*(s[:2]**2).sum()/den) if den>0 else None,'n':len(a),'basis':'PCA refitted per snapshot; projected marginal standard deviations, not calibrated uncertainty'}
                # Attention for sampled world 0 only, if camera valid; no fabricated weights.
                if bool(valid[0]):
                    data['attention']={'temporal':arr(w[0]),'scene':arr(sw[0]),'valid_tokens':arr(t[0,:,-1]),'support':float(support[0].item()),'context_fraction':float(model.context_fraction)}
        atomic(out/'telemetry.json',data)
