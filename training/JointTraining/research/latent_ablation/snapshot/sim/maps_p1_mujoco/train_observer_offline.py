"""Collect V6 teacher trajectories once, then fit the deployment Observer offline.
No physics-engine step or nominal joint-prior recomputation in fit epochs.
"""
import argparse
import errno
import tempfile
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'kkwak-observer-offline-v1'

def sha(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
        return h.hexdigest()

def _retryable_io(exc):
    # Windows readers, Defender and other file scanners can temporarily deny
    # replacement. Do not retry disk full, missing paths or invalid filenames.
    return (getattr(exc, 'winerror', None) in (5, 32, 33)
            or exc.errno in (errno.EACCES, errno.EPERM, errno.EBUSY))

def _retry_io(operation, attempts):
    for i in range(attempts):
        try:
            return operation()
        except OSError as exc:
            if not _retryable_io(exc) or i+1 == attempts:
                raise
            time.sleep(min(.05 * 2**i, .8))

def _atomic_write(path, writer, attempts=10):
    path = Path(path)
    # Unique same-directory temporary file; os.replace stays on one volume.
    # Close the fd before reopening it (required on Windows).
    fd, name = _retry_io(lambda: tempfile.mkstemp(prefix=path.name+'.',
                                                suffix='.tmp', dir=path.parent), attempts)
    tmp = Path(name)
    os.close(fd)
    try:
        _retry_io(lambda: writer(tmp), attempts)
        _retry_io(lambda: tmp.replace(path), attempts)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Never let a locked temporary file mask the original exception.
            pass

def atomic_json(path, value, attempts=10):
    payload = json.dumps(value, indent=2, allow_nan=False)
    _atomic_write(path, lambda tmp: tmp.write_text(payload, encoding='utf-8'), attempts)

def atomic_torch(path, value, attempts=10):
    _atomic_write(path, lambda tmp: torch.save(value, tmp), attempts)

def _warn_telemetry(path, exc):
    try:
        print(f'WARNING: telemetry write skipped: {path.name}: {exc}', file=sys.stderr, flush=True)
    except OSError:
        pass

def telemetry_json(path, value):
    # Dashboard is not a training dependency. Short retries, then skip.
    # Serialization errors (e.g. NaN) still surface as programming errors.
    try:
        atomic_json(path, value, attempts=3)
        return True
    except OSError as exc:
        _warn_telemetry(path, exc)
        return False

from kkwak_core.provenance import source_digest

def profile():
    return {name:source_digest(ROOT,name) for name in ('mg90s_v6.json','mg90s_v6.py','maps_p1_mujoco/hybrid_observer.py',
        'maps_p1_mujoco/camera_observer.py','maps_p1_mujoco/train_real_observer.py',
        'maps_p1_mujoco/training_link.py','maps_p1_mujoco/realism.py','maps_p1_mujoco/latent_control.py',
        'kkwak-controller/sim/model/kkwak.xml','runs/real_log_fit/empirical_timing.json')}

def setup_env():
    os.environ.update(KKWAK_SIM_PROFILE='real', KKWAK_MOTOR_MODEL='v6', KKWAK_STEP_DEG='0',
                      KKWAK_TIMING_PROFILE=str(ROOT/'runs/real_log_fit/empirical_timing.json'))

def shard_file(directory, i):
    return directory / f'shard_{i:05d}.pt'

def make_shard(actor_path, directory, i, first, count, steps, seed):
    from .latent_control import load_policy
    from .train_real_observer import collect
    from .hybrid_observer import joint_prior
    setup_env(); torch.set_num_threads(1); torch.manual_seed(seed)
    actor = load_policy(actor_path)
    actor.requires_grad_(False)
    data, episode = collect(actor, seed, count, steps, observer=None)
    seq,ext,state,pose = data
    with torch.no_grad():
        prior = torch.cat([joint_prior(x) for x in seq.split(2048)],0)
    d = dict(sequence=seq, extrapolation=ext, state=state, pose=pose, prior=prior,
             episode=torch.as_tensor(episode, dtype=torch.int64)+first)
    validate_shard(d, first, count)
    path = shard_file(directory, i); atomic_torch(path,d)
    return i, len(seq)

def validate_shard(d, first, count):
    n=len(d['episode'])
    if n<1 or d['episode'].shape!=(n,) or d['episode'].dtype!=torch.int64:
        raise ValueError('empty or invalid episode index')
    if int(d['episode'].min())<first or int(d['episode'].max())>=first+count:
        raise ValueError('episode index outside shard range')
    for key,shape in {'sequence':(12,15),'extrapolation':(3,), 'state':(38,), 'pose':(3,), 'prior':(16,)}.items():
        x=d[key]
        if x.shape!=(n,*shape) or x.dtype!=torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f'invalid {key} tensor')
    if not torch.allclose(d['sequence'][:,-1,7:],d['state'][:,25:33],atol=1e-5,rtol=0):
        raise ValueError('camera/action history is not aligned with teacher state')
    if not ((d['state'][:,33:37]>=0)&(d['state'][:,33:37]<=1)).all():
        raise ValueError('invalid contact label')
    return n

def sample(a):
    from .latent_control import load_policy
    import mujoco
    setup_env(); torch.set_num_threads(1)
    source=a.actor.resolve(); directory=a.dataset.resolve(); model=directory/'teacher_actor.pt'; manifest=directory/'manifest.json'
    load_policy(source)
    gpu=getattr(a,'stage','sample')=='sample-gpu'
    stride=getattr(a,'stride',1)
    if stride<1: raise ValueError('positive sample stride required')
    if gpu and a.workers!=1: raise ValueError('GPU sampler uses one process; --chunk sets parallel worlds')
    if a.episodes<16 or a.chunk<8 or a.chunk%8 or a.episodes%a.chunk or a.steps<1 or a.workers<1:
        raise ValueError('episodes >=16 and divisible by chunk (multiple of 8), positive steps and workers required')
    spec=dict(schema=VERSION,actor_sha256=sha(source),episodes=a.episodes,steps=a.steps,chunk=a.chunk,seed=a.seed,
              profiles=profile(),engine=mujoco.__version__,network_profile='no_network_v1',collection='oracle_teacher_with_command_noise')
    if gpu:
        import warp, mujoco_warp
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; run 1_SETUP_GPU.bat')
        spec.update(collection='warp_eager_oracle_teacher_causal_camera_v1',stride=stride,device=a.device,
                    warp=warp.__version__,mujoco_warp=getattr(mujoco_warp,'__version__','unknown'))
        for name in ('maps_p1_mujoco/gpu_observer_sampling.py','maps_p1_mujoco/warp_latent_routes.py','maps_p1_mujoco/route_tensor_ops.py'):
            spec['profiles'][name]=sha(ROOT/name)
    if directory.exists():
        if not a.resume or not manifest.is_file(): raise FileExistsError(f'{directory}: use --resume with identical settings, or a new dataset')
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        if meta['spec']!=spec or sha(model)!=spec['actor_sha256']: raise ValueError('dataset settings or teacher differ')
    else:
        directory.mkdir(parents=True); shutil.copy2(source,model)
        if sha(model)!=spec['actor_sha256']: raise ValueError('actor changed during copy; stop teacher first')
        meta=dict(spec=spec,status='sampling',shards={}); atomic_json(manifest,meta)
    tasks=[]
    for i,first in enumerate(range(0,a.episodes,a.chunk)):
        p=shard_file(directory,i)
        if p.exists():
            n=validate_shard(torch.load(p,weights_only=True,map_location='cpu',mmap=True),first,a.chunk)
            meta['shards'][str(i)]=n
        else:
            tasks.append((model,directory,i,first,a.chunk,a.steps,a.seed+i*10000))
    meta['status']='sampling'; atomic_json(manifest,meta)
    def done(result):
        i,n=result; meta['shards'][str(i)]=n; atomic_json(manifest,meta)
        print(f'COLLECT {len(meta["shards"])}/{a.episodes//a.chunk} shards; {sum(meta["shards"].values()):,} samples; shard {i}: {n:,}',flush=True)
    if gpu:
        from .gpu_observer_sampling import collect_gpu
        import gc
        for model,directory,i,first,count,steps,seed in tasks:
            d=collect_gpu(model,count,steps,seed,device=a.device,stride=stride)
            d['episode']+=first
            n=validate_shard(d,first,count)
            atomic_torch(shard_file(directory,i),d);done((i,n))
            del d; gc.collect(); torch.cuda.empty_cache()
    elif a.workers==1:
        for task in tasks: done(make_shard(*task))
    elif tasks:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(make_shard,*task) for task in tasks]
            for future in as_completed(futures): done(future.result())
    if len(meta['shards'])!=a.episodes//a.chunk: raise RuntimeError('incomplete dataset')
    meta['status']='complete'; meta['samples']=sum(meta['shards'].values()); atomic_json(manifest,meta)
    print(f'DATASET READY: {directory} | {meta["samples"]:,} samples',flush=True)

def open_dataset(directory):
    meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8')); spec=meta['spec']
    if meta['status']!='complete' or spec['schema']!=VERSION: raise ValueError('dataset not complete or incompatible')
    if sha(directory/'teacher_actor.pt')!=spec['actor_sha256']: raise ValueError('teacher hash mismatch')
    for name in ('maps_p1_mujoco/hybrid_observer.py','maps_p1_mujoco/camera_observer.py','mg90s_v6.json','mg90s_v6.py'):
        if source_digest(ROOT,name)!=spec['profiles'][name]: raise ValueError('cached prior/observer profile changed: '+name)
    shards=[]
    for i,first in enumerate(range(0,spec['episodes'],spec['chunk'])):
        d=torch.load(shard_file(directory,i),map_location='cpu',weights_only=True,mmap=True)
        n=validate_shard(d,first,spec['chunk'])
        if n!=meta['shards'][str(i)]: raise ValueError('shard count mismatch')
        val=d['episode']%5==0
        shards.append((d,torch.where(~val)[0],torch.where(val)[0]))
    if not shards or not sum(len(x[1]) for x in shards) or not sum(len(x[2]) for x in shards):
        raise ValueError('missing training or validation episodes')
    return meta,shards

def cached_forward(model, seq, ext, prior):
    # The same inference equations, except the deterministic prior was computed once.
    from .camera_observer import CameraObserver
    state,offset,contact=CameraObserver.forward(model,seq,ext)
    joints,lv=model.residual(prior,state,ext)
    return torch.cat((joints,state[:,16:]),-1),offset,contact,lv

def batch_loss(model,d,ids,device):
    seq,ext,state,pose,prior=[d[k][ids].to(device) for k in ('sequence','extrapolation','state','pose','prior')]
    pred,offset,logits,lv=cached_forward(model,seq,ext,prior)
    loss=F.smooth_l1_loss(pred,state)+F.smooth_l1_loss(offset,pose)+.15*F.binary_cross_entropy_with_logits(logits,state[:,33:37])
    loss=loss+.02*(torch.exp(-lv)*(pred[:,:16]-state[:,:16]).square()+lv).mean()
    return loss,pred,offset,state,pose

def validation(model,shards,device,batch,progress=None):
    model.eval(); n=0
    stats=torch.zeros(9,device=device,dtype=torch.float64)
    scale=torch.tensor([50]*4+[48]*4,device=device)
    with torch.no_grad():
        for d,_,valid in shards:
            for ids in valid.split(batch):
                if not len(ids): continue
                loss,pred,offset,target,pose=batch_loss(model,d,ids,device); m=len(ids);n+=m
                hit=pred[:,33:37]>.5; truth=target[:,33:37]>.5
                delta=offset-pose
                if progress: progress(n)
                stats+=torch.stack([loss*m,((pred[:,:8]-target[:,:8]).abs()*scale).sum(),
                    (pred[:,8:16]-target[:,8:16]).abs().sum()*10,(hit&truth).sum(),(hit&~truth).sum(),(~hit&truth).sum(),
                    delta[:,:2].abs().sum()*.1,torch.rad2deg(delta[:,2].abs()).sum(),(hit==truth).sum()]).double()
    a,q,v,tp,fp,fn,xy,yaw,acc=stats.cpu().tolist()
    return dict(loss=a/n,joint_mae_deg=q/(8*n),joint_velocity_mae_rad_s=v/(8*n),contact_f1=2*tp/max(1,2*tp+fp+fn),xy_mae_m=xy/(2*n),yaw_mae_deg=yaw/n,contact_accuracy=acc/(4*n))

FIT_CHECKPOINT_SCHEMA = 'kkwak-observer-adaptive-fit-v1'

def cpu_weights(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def atomic_log(path, rows, attempts=10):
    payload = ''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows)
    _atomic_write(path, lambda tmp: tmp.write_text(payload,encoding='utf-8'), attempts)

def telemetry_log(path, rows):
    # Full history is committed in latest checkpoint and retried next epoch.
    try:
        atomic_log(path, rows, attempts=3)
        return True
    except OSError as exc:
        _warn_telemetry(path, exc)
        return False

def fit(a):
    from .camera_observer import HybridCameraObserver,load_observer,HYBRID_SCHEMA
    from .observer_adaptive_schedule import AdaptiveSchedule
    import math
    setup_env(); torch.set_num_threads(1); torch.manual_seed(a.seed)
    if a.epochs<1: raise ValueError('positive epochs required')
    if getattr(a,'patience',0): print('NOTE: --patience is deprecated; early stopping is disabled.',flush=True)
    directory=a.dataset.resolve(); output=a.output.resolve(); log=output.with_suffix('.jsonl'); report=output.with_suffix('.json')
    latest=output.with_suffix('.latest.pt'); snapshots=output.with_suffix('.checkpoints')
    progress_path=output.with_suffix('.progress.json')
    resume=getattr(a,'resume',False)
    if output.suffix!='.pt': raise ValueError('output must end in .pt')
    if not resume and any(p.exists() for p in (output,log,report,latest,snapshots,progress_path)):
        raise FileExistsError('choose a fresh .pt output path or use fit --resume')
    if resume and not latest.is_file(): raise FileNotFoundError(f'no adaptive checkpoint: {latest}; use a fresh output with legacy best as --initial-observer')
    device=torch.device('cuda:0' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use GPU environment or --device cpu')
    meta,shards=open_dataset(directory)
    actor_sha=meta['spec']['actor_sha256']; manifest_sha=sha(directory/'manifest.json')
    train_n=sum(len(s[1]) for s in shards); valid_n=sum(len(s[2]) for s in shards)
    config=dict(batch_size=a.batch_size,lr=a.lr,min_batch_size=getattr(a,'min_batch_size',min(512,a.batch_size)),
                batch_factor=getattr(a,'batch_factor',.5),batch_patience=getattr(a,'batch_patience',5),
                lr_factor=getattr(a,'lr_factor',.5),lr_patience=getattr(a,'lr_patience',5),
                min_lr=getattr(a,'min_lr',1e-6),plateau_threshold=getattr(a,'plateau_threshold',1e-5),
                save_every=getattr(a,'save_every',10))
    completed=0; rows=[]; best=float('inf'); best_weights=None; best_metrics=None; best_epoch=None
    if resume:
        ck=torch.load(latest,weights_only=True,map_location='cpu')
        if ck.get('schema')!=FIT_CHECKPOINT_SCHEMA or ck['actor_sha256']!=actor_sha or ck['manifest_sha256']!=manifest_sha:
            raise ValueError('checkpoint schema, dataset manifest or teacher mismatch')
        completed=ck['epoch']; rows=ck['rows']
        if a.epochs<completed: raise ValueError('--epochs is the cumulative target, cannot be below saved epoch')
        config=ck['config']; model=HybridCameraObserver(ck['width']); model.load_state_dict(ck['model'])
        best=ck['best_loss']; best_weights=ck['best_model'];best_metrics=ck['best_metrics'];best_epoch=ck['best_epoch']
        print(f'RESUME epoch {completed}; saved optimizer and schedule override initial CLI settings',flush=True)
    else:
        model=HybridCameraObserver()
        if a.initial_observer:
            if not a.transfer_source_actor: raise ValueError('--transfer-source-actor required with --initial-observer')
            old=load_observer(a.initial_observer,a.transfer_source_actor); model=HybridCameraObserver(old.width)
            result=model.load_state_dict(old.state_dict(),strict=False)
            if result.unexpected_keys or any(not k.startswith('residual.') for k in result.missing_keys): raise ValueError('incompatible warm start')
    model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=config['lr']); schedule=AdaptiveSchedule(opt,config)
    if resume:
        opt.load_state_dict(ck['optimizer']); schedule.load_state_dict(ck['schedule']);torch.set_rng_state(ck['rng_cpu'])
        if device.type=='cuda' and ck['rng_cuda'] is not None: torch.cuda.set_rng_state(ck['rng_cuda'],device)
    output.parent.mkdir(parents=True,exist_ok=True); snapshots.mkdir(exist_ok=True)
    record=dict(schema=VERSION,actor_sha256=actor_sha,dataset=str(directory),train_samples=train_n,validation_samples=valid_n,
                device=str(device),status='running',best_epoch=best_epoch,best_metrics=best_metrics,synthetic_only=True,
                epochs=a.epochs,batch_size=schedule.batch,learning_rate=schedule.lr,patience=0,early_stopping=False,
                completed_epoch=completed,checkpoint_interval=config['save_every'],schedule=config,
                latest_checkpoint_epoch=completed if completed else None)
    def publish_best():
        atomic_torch(output,dict(schema=HYBRID_SCHEMA,actor_sha256=actor_sha,width=model.width,model=best_weights))
    def milestone(epoch): return snapshots/f'epoch_{epoch:06d}.pt'
    def ensure_milestone(checkpoint):
        epoch=checkpoint['epoch']; target=milestone(epoch)
        if epoch%config['save_every']==0 and not target.exists(): atomic_torch(target,checkpoint)
    # Repair published files from the committed epoch if interrupted during publication.
    if resume:
        ensure_milestone(ck);publish_best();telemetry_log(log,rows);del ck
    telemetry_json(report,record)
    print(f'OFFLINE FIT | {device} | train {train_n:,} validation {valid_n:,} | physics steps=0 | batch {schedule.batch} LR {schedule.lr:g} | early stopping OFF',flush=True)
    def heartbeat(epoch,phase,processed,limit,started,force=False,loss_sum=None):
        nonlocal last_heartbeat
        now=time.perf_counter()
        if not force and now-last_heartbeat<5:return
        last_heartbeat=now
        elapsed=max(.001,now-started)
        row=dict(epoch=epoch,epochs=a.epochs,phase=phase,processed=processed,total=limit,
                 samples_per_second=processed/elapsed,elapsed_seconds=elapsed,batch_size=schedule.batch,learning_rate=schedule.lr)
        if loss_sum is not None and processed:row['train_loss']=float(loss_sum.detach().cpu())/processed
        if device.type=='cuda':
            free,capacity=torch.cuda.mem_get_info(device);row.update(gpu_used_mib=(capacity-free)/1048576,gpu_total_mib=capacity/1048576)
        telemetry_json(progress_path,row)
    last_heartbeat=0.
    try:
        for epoch in range(completed+1,a.epochs+1):
            start=time.perf_counter(); model.train(); total=torch.zeros((),device=device);processed=0
            used_batch,used_lr=schedule.batch,schedule.lr
            heartbeat(epoch,'train',0,train_n,start,force=True)
            for ix in torch.randperm(len(shards)).tolist():
                d,train,_=shards[ix]
                for ids in train[torch.randperm(len(train))].split(used_batch):
                    if not len(ids): continue
                    opt.zero_grad(set_to_none=True); loss,*_=batch_loss(model,d,ids,device)
                    if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); total+=loss.detach()*len(ids)
                    processed+=len(ids);heartbeat(epoch,'train',processed,train_n,start,loss_sum=total)
            valid_start=time.perf_counter();heartbeat(epoch,'validation',0,valid_n,valid_start,force=True)
            metrics=validation(model,shards,device,used_batch,lambda n:heartbeat(epoch,'validation',n,valid_n,valid_start))
            heartbeat(epoch,'validation',valid_n,valid_n,valid_start,force=True)
            if not all(math.isfinite(v) for v in metrics.values()): raise FloatingPointError('nonfinite validation')
            improved=metrics['loss']<best
            if improved:
                best=metrics['loss'];best_epoch=epoch;best_metrics=metrics;best_weights=cpu_weights(model)
            event=schedule.step(metrics['loss'])
            row=dict(observer_epoch=epoch,train_loss=float(total.cpu())/train_n,**metrics,seconds=time.perf_counter()-start,
                     batch_size=used_batch,learning_rate=used_lr,next_batch_size=schedule.batch,next_learning_rate=schedule.lr,
                     schedule_event=event,best_epoch=best_epoch,checkpoint_saved=epoch%config['save_every']==0)
            rows.append(row)
            checkpoint=dict(schema=FIT_CHECKPOINT_SCHEMA,actor_sha256=actor_sha,manifest_sha256=manifest_sha,
                            epoch=epoch,width=model.width,model=cpu_weights(model),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                            config=config,rows=rows,best_loss=best,best_model=best_weights,best_metrics=best_metrics,best_epoch=best_epoch,
                            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
            # Commit only a fully trained AND validated epoch. A partial epoch is never published as resumable.
            try:
                atomic_torch(latest,checkpoint)
                ensure_milestone(checkpoint)
            except OSError as exc:
                raise RuntimeError(f'Critical checkpoint publication failed after retries. '
                                   f'Previous committed checkpoint (or just-committed epoch) remains at {latest}. '
                                   'Resolve storage access and use --resume.') from exc
            del checkpoint
            if improved:publish_best()
            telemetry_log(log,rows)
            record.update(best_epoch=best_epoch,best_metrics=best_metrics,completed_epoch=epoch,latest_checkpoint_epoch=epoch,
                          batch_size=schedule.batch,learning_rate=schedule.lr,last_schedule_event=event)
            telemetry_json(report,record)
            print(json.dumps(row,allow_nan=False),flush=True)
        record['status']='complete';telemetry_json(report,record)
    except BaseException:
        record['status']='interrupted_or_failed'
        # The original exception must survive even if reporting fails.
        try:
            telemetry_json(report,record)
        except Exception:
            pass
        raise
    print(f'BEST OBSERVER: {output} | epoch {record["best_epoch"]} | latest checkpoint: {latest}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    s=sub.add_parser('sample');s.add_argument('--actor',type=Path,required=True);s.add_argument('--dataset',type=Path,required=True)
    s.add_argument('--episodes',type=int,default=512);s.add_argument('--steps',type=int,default=600);s.add_argument('--chunk',type=int,default=32);s.add_argument('--workers',type=int,default=1);s.add_argument('--seed',type=int,default=82144);s.add_argument('--resume',action='store_true')
    g=sub.add_parser('sample-gpu');g.add_argument('--actor',type=Path,required=True);g.add_argument('--dataset',type=Path,required=True)
    g.add_argument('--episodes',type=int,default=4096);g.add_argument('--steps',type=int,default=600);g.add_argument('--chunk',type=int,default=1024);g.add_argument('--workers',type=int,default=1);g.add_argument('--seed',type=int,default=82144);g.add_argument('--resume',action='store_true');g.add_argument('--device',default='cuda:0');g.add_argument('--stride',type=int,default=1)
    f=sub.add_parser('fit');f.add_argument('--dataset',type=Path,required=True);f.add_argument('--output',type=Path,required=True);f.add_argument('--epochs',type=int,default=100);f.add_argument('--batch-size',type=int,default=1024);f.add_argument('--device',default='auto');f.add_argument('--seed',type=int,default=82145);f.add_argument('--lr',type=float,default=.0008);f.add_argument('--patience',type=int,default=0,help='deprecated; early stopping disabled');f.add_argument('--initial-observer',type=Path);f.add_argument('--transfer-source-actor',type=Path)
    f.add_argument('--resume',action='store_true',help='resume same output from last completed epoch')
    f.add_argument('--min-batch-size',type=int,default=512);f.add_argument('--batch-factor',type=float,default=.5);f.add_argument('--batch-patience',type=int,default=5)
    f.add_argument('--lr-factor',type=float,default=.5);f.add_argument('--lr-patience',type=int,default=5);f.add_argument('--min-lr',type=float,default=1e-6);f.add_argument('--plateau-threshold',type=float,default=1e-5);f.add_argument('--save-every',type=int,default=10)
    a=p.parse_args();(sample if a.stage in ('sample','sample-gpu') else fit)(a)

if __name__=='__main__': main()
