"""Multi-model GPU evaluation. Never writes to the training checkpoint or production tree."""
import hashlib,json,math,os,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from model import ResearchActor,DIMS
from engine import ROOT,PAIR,sha,params,LEGACY_ENGINE_SHA,DASHBOARD_ENGINE_SHA,WORLD6000_ENGINE_SHA
from kkwak_core.latent_control import load_policy
from kkwak_core.camera_observer import load_observer
from maps_p1_mujoco.gpu_validation import scenarios,load_layouts,center_summary,oom_error,DT
from telemetry import atomic,phase
from pooled_screen import batch
from research_plan import compatible_signature, PRE_SCHEDULER_ENGINE_SHA

PROTOCOL='pooled_ordered_path_metrics_v1'
LEGACY='legacy_single_suite_v1'
SUITES=('clean','faults')
STOP=ROOT/'runs/STOP_REQUESTED'
class Stopped(Exception):pass

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def prepared(cfg):
    result={}
    for name in SUITES:
        rows=scenarios(cfg['eval_trials_per_suite'],cfg['eval_seed'],name)
        layouts,poses=load_layouts(rows)
        result[name]=(rows,layouts,poses)
    return result

def random_bank(cfg):
    n=cfg['eval_trials_per_suite'];ticks=math.ceil(cfg['eval_seconds']/DT)
    rng=np.random.default_rng(cfg['eval_seed'])
    noise=np.column_stack((rng.uniform(.001,.005,(n,2)),np.deg2rad(rng.uniform(.5,3,n))))
    delay=rng.uniform(.025,.09,n)
    draws=np.random.default_rng(np.random.SeedSequence([cfg['eval_seed'],61027]))
    t=draws.standard_normal((2*n,ticks,4),dtype=np.float32);t[:,:,3]=draws.random((2*n,ticks),dtype=np.float32)
    return dict(noise=np.tile(noise,(2,1)).astype('f'),delay=np.tile(delay,2).astype('f'),reset=draws.random((2*n,6),dtype=np.float32),motors=draws.random((2*n,8,4),dtype=np.float32),ticks=t)

class Router:
    """Each live slot belongs to exactly one model; rebuild groups only on slot changes."""
    def __init__(self,rows,models,worlds,device):
        self.keys=[r['job'] for r in rows];self.models=models;self.slots=[None]*worlds;self.device=device;self.groups={};self.live_ids=torch.empty(0,dtype=torch.long,device=device)
    def rebuild(self):
        g=defaultdict(list)
        for i,k in enumerate(self.slots):
            if k is not None:g[k].append(i)
        self.groups={k:torch.tensor(ids,device=self.device,dtype=torch.long) for k,ids in g.items()}
        self.live_ids=torch.tensor([i for i,k in enumerate(self.slots) if k is not None],device=self.device,dtype=torch.long)
    def assign(self,ids,trial):
        for i,t in zip(ids.cpu().tolist(),trial.cpu().tolist()):self.slots[i]=self.keys[t]
        self.rebuild()
    def retire(self,ids):
        for i in ids.cpu().tolist():self.slots[i]=None
        self.rebuild()
    def __call__(self,h,t):
        out=h.new_zeros((len(h),8))
        for key,ids in self.groups.items():
            model=self.models[key]
            # Critic unnecessary for evaluation; actor result is identical.
            f,_=model.features(h[ids],t[ids]);out[ids]=model.controller(f)
        return out

def signature(cfg,v,m):
    return dict(config=cfg,variant=v,mode=m,actor_sha256=sha(PAIR/'actor.pt'),observer_sha256=sha(PAIR/'observer.pt'),research_code_sha256=sha(ROOT/'model.py')+sha(ROOT/'engine.py'),snapshot_manifest_sha256=sha(ROOT/'snapshot_manifest.json'))

def load_checkpoint(folder,cfg,v,m):
    cp=folder/'checkpoint.pt';sig=signature(cfg,v,m);d=torch.load(cp,map_location='cpu',weights_only=True)
    allowed=[sha(ROOT/'model.py')+s for s in (LEGACY_ENGINE_SHA,DASHBOARD_ENGINE_SHA,WORLD6000_ENGINE_SHA,PRE_SCHEDULER_ENGINE_SHA)]
    if not compatible_signature(d.get('signature'),sig,allowed) or d.get('schema')!='kkwak-research-only-v1' or d.get('steps')!=cfg['steps']:raise RuntimeError('Invalid/incomplete training checkpoint: '+str(folder))
    if not all(torch.isfinite(x).all().item() for x in d['model'].values() if x.is_floating_point()):raise RuntimeError('Nonfinite checkpoint '+str(folder))
    return d,sha(cp)

def validate_rows(rows,expected):
    by={r['id']:r for r in expected};seen=set()
    for r in rows:
        i=r['id']
        if i in seen or i not in by:raise RuntimeError('Duplicate/unknown evaluation trial')
        if any(r.get(k)!=v for k,v in by[i].items()):raise RuntimeError('Evaluation scenario mismatch: '+str(i))
        if r.get('status') not in ('time_limit','goal','fall','map_violation','outside_margin','goal_not_confirmed','replan_blocked','nonfinite') or 'ticks' not in r or 'fault_complete' not in r:raise RuntimeError('Invalid terminal row')
        seen.add(i)
    return seen

def cache_result(folder,name,expected,digest):
    p=folder/(name+'_evaluation.json')
    if not p.exists():return None
    d=read(p)
    if d.get('checkpoint_sha256')!=digest or d.get('trials')!=len(expected) or len(validate_rows(d['results'],expected))!=len(expected):raise RuntimeError('Cached evaluation invalid: '+str(p))
    d.setdefault('protocol',LEGACY)
    return d

def partial_result(folder,name,expected,digest,cfg):
    p=folder/(name+'_pool_partial.json')
    if not p.exists():return {}
    d=read(p)
    if d.get('checkpoint_sha256')!=digest or d.get('config')!=cfg or d.get('protocol')!=PROTOCOL:raise RuntimeError('Partial evaluation mismatch: '+str(p))
    validate_rows(d['results'],expected)
    return {r['id']:r for r in d['results']}

def execute_pool(cfg,suite,jobs,targets=None):
    targets=targets or {}
    if not jobs:raise ValueError('empty job list')
    if any(v not in DIMS or m not in ('frozen','joint') for v,m in jobs):raise ValueError('invalid job')
    base=ROOT/'runs'/suite; progress=base/'pool_progress.json'; capfile=base/'pool_capacity.json'
    prepared_data=prepared(cfg);teacher=load_policy(PAIR/'actor.pt').eval();models={};meta={};groups={};pending=[];layouts=[];poses=[];n=cfg['eval_trials_per_suite']
    for v,m in jobs:
        job=v+'_'+m;folder=base/job;job_cfg=dict(cfg,steps=targets.get(job,cfg['steps']));d,digest=load_checkpoint(folder,job_cfg,v,m);model=ResearchActor(v,teacher);model.load_state_dict(d['model']);model.eval().requires_grad_(False)
        meta[job]=dict(variant=v,mode=m,steps=job_cfg['steps'],seed=cfg['seed'],parameters=params(model),warm=d['warm'],frozen_observer=True,signature=d['signature']);models[job]=model
        for si,name in enumerate(SUITES):
            rows,ls,ps=prepared_data[name];cache=cache_result(folder,name,rows,digest)
            old=partial_result(folder,name,rows,digest,cfg) if cache is None else {r['id']:r for r in cache['results']}
            groups[job,name]=dict(folder=folder,cache=cache,rows=old,digest=digest)
            for i,r in enumerate(rows):
                if r['id'] in old:continue
                pending.append(dict(r,id=len(pending),trial_id=r['id'],random_id=si*n+i,job=job,suite=name));layouts.append(ls[i]);poses.append(ps[i])
    total=len(groups)*n;start=time.monotonic();initial=sum(len(g['rows']) for g in groups.values());last_perf={};pool_key=hashlib.sha256(json.dumps([cfg,jobs,[g['digest'] for g in groups.values()]],sort_keys=True).encode()).hexdigest()
    def publish(tick=0,active=0,worlds=0,state='evaluation'):
        completed=sum(len(g['rows']) for g in groups.values());atomic(progress,dict(protocol=PROTOCOL,state=state,total=total,completed=completed,active=active,worlds=worlds,tick=tick,reused=initial,new_completed=completed-initial,elapsed_s=time.monotonic()-start,timestamp=time.time(),jobs={j:{s:len(groups[j,s]['rows']) for s in SUITES} for j in meta}))
        for j in meta:
            k=sum(len(groups[j,s]['rows']) for s in SUITES);phase(base/j,'evaluation' if k<2*n else 'evaluated',suite='pooled',completed=k,total=2*n,worlds=worlds)
    def commit(new,tick,active,worlds):
        touched=set()
        for raw in new:
            r=dict(raw);key=(r.pop('job'),r.pop('suite'));r['id']=r.pop('trial_id');r.pop('random_id');g=groups[key]
            if r['id'] in g['rows']:raise RuntimeError('duplicate pool result')
            g['rows'][r['id']]=r;touched.add(key)
        for key in touched:
            g=groups[key];atomic(g['folder']/(key[1]+'_pool_partial.json'),dict(protocol=PROTOCOL,config=cfg,checkpoint_sha256=g['digest'],results=sorted(g['rows'].values(),key=lambda r:r['id'])))
        publish(tick,active,worlds)
        if STOP.exists():raise Stopped()
    publish()
    if STOP.exists():return 'stopped'
    if pending:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no evaluation run')
        import warp as wp
        torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_stream(torch.cuda.Stream(device=device));wp.config.kernel_cache_dir=str(ROOT/'cache/warp');wp.init()
        cap=min(cfg['worlds'],len(pending));prior=read(capfile) if capfile.exists() else {}
        if prior.get('key')==pool_key:cap=min(cap,int(prior['cap']))
        needed={r['job'] for r in pending};models={j:models[j].to(device) for j in needed};observer=load_observer(PAIR/'observer.pt',PAIR/'actor.pt',device=device).eval().requires_grad_(False)
        router=Router(pending,models,cap,device)
        print(f'Pooled evaluation: {len(pending)} remaining / {total} trials, {len(needed)} actors, {cap} worlds, {initial} cached.',flush=True)
        try:
            rows,last_perf=batch(pending,layouts,np.asarray(poses,np.float32),router,observer,device,cfg['eval_seconds'],cfg['eval_seed'],cfg['physics_backend'],random_bank(cfg),worlds=cap,checkpoint=commit)
        except Stopped:return 'stopped'
        except Exception as exc:
            if not oom_error(exc) or cap<=1:raise
            atomic(capfile,dict(key=pool_key,cap=max(1,cap//2)));print('Evaluation OOM; restart in fresh CUDA process with smaller pool.',flush=True);return 'more'
        atomic(base/'pool_performance.json',dict(protocol=PROTOCOL,**last_perf))
    # Commit per-model suite summaries and final comparison, all on CPU.
    for job,info in meta.items():
        folder=base/job;evals={}
        for name in SUITES:
            g=groups[job,name];rs=sorted(g['rows'].values(),key=lambda r:r['id']);expected=prepared_data[name][0]
            if len(validate_rows(rs,expected))!=n:raise RuntimeError('Incomplete pool result: '+job+'/'+name)
            result=g['cache'] or dict(scope='R2.8 GPU virtual screening; no actual UDP or camera pixels',protocol=PROTOCOL,trials=n,outcomes=dict(Counter(r['status'] for r in rs)),center=center_summary(rs,n,True),performance={'scope':'shared pooled evaluation; see pool_performance.json'},results=rs,checkpoint_sha256=g['digest'])
            if g['cache'] is None:
                total_samples=sum(r['path_samples'] for r in rs);hist=np.sum([r['path_hist_mm'] for r in rs],axis=0)
                result['ordered_path_metrics']={'samples':total_samples,'mae_mm':sum(r['path_sum_mm'] for r in rs)/max(total_samples,1),'rmse_mm':math.sqrt(sum(r['path_sum_sq_mm2'] for r in rs)/max(total_samples,1)),'p95_mm_approx':int(np.searchsorted(np.cumsum(hist),max(1,math.ceil(.95*total_samples)))) if total_samples else None,'max_mm':max(r['path_max_mm'] for r in rs),'over35_pct':100*sum(r['path_over35_count'] for r in rs)/max(total_samples,1)}
                atomic(folder/(name+'_evaluation.json'),result)
            evals[name]=result
        atomic(folder/'evaluation.json',dict(info,suites=evals));atomic(folder/'progress.json',dict(complete=True,steps=info['steps'],variant=info['variant'],mode=info['mode']));phase(folder,'complete',steps=info['steps'])
    publish(state='complete');capfile.unlink(missing_ok=True)
    # Restore final phase after publishing the pool summary.
    for job in meta:phase(base/job,'complete',steps=meta[job]['steps'])
    return 'complete'
