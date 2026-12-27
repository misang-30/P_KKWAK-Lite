"""Research-only per-job budget and archive helpers. No production imports."""
import json, os, shutil, tempfile, time
from pathlib import Path
JOBS=[v+'_'+m for v in 'ABCDEFG' for m in ('frozen','joint')]
MAX_STEPS=1_000_000_000
PRE_SCHEDULER_ENGINE_SHA='109cc3ba8c56e4246c506814a3becaab820a52f0c09edde8425b09c1f53d2860'

def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf-8'))
    except (OSError,ValueError):return default

def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        for i in range(10):
            try:os.replace(tmp,p);break
            except PermissionError:
                if i==9:raise
                time.sleep(.05)
    finally:Path(tmp).unlink(missing_ok=True)

def normalize(value,default_steps):
    if not isinstance(value,dict) or set(value)!=set(JOBS):raise ValueError('Expected all 14 model settings')
    out={}
    for job in JOBS:
        x=value[job]
        if not isinstance(x,dict) or set(x)!={'enabled','target'} or type(x['enabled']) is not bool or type(x['target']) is not int or not 1<=x['target']<=MAX_STEPS:raise ValueError('Invalid model budget: '+job)
        out[job]={'enabled':x['enabled'],'target':x['target']}
    return out

def plan(base,default_steps):
    p=base/'research_plan.json'
    if not p.exists():return {j:{'enabled':True,'target':default_steps} for j in JOBS}
    return normalize(json.loads(p.read_text(encoding='utf-8')),default_steps)

def compatible_signature(actual,expected,allowed_engine_codes=()):
    """Only the training transition budget may change, not any physics/seed/model setting."""
    if not isinstance(actual,dict) or not isinstance(actual.get('config'),dict):return False
    a=dict(actual);e=dict(expected);ac=dict(a['config']);ec=dict(e['config'])
    prior=ac.pop('steps',None);ec.pop('steps',None)
    if type(prior) is not int or not 1<=prior<=MAX_STEPS:return False
    a['config']=ac;e['config']=ec
    if a.get('research_code_sha256') in allowed_engine_codes:a['research_code_sha256']=e['research_code_sha256']
    return a==e

def effective_target(requested,saved):
    return max(int(requested),int(saved))

def checkpoint_steps(folder):
    """Read actual checkpoint (not potentially stale telemetry). Called by coordinator only."""
    cp=folder/'checkpoint.pt'
    if not cp.exists():
        p=read(folder/'checkpoint_progress.json',{}) or {};q=read(folder/'progress.json',{}) or {}
        if max(int(p.get('steps',0)),int(q.get('steps',0)))>0 or (folder/'evaluation.json').exists():raise RuntimeError('Missing checkpoint: '+str(folder))
        return 0
    import torch
    d=torch.load(cp,map_location='cpu',weights_only=True)
    n=d.get('steps')
    if d.get('schema')!='kkwak-research-only-v1' or type(n) is not int or not 0<=n<=MAX_STEPS:raise RuntimeError('Invalid checkpoint: '+str(cp))
    return n

def archive_evaluation(folder,saved,target):
    """When extending an evaluated job, preserve old evaluated checkpoint and caches before invalidating active evaluation."""
    if target<=saved:return None
    names=['evaluation.json','clean_evaluation.json','faults_evaluation.json','clean_pool_partial.json','faults_pool_partial.json']
    present=[folder/n for n in names if (folder/n).exists()]
    if not present:return None
    cp=folder/'checkpoint.pt'
    if not cp.exists():raise RuntimeError('Cannot archive evaluation without its checkpoint')
    root=folder/'archives';root.mkdir(exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix=f'{saved}_steps_',dir=root))
    for p in [cp,*present]:shutil.copy2(p,dest/p.name)
    atomic(dest/'archive.json',{'saved_steps':saved,'new_target':target,'time':time.time(),'files':[p.name for p in [cp,*present]]})
    # Copy first, then remove only active evaluation summaries; the old checkpoint remains until a new durable save.
    for p in present:p.unlink()
    return dest
