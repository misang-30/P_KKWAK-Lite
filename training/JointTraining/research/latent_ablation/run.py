"""Self-contained research runner; original project files are read-only."""
import argparse, os, sys, json, hashlib, time, subprocess, threading
from pathlib import Path
import research_plan as rp
ROOT=Path(__file__).resolve().parent; PROJECT=ROOT.parents[1]; SNAP=ROOT/'snapshot'; RUNS=ROOT/'runs'; STOP_GRACE_SECONDS=45

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def original_manifest():
    result={}
    for name in ('app','sim','kkwak_core','firmware','config','tools'):
        base=PROJECT/name
        if not base.is_dir():continue
        for p in base.rglob('*'):
            if not p.is_file() or any(x in ('__pycache__','.venv','.venv-gpu','.venv-eval','.venv-preview','.git') for x in p.relative_to(base).parts):continue
            rel=p.relative_to(PROJECT)
            if 'runs' in rel.parts and p.suffix not in ('.pt','.npz'):continue
            result[rel.as_posix()]=sha(p)
    for name in ('RUN.bat','SETUP.bat','STOP_KKWAK.bat','requirements.txt','requirements.resolved.txt'):
        p=PROJECT/name
        if p.is_file():result[name]=sha(p)
    return result

def verify_snapshot():
    expected=json.loads((ROOT/'snapshot_manifest.json').read_text(encoding='utf-8'))
    for rel,digest in expected.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=digest:raise RuntimeError('Research snapshot mismatch: '+rel)

def bootstrap():
    verify_snapshot()
    sys.dont_write_bytecode=True
    for p in reversed([ROOT,SNAP,SNAP/'kkwak_core/policy',SNAP/'kkwak_core/compat',SNAP/'sim']):sys.path.insert(0,str(p))
    for k in list(os.environ):
        if k.startswith('KKWAK_'):os.environ.pop(k)
    os.environ.update(KKWAK_SIM_PROFILE='real',KKWAK_MOTOR_MODEL='v6',KKWAK_STEP_DEG='0',KKWAK_NO_PAUSE='1',WP_CACHE_DIR=str(ROOT/'cache/warp'),TORCH_HOME=str(ROOT/'cache/torch'),MPLCONFIGDIR=str(ROOT/'cache/matplotlib'))
    (ROOT/'cache').mkdir(exist_ok=True);os.chdir(ROOT)
    # Defense in depth: block normal Python file mutations in the original project,
    # and network connect/bind. Native extensions are not OS-sandboxed.
    def inside(p):
        if not isinstance(p,(str,bytes,os.PathLike)):return False
        q=Path(os.fsdecode(p)).resolve()
        return q.is_relative_to(PROJECT) and not q.is_relative_to(ROOT)
    def audit(event,args):
        if event=='open':
            p,mode,flags=args
            if inside(p) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):raise PermissionError('Original project is read-only')
        elif event in ('os.remove','os.rmdir','os.mkdir','os.chmod','os.rename','os.replace','os.symlink','os.link','os.utime','os.truncate'):
            for p in args[:2] if event in ('os.rename','os.replace','os.symlink','os.link') else args[:1]:
                if inside(p):raise PermissionError('Original project is read-only')
        elif event in ('socket.connect','socket.bind'):raise PermissionError('Research network disabled')
    sys.addaudithook(audit)

def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)

def run_stage(base,cfg,v,m,stage,env):
    """One CUDA process per training allocation or evaluation suite; bounded retry."""
    folder=base/(v+'_'+m);folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'worker_stage.json'
    for attempt in range(2):
        if (RUNS/'STOP_REQUESTED').exists():return 'stopped'
        marker.unlink(missing_ok=True)
        child_env=dict(env,RESEARCH_STAGE=stage)
        write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':base.name,'state':'running','variant':v,'mode':m,'stage':stage,'attempt':attempt+1,'timestamp':time.time()})
        cmd=[sys.executable,'-B','-u',str(ROOT/'run.py'),'worker','--variant',v,'--mode',m]
        log=folder/('worker_'+stage+'.log');illegal=False
        with log.open('a',encoding='utf-8') as f:
            f.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {stage} attempt {attempt+1} ===\n');f.flush()
            proc=subprocess.Popen(cmd,env=child_env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
            def pump():
                nonlocal illegal
                try:
                    for line in proc.stdout:
                        f.write(line);f.flush();print(line.rstrip(),flush=True)
                        low=line.lower();illegal |= ('illegal memory access' in low or 'cuda error 700' in low or 'cuda_error_illegal_address' in low)
                except (OSError,ValueError):pass
            reader=threading.Thread(target=pump,daemon=True);reader.start();stop_at=None
            while proc.poll() is None:
                if (RUNS/'STOP_REQUESTED').exists():
                    if stop_at is None:stop_at=time.monotonic()
                    if time.monotonic()-stop_at>=STOP_GRACE_SECONDS:
                        print('Safe stop deadline reached; terminating this worker tree. Last durable checkpoint retained.',flush=True)
                        if os.name=='nt':
                            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=15)
                        if proc.poll() is None:proc.kill()
                        break
                time.sleep(.25)
            rc=proc.wait(timeout=20);reader.join(timeout=3)
        result=json.loads(marker.read_text()) if marker.exists() else {}
        valid=result.get('stage')==stage and result.get('result') in ('more','trained','evaluated','complete','stopped')
        if rc==0 and valid and not illegal:return result['result']
        if (RUNS/'STOP_REQUESTED').exists():return 'stopped'
        if illegal and attempt==0:
            print(f'CUDA illegal address in {v}/{m}/{stage}. Restarting isolated process from durable checkpoint.',flush=True)
            write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':base.name,'state':'recovering_cuda','variant':v,'mode':m,'stage':stage,'timestamp':time.time()})
            continue
        raise RuntimeError(f'Worker {v}/{m}/{stage} exited {rc}; CUDA700={illegal}. Saved checkpoint retained. See {log.relative_to(ROOT)} for first error.')

def run_job(base,cfg,v,m,env):
    if (base/(v+'_'+m)/'evaluation.json').exists():return 'complete'
    # Only training here; evaluation is deferred until all selected jobs are trained.
    while True:
        result=run_stage(base,cfg,v,m,'train',env)
        if result in ('stopped','complete','trained'):return result
        if result!='more':raise RuntimeError('Unexpected training result: '+result)

def run_pool(base,cfg,jobs,env,targets=None):
    if not jobs:return 'complete'
    write(base/'pool_plan.json',{'jobs':jobs,'targets':targets or {}})
    while True:
        result=run_stage(base,cfg,'POOL','eval','pool',env)
        if result in ('stopped','complete'):return result
        if result!='more':raise RuntimeError('Unexpected pool result: '+result)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',nargs='?',choices=['run','check','smoke','baseline','status','worker'],default='run');p.add_argument('--variant',choices=list('ABCDEFG'));p.add_argument('--mode',choices=['frozen','joint']);p.add_argument('--worlds',type=int);p.add_argument('--steps',type=int);p.add_argument('--eval-trials',type=int);p.add_argument('--train-only',action='store_true');p.add_argument('--evaluate-only',action='store_true');a=p.parse_args()
    if a.train_only and a.evaluate_only:p.error('Choose train-only or evaluate-only')
    cfg=json.loads((ROOT/'settings.json').read_text());
    if a.worlds is not None:cfg['worlds']=a.worlds
    if a.steps is not None:cfg['steps']=a.steps
    if a.eval_trials is not None:cfg['eval_trials_per_suite']=a.eval_trials
    if a.command=='smoke':cfg.update(steps=200000200,worlds=10,rollout=4,minibatch=40,map_bank_size=32,eval_trials_per_suite=12,eval_seconds=2)
    if a.command=='baseline':cfg['steps']=200000000
    if cfg['steps']<200000000:p.error('Total steps must be >= 200000000')
    if min(cfg['steps'],cfg['worlds'],cfg['eval_trials_per_suite'])<1 or cfg['eval_trials_per_suite']<12: p.error('positive counts, evaluation trials >=12')
    bootstrap()
    if a.command=='status':
        for q in sorted(RUNS.glob('*/*/progress.json')):print(q.relative_to(ROOT),q.read_text())
        return
    if a.command=='check':
        from engine import check
        check(cfg);return
    if a.command=='worker':
        from engine import execute
        raise RuntimeError('Worker must be launched by research coordinator')
    suite=a.command if a.command in ('smoke','baseline') else 'main'; base=RUNS/suite;base.mkdir(parents=True,exist_ok=True)
    old_config=base/'active_config.json'
    if old_config.exists() and not rp.compatible_signature({'config':json.loads(old_config.read_text())},{'config':cfg}):
        raise RuntimeError('Existing run settings differ. Stop all research and rename runs/'+suite+' to an unused backup folder before starting a new experiment. Existing results are not overwritten.')
    lock=RUNS/'active.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:raise RuntimeError('Research already running, or stale active.lock; verify process before removing it.')
    before=None
    try:
        (RUNS/'STOP_REQUESTED').unlink(missing_ok=True)
        write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':suite,'state':'preparing','timestamp':time.time()})
        before=original_manifest();write(base/'original_before.json',before)
        jobs=[(v,m) for v in cfg['variants'] for m in cfg['modes'] if (not a.variant or v==a.variant) and (not a.mode or m==a.mode)]
        # Base config remains unchanged; each job receives an independent budget.
        config_path=base/'active_config.json';write(config_path,cfg)
        env=dict(os.environ,RESEARCH_SUITE=suite,RESEARCH_ACTIVE_CONFIG=str(config_path))
        selected=bool(a.variant and a.mode)
        targets={};ready=[]
        def job_settings(v,m):
            name=v+'_'+m
            spec=rp.plan(base,cfg['steps'])[name] if suite=='main' else {'enabled':True,'target':cfg['steps']}
            return name,spec
        for v,m in jobs:
            if (RUNS/'STOP_REQUESTED').exists():break
            name,spec=job_settings(v,m)
            if not spec['enabled'] and not selected:continue
            folder=base/name;folder.mkdir(parents=True,exist_ok=True)
            saved=rp.checkpoint_steps(folder)
            target=rp.effective_target(spec['target'],saved)
            if a.evaluate_only:
                if saved<target or saved==0:continue
            else:
                # An existing evaluation is valid only for its exact saved checkpoint.
                dest=rp.archive_evaluation(folder,saved,target)
                if dest:print('Previous evaluation archived:',dest,flush=True)
                job_cfg=dict(cfg,steps=target);job_path=folder/'job_config.json';write(job_path,job_cfg)
                job_env=dict(env,RESEARCH_ACTIVE_CONFIG=str(job_path))
                print(f'=== {v} / {m}: saved {saved}, target {target} ===',flush=True)
                write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':suite,'state':'running','variant':v,'mode':m,'target':target,'timestamp':time.time()})
                if run_job(base,job_cfg,v,m,job_env)=='stopped':break
            targets[name]=target;ready.append((v,m))
        if not (RUNS/'STOP_REQUESTED').exists() and not a.train_only:
            # Recheck any plan changes made while earlier jobs were running. Never evaluate a partial model as complete.
            final=[]
            for v,m in ready:
                name,spec=job_settings(v,m)
                if not spec['enabled'] and not selected:continue
                if spec['target']>targets[name]:continue
                final.append((v,m))
            run_pool(base,cfg,final,env,targets)
        from report import summarize
        summarize(base)
        write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':suite,'state':'stopped' if (RUNS/'STOP_REQUESTED').exists() else 'finished','timestamp':time.time()})
    except BaseException as exc:
        write(RUNS/'coordinator.json',{'pid':os.getpid(),'suite':suite,'state':'error','message':str(exc),'timestamp':time.time()});raise
    finally:
        try:
            if before is not None:
                after=original_manifest();diff=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k));write(base/'original_integrity.json',{'unchanged':not diff,'changed':diff,'files_before':len(before),'files_after':len(after)})
                if diff:print('WARNING original files changed during research:',diff,flush=True)
        finally:lock.unlink(missing_ok=True)
if __name__=='__main__':
    # Only the coordinator writes this config path. No production paths accepted.
    if os.environ.get('RESEARCH_ACTIVE_CONFIG') and len(sys.argv)>1 and sys.argv[1]=='worker':
        v=Path(os.environ['RESEARCH_ACTIVE_CONFIG']).resolve();assert v.is_relative_to(RUNS)
        # Worker engine reads the exact coordinator config after bootstrap.
        import argparse as _a
        pp=_a.ArgumentParser();pp.add_argument('command');pp.add_argument('--variant',required=True);pp.add_argument('--mode',required=True);aa=pp.parse_args();bootstrap()
        stage=os.environ['RESEARCH_STAGE'];suite=os.environ['RESEARCH_SUITE']
        if stage=='pool':
            from pooled_eval import execute_pool
            plan=json.loads((RUNS/suite/'pool_plan.json').read_text());result=execute_pool(json.loads(v.read_text()),suite,plan['jobs'],plan.get('targets'))
        else:
            from engine import execute
            result=execute(json.loads(v.read_text()),aa.variant,aa.mode,suite,stage)
        write(RUNS/suite/(aa.variant+'_'+aa.mode)/'worker_stage.json',{'stage':stage,'result':result,'timestamp':time.time()})
    else:main()
