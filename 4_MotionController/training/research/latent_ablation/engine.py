"""Independent camera-observed PPO and R2.8 virtual-time screening."""
import copy, gc, hashlib, json, os, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.distributions import Normal
from model import ResearchActor, DIMS, LATENT_MODELS
from telemetry import phase, sample
from research_plan import compatible_signature, PRE_SCHEDULER_ENGINE_SHA
LEGACY_ENGINE_SHA="3ab1da534d530885163a3d453be65ce7aff690aa63c406946f93400250a9c4b0"
DASHBOARD_ENGINE_SHA="2aeb5f21a691b75929825708bbec4df346639f972d663342fff457eafe375369"
WORLD6000_ENGINE_SHA="46a28b981997c4b07c1b8fcc1dae92950f59962a5782edf12f7506da46adac0a"
from kkwak_core.latent_control import load_policy, scene_tokens
from kkwak_core.camera_observer import load_observer
ROOT=Path(__file__).resolve().parent; PAIR=ROOT/'initial_weights/latest_pair'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def save(p,d):
    t=p.with_suffix('.tmp');torch.save(d,t);t.replace(p)
def seed(s):
    torch.manual_seed(s);np.random.seed(s%2**32)
def params(model):return sum(p.numel() for p in model.parameters())
def check(cfg):
    teacher=load_policy(PAIR/'actor.pt'); obs=load_observer(PAIR/'observer.pt',PAIR/'actor.pt')
    h=torch.zeros(4,4,38);t=torch.zeros(4,8,8);t[:,0,-1]=1
    for v in DIMS:
        m=ResearchActor(v,teacher);f,_=m.features(h,t);a,value,_=m(h,t)
        assert f.shape==(4,DIMS[v]) and a.shape==(4,8) and value.shape==(4,) and torch.isfinite(a).all()
        if v=='A':torch.testing.assert_close(a,teacher(h,t)[0])
        for mode in ('frozen','joint'):
            trainable=m.configure(mode);assert trainable
            if v in LATENT_MODELS:assert all(p.requires_grad==(mode=='joint') for p in m.rep.parameters())
        print(v, DIMS[v], params(m), 'CPU model check passed',flush=True)
    print('Torch',torch.__version__,'CUDA available:',torch.cuda.is_available())
    import importlib.util
    missing=[x for x in ('mujoco','mujoco_warp','warp') if importlib.util.find_spec(x) is None]
    print('Physics missing:',missing)
    if missing or not torch.cuda.is_available():print('GPU training requires existing local CUDA / MuJoCo Warp environment. No installation attempted.')
    else:
        import warp,mujoco,mujoco_warp
        print('GPU',torch.cuda.get_device_name(0),'Warp',warp.__version__,'MuJoCo',mujoco.__version__)

def warm(model,teacher,cfg,device,out=None):
    if model.variant=='A':return {'warm':'exact copied baseline','epochs':0}
    data=np.load(ROOT/'initial_weights/warm_history.npz',allow_pickle=False);h=torch.from_numpy(data['history']).to(device)
    # The prior offline experiment used these four counterfactual goal directions.
    tok=[]
    for ang in (0,np.pi/2,np.pi,-np.pi/2):
        d=np.array([np.cos(ang),np.sin(ang)]);s=np.array([-d[1],d[0]])
        tok.append(scene_tokens((0,0,0),[(*(d*.10),ang),(*(d*.24),ang)],[tuple(s*.14+d*.10),tuple(-s*.14+d*.18)]))
    t=torch.tensor(np.stack(tok),device=device,dtype=torch.float32).repeat(len(h),1,1);h=h.repeat_interleave(4,dim=0)
    groups=np.repeat(data['episode'],4);held=torch.tensor(np.isin(groups,[2,5,7,12]),device=device);tr=(~held).nonzero().flatten();te=held.nonzero().flatten()
    model.configure('frozen'); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    with torch.no_grad():
        features=torch.cat([model.features(x,y)[0] for x,y in zip(h.split(1024),t.split(1024))]); targets=[teacher(x,y)[:2] for x,y in zip(h.split(1024),t.split(1024))];a=torch.cat([x[0] for x in targets]);value=torch.cat([x[1] for x in targets])
    for ep in range(cfg['warm_epochs']):
        if (ROOT/'runs/STOP_REQUESTED').exists():return None
        if out is not None: phase(out,"warm",epoch=ep+1,epochs=cfg["warm_epochs"])
        for ids in tr[torch.randperm(len(tr),device=device)].split(256):
            loss=(model.controller(features[ids])-a[ids]).square().mean()+.4*(model.critic(features[ids]).squeeze(-1)-value[ids]).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():err=(model.controller(features[te])-a[te]);result={'warm':'offline imitation of actor and critic; not PPO transitions','epochs':cfg['warm_epochs'],'train':len(tr),'test':len(te),'mae':float(err.abs().mean()),'r2':float(1-err.square().sum()/(a[te]-a[te].mean(0)).square().sum())}
    return result

class CameraRollout:
    def __init__(self,e,observer,s):
        from maps_p1_mujoco.train_joint_gpu import JointCamera
        self.e=e;self.observer=observer;self.cam=JointCamera(e.worlds,e.device,s);self.tick=0;self.hist=torch.zeros(e.worlds,4,38,device=e.device);self.ready=torch.zeros(e.worlds,dtype=torch.bool,device=e.device);self.cached=None;self.preview_trace=[];self.capture_preview=False
    @torch.no_grad()
    def observe(self):
        from maps_p1_mujoco.train_joint_gpu import absolute_pose
        from maps_p1_mujoco.route_tensor_ops import batched_tokens
        e=self.e;truth=torch.cat((e.position,e.yaw[:,None]),1)
        seq,ext,anchor,valid=self.cam.observe(self.tick,truth,e.previous)
        state,offset,_=self.observer(seq,ext);pose=absolute_pose(offset,anchor)
        valid=valid&torch.isfinite(state).all(1)&torch.isfinite(pose).all(1)
        state=torch.where(valid[:,None],state,0.);pose=torch.where(valid[:,None],pose,0.)
        self.hist.copy_(torch.where(self.ready[:,None,None],torch.cat((self.hist[:,1:],state[:,None]),1),state[:,None].expand_as(self.hist)))
        self.ready.copy_(valid);t=batched_tokens(pose[:,:2],pose[:,2],e.route,e.length,e.index,e.red,e.red_count)
        return self.hist.clone(),t,pose,valid
    @torch.no_grad()
    def collect(self,model,count):
        from maps_p1_mujoco.train_joint_gpu import gae
        e=self.e;fields=[[] for _ in range(8)];stats=torch.zeros(6,device=e.device)
        self.preview_trace=[]
        path_acc=torch.zeros(4,device=e.device)
        for _ in range(count):
            if self.capture_preview:
                self.preview_trace.append(torch.cat((e.layout_id[:1].float(),e.elapsed[:1].float(),e.position[0],e.yaw[:1])))
            h,t,pose,valid=self.cached if self.cached is not None else self.observe();self.cached=None
            means,value,_=model(h,t);d=Normal(means,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False);action=d.sample()
            reward,done,success,touch=e.step(torch.where(valid[:,None],action,e.previous),observed_pose=pose,observed_valid=valid)
            if hasattr(e,'last_path_error'):
                pe=e.last_path_error;finite=torch.isfinite(pe);pe=torch.where(finite,pe,0.);path_acc+=torch.stack((pe.sum(),pe.square().sum(),(pe>.035).sum(),finite.sum()))
            for ls,v in zip(fields,(h,t,action,d.log_prob(action).sum(-1),value,reward,done,valid)):ls.append(v)
            stats+=torch.stack((done.sum(),success.sum(),touch.sum(),e.last_early.sum(),e.last_outside.sum(),valid.sum()))
            self.cam.reset(done);self.ready&=~done;self.tick+=1
        self.cached=self.observe();next_value=model(*self.cached[:2])[1]
        h,t,a,logp,pred,reward,done,valid=map(torch.stack,fields);adv,target=gae(reward,done,pred,next_value)
        mask=valid.flatten();adv=adv.flatten()[mask]
        if e.capacity_failures() or bool(self.cam.overflow.item()):raise RuntimeError('Warp or camera capacity overflow; previous checkpoint retained')
        batches=(h.flatten(0,1)[mask],t.flatten(0,1)[mask],a.flatten(0,1)[mask],logp.flatten()[mask],(adv-adv.mean())/(adv.std(unbiased=False)+1e-6) if len(adv) else adv,target.flatten()[mask])
        pa=path_acc.cpu().tolist();self.path_metrics={"path_mae_mm":1000*pa[0]/max(pa[3],1),"path_rmse_mm":1000*(pa[1]/max(pa[3],1))**.5,"path_over35_pct":100*pa[2]/max(pa[3],1)}
        return batches,stats.cpu().tolist(),float(reward.mean())

def update(model,teacher,opt,batch,cfg,mode):
    h,t,a,old,adv,target=batch; n=len(a);mb=cfg['minibatch']
    if not n:return {'accepted':0,'rejected':0,'kl':None,'loss':None,'valid':0}
    frozen=mode=='frozen' or model.variant not in LATENT_MODELS
    with torch.no_grad():
        reference=torch.cat([teacher(x,y)[0] for x,y in zip(h.split(mb),t.split(mb))])
        features=torch.cat([model.features(x,y)[0] for x,y in zip(h.split(mb),t.split(mb))]) if frozen else None
    accepted=rejected=0;last=None;kl=0.
    def forward(ids):
        if features is not None:return model.controller(features[ids]),model.critic(features[ids]).squeeze(-1),None
        return model(h[ids],t[ids])
    for ep in range(cfg['epochs']):
        weights={k:v.detach().clone() for k,v in model.state_dict().items()};state=copy.deepcopy(opt.state_dict());losses=[]
        for ids in torch.randperm(n,device=a.device).split(mb):
            mu,value,aux=forward(ids);d=Normal(mu,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False);ratio=(d.log_prob(a[ids]).sum(-1)-old[ids]).exp()
            loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.88,1.12)*adv[ids]).mean()+.4*(value-target[ids]).square().mean()+cfg['anchor_weight']*(mu-reference[ids]).square().mean()
            if not frozen:loss=loss+.02*model.reconstruction_loss(h[ids],aux)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.7,error_if_nonfinite=True);opt.step();losses.append(loss.detach())
        with torch.no_grad():
            total=a.new_zeros(())
            for ids in torch.arange(n,device=a.device).split(mb):
                mu=forward(ids)[0];d=Normal(mu,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False);delta=d.log_prob(a[ids]).sum(-1)-old[ids];total+=(delta.exp()-1-delta).sum()
            kl=float(total/n)
        if not np.isfinite(kl) or kl>.02:
            model.load_state_dict(weights);opt.load_state_dict(state)
            for group in opt.param_groups:group['lr']=max(2e-6,group['lr']*.5)
            rejected+=1;break
        accepted+=1;last=float(torch.stack(losses).mean())
        if kl>=.015:break
    return {'accepted':accepted,'rejected':rejected,'kl':kl if np.isfinite(kl) else None,'loss':last,'valid':n}

def world_candidates(requested, remaining, previous=None):
    """Allocate full requested batch until the exact final tail; halve on OOM."""
    cap=min(int(requested),int(remaining))
    if previous is not None:cap=min(cap,int(previous))
    result=[]
    while cap>=1:
        result.append(cap)
        if cap==1:break
        cap=max(1,cap//2)
    return result

def execute(cfg,variant,mode,suite,stage):
    if stage not in ("train", "clean", "faults", "finalize"):raise ValueError("invalid stage")
    if variant not in DIMS or mode not in ('frozen','joint') or suite not in ('main','smoke','baseline'):raise ValueError('invalid experiment')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no physics training run')
    import warp as wp
    from maps_p1_mujoco.warp_latent_routes import WarpRoutes
    from maps_p1_mujoco.diverse_layouts import make_bank, pack_bank, audit, board_key
    from maps_p1_mujoco.gpu_validation import scenarios,load_layouts,batch as screen,center_summary,oom_error
    torch.set_num_threads(1); device=torch.device('cuda:0'); torch.cuda.set_stream(torch.cuda.Stream(device=device));wp.config.kernel_cache_dir=str(ROOT/'cache/warp');wp.init()
    out=ROOT/'runs'/suite/(variant+'_'+mode);out.mkdir(parents=True,exist_ok=True)
    signature={'config':cfg,'variant':variant,'mode':mode,'actor_sha256':sha(PAIR/'actor.pt'),'observer_sha256':sha(PAIR/'observer.pt'),'research_code_sha256':sha(ROOT/'model.py')+sha(ROOT/'engine.py'),'snapshot_manifest_sha256':sha(ROOT/'snapshot_manifest.json')}
    cp=out/'checkpoint.pt';donefile=out/'evaluation.json';seed(cfg['seed']);teacher=load_policy(PAIR/'actor.pt').to(device).eval().requires_grad_(False);observer=load_observer(PAIR/'observer.pt',PAIR/'actor.pt',device=device).eval().requires_grad_(False)
    model=ResearchActor(variant,teacher).to(device);prev=None;seed_record=None
    if cp.exists():
        prev=torch.load(cp,map_location='cpu',weights_only=True)
        allowed=[sha(ROOT/'model.py')+h for h in (LEGACY_ENGINE_SHA,DASHBOARD_ENGINE_SHA,WORLD6000_ENGINE_SHA,PRE_SCHEDULER_ENGINE_SHA)]
        if not compatible_signature(prev.get('signature'),signature,allowed):raise RuntimeError('Incompatible checkpoint: only training step budget may change.')
        print('Resuming compatible research checkpoint; saved steps:',prev.get('steps'),'target:',cfg['steps'],flush=True)
        model.load_state_dict(prev['model']);warm_stats=prev['warm']
    else:
        if stage!='train':raise RuntimeError('Training checkpoint missing; evaluation not allowed')
        if (out/'progress.json').exists() and json.loads((out/'progress.json').read_text()).get('steps',0)>0:raise RuntimeError('Progress exists but checkpoint is missing; restore checkpoint before resuming')
        source=ROOT/'initial_weights/D_joint_200M.pt'
        if variant!='D' or mode!='joint' or sha(source)!=cfg['base_sha256']:
            raise RuntimeError('Fine-tune seed identity mismatch')
        seed_record=torch.load(source,map_location='cpu',weights_only=True)
        if seed_record.get('schema')!='kkwak-research-only-v1' or seed_record.get('steps')!=200000000 or seed_record['signature']['variant']!='D' or seed_record['signature']['mode']!='joint':
            raise RuntimeError('Invalid D_joint 200M seed')
        if seed_record['signature']['actor_sha256']!=sha(PAIR/'actor.pt') or seed_record['signature']['observer_sha256']!=sha(PAIR/'observer.pt'):
            raise RuntimeError('Seed teacher/observer identity mismatch')
        model.load_state_dict(seed_record['model'],strict=True)
        warm_stats=dict(seed_record['warm'],path_finetune_source_sha256=sha(source),base_steps=200000000,optimizer_reset_for_new_reward=True)
    if donefile.exists():print('Already evaluated',out,flush=True);return 'complete'
    opt=torch.optim.AdamW(model.configure(mode),lr=cfg['learning_rate']);consumed=0;u=0
    if prev is not None:
        if prev.get('schema')!='kkwak-research-only-v1':raise RuntimeError('Invalid research checkpoint schema')
        if stage=='train':opt.load_state_dict(prev['optimizer'])
        consumed=int(prev['steps']);u=int(prev['update'])
    if seed_record is not None:
        consumed=int(seed_record['steps']);u=int(seed_record['update'])
        save(cp,{'schema':'kkwak-research-only-v1','signature':signature,'model':model.state_dict(),'optimizer':opt.state_dict(),'steps':consumed,'update':u,'warm':warm_stats,'worlds':None})
        write(out/'checkpoint_progress.json',{'steps':consumed,'update':u,'worlds':None})
    if not 200000000<=consumed<=cfg['steps']:raise RuntimeError('Invalid saved step count')
    if not all(torch.isfinite(x).all().item() for x in model.state_dict().values() if x.is_floating_point()):raise RuntimeError('Nonfinite checkpoint weights')
    if stage=='train' and prev is not None:
        write(out/'checkpoint_progress.json',{'steps':consumed,'update':u,'worlds':prev.get('worlds')})
        # Discard only uncommitted progress from the dashboard, not saved logs.
        last_progress=out/'progress.json'
        if last_progress.exists() and json.loads(last_progress.read_text()).get('steps',0)>consumed:
            write(last_progress,{'steps':consumed,'variant':variant,'mode':mode,'update':u,'resumed_from_checkpoint':True})
    if stage=='train' and consumed==cfg['steps']:
        phase(out,'trained',steps=consumed);print('Training checkpoint already complete:',consumed,flush=True);return 'trained'
    if stage!='train' and consumed!=cfg['steps']:raise RuntimeError('Training not complete; evaluation blocked')
    # Different mode for latent models only. B/F/G have no representation to freeze.
    rows={s:scenarios(cfg['eval_trials_per_suite'],cfg['eval_seed'],s) for s in ('clean','faults')}
    excluded={board_key(x.grid) for rs in rows.values() for x in load_layouts(rs)[0]} if stage=='train' else set()
    class TrainWorlds(WarpRoutes):
        def _fill_layout_table(self,seed,count):
            layouts=make_bank(count,cfg['seed'],excluded=excluded);r,b,s,g,f=pack_bank(layouts)
            self.route_bank=self.tensor(r);self.red_bank=self.tensor(b);self.layout_sizes=self.tensor(s,torch.long);self.grid_bank=self.tensor(g.reshape(count,25),torch.long);self.family_bank=self.tensor(f,torch.long);self.layout_audit=audit(layouts)
    # Exact budget: full parallel batch, then a smaller final allocation if necessary.
    def checkpoint(worlds):
        wp.synchronize_device(wp.get_device(str(device)));torch.cuda.synchronize(device)
        save(cp,{'schema':'kkwak-research-only-v1','signature':signature,'model':model.state_dict(),'optimizer':opt.state_dict(),'steps':consumed,'update':u,'warm':warm_stats,'worlds':worlds})
        write(out/'checkpoint_progress.json',{'steps':consumed,'update':u,'worlds':worlds})
    preferred=prev.get('worlds') if prev is not None else None
    # A former final-tail allocation must not permanently cap an extended run.
    if prev is not None and consumed==prev['signature']['config']['steps'] and cfg['steps']>consumed:preferred=None
    start=time.perf_counter();resume_steps=consumed
    if stage=='train' and consumed<cfg['steps']:
        source=ROOT/'initial_weights/D_joint_200M.pt'
        if sha(source)!=cfg['base_sha256']:raise RuntimeError('Fine-tune anchor identity mismatch')
        base=torch.load(source,map_location='cpu',weights_only=True)
        anchor=ResearchActor('D',teacher).to(device)
        anchor.load_state_dict(base['model'],strict=True);anchor.eval().requires_grad_(False)
        del base
        if (ROOT/'runs/STOP_REQUESTED').exists():return 'stopped'
        candidates=world_candidates(cfg['worlds'],cfg['steps']-consumed,preferred)
        phase(out,'allocating',steps=consumed,requested_worlds=cfg['worlds'],candidate_worlds=candidates[0]);e=None
        batches=None
        for worlds in candidates:
            try:e=TrainWorlds(worlds,str(device),cfg['seed']+u,map_bank_size=cfg['map_bank_size'],use_graph=False,physics_backend=cfg['physics_backend']);break
            except Exception as exc:
                if not oom_error(exc):raise
                print('Allocation OOM at',worlds,'worlds; trying smaller count',flush=True)
                gc.collect();torch.cuda.empty_cache()
        if e is None:raise RuntimeError('No viable physics allocation')
        preferred=worlds
        e.path_reward_config=cfg['path_reward']
        print(f'Allocated {worlds} worlds (requested {cfg["worlds"]}); remaining {cfg["steps"]-consumed} transitions',flush=True)
        write(out/'training_bank.json',e.layout_audit);collector=CameraRollout(e,observer,cfg['seed']+u+300);seed(cfg['seed']+u);checkpoint(worlds);last_preview=-float("inf");phase(out,"training",steps=consumed,worlds=worlds,requested_worlds=cfg['worlds'])
        while cfg['steps']-consumed>=worlds:
            if (ROOT/'runs/STOP_REQUESTED').exists():checkpoint(worlds);return 'stopped'
            count=min(cfg['rollout'],(cfg['steps']-consumed)//worlds)
            collector.capture_preview=time.perf_counter()-last_preview>=3.0
            batches,stats,reward=collector.collect(model,count);metrics=update(model,anchor,opt,batches,cfg,mode);consumed+=count*worlds;u+=1
            wp.synchronize_device(e.wp_device);torch.cuda.synchronize(device)
            row={'variant':variant,'mode':mode,'steps':consumed,'update':u,'worlds':worlds,'episodes':int(stats[0]),'successes':int(stats[1]),'red_foot_ticks':int(stats[2]),'early_green_ticks':int(stats[3]),'outside_ticks':int(stats[4]),'reward':reward,'learning_rate':opt.param_groups[0]['lr'],'since_resume_s':time.perf_counter()-start,'resume_start_steps':resume_steps,'timestamp':time.time(),**collector.path_metrics,**metrics}
            with (out/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            write(out/'progress.json',row);print(json.dumps(row),flush=True)
            if u%cfg['save_every']==0 or consumed==cfg['steps']:checkpoint(worlds)
            if collector.capture_preview:
                try:sample(out,model,collector,consumed)
                except Exception as exc:
                    if 'cuda' in str(exc).lower() or 'illegal memory' in str(exc).lower():raise
                    print('Dashboard sample skipped:',type(exc).__name__,str(exc),flush=True)
                last_preview=time.perf_counter()
        checkpoint(worlds)
        phase(out,'trained' if consumed==cfg['steps'] else 'segment_saved',steps=consumed,worlds=worlds)
        print('Durable synchronized checkpoint:',consumed,flush=True)
        # No second Warp allocation in this process. Coordinator launches a fresh worker.
        return 'trained' if consumed==cfg['steps'] else 'more'
    if (ROOT/'runs/STOP_REQUESTED').exists():return 'stopped'
    # Research checkpoint never given the production schema. Observer stays fixed for every experiment.
    model.eval(); evals={}
    def cached_result(name):
        cache=out/(name+'_evaluation.json')
        if not cache.exists():return None
        value=json.loads(cache.read_text()); expected={r['id'] for r in rows[name]}
        actual=[r['id'] for r in value['results']]
        if value['trials']!=len(expected) or len(actual)!=len(expected) or set(actual)!=expected:raise RuntimeError('Invalid cached evaluation: '+name)
        if value.get('checkpoint_sha256',sha(cp))!=sha(cp):raise RuntimeError('Evaluation checkpoint mismatch: '+name)
        return value
    with torch.no_grad():
        for name,rs in rows.items():
            if stage!=name:continue
            if (ROOT/'runs/STOP_REQUESTED').exists():return 'stopped'
            cache=out/(name+'_evaluation.json')
            previous=cached_result(name)
            if previous is not None:print('Evaluation already saved:',name,flush=True);return 'evaluated'
            eval_worlds=min(cfg['worlds'],len(rs));evaluated=0
            phase(out,'evaluation',suite=name,completed=0,total=len(rs))
            def evaluation_progress(new_rows):
                nonlocal evaluated
                evaluated+=len(new_rows);phase(out,'evaluation',suite=name,completed=evaluated,total=len(rs))
            while True:
                try:
                    evaluated=0;trial_rows,perf=screen(rs,model,observer,device,cfg['eval_seconds'],cfg['eval_seed'],cfg['physics_backend'],worlds=eval_worlds,checkpoint=evaluation_progress);break
                except Exception as exc:
                    if not oom_error(exc) or eval_worlds==1:raise
                    eval_worlds=max(1,eval_worlds//2)
                gc.collect();torch.cuda.empty_cache()
            totals=dict(Counter(r['outcome'] for r in trial_rows)) if 'outcome' in trial_rows[0] else dict(Counter(r.get('status','unknown') for r in trial_rows))
            result={'scope':'R2.8 GPU virtual screening; no actual UDP or camera pixels','trials':len(rs),'outcomes':totals,'center':center_summary(trial_rows,len(rs),True),'performance':perf,'results':trial_rows,'checkpoint_sha256':sha(cp)};wp.synchronize_device(wp.get_device(str(device)));torch.cuda.synchronize(device);write(cache,result);phase(out,'evaluation',suite=name,completed=len(rs),total=len(rs));return 'evaluated'
    if stage!='finalize':raise RuntimeError('Unexpected worker stage')
    for name in rows:
        evals[name]=cached_result(name)
        if evals[name] is None:raise RuntimeError('Evaluation missing: '+name)
    write(donefile,{'variant':variant,'mode':mode,'steps':consumed,'seed':cfg['seed'],'parameters':params(model),'warm':warm_stats,'frozen_observer':True,'suites':evals,'signature':signature});write(out/'progress.json',{'complete':True,'steps':consumed,'variant':variant,'mode':mode});phase(out,'complete',steps=consumed);print('Complete',out,flush=True);return 'complete'
