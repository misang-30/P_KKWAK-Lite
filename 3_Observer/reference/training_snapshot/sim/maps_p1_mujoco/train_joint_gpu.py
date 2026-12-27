"""Alternating camera-only PPO / supervised observer updates. Simulation only.
The old oracle teacher, dataset and observer remain read-only. Requires V6 eager Warp.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import sys
import subprocess
from .joint_recovery import capture, restore, is_oom, milestones
import torch
from torch.distributions import Normal
from .gpu_observer_sampling import BatchedCameraHistory, relative
from .route_tensor_ops import batched_tokens, wrap
from .stable_ppo import freeze_representation, cached_policy_metrics
from .train_observer_offline import (open_dataset, cached_forward, batch_loss, validation,
    atomic_torch, atomic_json, telemetry_json, telemetry_log, setup_env, sha, cpu_weights)
from .observer_adaptive_schedule import AdaptiveSchedule

SCHEMA='kkwak-v6-joint-alternating-v1'
KEYS=('sequence','extrapolation','state','pose','prior')

class JointCamera(BatchedCameraHistory):
    def __init__(self,n,device,seed):
        super().__init__(n,device)
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.noise=torch.zeros(n,3,device=device); self.bias=torch.zeros_like(self.noise)
        self.latency=torch.zeros(n,device=device)
        self.reset(torch.ones(n,dtype=torch.bool,device=device))
    def reset(self,mask):
        # All queue/history timestamps are invalidated together at episode boundaries.
        for name in ('pending_tick','pending_delivery','packet_tick'):
            getattr(self,name).masked_fill_(mask[:,None],-1)
        for name in ('pending_pose','packet_pose','row_pose','row_meta','row_action'):
            getattr(self,name).masked_fill_(mask[:,None,None],0.)
        self.row_valid.masked_fill_(mask[:,None],False)
        r=torch.rand(self.n,7,device=self.device,generator=self.rng)
        xy=.001+.004*r[:,0]; yaw=(.5+2.5*r[:,1]).deg2rad()
        noise=torch.stack((xy,xy,yaw),-1)
        bias=torch.stack((.008*(r[:,2]-.5),.008*(r[:,3]-.5),(4*(r[:,4]-.5)).deg2rad()),-1)
        self.noise.copy_(torch.where(mask[:,None],noise,self.noise))
        self.bias.copy_(torch.where(mask[:,None],bias,self.bias))
        self.latency.copy_(torch.where(mask,.025+.065*r[:,5],self.latency))
    def observe(self,tick,truth,previous):
        measured=truth+torch.randn(truth.shape,device=self.device,generator=self.rng)*self.noise+self.bias
        measured[:,2]=wrap(measured[:,2])
        delay=self.latency+torch.randn(self.n,device=self.device,generator=self.rng)*.012
        return self.update(tick,measured,delay,previous)

def absolute_pose(offset,anchor):
    x,y=offset[:,:2].unbind(-1); c,s=anchor[:,2].cos(),anchor[:,2].sin()
    return torch.stack((anchor[:,0]+.1*(c*x-s*y),anchor[:,1]+.1*(s*x+c*y),wrap(anchor[:,2]+offset[:,2])),1)

def gae(reward,done,pred,next_value):
    a=torch.empty_like(reward); tail=torch.zeros_like(next_value)
    for i in range(len(reward)-1,-1,-1):
        mask=(~done[i]).float(); tail=reward[i]+.985*mask*next_value-pred[i]+.985*.93*mask*tail
        a[i]=tail; next_value=pred[i]
    return a,a+pred

class Collector:
    def __init__(self,env,observer,seed,observer_stride=4,world_stride=2):
        self.env=env; self.observer=observer; self.camera=JointCamera(env.worlds,env.device,seed)
        self.tick=0; self.history=torch.zeros(env.worlds,4,38,device=env.device)
        self.ready=torch.zeros(env.worlds,dtype=torch.bool,device=env.device)
        self.stride=observer_stride; self.world_stride=world_stride
        self.cached=None
    @torch.no_grad()
    def observation(self,actor):
        from .hybrid_observer import joint_prior
        e=self.env
        truth=torch.cat((e.position,e.yaw[:,None]),1)
        seq,ext,anchor,valid=self.camera.observe(self.tick,truth,e.previous)
        prior=joint_prior(seq)
        state,offset,_,_=cached_forward(self.observer,seq,ext,prior)
        pose=absolute_pose(offset,anchor)
        valid=valid & torch.isfinite(state).all(1) & torch.isfinite(pose).all(1)
        state=torch.where(valid[:,None],state,0.); pose=torch.where(valid[:,None],pose,0.)
        self.history.copy_(torch.where(self.ready[:,None,None],torch.cat((self.history[:,1:],state[:,None]),1),state[:,None].expand_as(self.history)))
        self.ready.copy_(valid)
        tokens=batched_tokens(pose[:,:2],pose[:,2],e.route,e.length,e.index,e.red,e.red_count)
        feature=torch.cat((state,actor.encode(self.history,tokens)[0]),1)
        feature=torch.where(valid[:,None],feature,0.)
        sample=(seq,ext,e.history[:,-1].clone(),relative(truth,anchor),prior)
        return feature,pose,valid,sample
    @torch.no_grad()
    def collect(self,actor,count):
        e=self.env; fields=[[] for _ in range(7)]; online={k:[] for k in KEYS}; hold=[]
        stats=torch.zeros(7,device=e.device); actor.eval();self.observer.eval()
        for _ in range(count):
            if self.cached is None: self.cached=self.observation(actor)
            feat,pose,valid,sample=self.cached; self.cached=None
            means=actor.controller(feat); value=actor.critic(feat).squeeze(-1)
            dist=Normal(means,actor.log_std.clamp(-3.5,-.8).exp(),validate_args=False)
            action=dist.sample(); commanded=torch.where(valid[:,None],action,e.previous)
            if self.tick%self.stride==0 or not hold:
                # Reserved world slots never train observer. Per-tick rotation covers all slots.
                ids=torch.arange(self.tick//self.stride%self.world_stride,e.worlds,self.world_stride,device=e.device)
                ids=ids[valid[ids]]
                if len(ids):
                    for k,v in zip(KEYS,sample):online[k].append(v[ids].cpu())
                    hold.append((ids//2%8==0).cpu())
            reward,done,success,touched=e.step(commanded,observed_pose=pose,observed_valid=valid)
            for arr,v in zip(fields,(feat,action,dist.log_prob(action).sum(-1),value,reward,done,valid)):arr.append(v)
            stats+=torch.stack((done.sum(),success.sum(),touched.sum(),e.last_early.sum(),e.last_outside.sum(),(~valid).sum(),valid.sum()))
            self.camera.reset(done);self.ready &= ~done;self.tick+=1
        # Bootstrap uses the next causal observation once, and is reused on next rollout.
        self.cached=self.observation(actor)
        next_value=actor.critic(self.cached[0]).squeeze(-1)
        feat,action,logp,pred,reward,done,valid=map(torch.stack,fields)
        adv,target=gae(reward,done,pred,next_value)
        mask=valid.flatten(); advantage=adv.flatten()[mask]
        if not len(advantage):raise RuntimeError('No valid camera policy transitions')
        advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-6)
        batches=(feat.flatten(0,1)[mask],action.flatten(0,1)[mask],logp.flatten()[mask],advantage,target.flatten()[mask])
        if not hold:raise RuntimeError('No observer training samples')
        d={k:torch.cat(v) for k,v in online.items()};hold=torch.cat(hold)
        if e.capacity_failures() or bool(self.camera.overflow.item()):raise RuntimeError('Warp or camera queue capacity overflow; checkpoint retained')
        return batches,d,hold,stats.cpu().tolist(),float(reward.mean())
    @torch.no_grad()
    def invalidate_estimates(self):
        # The next camera observation has already been delivered at bootstrap.
        # Re-evaluate it with new Observer weights, not a second capture at same tick.
        if self.cached is None:return
        _,_,valid,sample=self.cached
        seq,ext,_,_,prior=sample; e=self.env
        anchor=self.camera.packet_pose[:,-1]
        state,offset,_,_=cached_forward(self.observer,seq,ext,prior)
        pose=absolute_pose(offset,anchor)
        valid=valid & torch.isfinite(state).all(1)&torch.isfinite(pose).all(1)
        state=torch.where(valid[:,None],state,0.);pose=torch.where(valid[:,None],pose,0.)
        self.history.copy_(state[:,None].expand_as(self.history));self.ready.copy_(valid)
        # Store state until recomputing frozen representation with caller's actor.
        self.cached=(None,pose,valid,sample)
    @torch.no_grad()
    def refresh_features(self,actor):
        if self.cached is None or self.cached[0] is not None:return
        _,pose,valid,sample=self.cached;e=self.env
        tok=batched_tokens(pose[:,:2],pose[:,2],e.route,e.length,e.index,e.red,e.red_count)
        feat=torch.cat((self.history[:,-1],actor.encode(self.history,tok)[0]),1)
        self.cached=(torch.where(valid[:,None],feat,0.),pose,valid,sample)

def ppo(model,anchor,opt,batches,epochs,batch):
    feature,action,old,adv,target=batches
    with torch.no_grad(): ref=anchor.controller(feature)
    accepted=rejected=0; loss_value=0.
    for _ in range(epochs):
        weights=cpu_weights(model); opt_state=copy.deepcopy(opt.state_dict()); losses=[]
        for ids in torch.randperm(len(action),device=action.device).split(batch):
            f=feature[ids]; means=model.controller(f);v=model.critic(f).squeeze(-1)
            dist=Normal(means,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False)
            ratio=(dist.log_prob(action[ids]).sum(-1)-old[ids]).exp()
            loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.88,1.12)*adv[ids]).mean()+.4*(v-target[ids]).square().mean()+.90*(means-ref[ids]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.7,error_if_nonfinite=True);opt.step();losses.append(loss.detach())
        kl,clip=cached_policy_metrics(model,feature,action,old,.12,batch).tolist()
        if not math.isfinite(kl) or kl>.02:
            model.load_state_dict(weights);opt.load_state_dict(opt_state)
            for group in opt.param_groups:group['lr']=max(2e-6,group['lr']*.5)
            rejected+=1;break
        accepted+=1;loss_value=float(torch.stack(losses).mean())
        if kl>=.015:break
    kl,clip=cached_policy_metrics(model,feature,action,old,.12,batch).tolist()
    return loss_value,kl,clip,accepted,rejected

def replay(shards,n,train,generator):
    ids_index=1 if train else 2
    weights=torch.tensor([len(s[ids_index]) for s in shards],dtype=torch.float64)
    picks=torch.multinomial(weights,n,replacement=True,generator=generator)
    rows={k:[] for k in KEYS}
    for i,(d,tr,va) in enumerate(shards):
        count=int((picks==i).sum());ids=(tr if train else va)
        if count:
            selected=ids[torch.randint(len(ids),(count,),generator=generator)]
            for k in KEYS:rows[k].append(d[k][selected])
    return {k:torch.cat(v) for k,v in rows.items()}

def subset(d,ids):return {k:v[ids] for k,v in d.items()}
def val(model,d,device,batch):
    ids=torch.arange(len(d['state']));return validation(model,[(d,ids[:0],ids)],device,batch)

def train_observer(model,opt,schedule,d,hold,shards,fixed_val,device,seed,epochs):
    train=subset(d,~hold); online_val=subset(d,hold)
    if not len(train['state']) or not len(online_val['state']):raise RuntimeError('Missing online train/validation samples')
    rng=torch.Generator().manual_seed(seed)
    old=replay(shards,len(train['state']),True,rng)
    mixed={k:torch.cat((train[k],old[k])) for k in KEYS}
    model.eval();before=val(model,fixed_val,device,schedule.batch);before_online=val(model,online_val,device,schedule.batch)
    weights=cpu_weights(model); opt_state=copy.deepcopy(opt.state_dict()); total=0.;processed=0
    used_batch=schedule.batch;used_lr=schedule.lr
    model.train().requires_grad_(True)
    for _ in range(epochs):
        for ids in torch.randperm(len(mixed['state']),generator=rng).split(used_batch):
            opt.zero_grad(set_to_none=True);loss,*_=batch_loss(model,mixed,ids,device)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Observer loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(ids);processed+=len(ids)
    model.eval().requires_grad_(False)
    after=val(model,fixed_val,device,used_batch);after_online=val(model,online_val,device,used_batch)
    # Paired validation on identical samples; guard against forgetting and drift.
    rejected=after['loss']>before['loss']+.0005 or after_online['loss']>before_online['loss']+.0005
    if rejected:
        model.load_state_dict(weights);opt.load_state_dict(opt_state);after=before;after_online=before_online
    event=schedule.step(after['loss'])
    return dict(after,train_loss=total/max(1,processed),online_loss=after_online['loss'],online_joint_mae_deg=after_online['joint_mae_deg'],online_velocity_mae=after_online['joint_velocity_mae_rad_s'],online_samples=len(d['state']),replay_samples=len(old['state']),observer_rejected=bool(rejected),batch_size=used_batch,learning_rate=used_lr,next_batch_size=schedule.batch,next_learning_rate=schedule.lr,schedule_event=event)

def actor_payload(model):return dict(schema='kkwak-latent-24-direct-8-v1',context_fraction=model.context_fraction,policy=cpu_weights(model))
def observer_payload(model,actor_sha):return dict(schema='kkwak-camera-physics-residual-v6',width=model.width,model=cpu_weights(model),actor_sha256=actor_sha)

def export_pair(path,actor,observer):
    path.mkdir(parents=True,exist_ok=True)
    atomic_torch(path/'actor.pt',actor)
    atomic_torch(path/'observer.pt',dict(observer,actor_sha256=sha(path/'actor.pt')))
    atomic_json(path/'pair.json',dict(actor_sha256=sha(path/'actor.pt'),observer_sha256=sha(path/'observer.pt'),deployment_approved=False))

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--observer',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--worlds',type=int,default=6000)
    p.add_argument('--steps',type=int,default=10_000_000,help='cumulative joint transitions; rounded to full worlds')
    p.add_argument('--rollout',type=int,default=64);p.add_argument('--ppo-batch',type=int,default=512);p.add_argument('--ppo-epochs',type=int,default=2)
    p.add_argument('--observer-batch',type=int,default=2048);p.add_argument('--observer-epochs',type=int,default=1)
    p.add_argument('--observer-stride',type=int,default=4);p.add_argument('--seed',type=int,default=821033)
    p.add_argument('--resume',action='store_true');p.add_argument('--export-only',action='store_true')
    p.add_argument('--min-ppo-batch',type=int,default=128);p.add_argument('--eval-every',type=int,default=5_000_000);p.add_argument('--eval-seeds',type=int,default=3)
    p.add_argument('--upgrade',action='store_true',help='allow v1 trainer migration with unchanged dataset/physics');p.add_argument('--recovery',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--fresh-env',action='store_true');p.add_argument('--probe',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.eval_every<0 or a.eval_seeds<1 or a.min_ppo_batch<1 or a.min_ppo_batch>a.ppo_batch:p.error('invalid evaluation or PPO batch settings')
    if min(a.worlds,a.steps,a.rollout,a.ppo_batch,a.ppo_epochs,a.observer_batch,a.observer_epochs,a.observer_stride)<1 or a.rollout<8 or a.worlds<16 or a.worlds%8:p.error('worlds must be >=16, divisible by 8, positive counts required')
    setup_env();torch.set_num_threads(1)
    from .latent_control import load_policy
    from .camera_observer import load_observer,HybridCameraObserver
    dataset=a.dataset.resolve();output=a.output.resolve();teacher=dataset/'teacher_actor.pt'
    manifest_sha=sha(dataset/'manifest.json');teacher_sha=sha(teacher);source_sha=sha(a.observer)
    config=dict(worlds=a.worlds,rollout=a.rollout,ppo_batch=a.ppo_batch,ppo_epochs=a.ppo_epochs,observer_batch=a.observer_batch,observer_epochs=a.observer_epochs,observer_stride=a.observer_stride,seed=a.seed,manifest_sha=manifest_sha,teacher_sha=teacher_sha,source_observer_sha=source_sha,physics_sha=sha(Path(__file__).with_name('warp_latent_routes.py')),trainer_sha=sha(Path(__file__)))
    config.update(min_ppo_batch=a.min_ppo_batch,eval_every=a.eval_every,eval_seeds=a.eval_seeds)
    latest=output/'checkpoint.pt';ck=None
    if a.resume or a.export_only:
        ck=torch.load(latest,weights_only=True,map_location='cpu')
        if ck['schema']!=SCHEMA:raise ValueError('wrong checkpoint schema')
        if a.export_only:
            export_pair(output/'latest_pair',ck['actor'],ck['observer']);print('Exported latest complete pair');return
        if ck['config']!=config:
            allowed=set()
            if a.upgrade:
                allowed.add('trainer_sha')
                allowed.update(k for k in ('min_ppo_batch','eval_every','eval_seeds') if k not in ck['config'])
            if a.recovery:allowed.update(('worlds','ppo_batch','observer_batch'))
            diff={k for k in set(ck['config'])|set(config) if ck['config'].get(k)!=config.get(k)}
            if diff-allowed:raise ValueError(f'incompatible resume settings: {sorted(diff-allowed)}')
    elif output.exists() and any(output.iterdir()) and not (a.recovery and all(x.name in ('status.json','snapshots') for x in output.iterdir())):raise FileExistsError('new run needs empty output folder or --resume')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; run 1_SETUP_GPU.bat')
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.cuda.set_stream(torch.cuda.Stream(device=device))
    from .warp_latent_routes import WarpRoutes
    _,shards=open_dataset(dataset)
    fixed_val=replay(shards,16384,False,torch.Generator().manual_seed(a.seed+17))
    anchor=load_policy(teacher).to(device).eval().requires_grad_(False);actor=load_policy(teacher).to(device).eval()
    opt=torch.optim.AdamW(freeze_representation(actor),lr=2e-5)
    observer=load_observer(a.observer,teacher,device=device)
    if not isinstance(observer,HybridCameraObserver):raise ValueError('Hybrid V6 observer required')
    observer.requires_grad_(False);oopt=torch.optim.AdamW(observer.parameters(),lr=1e-5)
    schedule=AdaptiveSchedule(oopt,dict(batch_size=a.observer_batch,min_batch_size=min(512,a.observer_batch),lr=1e-5,min_lr=1e-6,batch_patience=5,lr_patience=5,batch_factor=.5,lr_factor=.5,plateau_threshold=1e-5,save_every=10))
    actor_schedule=AdaptiveSchedule(opt,dict(batch_size=a.ppo_batch,min_batch_size=a.min_ppo_batch,lr=2e-5,min_lr=2e-6,batch_patience=3,lr_patience=3,batch_factor=.5,lr_factor=.5,plateau_threshold=.001,save_every=10))
    consumed=update=0;rows=[];orows=[];best=None;best_weights=None;resume_payload=None
    independent={};best_observer=None;eval_rows=[];env_seed=a.seed;last_eval=-1;last_eval_attempt=-1
    if ck:
        actor.load_state_dict(ck['actor']['policy']);observer.load_state_dict(ck['observer']['model']);opt.load_state_dict(ck['actor_optimizer']);oopt.load_state_dict(ck['observer_optimizer']);schedule.load_state_dict(ck['schedule']);consumed=ck['transitions'];update=ck['update'];rows=ck['rows'];orows=ck['observer_rows'];best=ck['best'];best_weights=ck.get('best_weights');resume_payload=ck
        if 'actor_schedule' in ck:actor_schedule.load_state_dict(ck['actor_schedule'])
        if a.recovery:
            actor_schedule.batch=min(actor_schedule.batch,a.ppo_batch);schedule.batch=min(schedule.batch,a.observer_batch)
        independent=ck.get('independent',{});best_observer=ck.get('best_observer');eval_rows=ck.get('eval_rows',[]);last_eval=ck.get('last_eval',-1);last_eval_attempt=ck.get('last_eval_attempt',last_eval)
        saved=ck.get('environment');env_seed=saved['env_seed'] if saved and saved['worlds']==a.worlds and not a.fresh_env else a.seed+update
        export_pair(output/'latest_pair',ck['actor'],ck['observer']);del ck
        print(f'RESUME {consumed:,} transitions',flush=True)
    if a.steps<consumed:raise ValueError('target below checkpoint')
    output.mkdir(parents=True,exist_ok=True);(output/'snapshots').mkdir(exist_ok=True)
    torch.manual_seed(a.seed+update)
    env=WarpRoutes(a.worlds,str(device),env_seed,use_graph=False,physics_backend='eager',clean_training_link=True,map_bank_size=4096)
    collector=Collector(env,observer,a.seed+update+200,a.observer_stride)
    saved=resume_payload.get('environment') if resume_payload else None
    if saved and saved['worlds']==a.worlds and not a.fresh_env:
        restore(collector,saved);print('Restored physical/task/camera state; solver internals not bitwise guaranteed',flush=True)
    elif resume_payload:print('Fresh physical episodes: legacy checkpoint, changed worlds or --fresh-env',flush=True)
    status=dict(status='running',mode='gpu_joint',gpu_output=str(output),deployment_approved=False)
    telemetry_json(output/'status.json',status)
    def publish(payload):
        export_pair(output/'latest_pair',payload['actor'],payload['observer'])
        end=payload['transitions'];before=payload['previous_transitions']
        for milestone in milestones(before,end):
            folder=output/'snapshots'/f'step_{milestone:09d}';folder.mkdir(exist_ok=True)
            if (folder/'snapshot.json').exists():continue
            atomic_torch(folder/'checkpoint.pt',payload)
            export_pair(folder,payload['actor'],payload['observer'])
            atomic_json(folder/'snapshot.json',dict(milestone=milestone,actual_transitions=end))
        if payload['best'] is not None:
            folder=output/'best_training_pair'; marker=folder/'score.json'
            existing=json.loads(marker.read_text()) if marker.exists() else None
            if existing!=payload['best']:
                export_pair(folder,*payload['best_weights']);atomic_json(marker,payload['best'])
        for key,entry in payload.get('independent',{}).items():
            folder=output/('best_evaluation_pair' if key=='C_v6_camera' else 'best_actor_oracle');folder.mkdir(exist_ok=True)
            marker=folder/'score.json';old=json.loads(marker.read_text()) if marker.exists() else None
            if old!=entry['meta']:
                if key=='C_v6_camera':export_pair(folder,*entry['weights'])
                else:atomic_torch(folder/'actor.pt',entry['weights'][0])
                atomic_json(marker,entry['meta'])
        bo=payload.get('best_observer')
        if bo is not None:
            folder=output/'best_observer_validation';folder.mkdir(exist_ok=True);marker=folder/'score.json'
            if not marker.exists() or json.loads(marker.read_text())!=bo['meta']:
                export_pair(folder,*bo['weights']);atomic_json(marker,bo['meta'])
        telemetry_log(output/'joint_evaluations.jsonl',payload.get('eval_rows',[]))
        telemetry_log(output/'training.jsonl',payload['rows']);telemetry_log(output/'observer_joint.jsonl',payload['observer_rows'])
    def save(before):
        payload=dict(schema=SCHEMA,config=config,transitions=consumed,previous_transitions=before,update=update,actor=actor_payload(actor),observer=observer_payload(observer,teacher_sha),actor_optimizer=opt.state_dict(),observer_optimizer=oopt.state_dict(),schedule=schedule.state_dict(),rows=rows,observer_rows=orows,best=best,best_weights=best_weights,actor_schedule=actor_schedule.state_dict(),independent=independent,best_observer=best_observer,eval_rows=eval_rows,last_eval=last_eval,last_eval_attempt=last_eval_attempt,environment=capture(collector,env_seed))
        atomic_torch(latest,payload)
        publish(payload)
    if resume_payload is not None:publish(resume_payload);del resume_payload
    elif not latest.exists():save(0)
    if best_observer is None:
        baseline=val(observer,fixed_val,device,schedule.batch)
        best_observer=dict(meta=dict(loss=baseline['loss'],transitions=consumed,criterion='fixed original dataset validation',deployment_approved=False),weights=(actor_payload(actor),observer_payload(observer,teacher_sha)))
    stage='collect'
    def evaluate_current():
        nonlocal last_eval,last_eval_attempt
        last_eval_attempt=consumed
        telemetry_json(output/'status.json',dict(status, status='evaluating'))
        folder=output/'evaluations';folder.mkdir(exist_ok=True);report=folder/f'step_{consumed:09d}.json'
        # Evaluation is CPU-only in a separate process. No change to train RNG/model.
        cmd=[sys.executable,'-m','maps_p1_mujoco.joint_independent_eval','--pair',str(output/'latest_pair'),'--output',str(report),'--seeds',str(a.eval_seeds),'--transitions',str(consumed)]
        if subprocess.run(cmd).returncode:
            print('WARNING: independent evaluation failed; training checkpoint retained',flush=True);save(consumed);telemetry_json(output/'status.json',status);return
        data=json.loads(report.read_text());last_eval=consumed
        if data['actor_sha256']!=sha(output/'latest_pair'/'actor.pt') or data['observer_sha256']!=sha(output/'latest_pair'/'observer.pt'):raise ValueError('evaluation pair hash mismatch')
        for key,metric in data['scores'].items():
            meta=dict(metric,transitions=consumed,seeds=a.eval_seeds,criterion=key,actor_sha256=data['actor_sha256'],observer_sha256=data['observer_sha256'])
            if key not in independent or tuple(metric['score'])>tuple(independent[key]['meta']['score']):independent[key]=dict(meta=meta,weights=(actor_payload(actor),observer_payload(observer,teacher_sha)))
        camera=data['scores']['C_v6_camera']['score'];event=actor_schedule.step(-camera[0]-.1*camera[1]-.05*camera[2]-.0001*camera[3])
        eval_rows.append(dict(transitions=consumed,actor_schedule_event=event,actor_batch=actor_schedule.batch,actor_lr=actor_schedule.lr,pair_success=data['scores']['C_v6_camera']['score'][0],oracle_success=data['scores']['B_v6_oracle']['score'][0]))
        telemetry_json(output/'evaluation.json',data);save(consumed);telemetry_json(output/'status.json',status)
    try:
        if not a.probe and a.eval_every and last_eval_attempt<0:
            stage='evaluation';evaluate_current()
        while consumed<a.steps:
            start=time.perf_counter();count=min(a.rollout,max(8,math.ceil((a.steps-consumed)/a.worlds)));before=consumed
            stage='collect';batches,d,hold,stats,reward=collector.collect(actor,count)
            finished,success,touched,early,outside,invalid,valid=stats;n=count*a.worlds
            # Save the actual pair that produced this rollout, not the post-update weights.
            if finished>=100:
                score=(success/finished,-early/n,-touched/n,reward)
                if best is None or score>tuple(best['score']):
                    best=dict(score=list(score),evaluated_transitions=before,episodes=int(finished),criterion='stochastic training rollout; not held-out')
                    best_weights=(actor_payload(actor),observer_payload(observer,teacher_sha))
            stage='ppo';used_actor_batch=actor_schedule.batch;pl,kl,clip,accepted,rejected=ppo(actor,anchor,opt,batches,a.ppo_epochs,used_actor_batch);del batches
            stage='observer';obs=train_observer(observer,oopt,schedule,d,hold,shards,fixed_val,device,a.seed+update+300,a.observer_epochs)
            del d,hold;collector.invalidate_estimates();collector.refresh_features(actor)
            stage='save'
            consumed+=n;update+=1
            if best_observer is None or obs['loss']<best_observer['meta']['loss']:
                best_observer=dict(meta=dict(loss=obs['loss'],transitions=consumed,criterion='fixed original dataset validation',deployment_approved=False),weights=(actor_payload(actor),observer_payload(observer,teacher_sha)))
            free,total=torch.cuda.mem_get_info(device);seconds=time.perf_counter()-start
            row=dict(update=update,transitions=consumed,worlds=a.worlds,reward=reward,episodes=int(finished),successes=int(success),foot_contact_ratio=touched/n,early_green=int(early),out_of_bounds=int(outside),camera_invalid_fraction=invalid/n,policy_samples=int(valid),approx_kl=kl,clip_fraction=clip,accepted_ppo_epochs=accepted,rejected_ppo_epochs=rejected,learning_rate=opt.param_groups[0]['lr'],actor_batch=used_actor_batch,actor_next_batch=actor_schedule.batch,actor_schedule_event=eval_rows[-1]['actor_schedule_event'] if eval_rows else 'none',transitions_per_second=n/seconds,total_gpu_used_mib=(total-free)//1048576,total_gpu_mib=total//1048576,network_profile='no_network_v1',physics_backend='eager',ppo_loss=pl,observer_loss=obs['loss'],observer_online_loss=obs['online_loss'],observer_batch=obs['next_batch_size'],observer_lr=obs['next_learning_rate'])
            obs.update(observer_epoch=update,transitions=consumed,seconds=seconds);rows.append(row);orows.append(obs)
            save(before);print(json.dumps(row),flush=True);print(json.dumps(obs),flush=True)
            if not a.probe and a.eval_every and (consumed//a.eval_every>last_eval_attempt//a.eval_every or consumed>=a.steps):
                stage='evaluation';evaluate_current()
        status['status']='complete';telemetry_json(output/'status.json',status)
    except KeyboardInterrupt:
        status['status']='interrupted';telemetry_json(output/'status.json',status);print('Resume from last committed pair. Partial update discarded.',flush=True);raise SystemExit(130)
    except Exception as exc:
        status.update(status='failed',error=str(exc));telemetry_json(output/'status.json',status)
        if is_oom(exc):
            atomic_json(output.parent/(output.name+'.oom.json'),dict(stage=stage,worlds=a.worlds,ppo_batch=actor_schedule.batch,observer_batch=schedule.batch,error=str(exc)))
            raise SystemExit(75) from exc
        raise

if __name__=='__main__':main()
