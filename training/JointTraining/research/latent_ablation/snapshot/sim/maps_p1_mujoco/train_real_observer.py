"""Train a deployment-compatible Observer with causal camera+ACK inputs, not oracle inputs.
Truth is used only as supervised target and teacher policy during collection.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .latent_control import DirectPlant,load_policy
from .realism import Realism,CameraStream,VERSION
from .training_link import training_profile
from .camera_observer import CameraObserver,CameraHistory,PosePacket,relative_pose,camera_scene,actor_digest,SCHEMA,load_observer,HybridCameraObserver,HYBRID_SCHEMA
from .diverse_layouts import make_bank
from observed_route import waypoint_reached

def collect(actor,seed,episodes,steps,observer=None):
    layouts=make_bank(max(8,((episodes+7)//8)*8),seed)
    rows=[]
    for i in range(episodes):
        layout=layouts[i]; route=layout.route; red=layout.red
        profile=training_profile(seed+i); plant=DirectPlant(legacy=False,seed=seed+i,realism=profile)
        rng=np.random.default_rng(seed+i+100)
        yaw=rng.uniform(-np.pi,np.pi)
        plant.reset_direct(x=route[0,0],y=route[0,1],yaw=yaw)
        stream=CameraStream(profile,seed+i+200); hist=CameraHistory(); idx=1
        controller=None
        if observer is not None:
            from .camera_observer import ObserverController
            controller=ObserverController(observer,actor,max_age_s=.18)
        for _ in range(steps):
            now=plant.elapsed_s; pose=plant.body_pose(); p=stream.update(now,pose)
            packet=None if p is None else PosePacket(p[0],*p[1])
            sample=hist.update(now,plant.previous,packet)
            if sample is not None and sample.age_s<=.18:
                rows.append((sample.sequence,sample.extrapolation,plant.sensor_vector(),relative_pose(pose,sample.anchor),i))
            with torch.inference_mode():
                if controller is None:
                    action=actor(torch.tensor(np.asarray(plant.sensor_history)[None]),torch.tensor(camera_scene(pose,route,idx,red)[None]))[0][0].numpy()
                else:
                    est=controller.estimate(now,plant.previous,packet)
                    action=plant.previous.copy() if est is None else controller.policy(est[0],route,idx,red)
            if sample is None or sample.age_s>.18: action=plant.previous.copy()
            else: action=np.clip(action+rng.normal(0,.05,8),-1,1)
            plant.direct_step(action)
            if plant.last['fallen'] or plant.link_failed: break
            reached=np.linalg.norm(plant.body_pose()[:2]-route[idx])<.04 if controller is None else (est is not None and packet is not None and waypoint_reached(route,idx,est[0],[packet.x_m,packet.y_m,packet.yaw_rad]))
            if reached:
                idx+=1
                if idx==len(route): break
        if (i+1)%8==0: print(f'Observer collection {i+1}/{episodes}: {len(rows)} samples',flush=True)
    if not rows: raise RuntimeError('No valid camera samples')
    seq,ext,state,pose,episode=zip(*rows)
    return [torch.tensor(np.asarray(x),dtype=torch.float32) for x in (seq,ext,state,pose)],np.asarray(episode)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--actor',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=64); p.add_argument('--steps',type=int,default=240); p.add_argument('--epochs',type=int,default=20); p.add_argument('--seed',type=int,default=82144); p.add_argument('--initial-observer',type=Path); p.add_argument('--transfer-source-actor',type=Path,help="explicit old actor hash to validate warm-start observer"); p.add_argument('--observer-kind',choices=['gru','hybrid'],default='hybrid')
    a=p.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed)
    if a.episodes<8 or min(a.steps,a.epochs)<1: p.error('at least 8 episodes; positive steps and epochs')
    if a.output.exists(): p.error('output already exists; choose a new path')
    actor=load_policy(a.actor); initial=load_observer(a.initial_observer,a.transfer_source_actor or a.actor) if a.initial_observer else None
    data,episodes=collect(actor,a.seed,a.episodes,a.steps,initial)
    cut=int(a.episodes*.8); train=torch.from_numpy(np.flatnonzero(episodes<cut)); valid=torch.from_numpy(np.flatnonzero(episodes>=cut))
    if not len(train) or not len(valid): raise RuntimeError('Insufficient train/validation episodes')
    if a.observer_kind=='hybrid':
        model=HybridCameraObserver(initial.width if initial is not None else 96)
        if initial is not None: model.load_state_dict(initial.state_dict(),strict=False)
    else:
        model=CameraObserver(initial.width if initial is not None else 96)
        if initial is not None: model.load_state_dict(initial.state_dict(),strict=False)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    def loss(ids):
        seq,ext,state,pose=[x[ids] for x in data]; pred,offset,logits=model(seq,ext)
        l1=torch.nn.functional.smooth_l1_loss(pred,state); l2=torch.nn.functional.smooth_l1_loss(offset,pose)
        contact=torch.nn.functional.binary_cross_entropy_with_logits(logits,state[:,33:37]); uncertainty=0.
        if isinstance(model,HybridCameraObserver):
            lv=model.last_logvar
            uncertainty=.02*(torch.exp(-lv)*(pred[:,:16]-state[:,:16]).square()+lv).mean()
        return l1+l2+.15*contact+uncertainty
    best=float('inf'); best_state=None; logs=[]
    for epoch in range(a.epochs):
        model.train()
        for ids in train[torch.randperm(len(train))].split(256):
            opt.zero_grad(); l=loss(ids); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        model.eval()
        with torch.no_grad():
            v=sum(float(loss(ids))*len(ids) for ids in valid.split(256))/len(valid)
        logs.append(v); print(f'epoch {epoch+1}: validation={v:.6f}',flush=True)
        # Live supervised validation metrics; sample-weighted, bounded batches.
        with torch.no_grad():
            qsum=vsum=0.; tp=fp=fn=0
            for ids in valid.split(256):
                seq,ext,target,_=[x[ids] for x in data]; pred,_,_=model(seq,ext)
                qsum+=float(((pred[:,:8]-target[:,:8]).abs()*torch.tensor([50]*4+[48]*4)).sum())
                vsum+=float((pred[:,8:16]-target[:,8:16]).abs().sum())*10
                hit=pred[:,33:37]>.5; truth=target[:,33:37]>.5
                tp+=int((hit&truth).sum());fp+=int((hit&~truth).sum());fn+=int((~hit&truth).sum())
            print(json.dumps(dict(observer_epoch=epoch+1,loss=v,joint_mae_deg=qsum/(8*len(valid)),joint_velocity_mae_rad_s=vsum/(8*len(valid)),contact_f1=2*tp/max(1,2*tp+fp+fn))),flush=True)
        if not np.isfinite(v): raise FloatingPointError('nonfinite observer validation')
        if v<best: best=v; best_state={k:x.detach().clone() for k,x in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred,offset,_=model(data[0][valid],data[1][valid]); target=data[2][valid]; delta=(offset-data[3][valid]);
        metrics=dict(validation_loss=best,xy_mae_m=float(delta[:,:2].abs().mean()*.1),yaw_mae_deg=float(torch.rad2deg(delta[:,2].abs()).mean()),joint_mae_deg=float(((pred[:,:8]-target[:,:8]).abs()*torch.tensor([50]*4+[48]*4)).mean()),contact_accuracy=float(((pred[:,33:37]>.5)==(target[:,33:37]>.5)).float().mean()))
        # Additional observable supervised metrics; no real joint labels available.
        hit=(pred[:,33:37]>.5); truth=(target[:,33:37]>.5); tp=(hit&truth).sum(); fp=(hit&~truth).sum(); fn=(~hit&truth).sum()
        metrics.update(joint_velocity_mae_rad_s=float((pred[:,8:16]-target[:,8:16]).abs().mean()*10),contact_f1=float(2*tp/(2*tp+fp+fn).clamp(min=1)))
        if isinstance(model,HybridCameraObserver): metrics['joint_std_mean_normalized']=float(torch.exp(.5*model.last_logvar).mean())
    a.output.parent.mkdir(parents=True,exist_ok=True); tmp=a.output.with_suffix('.tmp'); torch.save(dict(schema=HYBRID_SCHEMA if isinstance(model,HybridCameraObserver) else SCHEMA,actor_sha256=actor_digest(a.actor),width=model.width,model=best_state),tmp);tmp.replace(a.output)
    a.output.with_suffix('.json').write_text(json.dumps(dict(version=VERSION,train_samples=len(train),validation_samples=len(valid),metrics=metrics,loss=logs,synthetic_only=True),indent=2)); print(metrics)
if __name__=='__main__': main()
