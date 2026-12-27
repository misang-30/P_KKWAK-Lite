"""Batched, causal camera history and fixed-teacher Warp dataset collection.
No camera pixels; matches the clean-link CPU observer's 40-ms sampled XY/yaw model.
Never feeds true pose or joint state to the observer input, except through the
simulated camera measurement. Truth labels are kept separately.
"""
import math
import time
import torch

DT = .04

def relative(pose, anchor):
    d = pose[..., :2] - anchor[..., :2]
    x,y = d.unbind(-1)
    c,s = anchor[...,2].cos(),anchor[...,2].sin()
    yaw = torch.remainder(pose[...,2]-anchor[...,2]+math.pi,2*math.pi)-math.pi
    return torch.stack(((c*x+s*y)*10,(-s*x+c*y)*10,yaw),-1)

class BatchedCameraHistory:
    """Same anchor, age, freshness and four-packet regression as CameraHistory.
    Each slot represents one episode. Never reuse the slot's history after reset.
    """
    def __init__(self, worlds, device, pending_slots=16):
        self.device=torch.device(device); self.n=worlds; self.slots=pending_slots
        self.ids=torch.arange(worlds,device=device)
        self.pending_pose=torch.zeros(worlds,pending_slots,3,device=device)
        self.pending_tick=torch.full((worlds,pending_slots),-1,dtype=torch.long,device=device)
        self.pending_delivery=torch.full_like(self.pending_tick,-1)
        self.packet_pose=torch.zeros(worlds,4,3,device=device)
        self.packet_tick=torch.full((worlds,4),-1,dtype=torch.long,device=device)
        self.row_pose=torch.zeros(worlds,12,3,device=device)
        self.row_meta=torch.zeros(worlds,12,3,device=device)
        self.row_action=torch.zeros(worlds,12,8,device=device)
        self.row_valid=torch.zeros(worlds,12,dtype=torch.bool,device=device)
        self.overflow=torch.zeros((),dtype=torch.bool,device=device)

    def update(self,tick,measurement,delay_s,previous):
        # The CPU stream samples once at each available 40-ms state, with 30-Hz
        # capture scheduling. Deliver only captures whose modeled delay elapsed.
        k=tick%self.slots
        self.overflow |= (self.pending_tick[:,k]>=0).any()
        self.pending_pose[:,k]=measurement
        self.pending_tick[:,k]=tick
        self.pending_delivery[:,k]=tick+torch.ceil(delay_s.clamp_min(.005)/DT-1e-7).long().clamp_min(1)
        ready=(self.pending_tick>=0)&(self.pending_delivery<=tick)
        latest,slot=self.pending_tick.masked_fill(~ready,-1).max(1)
        fresh=latest>self.packet_tick[:,-1]
        new_pose=self.pending_pose[self.ids,slot]
        self.packet_pose=torch.where(fresh[:,None,None],torch.cat((self.packet_pose[:,1:],new_pose[:,None]),1),self.packet_pose)
        self.packet_tick=torch.where(fresh[:,None],torch.cat((self.packet_tick[:,1:],latest[:,None]),1),self.packet_tick)
        self.pending_tick.masked_fill_(ready,-1)
        anchor=self.packet_pose[:,-1]; capture=self.packet_tick[:,-1]
        valid=capture>=0; age=(tick-capture).float()*DT
        meta=torch.stack(((age/.20).clamp(max=3),fresh.float(),torch.ones_like(age)),1)
        self.row_pose=torch.cat((self.row_pose[:,1:],anchor[:,None]),1)
        self.row_meta=torch.cat((self.row_meta[:,1:],meta[:,None]),1)
        self.row_action=torch.cat((self.row_action[:,1:],previous[:,None]),1)
        self.row_valid=torch.cat((self.row_valid[:,1:],valid[:,None]),1)
        rel=relative(self.row_pose,anchor[:,None]); y=rel[...,2]
        seq=torch.cat((rel[...,:2],y.sin()[...,None],y.cos()[...,None],self.row_meta,self.row_action),-1)
        seq=seq.masked_fill(~self.row_valid[...,None],0.)
        packet_valid=self.packet_tick>=0
        t=(self.packet_tick-capture[:,None]).float()*DT
        center=t-(t*packet_valid).sum(1,keepdim=True)/packet_valid.sum(1,keepdim=True).clamp_min(1)
        center=center*packet_valid
        p=relative(self.packet_pose,anchor[:,None])
        velocity=(center[...,None]*p).sum(1)/(center.square().sum(1,keepdim=True)+1e-9)
        limit=velocity.new_tensor([4.5,4.5,7.])
        ext=velocity.clamp(-limit,limit)*age.clamp(max=.24)[:,None]
        return seq,ext,anchor,valid&(age<=.1800001)

@torch.no_grad()
def collect_gpu(actor_path,worlds,steps,seed,device='cuda:0',stride=1):
    # Import engine only during sampling, not fitting or history unit tests.
    from .latent_control import load_policy
    from .warp_latent_routes import WarpRoutes
    from .training_link import training_profile
    from .hybrid_observer import joint_prior
    device=torch.device(device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('GPU sampling requires CUDA; run 1_SETUP_GPU.bat')
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream(device=device))
    actor=load_policy(actor_path).to(device).eval().requires_grad_(False)
    env=WarpRoutes(worlds,str(device),seed,use_graph=False,map_bank_size=worlds,
                   clean_training_link=True,physics_backend='eager')
    # Sample the existing clean-link camera parameters once per episode. The
    # physics randomization is the actual GPU teacher's, not the CPU plant's.
    profiles=[training_profile(seed+i) for i in range(worlds)]
    noise=torch.tensor([[p.camera_xy_noise_m,p.camera_xy_noise_m,math.radians(p.camera_yaw_noise_deg)] for p in profiles],device=device)
    bias=torch.tensor([[*p.camera_bias_m,math.radians(p.camera_yaw_bias_deg)] for p in profiles],device=device)
    latency=torch.tensor([p.camera_latency_s for p in profiles],device=device)
    gen=torch.Generator(device=device).manual_seed(seed+200)
    history=BatchedCameraHistory(worlds,device)
    active=torch.ones(worlds,dtype=torch.bool,device=device)
    rows={k:[] for k in ('sequence','extrapolation','state','pose','prior','episode')}
    count=0; start=time.perf_counter()
    for tick in range(steps):
        obs,tokens=env.inputs(); state=obs[:,-1]
        truth=torch.cat((env.position,env.yaw[:,None]),1)
        measured=truth+torch.randn((worlds,3),device=device,generator=gen)*noise+bias
        delay=latency+torch.randn(worlds,device=device,generator=gen)*.012
        seq,ext,anchor,valid=history.update(tick,measured,delay,env.previous)
        valid &= active
        if tick%stride==0:
            ids=valid.nonzero().flatten()
            if len(ids):
                q=seq[ids]
                values=(q,ext[ids],state[ids],relative(truth[ids],anchor[ids]),joint_prior(q),ids)
                for key,value in zip(rows,values): rows[key].append(value.detach().cpu())
                count+=len(ids)
        action=actor(obs,tokens)[0]
        action=(action+torch.randn(action.shape,device=device,generator=gen)*.05).clamp(-1,1)
        action=torch.where(valid[:,None],action,env.previous)
        _,done,_,_=env.step(action)
        # WarpRoutes resets done worlds automatically. Only the first episode in
        # each slot is retained, so camera/label sequences never cross resets.
        active &= ~done
        if tick%16==15 or tick+1==steps:
            if env.capacity_failures(): raise RuntimeError('Warp capacity overflow; invalid sampling, reduce worlds or investigate capacity')
            left=int(active.sum().item())
            print(f'GPU SAMPLE tick {tick+1}/{steps} | active {left}/{worlds} | {count:,} samples | {count/max(.001,time.perf_counter()-start):,.0f} samples/s',flush=True)
            if not left: break
    if env.capacity_failures() or bool(history.overflow.item()):
        raise RuntimeError('physics or camera queue overflow; shard not saved')
    if not count: raise RuntimeError('no valid camera samples')
    return {key:torch.cat(value,0) for key,value in rows.items()}
