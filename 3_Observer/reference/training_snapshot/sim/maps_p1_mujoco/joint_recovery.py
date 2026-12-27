"""Explicit recovery state for the eager V6 engine (not a bitwise solver snapshot)."""
import torch

# Dynamic tensors owned by WarpRoutes, excluding immutable tables and aliases.
ENV_FIELDS='qpos qvel ctrl sensor cvel xipos com friction force previous motor_torque motor_speed motor_strength motor_deadband bus_voltage applied_force speed_limit zero_offset play_width play_target bad_link base_drop burst_start wall_elapsed wall_age accepted_deg link_age link_failed history position yaw index elapsed age unstable_steps unstable_s route red grid visited family last_family last_early last_outside length red_count next_layout layout_id waypoint_transitions warp_targets warp_flags warp_touches overflow'.split()
CAM_FIELDS='pending_pose pending_tick pending_delivery packet_pose packet_tick row_pose row_meta row_action row_valid overflow noise bias latency'.split()

def take(obj,names):
    return {k:getattr(obj,k).detach().cpu().clone() for k in names if isinstance(getattr(obj,k,None),torch.Tensor)}

def put(obj,values):
    for k,v in values.items():
        dst=getattr(obj,k); dst.copy_(v.to(dst.device))

def tree_cpu(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,tuple):return tuple(tree_cpu(v) for v in x)
    if isinstance(x,list):return [tree_cpu(v) for v in x]
    return x

def tree_device(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if isinstance(x,tuple):return tuple(tree_device(v,device) for v in x)
    if isinstance(x,list):return [tree_device(v,device) for v in x]
    return x

def capture(collector,env_seed):
    e=collector.env;c=collector.camera
    engine={}
    if hasattr(e,'data'):
        import warp as wp
        for k in ('time','act','qacc','qacc_warmstart','qfrc_applied','xfrc_applied'):
            v=getattr(e.data,k,None)
            if isinstance(v,wp.array):engine[k]=wp.to_torch(v).detach().cpu().clone()
    return dict(version=1,worlds=e.worlds,env_seed=env_seed,env=take(e,ENV_FIELDS),engine=engine,env_rng=e.rng.get_state().cpu() if hasattr(e,'rng') else None, camera=take(c,CAM_FIELDS),camera_rng=c.rng.get_state().cpu(),tick=collector.tick,history=collector.history.cpu().clone(),ready=collector.ready.cpu().clone(),cached=tree_cpu(collector.cached),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(e.device).cpu() if torch.device(e.device).type=='cuda' else None,last_duration=getattr(e,'last_duration',.04))

@torch.no_grad()
def restore(collector,s):
    e=collector.env;c=collector.camera
    if s['version']!=1 or s['worlds']!=e.worlds:raise ValueError('incompatible environment snapshot')
    put(e,s['env']);put(c,s['camera']);e.last_duration=s['last_duration']
    if s['engine']:
        import warp as wp
        for k,v in s['engine'].items():
            dst=wp.to_torch(getattr(e.data,k));dst.copy_(v.to(dst.device))
    if s['env_rng'] is not None:e.rng.set_state(s['env_rng'])
    c.rng.set_state(s['camera_rng']);collector.tick=s['tick'];collector.history.copy_(s['history']);collector.ready.copy_(s['ready']);collector.cached=tree_device(s['cached'],e.device)
    torch.set_rng_state(s['torch_rng'])
    if s['cuda_rng'] is not None:torch.cuda.set_rng_state(s['cuda_rng'],e.device)

def is_oom(exc):
    msg=str(exc).lower()
    return isinstance(exc,torch.OutOfMemoryError) or any(x in msg for x in ('out of memory','cuda_error_out_of_memory','cuda error 2','cudaerroroutofmemory','cuda_error_memory_allocation'))

def recovery_settings(stage,worlds,ppo_batch,observer_batch):
    if stage=='ppo' and ppo_batch>128:return worlds,max(128,ppo_batch//2),observer_batch
    if stage=='observer' and observer_batch>512:return worlds,ppo_batch,max(512,observer_batch//2)
    smaller=max(16,(worlds*3//4)//8*8)
    if smaller>=worlds:return None
    return smaller,ppo_batch,observer_batch


def milestones(before,end):
    return range((before//1_000_000+1)*1_000_000,end+1,1_000_000)
