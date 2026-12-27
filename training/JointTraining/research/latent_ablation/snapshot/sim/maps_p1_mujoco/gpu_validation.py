"""Batched virtual-time screening, NOT real-controller or hardware equivalence.
Existing Warp physics and exact Actor/Observer weights; no training or file mutations.
"""
import argparse, gc, hashlib, json, math, os, time, uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from .gpu_observer_sampling import BatchedCameraHistory, relative, DT
from .route_tensor_ops import batched_tokens, board_progress, wrap

MODES = ('clean','camera','wifi','compound','repeat_camera','edge') + tuple(f'markers_{i:02d}' for i in range(16))
ROOT = Path(__file__).resolve().parents[1]

def scenarios(count, seed, suite):
    modes = {'mixed':MODES, 'clean':('clean',), 'faults':MODES[1:5], 'edge':('edge',), 'markers':MODES[6:]}[suite]
    rng=np.random.default_rng(seed)
    return [dict(id=i, seed=int(rng.integers(1,2**31-1)), mode=modes[(i//2)%len(modes)],
                 board=('exam','expert','random')[i%3] if suite!='edge' else ('exam','expert')[i%2],
                 fault_at_tick=20+int(rng.integers(0,6)), duration_ticks=16+int(rng.integers(0,9))) for i in range(count)]

def fault_masks(rows,tick,device):
    """Each trial has its own event clock. Marker bit=visible; no robot-marker loss."""
    cam=[]; wifi=[]; marker=[]
    for r in rows:
        d=tick-r['fault_at_tick']; dur=r['duration_ticks']; mode=r['mode']
        active=0<=d<dur
        repeat=any(0<=d-k*45<dur for k in range(4))
        cam.append((mode in ('camera','compound') and active) or (mode=='repeat_camera' and repeat))
        wifi.append(mode in ('wifi','compound') and active)
        marker.append(int(mode.split('_')[1]) if mode.startswith('markers_') and 0<=d<125 else 15)
    return (torch.tensor(cam,device=device,dtype=torch.bool),torch.tensor(wifi,device=device,dtype=torch.bool),torch.tensor(marker,device=device,dtype=torch.long))

class FaultSchedule:
    """Tensor-only schedules, uploaded once and evaluated independently per world."""
    def __init__(self, rows, device):
        self.at=torch.tensor([r['fault_at_tick'] for r in rows],device=device)
        self.duration=torch.tensor([r['duration_ticks'] for r in rows],device=device)
        self.mode=torch.tensor([MODES.index(r['mode']) for r in rows],device=device)
    def __call__(self,tick,ids=None):
        at,duration,mode=(self.at,self.duration,self.mode) if ids is None else (self.at[ids],self.duration[ids],self.mode[ids])
        d=tick-at
        on=(d>=0)&(d<duration)
        repeated=(d>=0)&(d<4*45)&(d.remainder(45)<duration)
        cam=(((mode==1)|(mode==3))&on)|((mode==4)&repeated)
        wifi=((mode==2)|(mode==3))&on
        marker=torch.where((mode>=6)&(d>=0)&(d<125),mode-6,15)
        return cam,wifi,marker

class MaskedHistory(BatchedCameraHistory):
    """Same sampled camera encoding, but missing captures are never published."""
    def reset_slots(self,ids):
        # Discard undelivered captures, regression packets and all recurrent inputs.
        # The global overflow flag is deliberately NOT cleared by episode resets.
        for name in ('pending_tick','pending_delivery','packet_tick'):
            getattr(self,name)[ids]=-1
        for name in ('pending_pose','packet_pose','row_pose','row_meta','row_action','row_valid'):
            getattr(self,name)[ids]=0

    def update_masked(self,tick,measurement,delay_s,previous,capture_mask):
        k=tick%self.slots
        self.overflow |= (self.pending_tick[:,k]>=0).any()
        self.pending_pose[:,k]=measurement
        self.pending_tick[:,k]=torch.where(capture_mask,tick,-1)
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
        center=(t-(t*packet_valid).sum(1,keepdim=True)/packet_valid.sum(1,keepdim=True).clamp_min(1))*packet_valid
        p=relative(self.packet_pose,anchor[:,None])
        velocity=(center[...,None]*p).sum(1)/(center.square().sum(1,keepdim=True)+1e-9)
        ext=velocity.clamp(-velocity.new_tensor([4.5,4.5,7.]),velocity.new_tensor([4.5,4.5,7.]))*age.clamp(max=.24)[:,None]
        return seq,ext,anchor,valid&(age<=.1800001),fresh

def absolute_pose(offset,anchor):
    x,y=offset[:,:2].unbind(-1); c,s=anchor[:,2].cos(),anchor[:,2].sin()
    return torch.stack((anchor[:,0]+.1*(c*x-s*y),anchor[:,1]+.1*(s*x+c*y),wrap(anchor[:,2]+offset[:,2])),1)

def edge_candidates(grid):
    """Safe white boundary starts with a complete blue-before-green route."""
    from .diverse_layouts import MAX_ROUTE
    from app.real_observer.spatial_guard import safe_replan
    candidates=[]
    for i,j in np.argwhere(grid==2):
        if i not in (0,4) and j not in (0,4):continue
        try:p=safe_replan(grid,(int(i),int(j)))
        except ValueError:continue
        if 2<=len(p)<MAX_ROUTE:  # reserve one extra waypoint for outside pose
            for axis,sign in ((0,-1 if j==0 else 1 if j==4 else 0),(1,1 if i==0 else -1 if i==4 else 0)):
                if sign:candidates.append((p,axis,sign))
    return candidates


def load_layouts(rows):
    from .diverse_layouts import Layout, make_bank, centers, sample_board, heldout_keys, reserved_evaluation_keys
    from .map_routes import load_grid, policy_route
    layouts=[];poses=[]
    boards={name:(load_grid(name),policy_route(name)) for name in ('exam','expert')}
    randoms=make_bank(max(8,sum(r['board']=='random' for r in rows)),rows[0]['seed']) if any(r['board']=='random' for r in rows) else []
    # Preserve the original bank and all unaffected trials. Draw a replacement
    # from the SAME family only for an infeasible random edge scenario.
    seen={(x.grid.tobytes(),x.start) for x in randoms}
    forbidden=heldout_keys()|reserved_evaluation_keys() if randoms else set()
    ir=0
    for r in rows:
        if r['board']=='random':
            layout=randoms[ir];ir+=1
        else:
            g,path=boards[r['board']];path=list(path);layout=Layout(g,path[0],path,'open')
        g,path=layout.grid,layout.path
        xy=centers([path[0]])[0];yaw=math.pi/2;resamples=0
        if r['mode']=='edge':
            candidates=edge_candidates(g)
            if not candidates and r['board']=='random':
                rng=np.random.default_rng(np.random.SeedSequence([r['seed'],r['id'],2701]))
                for resamples in range(1,129):
                    layout=sample_board(rng,layout.family,forbidden,seen)
                    g=layout.grid;candidates=edge_candidates(g)
                    if candidates:break
            if not candidates:
                raise ValueError(f'No safe edge scenario: trial={r["id"]} board={r["board"]} family={layout.family} resamples={resamples}')
            path,axis,sign=candidates[r['seed']%len(candidates)];xy=centers([path[0]])[0];xy[axis]=sign*.364
            yaw=math.atan2(-sign if axis==1 else 0,-sign if axis==0 else 0)
            layout=Layout(g,path[0],[path[0],*path],layout.family)
        # Audit the actual selected board; resampling is never counted as a pass.
        r['layout_family']=layout.family
        r['edge_layout_resamples']=resamples
        r['layout_grid_sha256']=hashlib.sha256(np.asarray(layout.grid,dtype=np.int8).tobytes()).hexdigest()
        r['start_cell']=[int(v) for v in layout.start]
        layouts.append(layout);poses.append([*xy,yaw])
    return layouts,np.asarray(poses,np.float32)

def replan(g,anchor,collected):
    from app.real_observer.spatial_guard import edge_cell_safe, outside, safe_replan
    from .diverse_layouts import centers,MAX_ROUTE
    cell=edge_cell_safe(g,anchor,(.14,.14)); grid=g.copy()
    for i in range(25):
        if collected & (1<<i) and grid.flat[i]==4:grid.flat[i]=2
    path=safe_replan(grid,cell)
    xy=centers(path)
    if outside(anchor,(.14,.14)) or len(path)==1:
        xy=np.vstack((anchor[:2],xy))
    if len(xy)>MAX_ROUTE:raise ValueError('Route capacity exceeded')
    return xy

NAMES=['time_limit','goal','fall','map_violation','outside_margin','goal_not_confirmed','replan_blocked','nonfinite']
COUNT_KEYS=('ticks','hold_ticks','recoveries','camera_fault_ticks','wifi_fault_ticks','marker_hidden_ticks','contact_ticks','edge_ticks','edge_returns')

class TrialQueue:
    """Deterministic FIFO. Each requested scenario is assigned exactly once."""
    def __init__(self,total,worlds):
        if not 1<=worlds<=total:raise ValueError('invalid pool dimensions')
        self.total=total;self.started=worlds;self.completed=0
    def finish(self,number):
        if number<0 or self.completed+number>self.started:raise RuntimeError('invalid completion count')
        self.completed+=number
        refill=min(number,self.total-self.started);self.started+=refill
        return refill
    @property
    def pending(self):return self.total-self.started


def effective_worlds(envs,trials):
    if envs<1 or trials<1:raise ValueError('positive envs and trials required')
    return min(envs,trials)


def oom_error(exc):
    msg=str(exc).lower()
    return isinstance(exc,torch.cuda.OutOfMemoryError) or any(x in msg for x in ('out of memory','cuda_error_out_of_memory','cudaerroroutofmemory','cuda error 2:','cuda error: 2','cuda error 2 ('))


def result_row(row,counts,code,dist,end):
    d=dict(row,**counts,status=NAMES[code],goal_distance_m=dist if math.isfinite(dist) else None,final_pose=end if all(math.isfinite(x) for x in end) else None)
    mode=row['mode'];d['fault_exercised']=(d['camera_fault_ticks']>0 if mode in ('camera','repeat_camera') else d['wifi_fault_ticks']>0 if mode=='wifi' else d['camera_fault_ticks']>0 and d['wifi_fault_ticks']>0 if mode=='compound' else d['marker_hidden_ticks']>0 if mode.startswith('markers_') and mode!='markers_15' else d['edge_ticks']>0 or d['edge_returns']>0 if mode=='edge' else True)
    expected=row['duration_ticks']
    d['fault_complete']=(d['camera_fault_ticks']>=expected*(4 if mode=='repeat_camera' else 1) if mode in ('camera','repeat_camera') else d['wifi_fault_ticks']>=expected if mode=='wifi' else d['camera_fault_ticks']>=expected and d['wifi_fault_ticks']>=expected if mode=='compound' else d['marker_hidden_ticks']>=125 if mode.startswith('markers_') and mode!='markers_15' else d['edge_returns']>0 if mode=='edge' else True)
    d['center_pass']=d['status']=='goal' and d['fault_complete']
    d['strict_pass']=d['center_pass'] and d['contact_ticks']==0
    return d

def center_summary(rows,trials,complete):
    goals=[r for r in rows if r['status']=='goal']
    distances=np.asarray([1000*r['goal_distance_m'] for r in goals if r.get('goal_distance_m') is not None],dtype=float)
    n=sum(r.get('center_pass',r['status']=='goal' and r['fault_complete']) for r in rows)
    return dict(center_passes=n, all_center_pass=bool(complete and n==trials),
                goal_center_error_mm={k:float(np.percentile(distances,p)) for k,p in [('p50',50),('p95',95),('max',100)]} if len(distances) else {},
                center_within_mm={str(mm):int((distances<=mm).sum()) for mm in (10,20,25,30,35)},
                contact_trials=sum(r['contact_ticks']>0 for r in rows))

@torch.inference_mode()
def batch(rows, actor, observer, device, seconds, seed, backend, worlds=None, checkpoint=None):
    import warp as wp
    from .warp_latent_routes import WarpRoutes
    from .diverse_layouts import pack_bank, MAX_ROUTE
    from command_contract import torch_limit
    n=effective_worlds(worlds if worlds is not None else len(rows),len(rows))
    queue=TrialQueue(len(rows),n)
    layouts,poses=load_layouts(rows)
    class ValidationWorlds(WarpRoutes):
        def _fill_layout_table(self, seed, count):
            routes,red,sizes,grids,families=pack_bank(layouts)
            self.route_bank=self.tensor(routes);self.red_bank=self.tensor(red);self.layout_sizes=self.tensor(sizes,torch.long)
            self.grid_bank=self.tensor(grids.reshape(count,25),torch.long);self.family_bank=self.tensor(families,torch.long)
    # Fixed world allocation; all layouts are queued, not all physics worlds.
    e=ValidationWorlds(n,str(device),seed,map_bank_size=len(rows),use_graph=False,physics_backend=backend,clean_training_link=True)
    if not e.motor_v6 or e.legacy or e.command_step!=0:raise RuntimeError('Expected direct V6 motor physics')
    e.layout_order.copy_(torch.arange(len(rows),device=device));e.next_layout.zero_();e.reset(e.all_worlds)
    spawn_bank=e.tensor(poses);edge_bank=torch.tensor([r['mode']=='edge' for r in rows],device=device)
    hist=MaskedHistory(n,device);policy_hist=torch.zeros(n,4,38,device=device);ready=torch.zeros(n,dtype=torch.bool,device=device)
    active=torch.zeros_like(ready);held=torch.zeros_like(ready);edge=torch.zeros_like(ready)
    streak=torch.zeros(n,dtype=torch.long,device=device);collected=torch.zeros_like(streak);age=torch.zeros_like(streak)
    rng=np.random.default_rng(seed);noise_bank=e.tensor(np.column_stack((rng.uniform(.001,.005,(len(rows),2)),np.deg2rad(rng.uniform(.5,3,len(rows))))))
    delay_bank=e.tensor(rng.uniform(.025,.09,len(rows)));gen=torch.Generator(device=device).manual_seed(seed+1)
    noise=torch.zeros(n,3,device=device);delay=torch.zeros(n,device=device)
    count={k:torch.zeros_like(streak) for k in COUNT_KEYS}
    status=torch.zeros_like(streak);goal_error=torch.full((n,),float('inf'),device=device);end_pose=torch.zeros(n,3,device=device)
    total_ticks=math.ceil(seconds/DT);schedule=FaultSchedule(rows,device)

    def init_slots(ids):
        """Reset validation-layer state AFTER WarpRoutes.reset(mask)."""
        trial=e.layout_id[ids];spawn=spawn_bank[trial];half=spawn[:,2]*.5
        e.qpos[ids,:2]=spawn[:,:2];e.qpos[ids,3:7]=torch.stack((half.cos(),torch.zeros_like(half),torch.zeros_like(half),half.sin()),1)
        e.position[ids]=spawn[:,:2];e.yaw[ids]=spawn[:,2];e.warp_targets[ids]=e.play_target[ids]
        edge[ids]=edge_bank[trial];e.route[ids,0]=torch.where(edge[ids,None],spawn[:,:2],e.route[ids,0])
        hist.reset_slots(ids);policy_hist[ids]=0;ready[ids]=False;held[ids]=False;streak[ids]=0;collected[ids]=0;age[ids]=0
        for v in count.values():v[ids]=0
        status[ids]=0;goal_error[ids]=float('inf');end_pose[ids]=spawn
        noise[ids]=noise_bank[trial];delay[ids]=delay_bank[trial];active[ids]=True

    init_slots(e.ids)
    simulated=0;tick=0;out=[];checkpoint_offset=0
    torch.cuda.synchronize(device);wp.synchronize_device(e.wp_device);start=time.perf_counter()
    while queue.completed<len(rows):
        started_active=active.clone()
        cam,wifi,markers=schedule(age,e.layout_id)
        count['camera_fault_ticks']+=active&cam;count['wifi_fault_ticks']+=active&wifi;count['marker_hidden_ticks']+=active&(markers!=15)
        truth=torch.cat((e.position,e.yaw[:,None]),1)
        measured=truth+torch.randn(truth.shape,device=device,generator=gen)*noise;measured[:,2]=wrap(measured[:,2])
        seq,ext,anchor,valid,fresh=hist.update_masked(tick,measured,delay,e.previous,active&~cam)
        state,offset,_=observer(seq,ext);pose=absolute_pose(offset,anchor)
        inference_bad=valid&(~torch.isfinite(state).all(1)|~torch.isfinite(pose).all(1))
        valid &= ~inference_bad
        # Never treat a cached robot observation as a fresh one. Fixed-board
        # marker visibility does not change the calibrated virtual geometry.
        observed_bits,_,_,_,_,_=board_progress(anchor[:,:2],e.grid,collected)
        collected.copy_(torch.where(active&valid&fresh,observed_bits,collected))
        blocked=~valid|wifi
        held |= active&blocked&(count['ticks']>0)
        streak.copy_(torch.where(active&~blocked&fresh,streak+1,torch.where(blocked,0,streak)))
        recovering=active&held&~blocked&(streak>=5)
        observed_outside=(anchor[:,:2].abs()>.35).any(1)
        replans=recovering|(active&valid&fresh&observed_outside&~edge)
        # One bulk transfer for CPU path planning, not a synchronization per world.
        ri=replans.nonzero().flatten()
        if ri.numel():
            plans=torch.cat((e.layout_id[ri,None].double(),anchor[ri].double(),collected[ri,None].double(),observed_outside[ri,None].double(),recovering[ri,None].double()),1).cpu().numpy()
            ok=[];failed=[];new_routes=[];lengths=[];new_edge=[];new_recover=[]
            for j,plan in enumerate(plans):
                try:
                    xy=replan(layouts[int(plan[0])].grid,plan[1:4].astype(np.float32),int(plan[4]))
                    route=np.zeros((MAX_ROUTE,2),np.float32);route[:len(xy)]=xy
                    ok.append(j);new_routes.append(route);lengths.append(len(xy));new_edge.append(bool(plan[5]));new_recover.append(bool(plan[6]))
                except ValueError:failed.append(j)
            if ok:
                ii=ri[torch.tensor(ok,device=device)];rr=torch.tensor(new_recover,device=device)
                e.route[ii]=e.tensor(np.stack(new_routes));e.length[ii]=e.tensor(lengths,torch.long);e.index[ii]=1
                edge[ii]=e.tensor(new_edge,torch.bool);ready[ii]=False
                count['recoveries'][ii]+=rr.long();held[ii]&=~rr
            if failed:
                ii=ri[torch.tensor(failed,device=device)];status[ii]=6;active[ii]=False
        # Both estimated and measured board positions must remain within the
        # permitted margin; do not issue fresh commands into red/early green.
        def safe_view(view):
            _,out,red,early,_,_=board_progress(view[:,:2],e.grid,collected)
            row=torch.floor((.35-view[:,1])/.14).long().clamp(0,4)
            col=torch.floor((view[:,0]+.35)/.14).long().clamp(0,4)
            tile=e.grid[e.ids,row*5+col]
            return ((view[:,:2].abs()-.35).clamp_min(0).norm(dim=1)<=.0280001)&~red&~early&(~out|((tile==2)|(tile==4)))
        valid &= active&~held&~wifi&safe_view(anchor)&safe_view(pose)
        state=torch.where(valid[:,None],state,0.);pose=torch.where(valid[:,None],pose,0.)
        policy_hist.copy_(torch.where(ready[:,None,None],torch.cat((policy_hist[:,1:],state[:,None]),1),state[:,None].expand_as(policy_hist)))
        ready.copy_(valid)
        tokens=batched_tokens(pose[:,:2],pose[:,2],e.route,e.length,e.index,e.red,e.red_count)
        action=actor(policy_hist,tokens)[0];inference_bad |= valid&~torch.isfinite(action).all(1);valid &= ~inference_bad
        # Hold the last ACKed command (not a new command with fake timestamps).
        # This represents simulation-only hold-last, no hardware watchdog override.
        accepted=torch_limit(torch.nan_to_num(action),e.accepted_deg,e.neutral_deg,e.scale_deg,e.command_step)
        e.accepted_deg.copy_(torch.where(valid[:,None],accepted,e.accepted_deg));e.previous.copy_((e.accepted_deg-e.neutral_deg)/e.scale_deg)
        us=(1500+(e.accepted_deg-90)*(1000/90)+.5).floor();pwm=((us*25+61)/122).floor()
        eff=(90+(pwm*122/25-1500)/(1000/90)).clamp(10,170)
        target=(e.neutral+(eff-e.neutral_deg).deg2rad()+e.zero_offset).clamp(e.lo,e.hi)
        new_play=e.play_target.maximum(target-e.play_width).minimum(target+e.play_width).clamp(e.lo,e.hi)
        # 10-ms quantized PWM delay; no real ACK round-trip modeled.
        apply=(torch.rand(n,device=device,generator=gen)*2).ceil().long()
        e.touches.zero_()
        for chunk in range(4):
            e.play_target.copy_(torch.where((valid&(chunk>=apply))[:,None],new_play,e.play_target))
            e.warp_targets.copy_(e.play_target);e._physics_chunk()
        e.last_duration=DT
        pos,yaw,obs,_,fallen=e._observe();e.position.copy_(pos);e.yaw.copy_(yaw)
        count['ticks']+=active;count['hold_ticks']+=active&~valid;count['contact_ticks']+=active&(e.warp_touches>0)
        visited,outside,red,early,_,all_blue=board_progress(pos,e.grid,e.visited);e.visited.copy_(torch.where(active,visited,e.visited))
        count['edge_ticks']+=active&outside
        far=(pos.abs()-.35).clamp_min(0).norm(dim=1)>.0280001
        idx=e.index.clamp(max=MAX_ROUTE-1);target=e.route[e.ids,idx]
        reached=valid&~outside&~observed_outside&((anchor[:,:2]-target).norm(dim=1)<.035)&((pose[:,:2]-target).norm(dim=1)<.065)
        count['edge_returns']+=active&edge&reached;edge &= ~reached
        e.index.add_(reached.long());finished=e.index>=e.length
        goal=e.route[e.ids,e.length-1];dist=(pos-goal).norm(dim=1)
        success=finished&all_blue&(dist<.035)
        bad=inference_bad|~torch.isfinite(obs).all(1)|~torch.isfinite(pos).all(1)
        reason=torch.where(bad,7,torch.where(fallen,2,torch.where(red|early,3,torch.where(far,4,torch.where(finished,torch.where(success,1,5),0)))))
        status.copy_(torch.where(active&(reason!=0),reason,status));goal_error.copy_(torch.where(active,dist,goal_error));end_pose.copy_(torch.where(active[:,None],torch.cat((pos,yaw[:,None]),1),end_pose))
        active &= reason==0
        age+=started_active.long();active &= age<total_ticks
        # Capture the terminal row before resetting its physics or observation history.
        done=(started_active&~active).nonzero().flatten()
        if done.numel():
            packed=torch.cat((e.layout_id[done,None].double(),status[done,None].double(),goal_error[done,None].double(),end_pose[done].double(),torch.stack([v[done] for v in count.values()],1).double()),1).cpu().tolist()
            for values in packed:
                trial,code=int(values[0]),int(values[1]);out.append(result_row(rows[trial],dict(zip(COUNT_KEYS,map(int,values[6:]))),code,values[2],values[3:6]))
            refill=queue.finish(len(packed))
            if refill:
                ids=done[:refill];mask=torch.zeros_like(active);mask[ids]=True
                e.reset(mask);init_slots(ids)
        simulated+=n;tick+=1
        if tick==1 or tick%50==1 or queue.completed==len(rows):
            if e.capacity_failures() or bool(hist.overflow.item()):raise RuntimeError('Warp/camera capacity overflow; screening invalid')
            active_n=int(active.sum().item());print(f'GPU pool tick {tick} | active {active_n}/{n} | completed {queue.completed}/{len(rows)} | pending {queue.pending} | started {queue.started}',flush=True)
            if checkpoint is not None:
                checkpoint(out[checkpoint_offset:]);checkpoint_offset=len(out)
    wp.synchronize_device(e.wp_device);torch.cuda.synchronize(device)
    if e.capacity_failures() or bool(hist.overflow.item()):raise RuntimeError('Warp/camera capacity overflow; screening invalid')
    elapsed=time.perf_counter()-start
    if len(out)!=len(rows) or len({r['id'] for r in out})!=len(rows):raise RuntimeError('missing or duplicate trial result')
    free,total=torch.cuda.mem_get_info(device)
    return sorted(out,key=lambda r:r['id']),dict(world_ticks=simulated,active_ticks=sum(r['ticks'] for r in out),loop_seconds=elapsed,worlds=n,pool_ticks=tick,slot_reuses=len(rows)-n,gpu_free_bytes=free,gpu_total_bytes=total,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pair',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--envs',type=int,default=32);p.add_argument('--trials',type=int,default=128);p.add_argument('--seconds',type=float,default=65);p.add_argument('--seed',type=int,default=92061211);p.add_argument('--suite',choices=['mixed','clean','faults','edge','markers'],default='mixed');p.add_argument('--backend',choices=['eager','fused'],default='eager');p.add_argument('--require-all-pass',action='store_true',help='Legacy zero-foot-contact gate');p.add_argument('--require-center-pass',action='store_true',help='Gate on goal + completed fault, independent of foot contact');p.add_argument('--preflight-layouts',action='store_true',help='CPU-only layout preparation; no physics or model inference');a=p.parse_args()
    if a.envs<1 or not 1<=a.trials<=100000 or not math.isfinite(a.seconds) or not .04<=a.seconds<=300:p.error('invalid world/trial/time limits')
    if a.preflight_layouts:
        rows=scenarios(a.trials,a.seed,a.suite);load_layouts(rows)
        print(json.dumps(dict(scope='layout_preflight_only',trials=len(rows),edge_trials=sum(r['mode']=='edge' for r in rows),resampled_trials=sum(r['edge_layout_resamples']>0 for r in rows),resample_attempts=sum(r['edge_layout_resamples'] for r in rows)),indent=2));return 0
    if not torch.cuda.is_available():p.error('CUDA unavailable; use existing CPU parity commands')
    from app.real_observer.model_pair import verify_pair
    from kkwak_core.latent_control import load_policy
    from kkwak_core.camera_observer import load_observer
    import warp as wp
    os.environ.update(KKWAK_SIM_PROFILE='real',KKWAK_MOTOR_MODEL='v6',KKWAK_STEP_DEG='0');os.environ.pop('KKWAK_TIMING_PROFILE',None)
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(1)
    actor_path,observer_path=verify_pair(a.pair);actor=load_policy(actor_path).to(device).eval();observer=load_observer(observer_path,actor_path,device=device).eval()
    rows=scenarios(a.trials,a.seed,a.suite);out=a.output/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True);print('GPU SCREEN OUTPUT:',out,flush=True)
    hashes=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    meta=dict(scope='gpu_virtual_time_screening_only',complete=False,hardware_equivalent=False,real_udp=False,actual_marker_pixels=False,stand_and_recovery_equivalent=False,actor_sha256=hashes(actor_path),observer_sha256=hashes(observer_path),seed=a.seed,device=torch.cuda.get_device_name(0),physics_sha256=hashes(Path(__file__).with_name('warp_latent_routes.py')),screen_sha256=hashes(Path(__file__)),envs=effective_worlds(a.envs,a.trials),requested_envs=a.envs,scheduler='rolling_slots_v1',trials=a.trials,seconds=a.seconds,suite=a.suite,backend=a.backend,batches=[],results=[],allocation_attempts=[])
    def save():
        tmp=out/'summary.tmp';tmp.write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(out/'summary.json')
    start=time.perf_counter();save()
    try:
        def checkpoint(new):
            if new:meta['results'].extend(new);save()
        while True:
            worlds=meta['envs'];meta['allocation_attempts'].append(worlds);save()
            retry=False
            try:
                b,m=batch(rows,actor,observer,device,a.seconds,a.seed,a.backend,worlds=worlds,checkpoint=checkpoint)
            except Exception as exc:
                # Only restart an allocation/early-step OOM before any result
                # was checkpointed; other errors and mid-run OOM stay visible.
                if not oom_error(exc) or meta['results'] or worlds==1:raise
                print(f'GPU allocation/early OOM with {worlds} slots: retrying with {max(1,worlds//2)}',flush=True)
                retry=True
            if not retry:break
            gc.collect();torch.cuda.empty_cache();meta['envs']=max(1,worlds//2)
        meta['results']=b;meta['batches'].append(m);meta['layout_resampled_trials']=sum(r.get('edge_layout_resamples',0)>0 for r in b);meta['layout_resample_attempts']=sum(r.get('edge_layout_resamples',0) for r in b);save();print('Completed',len(b),'/',len(rows),flush=True)
        if hashes(actor_path)!=meta['actor_sha256'] or hashes(observer_path)!=meta['observer_sha256']:raise RuntimeError('Model files changed during validation')
        meta['complete']=True
    except BaseException as exc:
        meta['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        meta['wall_seconds']=time.perf_counter()-start;meta['outcomes']=dict(Counter(r['status'] for r in meta['results']));meta['strict_passes']=sum(r['strict_pass'] for r in meta['results']);meta['fault_exercised']=sum(r['fault_exercised'] for r in meta['results']);meta['fault_complete']=sum(r['fault_complete'] for r in meta['results']);meta['all_strict_pass']=meta['complete'] and meta['strict_passes']==a.trials;meta['per_mode']={m:{'trials':len(rr),'goals':sum(r['status']=='goal' for r in rr),'strict_passes':sum(r['strict_pass'] for r in rr),'fault_complete':sum(r['fault_complete'] for r in rr)} for m in sorted({r['mode'] for r in meta['results']}) for rr in [[r for r in meta['results'] if r['mode']==m]]};meta['active_ticks_per_s']=sum(r['ticks'] for r in meta['results'])/max(meta['wall_seconds'],.001);meta.update(center_summary(meta['results'],a.trials,meta['complete']));save()
    print(json.dumps({k:v for k,v in meta.items() if k not in ('results','batches')},indent=2));print('SCREEN COMPLETED: center + fault pass',meta['center_passes'],'/',a.trials,'; zero-foot-contact strict pass',meta['strict_passes'],'/',a.trials,'(not hardware parity)');return int((a.require_all_pass and not meta['all_strict_pass']) or (a.require_center_pass and not meta['all_center_pass']))
if __name__=='__main__':raise SystemExit(main())
