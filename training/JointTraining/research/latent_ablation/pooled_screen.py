"""Research-only multi-actor variant of the unmodified R2.8 screening loop.
Physical integration, guard thresholds, fault schedule, outcome semantics preserved.
Randomness keyed to original scenario for fair comparisons and resumability.
"""
import math,time
import numpy as np
import torch
from maps_p1_mujoco.gpu_validation import (TrialQueue,effective_worlds,MaskedHistory,FaultSchedule,COUNT_KEYS,result_row,replan,absolute_pose,DT)
from maps_p1_mujoco.route_tensor_ops import batched_tokens,board_progress,wrap
from maps_p1_mujoco.path_reward import segment_geometry

@torch.inference_mode()
def batch(rows, layouts, poses, actor, observer, device, seconds, seed, backend, random_bank, worlds=None, checkpoint=None):
    import warp as wp
    from maps_p1_mujoco.warp_latent_routes import WarpRoutes, H
    from maps_p1_mujoco.diverse_layouts import pack_bank, MAX_ROUTE
    from command_contract import torch_limit
    n=effective_worlds(worlds if worlds is not None else len(rows),len(rows))
    queue=TrialQueue(len(rows),n)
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
    # Common random numbers keyed by original suite/trial, independent of pool size,
    # model, slot refill order and resume. Same distributions as legacy screening.
    rid_bank=torch.tensor([r['random_id'] for r in rows],device=device,dtype=torch.long)
    random_bank={k:torch.as_tensor(v,device=device) for k,v in random_bank.items()}
    noise_bank=random_bank['noise'][rid_bank];delay_bank=random_bank['delay'][rid_bank]
    slot_random=torch.zeros(n,dtype=torch.long,device=device)
    noise=torch.zeros(n,3,device=device);delay=torch.zeros(n,device=device)
    count={k:torch.zeros_like(streak) for k in COUNT_KEYS}
    status=torch.zeros_like(streak);goal_error=torch.full((n,),float('inf'),device=device);end_pose=torch.zeros(n,3,device=device)
    path_stats=torch.zeros(n,5,device=device);path_hist=torch.zeros(n,1001,dtype=torch.long,device=device)
    total_ticks=math.ceil(seconds/DT);schedule=FaultSchedule(rows,device)

    def init_slots(ids):
        """Reset validation-layer state AFTER WarpRoutes.reset(mask)."""
        trial=e.layout_id[ids];spawn=spawn_bank[trial];half=spawn[:,2]*.5
        rid=rid_bank[trial];slot_random[ids]=rid
        # Override WarpRoutes' randomized reset parameters with scenario-keyed draws.
        # The pose is overridden below as in the original validator.
        value=random_bank['reset'][rid];r=random_bank['motors'][rid]
        friction=torch.stack((.30+value[:,4]*.55,torch.full_like(half,.01),torch.full_like(half,.001)),1)
        e.friction[ids[:,None],torch.as_tensor(e.floor_and_tips,device=device)]=friction[:,None,:]
        voltage=4.5+value[:,5:6]*1.5
        e.bus_voltage[ids]=voltage;e.motor_speed[ids]=.65+.40*r[:,:,0]
        e.motor_strength[ids]=.65+.40*(.65*r[:,:,0]+.35*r[:,:,1])
        e.motor_deadband[ids]=((1+4*r[:,:,2])/H['pwm_us_per_degree']).deg2rad()
        e.speed_limit[ids]=e.slew_per_tick*voltage/5*(.60+.45*r[:,:,1])
        e.zero_offset[ids]=((r[:,:,2]-.5)*6).deg2rad();e.play_width[ids]=r[:,:,3].deg2rad()
        actor.assign(ids,trial)
        e.qpos[ids,:2]=spawn[:,:2];e.qpos[ids,3:7]=torch.stack((half.cos(),torch.zeros_like(half),torch.zeros_like(half),half.sin()),1)
        e.position[ids]=spawn[:,:2];e.yaw[ids]=spawn[:,2];e.warp_targets[ids]=e.play_target[ids]
        edge[ids]=edge_bank[trial];e.route[ids,0]=torch.where(edge[ids,None],spawn[:,:2],e.route[ids,0])
        hist.reset_slots(ids);policy_hist[ids]=0;ready[ids]=False;held[ids]=False;streak[ids]=0;collected[ids]=0;age[ids]=0
        for v in count.values():v[ids]=0
        path_stats[ids]=0;path_hist[ids]=0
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
        noise_draw=random_bank['ticks'][slot_random,age.clamp(max=total_ticks-1)]
        measured=truth+noise_draw[:,:3]*noise;measured[:,2]=wrap(measured[:,2])
        seq,ext,anchor,valid,fresh=hist.update_masked(tick,measured,delay,e.previous,active&~cam)
        # Skip inference for retired slots. The physics allocation itself remains fixed.
        live=actor.live_ids
        state=seq.new_zeros((n,38));offset=seq.new_zeros((n,3))
        if live.numel():
            ss,oo,_=observer(seq[live],ext[live]);state[live]=ss;offset[live]=oo
        pose=absolute_pose(offset,anchor)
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
        action=actor(policy_hist,tokens);inference_bad |= valid&~torch.isfinite(action).all(1);valid &= ~inference_bad
        # Hold the last ACKed command (not a new command with fake timestamps).
        # This represents simulation-only hold-last, no hardware watchdog override.
        accepted=torch_limit(torch.nan_to_num(action),e.accepted_deg,e.neutral_deg,e.scale_deg,e.command_step)
        e.accepted_deg.copy_(torch.where(valid[:,None],accepted,e.accepted_deg));e.previous.copy_((e.accepted_deg-e.neutral_deg)/e.scale_deg)
        us=(1500+(e.accepted_deg-90)*(1000/90)+.5).floor();pwm=((us*25+61)/122).floor()
        eff=(90+(pwm*122/25-1500)/(1000/90)).clamp(10,170)
        target=(e.neutral+(eff-e.neutral_deg).deg2rad()+e.zero_offset).clamp(e.lo,e.hi)
        new_play=e.play_target.maximum(target-e.play_width).minimum(target+e.play_width).clamp(e.lo,e.hi)
        # 10-ms quantized PWM delay; no real ACK round-trip modeled.
        apply=(noise_draw[:,3]*2).ceil().long()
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
        _,error,_=segment_geometry(pos,e.route[e.ids,(idx-1).clamp_min(0)],target)
        mm=error*1000;take=active&torch.isfinite(mm)
        mm=torch.where(take,mm,0.)
        path_stats[:,0]+=take;path_stats[:,1]+=mm;path_stats[:,2]+=mm.square();path_stats[:,3]+=take&(mm>35);path_stats[:,4]=torch.maximum(path_stats[:,4],mm)
        path_hist.scatter_add_(1,mm.round().long().clamp(0,1000)[:,None],take.long()[:,None])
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
            metrics=path_stats[done].cpu().numpy(); histograms=path_hist[done].cpu().numpy()
            for values, m, histo in zip(packed,metrics,histograms):
                trial,code=int(values[0]),int(values[1]);row=result_row(rows[trial],dict(zip(COUNT_KEYS,map(int,values[6:]))),code,values[2],values[3:6])
                samples=int(m[0]);cum=np.cumsum(histo)
                row.update(path_samples=samples,path_sum_mm=float(m[1]),path_sum_sq_mm2=float(m[2]),path_over35_count=int(m[3]),path_max_mm=float(m[4]),path_mae_mm=float(m[1]/max(samples,1)),path_rmse_mm=float(np.sqrt(m[2]/max(samples,1))),path_p95_mm=int(np.searchsorted(cum,max(1,math.ceil(.95*samples)))) if samples else None,path_hist_mm=histo.tolist())
                out.append(row)
            actor.retire(done)
            refill=queue.finish(len(packed))
            if refill:
                ids=done[:refill];mask=torch.zeros_like(active);mask[ids]=True
                e.reset(mask);init_slots(ids)
        simulated+=n;tick+=1
        if tick==1 or tick%25==1 or queue.completed==len(rows):
            if e.capacity_failures() or bool(hist.overflow.item()):raise RuntimeError('Warp/camera capacity overflow; screening invalid')
            active_n=int(active.sum().item());print(f'GPU pool tick {tick} | active {active_n}/{n} | completed {queue.completed}/{len(rows)} | pending {queue.pending} | started {queue.started}',flush=True)
            if checkpoint is not None:
                wp.synchronize_device(e.wp_device);torch.cuda.synchronize(device)
                checkpoint(out[checkpoint_offset:],tick,active_n,n);checkpoint_offset=len(out)
    wp.synchronize_device(e.wp_device);torch.cuda.synchronize(device)
    if e.capacity_failures() or bool(hist.overflow.item()):raise RuntimeError('Warp/camera capacity overflow; screening invalid')
    elapsed=time.perf_counter()-start
    if len(out)!=len(rows) or len({r['id'] for r in out})!=len(rows):raise RuntimeError('missing or duplicate trial result')
    free,total=torch.cuda.mem_get_info(device)
    return sorted(out,key=lambda r:r['id']),dict(world_ticks=simulated,active_ticks=sum(r['ticks'] for r in out),loop_seconds=elapsed,worlds=n,pool_ticks=tick,slot_reuses=len(rows)-n,gpu_free_bytes=free,gpu_total_bytes=total,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
