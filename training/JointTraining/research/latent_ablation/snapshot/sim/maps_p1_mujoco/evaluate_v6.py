"""Fresh closed-loop paired MuJoCo evaluation; no network or robot IO.
A ideal/true state, B realistic/oracle and C realistic/deployment observer are distinct.
Truth is used only for oracle modes and scoring; C uses camera+ACK to select waypoints.
"""
import argparse,hashlib,json,os,time,math
from pathlib import Path
import numpy as np
import torch
import mujoco
from .latent_control import DirectPlant,load_policy,ACTION_SCALE
from .camera_observer import ObserverController,PosePacket,load_observer,camera_scene
from .realism import Realism,CameraStream,VERSION
from .evaluation_link import evaluation_profile,link_label
from .map_routes import policy_route,load_grid,cell_center,red_cell_centers,position_cell
from .diverse_layouts import make_bank,board_key
from observed_route import waypoint_reached
from command_contract import valid_step
ROOT=Path(__file__).resolve().parents[1]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi

def cases(seed,seconds):
    origin=np.zeros(2);empty=np.empty((0,2))
    for name,target in [('forward',[.14,0]),('backward',[-.14,0]),('left90',[0,.14]),('right90',[0,-.14]),('diagonal',[.14,.14])]:
        yield name,np.array([origin,target]),0.,empty,None,15.
    for name in ('exam','expert'):
        grid=load_grid(name);route=np.array([cell_center(c) for c in policy_route(name)])
        yield name,route,np.pi/2,np.asarray(red_cell_centers(grid)).reshape(-1,2),grid,seconds
    for i,layout in enumerate(make_bank(8,99061209)):
        # These exact eight board keys are excluded from newly generated training banks.
        yield f'heldout_{i}_{layout.family}',layout.route,np.pi/2,layout.red,layout.grid,seconds

def rollout(actor,observer,route,yaw,red,grid,seed,seconds,mode,video=None,clean_link=False,camera_recovery=False,step_degrees=0,relaxed_turns=False):
    oracle=mode in ('A_ideal_oracle','B_v5_oracle','B_v6_oracle')
    ideal=mode=='A_ideal_oracle';motor='v5' if 'v5' in mode or ideal else 'v6';profile=None if ideal else evaluation_profile(seed,clean_link)
    plant=DirectPlant(legacy=ideal,seed=seed,realism=profile,motor_model=motor);plant.reset_direct(x=float(route[0,0]),y=float(route[0,1]),yaw=yaw)
    if not ideal: plant.link.step=step_degrees
    ctrl=ObserverController(observer,actor,max_age_s=.18);stream=CameraStream(profile or Realism(),seed+101)
    idx=1;truth_idx=1;steps=0;status='time_limit';latest=None;visited=set();contact=0;lost=0;holds=0;distance=0.;errors=[];infer=[];qerrors=[];velerrors=[];poseerrors=[];contact_counts=np.zeros(3);dt=[];targ_errors=[];uncertainty=[];fresh=0;actor_steps=0;last_capture=None;last_progress=0.;wp_start=0.;best=float('inf');start=plant.body_pose().copy();prev=start.copy();renderer=None;writer=None;render_error=None;next_video=0.; next_telemetry=0.; telemetry=None
    gap_start=None;gap_capture=None;gap_valid=0;gap_latest=None;recovered=0;gap_count=0;gap_max=0.;recovery_holds=0
    if grid is not None:plant.configure_board(grid)
    if video is not None:
        video.parent.mkdir(parents=True,exist_ok=True)
        telemetry=video.with_suffix('.telemetry.jsonl').open('w',encoding='utf-8')
        try:
            import imageio.v2 as iio
            video.parent.mkdir(parents=True,exist_ok=True);renderer=mujoco.Renderer(plant.model,height=480,width=640);cam=mujoco.MjvCamera();cam.lookat[:]=[0.,0.,0.];cam.distance=1.13;cam.elevation=-72.;cam.azimuth=90.;writer=iio.get_writer(video,fps=25,codec='libx264')
        except Exception as e:
            render_error=str(e)
            if renderer is not None:renderer.close()
            renderer=None;writer=None
    try:
        while plant.elapsed_s<seconds:
            now=plant.elapsed_s;pose=plant.body_pose();est=None;actor_active=False
            if oracle:
                t=time.perf_counter()
                with torch.inference_mode():action=actor(torch.tensor(np.asarray(plant.sensor_history)[None]),torch.tensor(camera_scene(pose,route,idx,red)[None]))[0][0].clamp(-1,1).numpy()
                infer.append((time.perf_counter()-t)*1000);actor_steps+=1
            else:
                pkt=stream.update(now,pose)
                if pkt is not None:
                    latest=PosePacket(pkt[0],*pkt[1]);fresh+=int(last_capture!=pkt[0]);last_capture=pkt[0]
                t=time.perf_counter();est=ctrl.estimate(now,plant.previous,latest)
                if est is None and latest is not None and camera_recovery and gap_start is None:
                    gap_start=now;gap_capture=latest.capture_s;gap_count+=1;gap_valid=0;gap_latest=None
                if gap_start is not None:
                    gap_max=max(gap_max,now-gap_start)
                    if now-gap_start>=.16:
                        status='camera_stale';break
                    if est is None:
                        gap_valid=0;gap_latest=None
                    elif latest.capture_s>gap_capture and latest.capture_s!=gap_latest:
                        gap_valid+=1;gap_latest=latest.capture_s
                    if gap_valid>=2:
                        gap_start=None;gap_capture=None;recovered+=1
                        ctrl=ObserverController(observer,actor,max_age_s=.18)
                        est=ctrl.estimate(now,plant.previous,latest)
                        last_progress=wp_start=now;best=float('inf')
                if gap_start is not None:
                    recovery_holds+=1;action=plant.previous.copy()
                elif est is None:
                    if latest is not None:status='camera_stale';break
                    holds+=1;action=plant.previous.copy()
                elif fresh<4:
                    holds+=1;action=plant.previous.copy()
                else:
                    ep,st,age=est;truth=plant.sensor_vector();raw=np.array([latest.x_m,latest.y_m,latest.yaw_rad]);target_cell=position_cell(route[idx]) if grid is not None else None
                    # Same dual measured+estimated waypoint gate as PC controller.
                    if grid is not None and any(position_cell(p[:2]) is None or grid[position_cell(p[:2])]==1 for p in (ep,raw)):
                        status='camera_map_interlock';break
                    if waypoint_reached(route,idx,ep,raw,white=target_cell is not None and grid[target_cell]==2,relaxed_turn=relaxed_turns):
                        idx+=1;wp_start=last_progress=now;best=float('inf')
                        if idx==len(route):
                            status='goal' if np.linalg.norm(pose[:2]-route[-1])<.065 and (grid is None or len(visited)==np.count_nonzero(grid==4)) else 'false_goal';break
                    d=float(np.linalg.norm(raw[:2]-route[idx]));
                    if d<best-.008:best=d;last_progress=now
                    if now-last_progress>=10 or now-wp_start>=25:status='waypoint_stall';break
                    action=ctrl.policy(ep,route,idx,red);actor_steps+=1;actor_active=True
                    qerrors.append(float(np.mean(np.abs(st[:8]-truth[:8])*np.array([50]*4+[48]*4))));velerrors.append(float(np.mean(np.abs(st[8:16]-truth[8:16]))*10));poseerrors.append([np.linalg.norm(ep[:2]-pose[:2]),abs(np.rad2deg(wrap(ep[2]-pose[2])))])
                    h=st[33:37]>.5;y=truth[33:37]>.5;contact_counts+=np.array([(h&y).sum(),(h&~y).sum(),(~h&y).sum()])
                    if getattr(observer,'last_logvar',None) is not None:uncertainty.append(float(torch.exp(.5*observer.last_logvar).mean()))
                infer.append((time.perf_counter()-t)*1000)
            contact+=int(plant.direct_step(action,watch_red=red if len(red) else None));steps+=1;dt.append(plant.last_duration);pose=plant.body_pose();distance+=float(np.linalg.norm(pose[:2]-prev[:2]));prev=pose.copy()
            if plant.last_command is not None:lost+=int(plant.last_command.lost)
            commanded_target=np.clip(plant.neutral+action*ACTION_SCALE,plant.q_min,plant.q_max) if ideal else np.deg2rad(plant.link.angles-plant.stand_deg)
            targ_errors.append(float(np.rad2deg(np.mean(np.abs(commanded_target-plant.last['joint_position'])))))
            if telemetry is not None and plant.elapsed_s>=next_telemetry:
                dofs=plant._motor_dofs
                # Bias minus constraint and passive forces, excluding acceleration; diagnostic proxy, not measured motor load.
                load=plant.data.qfrc_bias[dofs]-plant.data.qfrc_constraint[dofs]-plant.data.qfrc_passive[dofs]
                error=None if not actor_active else (np.abs(st[:8]-truth[:8])*np.array([50]*4+[48]*4)).tolist()
                row=dict(time_s=plant.elapsed_s,phase='active' if actor_steps else 'camera_wait',fresh_frames=fresh,actor_steps=actor_steps,lost_commands=lost,watchdog=bool(plant.link_failed),torque_nm=plant.motor_torque.tolist() if motor=='v6' else None,load_proxy_nm=load.tolist(),velocity_rad_s=plant.last['joint_velocity'].tolist(),target_error_deg=np.rad2deg(np.abs(commanded_target-plant.last['joint_position'])).tolist(),observer_error_deg=error)
                # Diagnostics must not abort a rollout because one derived value is nonfinite.
                for key,value in list(row.items()):
                    if isinstance(value,list):row[key]=[float(x) if np.isfinite(x) else None for x in value]
                telemetry.write(json.dumps(row,allow_nan=False)+'\n');telemetry.flush();next_telemetry=plant.elapsed_s+.2
            if plant.link_failed:status='watchdog';break
            if plant.last['fallen']:status='fall';break
            if grid is not None:
                cell=position_cell(pose[:2]);
                if cell is None or grid[cell]==1:status='map_violation';break
                if grid[cell]==4:visited.add(cell)
                if grid[cell]==3 and len(visited)<np.count_nonzero(grid==4):status='early_green';break
            if truth_idx<len(route) and np.linalg.norm(pose[:2]-route[truth_idx])<.04:truth_idx+=1
            target=route[min(idx,len(route)-1)];a=route[max(0,idx-1)];ab=target-a;u=np.clip(np.dot(pose[:2]-a,ab)/(np.dot(ab,ab)+1e-12),0,1);errors.append(float(np.linalg.norm(pose[:2]-(a+u*ab))))
            if writer is not None:
                try:
                    renderer.update_scene(plant.data,camera=cam);frame=renderer.render().copy()
                    import cv2
                    cv2.putText(frame, ("DIAGNOSTIC: NO RANDOM LOSS" if clean_link else "RANDOMIZED LINK STRESS"), (8,20), cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                    cv2.putText(frame,f"t={plant.elapsed_s:.2f}s  Actor steps={actor_steps}  Lost={lost}",(8,42),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                    while next_video<=plant.elapsed_s:writer.append_data(frame);next_video+=.04
                except Exception as e:render_error=str(e);writer.close();renderer.close();writer=None;renderer=None
            if oracle and np.linalg.norm(pose[:2]-route[idx])<.04:
                idx+=1
                if idx==len(route):status='goal' if grid is None or len(visited)==np.count_nonzero(grid==4) else 'missing_blue';break
        # Final event is always recorded, including failures before the first Actor command.
        if telemetry is not None:
            telemetry.write(json.dumps(dict(event='end',time_s=plant.elapsed_s,status=status,actor_steps=actor_steps,fresh_frames=fresh,lost_commands=lost,network_profile=link_label(clean_link),fall_reasons=list(plant.last.get('fall_reasons',()))))+'\n');telemetry.flush()
        if writer is not None:
            try:
                import cv2
                renderer.update_scene(plant.data,camera=cam);frame=renderer.render().copy()
                cv2.rectangle(frame,(0,0),(639,90),(15,15,15),-1)
                cv2.putText(frame,f"END: {status} | sim {plant.elapsed_s:.3f}s",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(frame,f"Actor steps={actor_steps}  Lost={lost}  Camera={fresh}",(12,50),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(frame,('NO RANDOM LOSS | ' if clean_link else 'LINK STRESS | ')+'1s end card (not simulated time)',(12,73),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
                for _ in range(25):writer.append_data(frame)
            except Exception as e:render_error=str(e)
    finally:
        if telemetry is not None:telemetry.close()
        if writer is not None:writer.close()
        if renderer is not None:renderer.close()
    def mean(x):return float(np.mean(x)) if len(x) else None
    end=plant.body_pose();delta=end-start;pe=np.array(poseerrors);tp,fp,fn=contact_counts
    return dict(status=status,condition=mode,step_degrees=step_degrees,relaxed_turns=relaxed_turns,network_profile=link_label(clean_link),actor_steps=actor_steps,fresh_camera_frames=fresh,fall_reasons=list(plant.last.get("fall_reasons",())),seed=seed,waypoints=truth_idx-1,controller_waypoints=idx-1,total_waypoints=len(route)-1,elapsed_s=plant.elapsed_s,dx_m=float(delta[0]),dy_m=float(delta[1]),yaw_delta_deg=float(np.rad2deg(wrap(delta[2]))),travel_m=distance,average_speed_m_s=distance/max(1e-9,plant.elapsed_s),cross_track_mae_m=mean(errors),goal_error_m=float(np.linalg.norm(end[:2]-route[-1])),red_contact_steps=contact,red_contact_fraction=contact/max(1,steps),blue_collected=len(visited),lost_commands=lost,initial_camera_holds=holds,camera_recovery_enabled=camera_recovery,camera_gap_count=gap_count,camera_recovered=recovered,camera_recovery_holds=recovery_holds,camera_gap_max_s=gap_max,joint_mae_deg=mean(qerrors),joint_velocity_mae_rad_s=mean(velerrors),pose_mae_m=mean(pe[:,0]) if len(pe) else None,yaw_mae_deg=mean(pe[:,1]) if len(pe) else None,contact_f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,observer_std_normalized=mean(uncertainty),inference_median_ms=float(np.median(infer)) if infer else None,inference_p95_ms=float(np.quantile(infer,.95)) if infer else None,period_std_ms=float(np.std(dt)*1000) if dt else None,target_actual_mae_deg=mean(targ_errors),mechanical_work_proxy_j=plant.motor_work_j if motor=='v6' else None,electrical_proxy_j=plant.electrical_proxy_j if motor=='v6' else None,render_error=render_error,video=str(video) if video is not None and video.exists() and render_error is None else None,profile=None if profile is None else profile.metadata())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--actor',type=Path,required=True);p.add_argument('--observer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,default=10);p.add_argument('--seed',type=int,default=92061209);p.add_argument('--map-seconds',type=float,default=65.);p.add_argument('--videos',type=Path);p.add_argument('--quick',action='store_true');p.add_argument('--maps-only',action='store_true');p.add_argument('--camera-only',action='store_true');p.add_argument('--clean-link',action='store_true',help='Offline gait diagnostic only: disable random command/camera packet loss; preserve physics, noise, timing and all stop checks');p.add_argument('--camera-recovery',action='store_true',help='Diagnostic: bounded hold and fresh capture recovery; not real reconnect');p.add_argument('--step-degrees',type=int,default=0);p.add_argument('--relaxed-turns',action='store_true');a=p.parse_args()
    if not valid_step(a.step_degrees):p.error('--step-degrees must be 0..12')
    if a.step_degrees and not a.camera_only:p.error('step comparison requires --camera-only')
    if a.clean_link and not (a.maps_only and a.camera_only):p.error('--clean-link is for maps-only camera-only diagnostic evaluation')
    if a.seeds<1 or a.map_seconds<=0:p.error('positive seeds and seconds')
    torch.set_num_threads(1);actor=load_policy(a.actor);observer=load_observer(a.observer,a.actor);a.output.parent.mkdir(parents=True,exist_ok=True);modes=('A_ideal_oracle','B_v5_oracle','C_v5_camera','B_v6_oracle','C_v6_camera');report=dict(version=VERSION,engine=mujoco.__version__,actor_sha256=digest(a.actor),observer_sha256=digest(a.observer),motor_profile_sha256=digest(ROOT/'mg90s_v6.json'),timing_sha256=digest(os.environ['KKWAK_TIMING_PROFILE']) if os.getenv('KKWAK_TIMING_PROFILE') else None,status='running',network_profile=link_label(a.clean_link),camera_recovery=a.camera_recovery,step_degrees=a.step_degrees,relaxed_turns=a.relaxed_turns,results=[])
    if a.camera_only:modes=('C_v6_camera',)
    def save():
        t=a.output.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,allow_nan=False));t.replace(a.output)
    save()
    try:
        for i,(name,route,yaw,red,grid,seconds) in enumerate(cases(a.seed,a.map_seconds)):
            if a.maps_only and name not in ('exam','expert'):continue
            if a.quick and name not in ('forward','left90','right90','exam','expert'):continue
            for j in range(a.seeds):
                for mode in modes:
                    video=a.videos/f'{name}_{mode}.mp4' if a.videos and j==0 and name in ('exam','expert') and mode=='C_v6_camera' else None
                    row=rollout(actor,observer,route,yaw,red,grid,a.seed+i*10000+j,seconds,mode,video,clean_link=a.clean_link,camera_recovery=a.camera_recovery,step_degrees=a.step_degrees,relaxed_turns=a.relaxed_turns);row['case']=name;report['results'].append(row);save();print(name,mode,j,row['status'],row['elapsed_s'],'actor_steps',row['actor_steps'],'lost',row['lost_commands'],flush=True)
        report['status']='complete_simulation_only';save()
    except BaseException as e:report['status']='failed_or_interrupted';report['error']=str(e);save();raise
if __name__=='__main__':main()
