"""Controlled comparison: same Actor, ideal vs command-limited physics, oracle vs camera observer."""
import argparse,json,math,os
from pathlib import Path
from collections import deque
import numpy as np
import torch
from .latent_control import DirectPlant,load_policy,scene_tokens,DT
from .camera_observer import ObserverController,PosePacket,load_observer,camera_scene
from .realism import Realism, CameraStream, VERSION
from .map_routes import policy_route,load_grid,cell_center,red_cell_centers,position_cell

def evaluate(actor,observer,route,initial_yaw,red,legacy,use_camera,seed,seconds,grid=None,realism=None):
    rng=np.random.default_rng(seed)
    plant=DirectPlant(legacy=legacy,seed=seed,realism=realism)
    plant.reset_direct(x=float(route[0,0]),y=float(route[0,1]),yaw=initial_yaw,
                       friction=.55,strength=1.)
    controller=ObserverController(observer,actor,max_age_s=.18)
    pending=deque()
    latest=None
    idx=1
    start=plant.body_pose().copy()
    start_time=1.
    status="time_limit"
    drops=0
    captured=0
    next_capture=start_time
    stream=None if realism is None else CameraStream(realism,seed+101)
    camera_holds=0
    red_contacts=0
    visited_blue=set()
    k=-1
    while plant.elapsed_s < seconds:
        k+=1
        now=start_time+plant.elapsed_s
        pose=plant.body_pose()
        # Approximate 30fps camera sampled on the 40ms control grid; nominal delivery 50ms.
        if stream is not None:
            packet=stream.update(now,pose)
            if packet is not None: latest=PosePacket(packet[0],*packet[1])
            captured=stream.captured
        elif now+1e-8>=next_capture:
            next_capture+=1/30
            while next_capture<=now: next_capture+=1/30
            if rng.random()>=.02:
                noisy=pose+rng.normal(0,[.002,.002,math.radians(1.)])
                pending.append((now+.05,PosePacket(now,*noisy)))
                captured+=1
        while pending and pending[0][0]<=now+1e-8:
            _,latest=pending.popleft()
        if use_camera:
            est=controller.estimate(now,plant.previous,latest)
            if est is None:
                # Start with neutral until first fresh frame. Stop if an established stream expires.
                if latest is not None:
                    status="camera_stale";break
                camera_holds+=1
                action=plant.previous.copy()
            else: action=controller.policy(est[0],route,idx,red)
        else:
            tokens=camera_scene(pose,route,idx,red)
            with torch.inference_mode():
                action=actor(torch.as_tensor(np.asarray(plant.sensor_history)[None]),
                             torch.as_tensor(tokens[None]))[0][0].clamp(-1,1).numpy()
        red_contacts+=int(plant.direct_step(action,watch_red=red if len(red) else None))
        if plant.last_command is not None: drops+=int(plant.last_command.lost)
        pose=plant.body_pose()
        if plant.link_failed: status="watchdog";break
        if plant.last["fallen"]: status="fall";break
        if grid is not None:
            cell=position_cell(pose[:2])
            if cell is None or grid[cell]==1: status="map_violation";break
            if grid[cell]==4: visited_blue.add(cell)
            if grid[cell]==3 and len(visited_blue)<np.count_nonzero(grid==4): status="early_green";break
        if np.linalg.norm(pose[:2]-route[idx])<.04:
            idx+=1
            if idx==len(route):
                status="goal" if grid is None or len(visited_blue)==np.count_nonzero(grid==4) else "missing_blue";break
    delta=plant.body_pose()-start
    return dict(legacy=legacy,observer=use_camera,status=status,waypoints=idx-1,
                total_waypoints=len(route)-1,dx_m=float(delta[0]),dy_m=float(delta[1]),
                yaw_delta_deg=float(np.rad2deg((delta[2]+np.pi)%(2*np.pi)-np.pi)),
                elapsed_s=plant.elapsed_s,lost_commands=drops,captured_frames=captured,
                initial_camera_holds=camera_holds, red_contact_steps=red_contacts,blue_collected=len(visited_blue), profile=None if realism is None else realism.metadata())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--actor",type=Path,required=True)
    p.add_argument("--observer",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261209)
    p.add_argument("--map-seconds",type=float,default=40.)
    p.add_argument("--seeds",type=int,default=3)
    a=p.parse_args()
    if a.seeds<1 or a.map_seconds<=0: p.error("positive seeds and seconds required")
    torch.set_num_threads(1)
    actor=load_policy(a.actor); observer=load_observer(a.observer,a.actor)
    cases=[("forward",np.array([[0.,0.],[.14,0.]]),0.,np.empty((0,2)),None,10.),
           ("left90",np.array([[0.,0.],[0.,.14]]),0.,np.empty((0,2)),None,10.),
           ("right90",np.array([[0.,0.],[0.,-.14]]),0.,np.empty((0,2)),None,10.)]
    for name in ("exam","expert"):
        grid=load_grid(name)
        route=np.array([cell_center(c) for c in policy_route(name)])
        cases.append((name,route,np.pi/2,np.asarray(red_cell_centers(grid)).reshape(-1,2),grid,a.map_seconds))
    rows=[]
    for i,(name,route,yaw,red,grid,seconds) in enumerate(cases):
        for offset in range(a.seeds):
            seed=a.seed+i*10000+offset
            for label,legacy,camera,profile in (
                ("ideal_oracle",True,False,None),
                ("v3_oracle",False,False,None),
                ("v3_camera",False,True,None),
                ("v4_oracle",False,False,Realism.sample(seed)),
                ("v4_camera",False,True,Realism.sample(seed))):
                row=evaluate(actor,observer,route,yaw,red,legacy,camera,seed,seconds,grid,profile)
                row.update(case=name,condition=label,seed=seed);rows.append(row);print(row,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({"version":VERSION,"assumptions":"Randomized physical hypotheses; empirical successful-tick timing if configured; one-way delay approximated by half ACK; camera latency and loss still hypotheses", "timing_profile":os.getenv("KKWAK_TIMING_PROFILE"),"results":rows},indent=2))
if __name__=="__main__": main()
