"""Fixed held-out CPU evaluation for pair and independent oracle Actor selection."""
import argparse, json, math
from pathlib import Path
from .train_observer_offline import atomic_json,setup_env,sha

def scores(rows):
    result={}
    for mode in ('B_v6_oracle','C_v6_camera'):
        r=[v for v in rows if v['condition']==mode]
        if not r:raise ValueError('missing evaluation mode')
        n=len(r);goals=sum(v['status']=='goal' for v in r)
        result[mode]=dict(score=[goals/n,-sum(v['status'] in ('early_green','map_violation','fall','false_goal') for v in r)/n,-sum(v['red_contact_fraction'] for v in r)/n,-sum(v['elapsed_s'] if v['status']=='goal' else 65. for v in r)/n],episodes=n,goals=goals)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--pair',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,default=3);p.add_argument('--transitions',type=int,required=True);a=p.parse_args()
    setup_env()
    from .evaluate_v6 import cases,rollout,load_policy,load_observer
    import torch
    torch.set_num_threads(1);actor=load_policy(a.pair/'actor.pt');observer=load_observer(a.pair/'observer.pt',a.pair/'actor.pt');rows=[]
    for i,(name,route,yaw,red,grid,seconds) in enumerate(cases(92061209,65.)):
        if name not in ('exam','expert'):continue
        for j in range(a.seeds):
            for mode in ('B_v6_oracle','C_v6_camera'):
                row=rollout(actor,observer,route,yaw,red,grid,92061209+i*10000+j,seconds,mode,clean_link=True);row['case']=name;rows.append(row)
                print('HELDOUT',name,j,mode,row['status'],flush=True)
    atomic_json(a.output,dict(status='complete_simulation_only',transitions=a.transitions,seeds=a.seeds,actor_sha256=sha(a.pair/'actor.pt'),observer_sha256=sha(a.pair/'observer.pt'),network_profile='diagnostic_no_random_packet_loss',scores=scores(rows),results=rows))
if __name__=='__main__':main()
