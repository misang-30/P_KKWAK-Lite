"""Reconstructed educational PPO trainer; not the lost original."""
import argparse, csv, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]/'2_PathPlanner'
sys.path.insert(0,str(ROOT))
from core.led_rl.environment import LEDGridEnv
from core.led_rl.rules import RULESET
import torch
from torch import nn
from torch.distributions import Categorical

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        def net(n): return nn.Sequential(nn.Linear(136,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,n))
        self.actor=net(5); self.critic=net(1)
    def dist(self,x,mask): return Categorical(logits=self.actor(x).masked_fill(~mask,-1e9))

def export(model,path):
    data={'ruleset':np.array(RULESET),'actor_sizes':np.array([136,256,256,5]),'source_format':np.array('reconstructed-educational-ppo')}
    for i,layer in enumerate(model.actor[::2]):
        data[f'actor_w{i}']=layer.weight.detach().cpu().numpy().T
        data[f'actor_b{i}']=layer.bias.detach().cpu().numpy()
    np.savez(path,**data)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--updates',type=int,default=100);p.add_argument('--envs',type=int,default=16);p.add_argument('--steps',type=int,default=64);p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=42);p.add_argument('--out',type=Path,default=Path(__file__).parent/'runs'/'demo');a=p.parse_args()
    if min(a.updates,a.envs,a.steps)<1: p.error('positive counts required')
    a.out.mkdir(parents=True,exist_ok=False); torch.manual_seed(a.seed); np.random.seed(a.seed);torch.set_num_threads(2)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    m=Model().to(device); opt=torch.optim.Adam(m.parameters(),lr=2e-4)
    envs=[LEDGridEnv(seed=a.seed+i) for i in range(a.envs)]; obs=np.stack([e.reset()[0] for e in envs]); tensor=lambda x:torch.as_tensor(x,device=device)
    export(m,a.out/'initial.npz')
    with (a.out/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['update','transitions','episodes','success_rate','mean_reward','loss'])
        for u in range(1,a.updates+1):
            X=[];M=[];A=[];L=[];V=[];R=[];D=[];scores=[];success=[]
            for _ in range(a.steps):
                x=tensor(obs);mask=tensor(np.stack([e.action_mask() for e in envs]))
                with torch.no_grad():
                    dist=m.dist(x,mask); act=dist.sample(); lp=dist.log_prob(act); val=m.critic(x).squeeze(-1)
                X.append(x);M.append(mask);A.append(act);L.append(lp);V.append(val)
                nxt=[]; rewards=[]; dones=[]
                for e,action in zip(envs,act.cpu().tolist()):
                    o,r,t,tr,info=e.step(action);done=t or tr;rewards.append(r);dones.append(done)
                    if done: scores.append(info['score']);success.append(info['event']=='goal');o=e.reset()[0]
                    nxt.append(o)
                obs=np.stack(nxt);R.append(tensor(np.array(rewards,np.float32)));D.append(tensor(np.array(dones,np.float32)))
            with torch.no_grad():
                nv=m.critic(tensor(obs)).squeeze(-1); gae=torch.zeros_like(nv); adv=[]
                for r,d,v in reversed(list(zip(R,D,V))):
                    gae=r+.99*nv*(1-d)-v+.99*.95*(1-d)*gae;adv.append(gae);nv=v
                adv=torch.stack(adv[::-1]).flatten(); values=torch.cat(V); returns=adv+values;adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            x,mask,act,old=map(torch.cat,(X,M,A,L)); n=len(act)
            for _ in range(8):
                for idx in torch.randperm(n,device=device).split(256):
                    dist=m.dist(x[idx],mask[idx]);ratio=(dist.log_prob(act[idx])-old[idx]).exp(); aa=adv[idx]
                    loss=-torch.minimum(ratio*aa,ratio.clamp(.85,1.15)*aa).mean()+.5*(m.critic(x[idx]).squeeze(-1)-returns[idx]).square().mean()-.01*dist.entropy().mean()
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),.5);opt.step()
            row=[u,u*n,len(scores),np.mean(success) if scores else '',np.mean(scores) if scores else '',loss.item()];writer.writerow(row);f.flush();print(row,flush=True)
            export(m,a.out/'latest.npz')
            torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'update':u},a.out/'latest.pt')
if __name__=='__main__':main()
