import json,hashlib,torch
from pathlib import Path
import run
run.bootstrap()
from model import ResearchActor
from kkwak_core.latent_control import load_policy
from kkwak_core.camera_observer import load_observer
from maps_p1_mujoco.path_reward import segment_geometry,path_terms
from studio_latent_control_reference import load_policy as studio_load
R=Path(__file__).resolve().parent;cfg=json.loads((R/'settings.json').read_text());p=R/'initial_weights';ref=R.parents[1]/'reference'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(p/'D_joint_200M.pt')==cfg['base_sha256'];d=torch.load(p/'D_joint_200M.pt',map_location='cpu',weights_only=True);assert d['steps']==200000000
assert sha(p/'latest_pair/actor.pt')==d['signature']['actor_sha256'];assert sha(p/'latest_pair/observer.pt')==d['signature']['observer_sha256']
teacher=load_policy(p/'latest_pair/actor.pt');load_observer(p/'latest_pair/observer.pt',p/'latest_pair/actor.pt');m=ResearchActor('D',teacher);m.load_state_dict(d['model'],strict=True);m.eval();deployed=torch.load(ref/'actor.pt',map_location='cpu',weights_only=True)
assert set(deployed['policy'])=={k.removeprefix('rep.') for k in d['model']};assert all(torch.equal(v,deployed['policy'][k.removeprefix('rep.')]) for k,v in d['model'].items())
print('PASS original 200M checkpoint and deployed actor exact tensor identity')
h=torch.randn(4,4,38);t=torch.randn(4,8,8);t[:,:,7]=1
with torch.no_grad():torch.testing.assert_close(m(h,t)[0],studio_load(ref/'actor.pt')(h,t)[0],rtol=1e-6,atol=1e-7)
print('PASS deployment inference parity')
m.configure('joint');a,v,aux=m(h,t);(a.square().mean()+v.square().mean()+m.reconstruction_loss(h,aux)).backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
print('PASS joint actor/critic backward')
o=torch.zeros(6,2);b=torch.tensor([[.14,0.]]).expand_as(o);q=torch.tensor([[.02,0],[.02,.01],[.02,.03],[.02,.07],[.16,0],[-.02,0]])
r,e,ds=path_terms(q-torch.tensor([[.005,0]]),q,o,b,cfg['path_reward'],.04)
assert r[0]>r[1]>r[2]>r[3];assert torch.isclose(e[4],torch.tensor(.02));assert torch.isclose(e[5],torch.tensor(.02));assert ds[4]==0 and ds[5]==0
rr,_,_=path_terms(q[:1],q[:1]-torch.tensor([[.005,0]]),o[:1],b[:1],cfg['path_reward'],.04);assert rr<0
_,err,_=segment_geometry(torch.tensor([[.07,.04]]),o[:1],b[:1]);assert torch.isclose(err,torch.tensor([.04])).all()
_,err,_=segment_geometry(torch.tensor([[0.,.04]]),o[:1],o[:1]);assert torch.isfinite(err).all()
print('PASS ordered finite segment, offset penalty monotonicity, reverse, overshoot and degenerate segment')
print('CPU checks passed; not a GPU physics training test.')
