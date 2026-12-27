"""Export a complete offline model pair; never install or activate on a robot."""
import argparse, json, hashlib, sys
from pathlib import Path
import torch
import run
ROOT=Path(__file__).resolve().parent
run.bootstrap()
from model import ResearchActor
from kkwak_core.latent_control import load_policy
from kkwak_core.camera_observer import load_observer
from studio_latent_control_reference import load_policy as load_studio

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['main','baseline','smoke'],default='main');a=p.parse_args()
    if (ROOT/'runs/active.lock').exists():raise RuntimeError('Stop training and confirm worker exit before export')
    source=ROOT/'runs'/a.suite/'D_joint/checkpoint.pt'
    cp=torch.load(source,map_location='cpu',weights_only=True);sig=cp['signature'];pair=ROOT/'initial_weights/latest_pair'
    assert cp['schema']=='kkwak-research-only-v1' and sig['variant']=='D' and sig['mode']=='joint'
    assert sig['actor_sha256']==sha(pair/'actor.pt') and sig['observer_sha256']==sha(pair/'observer.pt')
    teacher=load_policy(pair/'actor.pt');model=ResearchActor('D',teacher);model.load_state_dict(cp['model'],strict=True);model.eval()
    state={k.removeprefix('rep.'):v for k,v in cp['model'].items()};assert all(torch.isfinite(v).all() for v in state.values())
    name='D_joint_path_'+str(cp['steps'])+'_'+a.suite;dest=ROOT/'exports'/name
    dest.mkdir(parents=True,exist_ok=False);actor=dest/'actor.pt'
    torch.save(dict(schema='kkwak-studio-joint-v1',variant='D',steps=cp['steps'],context_fraction=teacher.context_fraction,policy=state),actor)
    obs=torch.load(pair/'observer.pt',map_location='cpu',weights_only=True);obs['actor_sha256']=sha(actor);torch.save(obs,dest/'observer.pt')
    loaded=load_studio(actor);load_observer(dest/'observer.pt',actor)
    torch.manual_seed(123);h=torch.randn(16,4,38);t=torch.randn(16,8,8);t[:,:,7]=1
    with torch.no_grad():torch.testing.assert_close(loaded(h,t)[0],model(h,t)[0],rtol=1e-6,atol=1e-7)
    meta=dict(name=name,steps=cp['steps'],source_sha256=sha(source),input_dim=110,frozen_observer_source=sig['observer_sha256'],actor_sha256=sha(actor),observer_sha256=sha(dest/'observer.pt'),hardware_validated=False)
    (dest/'pair.json').write_text(json.dumps(meta,indent=2),encoding='utf8');print(dest)
if __name__=='__main__':main()
