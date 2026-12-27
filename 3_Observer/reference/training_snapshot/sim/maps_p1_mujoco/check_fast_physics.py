"""Local GPU validation gate. A failure never changes the original checkpoint."""
import argparse
import torch
import warp as wp
from mg90s_v6 import torque_step, passive_friction
from .warp_motor_v6_fast import motor_tick, kernel_constants
from .warp_latent_routes import WarpRoutes


def torque_parity():
    dev='cuda:0'; n=64
    rng=torch.Generator(device=dev).manual_seed(102)
    rand=lambda *shape: torch.rand(shape, device=dev, generator=rng)
    q=(rand(n,16)-.5)*3; v=(rand(n,16)-.5)*30
    qi=torch.arange(0,16,2,device=dev,dtype=torch.int32); vi=qi.clone()
    target=(rand(n,8)-.5)*3; old=(rand(n,8)-.5)*.4
    voltage=3.8+rand(n,1)*2.4; speed=.65+rand(n,8)*.4; strength=.65+rand(n,8)*.4
    deadband=rand(n,8)*.01; failed=rand(n)>.9
    ctrl=torch.zeros_like(old); force=torch.zeros_like(v); prev=old.clone()
    idx=qi.long(); ref=old.clone()
    tensors=[q,v,qi,vi,target,prev,voltage,speed,strength,deadband,failed,ctrl,force]
    args=[wp.from_torch(t) for t in tensors]+kernel_constants(.001)
    stream=wp.stream_from_torch(torch.cuda.current_stream())
    for _ in range(40):
        ref=torque_step(q[:,idx],v[:,idx],target,ref,voltage,speed,strength,deadband,.001)[0]
        ref=torch.where(failed[:,None],0.,ref)
        wp.launch(motor_tick,n,args,stream=stream)
        torch.testing.assert_close(ctrl,ref,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(prev,ref,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(force[:,idx],-passive_friction(v[:,idx]),atol=2e-7,rtol=2e-5)
        q.add_(.001*v)
    print('Torque/friction parity: PASS (64 worlds x 40 ticks, including link failure)',flush=True)


def run(backend):
    env=WarpRoutes(8,'cuda:0',9022,map_bank_size=32,physics_backend=backend,use_graph=True)
    rng=torch.Generator(device='cuda:0').manual_seed(9128)
    snapshots=[]
    for tick in range(12):
        if tick==6:
            env.reset(torch.arange(8,device='cuda:0')%2==0)
        action=torch.rand((8,8),device='cuda:0',generator=rng)*2-1
        reward,done,success,touched=env.step(action)
        snapshots.append({k:v.detach().cpu().clone() for k,v in dict(qpos=env.qpos,qvel=env.qvel,
            torque=env.motor_torque,history=env.history,position=env.position,reward=reward,
            done=done,success=success,touched=touched,index=env.index,layout=env.layout_id).items()})
        if env.capacity_failures(): raise RuntimeError('capacity overflow during validation')
    torch.cuda.synchronize()
    if backend=='graph' and env.graph is None: raise RuntimeError('graph was not captured')
    return snapshots


def main():
    p=argparse.ArgumentParser();p.add_argument('backend',choices=['fused','graph']);a=p.parse_args()
    torch.set_num_threads(1);torch.cuda.set_stream(torch.cuda.Stream());wp.init();wp.set_device('cuda:0')
    torque_parity()
    reference=run('eager'); candidate=run(a.backend)
    for i,(x,y) in enumerate(zip(reference,candidate)):
        for key in x:
            try:
                if x[key].is_floating_point():
                    # Short-horizon numerical gate; contact dynamics can amplify float roundoff.
                    tol={'qpos':.003,'qvel':.12,'torque':.008,'history':.035,'position':.001,'reward':.03}[key]
                    torch.testing.assert_close(x[key],y[key],atol=tol,rtol=.002)
                else:
                    torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
            except AssertionError as exc: raise RuntimeError(f'{a.backend}: step {i}, {key}: {exc}') from exc
    print(f'{a.backend}: short closed-loop parity PASS. Long-run evaluation still required.',flush=True)

if __name__=='__main__': main()
