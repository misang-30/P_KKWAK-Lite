"""GPU supervised training for the waypoint MLP, exporting the legacy .npz format."""
from pathlib import Path
import numpy as np
import torch
from .controller_mlp import teacher_control
from .device import resolve_device

def train_controller(output, samples=20_000, epochs=120, seed=7, device="cuda", batch_size=1024):
    if min(samples,epochs,batch_size)<=0: raise ValueError("training sizes must be positive")
    device=resolve_device(device);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    distance=rng.uniform(0,1,samples); angle=rng.uniform(-np.pi,np.pi,samples)
    features=np.column_stack([distance,np.sin(angle),np.cos(angle),np.ones(samples)]).astype(np.float32)
    x=torch.as_tensor(features,device=device)
    y=torch.as_tensor(teacher_control(features),device=device)
    net=torch.nn.Sequential(torch.nn.Linear(4,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    for epoch in range(epochs):
        order=torch.randperm(samples,device=device)
        for start in range(0,samples,batch_size):
            idx=order[start:start+batch_size];opt.zero_grad()
            loss=torch.nn.functional.mse_loss(net(x[idx]),y[idx]);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.0);opt.step()
        if epoch==0 or (epoch+1)%20==0:
            print(f"epoch={epoch+1} mse={loss.item():.6f} device={device}")
    with torch.no_grad():mse=torch.nn.functional.mse_loss(net(x),y).item()
    data={"controller_sizes":np.array([4,32,32,2],dtype=np.int32)}
    for i,layer in enumerate(m for m in net if isinstance(m,torch.nn.Linear)):
        data[f"controller_w{i}"]=layer.weight.detach().cpu().numpy().T.copy()
        data[f"controller_b{i}"]=layer.bias.detach().cpu().numpy().copy()
    Path(output).parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,**data)
    print(f"Saved {output}; training MSE={mse:.8f}; device={device}")
    return net,mse
