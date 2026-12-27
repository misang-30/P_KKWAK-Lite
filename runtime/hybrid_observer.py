"""Causal finite-history physical prior, with GRU residual and conditional uncertainty.
No truth state input. Joint loads are unknown in the deployed robot; this is a nominal
prior, not a claim of observability. Supervised training in full physics is required.
"""
import torch
from torch import nn
from .mg90s_v6 import H, limits
from kkwak_comm.core.command_contract import NEUTRAL,SCALE


def joint_prior(sequence):
    # History format: [...,0:2] relative XY, [3] cos yaw, [6] elapsed/40ms,
    # [7:15] ACK command normalized relative to neutral. Reconstruct PWM-equivalent
    # position (not encoder measurements). At most 160 ms recorded spacing.
    device=sequence.device; dtype=sequence.dtype
    neutral=torch.as_tensor(NEUTRAL,device=device,dtype=dtype)
    scale=torch.as_tensor(SCALE,device=device,dtype=dtype)
    low=(10-neutral).deg2rad(); high=(170-neutral).deg2rad()
    def target(row):
        angle=(neutral+scale*row[:,7:]).round().clamp(10,170)
        us=(1500+(angle-90)*(1000/90)+.5).floor()
        ticks=((us*25+61)/122).floor()
        return (90+(ticks*122/25-1500)/(1000/90)-neutral).deg2rad().clamp(low,high)
    batch=sequence.shape[0]; q=sequence.new_zeros((batch,8)); vel=q.clone(); tau=q.clone()
    seen=torch.zeros((batch,1),dtype=torch.bool,device=device)
    for i in range(sequence.shape[1]):
        row=sequence[:,i]; valid=row[:,2:4].square().sum(1,keepdim=True)>.5
        cmd=target(row); first=valid & ~seen
        # initial joint state not identifiable; assume previous target and zero velocity.
        q=torch.where(first,cmd,q); seen=seen|valid
        elapsed=(row[:,6:7]*.04).clamp(0,.16)
        dt=torch.where(valid & ~first,elapsed,0.)
        # Stable analytic nominal servo response. No measured load/shaft feedback.
        # Exact exponential velocity lag for a held velocity target, then integrate.
        # No command-rate restriction: only predicted physical shaft speed.
        speed,_=limits(H['supply_v']-.15)
        err=cmd-q
        error=err.sign()*(err.abs()-.002).clamp_min(0.)
        desired=(error/.035).clamp(-float(speed),float(speed))
        lag=torch.where(desired*vel<0,.025,.012)
        decay=torch.exp(-dt/lag)
        dq=desired*dt+(vel-desired)*lag*(1-decay)
        proposed=q+dq
        crossing=(err*(cmd-proposed)<0)&(dq*err>0)
        vel=desired+(vel-desired)*decay
        q=torch.where(crossing,cmd,proposed).clamp(low,high)
        vel=torch.where(crossing|((q<=low)&(vel<0))|((q>=high)&(vel>0)),0.,vel)
    return torch.cat((q/scale.deg2rad(),vel/10.),dim=-1)


class PhysicsResidual(nn.Module):
    def __init__(self):
        super().__init__()
        # Gate initialized at 0.119: preserve most existing GRU inference before training.
        self.gate=nn.Parameter(torch.full((16,),-2.))
        self.net=nn.Sequential(nn.Linear(16+38+3,64),nn.SiLU(),nn.Linear(64,32))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,prior,state,extrapolation):
        correction,logvar=self.net(torch.cat((prior,state,extrapolation),dim=-1)).chunk(2,-1)
        # Equivalent to physics prior + learned GRU-based residual, with bounded correction.
        joint=prior+(1-self.gate.sigmoid())*(state[:,:16]-prior)+.5*correction.tanh()
        return joint,logvar.clamp(-7.,4.)
