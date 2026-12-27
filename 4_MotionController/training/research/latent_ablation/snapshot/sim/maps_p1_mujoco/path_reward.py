"""Ordered finite-segment path tracking reward, simulation truth for reward only."""
import torch

def segment_geometry(position, origin, target):
    v=target-origin
    length=v.norm(dim=-1).clamp_min(1e-8)
    unit=v/length.unsqueeze(-1)
    delta=position-origin
    along=(delta*unit).sum(-1)
    s=along.clamp_min(0).minimum(length)
    nearest=origin+s.unsqueeze(-1)*unit
    error=(position-nearest).norm(dim=-1)
    signed_cross=unit[...,0]*delta[...,1]-unit[...,1]*delta[...,0]
    return s,error,signed_cross

def path_terms(previous,position,origin,target,config,dt):
    s0,e0,c0=segment_geometry(previous,origin,target)
    s1,e1,c1=segment_geometry(position,origin,target)
    ds=s1-s0
    scale=config['error_scale_m']
    # Positive progress is discounted off the line; negative progress is not.
    quality=torch.exp(-((.5*(e0+e1))/config['progress_gate_m']).square())
    progress=config['progress_weight']*(ds.clamp_min(0)*quality+ds.clamp_max(0))
    # Costs scale with physical elapsed time, not controller tick frequency.
    factor=dt/.04
    penalty=config['cross_weight']*(e1/scale).square().clamp(max=9.)*factor
    lateral=config['lateral_change_weight']*((c1-c0)/scale).square().clamp(max=4.)
    recovery=config['recovery_weight']*(e0-e1)
    return progress-penalty-lateral+recovery,e1,ds
