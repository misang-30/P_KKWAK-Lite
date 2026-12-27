"""Vectorized SI-unit MG90S engineering approximation, same equations for NumPy and Torch.
No rate cap on command. Physics engine integrates motor torque and articulated load.
All controller, current and supply parameters are hypotheses, not measured MG90S curves.
"""
import json, math
from pathlib import Path
import numpy as np
PROFILE=json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
S=PROFILE['spec']; H=PROFILE['hypotheses']; KGFCM=.0980665

def _backend(x):
    if type(x).__module__.startswith('torch'):
        import torch
        return torch
    return np

def _clip(b,x,lo,hi):
    return b.clamp(x,min=lo,max=hi) if b is not np else np.clip(x,lo,hi)

def limits(voltage):
    b=_backend(voltage)
    # bounded linear interpolation/extrapolation to model undervoltage, not approval of voltage.
    speed=(600+(voltage-4.8)*(750-600)/1.2)*math.pi/180
    torque=(1.8+(voltage-4.8)*(2.2-1.8)/1.8)*KGFCM
    return _clip(b,speed,0.,750*math.pi/180),_clip(b,torque,0.,2.2*KGFCM)

def load_speed(voltage,load):
    b=_backend(load); omega,stall=limits(voltage)
    return omega*_clip(b,1-b.abs(load)/(stall+1e-9),0.,1.)

def torque_step(q,qd,target,previous,voltage,speed_factor,torque_factor,deadband_rad,dt,*,measured_bus=None):
    """Last torque feeds shared voltage sag; rate envelope reduces motoring torque,
    not commanded angle. Braking remains stall-limited. External load is integrated by plant.
    Shapes (...,8); supply can be scalar or (...,1). Return shaft torque and current proxy.
    """
    b=_backend(q)
    mean=b.mean(b.abs(previous),axis=-1,keepdims=True) if b is np else previous.abs().mean(dim=-1,keepdim=True)
    _,nominal=limits(voltage)
    current=8*(H['idle_current_a']+(H['stall_current_a']-H['idle_current_a'])*_clip(b,mean/(nominal+1e-9),0.,1.))
    bus=_clip(b,voltage-H['supply_resistance_ohm']*current,0.,6.) if measured_bus is None else measured_bus
    w,stall=limits(bus); w=w*speed_factor; stall=stall*torque_factor
    error=target-q
    effective=b.sign(error)*_clip(b,b.abs(error)-deadband_rad,0.,10.)
    demand=H['kp_nm_rad']*effective-H['kd_nm_s_rad']*qd
    # Motoring torque speed envelope; countertorque allowed for braking.
    envelope=stall*_clip(b,1-b.maximum(b.sign(demand)*qd,qd*0)/(w+1e-9),0.,1.)
    desired=b.minimum(b.maximum(demand,-envelope),envelope)
    tau=b.where(desired*previous<0,H['reversal_tau_s']+q*0,H['motor_tau_s']+q*0)
    alpha=1-b.exp(-dt/tau)
    torque=previous+alpha*(desired-previous)
    # Stored torque also cannot exceed instantaneous voltage/velocity envelope.
    torque=b.minimum(b.maximum(torque,-stall),stall)
    return torque,bus,current

def passive_friction(qd):
    b=_backend(qd)
    # Smooth stiction approximation near zero; does not identify exact static friction.
    return (H['coulomb_nm']+(H['stiction_nm']-H['coulomb_nm'])*b.exp(-b.abs(qd)/.15))*b.tanh(qd/.03)

def isolated_step(q,qd,torque,target,voltage,load,dt,speed_factor=1.,torque_factor=1.,deadband_rad=.002,inertia=None):
    """Independent-joint ODE only; cannot predict foot contacts or body locomotion."""
    b=_backend(q); J=H['isolated_effective_inertia_kg_m2'] if inertia is None else inertia
    motor,bus,current=torque_step(q,qd,target,torque,voltage,speed_factor,torque_factor,deadband_rad,dt)
    qdd=(motor-load-H['joint_damping_nm_s_rad']*qd-passive_friction(qd))/J
    vel=qd+dt*qdd
    return q+dt*vel,vel,motor,bus,current
