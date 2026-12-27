"""Experimental fused MG90S torque kernel; same engineering equations as mg90s_v6.
One thread per world reads all eight previous torques before writing any.
Only enable after local CUDA parity test; no change to the model or integration dt.
"""
import math
import warp as wp
from mg90s_v6 import H, KGFCM

@wp.kernel(enable_backward=False)
def motor_tick(q: wp.array2d[float], v: wp.array2d[float],
               qi: wp.array[int], vi: wp.array[int], targets: wp.array2d[float],
               previous: wp.array2d[float], voltage: wp.array2d[float],
               speed: wp.array2d[float], strength: wp.array2d[float],
               deadband: wp.array2d[float], failed: wp.array[wp.bool],
               ctrl: wp.array2d[float], force: wp.array2d[float],
               dt: float, idle: float, stall_current: float, resistance: float,
               kp: float, kd: float, tau: float, reversal_tau: float,
               coulomb: float, stiction: float):
    world = wp.tid()
    mean = float(0.0)
    for j in range(8):
        mean += wp.abs(previous[world,j])
    mean *= 0.125
    volts = voltage[world,0]
    nominal = wp.clamp((1.8 + (volts-4.8)*0.4/1.8)*0.0980665, 0.0, 2.2*0.0980665)
    current = 8.0*(idle+(stall_current-idle)*wp.clamp(mean/(nominal+1.e-9),0.0,1.0))
    bus = wp.clamp(volts-resistance*current,0.0,6.0)
    w0 = wp.clamp((600.0+(bus-4.8)*150.0/1.2)*0.017453292519943295,0.0,750.0*0.017453292519943295)
    s0 = wp.clamp((1.8+(bus-4.8)*0.4/1.8)*0.0980665,0.0,2.2*0.0980665)
    for j in range(8):
        omega = v[world,vi[j]]
        error = targets[world,j]-q[world,qi[j]]
        effective = wp.sign(error)*wp.clamp(wp.abs(error)-deadband[world,j],0.0,10.0)
        demand = kp*effective-kd*omega
        stall = s0*strength[world,j]
        envelope = stall*wp.clamp(1.0-wp.max(wp.sign(demand)*omega,0.0)/(w0*speed[world,j]+1.e-9),0.0,1.0)
        desired = wp.clamp(demand,-envelope,envelope)
        old = previous[world,j]
        time_constant = tau
        if desired*old < 0.0:
            time_constant = reversal_tau
        torque = wp.clamp(old+(1.0-wp.exp(-dt/time_constant))*(desired-old),-stall,stall)
        if failed[world]:
            torque = 0.0
        previous[world,j] = torque
        ctrl[world,j] = torque
        force[world,vi[j]] = -(coulomb+(stiction-coulomb)*wp.exp(-wp.abs(omega)/0.15))*wp.tanh(omega/0.03)


def kernel_constants(dt):
    return [float(dt)]+[float(H[k]) for k in ('idle_current_a','stall_current_a','supply_resistance_ohm','kp_nm_rad','kd_nm_s_rad','motor_tau_s','reversal_tau_s','coulomb_nm','stiction_nm')]
