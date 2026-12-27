"""Offline locomotion training profile; not used by live control."""
from dataclasses import replace
from .realism import Realism

TRAIN_LINK = "no_network_v1"
def training_profile(seed):
    # Keep physics, camera noise/bias/processing latency, PWM timing.
    # Remove command and camera packet loss, network ACK delay and network jitter.
    return replace(Realism.sample(seed), dropout=0., burst_start=0., burst_continue=0.,
                   camera_dropout=0., camera_burst_start=0., camera_burst_continue=0.,
                   jitter=False, command_delay_s=0.)
