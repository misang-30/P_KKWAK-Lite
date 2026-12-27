"""Offline evaluation profiles, including matched training profile; never used by live control."""
from dataclasses import replace
from .realism import Realism
from .training_link import training_profile, TRAIN_LINK

LOSS_FIELDS=('dropout','burst_start','camera_dropout','camera_burst_start')

def evaluation_profile(seed, clean_link=False):
    if clean_link == TRAIN_LINK: return training_profile(seed)
    p=Realism.sample(seed)
    return replace(p, **dict.fromkeys(LOSS_FIELDS, 0.0)) if clean_link else p

def link_label(clean_link):
    if clean_link == TRAIN_LINK: return TRAIN_LINK
    return 'diagnostic_no_random_packet_loss' if clean_link else 'randomized_link_stress'
