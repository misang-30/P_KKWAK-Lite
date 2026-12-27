"""Common posture thresholds for the continuous-servo simulations."""
import math


FALL_RULE = "support_and_tilt_3steps_v1"
FALL_CONFIRM_STEPS = 3
LOW_HEIGHT_M = 0.018
MIN_SUPPORT_FEET = 2
TILT_UP_Z_LIMIT = math.cos(math.radians(55))


def posture_flags(height_m, up_z, feet_in_contact):
    """Accept scalar or batched inputs and return two warnings and inversion."""
    high_tilt = up_z < TILT_UP_Z_LIMIT
    low_support = (height_m < LOW_HEIGHT_M) & (feet_in_contact < MIN_SUPPORT_FEET)
    inverted = up_z < 0
    return high_tilt, low_support, inverted
