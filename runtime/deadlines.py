from .settings import TRACKING_GAP_S, LAST_ACK_HOLD_S, SEND_GUARD_S


def send_deadline(capture, end, max_age):
    return min(capture + max_age, end) - SEND_GUARD_S


def ack_budget(now, last_ack, end):
    return min(last_ack + LAST_ACK_HOLD_S, end) - now - SEND_GUARD_S


def tracking_hold_deadline(now, last_ack, end):
    # A hold is not permission to transmit an old target. Bound it by the
    # original last-command/watchdog margin, not by an already expired frame.
    return min(now + TRACKING_GAP_S, last_ack + LAST_ACK_HOLD_S, end)


def safe_budget(now, capture, ack, end, max_age):
    return min(capture + max_age, ack + LAST_ACK_HOLD_S, end) - now - 0.005


def can_defer(now, ack, end):
    return min(ack + LAST_ACK_HOLD_S, end) - now > 0.035
