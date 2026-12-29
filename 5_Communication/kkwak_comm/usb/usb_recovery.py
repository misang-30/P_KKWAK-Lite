"""Stopped USB recovery; initial MOVE authorizes camera-only automatic resume."""
import time
import numpy as np
from ..core.recovery import StandSettle, RecoveryBlocked
from ..usb.transport import USB
from .usb_session import preflight, prepare_stand


def wait_for_camera(args, grid, end, get_camera, clock, *, sleep=time.sleep):
    """Only measured, distinct, stable samples on the original map count."""
    stable = StandSettle(clock())
    pitch = (args.pitch_x, args.pitch_y)
    last_message = None
    while clock() < end:
        try:
            pkt, measured_grid, _ = get_camera(args.state, pitch, args.max_age)
            if not np.array_equal(grid, measured_grid):
                raise ValueError('Locked map changed; restore the original map or cancel.')
            pose = np.array([pkt.x_m, pkt.y_m, pkt.yaw_rad])
            if clock()-pkt.capture_s > args.max_age:
                raise ValueError('Camera frame expired.')
            if stable.accept(pkt.capture_s, pose):
                return True
            last_message = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            stable = StandSettle(clock())
            if str(exc) != last_message:
                print('Waiting stopped for camera:', exc, flush=True)
                last_message = str(exc)
        sleep(.025)
    return False


def resume_stopped_usb(args, device, planner, grid, end, reason, record, get_camera, clock,
                       *, gates, auto_resume=False, approve=input, sleep=time.sleep):
    """HALT proof -> fresh measured camera -> camera-only auto resume or MOVE -> new USB token.

    No SET/ARM during recovery; do not reuse an unknown-delivery sequence.
    A stop without positive acknowledgement is a terminal safety fault.
    """
    baseline = device.initial_stats
    record(dict(kind='usb_recovery_begin', control_s=clock(), reason=str(reason)))
    if device.halt() != 'OBS1 HALTED 1' or not device.halt_confirmed:
        raise RecoveryBlocked('USB HALT unconfirmed; use physical servo power switch.')
    print('USB PAUSED: motor outputs disabled. Camera and session stay open.', flush=True)
    record(dict(kind='usb_recovery_stopped', control_s=clock()))
    while clock() < end:
        if not wait_for_camera(args, grid, end, get_camera, clock, sleep=sleep):
            return False
        if auto_resume:
            print('Camera recovered. Automatic resume: verifying USB and fresh pose.', flush=True)
            record(dict(kind='usb_camera_auto_resume', control_s=clock()))
        else:
            print('Camera recovered. Robot remains stopped.', flush=True)
            question = 'Type MOVE to resume or STOP to end: '
            if getattr(reason, 'detail', None):
                question += ' | ' + reason.detail
            decision = approve(question).strip().upper()
            if decision == 'STOP':
                return False
            if decision != 'MOVE':
                continue
        if clock() >= end:
            return False
        try:
            # Verify again before any motor command.
            preflight(device, args.robot_id, require_idle=True)
            stats = device.stats()
            if baseline is not None:
                if stats is None or stats['boot_id'] != baseline['boot_id']:
                    raise RecoveryBlocked('USB boot identity changed; start a new session manually.')
                if stats['batch_faults'] != baseline['batch_faults']:
                    raise RecoveryBlocked('New PCA bus fault; inspect hardware before restarting.')
            if not wait_for_camera(args, grid, min(end,clock()+.7), get_camera, clock, sleep=sleep):
                print('Camera changed during recovery; remain stopped and wait for fresh frames.',flush=True)
                continue
            # Reinitialize the SAME object so both drive and outer finally own
            # the new token. Only after confirmed HALT and verified recovery.
            stream, timeout = device.stream, device.timeout
            ack_query, max_step = device.supports_ack_query, device.max_step
            USB.__init__(device, stream, timeout=timeout)
            device.initial_stats = baseline
            device.supports_ack_query, device.max_step = ack_query, max_step
            prepare_stand(args, device, planner, gates=gates, expected_grid=grid)
            record(dict(kind='usb_recovery_ready', control_s=clock()))
            return True
        except RecoveryBlocked:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Stand may have been issued. Stop it before retrying.
            # Unknown stop remains fatal.
            if device.halt() != 'OBS1 HALTED 1' or not device.halt_confirmed:
                raise RecoveryBlocked('USB recovery stop unconfirmed; use servo power switch.') from exc
            record(dict(kind='usb_recovery_retry', control_s=clock(), reason=str(exc)))
            print('Recovery not ready; still stopped:', exc, flush=True)
            sleep(.1)
    return False
