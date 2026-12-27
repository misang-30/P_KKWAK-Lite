"""Explicit USB-only startup; no network or automatic motion recovery."""
import re
import time
import numpy as np


def choose_port(port=None):
    if port is None:
        from serial.tools import list_ports
        ports=list(list_ports.comports())
        for p in ports:
            print(f'{p.device}  {p.description}')
        if not ports:
            raise OSError('No serial port. Connect a data-capable USB cable and check Device Manager.')
        port=input('USB COM port (e.g. COM7): ').strip()
    if not re.fullmatch(r'COM[1-9][0-9]*|/dev/[A-Za-z0-9_/.-]+',port,re.I):
        raise ValueError('Invalid serial port. Enter COM7 or the actual listed port.')
    return port.upper() if port.lower().startswith('com') else port


def open_usb(port):
    import serial
    stream=serial.Serial(port=None,baudrate=115200,timeout=.005,write_timeout=.035)
    stream.dtr=False
    stream.rts=False
    stream.port=choose_port(port)
    stream.open()
    return stream


def preflight(device, robot_id, require_idle=False):
    """Read-only identity and status before any actuation. Do not stop unknown devices."""
    stream=device.stream
    stream.reset_input_buffer()
    device.partial=b''
    packet=b'\nstatus\n'
    if stream.write(packet)!=len(packet): raise OSError('Incomplete USB status write.')
    end=time.monotonic()+4.
    identity=None; running=None; partial=b''; boot_line=None
    while time.monotonic()<end:
        partial+=stream.read(max(1,min(256,stream.in_waiting)))
        while b'\n' in partial:
            line,partial=partial.split(b'\n',1)
            line=line.decode('ascii',errors='replace').strip()
            match=re.fullmatch(r'FW=(\S+) ID=([0-9A-Fa-f]{4})',line)
            if match:
                if match[2].upper()!=str(robot_id).upper(): raise OSError('USB robot ID mismatch; no motion requested.')
                identity=match[1]
            if line.startswith('BOOT='): boot_line=line
            match=re.match(r'PCA=([01]) stopped=([01]) running=([01])\b',line)
            if match: running=match[3]=='1'
        if len(partial)>4096: raise OSError('Invalid USB status stream.')
        if identity is not None and running is not None: break
    if identity is None or running is None: raise OSError('USB firmware identity/status not confirmed.')
    # Carry over any incomplete debug line; OBS1 INFO is separately acknowledged.
    device.partial=partial
    pca,stand,active=device.check()
    print(f'USB verified | ID {robot_id} | firmware {identity} | PCA {pca} | Stand {stand} | active {active} | running {running}',flush=True)
    if boot_line: print(boot_line,flush=True)
    print("USB ACK query:","supported" if device.supports_ack_query else "legacy firmware (update recommended)",flush=True)
    if require_idle and (not pca or active or running):
        raise OSError('USB robot not idle/ready. Stop other controllers and check PCA/servo power.')
    return pca,stand,active


def prepare_stand(args,device,planner,*,gates,expected_grid=None):
    """MOVE must already be confirmed. Reuse the existing camera/route Stand gate."""
    get_camera, RouteTracker = gates.get_camera, gates.RouteTracker
    verify_stand_window, stand_clearance = gates.verify_stand_window, gates.stand_clearance
    outside, control_now = gates.outside, gates.control_now
    pitch=(args.pitch_x,args.pitch_y)
    # Wait for a valid fresh frame, including BufferedCamera startup; never actuate on a failed gate.
    until=control_now(time)+3.
    while True:
        try:
            pkt,grid,_=get_camera(args.state,pitch,args.max_age)
            break
        except (OSError,ValueError) as exc:
            if control_now(time)>=until: raise ValueError('USB Stand camera not ready') from exc
            time.sleep(.02)
    if expected_grid is not None and not np.array_equal(grid,expected_grid):
        raise ValueError("Locked map changed before USB Stand.")
    pose=np.array([pkt.x_m,pkt.y_m,pkt.yaw_rad])
    tracker=RouteTracker(planner,grid,pose,pitch)
    if outside(pose,pitch) or stand_clearance(grid,pose,pitch)<.018:
        raise ValueError('USB Stand requires safe placement away from outer board edge.')
    verify_stand_window(args,pitch,tracker,control_now(time)+1.,pose,pkt.capture_s,pose)
    pca,stand,active=device.check()
    if not pca or active: raise OSError('USB not ready for Stand.')
    if not stand:
        packet=b'run stand\n'
        if device.stream.write(packet)!=len(packet): raise OSError('Incomplete USB Stand write.')
        end=control_now(time)+5.
        while control_now(time)<end:
            p,g,_=get_camera(args.state,pitch,args.max_age)
            pos=np.array([p.x_m,p.y_m,p.yaw_rad])
            if not np.array_equal(g,grid) or outside(pos,pitch) or stand_clearance(g,pos,pitch)<.018:
                raise ValueError('Camera safety gate failed during USB Stand.')
            pca,stand,active=device.check()
            if not pca or active: raise OSError('USB Stand driver/session fault.')
            if stand: break
            time.sleep(.04)
        else: raise OSError('USB Stand not confirmed.')
    print('USB Stand confirmed. Fresh camera replan before ARM.',flush=True)


def benchmark(device, samples=100, period=.04):
    """Stationary INFO round-trip test: no ARM, SET, Stand or PWM changes."""
    import json
    from pathlib import Path
    from datetime import datetime
    rows=[]
    for i in range(samples):
        start=time.perf_counter()
        try:
            pca,stand,active=device.check()
            if active: raise OSError("Robot became active; abort stationary diagnostics.")
            rows.append(dict(sample=i+1,ms=round(device.last_reply_ms,3),pca=pca))
        except OSError as exc:
            rows.append(dict(sample=i+1,error=str(exc))); break
        time.sleep(max(0.,period-(time.perf_counter()-start)))
    times=[x['ms'] for x in rows if 'ms' in x]
    stats=None
    if device.supports_ack_query:
        try: stats=device.stats()
        except OSError as exc: stats={'error':str(exc)}
    result=dict(samples=samples,received=len(times),p95_ms=float(np.percentile(times,95)) if times else None,
                max_ms=max(times) if times else None,firmware_stats=stats,rows=rows)
    path=Path(__file__).resolve().parents[2]/'logs'/('usb_bench_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"USB stationary INFO: {len(times)}/{samples} | p95={result['p95_ms']} ms | max={result['max_ms']} ms",flush=True)
    print('Firmware stats:',stats,flush=True);print('Diagnostic log:',path,flush=True)
    if len(times)!=samples: raise OSError('Stationary USB test failed; inspect diagnostic log before motion.')
    return result
