"""Synchronous OBS1 transport. No automatic motor activation or background replay."""
import socket, secrets, time, json, urllib.request
from core.protocol import sign, verify
from core.command_contract import NEUTRAL, limit_angles

class Communication:
    def __init__(self, mode, port=None, host=None, key=None, timeout=.06):
        if mode not in ('usb','wifi'): raise ValueError('mode must be usb or wifi')
        if not 0<timeout<=.08: raise ValueError('timeout must be <= 80 ms')
        self.mode,self.port,self.host,self.key,self.timeout=mode,port,host,key,timeout
        self.link=None; self.token=0; self.seq=0; self.challenge=''; self.previous=NEUTRAL.copy()
    def connect(self):
        if self.link is not None: raise RuntimeError('already connected')
        if self.mode=='usb':
            import serial
            self.link=serial.Serial(self.port,115200,timeout=self.timeout,write_timeout=self.timeout)
        else:
            if not isinstance(self.key,bytes) or len(self.key)!=32: raise ValueError('32-byte Wi-Fi key required')
            self.link=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            self.link.settimeout(self.timeout); self.link.connect((self.host,42120))
        return self
    def _exchange(self, command, expected, retry=False):
        if self.link is None: raise RuntimeError('not connected')
        for _ in range(2 if retry else 1):
            deadline=time.monotonic()+self.timeout
            if self.mode=='usb': self.link.write(('OBS1 '+command+'\n').encode())
            else: self.link.send(sign(self.key,command))
            while time.monotonic()<deadline:
                remaining=deadline-time.monotonic()
                try:
                    if self.mode=='usb':
                        self.link.timeout=max(0,remaining); line=self.link.readline().decode('ascii',errors='replace').strip()
                        if not line.startswith('OBS1 '): continue
                        line=line[5:]
                    else:
                        self.link.settimeout(max(.001,remaining)); line=verify(self.key,self.link.recv(512))
                except (socket.timeout,ValueError): continue
                if line.startswith('ERR ') or line.startswith(('REJECTED','DRIVER_FAULT','WATCHDOG')): raise RuntimeError(line)
                if expected(line): return line
        raise TimeoutError(command.split()[0]+' response not confirmed')
    def get_status(self):
        if self.mode=='wifi':
            with urllib.request.urlopen('http://'+self.host+'/api/status',timeout=1) as r: return json.load(r)
        if self.token: raise RuntimeError('INFO only while disarmed')
        line=self._exchange('INFO',lambda s:s.startswith('READY ')); p=line.split()
        return dict(pcaReady=p[1]=='1',standReady=p[2]=='1',observerActive=p[3]=='1',capability=p[4])
    def arm(self, *, confirm=False):
        if not confirm or self.token: raise RuntimeError('explicit confirmation and disarmed session required')
        if self.mode=='usb':
            status=self.get_status()
            if not status['pcaReady'] or not status['standReady'] or status['observerActive']: raise RuntimeError('robot not ready')
        else:
            cookie=secrets.token_hex(16); p=self._exchange('INFO '+cookie,lambda s:s.startswith('READY '+cookie+' ')).split()
            if p[3:5]!=['1','1']: raise RuntimeError('robot not ready')
            self.challenge=p[2]
        self.token=secrets.randbelow(2**32-1)+1; self.seq=0
        prefix=self.challenge+' ' if self.mode=='wifi' else ''
        try:
            self._exchange(f'ARM {prefix}{self.token}',lambda s:s==f'ARMED {prefix}{self.token}')
            self._set(NEUTRAL)
        except Exception:
            try: self.stop()
            except Exception: pass
            raise
    def _set(self, angles):
        seq=self.seq+1; prefix=self.challenge+' ' if self.mode=='wifi' else ''
        self._exchange(f'SET {prefix}{self.token} {seq} '+ ' '.join(map(str,angles)),lambda s:s==f'ACK {prefix}{self.token} {seq}',retry=self.mode=='wifi')
        self.seq=seq; self.previous=angles.copy()
    def send_action(self, action, *, step=3):
        if not self.token: raise RuntimeError('not armed')
        angles=limit_angles(action,self.previous,step)
        try: self._set(angles)
        except Exception:
            try: self.stop()
            except Exception: pass
            raise
        return angles.tolist()
    def stop(self):
        if self.mode=='usb': self._exchange('HALT',lambda s:s.startswith('HALTED '))
        elif self.token:
            prefix=f'{self.challenge} {self.token}'
            self._exchange('HALT '+prefix,lambda s:s=='HALTED '+prefix,retry=True)
        self.token=0; self.seq=0
    def disconnect(self):
        if self.link is not None:
            try:
                if self.token: self.stop()
            finally:
                self.link.close(); self.link=None; self.token=0
