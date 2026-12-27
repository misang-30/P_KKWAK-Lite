"""Reproduce late SET ACK followed by HALT, using a deterministic fake clock."""
import unittest
from unittest.mock import patch
from kkwak_comm.usb.transport import USB, USBTimeout, NEUTRAL

class Serial:
    def __init__(self, delay=.1, halt_delay=.001, halt_fault=False):
        self.now=0.; self.pending=[]; self.writes=[]; self.buffer=b''
        self.delay=delay; self.halt_delay=halt_delay; self.halt_fault=halt_fault
    def clock(self): return self.now
    def pump(self):
        ready=[x for x in self.pending if x[0]<=self.now]
        self.pending=[x for x in self.pending if x[0]>self.now]
        for _,b in sorted(ready): self.buffer+=b
    @property
    def in_waiting(self): self.pump();return len(self.buffer)
    def read(self,n):
        self.now+=.001; self.pump(); b,self.buffer=self.buffer[:min(n,7)],self.buffer[min(n,7):];return b
    def write(self,b):
        self.writes.append(b); _,op,*a=b.decode().split()
        if op=='SET': line=f'OBS1 ACK {a[0]} {a[1]}'; delay=self.delay
        elif op=='HALT': line='OBS1 HALTED 0' if self.halt_fault else 'OBS1 HALTED 1';delay=self.halt_delay
        else: raise AssertionError(b)
        self.pending.append((self.now+delay,(line+'\r\n').encode()));return len(b)

class TimingTests(unittest.TestCase):
    def test_ack_after_old_timeout(self):
        s=Serial();u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock): u.set(NEUTRAL)
        self.assertEqual(u.sequence,1); self.assertGreater(u.last_reply_ms,85)
    def test_exact_reported_failure_then_halt(self):
        s=Serial(delay=.14,halt_delay=.04);u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL)
            self.assertEqual(u.halt(),'OBS1 HALTED 1')
            with self.assertRaises(OSError):u.set(NEUTRAL)
        self.assertEqual(u.sequence,0);self.assertEqual(u.rx_late,1);self.assertEqual(len(s.writes),2)
    def test_short_budget(self):
        s=Serial(delay=.07);u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL,timeout=.05)
        self.assertEqual(u.sequence,0);self.assertEqual(len(s.writes),1)
    def test_old_ack_does_not_count(self):
        s=Serial();u=USB(s);u.sequence=5;s.buffer=f'OBS1 ACK {u.token} 5\n'.encode()
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):u.set(NEUTRAL)
        self.assertEqual(u.sequence,6);self.assertEqual(u.rx_late,1)
    def test_wrong_future_ack_fails(self):
        s=Serial();u=USB(s);s.buffer=f'OBS1 ACK {u.token} 99\n'.encode()
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(OSError):u.set(NEUTRAL)
        self.assertEqual(u.sequence,0)
    def test_halt_zero_not_success(self):
        s=Serial(halt_fault=True);u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(OSError):u.halt()
        self.assertFalse(u.halt_confirmed)
    def test_halt_retry_bounded(self):
        s=Serial(halt_delay=1.);u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.halt()
        self.assertEqual(len(s.writes),2)
    def test_expired_camera_deadline_no_write(self):
        s=Serial();u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL,send_before=0.)
        self.assertEqual(s.writes,[])

if __name__=='__main__':unittest.main()
