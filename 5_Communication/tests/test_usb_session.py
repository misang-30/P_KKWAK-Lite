"""USB startup tests: fake serial only; no physical robot motion."""
import unittest
from unittest.mock import patch, MagicMock
from kkwak_comm.usb.usb_session import choose_port, preflight, prepare_stand
from kkwak_comm.usb.transport import USB
class FakeSerial:
    def __init__(self, robot_id='2788', running=0, pca=1, stand=0, active=0):
        self.buf=b''; self.writes=[]; self.robot_id=robot_id
        self.running=running; self.pca=pca; self.stand=stand; self.active=active
    def reset_input_buffer(self): self.buf=b''
    @property
    def in_waiting(self): return len(self.buf)
    def read(self,n):
        data,self.buf=self.buf[:n],self.buf[n:]; return data
    def write(self,b):
        self.writes.append(b)
        if b==b'\nstatus\n':
            self.buf+=f'FW=2026.12.11.1 ID={self.robot_id}\r\nPCA={self.pca} stopped=1 running={self.running} OLED=0x3C AP=192.168.4.1\r\n'.encode()
        elif b==b'OBS1 INFO\n': self.buf+=f'OBS1 READY {self.pca} {self.stand} {self.active} DUP1DIRECT\r\n'.encode()
        elif b==b'run stand\n': self.stand=1
        elif b==b'OBS1 HALT\n': self.buf+=b'OBS1 HALTED 1\r\n'
        else: raise AssertionError(b)
        return len(b)

class USBStartupTests(unittest.TestCase):
    def test_read_only_status(self):
        stream=FakeSerial(); self.assertEqual(preflight(USB(stream),'2788',True),(True,False,False));self.assertEqual(stream.writes,[b'\nstatus\n',b'OBS1 INFO\n'])
    def test_wrong_id(self):
        stream=FakeSerial(robot_id='1234');self.assertRaisesRegex(OSError,'ID mismatch',preflight,USB(stream),'2788',True);self.assertEqual(stream.writes,[b'\nstatus\n'])
    def test_busy_or_driver_fault(self):
        for kw in ({'running':1},{'active':1},{'pca':0}):
            stream=FakeSerial(**kw);self.assertRaises(OSError,preflight,USB(stream),'2788',True);self.assertNotIn(b'run stand\n',stream.writes)
