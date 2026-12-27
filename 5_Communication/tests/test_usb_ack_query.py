import unittest
from unittest.mock import patch
from kkwak_comm.usb.transport import USB, USBTimeout, NEUTRAL
from test_usb_ack_timing import Serial

class QuerySerial(Serial):
    def __init__(self, *, lost=True, query_reply=True, original_delay=.06):
        super().__init__(delay=original_delay)
        self.lost=lost; self.query_reply=query_reply
    def write(self,b):
        _,op,*a=b.decode().split()
        if op=='SET' and self.lost:
            self.writes.append(b);return len(b)
        if op=='ACKQ':
            self.writes.append(b)
            if self.query_reply:self.pending.append((self.now+.001,f'OBS1 ACK {a[0]} {a[1]}\n'.encode()))
            return len(b)
        if op=='INFO':
            self.writes.append(b);self.buffer+=b'OBS1 READY 1 1 0 DUP1DIRECTUSB\n';return len(b)
        if op=='USBSTAT':
            self.writes.append(b);self.buffer+=b'OBS1 USBSTAT 1 400000 15 0 2500 4000 1 0 1 100 200 0\n';return len(b)
        return super().write(b)

class QueryTests(unittest.TestCase):
    def test_lost_ack_query_no_second_set(self):
        s=QuerySerial();u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            self.assertEqual(u.check(),(True,True,False));u.set(NEUTRAL)
        self.assertEqual(u.sequence,1);self.assertEqual(u.ack_queries,1)
        self.assertEqual([x.split()[1] for x in s.writes],[b'INFO',b'SET',b'ACKQ'])
    def test_query_timeout_never_rearms_or_replays(self):
        s=QuerySerial(query_reply=False);u=USB(s);u.supports_ack_query=True
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL)
            self.assertEqual(u.halt(),'OBS1 HALTED 1')
            with self.assertRaises(OSError):u.set(NEUTRAL)
        self.assertEqual([x.split()[1] for x in s.writes],[b'SET',b'ACKQ',b'HALT'])
    def test_old_firmware_no_query(self):
        s=QuerySerial();u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL)
        self.assertEqual(len(s.writes),1)
    def test_camera_cutoff_blocks_query(self):
        s=QuerySerial();u=USB(s);u.supports_ack_query=True
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL,send_before=.03)
        self.assertEqual(len(s.writes),1)
    def test_short_budget_no_query(self):
        s=QuerySerial();u=USB(s);u.supports_ack_query=True
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaises(USBTimeout):u.set(NEUTRAL,timeout=.07)
        self.assertEqual(len(s.writes),1)
    def test_duplicate_after_query_ignored(self):
        s=QuerySerial(lost=False,original_delay=.06);u=USB(s);u.supports_ack_query=True
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            u.set(NEUTRAL);u.set(NEUTRAL)
        self.assertEqual(u.sequence,2);self.assertGreaterEqual(u.rx_late,1)
    def test_stats(self):
        s=QuerySerial();u=USB(s)
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            u.check();self.assertEqual(u.stats()['batch_max_us'],4000)
    def test_firmware_error_stops(self):
        s=QuerySerial(query_reply=False);u=USB(s);u.supports_ack_query=True
        s.pending.append((.04,b'OBS1 ERR ACKQ\n'))
        with patch('kkwak_comm.usb.transport.time.perf_counter',s.clock):
            with self.assertRaisesRegex(OSError,'ERR ACKQ'):u.set(NEUTRAL)
        self.assertTrue(u.motion_failed);self.assertEqual(u.sequence,0)
