import unittest, socket, threading
from unittest.mock import patch
from kkwak_comm.usb.transport import NEUTRAL
from kkwak_comm.wifi.wifi_transport import Wifi, signed
KEY = bytes(range(32))
CHALLENGE = "00"*16


class Robot:
    def __init__(self):
        self.listener = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.listener.bind(("127.0.0.1",0))
        self.listener.settimeout(.035)
        self.client = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.client.connect(self.listener.getsockname())
        self.commands = []
        self.drop_set = False
        self.stop = False
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()

    def close(self):
        self.stop = True
        self.thread.join(timeout=1)
        self.client.close()
        self.listener.close()

    def serve(self):
        while not self.stop:
            try:
                raw, peer = self.listener.recvfrom(256)
            except TimeoutError:
                continue
            body = raw.split(b" ",1)[1].decode()
            if raw != signed(KEY, b"req",body):
                continue
            self.commands.append(body)
            verb, *args = body.split()
            if verb=="INFO":
                payload=f"READY {args[0]} {CHALLENGE} 1 1"
            elif verb=="ARM":
                payload="ARMED "+" ".join(args)
            elif verb=="HALT":
                payload="HALTED "+" ".join(args)
            elif verb=="SET" and not self.drop_set:
                payload="ACK "+" ".join(args[:3])
            else:
                continue
            self.listener.sendto(signed(KEY,b"resp",payload),peer)


class WifiTests(unittest.TestCase):
    def setUp(self):
        self.robot=Robot()
        self.addCleanup(self.robot.close)

    def test_check_only(self):
        session=Wifi(self.robot.client,KEY)
        self.assertEqual(session.check(),(True,True))
        self.assertIsNone(session.halt())
        self.assertEqual(len(self.robot.commands),1)

    def test_ack_limits_loss_and_halt(self):
        session=Wifi(self.robot.client,KEY)
        session.arm(lambda:True)
        self.assertEqual(session.sequence,1)
        self.robot.drop_set=True
        with self.assertRaisesRegex(OSError,"no response on SET"):
            session.set(NEUTRAL)
        self.assertEqual(session.sequence,1)
        self.assertTrue(session.halt().startswith("HALTED "))
        self.assertEqual([row.split()[0] for row in self.robot.commands],["INFO","ARM","SET","SET","HALT"])

    def test_three_identical_retries_with_explicit_safe_budget(self):
        from kkwak_comm.wifi.wifi_transport import WifiNoResponse
        session=Wifi(self.robot.client,KEY)
        session.challenge=CHALLENGE
        session.supports_set_retry=True
        with patch.object(session,'request',side_effect=[WifiNoResponse('lost'),WifiNoResponse('lost'), 'ACK']) as request:
            session.set(NEUTRAL,timeout=.105)
        self.assertEqual(session.sequence,1)
        self.assertEqual(session.set_retries,2)
        self.assertEqual(len({c.args[0] for c in request.call_args_list}),1)

