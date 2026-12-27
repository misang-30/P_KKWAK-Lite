import unittest
from kkwak_comm.core.protocol import sign,verify
from kkwak_comm.core.command_contract import limit_angles,NEUTRAL
class Tests(unittest.TestCase):
    def test_mac(self):
        key=bytes(32); packet=sign(key,'ACK abc 1 2','resp'); self.assertEqual(verify(key,packet),'ACK abc 1 2')
        with self.assertRaises(ValueError): verify(key,packet+b'x')
    def test_neutral(self): self.assertEqual(limit_angles([0]*8,NEUTRAL).tolist(),NEUTRAL.tolist())
    def test_limits(self):
        self.assertEqual(limit_angles([1]*8,NEUTRAL,3).tolist(),[138,48,48,138,170,13,13,170])
    def test_invalid(self):
        with self.assertRaises(ValueError): limit_angles([float('nan')]*8,NEUTRAL)
