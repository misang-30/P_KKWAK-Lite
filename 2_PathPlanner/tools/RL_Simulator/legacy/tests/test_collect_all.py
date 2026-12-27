import unittest
import numpy as np
import torch
from led_rl.env import LEDGridEnv,RewardConfig
from led_rl.constants import Action,Cell
from led_rl.tensor_env import TensorGridEnv,generate_bank
from led_rl.grid_utils import collect_all_path,action_for_step

class CollectAllTests(unittest.TestCase):
    def make(self):
        grid=np.full((5,5),2,dtype=np.int8)
        grid[0,1]=3;grid[1,0]=4;grid[1,1]=4
        env=LEDGridEnv(reward_config=RewardConfig(shaping_weight=0))
        env.reset(options=dict(grid=grid,robot_pos=(0,0)))
        return env

    def test_green_is_locked_until_last_blue(self):
        e=self.make()
        self.assertFalse(e.action_mask()[Action.RIGHT])
        _,r,done,_,info=e.step(Action.RIGHT)
        self.assertEqual(info['event'],'goal_locked');self.assertFalse(done)
        self.assertEqual(e.robot_pos,(0,0));self.assertEqual(r,-20)
        _,r,*_=e.step(Action.DOWN);self.assertEqual(r,30)
        self.assertFalse(e._info()['goal_unlocked'])
        _,r,*_=e.step(Action.RIGHT);self.assertEqual(r,80)
        self.assertTrue(e._info()['goal_unlocked']);self.assertEqual(e._info()['remaining_blue'],0)
        self.assertTrue(e.action_mask()[Action.UP])
        _,r,done,_,info=e.step(Action.UP)
        self.assertEqual(r,200);self.assertTrue(done);self.assertEqual(info['event'],'goal')

    def test_blue_reward_cannot_be_farmed(self):
        e=self.make();e.step(Action.DOWN);e.step(Action.RIGHT)
        _,r,*_=e.step(Action.LEFT);self.assertEqual(r,-1)  # phase history resets after blue
        _,r,*_=e.step(Action.RIGHT);self.assertEqual(r,-2)

    def test_zero_blue_goal_is_unlocked(self):
        e=self.make();e.grid[e.grid==4]=2
        self.assertTrue(e.action_mask()[Action.RIGHT])
        self.assertEqual(e.step(Action.RIGHT)[4]['event'],'goal')

    def test_reference_visits_all_blue_then_green(self):
        e=self.make();path=collect_all_path(e.grid,e.robot_pos)
        self.assertEqual(len(path)-1,3)
        for p in path[1:]:
            _,_,done,_,info=e.step(action_for_step(e.robot_pos,p))
        self.assertTrue(done);self.assertEqual(info['remaining_blue'],0)

    def test_generator_only_returns_solvable_collect_all_maps(self):
        bank=generate_bank(80,442)
        for grid,pos in zip(bank[0],bank[1]):
            grid=grid.reshape(5,5);path=collect_all_path(grid,(int(pos//5),int(pos%5)))
            self.assertTrue(path);self.assertLessEqual(len(path)-1,40)
            self.assertGreaterEqual(np.count_nonzero(grid==4),1)
            e=LEDGridEnv();e.reset(options=dict(grid=grid,robot_pos=path[0]))
            for p in path[1:]:e.step(action_for_step(e.robot_pos,p))
            self.assertEqual(e.last_event,'goal');self.assertEqual(e._info()['remaining_blue'],0)

    def test_tensor_hard_gate_without_safety_mask(self):
        e=self.make();bank=(e.grid.reshape(1,25),np.array([0]))
        t=TensorGridEnv(1,'cpu',bank,reward_config=RewardConfig(shaping_weight=0))
        t.load_states([e.grid],[(0,0)])
        _,r,done,goal,_=t.step(torch.tensor([3]),auto_reset=False)
        self.assertEqual(t.pos.item(),0);self.assertEqual(r.item(),-20)
        self.assertFalse(done.item());self.assertFalse(goal.item())
        for a in [1,3,0]:out=t.step(torch.tensor([a]),auto_reset=False)
        self.assertTrue(out[3].item());self.assertEqual((t.grid==4).sum().item(),0)

if __name__=='__main__':unittest.main()
