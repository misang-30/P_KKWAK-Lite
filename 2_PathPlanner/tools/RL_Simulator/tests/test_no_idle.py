import unittest
from types import SimpleNamespace
import numpy as np
import torch
from led_rl.env import LEDGridEnv
from led_rl.tensor_env import TensorGridEnv,generate_bank
from led_rl.torch_ppo import TorchPPO,TorchConfig,masked_log_probs
from simulator_gui import SimulatorGUI


class NoIdleTests(unittest.TestCase):
    def test_gui_wait_biased_policy_collects_blue_then_green(self):
        grid=np.ones((5,5),dtype=np.int8)
        grid[0,:3]=[2,4,3]
        env=LEDGridEnv()
        obs,info=env.reset(options=dict(grid=grid,robot_pos=(0,0)))
        gui=SimulatorGUI.__new__(SimulatorGUI)
        gui.env=env;gui.obs=obs;gui.info=info;gui.running=False
        gui.draw=lambda:None
        # Even a model preferring WAIT cannot stay when a legal move exists.
        gui.policy=SimpleNamespace(probabilities=lambda obs,mask=None:np.array([[.01,.01,.01,.07,.90]]))
        gui.policy_step()
        self.assertEqual(env.robot_pos,(0,1))
        self.assertEqual(gui.info['remaining_blue'],0)
        self.assertTrue(gui.info['goal_unlocked'])
        gui.policy_step()
        self.assertEqual(gui.info['event'],'goal')
        self.assertEqual(env.robot_pos,(0,2))

    def test_trapped_state_has_finite_wait_only_distribution(self):
        grid=np.ones((5,5),dtype=np.int8);grid[2,2]=2;grid[0,0]=4;grid[0,1]=3
        e=LEDGridEnv();e.reset(options=dict(grid=grid,robot_pos=(2,2)))
        mask=torch.as_tensor(e.action_mask())[None,:]
        self.assertEqual(mask.tolist(),[[False,False,False,False,True]])
        logs=masked_log_probs(torch.randn(1,5),mask)
        self.assertTrue(torch.isfinite(logs).all())
        self.assertEqual(logs.exp().argmax().item(),4)
        self.assertTrue(torch.isfinite(-(logs.exp()*logs).sum()))

    def test_rollout_and_update_use_same_legal_distribution(self):
        model=TorchPPO(TorchConfig(hidden_sizes=(32,32),update_epochs=1),device='cpu')
        with torch.no_grad():
            model.actor[-1].bias[4]=100
        env=TensorGridEnv(16,'cpu',generate_bank(32,86))
        batch=model.collect(env,8)
        self.assertTrue(batch['masks'].gather(1,batch['actions'][:,None]).all())
        self.assertFalse((batch['actions']==4).any())
        with torch.no_grad():
            logits,_=model.forward(batch['obs'])
            recomputed=masked_log_probs(logits,batch['masks']).gather(1,batch['actions'][:,None]).squeeze(1)
        torch.testing.assert_close(recomputed,batch['old_logp'],atol=1e-5,rtol=1e-5)
        self.assertTrue(torch.isfinite(model.update(batch,64)).all())

if __name__=='__main__':unittest.main()
