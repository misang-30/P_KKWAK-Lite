import unittest
from unittest.mock import patch
import torch
from led_rl.performance import configurations,configure_memory
from led_rl.torch_ppo import TorchPPO,TorchConfig
from led_rl.tensor_env import TensorGridEnv,generate_bank

class FreshPerformanceTests(unittest.TestCase):
    def test_cuda_allocator_receives_explicit_device_index(self):
        for requested,expected in [('cuda',2),('cuda:1',1)]:
            with self.subTest(device=requested), \
                 patch('torch.cuda.current_device',return_value=2) as current, \
                 patch('torch.cuda.mem_get_info',return_value=(8*2**30,8*2**30)), \
                 patch('torch.cuda.memory_allocated',return_value=0), \
                 patch('torch.cuda.set_per_process_memory_fraction') as setter:
                fraction=configure_memory(torch.device(requested))
                setter.assert_called_once_with(fraction,torch.device('cuda',expected))
                self.assertEqual(current.call_count,int(requested=='cuda'))

    def test_tuning_caps_rollout_and_keeps_valid_batches(self):
        configs=list(configurations([2048,4096,8192,16384,32768],128,262144,[32768,65536,131072]))
        self.assertTrue(configs)
        self.assertEqual(max(n for n,h,b in configs),32768)
        for n,h,b in configs:
            self.assertLessEqual(n*h,262144)
            self.assertGreaterEqual(h,8)
            self.assertEqual((n*h)%b,0)

    def test_new_model_is_random_zero_step_and_buffers_reused(self):
        config=TorchConfig(hidden_sizes=(32,32))
        model=TorchPPO(config,device='cpu',seed=17)
        self.assertEqual(model.total_steps,0);self.assertEqual(model.rule_steps,0)
        self.assertFalse(model.actor_opt.state)
        env=TensorGridEnv(8,'cpu',generate_bank(16,98))
        data=model.collect(env,8);ptr=data['obs'].data_ptr()
        model.config.update_epochs=1;model.update(data,32)
        del data
        next_data=model.collect(env,8)
        self.assertEqual(next_data['obs'].data_ptr(),ptr)
        self.assertTrue(torch.isfinite(next_data['obs']).all())

    def test_invalid_memory_budget_rejected(self):
        with self.assertRaises(ValueError):configure_memory(torch.device('cpu'),1.1)
        with self.assertRaises(ValueError):configure_memory(torch.device('cpu'),.9,-1)

if __name__=='__main__':unittest.main()
