"""Inference-only policy, original 136-feature training environment and hard mask."""
from pathlib import Path
import numpy as np
from .v6_hotfix_env import LEDGridEnv
from .v6_hotfix_rules import RULESET
from .planner import PlanResult

class PolicyV6:
    @classmethod
    def load(cls, path):
        obj = cls()
        with np.load(Path(path), allow_pickle=False) as data:
            if str(data['ruleset'].item()) != RULESET:
                raise ValueError('policy ruleset mismatch')
            if tuple(data['actor_sizes']) != (136,256,256,5):
                raise ValueError('policy architecture mismatch')
            obj.weights = [data[f'actor_w{i}'].astype(np.float32) for i in range(3)]
            obj.biases = [data[f'actor_b{i}'].astype(np.float32) for i in range(3)]
        for w,b,shape in zip(obj.weights,obj.biases,[(136,256),(256,256),(256,5)]):
            if w.shape != shape or b.shape != (shape[1],) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('invalid policy tensors')
        obj.rng = np.random.default_rng(0)
        return obj

    def logits(self, observations):
        x = np.atleast_2d(observations).astype(np.float32)
        if x.shape[-1] != 136 or not np.isfinite(x).all():
            raise ValueError('expected finite 136-feature policy input')
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x = x @ w + b
            if i < 2: x = np.tanh(x)
        return x

    def probabilities(self, observations):
        x = self.logits(observations)
        e = np.exp(x-x.max(axis=-1,keepdims=True))
        return e/e.sum(axis=-1,keepdims=True)

def plan_route(policy, grid, robot_pos, direction=0, max_steps=40, deterministic=True):
    grid = np.asarray(grid)
    if grid.shape != (5,5) or np.count_nonzero(grid == 3) != 1:
        raise ValueError('expected 5x5 grid with exactly one green goal')
    env = LEDGridEnv(max_steps=max_steps)
    obs,_ = env.reset(options={'grid':grid,'robot_pos':robot_pos,'direction':direction})
    actions=[]
    info={'event':'reset'}
    for _ in range(max_steps):
        legal = env.action_mask()
        if not legal[:4].any():
            return PlanResult(False,env.score,list(env.path),actions,'trapped')
        logits = policy.logits(obs)[0]
        masked = np.where(legal,logits,-np.inf)
        if deterministic: action=int(np.argmax(masked))
        else:
            prob=np.exp(masked-np.max(masked));prob/=prob.sum()
            action=int(policy.rng.choice(5,p=prob))
        actions.append(action)
        obs,_,terminated,truncated,info=env.step(action)
        if terminated or truncated: break
    success = info['event']=='goal' and not np.any(env.grid == 4)
    return PlanResult(bool(success),env.score,list(env.path),actions,str(info['event']))
