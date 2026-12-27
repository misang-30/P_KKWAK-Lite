"""Inference-only policy, original 136-feature training environment and hard mask."""
from pathlib import Path
import numpy as np
from .rules import RULESET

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

from .environment import LEDGridEnv
from .constants import ACTION_DELTAS, Action, Cell
from .planner import PlanResult

class OpenGoalEnv(LEDGridEnv):
    def action_mask(self):
        mask=np.zeros(5,dtype=bool)
        for a in list(Action)[:4]:
            dr,dc=ACTION_DELTAS[a];r,c=self.robot_pos[0]+dr,self.robot_pos[1]+dc
            mask[int(a)]=0<=r<5 and 0<=c<5 and self.grid[r,c] not in (Cell.RED,Cell.UNKNOWN)
        mask[Action.WAIT]=not mask[:4].any()
        return mask
    def step(self,action):
        a=Action(int(action));dr,dc=ACTION_DELTAS[a];p=self.robot_pos[0]+dr,self.robot_pos[1]+dc
        if a!=Action.WAIT and 0<=p[0]<5 and 0<=p[1]<5 and self.grid[p]==Cell.GREEN and np.any(self.grid==Cell.BLUE):
            # Actual transition, not rejected. Flag the failure for research telemetry only.
            self.steps+=1;self.robot_pos=p;self.path.append(p);self.direction={Action.UP:0,Action.RIGHT:1,Action.DOWN:2,Action.LEFT:3}[a]
            self.last_event='goal_early';self.score+=self.rewards.locked_goal
            return self._observation(),self.rewards.locked_goal,True,False,self._info()
        return super().step(action)

def plan_route(policy,grid,robot_pos,direction=0,max_steps=40,deterministic=True):
    g=np.asarray(grid);p=tuple(robot_pos)
    if g.shape!=(5,5) or np.count_nonzero(g==Cell.GREEN)!=1 or not (0<=p[0]<5 and 0<=p[1]<5):raise ValueError('invalid map or robot position')
    if g[p] in (Cell.RED,Cell.UNKNOWN):return PlanResult(False,0,[p],[],'invalid_start')
    if g[p]==Cell.GREEN and not np.any(g==Cell.BLUE):return PlanResult(True,0,[p],[],'goal')
    env=OpenGoalEnv(max_steps=max_steps);obs,_=env.reset(options={'grid':g,'robot_pos':p,'direction':direction});actions=[];info={'event':'reset'}
    for _ in range(max_steps):
        legal=env.action_mask()
        if not legal[:4].any():return PlanResult(False,env.score,list(env.path),actions,'trapped')
        z=np.where(legal,policy.logits(obs)[0],-np.inf)
        if deterministic:a=int(np.argmax(z))
        else:
            prob=np.exp(z-z.max());prob/=prob.sum();a=int(policy.rng.choice(5,p=prob))
        actions.append(a);obs,_,term,trunc,info=env.step(a)
        if term or trunc:break
    # Route reaching green is executable even if blue remains; no forced interlock.
    return PlanResult(info['event'] in ('goal','goal_early'),env.score,list(env.path),actions,str(info['event']))

def route_is_safe(grid,path,start):
    # Geometry-only validation, independent of blue and green collection order.
    g=np.asarray(grid)
    if g.shape!=(5,5) or not path or tuple(path[0])!=tuple(start):return False
    prev=None
    for p in path:
        p=tuple(p)
        if len(p)!=2 or not(0<=p[0]<5 and 0<=p[1]<5) or g[p] in (Cell.RED,Cell.UNKNOWN):return False
        if prev is not None and abs(p[0]-prev[0])+abs(p[1]-prev[1])!=1:return False
        prev=p
    return True

def safe_lookahead_path(grid,path):
    # Keep physical blue-cell centering; no constraint on green.
    for i,p in enumerate(path[1:],1):
        if grid[tuple(p)]==Cell.BLUE:return path[:i+1]
    return path

def model_name(grid):return 'v6_universal_unlocked'
