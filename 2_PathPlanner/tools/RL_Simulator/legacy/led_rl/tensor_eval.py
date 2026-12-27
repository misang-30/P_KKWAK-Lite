import numpy as np
import torch
from .tensor_env import TensorGridEnv
from .difficulty import DIFFICULTIES, generate_difficulty_bank, shortest_moves
from .rules import RULESET

@torch.no_grad()
def evaluate_fixed(model,episodes=500,seed=20261117,*,bank=None):
    if bank is None:
        bank=generate_difficulty_bank(episodes,seed)
    grids=bank[0].reshape(-1,5,5);starts=np.column_stack([bank[1]//5,bank[1]%5])
    flat=bank[0].reshape(-1,25)
    counts=(flat==4).sum(axis=1)
    shortest=shortest_moves(bank)
    env=TensorGridEnv(episodes,model.device,bank)
    obs=env.load_states(grids,starts)
    initial_blue=(env.grid==4).sum(1)
    remaining_blue=initial_blue.clone()
    finished=torch.zeros(episodes,dtype=torch.bool,device=model.device)
    success=finished.clone();scores=torch.zeros(episodes,device=model.device);steps=scores.clone()
    loop_steps=scores.clone()
    for _ in range(env.max_steps):
        logits,_=model.forward(obs);action=logits.masked_fill(~env.action_mask(),-torch.inf).argmax(-1)
        obs,_,done,goal,returns=env.step(action,auto_reset=False)
        new=done&~finished
        remaining_blue=torch.where(new,(env.grid==4).sum(1),remaining_blue)
        success=torch.where(new,goal,success);scores=torch.where(new,returns,scores)
        steps=torch.where(new,env.steps,steps);finished|=done
        loop_steps=torch.where(new,env.loop_steps,loop_steps)
    success,scores,steps=[x.cpu().numpy() for x in (success,scores,steps)]
    remaining=remaining_blue.cpu().numpy();initial=initial_blue.cpu().numpy()
    loops=loop_steps.cpu().numpy()
    by_difficulty={}
    for tier, (_, blue_count, _, _) in DIFFICULTIES.items():
        group=counts==blue_count
        if group.any():
            by_difficulty[tier]=dict(episodes=int(group.sum()),success_rate=float(success[group].mean()),
                                     all_blue_rate=float((remaining[group]==0).mean()))
    return dict(ruleset=RULESET,loop_episode_rate=float((loops>0).mean()),mean_loop_steps=float(loops.mean()),blue_collection_rate=float((1-remaining/np.maximum(initial,1)).mean()),all_blue_rate=float((remaining==0).mean()),episodes=episodes,success_rate=float(success.mean()),mean_score=float(scores.mean()),
                mean_steps=float(steps.mean()),mean_path_excess=float((steps-shortest)[success].mean()) if success.any() else None,
                by_difficulty=by_difficulty)
