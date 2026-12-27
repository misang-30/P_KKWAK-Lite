"""Conservative transfer PPO: preserve the pretrained encoder and reject large policy steps."""
import copy
import torch
from torch.distributions import Normal

def freeze_representation(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("controller.", "critic.")))
    return [p for p in model.parameters() if p.requires_grad]

@torch.no_grad()
def policy_metrics(model, history, scene, action, old_logp, clip, minibatch):
    kl=old_logp.new_zeros(())
    fraction=old_logp.new_zeros(())
    for ids in torch.arange(len(action),device=action.device).split(minibatch):
        means=model(history[ids],scene[ids])[0]
        d=Normal(means,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False)
        delta=d.log_prob(action[ids]).sum(-1)-old_logp[ids]
        ratio=delta.exp()
        kl+=(ratio-1-delta).sum()
        fraction+=((ratio-1).abs()>clip).float().sum()
    return torch.stack((kl/len(action),fraction/len(action)))

def transfer_update(model, anchor, optimizer, batches, *, epochs=2, minibatch=512,
                    clip=.12, target_kl=.02, anchor_weight=.90, generator=None):
    history,scene,action,old_logp,advantage,target=batches
    if not len(action): raise ValueError("empty rollout")
    accepted=rejected=0
    last_loss=0.
    for _ in range(epochs):
        weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        opt_state=copy.deepcopy(optimizer.state_dict())
        losses=[]
        for ids in torch.randperm(len(action),device=action.device,generator=generator).split(minibatch):
            obs,tokens=history[ids],scene[ids]
            means,estimate,_=model(obs,tokens)
            dist=Normal(means,model.log_std.clamp(-3.5,-.8).exp(),validate_args=False)
            ratio=(dist.log_prob(action[ids]).sum(-1)-old_logp[ids]).exp()
            policy=-torch.minimum(ratio*advantage[ids],ratio.clamp(1-clip,1+clip)*advantage[ids]).mean()
            with torch.no_grad():
                reference=anchor(obs,tokens)[0]
            loss=policy+.4*(estimate-target[ids]).square().mean()+anchor_weight*(means-reference).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.7,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        metrics=policy_metrics(model,history,scene,action,old_logp,clip,minibatch)
        if not torch.isfinite(metrics).all() or float(metrics[0])>target_kl:
            model.load_state_dict(weights)
            optimizer.load_state_dict(opt_state)
            for group in optimizer.param_groups: group["lr"]=max(2e-6,group["lr"]*.5)
            rejected+=1
            break
        accepted+=1
        last_loss=float(torch.stack(losses).mean())
        if float(metrics[0])>=target_kl*.75: break
    metrics=policy_metrics(model,history,scene,action,old_logp,clip,minibatch)
    return last_loss,float(metrics[0]),float(metrics[1]),accepted,rejected

@torch.no_grad()
def cache_rollout_features(model, anchor, history, scene, minibatch):
    """Immutable features per PPO rollout; anchor evaluated separately to preserve semantics."""
    if any(p.requires_grad for name,p in model.named_parameters()
           if not name.startswith(('controller.', 'critic.'))):
        raise ValueError('feature cache requires frozen representation and log_std')
    features, references = [], []
    for obs, tokens in zip(history.split(minibatch), scene.split(minibatch)):
        context = model.encode(obs, tokens)[0]
        features.append(torch.cat((obs[:, -1], context), dim=-1))
        references.append(anchor(obs, tokens)[0])
    return torch.cat(features), torch.cat(references)

@torch.no_grad()
def cached_policy_metrics(model, features, action, old_logp, clip, minibatch):
    kl = old_logp.new_zeros(())
    fraction = old_logp.new_zeros(())
    for ids in torch.arange(len(action), device=action.device).split(minibatch):
        means = model.controller(features[ids])
        d = Normal(means, model.log_std.clamp(-3.5, -.8).exp(), validate_args=False)
        delta = d.log_prob(action[ids]).sum(-1) - old_logp[ids]
        ratio = delta.exp()
        kl += (ratio-1-delta).sum()
        fraction += ((ratio-1).abs()>clip).float().sum()
    return torch.stack((kl/len(action), fraction/len(action)))


def cached_transfer_update(model, anchor, optimizer, batches, *, epochs=2, minibatch=512,
                           clip=.12, target_kl=.02, anchor_weight=.90, generator=None):
    """Same loss, optimizer, shuffle, epoch rollback, KL/clip limits as transfer_update."""
    history, scene, action, old_logp, advantage, target = batches
    if not len(action): raise ValueError('empty rollout')
    features, references = cache_rollout_features(model, anchor, history, scene, minibatch)
    accepted = rejected = 0
    last_loss = 0.
    for _ in range(epochs):
        weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
        opt_state = copy.deepcopy(optimizer.state_dict())
        losses = []
        for ids in torch.randperm(len(action), device=action.device, generator=generator).split(minibatch):
            means = model.controller(features[ids])
            estimate = model.critic(features[ids]).squeeze(-1)
            dist = Normal(means, model.log_std.clamp(-3.5,-.8).exp(), validate_args=False)
            ratio = (dist.log_prob(action[ids]).sum(-1)-old_logp[ids]).exp()
            policy = -torch.minimum(ratio*advantage[ids],ratio.clamp(1-clip,1+clip)*advantage[ids]).mean()
            loss = policy+.4*(estimate-target[ids]).square().mean()+anchor_weight*(means-references[ids]).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .7, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        metrics = cached_policy_metrics(model, features, action, old_logp, clip, minibatch)
        if not torch.isfinite(metrics).all() or float(metrics[0])>target_kl:
            model.load_state_dict(weights)
            optimizer.load_state_dict(opt_state)
            for group in optimizer.param_groups: group['lr']=max(2e-6,group['lr']*.5)
            rejected += 1
            break
        accepted += 1
        last_loss = float(torch.stack(losses).mean())
        if float(metrics[0])>=target_kl*.75: break
    metrics = cached_policy_metrics(model, features, action, old_logp, clip, minibatch)
    return last_loss, float(metrics[0]), float(metrics[1]), accepted, rejected
