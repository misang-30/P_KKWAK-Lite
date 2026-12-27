"""Research-only actors. No production checkpoint schema."""
import math
import torch
from torch import nn
from kkwak_core.latent_control import LatentPolicy, LATENT
DIMS={'A':62,'B':38,'C':24,'D':110,'E':72,'F':102,'G':216}
LATENT_MODELS='ACDE'

def head(d, out, critic=False):
    return nn.Sequential(nn.Linear(d,128),nn.Tanh(),*([] if critic else [nn.Linear(128,128),nn.Tanh()]),nn.Linear(128,out))

class ResearchActor(nn.Module):
    def __init__(self, variant, teacher):
        super().__init__(); self.variant=variant; self.context_fraction=teacher.context_fraction
        if variant in LATENT_MODELS:
            import copy
            self.rep=copy.deepcopy(teacher)
            del self.rep.controller,self.rep.critic,self.rep.log_std
            if variant in 'DE': self.rep.context=nn.Identity()
        d=DIMS[variant]; self.controller=head(d,8);self.critic=head(d,1,True)
        self.log_std=nn.Parameter(teacher.log_std.detach().clone(),requires_grad=False)
        if variant=='A':
            self.controller.load_state_dict(teacher.controller.state_dict());self.critic.load_state_dict(teacher.critic.state_dict())
    def features(self,h,t):
        if self.variant=='B':return h[:,-1],None
        if self.variant=='F':return torch.cat((h[:,-1],t.flatten(1)),1),None
        if self.variant=='G':return torch.cat((h.flatten(1),t.flatten(1)),1),None
        c,mu,lv,*_=self.rep.encode(h,t)
        return (torch.cat((h[:,-1],c),1) if self.variant in 'AD' else c),(mu,lv)
    def forward(self,h,t):
        f,aux=self.features(h,t);return self.controller(f),self.critic(f).squeeze(-1),aux
    def configure(self,mode):
        self.requires_grad_(True);self.log_std.requires_grad_(False)
        if self.variant in LATENT_MODELS and mode=='frozen':self.rep.requires_grad_(False)
        return [p for p in self.parameters() if p.requires_grad]
    def reconstruction_loss(self,h,aux):
        if aux is None:return h.new_zeros(())
        return self.rep.reconstruction_loss(h,*aux)
