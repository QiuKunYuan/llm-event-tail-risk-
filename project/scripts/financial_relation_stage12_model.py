"""Attribute-conditioned stock spillover, explicitly ADGAT-inspired not replicated.

Same price backbone and four-bin probability factorization in both controls.
No event input, no label-defined graph, and no certified-graph claim.
"""
import torch
from torch import nn
from torch.nn import functional as F
from research_model import weighted_mean
from optimized_stage12_model import ResidualBlock,training_loss


def four_bins(logits):
    p5,q0,q3=torch.sigmoid(logits).unbind(-1)
    return torch.stack([(1-p5)*q0,(1-p5)*(1-q0),p5*(1-q3),p5*q3],-1)


class FinancialSpillover(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;self.graph_enabled=config['family']=='relation';width=config.get('hidden',64);drop=config.get('dropout',.15)
        self.stat=nn.Sequential(nn.Linear(311,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(drop),ResidualBlock(width,drop))
        self.conv1=nn.Conv1d(16,32,3);self.conv2=nn.Conv1d(32,32,3,dilation=2)
        self.fuse=nn.Sequential(nn.Linear(width+64,width),nn.LayerNorm(width),nn.GELU());self.price_head=nn.Linear(width,3)
        self.query=nn.Linear(106,16,bias=False);self.key=nn.Linear(106,16,bias=False);self.value=nn.Linear(width,width)
        self.spillover=nn.Sequential(nn.Linear(width*4,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(drop));self.delta=nn.Linear(width,3)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        self.gate=nn.Linear(width*2+3,1);self.age_rate=nn.Parameter(torch.tensor(-2.));self.graph_dropout=config.get('graph_dropout',.1)
    def forward(self,b):
        x=b['sequence'];mask=b['sequence_mask'];valid=mask.any(-1);z=torch.cat([torch.where(mask,x,0),mask.to(x.dtype)],-1).transpose(1,2)
        h=F.gelu(self.conv1(F.pad(z,(2,0))));h=F.gelu(self.conv2(F.pad(h,(4,0))));weights=valid.to(h.dtype)
        mean=(h*weights[:,None]).sum(-1)/weights.sum(-1).clamp_min(1)[:,None];index=(valid.long()*torch.arange(1,x.shape[1]+1,device=x.device)).max(-1).values-1
        last=h[torch.arange(len(h)),:,index.clamp_min(0)];temporal=torch.cat([mean,last],-1)*valid.any(-1)[:,None]
        context=self.fuse(torch.cat([self.stat(b['x']),temporal],-1));logits=self.price_head(context);price=four_bins(logits)
        available=logits.new_zeros(len(logits));age=available.clone();alpha=available.clone();graph=price
        if self.graph_enabled:
            w=b['peer_weight'];a=b['peer_age'];D,N,_=w.shape
            if w.shape!=(D,N,N) or N!=b['cohort_size'] or (w<0).any() or (a<0).any() or not torch.isfinite(w).all() or not torch.isfinite(a).all() or (w.diagonal(dim1=1,dim2=2)!=0).any():raise ValueError('Invalid candidate peer matrix')
            days,dst,src=torch.where(w>0)
            if len(dst):
                target=days*N+dst;source=days*N+src;prior=w[days,dst,src];edge_age=a[days,dst,src]
                attributes=b['x'][:,205:];q=self.query(attributes);k=self.key(attributes)
                score=(q[target]*k[source]).sum(-1)/4+torch.log(prior.clamp_min(1e-20))-F.softplus(self.age_rate)*edge_age
                maximum=score.new_full((len(context),),-torch.inf);maximum.scatter_reduce_(0,target,score,reduce='amax',include_self=True)
                att=torch.exp(score-maximum[target]);peer=weighted_mean(self.value(context[source]),target,att,len(context))
                count=available.clone();count.index_add_(0,target,torch.ones_like(att));available=(count>0).to(logits.dtype)
                mass=available.new_zeros(len(context));mass.index_add_(0,target,prior);numerator=mass.clone().zero_();numerator.index_add_(0,target,prior*edge_age);age=numerator/mass.clamp_min(1e-20)
                reliability=available
                if self.training:reliability=reliability*(torch.rand_like(reliability)>=self.graph_dropout)
                state=self.spillover(torch.cat([context,peer,context-peer,context*peer],-1));graph=four_bins(logits+self.delta(state))
                metadata=torch.stack([available,age,torch.log1p(count)],-1);alpha=reliability*torch.exp(-F.softplus(self.age_rate)*age)*torch.sigmoid(self.gate(torch.cat([context,state,metadata],-1))).squeeze(-1)
        probability=(1-alpha[:,None])*price+alpha[:,None]*graph
        return {'probability':probability,'price_probability':price,'graph_probability':graph,'graph_available':available,'graph_weight':alpha,'formal_graph_accepted':False}
