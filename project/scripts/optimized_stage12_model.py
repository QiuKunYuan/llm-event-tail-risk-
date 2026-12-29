"""Experimental enriched price/peer experts, no earnings or formal graph acceptance.

Multi-scale statistics plus optional causal short TCN or masked GRU, residual price
MLP, learned candidate peer attention and a bounded probability-mixture fallback.
"""
import torch
from torch import nn
from torch.nn import functional as F
from research_model import MaskedTemporalEncoder,peer_messages,weighted_mean,reliability_mixture


class ResidualBlock(nn.Module):
    def __init__(self,width,dropout):
        super().__init__();self.norm=nn.LayerNorm(width);self.net=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,width))
    def forward(self,x):return x+self.net(self.norm(x))


class CausalSequence(nn.Module):
    def __init__(self):
        super().__init__();self.first=nn.Conv1d(6,32,3);self.second=nn.Conv1d(32,32,3,dilation=2)
    def forward(self,x,mask):
        valid=mask.any(-1);x=torch.cat([torch.where(mask,x,0),mask.to(x.dtype)],-1).transpose(1,2)
        h=F.gelu(self.first(F.pad(x,(2,0))));h=F.gelu(self.second(F.pad(h,(4,0))))
        weights=valid.to(h.dtype);mean=(h*weights[:,None]).sum(-1)/weights.sum(-1).clamp_min(1)[:,None]
        index=(valid.to(torch.long)*torch.arange(1,x.shape[-1]+1,device=x.device)).max(-1).values-1
        last=h[torch.arange(len(h),device=h.device),:,index.clamp_min(0)];available=valid.any(-1).to(h.dtype)
        return torch.cat([mean,last],-1)*available[:,None]


class EnrichedPriceRelation(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;self.graph_enabled=config['family']=='graph';self.encoder=config['encoder'];dropout=config.get('dropout',.15)
        self.stat=nn.Sequential(nn.Linear(205,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout),ResidualBlock(128,dropout),ResidualBlock(128,dropout))
        if self.encoder=='tcn':self.temporal=CausalSequence()
        elif self.encoder=='gru':self.temporal=nn.ModuleList([MaskedTemporalEncoder(1,w) for w in (32,16,16)])
        elif self.encoder!='stats':raise ValueError('Unknown temporal encoder')
        self.fuse=nn.Sequential(nn.Linear(128+(0 if self.encoder=='stats' else 64),128),nn.LayerNorm(128),nn.GELU())
        self.price_head=nn.Linear(128,4)
        if self.graph_enabled:
            self.message=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,128))
            self.attention=nn.Sequential(nn.Linear(258,64),nn.GELU(),nn.Linear(64,1))
            self.graph_projection=nn.Sequential(nn.Linear(512,128),nn.LayerNorm(128),nn.GELU(),ResidualBlock(128,dropout))
            self.graph_head=nn.Linear(128,4);nn.init.zeros_(self.graph_head.weight);nn.init.zeros_(self.graph_head.bias)
            self.graph_gate=nn.Linear(259,1);nn.init.constant_(self.graph_gate.bias,-1.)
            self.age_rates=nn.Parameter(torch.tensor([-2.,-2.]));self.modality_dropout=.1

    def forward(self,b):
        stat=self.stat(b['x']);parts=[stat]
        if self.encoder=='tcn':parts.append(self.temporal(b['sequence'],b['sequence_mask']))
        elif self.encoder=='gru':parts.append(torch.cat([layer(b['sequence'][:,:,i:i+1],b['sequence_mask'][:,:,i:i+1]) for i,layer in enumerate(self.temporal)],-1))
        context=self.fuse(torch.cat(parts,-1));logits=self.price_head(context);price=F.softmax(logits,-1)
        available=context.new_zeros(len(context));age=available.clone();u=available.clone();graph=price
        if self.graph_enabled and b['share'].numel():
            c,h=b['edges'];w=b['share'];edge_age=b['edge_age']/252
            if not torch.isfinite(w).all() or not torch.isfinite(edge_age).all() or (w<=0).any() or (w>1).any() or (edge_age<0).any():raise ValueError('Invalid observed candidate edges')
            decayed=w*torch.exp(-F.softplus(self.age_rates[0])*edge_age)
            peers,mass=peer_messages(context[c],c,h,decayed,len(context))
            quality=torch.stack([torch.log1p(mass),edge_age],-1)
            attention=torch.sigmoid(self.attention(torch.cat([context[c],peers,quality],-1))).squeeze(-1)
            weight=mass*attention;pooled=weighted_mean(self.message(peers),c,weight,len(context))
            total=available.clone();total.index_add_(0,c,mass);available=(total>0).to(context.dtype)
            numerator=age.clone();numerator.index_add_(0,c,mass*edge_age);age=numerator/total.clamp_min(torch.finfo(total.dtype).tiny)
            if self.training:available=available*(torch.rand_like(available)>=self.modality_dropout)
            state=self.graph_projection(torch.cat([context,pooled,context-pooled,context*pooled],-1))*available[:,None]
            delta=self.graph_head(state)
            graph=F.softmax(logits+delta if self.config.get('residual_graph',True) else delta,-1)
            metadata=torch.stack([available,age,torch.log1p(total)],-1)
            u=available*torch.exp(-F.softplus(self.age_rates[1])*age)*torch.sigmoid(self.graph_gate(torch.cat([context,state,metadata],-1))).squeeze(-1)
        probability,alpha=reliability_mixture(price,torch.zeros_like(price),graph,torch.zeros_like(u),u)
        return {'probability':probability,'price_probability':price,'graph_probability':graph,'graph_weight':alpha[:,2],
            'graph_available':available,'graph_reliability':u,'formal_graph_accepted':False}


def training_loss(probability,label,config):
    if not torch.isin(label,torch.arange(4,device=label.device)).all():raise ValueError('Only known four-bin targets in training loss')
    p=probability.clamp_min(1e-8);nll=-torch.log(p).gather(1,label[:,None]).mean()
    risk=p[:,2:].sum(1).clamp(1e-6,1-1e-6);binary=(label>=2).to(p.dtype);bce=F.binary_cross_entropy(risk,binary)
    loss=nll+config.get('binary_weight',0)*bce;rank=nll.new_zeros(())
    if config.get('rank_weight',0) and binary.any() and (~binary.bool()).any():
        scores=torch.logit(risk);positive=scores[binary.bool()];negative=scores[~binary.bool()]
        pos=positive[torch.randperm(len(positive),device=p.device)[:min(128,len(positive))]]
        neg=negative[torch.randperm(len(negative),device=p.device)[:min(128,len(negative))]]
        rank=F.softplus(neg[None]-pos[:,None]).mean();loss=loss+config['rank_weight']*rank
    return loss,{'four_bin_NLL':float(nll.detach()),'binary_NLL':float(bce.detach()),'pairwise_rank_loss':float(rank.detach())}
