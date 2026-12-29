"""Untrained experimental alternative: log-gross-return mean/volatility experts.

Financial inductive bias, not a claim that returns really follow this distribution.
Past volatility supplies a prior; learned corrections and a wider normal component
model tail risk. Four bins still target original compounded Dret losses. No Qwen.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from research_model import peer_messages,weighted_mean,reliability_mixture


def loss_bin_probabilities(mean,scale,tail_weight,tail_scale):
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Finite mean and positive log-return scale required')
    tw=torch.as_tensor(tail_weight);ts=torch.as_tensor(tail_scale)
    if tw.numel()!=1 or ts.numel()!=1 or not torch.isfinite(tw).all() or ((tw<0)|(tw>1)).any() or not torch.isfinite(ts).all() or (ts<1).any():raise ValueError('Valid mixture weight and wider tail scale required')
    thresholds=mean.new_tensor([0.,math.log(.95),math.log(.90)])
    z=(thresholds[None]-mean[:,None])/scale[:,None]
    cdf=.5*(1+torch.erf(z/math.sqrt(2)));wide=.5*(1+torch.erf(z/tail_scale/math.sqrt(2)))
    q=(1-tail_weight)*cdf+tail_weight*wide
    p=torch.stack([1-q[:,0],q[:,0]-q[:,1],q[:,1]-q[:,2],q[:,2]],-1).clamp_min(1e-8)
    return p/p.sum(1,keepdim=True)


class DistributionalPriceRelation(nn.Module):
    def __init__(self,config,normalization):
        super().__init__();self.graph_enabled=config['family']=='graph';self.config=config
        self.register_buffer('feature_mean',torch.tensor(normalization['mean'],dtype=torch.float32));self.register_buffer('feature_scale',torch.tensor(normalization['scale'],dtype=torch.float32))
        self.encoder=nn.Sequential(nn.Linear(205,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,32),nn.GELU())
        self.mean_head=nn.Linear(32,1);self.scale_head=nn.Linear(32,1);self.wide_mean=nn.Linear(205,1,bias=False)
        for layer in (self.mean_head,self.scale_head,self.wide_mean):nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.mean_head.bias);nn.init.zeros_(self.scale_head.bias)
        self.tail_weight_logit=nn.Parameter(torch.tensor(-1.));self.tail_scale_logit=nn.Parameter(torch.tensor(0.))
        if self.graph_enabled:
            self.attention=nn.Sequential(nn.Linear(70,32),nn.GELU(),nn.Linear(32,1));self.correction=nn.Sequential(nn.Linear(136,32),nn.GELU(),nn.Linear(32,2))
            nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
            self.gate=nn.Linear(71,1);nn.init.constant_(self.gate.bias,-1.)
            self.age_rates=nn.Parameter(torch.tensor([-2.,-2.]))

    def forward(self,b):
        h=self.encoder(b['x']);mean=.12*torch.tanh(self.mean_head(h).squeeze(-1)+self.wide_mean(b['x']).squeeze(-1))
        past_daily_std=(b['x'][:,98]*self.feature_scale[98]+self.feature_mean[98]).clamp(.004,.2)
        prior=math.sqrt(5)*torch.log1p(past_daily_std);scale=(prior*torch.exp(.75*torch.tanh(self.scale_head(h).squeeze(-1)))).clamp_min(.004)
        tail_weight=.01+.24*torch.sigmoid(self.tail_weight_logit);tail_scale=1.2+2.8*torch.sigmoid(self.tail_scale_logit)
        price=loss_bin_probabilities(mean,scale,tail_weight,tail_scale);graph=price;available=mean.new_zeros(len(mean));age=available.clone();u=available.clone()
        if self.graph_enabled and b['share'].numel():
            c,i=b['edges'];w=b['share'];edge_age=b['edge_age']/252
            if not torch.isfinite(w).all() or not torch.isfinite(edge_age).all() or (w<=0).any() or (w>1).any() or (edge_age<0).any():raise ValueError('Invalid candidate edges')
            context=torch.cat([h,mean[:,None],torch.log(scale)[:,None]],-1)
            weights=w*torch.exp(-F.softplus(self.age_rates[0])*edge_age);peers,mass=peer_messages(context[c],c,i,weights,len(mean))
            metadata=torch.stack([torch.log1p(mass),edge_age],-1);attention=torch.sigmoid(self.attention(torch.cat([context[c],peers,metadata],-1))).squeeze(-1)
            # Target exposure and peer exposure both matter; never include self peers.
            pooled=weighted_mean(peers,c,mass*w*attention,len(mean));total=available.clone();total.index_add_(0,c,mass*w)
            available=(total>0).to(mean.dtype);numerator=age.clone();numerator.index_add_(0,c,mass*w*edge_age);age=numerator/total.clamp_min(torch.finfo(total.dtype).tiny)
            if self.training:available=available*(torch.rand_like(available)>=.1)
            delta=self.correction(torch.cat([context,pooled,context-pooled,context*pooled],-1))
            graph_mean=mean+.04*torch.tanh(delta[:,0]);graph_scale=scale*torch.exp(.5*torch.tanh(delta[:,1]))
            graph=loss_bin_probabilities(graph_mean,graph_scale,tail_weight,tail_scale)
            meta=torch.stack([available,age,torch.log1p(total)],-1)
            u=available*torch.exp(-F.softplus(self.age_rates[1])*age)*torch.sigmoid(self.gate(torch.cat([context,pooled,meta],-1))).squeeze(-1)
        p,alpha=reliability_mixture(price,torch.zeros_like(price),graph,torch.zeros_like(u),u)
        return {'probability':p,'price_probability':price,'graph_probability':graph,'graph_available':available,'graph_reliability':u,'graph_weight':alpha[:,2],
            'latent_log_return_mean':mean,'latent_log_return_scale':scale,'past_volatility_prior':prior,'formal_graph_accepted':False}
