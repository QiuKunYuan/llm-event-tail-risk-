"""Real cached price inputs and explicit UNACCEPTED relation model for stage12 only."""
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build_candidate_fold_cache import SCHEMA, DTYPE, ROLES
from frozen_event_cache_io import digest_json
from research_model import DisclosureModel, peer_messages, weighted_mean, reliability_mixture
from validation_io import sha256


class Stage12Dataset:
    def __init__(self,cache,relations):
        self.root=Path(cache);self.manifest=json.loads((self.root/'manifest.json').read_text());m=self.manifest
        fold=m['fold']['name']
        if m['schema']!=SCHEMA or m['scope']!=f'full_active_{fold}_fold_OBSERVED_UNVERIFIED_inputs' or m['formal_financial_training_allowed'] is not False:
            raise ValueError('Only observed-unverified numeric caches permitted')
        cp=json.loads((self.root/'checkpoint.json').read_text())
        if not cp['complete'] or cp['manifest_sha256']!=sha256(self.root/'manifest.json'):raise ValueError('Incomplete cache')
        for name,expected in m['files_sha256'].items():
            if Path(name).name!=name or sha256(self.root/name)!=expected:raise ValueError('Cached numeric array changed')
        self.a={name[:-4]:np.load(self.root/name,mmap_mode='r',allow_pickle=False) for name in m['files_sha256']}
        self.relations_root=Path(relations);self.graph_manifest=json.loads((self.relations_root/'manifest.json').read_text())
        if self.graph_manifest['accepted_edges']!=0 or self.graph_manifest['formal_graph_available']:raise ValueError('Stage12 graph must remain unaccepted')
        self.codes=np.asarray(self.graph_manifest['cohort_codes']);allcodes={s:i for i,s in enumerate(m['stock_codes'])}
        if len(self.codes)!=100 or any(s not in allcodes for s in self.codes):raise ValueError('Original fixed cohort unavailable')
        self.si=np.asarray([allcodes[s] for s in self.codes],dtype='int64');self.days=m['dates'];self.ordinal=np.asarray([date.fromisoformat(d).toordinal() for d in self.days])
        self.full_day={d:i for i,d in enumerate(self.graph_manifest['calendar_sessions'])}
        self.routing={r['date']:r['snapshot'] for r in self.graph_manifest['day_routing']};self.loaded_graphs={}
        members=self.a['members']
        if members.dtype!=DTYPE:raise ValueError('Changed member dtype')
        inverse=np.full(len(allcodes),-1,dtype='int32');inverse[self.si]=np.arange(100)
        self.groups={r:{} for r in ROLES}
        for first in range(0,len(members),200000):
            block=members[first:first+200000];selected=inverse[block['stock']]>=0;b=block[selected]
            nodes=inverse[b['stock']]
            for role,role_name in enumerate(ROLES):
                rr=b[b['split']==role];nn=nodes[b['split']==role]
                for d in np.unique(rr['day']):
                    pos=rr['day']==d;c=rr[pos];n=nn[pos]
                    active=np.zeros(100,bool);labels=np.full(100,-1,dtype='int64');ends=np.zeros(100,'int64');observed=ends.copy();source=ends.copy()
                    if int(d) in self.groups[role_name]:
                        old=self.groups[role_name][int(d)];active,labels,ends,observed,source=old
                    if active[n].any():raise ValueError('Duplicate dated cohort member')
                    active[n]=True;labels[n]=c['label'];ends[n]=c['outcome_end'];observed[n]=c['observed_end'];source[n]=c['source_row']
                    self.groups[role_name][int(d)]=(active,labels,ends,observed,source)
        self.date_lists={role:sorted(group) for role,group in self.groups.items()}
        if any(not days for days in self.date_lists.values()):raise ValueError('Missing cohort split')
        self.identity={'cache_manifest_sha256':sha256(self.root/'manifest.json'),'relation_manifest_sha256':sha256(self.relations_root/'manifest.json'),
            'cohort_sha256':digest_json(self.codes.tolist()),'fold':fold}

    def graph(self,day,active):
        record=self.graph_manifest['snapshots'][self.routing[self.days[day]]]
        key=record['path']
        if key not in self.loaded_graphs:
            path=self.relations_root/key
            if sha256(path)!=record['sha256']:raise ValueError('Graph changed')
            with np.load(path,allow_pickle=False) as z:self.loaded_graphs[key]={name:z[name].copy() for name in z.files}
        g=self.loaded_graphs[key];chosen=active[g['company']]
        companies=g['company'][chosen];holders=g['holder'][chosen];share=g['share'][chosen]
        age=self.full_day[self.days[day]]-g['available_day'][chosen]
        if (age<0).any():raise ValueError('Future graph edges')
        _,holders=np.unique(holders,return_inverse=True)
        return companies.astype('int64'),holders.astype('int64'),share.astype('float32'),age.astype('float32')

    def batch(self,days,role,graph_enabled=True):
        seq=[];sm=[];market=[];mm=[];sectors=[];sim=[];mi=[];sindex=[];yy=[];pm=[];edges=[];holders=[];shares=[];ages=[]
        sector_offset=holder_offset=0
        for batch_day,d in enumerate(days):
            active,label,*_=self.groups[role][int(d)];h=np.arange(d-59,d+1);pad=h>=0;h=np.maximum(h,0)
            mask=np.asarray(self.a['stock_mask'][self.si[:,None],h])&pad[None,:,None]&active[:,None,None]
            values=np.asarray(self.a['stock'][self.si[:,None],h]);seq.append(np.where(mask,values,0));sm.append(mask)
            market.append(np.asarray(self.a['market'][h]));mm.append(np.asarray(self.a['market_mask'][h])&pad[:,None]);mi.append(np.full(100,batch_day,'int64'))
            mapping=np.asarray(self.a['sector_mapping'][self.si,d]);unique,inv=np.unique(mapping,return_inverse=True)
            for name in ('mapping_source','mapping_available','mapping_effective'):
                times=np.asarray(self.a[name][self.si,d]);known=(mapping>0)&active
                if ((times[known]<=0)|(times[known]>self.ordinal[d])).any():raise ValueError('Invalid asof sector mapping')
            sectors.append(np.asarray(self.a['sector'][unique[:,None],h]));sim.append(np.asarray(self.a['sector_mask'][unique[:,None],h])&pad[None,:,None])
            sindex.append(inv.astype('int64')+sector_offset);sector_offset+=len(unique)
            yy.append(label);pm.append(active)
            if graph_enabled:
                c,i,w,a=self.graph(int(d),active)
                edges.append(c+batch_day*100);holders.append(i+holder_offset);shares.append(w);ages.append(a)
                holder_offset+=int(i.max())+1 if len(i) else 0
        arrays={'seq':np.concatenate(seq),'seq_mask':np.concatenate(sm),'market_seq':np.stack(market),'market_mask':np.stack(mm),
            'market_index':np.concatenate(mi),'sector_seq':np.concatenate(sectors),'sector_mask':np.concatenate(sim),'sector_index':np.concatenate(sindex),
            'label':np.concatenate(yy),'prediction_member':np.concatenate(pm),'edges':np.stack([np.concatenate(edges),np.concatenate(holders)]) if edges else np.empty((2,0),'int64'),
            'share':np.concatenate(shares) if shares else np.empty(0,'float32'),'edge_age':np.concatenate(ages) if ages else np.empty(0,'float32')}
        if not all(np.isfinite(arrays[k]).all() for k in ('seq','market_seq','sector_seq','share','edge_age')):raise ValueError('Nonfinite observed data')
        return {key:torch.from_numpy(np.ascontiguousarray(value)) for key,value in arrays.items()}

    def metadata(self,days,role):
        result=[]
        for d in days:
            active,y,ends,observed,source=self.groups[role][int(d)]
            for i in np.flatnonzero(active):result.append({'date':self.days[d],'stock_code':str(self.codes[i]),'label_bin':int(y[i]),
                'outcome_end_ordinal':int(ends[i]),'observed_outcome_end_ordinal':int(observed[i]),'source_view_row':int(source[i]),'prediction_member':1})
        return result

    def table(self,days,role,summary=False):
        b=self.batch(days,role,False);active=b['prediction_member'].numpy()
        xx=[b['seq'].numpy(),b['market_seq'][b['market_index']].numpy(),b['sector_seq'][b['sector_index']].numpy()]
        masks=[b['seq_mask'].numpy(),b['market_mask'][b['market_index']].numpy(),b['sector_mask'][b['sector_index']].numpy()]
        if not summary:return np.concatenate([*[x.reshape(len(x),-1) for x in xx],*[m.reshape(len(m),-1) for m in masks]],axis=1)[active].astype('float32')
        output=[]
        for x,m in zip(xx,masks):
            output += [x[:,-1],x[:,-5],x[:,-20],m.mean(1)]
            for length in (5,20,60):
                v=x[:,-length:];mask=m[:,-length:];count=np.maximum(mask.sum(1),1)
                avg=(v*mask).sum(1)/count;std=np.sqrt(np.maximum((v*v*mask).sum(1)/count-avg*avg,0))
                output += [avg,std]
        return np.concatenate(output,axis=1)[active].astype('float32')


class CandidatePriceRelationModel(nn.Module):
    """Separate experimental wrapper; NEVER enters or promotes the formal graph gate."""
    def __init__(self,graph_enabled=False,dropout=.1):
        super().__init__();self.base=DisclosureModel(features=4,market_features=2,sector_features=1,event_dim=1,mode='price_only',modality_dropout=0)
        self.graph_enabled=graph_enabled;self.dropout=dropout

    def forward(self,b):
        context=self.base._context(b);price=torch.softmax(self.base.price_head(context),-1)
        graph_state=torch.zeros_like(context);available=context.new_zeros(len(context));age=available.clone()
        c,h=b['edges'];w=b['share'];edge_age=b['edge_age']
        if not torch.isfinite(w).all() or (w<0).any() or (w>1).any() or (edge_age<0).any():raise ValueError('Invalid candidate edge values')
        if self.graph_enabled and len(w):
            decayed=w*torch.exp(-F.softplus(self.base.age_rates[1])*edge_age/252)
            messages=torch.tanh(self.base.company_message(torch.cat([context[c],torch.zeros_like(context[c])],-1)))
            peers,peer_weight=peer_messages(messages,c,h,decayed,len(context))
            pooled=weighted_mean(torch.tanh(self.base.institution_message(peers)),c,peer_weight,len(context))
            mass=available.clone();mass.index_add_(0,c,peer_weight);available=(mass>0).to(context.dtype)
            numerator=age.clone();numerator.index_add_(0,c,peer_weight*edge_age/252);age=numerator/mass.clamp_min(torch.finfo(mass.dtype).tiny)
            if self.training and self.dropout:available=available*(torch.rand_like(available)>=self.dropout)
            graph_state=torch.tanh(self.base.graph_proj(torch.cat([context,pooled],-1)))*available[:,None]
        metadata=torch.stack([available,age,available],-1)  # quality = strict structure only, never institution certainty.
        graph_p=torch.softmax(self.base.graph_head(torch.cat([context,graph_state],-1)),-1)
        u=available*torch.exp(-F.softplus(self.base.age_rates[2])*age)*torch.sigmoid(self.base.graph_gate(torch.cat([context,graph_state,metadata],-1))).squeeze(-1)
        probability,alpha=reliability_mixture(price,torch.zeros_like(price),graph_p,torch.zeros_like(u),u)
        return {'probability':probability,'price_probability':price,'graph_probability':graph_p,'graph_weight':alpha[:,2],
                'graph_available':available,'graph_reliability':u,'formal_graph_accepted':False}
