"""Versioned multi-scale price features and variable-sized candidate cohorts.

Original numeric caches and original stage12 code stay immutable. No model fit here.
Normalization uses train INPUT members, never selection/test labels or survival.
"""
from datetime import date
import json
from pathlib import Path
import numpy as np
import torch

from stage12_model_data import Stage12Dataset
from build_candidate_fold_cache import SCHEMA,DTYPE,ROLES
from frozen_event_cache_io import atomic_json,digest_json
from validation_io import sha256,new_private_directory

WINDOWS=(1,5,10,20,60)
FEATURE_SCHEMA='multiscale-price-return-statistics-and-short-sequence-v1'


class ResearchCohort(Stage12Dataset):
    def __init__(self,cache,relations):
        self.root=Path(cache);self.manifest=json.loads((self.root/'manifest.json').read_text());m=self.manifest;fold=m['fold']['name']
        if m['schema']!=SCHEMA or m['scope']!=f'full_active_{fold}_fold_OBSERVED_UNVERIFIED_inputs' or m['formal_financial_training_allowed'] is not False:raise ValueError('Unverified numeric source scope required')
        cp=json.loads((self.root/'checkpoint.json').read_text())
        if not cp['complete'] or cp['manifest_sha256']!=sha256(self.root/'manifest.json'):raise ValueError('Numeric source incomplete')
        for name,h in m['files_sha256'].items():
            if Path(name).name!=name or sha256(self.root/name)!=h:raise ValueError('Numeric source changed')
        self.a={name[:-4]:np.load(self.root/name,mmap_mode='r',allow_pickle=False) for name in m['files_sha256']}
        self.relations_root=Path(relations);self.graph_manifest=json.loads((self.relations_root/'manifest.json').read_text())
        if self.graph_manifest['accepted_edges'] or self.graph_manifest['formal_graph_available']:raise ValueError('Relations must remain candidates')
        self.codes=np.asarray(self.graph_manifest['cohort_codes']);self.n=len(self.codes);allcodes={s:i for i,s in enumerate(m['stock_codes'])}
        if not 100<=self.n<=1000 or len(set(self.codes))!=self.n or any(c not in allcodes for c in self.codes):raise ValueError('Invalid predeclared cohort')
        self.si=np.asarray([allcodes[c] for c in self.codes]);self.days=m['dates'];self.ordinal=np.asarray([date.fromisoformat(d).toordinal() for d in self.days])
        self.full_day={d:i for i,d in enumerate(self.graph_manifest['calendar_sessions'])};self.routing={r['date']:r['snapshot'] for r in self.graph_manifest['day_routing']};self.loaded_graphs={}
        self.transforms=json.loads((self.root/'transforms.json').read_text());members=self.a['members']
        if members.dtype!=DTYPE:raise ValueError('Invalid source membership dtype')
        inverse=np.full(len(allcodes),-1,dtype='int32');inverse[self.si]=np.arange(self.n);self.groups={r:{} for r in ROLES}
        for first in range(0,len(members),200000):
            b=members[first:first+200000];b=b[inverse[b['stock']]>=0];nodes=inverse[b['stock']]
            for role,name in enumerate(ROLES):
                selected=b['split']==role;rr=b[selected];nn=nodes[selected]
                for d in np.unique(rr['day']):
                    z=rr['day']==d;c=rr[z];idx=nn[z]
                    old=self.groups[name].get(int(d))
                    if old is None:
                        active=np.zeros(self.n,bool);y=np.full(self.n,-1,'int64');ends=np.zeros(self.n,'int64');observed=ends.copy();source=ends.copy()
                    else:active,y,ends,observed,source=old
                    if active[idx].any():raise ValueError('Duplicate original cohort member')
                    active[idx]=True;y[idx]=c['label'];ends[idx]=c['outcome_end'];observed[idx]=c['observed_end'];source[idx]=c['source_row']
                    self.groups[name][int(d)]=(active,y,ends,observed,source)
        self.date_lists={name:sorted(g) for name,g in self.groups.items()}
        if any(not v for v in self.date_lists.values()):raise ValueError('Empty source role')
        self.identity={'cache_manifest_sha256':sha256(self.root/'manifest.json'),'relations_manifest_sha256':sha256(self.relations_root/'manifest.json'),
            'cohort_sha256':digest_json(self.codes.tolist()),'cohort_size':self.n,'fold':fold}

    def features(self,day,role):
        active=self.groups[role][day][0];h=np.arange(day-59,day+1);pad=h>=0;h=np.maximum(h,0)
        stockmask=np.asarray(self.a['stock_mask'][self.si[:,None],h])&pad[None,:,None]&active[:,None,None]
        stock=np.where(stockmask,np.asarray(self.a['stock'][self.si[:,None],h]),0)
        marketmask=np.broadcast_to(np.asarray(self.a['market_mask'][h])&pad[:,None],(self.n,60,2))&active[:,None,None]
        market=np.where(marketmask,np.broadcast_to(np.asarray(self.a['market'][h]),(self.n,60,2)),0)
        mapping=np.asarray(self.a['sector_mapping'][self.si,day])
        for name in ('mapping_source','mapping_available','mapping_effective'):
            t=np.asarray(self.a[name][self.si,day]);known=(mapping>0)&active
            if ((t[known]<=0)|(t[known]>self.ordinal[day])).any():raise ValueError('Future sector mapping')
        sectormask=np.asarray(self.a['sector_mask'][mapping[:,None],h])&pad[None,:,None]&active[:,None,None]
        sector=np.where(sectormask,np.asarray(self.a['sector'][mapping[:,None],h]),0)
        summary=[]
        for x,m in [(stock,stockmask),(market,marketmask),(sector,sectormask)]:
            summary.extend([x[:,-1],x[:,-5],x[:,-20],m.mean(1)])
            for length in (5,20,60):
                v=x[:,-length:];mask=m[:,-length:];count=np.maximum(mask.sum(1),1)
                mean=(v*mask).sum(1)/count;std=np.sqrt(np.maximum((v*v*mask).sum(1)/count-mean*mean,0));summary.extend([mean,std])
        sr=np.where(stockmask[:,:,0],np.asarray(self.a['stock_raw'][self.si[:,None],h,0]),0)
        mr=market[:,:,0]*self.transforms['market']['scale'][0]+self.transforms['market']['median'][0]
        ir=sector[:,:,0]*self.transforms['sector']['scale'][0]+self.transforms['sector']['median'][0]
        returns=np.stack([sr,mr,ir],-1);mask=np.stack([stockmask[:,:,0],marketmask[:,:,0],sectormask[:,:,0]],-1)
        risk=return_features(returns,mask)
        x=np.concatenate([*summary,risk],axis=1).astype('float32');x[~active]=0
        sequence=np.stack([stock[:,:,0],market[:,:,0],sector[:,:,0]],-1)[:,-20:];seqmask=mask[:,-20:]
        if not np.isfinite(x).all() or not np.isfinite(sequence).all():raise ValueError('Nonfinite derived price features')
        return x.astype('float32'),sequence.astype('float32'),seqmask


def return_features(returns,mask):
    r=np.asarray(returns,float);m=np.asarray(mask,bool)
    if r.shape!=m.shape or r.ndim!=3 or r.shape[1]!=60 or not np.isfinite(r[m]).all() or (r[m]<-1).any():raise ValueError('Invalid observed past returns')
    output=[]
    for stream in range(3):
        for length in WINDOWS:
            valid=m[:,-length:,stream];v=np.where(valid,r[:,-length:,stream],0);count=np.maximum(valid.sum(1),1)
            mean=v.sum(1)/count;std=np.sqrt(np.maximum((v*v).sum(1)/count-mean*mean,0));down=np.sqrt((np.minimum(v,0)**2).sum(1)/count)
            minimum=np.where(valid,v,np.inf).min(1);maximum=np.where(valid,v,-np.inf).max(1);empty=~valid.any(1);minimum[empty]=0;maximum[empty]=0
            compound=np.prod(1+v,axis=1)-1
            output.extend([mean[:,None],std[:,None],down[:,None],minimum[:,None],maximum[:,None],
                ((v<0)&valid).sum(1)[:,None]/count[:,None],compound[:,None],valid.mean(1)[:,None],((v<=-.05)&valid).sum(1)[:,None]/count[:,None]])
    return np.concatenate(output,axis=1).astype('float32')


def prepare_fold(cache,relations,output):
    d=ResearchCohort(cache,relations);out=new_private_directory(output);roles={};total=[]
    for role in ROLES:
        days=d.date_lists[role];p=out/role;p.mkdir();D=len(days);N=d.n
        arrays={'x':np.lib.format.open_memmap(p/'x.npy',mode='w+',dtype='float32',shape=(D,N,205)),
            'sequence':np.lib.format.open_memmap(p/'sequence.npy',mode='w+',dtype='float32',shape=(D,N,20,3)),
            'sequence_mask':np.lib.format.open_memmap(p/'sequence_mask.npy',mode='w+',dtype=bool,shape=(D,N,20,3)),
            'member':np.lib.format.open_memmap(p/'member.npy',mode='w+',dtype=bool,shape=(D,N)),
            'label':np.lib.format.open_memmap(p/'label.npy',mode='w+',dtype='int8',shape=(D,N))}
        metadata=[]
        for j,day in enumerate(days):
            x,s,m=d.features(day,role);arrays['x'][j]=x;arrays['sequence'][j]=s;arrays['sequence_mask'][j]=m
            active,y,*_=d.groups[role][day];arrays['member'][j]=active;arrays['label'][j]=y;metadata.extend(d.metadata([day],role))
        for a in arrays.values():a.flush()
        (p/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False));files={name:sha256(p/name) for name in ['x.npy','sequence.npy','sequence_mask.npy','member.npy','label.npy','metadata.json']}
        known=np.asarray(arrays['member'])&(np.asarray(arrays['label'])>=0)
        roles[role]={'days':[d.days[day] for day in days],'source_day_indices':days,'prediction_members':int(arrays['member'].sum()),'known':int(known.sum()),'files_sha256':files}
        if role=='train':
            sx=np.zeros(205);ss=sx.copy();count=0
            for j in range(0,D,32):
                x=np.asarray(arrays['x'][j:j+32]);a=np.asarray(arrays['member'][j:j+32]);v=x[a].astype(float);sx+=v.sum(0);ss+=(v*v).sum(0);count+=len(v)
            mean=sx/count;scale=np.sqrt(np.maximum(ss/count-mean*mean,0));scale=np.maximum(scale,1e-5)
        del arrays
    manifest={'schema':FEATURE_SCHEMA,'complete':True,'identity':d.identity,'roles':roles,'codes':d.codes.tolist(),'cohort_size':d.n,'feature_dim':205,
        'feature_description':'70 historical summaries plus3streams*5windows*9 observed return summaries; sequence20sessions*3return channels with masks',
        'normalization':{'fit_role':'train','fit_on_all_input_members_not_known_outcome_filter':True,'mean':mean.tolist(),'scale':scale.tolist(),'clip':8},
        'relations':str(Path(relations).resolve()),'source_cache':str(Path(cache).resolve()),'fold':d.manifest['fold'],'formal_graph_accepted':False,
        'preparer_sha256':sha256(Path(__file__)),'source_labels_or_original_arrays_modified':False,'unknown_labels_kept':True}
    atomic_json(out/'manifest.json',manifest);print(json.dumps({'stage':'feature_cache_complete','fold':d.identity['fold'],'cohort':d.n,'roles':{k:v['prediction_members'] for k,v in roles.items()}}),flush=True)
    return manifest


class OptimizedFold:
    def __init__(self,root,allow_test=False):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text());m=self.manifest
        if m['schema']!=FEATURE_SCHEMA or not m['complete'] or m['formal_graph_accepted']:raise ValueError('Invalid optimized input cache')
        self.n=m['cohort_size'];self.allow_test=allow_test;self.mean=np.asarray(m['normalization']['mean'],'float32');self.scale=np.asarray(m['normalization']['scale'],'float32')
        self.a={};self.meta={}
        for role,info in m['roles'].items():
            if role in ('calibration','test') and not allow_test:continue
            for name,h in info['files_sha256'].items():
                if sha256(self.root/role/name)!=h:raise ValueError('Prepared input changed')
            self.a[role]={name:np.load(self.root/role/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in ('x','sequence','sequence_mask','member','label')}
            self.meta[role]=json.loads((self.root/role/'metadata.json').read_text())
        self.relations_root=Path(m['relations']);self.graph_manifest=json.loads((self.relations_root/'manifest.json').read_text())
        if sha256(self.relations_root/'manifest.json')!=m['identity']['relations_manifest_sha256']:raise ValueError('Relation routing changed')
        self.routing={r['date']:r['snapshot'] for r in self.graph_manifest['day_routing']};self.full_day={d:i for i,d in enumerate(self.graph_manifest['calendar_sessions'])};self.loaded_graphs={}
        self.identity={'prepared_manifest_sha256':sha256(self.root/'manifest.json'),**m['identity']}

    def days(self,role):
        if role not in self.a:raise PermissionError('Calibration/test unavailable in development search')
        return list(range(len(self.a[role]['member'])))

    def batch(self,days,role,graph=True):
        if role not in self.a:raise PermissionError('No test access during search')
        a=self.a[role];active=np.asarray(a['member'][days]);x=np.clip((np.asarray(a['x'][days])-self.mean)/self.scale,-8,8);x[~active]=0
        edges=[];holders=[];weights=[];ages=[];offset=0
        for position,day in enumerate(days):
            if not graph:continue
            date_str=self.manifest['roles'][role]['days'][day];record=self.graph_manifest['snapshots'][self.routing[date_str]];key=record['path']
            if key not in self.loaded_graphs:
                if sha256(self.relations_root/key)!=record['sha256']:raise ValueError('Snapshot changed')
                with np.load(self.relations_root/key,allow_pickle=False) as z:self.loaded_graphs[key]={k:z[k].copy() for k in z.files}
            z=self.loaded_graphs[key];chosen=active[position,z['company']];c=z['company'][chosen];h=z['holder'][chosen];w=z['share'][chosen];age=self.full_day[date_str]-z['available_day'][chosen]
            if (age<0).any():raise ValueError('Future relation')
            _,h=np.unique(h,return_inverse=True);edges.append(c+position*self.n);holders.append(h+offset);weights.append(w);ages.append(age.astype('float32'));offset+=int(h.max())+1 if len(h) else 0
        arrays={'x':x.reshape(-1,205),'sequence':np.asarray(a['sequence'][days]).reshape(-1,20,3),'sequence_mask':np.asarray(a['sequence_mask'][days]).reshape(-1,20,3),
            'member':active.reshape(-1),'label':np.asarray(a['label'][days]).reshape(-1).astype('int64'),
            'edges':np.stack([np.concatenate(edges),np.concatenate(holders)]) if edges else np.empty((2,0),'int64'),
            'share':np.concatenate(weights).astype('float32') if weights else np.empty(0,'float32'),'edge_age':np.concatenate(ages) if ages else np.empty(0,'float32')}
        return {k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in arrays.items()}

    def frame_metadata(self,role):
        if role not in self.a:raise PermissionError('No test access during search')
        return self.meta[role]

    def table(self,role):
        if role not in self.a:raise PermissionError('No test access during search')
        parts=[]
        for j in range(0,len(self.a[role]['member']),32):
            a=np.asarray(self.a[role]['member'][j:j+32]);x=np.clip((np.asarray(self.a[role]['x'][j:j+32])-self.mean)/self.scale,-8,8);parts.append(x[a])
        return np.concatenate(parts).astype('float32')
