"""Past-only price/volume and tail features; candidate stock relation adaptation.

Original caches and outcomes are immutable. No model fit or label-derived edges.
ADGAT motivates attribute-conditioned spillover, not an exact reproduction claim.
"""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix

from optimized_stage12_data import OptimizedFold
from frozen_event_cache_io import atomic_json
from validation_io import sha256,new_private_directory

SCHEMA='financial-relation-price-input-v1'
PEER_FEATURES=[70+9*i+j for i in range(5) for j in (1,2,6)]+list(range(293,311))


def extra_features(raw,mask,market,sector,context_mask):
    """106 relative flow/coupling/tail summaries and 20x8 short inputs."""
    raw=np.asarray(raw,float);mask=np.asarray(mask,bool);n=raw.shape[0]
    if raw.shape!=(n,60,4) or mask.shape!=raw.shape:raise ValueError('60-session stock inputs required')
    r=raw[:,:,0];rm=mask[:,:,0];flows=np.zeros_like(raw);fm=mask.copy()
    flows[:,:,0]=np.log(np.maximum(raw[:,:,1],1e-12));fm[:,:,0]=mask[:,:,1]&(raw[:,:,1]>0)
    flows[:,:,1:3]=raw[:,:,2:4];fm[:,:,1:3]=mask[:,:,2:4]
    # log(amount/volume), only when both log1p observations represent positive amounts.
    valid=mask[:,:,2]&mask[:,:,3]&(raw[:,:,2]>0)&(raw[:,:,3]>0)
    flows[:,:,3]=np.log(np.maximum(np.expm1(np.clip(raw[:,:,3],0,80)),1e-12))-np.log(np.maximum(np.expm1(np.clip(raw[:,:,2],0,80)),1e-12));fm[:,:,3]=valid
    pieces=[];centered=[]
    for k in range(4):
        for length in (5,10,20,60):
            m=fm[:,-length:,k];v=np.where(m,flows[:,-length:,k],0);count=np.maximum(m.sum(1),1)
            mean=v.sum(1)/count;sd=np.sqrt(np.maximum((v*v).sum(1)/count-mean*mean,0));last=flows[:,-1,k];lastmask=fm[:,-1,k]
            relative=np.where(lastmask,last-mean,0);z=relative/np.maximum(sd,.1)
            t=np.arange(length,dtype=float);tm=(m*t).sum(1)/count;dv=np.where(m,v-mean[:,None],0);dt=np.where(m,t-tm[:,None],0)
            slope=(dv*dt).sum(1)/np.maximum((dt*dt).sum(1),1)
            pieces.extend([z[:,None],slope[:,None],sd[:,None],m.mean(1)[:,None]])
        m=fm[:,:,k];v=np.where(m,flows[:,:,k],0);count=np.maximum(m.sum(1),1);mean=v.sum(1)/count
        sd=np.sqrt(np.maximum((v*v).sum(1)/count-mean*mean,0));centered.append(np.where(m,(flows[:,:,k]-mean[:,None])/np.maximum(sd[:,None],.1),0))
    for other,om in ((market,context_mask[:,:,0]),(sector,context_mask[:,:,1])):
        for length in (5,20,60):
            m=rm[:,-length:]&om[:,-length:];count=np.maximum(m.sum(1),1);a=np.where(m,r[:,-length:],0);b=np.where(m,other[:,-length:],0)
            am=a.sum(1)/count;bm=b.sum(1)/count;av=np.maximum((a*a).sum(1)/count-am*am,0);bv=np.maximum((b*b).sum(1)/count-bm*bm,0);cov=(a*b).sum(1)/count-am*bm
            beta=cov/np.maximum(bv,1e-6);corr=cov/np.maximum(np.sqrt(av*bv),1e-6);resid=np.sqrt(np.maximum(av-2*beta*cov+beta*beta*bv,0))
            relative=np.prod(1+a,1)-np.prod(1+b,1);pieces.extend([beta[:,None],corr[:,None],resid[:,None],relative[:,None]])
    for length in (5,20,60):
        m=rm[:,-length:];v=np.where(m,r[:,-length:],0);count=np.maximum(m.sum(1),1);mean=v.sum(1)/count;dev=np.where(m,v-mean[:,None],0);sd=np.sqrt((dev*dev).sum(1)/count)
        skew=(dev**3).sum(1)/count/np.maximum(sd**3,1e-8);kurt=(dev**4).sum(1)/count/np.maximum(sd**4,1e-10)-3
        wealth=np.concatenate([np.ones((n,1)),np.cumprod(1+v,axis=1)],axis=1);peak=np.maximum.accumulate(wealth,axis=1);drawdown=(1-wealth/np.maximum(peak,1e-12)).max(1)
        run=np.zeros(n);longest=np.zeros(n)
        for j in range(length):run=np.where(m[:,j]&(v[:,j]<0),run+1,0);longest=np.maximum(longest,run)
        quantile=np.zeros(n)
        for i in range(n):
            if m[i].any():quantile[i]=np.quantile(v[i,m[i]],.1)
        pieces.extend([skew[:,None],kurt[:,None],drawdown[:,None],longest[:,None],quantile[:,None],m.mean(1)[:,None]])
    extra=np.concatenate(pieces,axis=1).astype('float32')
    sequence=np.stack([r,market,sector,centered[0],centered[1],centered[2],r-market,r-sector],axis=-1)[:,-20:]
    sm=np.stack([rm,context_mask[:,:,0],context_mask[:,:,1],fm[:,:,0],fm[:,:,1],fm[:,:,2],rm&context_mask[:,:,0],rm&context_mask[:,:,1]],axis=-1)[:,-20:]
    sequence=np.where(sm,sequence,0).astype('float32')
    if extra.shape!=(n,106) or not np.isfinite(extra).all() or not np.isfinite(sequence).all():raise ValueError('Invalid past feature values')
    return extra,sequence,sm


def pair_graph(batch,n,topk=32):
    """Top-k share-overlap peers, target self removed before any normalization."""
    member=batch['member'].numpy().reshape(-1,n);D=len(member);c,h=batch['edges'].numpy();w=batch['share'].numpy();age=batch['edge_age'].numpy()
    weights=np.zeros((D,n,n),'float32');ages=np.zeros_like(weights)
    for d in range(D):
        chosen=(c//n)==d;cc=c[chosen]%n;hh=h[chosen];ww=w[chosen];aa=age[chosen]
        if not len(cc):continue
        if (aa<0).any() or (ww<=0).any() or (ww>1).any() or len(set(zip(cc.tolist(),hh.tolist())))!=len(cc):raise ValueError('Invalid candidate pairs')
        _,hh=np.unique(hh,return_inverse=True);s=csr_matrix((ww,(cc,hh)),shape=(n,int(hh.max())+1));a=csr_matrix((ww*aa,(cc,hh)),shape=s.shape)
        p=(s@s.T).toarray();numerator=((a@s.T+s@a.T)*.5).toarray();np.fill_diagonal(p,0)
        p[~member[d],:]=0;p[:,~member[d]]=0
        if topk<n:
            idx=np.argsort(-p,axis=1,kind='stable')[:,topk:];p[np.arange(n)[:,None],idx]=0
        weights[d]=p;ages[d]=np.where(p>0,numerator/np.maximum(p,1e-20),0)/252
    return weights,ages


def graph_summary(x,w,age):
    selected=x[:,PEER_FEATURES];mass=w.sum(1);norm=w/np.maximum(mass[:,None],1e-20);mean=norm@selected;available=mass>0
    difference=np.where(available[:,None],selected-mean,0)
    quality=np.stack([available.astype(float),np.log1p((w>0).sum(1)),(norm*age).sum(1)],-1)
    return np.concatenate([mean,difference,quality],axis=1).astype('float32')


def prepare(old_inputs,output,folds):
    old_inputs=Path(old_inputs);out=Path(output)
    if not out.exists():new_private_directory(out)
    cp=out/'checkpoint.json';state={'complete':False,'folds':{},'preparer_sha256':sha256(__file__)}
    if cp.exists():
        state=json.loads(cp.read_text())
        if state['preparer_sha256']!=sha256(__file__):raise ValueError('Input preparer changed')
    for fold in folds:
        if fold in state['folds']:
            if sha256(out/fold/'manifest.json')!=state['folds'][fold]:raise ValueError('Prepared fold changed')
            continue
        base=OptimizedFold(old_inputs/fold,allow_test=True);root=new_private_directory(out/fold);source=Path(base.manifest['source_cache']);m=json.loads((source/'manifest.json').read_text());t=json.loads((source/'transforms.json').read_text())
        names=['stock_raw','stock_mask','market','market_mask','sector','sector_mask','sector_mapping'];arrays={}
        for name in names:
            if sha256(source/(name+'.npy'))!=m['files_sha256'][name+'.npy']:raise ValueError('Source numeric array changed')
            arrays[name]=np.load(source/(name+'.npy'),mmap_mode='r',allow_pickle=False)
        si=np.asarray([m['stock_codes'].index(c) for c in base.manifest['codes']]);roles={};mean=None;scale=None;seqscale=None
        for role,info in base.manifest['roles'].items():
            p=root/role;p.mkdir();D=len(info['days']);N=base.n
            x=np.lib.format.open_memmap(p/'x.npy',mode='w+',dtype='float32',shape=(D,N,380));seq=np.lib.format.open_memmap(p/'sequence.npy',mode='w+',dtype='float32',shape=(D,N,20,8));sm=np.lib.format.open_memmap(p/'sequence_mask.npy',mode='w+',dtype=bool,shape=(D,N,20,8))
            for j,day in enumerate(info['source_day_indices']):
                h=np.arange(day-59,day+1);pad=h>=0;h=np.maximum(h,0);active=np.asarray(base.a[role]['member'][j]);raw=np.asarray(arrays['stock_raw'][si[:,None],h]);mask=np.asarray(arrays['stock_mask'][si[:,None],h])&pad[None,:,None]&active[:,None,None]
                market=np.broadcast_to(np.asarray(arrays['market'][h,0])*t['market']['scale'][0]+t['market']['median'][0],(N,60));mapping=np.asarray(arrays['sector_mapping'][si,day]);sector=np.asarray(arrays['sector'][mapping[:,None],h,0])*t['sector']['scale'][0]+t['sector']['median'][0]
                cm=np.stack([np.broadcast_to(np.asarray(arrays['market_mask'][h,0])&pad,(N,60)),np.asarray(arrays['sector_mask'][mapping[:,None],h,0])&pad[None,:]],-1)&active[:,None,None]
                extra,s,ss=extra_features(raw,mask,market,sector,cm);own=np.concatenate([np.asarray(base.a[role]['x'][j]),extra],axis=1);own[~active]=0
                b=base.batch([j],role,True);w,age=pair_graph(b,N);g=graph_summary(own,w[0],age[0]);x[j]=np.concatenate([own,g],1);x[j,~active]=0;seq[j]=s;sm[j]=ss
            x.flush();seq.flush();sm.flush()
            if role=='train':
                sx=np.zeros(380);sq=sx.copy();count=0;ssq=np.zeros(8);scount=np.zeros(8)
                for first in range(0,D,32):
                    a=np.asarray(base.a[role]['member'][first:first+32]);v=np.asarray(x[first:first+32])[a].astype(float);sx+=v.sum(0);sq+=(v*v).sum(0);count+=len(v)
                    v=np.asarray(seq[first:first+32],dtype=float);mask=np.asarray(sm[first:first+32]);ssq+=np.where(mask,v*v,0).sum((0,1,2));scount+=mask.sum((0,1,2))
                mean=sx/count;scale=np.maximum(np.sqrt(np.maximum(sq/count-mean*mean,0)),1e-5);seqscale=np.maximum(np.sqrt(ssq/np.maximum(scount,1)),.01);seqscale[3:6]=1
            roles[role]={'files_sha256':{f:sha256(p/f) for f in ('x.npy','sequence.npy','sequence_mask.npy')},'days':info['days'],'members':info['prediction_members']}
            del x,seq,sm
        manifest={'schema':SCHEMA,'complete':True,'old_inputs':str(old_inputs/fold),'old_manifest_sha256':sha256(old_inputs/fold/'manifest.json'),'source_cache':str(source),'source_manifest_sha256':sha256(source/'manifest.json'),'source_files_sha256':{n:sha256(source/(n+'.npy')) for n in names},'codes':base.manifest['codes'],'cohort_size':base.n,'fold':base.manifest['fold'],'roles':roles,'feature_dim':311,'tree_graph_dim':380,'peer_feature_indices':PEER_FEATURES,'normalization':{'mean':mean.tolist(),'scale':scale.tolist(),'sequence_scale':seqscale.tolist(),'fit_role':'train_input_members_not_outcome_known_filter','clip':8},'feature_semantics':'205_old+64_relative_flow+24_market_industry_coupling+18_tail_shape;69_peer_summary','original_labels_and_members_changed':False,'formal_graph_accepted':False,'preparer_sha256':sha256(__file__)}
        atomic_json(root/'manifest.json',manifest);state['folds'][fold]=sha256(root/'manifest.json');atomic_json(cp,state);print(json.dumps({'stage':'financial_inputs_complete','fold':fold,'cohort':base.n,'features':311}),flush=True)
        del base,arrays
    state['complete']=True;atomic_json(cp,state)


class FinancialFold:
    def __init__(self,root,allow_test=False):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text());m=self.manifest
        if m['schema']!=SCHEMA or not m['complete']:raise ValueError('Incomplete financial inputs')
        if sha256(Path(m['old_inputs'])/'manifest.json')!=m['old_manifest_sha256']:raise ValueError('Old input identity changed')
        self.base=OptimizedFold(m['old_inputs'],allow_test=allow_test);self.n=self.base.n;self.graph_manifest=self.base.graph_manifest;self.a={};self.cache=OrderedDict()
        for role,info in m['roles'].items():
            if role in ('calibration','test') and not allow_test:continue
            for name,h in info['files_sha256'].items():
                if sha256(self.root/role/name)!=h:raise ValueError('Financial feature cache changed')
            self.a[role]={n:np.load(self.root/role/(n+'.npy'),mmap_mode='r',allow_pickle=False) for n in ('x','sequence','sequence_mask')}
            self.a[role].update({n:self.base.a[role][n] for n in ('member','label')})
        norm=m['normalization'];self.mean=np.asarray(norm['mean'],'float32');self.scale=np.asarray(norm['scale'],'float32');self.seqscale=np.asarray(norm['sequence_scale'],'float32');self.identity={'financial_manifest_sha256':sha256(self.root/'manifest.json'),**self.base.identity}
    def days(self,role):
        if role not in self.a:raise PermissionError('Calibration/test unavailable during search')
        return self.base.days(role)
    def frame_metadata(self,role):
        self.days(role);return self.base.frame_metadata(role)
    def batch(self,days,role,graph=True):
        self.days(role);a=self.a[role];member=np.asarray(a['member'][days]);x=np.clip((np.asarray(a['x'][days])-self.mean)/self.scale,-8,8);x[~member]=0
        b=self.base.batch(days,role,False);weights=[];ages=[]
        for day in days:
            key=(role,day)
            if key not in self.cache:
                pair=pair_graph(self.base.batch([day],role,True),self.n);self.cache[key]=(pair[0][0],pair[1][0])
                if len(self.cache)>64:self.cache.popitem(last=False)
            w,age=self.cache[key];weights.append(w);ages.append(age)
        seq=np.clip(np.asarray(a['sequence'][days])/self.seqscale,-8,8);sm=np.asarray(a['sequence_mask'][days]);seq=np.where(sm,seq,0)
        b.update(x=torch.from_numpy(x[:,:,:311].reshape(-1,311).copy()),sequence=torch.from_numpy(seq.reshape(-1,20,8).copy()),sequence_mask=torch.from_numpy(sm.reshape(-1,20,8).copy()),peer_weight=torch.from_numpy(np.stack(weights) if graph else np.zeros((len(days),self.n,self.n),'float32')),peer_age=torch.from_numpy(np.stack(ages)),cohort_size=self.n)
        return b
    def table(self,role,graph=False):
        self.days(role);a=self.a[role];parts=[];width=380 if graph else 311
        for first in range(0,len(a['member']),32):
            member=np.asarray(a['member'][first:first+32]);v=np.clip((np.asarray(a['x'][first:first+32])-self.mean)/self.scale,-8,8);parts.append(v[member,:width])
        return np.concatenate(parts).astype('float32')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-inputs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();prepare(a.old_inputs,a.output_dir,['2021','2022','2023','2024-partial'])
