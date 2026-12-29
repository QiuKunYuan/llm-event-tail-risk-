"""Read-only independent membership, normalization and sampled history audit.

No model predictions, optimizer, or test performance. Input audit may inspect test
membership to ensure unknowns are preserved; none of it chooses a model.
"""
import argparse
from datetime import date
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_stage12_results import source_members,check_members,digest,save,check_hashes


def verify(workspace,inputs,output):
    workspace=Path(workspace);inputs=Path(inputs);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite input verification')
    cp=json.loads((inputs/'checkpoint.json').read_text())
    if not cp['complete']:raise ValueError('Input preparation incomplete')
    results=[]
    for fold,h in cp['folds'].items():
        root=inputs/fold
        if digest(root/'manifest.json')!=h:raise ValueError('Prepared fold changed')
        m=json.loads((root/'manifest.json').read_text());cohort=m['codes'];N=len(cohort);cache=Path(m['source_cache']);original,json_manifest=source_members(cache,cohort)
        if N!=m['cohort_size'] or len(set(cohort))!=N or digest(cache/'manifest.json')!=m['identity']['cache_manifest_sha256']:raise ValueError('Source identity changed')
        si=np.asarray([json_manifest['stock_codes'].index(c) for c in cohort]);stock=np.load(cache/'stock.npy',mmap_mode='r',allow_pickle=False)
        mask=np.load(cache/'stock_mask.npy',mmap_mode='r',allow_pickle=False);raw=np.load(cache/'stock_raw.npy',mmap_mode='r',allow_pickle=False)
        sx=np.zeros(205);ss=sx.copy();count=0;sampled=0
        for role,info in m['roles'].items():
            check_hashes(root/role,info['files_sha256']);x=np.load(root/role/'x.npy',mmap_mode='r',allow_pickle=False);member=np.load(root/role/'member.npy',mmap_mode='r',allow_pickle=False);y=np.load(root/role/'label.npy',mmap_mode='r',allow_pickle=False)
            metadata=pd.DataFrame(json.loads((root/role/'metadata.json').read_text())).sort_values(['date','stock_code']).reset_index(drop=True)
            check_members(metadata,original[role]);D=len(info['days'])
            if x.shape!=(D,N,205) or member.shape!=(D,N) or y.shape!=(D,N) or not np.isin(y,[-1,0,1,2,3]).all():raise ValueError('Shape or label mismatch')
            if int(member.sum())!=info['prediction_members'] or int((member&(y>=0)).sum())!=info['known']:raise ValueError('Member/unknown coverage mismatch')
            rows=[]
            for j in range(D):
                for i in np.flatnonzero(member[j]):rows.append((info['days'][j],cohort[i],int(y[j,i])))
            from_arrays=pd.DataFrame(rows,columns=['date','stock_code','label_bin']).sort_values(['date','stock_code']).reset_index(drop=True)
            if not from_arrays.equals(original[role][['date','stock_code','label_bin']].astype({'label_bin':'int64'})):raise ValueError('Dense label order differs')
            for j in range(0,D,32):
                v=np.asarray(x[j:j+32]);a=np.asarray(member[j:j+32])
                if not np.isfinite(v).all() or np.any(v[~a]!=0):raise ValueError('Invalid inactive features')
                if role=='train':
                    value=v[a].astype(float);sx+=value.sum(0);ss+=(value*value).sum(0);count+=len(value)
            for j in sorted(set(np.linspace(0,D-1,min(5,D),dtype=int).tolist())):
                day=info['source_day_indices'][j];history=np.arange(day-59,day+1);pad=history>=0;history=np.maximum(history,0)
                sm=np.asarray(mask[si[:,None],history])&pad[None,:,None]&np.asarray(member[j])[:,None,None]
                value=np.where(sm,np.asarray(stock[si[:,None],history]),0)
                if not np.allclose(x[j,:,:4],value[:,-1],atol=1e-6):raise ValueError('Last-price history mismatch')
                valid=sm[:,-5:,0];rr=np.where(valid,np.asarray(raw[si[:,None],history[-5:],0]),0)
                expected=np.prod(1+rr.astype(float),axis=1)-1;expected[~member[j]]=0
                if not np.allclose(x[j,:,85],expected,atol=1e-6,rtol=1e-5):raise ValueError('Observed five-session history compound mismatch')
                fraction=valid.mean(1);fraction[~member[j]]=0
                if not np.allclose(x[j,:,86],fraction,atol=1e-6):raise ValueError('Historical missing count mismatch')
                if any(json_manifest['dates'][k]>info['days'][j] for k in history):raise ValueError('Future input day')
                sampled+=1
        mean=sx/count;scale=np.maximum(np.sqrt(np.maximum(ss/count-mean*mean,0)),1e-5)
        if not np.allclose(mean,m['normalization']['mean'],atol=1e-8) or not np.allclose(scale,m['normalization']['scale'],atol=1e-8):raise ValueError('Train-only normalization differs')
        results.append({'fold':fold,'cohort':N,'metadata_members_and_unknowns_verified':True,'all_features_finite_and_inactive_zero':True,
            'normalization_fit_all_train_inputs_not_labels_verified':True,'sampled_history_dates':sampled,'manifest_sha256':h})
        print(json.dumps({'stage':'optimized_fold_inputs_verified','fold':fold,'cohort':N,'sampled_dates':sampled}),flush=True)
    save(out,{'complete':True,'folds':results,'no_model_or_financial_performance_execution':True,'verifier_sha256':digest(__file__)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();verify(a.workspace,a.inputs,a.output)
