"""Limited real candidate price/volume inputs; no market/graph/cache certification."""
import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path

import numpy as np
import torch

from build_candidate_price_batches import build_candidate_batches
from merge_candidate_sources import QuoteIdentityAdapter
from research_model import DisclosureModel
from risk_batch_contract import RiskBatchContract
from validation_io import new_private_directory,sha256,write_json

ORDER = ['raw_Dret_candidate','raw_close_candidate','log1p_volume_candidate','log1p_amount_candidate']


def extend_batch(original,history,stocks,quotes):
    n,t,_=original['seq'].shape
    if n!=len(stocks) or t!=len(history):
        raise ValueError('Historical window shape mismatch')
    values=np.zeros((n,t,4),dtype=np.float32)
    mask=np.zeros((n,t,4),dtype=bool)
    source=np.zeros((n,t,4),dtype=np.int64);available=np.zeros_like(source)
    values[:,:,0]=original['seq'][:,:,0];mask[:,:,0]=original['seq_mask'][:,:,0]
    source[:,:,0]=original['seq_source_ordinal'][:,:,0];available[:,:,0]=original['seq_available_ordinal'][:,:,0]
    provenance=[]
    for i,stock in enumerate(stocks):
        for j,day in enumerate(history):
            if day is None:continue
            q=quotes.get((stock,day))
            if q is None:continue
            if q['raw']['stock_code']!=stock or q['raw']['date']!=day:
                raise ValueError('Quote key differs from requested past observation')
            for f,(name,key,logarithm) in enumerate([('raw_close_candidate','close',False),('log1p_volume_candidate','volume',True),('log1p_amount_candidate','amount',True)],1):
                value=q['numeric'].get(key)
                if value is None:continue
                if not math.isfinite(value) or value<0 or (key=='close' and value==0):
                    continue
                transformed=math.log1p(value) if logarithm else value
                if not np.isfinite(np.float32(transformed)):
                    raise ValueError('Quote transform not finite float32')
                values[i,j,f]=transformed;mask[i,j,f]=True
                source[i,j,f]=available[i,j,f]=date.fromisoformat(day).toordinal()
                provenance.append({'stock_code':stock,'history_date':day,'feature':name,
                                   'source_sha256':q['source_sha256'],'source_kind':q['source_kind'],
                                   'source_locator':q['source_locator'],'availability_certified':False})
    return {**original,'seq':values,'seq_mask':mask,'seq_source_ordinal':source,'seq_available_ordinal':available},provenance


def build(quote_manifest,output_dir,**base_args):
    out=new_private_directory(output_dir)
    base_args['output_dir']=out/'return-only-base'
    base_args['forward_cpu']=False
    base_report=build_candidate_batches(**base_args)
    original_manifest=json.loads((out/'return-only-base/manifest.json').read_text())
    sessions=json.loads(Path(base_args['calendar']).read_text())['sessions']
    positions={d:i for i,d in enumerate(sessions)}
    stocks=original_manifest['explicit_selection']['stock_codes'];adapter=QuoteIdentityAdapter(quote_manifest)
    manifest={**original_manifest,'batches':[]}
    manifest['source_artifacts']=[{'path':str(out/'return-only-base'/a['path']) if not Path(a['path']).is_absolute() else a['path'],'sha256':a['sha256']} for a in original_manifest['source_artifacts']]
    manifest['frozen_event_cache']={'path':str(out/'return-only-base/unavailable_event_cache.json'),'sha256':sha256(out/'return-only-base/unavailable_event_cache.json')}
    manifest['feature_order']={**original_manifest['feature_order'],'stock':[{'name':name,'depends_on':['stock']} for name in ORDER]}
    manifest['quote_availability_policy']='source_day_close_candidate_unverified_no_late_identity_backfill'
    manifest['source_artifacts'].append({'path':str(Path(quote_manifest).resolve()),'sha256':sha256(quote_manifest)})
    for artifact in adapter.document['quote_sources']:
        manifest['source_artifacts'].append({'path':artifact['path'],'sha256':artifact['sha256']})
    provenance=[];counts={}
    for item in original_manifest['batches']:
        dd=item['date'];pos=positions[dd];h=sessions[max(0,pos-base_args.get('history_sessions',60)+1):pos+1]
        h=[None]*(base_args.get('history_sessions',60)-len(h))+h
        q={(r['raw']['stock_code'],r['raw']['date']):r for r in adapter.window(stocks,next(d for d in h if d),dd,dd)}
        with np.load(out/'return-only-base'/item['path'],allow_pickle=False) as archive:
            original={k:archive[k] for k in archive.files}
        a,p=extend_batch(original,h,stocks,q);provenance.extend(p)
        path=out/(dd+'.npz');np.savez_compressed(path,**a)
        manifest['batches'].append({'path':path.name,'sha256':sha256(path),'date':dd,'split':item['split']})
        counts[dd]={name:int(a['seq_mask'][:,:,i].sum()) for i,name in enumerate(ORDER)}
    with (out/'quote_record_provenance.csv').open('x',newline='') as f:
        if provenance:
            writer=csv.DictWriter(f,fieldnames=list(provenance[0]));writer.writeheader();writer.writerows(provenance)
    manifest['source_artifacts'].append({'path':'quote_record_provenance.csv','sha256':sha256(out/'quote_record_provenance.csv')})
    write_json(out/'manifest.json',manifest)
    contract=RiskBatchContract(out/'manifest.json');torch.set_num_threads(2);torch.manual_seed(42)
    model=DisclosureModel(features=4,market_features=1,sector_features=1,event_dim=1,mode='price_only');model.eval()
    forward=[]
    for item in contract.items:
        batch,_=contract.load(item,'cpu','price_only')
        with torch.inference_mode():r=model(batch)
        if not torch.isfinite(r['probability']).all() or not torch.allclose(r['probability'].sum(1),torch.ones(len(stocks))):
            raise ValueError('Untrained numerical forward failed')
        forward.append({'date':item['date'],'shape':list(r['probability'].shape),'finite_normalized':True})
    contract.assert_unchanged()
    report={'scope':'limited_real_candidate_quote_input_validation_not_financial_predictions',
            'source_return_validation':base_report['validation_passed'],'feature_masks':counts,'forward':forward,
            'formal_training_allowed':False,'model_training_performed':False,'market_sector_events_graph_certified':False,
            'real_risk_predictions_emitted':False,'identity':contract.identity}
    write_json(out/'candidate_quote_batch_report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['quote-manifest','returns','calendar','panel-report','index-report','views-report','index-view','output-dir']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fold',required=True);p.add_argument('--dates',nargs='+',required=True);p.add_argument('--stocks',nargs='+',required=True);p.add_argument('--history-sessions',type=int,default=60)
    a=vars(p.parse_args());quote=a.pop('quote_manifest');output=a.pop('output_dir');r=build(quote,output,**a);print(json.dumps({k:v for k,v in r.items() if k!='identity'},indent=2))


if __name__=='__main__':main()
