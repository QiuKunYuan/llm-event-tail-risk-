"""User-authorized, bounded real CANDIDATE CPU development pilot, not formal research.

Old synthetic-only trainers and certification gates remain unchanged. This entry
requires explicit --candidate-pilot, the frozen small pilot protocol and verified
full-fold cache. Same 100-stock as-of cohort, 60-day inputs and masks for Logit,
LightGBM and price GRU. Selection tunes; calibration fits T/alerts; test only evaluates.
Predictions, weights and membership stay private. Resume at model boundaries and
at saved GRU batch checkpoints; never call partial results a completed matrix.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import tempfile
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from lightgbm import LGBMClassifier

from candidate_fold_dataset import CandidateFoldDataset
from frozen_event_cache_io import atomic_json
from probability_calibration import (BIN_COLUMNS, cumulative_probabilities, normalized_probabilities,
                                      fit_temperature, select_threshold, temperature_scale)
from evaluate_predictions import metrics
from research_model import DisclosureModel
from validation_io import new_private_directory, sha256

VERSION='user-authorized-candidate-cpu-pilot-20261209-v1'


def check_protocol(cfg, explicit):
    if explicit is not True or cfg.get('version') != VERSION or cfg.get('scope') != 'OBSERVED_UNVERIFIED_development_pilot_not_formal_financial_matrix':
        raise ValueError('Explicit user-authorized candidate pilot only, not a formal optimizer')
    if cfg['fold']!='2021' or cfg['seed']!=42 or cfg['history_sessions']!=60 or cfg['pilot_cohort']['stocks']!=100 or cfg['pilot_cohort']['anchor_date']!='2017-01-03':
        raise ValueError('Fixed one-fold, one-seed, prelabel 100-stock cohort required')
    if any(cfg[k] is not False for k in ('formal_financial_training_allowed','graph_or_human_or_Qwen_certification_granted','GPU_allowed','market_proxy_is_DRETM_or_certified_A_share_market')):
        raise ValueError('Pilot cannot promote formal training, market or modality certification')
    if cfg['CPU_threads']!=2 or cfg['batch_size']!=512 or set(cfg['models'])!={'logit','lightgbm','price_gru'}:
        raise ValueError('Bounded CPU budget and model families required')
    for name, settings in cfg['models'].items():
        if len(settings)!=2: raise ValueError('Two development configurations per family only')
        allowed={'logit':{'C','max_iter'},'lightgbm':{'n_estimators','num_leaves'},'price_gru':{'lr','epochs'}}[name]
        if any(set(s)!=allowed for s in settings): raise ValueError('Unknown optimizer settings')
        if name=='price_gru' and any(s['epochs']!=1 or not 0<s['lr']<=.001 for s in settings): raise ValueError('One-epoch bounded GRU CPU pilot only')
        if name=='logit' and any(s['C'] not in (.1,1.) or s['max_iter']!=300 for s in settings): raise ValueError('Bounded Logit settings required')
        if name=='lightgbm' and any(not 1<=s['n_estimators']<=120 or not 2<=s['num_leaves']<=31 for s in settings): raise ValueError('Bounded tree settings required')


def atomic_torch(path, data):
    fd,temp=tempfile.mkstemp(prefix='.checkpoint.',dir=path.parent);os.close(fd)
    try: torch.save(data,temp);os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def ap5(probability, labels):
    p=normalized_probabilities(probability); y=np.asarray(labels); known=y>=0
    if not known.any() or not (y[known]>=2).any(): raise ValueError('Selection requires known >=5% events')
    return float(average_precision_score(y[known]>=2,p[known,2:].sum(1)))


def train_gru(dataset, train, settings, cfg, path):
    from model_execution_policy import require_model_execution
    require_model_execution('training')
    torch.manual_seed(cfg['seed'])
    model=DisclosureModel(features=4,market_features=2,sector_features=1,event_dim=1,mode='price_only',modality_dropout=0)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=.0001)
    order=np.random.default_rng(cfg['seed']).permutation(train)
    start=0; progress=path.with_suffix('.json')
    if path.exists():
        meta=json.loads(progress.read_text())
        if sha256(path)!=meta['sha256']:raise ValueError('GRU checkpoint SHA mismatch')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['settings']!=settings or not np.array_equal(saved['order'].numpy(),order):raise ValueError('GRU resume configuration/order mismatch')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
        start=saved['next_offset']
    model.train()
    for offset in range(start,len(order),cfg['batch_size']):
        ids=order[offset:offset+cfg['batch_size']];b=dataset.torch_batch(ids)
        labels=torch.from_numpy(dataset.members['label'][ids].astype('int64'))
        optimizer.zero_grad();out=model(b);loss=model.loss(out,labels)
        if not torch.isfinite(loss):raise ValueError('Nonfinite candidate GRU loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        next_offset=min(offset+cfg['batch_size'],len(order))
        if offset%(cfg['batch_size']*20)==0 or next_offset==len(order):
            atomic_torch(path,{'settings':settings,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                              'rng':torch.get_rng_state(),'order':torch.from_numpy(order),'next_offset':next_offset})
            atomic_json(progress,{'sha256':sha256(path),'next_offset':next_offset,'training_rows':len(order),
                                  'candidate_pilot':True,'formal_training_completed':False})
            print(json.dumps({'stage':'GRU_training','rows_processed':next_offset,'rows':len(order)}),flush=True)
    return model


def predict(model,name,dataset,indices,table=None):
    if name!='price_gru':return normalized_probabilities(model.predict_proba(table))
    model.eval(); pieces=[]
    with torch.inference_mode():
        for start in range(0,len(indices),512):
            pieces.append(model(dataset.torch_batch(indices[start:start+512]))['probability'].numpy())
    return normalized_probabilities(np.concatenate(pieces))


def prediction_frame(dataset,ids,probability):
    records=dataset.members[ids]; labels=records['label'].astype(int)
    frame=pd.DataFrame({'date':dataset.days[records['day']],'stock_code':dataset.codes[records['stock']],
                        'label_bin':labels,'source_view_row':records['source_row'],
                        'outcome_end_ordinal':records['outcome_end'],'observed_outcome_end_ordinal':records['observed_end']})
    for threshold,name in ((1,'label_loss'),(2,'label_loss_5pct'),(3,'label_loss_10pct')):
        frame[name]=np.where(labels>=0,(labels>=threshold).astype(int),-1)
    frame[list(BIN_COLUMNS)]=probability
    for name,v in cumulative_probabilities(probability).items():frame[name]=v
    return frame


def evaluate_candidate(frame,thresholds):
    result={}
    for name in ('loss','loss_5pct','loss_10pct'):
        score=metrics(frame,'p_'+name,thresholds[name]['threshold'],label='label_'+name)
        score.pop('daily_top10_selection',None)
        result[name]=score
    known=frame.label_bin>=0;p=frame[list(BIN_COLUMNS)].to_numpy();y=frame.loc[known,'label_bin'].to_numpy(dtype=int)
    result['four_bin_NLL']=float(-np.log(np.maximum(p[known][np.arange(len(y)),y],np.finfo(float).tiny)).mean()) if len(y) else None
    result['four_bin_Brier']=float(((p[known]-np.eye(4)[y])**2).sum(1).mean()) if len(y) else None
    result['population']='predeclared_100_stock_asof_candidate_pilot_NOT_full_A_share_population'
    return result


def run(cache, protocol, output, *, candidate_pilot=False, resume=False, logit_numerical_retry=False):
    from model_execution_policy import require_model_execution
    require_model_execution('training')
    cfg=json.loads(Path(protocol).read_text());check_protocol(cfg,candidate_pilot)
    torch.set_num_threads(cfg['CPU_threads'])
    dataset=CandidateFoldDataset(cache)
    if dataset.manifest['pilot_protocol_sha256']!=sha256(protocol):raise ValueError('Cache and pilot protocol differ')
    identity={'cache_manifest_sha256':sha256(dataset.root/'manifest.json'),'pilot_protocol_sha256':sha256(protocol),
              'logit_numerical_retry_3000_iterations_same_C_and_tolerance':bool(logit_numerical_retry),
              'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in
               ('run_candidate_cpu_baselines.py','candidate_fold_dataset.py','research_model.py','probability_calibration.py','evaluate_predictions.py')}}
    root=Path(output).resolve()
    if resume:
        state=json.loads((root/'checkpoint.json').read_text())
        if state['identity']!=identity:raise ValueError('Resume cache/code/protocol identity changed')
    else:
        root=new_private_directory(root);root.chmod(0o700)
        state={'schema':'candidate-cpu-baseline-progress-v1','identity':identity,'complete':False,'active_model':None,
               'completed_models':{},'formal_matrix_executed':False,'GPU_used':False}
        atomic_json(root/'checkpoint.json',state)
    groups={r:dataset.indices(r) for r in ('train','selection','calibration','test')}
    train=dataset.indices('train',known=True)
    if any(not len(v) for v in groups.values()) or set(dataset.members['label'][train])!={0,1,2,3}:raise ValueError('Pilot must contain all roles/four training classes')
    tables={}
    for role,ids in {'train':train,**{r:groups[r] for r in ('selection','calibration','test')}}.items():
        path=root/f'table_{role}.npy'
        saved_hash=state.setdefault('table_sha256',{}).get(role)
        if path.exists() and saved_hash is None:
            attempt=len(list(root.glob('incomplete_table_'+role+'_*')))
            path.rename(root/f'incomplete_table_{role}_{attempt}.npy')
        if saved_hash is not None:
            if not path.exists() or sha256(path)!=saved_hash:raise ValueError('Stored pilot table SHA changed')
            table=np.load(path,mmap_mode='r',allow_pickle=False)
            if table.shape!=(len(ids),840):raise ValueError('Stored pilot table shape changed')
        else:
            table=dataset.materialize_table(ids,path);state['table_sha256'][role]=sha256(path)
            atomic_json(root/'checkpoint.json',state)
        tables[role]=table
    for name,configs in cfg['models'].items():
        if name in state['completed_models']:
            saved=state['completed_models'][name]
            if sha256(root/(name+'_report.json'))!=saved['report_sha256'] or sha256(root/(name+'_test_predictions.csv.gz'))!=saved['predictions_sha256'] or sha256(root/saved['weights'])!=saved['weights_sha256']:
                raise ValueError('Completed model artifacts changed')
            continue
        state['active_model']=name;atomic_json(root/'checkpoint.json',state)
        best=None;trials=[]
        for trial,settings in enumerate(configs):
            if name=='logit':
                model=LogisticRegression(solver='lbfgs',C=settings['C'],max_iter=3000 if logit_numerical_retry else settings['max_iter'],random_state=cfg['seed'])
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter('always',ConvergenceWarning)
                    with threadpool_limits(limits=cfg['CPU_threads']):model.fit(tables['train'],dataset.members['label'][train])
                converged=not any(issubclass(w.category,ConvergenceWarning) for w in notices)
            elif name=='lightgbm':
                model=LGBMClassifier(objective='multiclass',num_class=4,n_estimators=settings['n_estimators'],num_leaves=settings['num_leaves'],
                    learning_rate=.05,min_child_samples=64,random_state=cfg['seed'],n_jobs=2,verbosity=-1)
                model.fit(tables['train'],dataset.members['label'][train]);converged=True
            else:model=train_gru(dataset,train,settings,cfg,root/f'gru_trial_{trial}.pt');converged=True
            selection=predict(model,name,dataset,groups['selection'],tables['selection'])
            score=ap5(selection,dataset.members['label'][groups['selection']])
            trials.append({'settings':settings,'selection_AP_loss_5pct':score,'optimizer_converged_or_fixed_budget_completed':converged,
                           'logit_numeric_iteration_limit':3000 if name=='logit' and logit_numerical_retry else settings.get('max_iter'),
                           'logit_actual_iterations':int(model.n_iter_.max()) if name=='logit' else None})
            print(json.dumps({'stage':'trial_complete','model':name,'trial':trial,'selection_AP_loss_5pct':score,'converged':converged}),flush=True)
            if converged and (best is None or score>best[0]):best=(score,model,settings)
        if best is None:raise ValueError(name+' optimizer did not converge; not a completed baseline')
        _,model,settings=best
        cal_probability=predict(model,name,dataset,groups['calibration'],tables['calibration'])
        cal=prediction_frame(dataset,groups['calibration'],cal_probability);known=cal.label_bin>=0
        temp=fit_temperature(cal_probability[known],cal.loc[known,'label_bin'],cal.loc[known,'date'],cal.loc[known,'outcome_end_ordinal'],2020,dataset.manifest['fold']['test_start'])
        scaled=temperature_scale(cal_probability,temp['temperature']);cal=prediction_frame(dataset,groups['calibration'],scaled)
        thresholds={name:select_threshold(cal.loc[known,'p_'+name],cal.loc[known,'label_'+name],days=cal.loc[known,'date'],
            outcome_end=cal.loc[known,'outcome_end_ordinal'],validation_year=2020,test_start=dataset.manifest['fold']['test_start'])
                    for name in ('loss','loss_5pct','loss_10pct')}
        test_raw=predict(model,name,dataset,groups['test'],tables['test'])
        test=prediction_frame(dataset,groups['test'],temperature_scale(test_raw,temp['temperature']))
        test.to_csv(root/(name+'_test_predictions.csv.gz'),index=False,compression='gzip')
        weight_path=root/('price_gru_selected.pt' if name=='price_gru' else name+'_selected.joblib')
        if name=='price_gru':atomic_torch(weight_path,model.state_dict())
        else:joblib.dump(model,weight_path)
        report={'scope':'real_OBSERVED_UNVERIFIED_100_stock_one_fold_one_seed_CPU_development_pilot',
                'model':name,'seed':42,'fold':'2021','selected_settings':settings,'trials':trials,'temperature':temp,
                'thresholds':thresholds,'test_metrics':evaluate_candidate(test,thresholds),
                'same_information':'60x4_stock_60x2_market_60x1_industry_and_masks; tabular_flatten_NOT_GRU_hidden_states',
                'pilot_members':{r:len(v) for r,v in groups.items()},'known_training_rows':len(train),
                'cache_manifest_sha256':identity['cache_manifest_sha256'],'unknown_test_members_preserved':True,
                'test_used_for_selection_or_calibration':False,'real_candidate_model_trained':True,
                'formal_financial_matrix_completed':False,'five_seed_or_bootstrap_results':False,'GPU_used':False}
        atomic_json(root/(name+'_report.json'),report)
        state['completed_models'][name]={'report_sha256':sha256(root/(name+'_report.json')),
            'predictions_sha256':sha256(root/(name+'_test_predictions.csv.gz')),'weights':weight_path.name,'weights_sha256':sha256(weight_path)}
        atomic_json(root/'checkpoint.json',state)
    if sha256(dataset.root/'manifest.json')!=identity['cache_manifest_sha256'] or sha256(protocol)!=identity['pilot_protocol_sha256']:
        raise ValueError('Cache/protocol changed during candidate training')
    for name,h in dataset.manifest['files_sha256'].items():
        if sha256(dataset.root/name)!=h:raise ValueError('Shared cache changed during candidate training')
    for name,h in identity['code_sha256'].items():
        if sha256(Path(__file__).with_name(name))!=h:raise ValueError('Training code changed during run')
    state.update(complete=True,active_model=None);atomic_json(root/'checkpoint.json',state)
    summary={'scope':'CPU_candidate_development_pilot_not_formal_financial_matrix','completed_models':list(state['completed_models']),
             'full_fold_inputs_prepared':True,'pilot_stock_count':100,'fold':'2021','seed':42,
             'formal_financial_matrix_completed':False,'GPU_used':False}
    atomic_json(root/'pilot_completion.json',summary);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--candidate-pilot',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--logit-numerical-retry',action='store_true',help='3000 iterations after numeric nonconvergence; same C, tolerance, inputs and two trials')
    a=p.parse_args();print(json.dumps(run(a.cache,a.protocol,a.output_dir,candidate_pilot=a.candidate_pilot,resume=a.resume,logit_numerical_retry=a.logit_numerical_retry),indent=2))


if __name__=='__main__':main()
