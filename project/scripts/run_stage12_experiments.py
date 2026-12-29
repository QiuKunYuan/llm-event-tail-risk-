"""User-authorized real candidate CPU price/price-relation experiments, no Qwen.

The fixed 100-stock development population is NOT the full market. Graph identities
remain raw unaccepted candidates. Choose epochs on five-seed mean selection AP;
calibrate later, test once. Original caches/formal graph gates remain immutable.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import warnings
from sklearn.exceptions import ConvergenceWarning

from stage12_model_data import Stage12Dataset, CandidatePriceRelationModel
from probability_calibration import BIN_COLUMNS, normalized_probabilities, cumulative_probabilities, fit_temperature, temperature_scale
from frozen_event_cache_io import atomic_json
from run_candidate_cpu_baselines import atomic_torch
from model_execution_policy import require_model_execution
from validation_io import sha256, new_private_directory

SEEDS=(42,2024,7,123,3407)
VARIANTS=('price_only','price_graph_no_event')
ROLES=('train','selection','calibration','test')
CONFIG={'schema':'stage12-real-candidate-CPU-v1','cohort_stocks':100,'epochs':2,'learning_rate':.001,
        'weight_decay':.0001,'date_batch_size':8,'CPU_threads':2,'graph_modality_dropout':.1,
        'mode':'price_context_with_candidate_graph_and_no_earnings','formal_graph_available':False}


def chunk(values,size):
    for first in range(0,len(values),size):yield values[first:first+size]


def ap5(frame):
    known=frame.label_bin>=0;y=frame.loc[known,'label_bin'].to_numpy()>=2
    return float(average_precision_score(y,frame.loc[known,'p_loss_5pct'])) if y.any() else None


def prediction_frame(metadata,probability,available=None,weight=None):
    probability=normalized_probabilities(probability);frame=pd.DataFrame(metadata)
    frame[list(BIN_COLUMNS)]=probability
    for name,v in cumulative_probabilities(probability).items():frame[name]=v
    if available is not None:frame['candidate_graph_available']=available
    if weight is not None:frame['raw_candidate_graph_weight']=weight
    return frame


def infer(model,data,role):
    require_model_execution('inference',profile='stage12_candidate_graph' if model.graph_enabled else 'stage12_candidate_price')
    model.eval();metadata=[];parts=[];available=[];weights=[]
    with torch.inference_mode():
        for days in chunk(data.date_lists[role],CONFIG['date_batch_size']):
            b=data.batch(days,role,model.graph_enabled);out=model(b);active=b['prediction_member'].numpy()
            metadata.extend(data.metadata(days,role));parts.append(out['probability'].numpy()[active]);available.append(out['graph_available'].numpy()[active]);weights.append(out['graph_weight'].numpy()[active])
    return prediction_frame(metadata,np.concatenate(parts),np.concatenate(available),np.concatenate(weights))


def threshold_f2(scores,labels):
    scores=np.asarray(scores);labels=np.asarray(labels,dtype=int)
    if not labels.sum():return None
    order=np.argsort(-scores,kind='stable');s=scores[order];y=labels[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(y)[ends];fp=ends+1-tp;fn=y.sum()-tp
    f2=5*tp/np.maximum(5*tp+4*fn+fp,1)
    candidates=[(float(v),float(t)) for v,t in zip(f2,s[ends])]
    candidates.append((float(5*y.sum()/max(5*y.sum()+len(y)-y.sum(),1)),0.))
    return max(candidates)[1]


def score(frame,threshold=None):
    p=normalized_probabilities(frame[list(BIN_COLUMNS)].to_numpy());known=frame.label_bin.to_numpy()>=0;y=frame.loc[known,'label_bin'].to_numpy(dtype=int)
    q=p[known];binary=y>=2;pp=q[:,2:].sum(1)
    nll=float(-np.log(np.maximum(q[np.arange(len(y)),y],np.finfo(float).tiny)).mean())
    brier=float(((q-np.eye(4)[y])**2).sum(1).mean())
    ece=0.
    for first in range(10):
        selected=(pp>=first/10)&((pp<(first+1)/10) if first<9 else (pp<=1))
        if selected.any():ece+=selected.mean()*abs(pp[selected].mean()-binary[selected].mean())
    result={'prediction_members':len(frame),'known_outcomes':len(y),'unknown_outcomes':len(frame)-len(y),
        'AP_loss_5pct':float(average_precision_score(binary,pp)),'NLL':nll,'Brier_four_bin':brier,'Brier_loss_5pct':float(((pp-binary)**2).mean()),'ECE_loss_5pct_10_bins':float(ece),
        'known_loss_5pct_prevalence':float(binary.mean()),'threshold_from_calibration':threshold}
    if threshold is not None:
        alert=pp>=threshold;tp=int((alert&binary).sum());fp=int((alert&~binary).sum());fn=int((~alert&binary).sum())
        result.update(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,FNR=fn/(tp+fn) if tp+fn else None,false_positive_count=fp)
    if 'candidate_graph_available' in frame:
        result['candidate_graph_available_fraction']=float(frame.candidate_graph_available.mean());result['raw_mean_graph_weight']=float(frame.raw_candidate_graph_weight.mean())
    return result


def artifact_hashes(root):
    return {str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*')) if p.is_file() and p!=root/'completed.json'}


def verify_artifacts(root,hashes):
    if not hashes:raise ValueError('Missing completed artifact hashes')
    for name,expected in hashes.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or sha256(root/path)!=expected:raise ValueError('Completed artifact changed')


def verify_report(root,report,identity,epoch):
    if not report.get('complete') or report['identity']!=identity or report['config']!=CONFIG or report['selected_epoch_by_seed_mean_selection_AP']!=epoch:
        raise ValueError('Completed report identity changed')
    if report['formal_graph_accepted'] or report['Qwen_or_earnings_used'] or report['GPU_used']:raise ValueError('Invalid completed scope')
    for name,field in [('test_predictions.csv.gz','predictions_sha256'),(f'epoch_{epoch}.pt','model_weights_sha256'),
                       ('calibration_raw_predictions.csv.gz','calibration_predictions_sha256'),('raw_test_predictions.csv.gz','raw_predictions_sha256')]:
        if sha256(root/name)!=report[field]:raise ValueError('Completed report artifact changed')


def train(data,variant,seed,root,identity):
    profile='stage12_candidate_graph' if variant!='price_only' else 'stage12_candidate_price'
    require_model_execution('training',profile=profile)
    torch.manual_seed(seed);model=CandidatePriceRelationModel(variant!='price_only',CONFIG['graph_modality_dropout'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    root.mkdir(exist_ok=True);cp=root/'checkpoint.pt';side=root/'checkpoint.json'
    state={'epoch':0,'next_batch':0,'step':0,'loss_sum':0.,'known_targets':0,'history':[]}
    if cp.exists():
        meta=json.loads(side.read_text());
        if meta['identity']!=identity or meta['config']!=CONFIG or sha256(cp)!=meta['sha256']:raise ValueError('Checkpoint/source/code identity mismatch')
        saved=torch.load(cp,map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);state=saved['state']
        for entry in state['history']:
            if sha256(root/f"epoch_{entry['epoch']}.pt")!=entry['checkpoint_sha256'] or sha256(root/f"selection_epoch_{entry['epoch']}.csv.gz")!=entry['selection_predictions_sha256']:
                raise ValueError('Completed epoch artifact changed')
    def save():
        atomic_torch(cp,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),'state':state})
        atomic_json(side,{'sha256':sha256(cp),'identity':identity,'config':CONFIG,'state':state,'formal_graph_accepted':False})
    while state['epoch']<CONFIG['epochs']:
        epoch=state['epoch'];order=np.random.default_rng(seed+1009*epoch).permutation(data.date_lists['train']).tolist();batches=list(chunk(order,CONFIG['date_batch_size']))
        model.train()
        for batch in range(state['next_batch'],len(batches)):
            b=data.batch(batches[batch],'train',model.graph_enabled);selected=b['prediction_member']&(b['label']>=0)
            if selected.any():
                optimizer.zero_grad(set_to_none=True);out=model(b);loss=-torch.log(out['probability'][selected].clamp_min(1e-12)).gather(1,b['label'][selected,None]).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite real candidate loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                n=int(selected.sum());state['loss_sum']+=float(loss.detach())*n;state['known_targets']+=n;state['step']+=1
            state['next_batch']=batch+1
            if batch%25==0 or batch+1==len(batches):save()
        selection=infer(model,data,'selection');epochfile=root/f'epoch_{epoch+1}.pt';atomic_torch(epochfile,model.state_dict())
        selectionpath=root/f'selection_epoch_{epoch+1}.csv.gz';selection.to_csv(selectionpath,index=False,compression='gzip')
        entry={'epoch':epoch+1,'train_NLL':state['loss_sum']/max(state['known_targets'],1),'selection_AP_loss_5pct':ap5(selection),
               'checkpoint_sha256':sha256(epochfile),'selection_predictions_sha256':sha256(selectionpath),'optimizer_steps_cumulative':state['step']}
        state['history'].append(entry);state.update(epoch=epoch+1,next_batch=0,loss_sum=0.,known_targets=0);save()
        atomic_json(root/'history.json',state['history'])
        print(json.dumps({'stage':'epoch_complete','fold':data.manifest['fold']['name'],'variant':variant,'seed':seed,**entry}),flush=True)
    return state['history']


def finalize(data,model,root,variant,seed,epoch,identity):
    path=root/f'epoch_{epoch}.pt';model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    cal=infer(model,data,'calibration');cal.to_csv(root/'calibration_raw_predictions.csv.gz',index=False,compression='gzip')
    known=cal.label_bin>=0;fold=data.manifest['fold'];year=int(fold['calibration_start'][:4])
    t=fit_temperature(cal.loc[known,list(BIN_COLUMNS)].to_numpy(),cal.loc[known,'label_bin'],cal.loc[known,'date'],cal.loc[known,'outcome_end_ordinal'],year,fold['test_start'])
    scaled=temperature_scale(cal[list(BIN_COLUMNS)].to_numpy(),t['temperature']);calibrated=prediction_frame(cal.drop(columns=[*BIN_COLUMNS,'p_loss','p_loss_5pct','p_loss_10pct']).to_dict('records'),scaled)
    threshold=threshold_f2(calibrated.loc[known,'p_loss_5pct'],calibrated.loc[known,'label_bin']>=2)
    raw=infer(model,data,'test');test=prediction_frame(raw.drop(columns=[*BIN_COLUMNS,'p_loss','p_loss_5pct','p_loss_10pct']).to_dict('records'),temperature_scale(raw[list(BIN_COLUMNS)].to_numpy(),t['temperature']))
    raw.to_csv(root/'raw_test_predictions.csv.gz',index=False,compression='gzip')
    test.to_csv(root/'test_predictions.csv.gz',index=False,compression='gzip')
    report={'complete':True,'scope':'real_candidate_fixed_100_stock_development_not_full_market_or_certified_graph',
        'fold':fold['name'],'variant':variant,'seed':seed,'selected_epoch_by_seed_mean_selection_AP':epoch,
        'test_metrics':score(test,threshold),'raw_test_metrics':score(raw),'temperature':t,
        'selection_or_calibration_used_test':False,'model_weights_sha256':sha256(path),'predictions_sha256':sha256(root/'test_predictions.csv.gz'),
        'calibration_predictions_sha256':sha256(root/'calibration_raw_predictions.csv.gz'),'raw_predictions_sha256':sha256(root/'raw_test_predictions.csv.gz'),
        'identity':identity,'config':CONFIG,'Qwen_or_earnings_used':False,'GPU_used':False,'formal_graph_accepted':False}
    atomic_json(root/'report.json',report);print(json.dumps({'stage':'test_complete','fold':fold['name'],'variant':variant,'seed':seed,'AP_loss_5pct':report['test_metrics']['AP_loss_5pct']}),flush=True)
    return report


def baselines(data,out):
    require_model_execution('training',profile='stage12_candidate_baselines')
    matrices={};meta={}
    for role in ROLES:
        rows=[];summary=[];m=[]
        for days in chunk(data.date_lists[role],8):rows.append(data.table(days,role));summary.append(data.table(days,role,True));m+=data.metadata(days,role)
        matrices[role]=(np.concatenate(rows),np.concatenate(summary));meta[role]=pd.DataFrame(m)
    train=meta['train'].label_bin>=0;reports=[]
    for name,configs in [('logit',[{'C':.1},{'C':1.}]),('lightgbm',[{'n_estimators':60,'num_leaves':15},{'n_estimators':120,'num_leaves':31}])]:
        reportpath=out/(name+'_report.json')
        if reportpath.exists():
            report=json.loads(reportpath.read_text())
            if report['data_identity']!=data.identity or not report['complete']:raise ValueError('Baseline report identity changed')
            verify_artifacts(out,report['artifact_sha256']);reports.append(report);continue
        best=None;trials=[];column=1 if name=='logit' else 0
        for settings in configs:
            if name=='logit':
                model=make_pipeline(StandardScaler(),LogisticRegression(C=settings['C'],max_iter=4000,random_state=42,solver='lbfgs'))
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter('always',ConvergenceWarning)
                    with threadpool_limits(limits=2):model.fit(matrices['train'][column][train],meta['train'].loc[train,'label_bin'])
                converged=not any(issubclass(n.category,ConvergenceWarning) for n in notices)
            else:
                model=LGBMClassifier(objective='multiclass',num_class=4,learning_rate=.05,min_child_samples=64,n_jobs=2,verbosity=-1,random_state=42,**settings)
                model.fit(matrices['train'][column][train],meta['train'].loc[train,'label_bin']);converged=True
            if list(model.classes_)!=[0,1,2,3]:raise ValueError('Missing baseline class')
            selection=prediction_frame(meta['selection'].to_dict('records'),model.predict_proba(matrices['selection'][column]));ap=ap5(selection)
            trials.append({'settings':settings,'selection_AP_loss_5pct':ap,'optimizer_converged':converged})
            if converged and (best is None or ap>best[0]):best=(ap,model,settings)
        if best is None:
            atomic_json(out/(name+'_failed.json'),{'complete':False,'trials':trials,'reason':'optimizer not converged'});continue
        _,model,settings=best;cal=prediction_frame(meta['calibration'].to_dict('records'),model.predict_proba(matrices['calibration'][column]));known=cal.label_bin>=0;fold=data.manifest['fold']
        t=fit_temperature(cal.loc[known,list(BIN_COLUMNS)].to_numpy(),cal.loc[known,'label_bin'],cal.loc[known,'date'],cal.loc[known,'outcome_end_ordinal'],int(fold['calibration_start'][:4]),fold['test_start'])
        cc=prediction_frame(meta['calibration'].to_dict('records'),temperature_scale(cal[list(BIN_COLUMNS)].to_numpy(),t['temperature']))
        threshold=threshold_f2(cc.loc[known,'p_loss_5pct'],cc.loc[known,'label_bin']>=2)
        raw=prediction_frame(meta['test'].to_dict('records'),model.predict_proba(matrices['test'][column]))
        test=prediction_frame(meta['test'].to_dict('records'),temperature_scale(raw[list(BIN_COLUMNS)].to_numpy(),t['temperature']))
        cal.to_csv(out/(name+'_calibration_raw_predictions.csv.gz'),index=False,compression='gzip')
        raw.to_csv(out/(name+'_raw_test_predictions.csv.gz'),index=False,compression='gzip')
        test.to_csv(out/(name+'_test_predictions.csv.gz'),index=False,compression='gzip')
        report={'complete':True,'model':name,'fold':fold['name'],'seed':42,'selected_settings':settings,'trials':trials,'temperature':t,'test_metrics':score(test,threshold),
            'same_information_full_flattened_history':name=='lightgbm','feature_count':matrices['train'][column].shape[1],
            'logit_summary_standardization_fit_train_only':name=='logit','raw_test_metrics':score(raw),'data_identity':data.identity,
            'scope':'candidate_100_stock_seed42_reference_baseline_not_five_seed_matrix','test_used_for_selection':False}
        import joblib;joblib.dump(model,out/(name+'_model.joblib'))
        report['artifact_sha256']={name+suffix:sha256(out/(name+suffix)) for suffix in ('_model.joblib','_test_predictions.csv.gz','_raw_test_predictions.csv.gz','_calibration_raw_predictions.csv.gz')}
        atomic_json(reportpath,report);reports.append(report)
        print(json.dumps({'stage':'baseline_complete','fold':fold['name'],'model':name,'AP_loss_5pct':report['test_metrics']['AP_loss_5pct']}),flush=True)
    return reports


def run(workspace,relations,output,folds,seeds,run_baselines=True):
    profiles=['stage12_candidate_price','stage12_candidate_graph']+(['stage12_candidate_baselines'] if run_baselines else [])
    for profile in profiles:
        require_model_execution('training',profile=profile);require_model_execution('inference',profile=profile)
    if not folds or len(set(folds))!=len(folds) or not seeds or len(set(seeds))!=len(seeds):raise ValueError('Empty or duplicate folds/seeds')
    torch.set_num_threads(CONFIG['CPU_threads']);out=Path(output)
    identity={'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('run_stage12_experiments.py','stage12_model_data.py','prepare_stage12_graphs.py','research_model.py','probability_calibration.py','model_execution_policy.py','frozen_event_cache_io.py','run_candidate_cpu_baselines.py','validation_io.py','build_candidate_fold_cache.py')},
        'policy_sha256':sha256(Path(__file__).resolve().parents[1]/'config/model_execution_policy.json'),
        'cache_manifest_sha256':{fold:sha256(Path(workspace)/'清洗数据'/f'actual-loss-fold-{fold}-v1/manifest.json') for fold in folds},
        'relations_sha256':sha256(Path(relations)/'manifest.json'),'seeds':list(seeds),'folds':list(folds),'run_baselines':run_baselines,'config':CONFIG}
    if not out.exists():new_private_directory(out)
    statefile=out/'checkpoint.json'
    if statefile.exists():
        state=json.loads(statefile.read_text())
        if state['identity']!=identity:raise ValueError('Resume identity changed')
    else:state={'complete':False,'identity':identity,'completed_folds':{},'active':None,'started_at_unix':time.time()};atomic_json(statefile,state)
    for fold in folds:
        if fold in state['completed_folds']:
            verify_artifacts(out/fold,state['completed_folds'][fold]['artifact_sha256']);continue
        data=Stage12Dataset(Path(workspace)/'清洗数据'/f'actual-loss-fold-{fold}-v1',relations);foldout=out/fold;foldout.mkdir(exist_ok=True)
        state['active']={'fold':fold,'phase':'train'};atomic_json(statefile,state)
        histories={}
        for variant in VARIANTS:
            for seed in seeds:
                root=foldout/variant/f'seed_{seed}';root.parent.mkdir(exist_ok=True)
                histories[(variant,seed)]=train(data,variant,seed,root,{**identity,**data.identity,'variant':variant,'seed':seed})
        epoch_choice={}
        for variant in VARIANTS:
            means={e:float(np.mean([histories[(variant,s)][e-1]['selection_AP_loss_5pct'] for s in seeds])) for e in (1,2)}
            selected=max(means,key=lambda e:(means[e],-e));epoch_choice[variant]={'epoch':selected,'seed_mean_selection_AP_by_epoch':means}
        atomic_json(foldout/'selection.json',epoch_choice)
        reports=[]
        for variant in VARIANTS:
            for seed in seeds:
                root=foldout/variant/f'seed_{seed}'
                report_identity={**identity,**data.identity,'variant':variant,'seed':seed}
                if (root/'report.json').exists():
                    report=json.loads((root/'report.json').read_text());verify_report(root,report,report_identity,epoch_choice[variant]['epoch']);reports.append(report);continue
                model=CandidatePriceRelationModel(variant!='price_only',CONFIG['graph_modality_dropout'])
                reports.append(finalize(data,model,root,variant,seed,epoch_choice[variant]['epoch'],report_identity))
        baselineout=foldout/'baselines';baselineout.mkdir(exist_ok=True)
        baseline_complete=(baselineout/'completed.json').exists() and json.loads((baselineout/'completed.json').read_text())['complete']
        if baseline_complete:verify_artifacts(baselineout,json.loads((baselineout/'completed.json').read_text())['artifact_sha256'])
        if run_baselines and not baseline_complete:
            rr=baselines(data,baselineout);atomic_json(baselineout/'completed.json',{'reports':rr,'complete':len(rr)==2,'artifact_sha256':artifact_hashes(baselineout)})
            if len(rr)!=2:raise ValueError('Baseline fit incomplete; preserve failure and do not mark fold completed')
        state['completed_folds'][fold]={'reports':len(reports),'selection_sha256':sha256(foldout/'selection.json'),'artifact_sha256':artifact_hashes(foldout)};state['active']=None;atomic_json(statefile,state)
    state.update(complete=True,active=None,elapsed_seconds=time.time()-state['started_at_unix']);atomic_json(statefile,state)
    print(json.dumps({'stage':'all_complete','folds':list(state['completed_folds']),'neural_runs':len(folds)*len(seeds)*2,'elapsed_seconds':state['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--relations',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--folds',nargs='+',default=['2021','2022','2023','2024-partial']);p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--no-baselines',action='store_true')
    a=p.parse_args();run(a.workspace,a.relations,a.output_dir,a.folds,a.seeds,not a.no_baselines)
