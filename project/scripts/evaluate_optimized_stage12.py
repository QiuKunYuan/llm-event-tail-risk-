"""Independent final500 saved-result verification; never trains or infers a model."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_stage12_results import digest,save,check_hashes,read_frame,source_members,check_members,verify_calibration,metrics,check_report_metrics,flat_metrics,weighted_ap_replicates,date_resample_counts


def bootstrap(groups,seeds,repeats,scope):
    outputs=[]
    comparisons={'graph_minus_matched_TCN':('graph','price_tcn_control'),'graph_minus_best_GRU':('graph','price'),
        'price_minus_logit70':('price','logit_summary70'),'graph_minus_logit70':('graph','logit_summary70'),
        'graph_minus_tree205':('graph','lightgbm_summary205')}
    for block in (20,5,60):
        rng=np.random.default_rng(42);fold_results=[]
        for fold,frames in groups.items():
            first=frames[('price',seeds[0])];days=sorted(first.date.unique());mapping={d:i for i,d in enumerate(days)};known=first.label_bin>=0
            y=first.loc[known,'label_bin'].to_numpy()>=2;index=first.loc[known,'date'].map(mapping).to_numpy(int);counts=date_resample_counts(len(days),block,repeats,rng)
            aps={}
            for key,f in frames.items():
                if not f[['date','stock_code','label_bin']].equals(first[['date','stock_code','label_bin']]):raise ValueError('Unpaired prediction population')
                aps[key]=weighted_ap_replicates(y,f.loc[known,'p_loss_5pct'].to_numpy(),index,counts)
            means={name:np.mean([v for (model,seed),v in aps.items() if model==name],axis=0) for name in {k[0] for k in aps}}
            fold_results.append({name:means[a]-means[b] for name,(a,b) in comparisons.items()})
        result={}
        for name in comparisons:
            delta=np.mean([f[name] for f in fold_results],axis=0);valid=np.isfinite(delta)
            if not valid.any():raise ValueError('No valid date bootstrap replicates')
            result[name]={'CI95_delta_AP':np.quantile(delta[valid],[.025,.975]).tolist(),'valid_repeats':int(valid.sum())}
        outputs.append({'scope':scope,'block_sessions':block,'repeats':repeats,'seed':42,'method':'paired_whole_cohort_date_overlapping_moving_blocks_equal_fold_seed_metrics','comparisons':result})
        print(json.dumps({'stage':'optimized_bootstrap','scope':scope,'block':block,'comparisons':result}),flush=True)
    return outputs


def evaluate(inputs,experiments,output,repeats=1000):
    start=time.time();inputs=Path(inputs);experiments=Path(experiments);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite an independent verification attempt')
    cp=json.loads((experiments/'checkpoint.json').read_text());identity=cp['identity']
    if not cp['complete'] or len(cp['completed_folds'])!=4:raise ValueError('All final training/report folds required')
    lock=json.loads((experiments/'all_training_locked_before_test.json').read_text())
    if lock['test_used'] or lock['identity']!=identity or len(lock['training_folds'])!=4:raise ValueError('Global training-before-test lock missing')
    out.mkdir(mode=0o700,parents=True);records=[];groups={};scoped_groups={};models=None;seeds=[42,2024,7,123,3407]
    for fold,fold_info in cp['completed_folds'].items():
        root=experiments/fold;check_hashes(root,fold_info['files_sha256']);m=json.loads((inputs/fold/'manifest.json').read_text())
        if digest(inputs/fold/'manifest.json')!=identity['inputs'][fold]:raise ValueError('Prepared input identity changed')
        expected,_=source_members(Path(m['source_cache']),m['codes']);reports=json.loads((root/'reports.json').read_text());groups[fold]={}
        y=np.asarray([r['label_bin'] for r in json.loads((inputs/fold/'selection/metadata.json').read_text())]);known=y>=0
        choices=json.loads((root/'epoch_and_baseline_lock.json').read_text())['choices'];models=list(choices)
        for name in models:
            report=json.loads((root/name/'group_report.json').read_text());history=report['seed_history'];epochs=report['epochs_completed'];means=[]
            if report['calibration_or_test_used_to_select'] or report['formal_graph_accepted']:raise ValueError('Invalid group selection scope')
            for epoch in range(1,epochs+1):
                scores=[]
                for seed in seeds:
                    h=history[str(seed)][epoch-1];path=root/name/f'selection_epoch_{epoch}_seed_{seed}.npz'
                    if digest(path)!=h['selection_sha256'] or digest(root/name/f'epoch_{epoch}_seed_{seed}.pt')!=h['weights_sha256']:raise ValueError('Epoch artifact changed')
                    with np.load(path,allow_pickle=False) as z:p=z['probability'].copy()
                    if p.shape!=(len(y),4) or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.allclose(p.sum(1),1,atol=1e-6):raise ValueError('Invalid group validation probabilities')
                    value=float(average_precision_score(y[known]>=2,p[known,2:].sum(1)))
                    if not np.isclose(value,h['selection_AP_loss_5pct'],atol=1e-10,rtol=0):raise ValueError('Seed validation AP differs')
                    scores.append(value)
                means.append(float(np.mean(scores)))
            chosen=max(range(epochs),key=lambda i:(means[i],-i))+1
            if chosen!=report['selected_epoch'] or chosen!=choices[name]['epoch']:raise ValueError('Group epoch not five-seed validation maximum')
        original=set(json.loads((Path(m['relations'])/'manifest.json').read_text()).get('original100',m['codes'][:100]))
        for report in reports:
            name=report['model'];seed=report['seed'];rr=root/name/f'seed_{seed}' if name in models else root/'baselines'/name
            check_hashes(rr,report['files_sha256']);raw=read_frame(rr/'raw_test_predictions.csv.gz');test=read_frame(rr/'test_predictions.csv.gz');cal=read_frame(rr/'calibration_raw_predictions.csv.gz')
            for f,role in [(raw,'test'),(test,'test'),(cal,'calibration')]:check_members(f,expected[role])
            if report['test_used_to_select'] or report['formal_graph_accepted'] or report['GPU_used'] or report['Qwen_used']:raise ValueError('Invalid report scope')
            threshold=verify_calibration(raw,cal,test,report,m['fold']);value=metrics(test,threshold);check_report_metrics(value,report['test_metrics'])
            check_report_metrics(metrics(raw),report['raw_test_metrics']);groups[fold][(name,seed)]=test
            selector=test.stock_code.isin(original)
            for scope,frame,field in [('all500',test,'test_metrics'),('original100',test.loc[selector],'original100_test_metrics'),('additional400',test.loc[~selector],'additional_stock_test_metrics')]:
                f=frame.reset_index(drop=True);v=metrics(f,threshold);check_report_metrics(v,report[field])
                records.append({'fold':fold,'model':name,'seed':seed,'scope':scope,**flat_metrics(v),'prediction_members':len(f),'unknown':int((f.label_bin<0).sum()),'temperature':report['temperature']['temperature']})
                scoped_groups.setdefault(scope,{}).setdefault(fold,{})[(name,seed)]=f
        print(json.dumps({'stage':'optimized_final_fold_verified','fold':fold,'reports':len(reports)}),flush=True)
    table=pd.DataFrame(records);table.to_csv(out/'per_seed_metrics.csv',index=False)
    summary=table.groupby(['model','scope','fold']).mean(numeric_only=True).groupby(['model','scope']).mean(numeric_only=True).reset_index();summary.to_csv(out/'equal_fold_metrics.csv',index=False)
    CI=[]
    for scope in ('all500','additional400'):CI.extend(bootstrap(scoped_groups[scope],seeds,repeats,scope))
    result={'complete':True,'neural_runs_verified':len(models)*len(seeds)*4,'baseline_models_verified':12,'summary':summary.where(pd.notna(summary),None).to_dict('records'),
        'bootstrap':CI,'global_selection_epochs_members_probabilities_calibration_metrics_SHA_verified':True,'historical_not_prospective_confirmation':True,
        'test_used_to_select':False,'formal_graph_accepted':False,'no_model_training_or_inference_performed':True,'identity':identity,'evaluator_sha256':digest(__file__),'elapsed_seconds':time.time()-start}
    # pandas float NaNs become explicit JSON nulls, never nonstandard NaN.
    def clean(v):
        if isinstance(v,float) and not np.isfinite(v):return None
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list):return [clean(x) for x in v]
        return v
    save(out/'independent_evaluation.json',clean(result));save(out/'receipt.json',{'complete':True,'files_sha256':{p.name:digest(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps({'stage':'optimized_independent_evaluation_complete','neural_runs':result['neural_runs_verified'],'baseline_models':12}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--repeats',type=int,default=1000)
    a=p.parse_args();evaluate(a.inputs,a.experiments,a.output_dir,a.repeats)
