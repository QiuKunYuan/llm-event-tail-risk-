"""Independent numerical/member audit and paired date bootstrap of saved stage12 results.

Never loads model weights or runs inference. All inputs/outputs stay private; only
aggregate summaries are suitable for a presentation. No test-based tuning here.
"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, precision_recall_curve

BINS=[f'prob_bin_{i}' for i in range(4)]
KEYS=['date','stock_code']
META=KEYS+['label_bin','outcome_end_ordinal','observed_outcome_end_ordinal','source_view_row','prediction_member']
ROLES=('train','selection','calibration','test')
DTYPE=np.dtype([('stock','<i4'),('day','<i4'),('label','i1'),('split','u1'),('source_row','<i8'),('outcome_end','<i4'),('observed_end','<i4')])


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,doc):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def read_json(path):return json.loads(Path(path).read_text())


def check_hashes(root,hashes):
    if not hashes:raise ValueError('Missing saved artifact identity')
    for name,expected in hashes.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or digest(root/rel)!=expected:raise ValueError('Artifact checksum mismatch: '+str(root/rel))


def read_frame(path):
    f=pd.read_csv(path,dtype={'stock_code':str,'date':str})
    if f.empty or f[KEYS].isna().any().any() or f.duplicated(KEYS).any():raise ValueError('Invalid prediction membership')
    if not f.label_bin.isin([-1,0,1,2,3]).all() or not (f.prediction_member==1).all():raise ValueError('Invalid labels/member flag')
    p=f[BINS].to_numpy(float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,rtol=0,atol=1e-6):raise ValueError('Invalid four-bin probabilities')
    for name,values in [('p_loss',1-p[:,0]),('p_loss_5pct',p[:,2:].sum(1)),('p_loss_10pct',p[:,3])]:
        if not np.allclose(f[name],values,rtol=0,atol=1e-7):raise ValueError('Cumulative probability mismatch')
    if not ((f.p_loss+1e-6>=f.p_loss_5pct)&(f.p_loss_5pct+1e-6>=f.p_loss_10pct)).all():raise ValueError('Non-nested risk probabilities')
    return f.sort_values(KEYS).reset_index(drop=True)


def source_members(cache,cohort):
    manifest=read_json(cache/'manifest.json');members=np.load(cache/'members.npy',mmap_mode='r',allow_pickle=False)
    if members.dtype!=DTYPE or digest(cache/'members.npy')!=manifest['files_sha256']['members.npy']:raise ValueError('Original membership cache changed')
    codes=np.asarray(manifest['stock_codes']);dates=np.asarray(manifest['dates']);chosen=np.isin(codes,cohort);parts=[]
    for start in range(0,len(members),200000):
        b=members[start:start+200000];parts.append(b[chosen[b['stock']]].copy())
    rows=np.concatenate(parts);result={}
    for role,name in enumerate(ROLES):
        b=rows[rows['split']==role]
        frame=pd.DataFrame({'date':dates[b['day']],'stock_code':codes[b['stock']],'label_bin':b['label'].astype(int),
            'outcome_end_ordinal':b['outcome_end'],'observed_outcome_end_ordinal':b['observed_end'],'source_view_row':b['source_row'],'prediction_member':1})
        result[name]=frame.sort_values(KEYS).reset_index(drop=True)
        if frame.duplicated(KEYS).any():raise ValueError('Duplicate source membership')
    # Audit role boundaries independently, including unknown labels' expected horizon.
    fold=manifest['fold'];start=date.fromisoformat(fold['selection_start']).toordinal();cal=date.fromisoformat(fold['calibration_start']).toordinal();test=date.fromisoformat(fold['test_start']).toordinal()
    for role,cutoff in [('train',start),('selection',cal),('calibration',test)]:
        f=result[role]
        if (f.outcome_end_ordinal>=cutoff).any():raise ValueError('Original outcome_end purge failure')
    return result,manifest


def check_members(frame,expected):
    if len(frame)!=len(expected):raise ValueError('Prediction population count changed')
    for col in META:
        if not np.array_equal(frame[col].to_numpy(),expected[col].to_numpy()):raise ValueError('Prediction membership differs from original cache: '+col)


def scale(p,temperature):
    with np.errstate(divide='ignore'):z=np.log(p)/temperature
    z-=z.max(1,keepdims=True);q=np.exp(z);return q/q.sum(1,keepdims=True)


def calibration_threshold(probability,labels):
    if not labels.sum():return None
    precision,recall,thresholds=precision_recall_curve(labels,probability)
    f2=5*precision[:-1]*recall[:-1]/np.maximum(4*precision[:-1]+recall[:-1],np.finfo(float).tiny)
    candidates=list(zip(f2.tolist(),thresholds.tolist()))
    candidates.append((float(5*labels.sum()/(4*labels.sum()+len(labels))),0.))
    return float(max(candidates)[1])


def verify_calibration(raw,cal,scaled,report,fold):
    t=report['temperature']['temperature'];known=cal.label_bin>=0;p=cal.loc[known,BINS].to_numpy();y=cal.loc[known,'label_bin'].to_numpy(int)
    if not np.isfinite(t) or t<=0:raise ValueError('Invalid temperature')
    starts=pd.to_datetime(cal.date);end=cal.outcome_end_ordinal.to_numpy();test=date.fromisoformat(fold['test_start']).toordinal()
    if not ((starts.dt.year==int(fold['calibration_start'][:4]))&(starts.dt.month>=9)).all() or (end[known]>=test).any():raise ValueError('Calibration date/purge failure')
    def nll(logt):
        q=scale(p,np.exp(logt));return float(-np.log(np.maximum(q[np.arange(len(y)),y],np.finfo(float).tiny)).mean())
    fitted=minimize_scalar(nll,bounds=(-6.,6.),method='bounded')
    if not fitted.success or not np.isclose(np.exp(fitted.x),t,rtol=1e-5,atol=1e-6):raise ValueError('Temperature independent recomputation differs')
    if not np.allclose(scaled[BINS],scale(raw[BINS].to_numpy(),t),rtol=0,atol=1e-7):raise ValueError('Saved calibrated predictions differ')
    q=scale(cal[BINS].to_numpy(),t);threshold=calibration_threshold(q[known,2:].sum(1),y>=2)
    saved=report['test_metrics']['threshold_from_calibration']
    if (threshold is None)!=(saved is None) or threshold is not None and not np.isclose(threshold,saved,rtol=0,atol=1e-10):raise ValueError('Calibration-only F2 threshold differs')
    return threshold


def binary_metrics(frame,column,cut,threshold=None):
    allp=frame[column].to_numpy();known=frame.label_bin.to_numpy()>=0;y=frame.loc[known,'label_bin'].to_numpy()>=cut;p=allp[known]
    positives=int(y.sum());n=len(frame);k=int(known.sum());tiny=np.finfo(float).eps
    ece=0.
    for i in range(10):
        b=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if b.any():ece+=b.mean()*abs(p[b].mean()-y[b].mean())
    tp=fp=fn=None;precision=recall=fnr=None;unknown_alerts=None
    if threshold is not None:
        alert=p>=threshold;tp=int((alert&y).sum());fp=int((alert&~y).sum());fn=int((~alert&y).sum())
        precision=tp/(tp+fp) if tp+fp else None;recall=tp/positives if positives else None;fnr=fn/positives if positives else None
        unknown_alerts=int(((allp>=threshold)&~known).sum())
    daily_precision=[];daily_recall=[];selected_total=selected_unknown=selected_positive=0
    for _,g in frame.groupby('date',sort=True):
        top=g.sort_values([column,'stock_code'],ascending=[False,True]).iloc[:max(1,int(np.ceil(len(g)*.1)))]
        tk=top.label_bin>=0;v=int((top.loc[tk,'label_bin']>=cut).sum());o=int(tk.sum());b=int((g.loc[g.label_bin>=0,'label_bin']>=cut).sum())
        if o:daily_precision.append(v/o)
        if b:daily_recall.append(v/b)
        selected_total+=len(top);selected_unknown+=len(top)-o;selected_positive+=v
    return {'AP':float(average_precision_score(y,p)) if positives else None,'Brier':float(np.mean((p-y)**2)),
        'binary_NLL':float(-np.mean(y*np.log(np.clip(p,tiny,1))+(1-y)*np.log(np.clip(1-p,tiny,1)))),
        'ECE_10_bins':float(ece),'prediction_members':n,'known_outcomes':k,'unknown_outcomes':n-k,'known_positives':positives,
        'known_prevalence':positives/k,'expected_member_fraction':float(allp.mean()),'realized_member_fraction_bounds':[positives/n,(positives+n-k)/n],
        'threshold':threshold,'precision':precision,'recall':recall,'FNR':fnr,'false_positive_count':fp,'unknown_alert_count':unknown_alerts,
        'daily_Top10_precision':float(np.mean(daily_precision)) if daily_precision else None,'daily_Top10_recall':float(np.mean(daily_recall)) if daily_recall else None,
        'Top10_selected_from_all_prediction_members':selected_total,'Top10_selected_unknown':selected_unknown,
        'Top10_pooled_precision_bounds':[selected_positive/selected_total,(selected_positive+selected_unknown)/selected_total]}


def metrics(frame,threshold=None):
    known=frame.label_bin>=0;y=frame.loc[known,'label_bin'].to_numpy(int);p=frame.loc[known,BINS].to_numpy()
    risks={name:binary_metrics(frame,name,cut,threshold if cut==2 else None) for name,cut in [('p_loss',1),('p_loss_5pct',2),('p_loss_10pct',3)]}
    out={'four_bin_NLL':float(-np.log(np.maximum(p[np.arange(len(y)),y],np.finfo(float).tiny)).mean()),
         'four_bin_Brier':float(np.mean(((p-np.eye(4)[y])**2).sum(1))),'risks':risks}
    if 'candidate_graph_available' in frame:
        a=frame.candidate_graph_available.to_numpy();w=frame.raw_candidate_graph_weight.to_numpy()
        if not np.isin(a,[0.,1.]).all() or not np.isfinite(w).all() or (w<0).any() or (w>a+1e-6).any():raise ValueError('Invalid saved raw graph availability/weight')
        out.update(candidate_graph_available_fraction=float(a.mean()),raw_mean_graph_weight=float(w.mean()))
    return out


def check_report_metrics(independent,saved):
    risk=independent['risks']['p_loss_5pct'];mapping={'AP_loss_5pct':risk['AP'],'NLL':independent['four_bin_NLL'],'Brier_four_bin':independent['four_bin_Brier'],
        'Brier_loss_5pct':risk['Brier'],'ECE_loss_5pct_10_bins':risk['ECE_10_bins'],'known_loss_5pct_prevalence':risk['known_prevalence'],
        'prediction_members':risk['prediction_members'],'known_outcomes':risk['known_outcomes'],'unknown_outcomes':risk['unknown_outcomes']}
    if risk['threshold'] is not None:mapping.update({key:risk[key] for key in ['precision','recall','FNR','false_positive_count']})
    for name,value in mapping.items():
        if value is None:
            if saved.get(name) is not None:raise ValueError('Undefined reported metric differs')
        elif not np.isclose(value,saved[name],rtol=1e-9,atol=1e-10):raise ValueError('Independent metric differs: '+name)


def weighted_ap_replicates(labels,scores,day_index,date_counts,batch_size=16):
    """Exact weighted AP, sort once; date multiplicity equals repeated whole dates."""
    y=np.asarray(labels,int);p=np.asarray(scores,float);di=np.asarray(day_index,int)
    order=np.argsort(-p,kind='stable');s=p[order];yy=y[order];dd=di[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1];result=[]
    for first in range(0,len(date_counts),batch_size):
        w=date_counts[first:first+batch_size,dd].astype(float)
        tp=np.cumsum(w*yy,axis=1)[:,ends];total=np.cumsum(w,axis=1)[:,ends]
        positive=tp[:,-1];increment=np.diff(np.pad(tp,((0,0),(1,0))),axis=1)
        precision=np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
        ap=np.divide((precision*increment).sum(1),positive,out=np.full(len(w),np.nan),where=positive>0);result.extend(ap.tolist())
    return np.asarray(result)


def date_resample_counts(number,block,repeats,rng):
    length=min(block,number);counts=np.zeros((repeats,number),dtype='int32')
    for r in range(repeats):
        starts=rng.integers(0,number-length+1,size=int(np.ceil(number/length)))
        sampled=np.concatenate([np.arange(s,s+length) for s in starts])[:number];counts[r]=np.bincount(sampled,minlength=number)
    return counts


def paired_bootstrap(groups,seeds,repeats=1000,blocks=(20,5,60)):
    results=[]
    for block in blocks:
        rng=np.random.default_rng(42);perfold=[]
        for fold,frames in groups.items():
            first=frames[('price_only',seeds[0])];days=sorted(first.date.unique());inverse={d:i for i,d in enumerate(days)}
            known=first.label_bin>=0;y=first.loc[known,'label_bin'].to_numpy()>=2;di=first.loc[known,'date'].map(inverse).to_numpy(int)
            counts=date_resample_counts(len(days),block,repeats,rng);aps={}
            for key,f in frames.items():
                if not f[META].equals(first[META]):raise ValueError('Unpaired bootstrap population')
                aps[key]=weighted_ap_replicates(y,f.loc[known,'p_loss_5pct'].to_numpy(),di,counts)
            price=np.mean([aps[('price_only',s)] for s in seeds],axis=0);graph=np.mean([aps[('price_graph_no_event',s)] for s in seeds],axis=0)
            differences={'graph_minus_price':graph-price}
            if ('lightgbm',42) in aps:
                differences.update(price_minus_lightgbm=price-aps[('lightgbm',42)],graph_minus_lightgbm=graph-aps[('lightgbm',42)])
            perfold.append(differences)
        comparisons={}
        for name in perfold[0]:
            delta=np.mean([f[name] for f in perfold],axis=0);valid=np.isfinite(delta)
            comparisons[name]={'delta_AP_CI95':np.quantile(delta[valid],[.025,.975]).tolist(),'valid_repeats':int(valid.sum())}
        results.append({'method':'paired_whole_cohort_date_overlapping_moving_block_bootstrap','block_sessions':block,'requested_repeats':repeats,
            'seed':42,'statistic':'equal_fold_mean_of_seed_metric_means_not_probability_ensemble','comparisons':comparisons})
        print(json.dumps({'stage':'bootstrap_complete','block_sessions':block,'comparisons':comparisons}),flush=True)
    return results


def flat_metrics(value):
    out={'NLL':value['four_bin_NLL'],'Brier_four_bin':value['four_bin_Brier']}
    for risk,suffix in [('p_loss','loss'),('p_loss_5pct','loss_5pct'),('p_loss_10pct','loss_10pct')]:
        for key in ('AP','Brier','ECE_10_bins','precision','recall','FNR','daily_Top10_precision','daily_Top10_recall','expected_member_fraction'):
            out[key+'_'+suffix]=value['risks'][risk][key]
    for key in ('candidate_graph_available_fraction','raw_mean_graph_weight'):
        if key in value:out[key]=value[key]
    return out


def evaluate(workspace,experiments,output,repeats=1000,allow_partial=False):
    start=time.time();workspace=Path(workspace);experiments=Path(experiments);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite an evaluation attempt')
    out.mkdir(mode=0o700,parents=True);cp=read_json(experiments/'checkpoint.json');identity=cp['identity'];groups={};runs=[];coverage=[]
    folds=identity['folds'];seeds=identity['seeds'];completed=list(cp['completed_folds'])
    if not allow_partial and (not cp['complete'] or completed!=folds):raise ValueError('Training matrix not complete')
    if not completed:raise ValueError('No completed folds to evaluate')
    relation=experiments.parent/'relations-v1/manifest.json';graph=read_json(relation)
    if digest(relation)!=identity['relations_sha256'] or graph['accepted_edges'] or graph['formal_graph_available']:raise ValueError('Relation scope/input changed')
    scripts=workspace/'llm-event-tail-risk-/project/scripts'
    check_hashes(scripts,identity['code_sha256'])
    if digest(scripts.parent/'config/model_execution_policy.json')!=identity['policy_sha256']:raise ValueError('Execution policy identity changed')
    for fold in completed:
        root=experiments/fold;check_hashes(root,cp['completed_folds'][fold]['artifact_sha256']);cache=workspace/'清洗数据'/f'actual-loss-fold-{fold}-v1'
        if digest(cache/'manifest.json')!=identity['cache_manifest_sha256'][fold]:raise ValueError('Fold input identity changed')
        expected,manifest=source_members(cache,graph['cohort_codes']);choice=read_json(root/'selection.json');groups[fold]={}
        for role,f in expected.items():coverage.append({'fold':fold,'role':role,'market_days':f.date.nunique(),'prediction_members':len(f),'known_outcomes':int((f.label_bin>=0).sum()),'unknown_outcomes':int((f.label_bin<0).sum())})
        for variant in ('price_only','price_graph_no_event'):
            epoch_aps={1:[],2:[]}
            for seed in seeds:
                rr=root/variant/f'seed_{seed}';history=read_json(rr/'history.json')
                if len(history)!=2 or not all(h['optimizer_steps_cumulative']>0 for h in history):raise ValueError('Incomplete real optimizer history')
                for epoch in (1,2):
                    selection=read_frame(rr/f'selection_epoch_{epoch}.csv.gz');check_members(selection,expected['selection']);k=selection.label_bin>=0
                    ap=float(average_precision_score(selection.loc[k,'label_bin']>=2,selection.loc[k,'p_loss_5pct']))
                    if not np.isclose(ap,history[epoch-1]['selection_AP_loss_5pct'],rtol=0,atol=1e-10):raise ValueError('Selection AP differs')
                    epoch_aps[epoch].append(ap)
                report=read_json(rr/'report.json');raw=read_frame(rr/'raw_test_predictions.csv.gz');test=read_frame(rr/'test_predictions.csv.gz');cal=read_frame(rr/'calibration_raw_predictions.csv.gz')
                for f,role in [(raw,'test'),(test,'test'),(cal,'calibration')]:check_members(f,expected[role])
                if report['formal_graph_accepted'] or report['Qwen_or_earnings_used'] or report['GPU_used'] or report['selection_or_calibration_used_test']:raise ValueError('Invalid reported execution scope')
                threshold=verify_calibration(raw,cal,test,report,manifest['fold']);value=metrics(test,threshold);rawvalue=metrics(raw)
                check_report_metrics(value,report['test_metrics']);check_report_metrics(rawvalue,report['raw_test_metrics'])
                if variant=='price_only' and (test.raw_candidate_graph_weight!=0).any():raise ValueError('Price-only relation leakage')
                runs.append({'fold':fold,'model':variant,'seed':seed,'selected_epoch':report['selected_epoch_by_seed_mean_selection_AP'],'temperature':report['temperature']['temperature'],
                    'threshold_from_calibration':threshold,'metrics':value,'raw_metrics':rawvalue,'optimizer_steps':history[-1]['optimizer_steps_cumulative'],'report_sha256':digest(rr/'report.json')})
                groups[fold][(variant,seed)]=test
            means={e:float(np.mean(values)) for e,values in epoch_aps.items()};chosen=max(means,key=lambda e:(means[e],-e))
            if chosen!=choice[variant]['epoch'] or any(not np.isclose(v,choice[variant]['seed_mean_selection_AP_by_epoch'][str(e)],rtol=0,atol=1e-10) for e,v in means.items()):raise ValueError('Seed-mean selection choice differs')
            if any(r['selected_epoch']!=chosen for r in runs if r['fold']==fold and r['model']==variant):raise ValueError('Individual seed epoch tuning')
        if identity['run_baselines']:
            for name in ('logit','lightgbm'):
                rr=root/'baselines';report=read_json(rr/(name+'_report.json'));check_hashes(rr,report['artifact_sha256'])
                raw=read_frame(rr/(name+'_raw_test_predictions.csv.gz'));test=read_frame(rr/(name+'_test_predictions.csv.gz'));cal=read_frame(rr/(name+'_calibration_raw_predictions.csv.gz'))
                for f,role in [(raw,'test'),(test,'test'),(cal,'calibration')]:check_members(f,expected[role])
                eligible=[r for r in report['trials'] if r['optimizer_converged']];best=max(eligible,key=lambda r:r['selection_AP_loss_5pct'])
                if best['settings']!=report['selected_settings'] or report['test_used_for_selection']:raise ValueError('Baseline selection failure')
                threshold=verify_calibration(raw,cal,test,report,manifest['fold']);value=metrics(test,threshold);check_report_metrics(value,report['test_metrics'])
                runs.append({'fold':fold,'model':name,'seed':42,'temperature':report['temperature']['temperature'],'threshold_from_calibration':threshold,'metrics':value,
                    'raw_metrics':metrics(raw),'report_sha256':digest(rr/(name+'_report.json')),'feature_count':report['feature_count']});groups[fold][(name,42)]=test
        print(json.dumps({'stage':'fold_independently_verified','fold':fold,'runs':sum(r['fold']==fold for r in runs)}),flush=True)
    rows=[{'fold':r['fold'],'model':r['model'],'seed':r['seed'],'temperature':r['temperature'],**flat_metrics(r['metrics'])} for r in runs]
    table=pd.DataFrame(rows);table.to_csv(out/'per_seed_metrics.csv',index=False);pd.DataFrame(coverage).to_csv(out/'split_coverage.csv',index=False)
    summary=[]
    for name,g in table.groupby('model',sort=False):
        foldmeans=g.groupby('fold').mean(numeric_only=True);entry={'model':name,'folds':len(foldmeans),'seeds_per_fold':int(g.groupby('fold').size().iloc[0])}
        for col in table.select_dtypes(include='number').columns:
            if col=='seed':continue
            v=foldmeans[col].dropna();entry[col]=float(v.mean()) if len(v) else None
        summary.append(entry)
    pd.DataFrame(summary).to_csv(out/'equal_fold_metrics.csv',index=False)
    seedfold=table.groupby(['model','seed']).mean(numeric_only=True).reset_index();seedfold.to_csv(out/'equal_fold_by_seed.csv',index=False)
    bootstrap=paired_bootstrap(groups,seeds,repeats)
    result={'complete':True,'full_planned_matrix_verified':completed==folds and cp['complete'],'scope':'real_candidate_fixed100_not_full_market_not_formal_graph_no_earnings_or_Qwen',
        'folds':completed,'seeds':seeds,'neural_runs_verified':sum(r['model'] in ('price_only','price_graph_no_event') for r in runs),'baseline_runs_verified':sum(r['model'] in ('logit','lightgbm') for r in runs),
        'source_memberships_probabilities_calibration_thresholds_metrics_artifact_hashes_verified':True,'run_identity':identity,'runs':runs,'equal_fold_summary':summary,
        'bootstrap':bootstrap,'bootstrap_is_development_not_formal_full_market_inference':True,'formal_graph_accepted':False,'Qwen_or_earnings_used':False,
        'raw_reliability_bound_does_not_apply_after_temperature':True,'test_used_to_tune':False,'evaluator_code_sha256':digest(__file__),'elapsed_seconds':time.time()-start}
    save(out/'independent_evaluation.json',result);save(out/'receipt.json',{'complete':True,'files_sha256':{p.name:digest(p) for p in out.iterdir() if p.is_file()},'evaluator_sha256':digest(__file__)})
    print(json.dumps({'stage':'independent_evaluation_complete','neural_runs':result['neural_runs_verified'],'baseline_runs':result['baseline_runs_verified'],'elapsed_seconds':result['elapsed_seconds']}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--experiments',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=1000);parser.add_argument('--allow-partial',action='store_true');a=parser.parse_args()
    evaluate(a.workspace,a.experiments,a.output_dir,a.repeats,a.allow_partial)
