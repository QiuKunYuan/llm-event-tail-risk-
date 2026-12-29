"""Independent saved-result verification, never imports a model or optimizer."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from evaluate_stage12_results import digest,save,check_hashes,read_frame,source_members,check_members,verify_calibration,metrics,check_report_metrics,flat_metrics,weighted_ap_replicates,date_resample_counts


def valid_probability(p,count):
    if p.shape!=(count,4) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-6):raise ValueError('Invalid saved validation probabilities')


def verify_inputs(root):
    m=json.loads((root/'manifest.json').read_text());old=Path(m['old_inputs']);om=json.loads((old/'manifest.json').read_text());source=Path(m['source_cache']);sm=json.loads((source/'manifest.json').read_text())
    if digest(old/'manifest.json')!=m['old_manifest_sha256'] or digest(source/'manifest.json')!=m['source_manifest_sha256']:raise ValueError('Input source manifest changed')
    if m['codes']!=om['codes'] or m['cohort_size']!=500 or m['original_labels_and_members_changed']:raise ValueError('Prediction cohort changed')
    sx=np.zeros(380);ss=sx.copy();count=0;checked=0
    for role,info in m['roles'].items():
        check_hashes(root/role,info['files_sha256']);a=np.load(root/role/'x.npy',mmap_mode='r');base=np.load(old/role/'x.npy',mmap_mode='r');members=np.load(old/role/'member.npy',mmap_mode='r');mask=np.load(root/role/'sequence_mask.npy',mmap_mode='r');seq=np.load(root/role/'sequence.npy',mmap_mode='r')
        if a.shape!=(*members.shape,380) or len(info['days'])!=len(members):raise ValueError('Input shape mismatch')
        for first in range(0,len(a),32):
            v=np.asarray(a[first:first+32]);mm=np.asarray(members[first:first+32])
            if not np.isfinite(v).all() or (v[~mm]!=0).any() or not np.array_equal(v[:,:,:205],np.asarray(base[first:first+32])):raise ValueError('Original features changed or nonfinite inputs')
            s=np.asarray(seq[first:first+32]);mk=np.asarray(mask[first:first+32])
            if not np.isfinite(s).all() or (s[~mk]!=0).any():raise ValueError('Invalid masked short sequence')
            if role=='train':vv=v[mm].astype(float);sx+=vv.sum(0);ss+=(vv*vv).sum(0);count+=len(vv)
        # Independent point samples against raw log1p volume, returns and market streams.
        codes=np.asarray([sm['stock_codes'].index(c) for c in m['codes']]);raw=np.load(source/'stock_raw.npy',mmap_mode='r');rm=np.load(source/'stock_mask.npy',mmap_mode='r');market=np.load(source/'market.npy',mmap_mode='r');marketmask=np.load(source/'market_mask.npy',mmap_mode='r');trans=json.loads((source/'transforms.json').read_text())
        for j in sorted(set([0,len(a)//4,len(a)//2,3*len(a)//4,len(a)-1])):
            day=om['roles'][role]['source_day_indices'][j];history=np.arange(max(0,day-59),day+1)
            for i in np.flatnonzero(members[j])[:8]:
                rr=np.asarray(raw[codes[i],history,0],float);mm=np.asarray(rm[codes[i],history,0]);vol=np.asarray(raw[codes[i],history,2],float);vm=np.asarray(rm[codes[i],history,2]);window=min(5,len(history));values=vol[-window:][vm[-window:]]
                expected=0 if not vm[-1] else (vol[-1]-(values.mean() if len(values) else 0))/max(values.std() if len(values) else 0,.1)
                if not np.isclose(a[j,i,221],expected,atol=5e-5):raise ValueError('Relative volume source sample differs')
                window=min(60,len(history));v=np.where(mm[-window:],rr[-window:],0);wealth=np.r_[1.,np.cumprod(1+v)];draw=(1-wealth/np.maximum(np.maximum.accumulate(wealth),1e-12)).max()
                if not np.isclose(a[j,i,307],draw,atol=2e-6):raise ValueError('Past drawdown source sample differs')
                if not np.allclose(seq[j,i,-1,0],rr[-1] if mm[-1] else 0,atol=2e-6):raise ValueError('Short return sequence source differs')
                checked+=1
    mean=sx/count;scale=np.maximum(np.sqrt(np.maximum(ss/count-mean*mean,0)),1e-5)
    if not np.allclose(mean,m['normalization']['mean'],atol=1e-8) or not np.allclose(scale,m['normalization']['scale'],atol=1e-7):raise ValueError('Train input-only normalization differs')
    return {'all_features_finite_and_inactive_zero':True,'all_original205_features_unchanged':True,'full_train380_mean_scale_recomputed':True,'raw_source_point_checks':checked,'sampled_fields':['relative_log_volume_5','past_compounded_drawdown_60','last_short_stock_return'],'all106_features_independently_recomputed':False}


def verify_group(root,report,y,seeds):
    if report['seeds']!=seeds or report['calibration_or_test_used_to_select']:raise ValueError('Group seed or selection policy mismatch')
    known=y>=0;means=[]
    for epoch in range(1,report['epochs_completed']+1):
        values=[]
        for seed in seeds:
            h=report['seed_history'][str(seed)][epoch-1];p=root/f'selection_epoch_{epoch}_seed_{seed}.npz'
            if digest(p)!=h['selection_sha256'] or digest(root/f'epoch_{epoch}_seed_{seed}.pt')!=h['weights_sha256']:raise ValueError('Epoch artifact changed')
            with np.load(p,allow_pickle=False) as z:prob=z['probability'].copy()
            valid_probability(prob,len(y));value=float(average_precision_score(y[known]>=2,prob[known,2:].sum(1)))
            if not np.isclose(value,h['selection_AP_loss_5pct'],atol=1e-10,rtol=0):raise ValueError('Selection AP differs')
            values.append(value)
        means.append(float(np.mean(values)))
    chosen=int(np.argmax(means))+1
    if chosen!=report['selected_epoch'] or not np.isclose(means[chosen-1],report['selected_mean_AP'],atol=1e-10):raise ValueError('Common validation epoch selection differs')


def bootstrap(groups,comparisons,repeats,blocks,scope):
    result=[]
    for block in blocks:
        rng=np.random.default_rng(42);fold_differences=[]
        for fold,frames in groups.items():
            first=next(iter(frames.values()));days=sorted(first.date.unique());index={d:i for i,d in enumerate(days)};known=first.label_bin>=0;y=first.loc[known,'label_bin'].to_numpy()>=2;di=first.loc[known,'date'].map(index).to_numpy(int);counts=date_resample_counts(len(days),block,repeats,rng);aps={}
            for key,f in frames.items():
                if not f[['date','stock_code','label_bin']].equals(first[['date','stock_code','label_bin']]):raise ValueError('Unpaired comparison population')
                aps[key]=weighted_ap_replicates(y,f.loc[known,'p_loss_5pct'].to_numpy(),di,counts)
            means={name:np.mean([v for (model,_),v in aps.items() if model==name],axis=0) for name in {k[0] for k in aps}}
            fold_differences.append({name:means[a]-means[b] for name,(a,b) in comparisons.items()})
        values={}
        for name in comparisons:
            delta=np.mean([f[name] for f in fold_differences],axis=0);valid=np.isfinite(delta)
            if not valid.any():raise ValueError('No valid bootstrap repeats')
            values[name]={'CI95_delta_AP':np.quantile(delta[valid],[.025,.975]).tolist(),'valid_repeats':int(valid.sum())}
        result.append({'scope':scope,'block_sessions':block,'repeats':repeats,'comparisons':values,'method':'paired_whole_date_overlapping_moving_blocks_equal_fold_seed_metrics'})
        print(json.dumps({'stage':'financial_bootstrap_complete','scope':scope,'block':block}),flush=True)
    return result


def evaluate(inputs,experiments,old_experiments,protocol_path,output):
    start=time.time();inputs=Path(inputs);experiments=Path(experiments);old_experiments=Path(old_experiments);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite independent verification')
    cp=json.loads((experiments/'checkpoint.json').read_text());protocol=json.loads(Path(protocol_path).read_text());identity=cp['identity'];lock=json.loads((experiments/'all_training_locked_before_test.json').read_text());config_lock=json.loads((experiments/'configuration_lock.json').read_text())
    if not cp['complete'] or list(cp['completed_folds'])!=protocol['folds'] or lock['test_used'] or lock['identity']!=identity or len(lock['training_folds'])!=4:raise ValueError('Complete four-fold global lock required')
    out.mkdir(mode=0o700,parents=True);records=[];groups={'all500':{},'additional400':{}};input_checks={};search=[]
    for fold in protocol['folds']:
        root=experiments/fold;check_hashes(root,cp['completed_folds'][fold]);m=json.loads((inputs/fold/'manifest.json').read_text())
        if digest(inputs/fold/'manifest.json')!=identity['inputs'][fold]:raise ValueError('Financial inputs changed')
        input_checks[fold]=verify_inputs(inputs/fold);expected,_=source_members(Path(m['source_cache']),m['codes']);old=Path(m['old_inputs']);y=np.asarray([r['label_bin'] for r in json.loads((old/'selection/metadata.json').read_text())]);known=y>=0
        for report in json.loads((root/'search_reports.json').read_text()):
            name=f"{report['config']['family']}_lr{report['config']['learning_rate']}";verify_group(root/'search'/name,report,y,[protocol['search_seed']]);search.append(report)
        for family in protocol['neural_variants']:
            report=json.loads((root/family/'group_report.json').read_text());verify_group(root/family,report,y,protocol['seeds'])
            if report['config']!=config_lock['selected_configs'][family]:raise ValueError('Locked model configuration differs')
        for report in json.loads((root/'baselines/selection_reports.json').read_text()):
            with np.load(root/'baselines'/(report['model']+'_selection.npz'),allow_pickle=False) as z:p=z['probability'].copy()
            valid_probability(p,len(y));ap=float(average_precision_score(y[known]>=2,p[known,2:].sum(1)));best=max(report['trials'],key=lambda t:t['selection_AP'])
            if not np.isclose(ap,report['selection_AP'],atol=1e-10) or report['selected_settings']!=best['settings'] or not np.isclose(ap,best['selection_AP'],atol=1e-10):raise ValueError('Tree validation selection differs')
        reports=[(r,root/r['model']/f"seed_{r['seed']}" if r['model'] in protocol['neural_variants'] else root/'baselines'/r['model']) for r in json.loads((root/'reports.json').read_text())]
        oldcp=json.loads((old_experiments/'checkpoint.json').read_text())
        if not oldcp['complete']:raise ValueError('Previous anchor experiment not complete')
        for name in ('lightgbm_summary205','logit_summary70'):
            rr=old_experiments/fold/'baselines'/name;report=json.loads((rr/'report.json').read_text());reports.append(({**report,'model':'old_'+name},rr))
        original=set(json.loads((Path(json.loads((old/'manifest.json').read_text())['relations'])/'manifest.json').read_text()).get('original100',m['codes'][:100]))
        for report,rr in reports:
            check_hashes(rr,report['files_sha256']);raw=read_frame(rr/'raw_test_predictions.csv.gz');test=read_frame(rr/'test_predictions.csv.gz');cal=read_frame(rr/'calibration_raw_predictions.csv.gz')
            for frame,role in ((raw,'test'),(test,'test'),(cal,'calibration')):check_members(frame,expected[role])
            if report['test_used_to_select'] or report['formal_graph_accepted'] or report['GPU_used'] or report['Qwen_used']:raise ValueError('Invalid report scope')
            threshold=verify_calibration(raw,cal,test,report,m['fold']);check_report_metrics(metrics(test,threshold),report['test_metrics']);check_report_metrics(metrics(raw),report['raw_test_metrics']);selector=test.stock_code.isin(original)
            for scope,frame in (('all500',test),('original100',test.loc[selector]),('additional400',test.loc[~selector])):
                frame=frame.reset_index(drop=True);value=metrics(frame,threshold);known=frame.label_bin>=0;binary=frame.loc[known,'label_bin']>=2;auc=float(roc_auc_score(binary,frame.loc[known,'p_loss_5pct'])) if binary.nunique()==2 else None
                records.append({'fold':fold,'model':report['model'],'seed':report['seed'],'scope':scope,**flat_metrics(value),'ROC_AUC_loss_5pct':auc,'prediction_members':len(frame),'unknown':int((frame.label_bin<0).sum()),'temperature':report['temperature']['temperature']})
                if scope in groups:groups[scope].setdefault(fold,{})[(report['model'],report['seed'])]=frame[['date','stock_code','label_bin','p_loss_5pct']].copy()
        print(json.dumps({'stage':'financial_fold_independently_verified','fold':fold,'reports':len(reports)}),flush=True)
    for family in protocol['neural_variants']:
        values={lr:float(np.mean([r['selected_mean_AP'] for r in search if r['config']['family']==family and r['config']['learning_rate']==lr])) for lr in protocol['learning_rates']};chosen=max(protocol['learning_rates'],key=lambda lr:values[lr])
        if config_lock['selected_configs'][family]['learning_rate']!=chosen:raise ValueError('Four-fold validation-only learning-rate selection differs')
    table=pd.DataFrame(records);table.to_csv(out/'per_seed_metrics.csv',index=False);summary=table.groupby(['model','scope','fold']).mean(numeric_only=True).groupby(['model','scope']).mean(numeric_only=True).reset_index().drop(columns=['seed'],errors='ignore');summary.to_csv(out/'equal_fold_metrics.csv',index=False)
    comparisons={'neural_relation_minus_matched_price':('relation','price'),'tree_relation_minus_matched_factorized_price':('tree_relation_factorized','tree_price_factorized'),'factorized_price_minus_multiclass_price':('tree_price_factorized','tree_price_multiclass'),'new_multiclass_price_minus_old_tree':('tree_price_multiclass','old_lightgbm_summary205'),'neural_relation_minus_old_tree':('relation','old_lightgbm_summary205'),'factorized_relation_minus_old_tree':('tree_relation_factorized','old_lightgbm_summary205')};CI=[]
    for scope in ('all500','additional400'):CI.extend(bootstrap(groups[scope],comparisons,protocol['bootstrap']['repeats'],protocol['bootstrap']['blocks'],scope))
    def clean(v):
        if isinstance(v,float) and not np.isfinite(v):return None
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list):return [clean(x) for x in v]
        return v
    result={'complete':True,'neural_final_runs_verified':40,'neural_search_runs_verified':16,'new_tree_variants_verified':12,'old_anchors_verified':8,'summary':clean(summary.to_dict('records')),'bootstrap':CI,'input_checks':input_checks,'all_members_unknown_probabilities_selection_calibration_metrics_SHA_verified':True,'no_model_training_or_inference_performed':True,'historical_not_prospective_confirmation':True,'exact_ADGAT_reproduction':False,'formal_graph_accepted':False,'test_used_to_select':False,'identity':identity,'evaluator_sha256':digest(__file__),'elapsed_seconds':time.time()-start};save(out/'independent_evaluation.json',result);save(out/'receipt.json',{'complete':True,'files_sha256':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print(json.dumps({'stage':'financial_independent_evaluation_complete','neural_runs':40}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);p.add_argument('--old-experiments',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();evaluate(a.inputs,a.experiments,a.old_experiments,a.protocol,a.output_dir)
