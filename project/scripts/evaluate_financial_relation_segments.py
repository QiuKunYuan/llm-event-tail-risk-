"""Independent member/metric verification and date-bootstrap split into short stages."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from evaluate_financial_relation_stage12 import verify_inputs,verify_group,valid_probability
from evaluate_stage12_results import digest,save,check_hashes,read_frame,source_members,check_members,verify_calibration,metrics,check_report_metrics,flat_metrics,weighted_ap_replicates,date_resample_counts

W=Path('/home/admin/workspace');R=W/'.thesis-validation/financial-relation-stage12-20261228-v1';E=R/'experiments-v1';I=R/'inputs-v1';O=R/'independent-segmented-v1';OLD=W/'.thesis-validation/optimized-stage12-20261225-v1/final500-v1'
COMPARISONS={'neural_relation_minus_matched_price':('relation','price'),'tree_relation_minus_matched_factorized_price':('tree_relation_factorized','tree_price_factorized'),'factorized_price_minus_multiclass_price':('tree_price_factorized','tree_price_multiclass'),'new_multiclass_price_minus_old_tree':('tree_price_multiclass','old_lightgbm_summary205'),'neural_relation_minus_old_tree':('relation','old_lightgbm_summary205'),'factorized_relation_minus_old_tree':('tree_relation_factorized','old_lightgbm_summary205')}


def clean(v):
    if isinstance(v,float) and not np.isfinite(v):return None
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):return [clean(x) for x in v]
    return v


def read_bootstrap(path):return pd.read_csv(path,dtype={'date':str,'stock_code':str},float_precision='round_trip')


def verify_fold(args,protocol,identity,deadline):
    O.mkdir(exist_ok=True);root=E/args.fold;out=O/'parts'/args.fold;out.mkdir(parents=True,exist_ok=True);state_path=out/'verification.json';source_sha=digest(root/'reports.json')
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['identity']!=identity or state['reports_sha256']!=source_sha:raise ValueError('Verification resume source changed')
        if state['complete']:check_hashes(out,state['frame_sha256']);return {'complete':True}
    else:
        cp=json.loads((E/'checkpoint.json').read_text());check_hashes(root,cp['completed_folds'][args.fold]);m=json.loads((I/args.fold/'manifest.json').read_text());input_checks=verify_inputs(I/args.fold);old=Path(m['old_inputs']);y=np.asarray([r['label_bin'] for r in json.loads((old/'selection/metadata.json').read_text())]);known=y>=0;search=[]
        for report in json.loads((root/'search_reports.json').read_text()):
            name=f"{report['config']['family']}_lr{report['config']['learning_rate']}";verify_group(root/'search'/name,report,y,[protocol['search_seed']]);search.append(report)
        cfg=json.loads((E/'configuration_lock.json').read_text())['selected_configs']
        for name in protocol['neural_variants']:
            group=json.loads((root/name/'group_report.json').read_text());verify_group(root/name,group,y,protocol['seeds'])
            if group['config']!=cfg[name]:raise ValueError('Model configuration changed')
        for report in json.loads((root/'baselines/selection_reports.json').read_text()):
            with np.load(root/'baselines'/(report['model']+'_selection.npz'),allow_pickle=False) as z:p=z['probability'].copy()
            valid_probability(p,len(y));ap=float(average_precision_score(y[known]>=2,p[known,2:].sum(1)));best=max(report['trials'],key=lambda t:t['selection_AP'])
            if not np.isclose(ap,report['selection_AP'],atol=1e-10) or report['selected_settings']!=best['settings'] or not np.isclose(ap,best['selection_AP'],atol=1e-10):raise ValueError('Tree validation choice differs')
        state={'complete':False,'identity':identity,'reports_sha256':source_sha,'input_checks':input_checks,'search_reports':search,'records':[],'done':[],'frame_sha256':{}};save(state_path,state)
    m=json.loads((I/args.fold/'manifest.json').read_text());expected,_=source_members(Path(m['source_cache']),m['codes']);old=Path(m['old_inputs']);original=set(json.loads((Path(json.loads((old/'manifest.json').read_text())['relations'])/'manifest.json').read_text()).get('original100',m['codes'][:100]));state['original100']=sorted(original)
    reports=[(r,root/r['model']/f"seed_{r['seed']}" if r['model'] in protocol['neural_variants'] else root/'baselines'/r['model']) for r in json.loads((root/'reports.json').read_text())]
    for name in ('lightgbm_summary205','logit_summary70'):
        rr=OLD/args.fold/'baselines'/name;r=json.loads((rr/'report.json').read_text());reports.append(({**r,'model':'old_'+name},rr))
    for report,rr in reports:
        key=f"{report['model']}:{report['seed']}"
        if key in state['done']:continue
        if time.monotonic()>=deadline:save(state_path,state);return {'complete':False,'verified_reports':len(state['done'])}
        check_hashes(rr,report['files_sha256']);raw=read_frame(rr/'raw_test_predictions.csv.gz');test=read_frame(rr/'test_predictions.csv.gz');cal=read_frame(rr/'calibration_raw_predictions.csv.gz')
        for frame,role in ((raw,'test'),(test,'test'),(cal,'calibration')):check_members(frame,expected[role])
        if report['test_used_to_select'] or report['formal_graph_accepted'] or report['GPU_used'] or report['Qwen_used']:raise ValueError('Invalid final scope')
        threshold=verify_calibration(raw,cal,test,report,m['fold']);check_report_metrics(metrics(test,threshold),report['test_metrics']);check_report_metrics(metrics(raw),report['raw_test_metrics']);selector=test.stock_code.isin(original)
        for scope,frame in (('all500',test),('original100',test.loc[selector]),('additional400',test.loc[~selector])):
            frame=frame.reset_index(drop=True);value=metrics(frame,threshold);known=frame.label_bin>=0;binary=frame.loc[known,'label_bin']>=2;auc=float(roc_auc_score(binary,frame.loc[known,'p_loss_5pct'])) if binary.nunique()==2 else None
            state['records'].append({'fold':args.fold,'model':report['model'],'seed':report['seed'],'scope':scope,**flat_metrics(value),'ROC_AUC_loss_5pct':auc,'prediction_members':len(frame),'unknown':int((frame.label_bin<0).sum()),'temperature':report['temperature']['temperature']})
        path=out/(key.replace(':','_')+'_bootstrap.csv.gz');test[['date','stock_code','label_bin','p_loss_5pct']].to_csv(path,index=False,compression='gzip');state['frame_sha256'][path.name]=digest(path);state['done'].append(key);save(state_path,clean(state))
    state['complete']=True;save(state_path,clean(state));return {'complete':True,'verified_reports':len(state['done'])}


def scoped_frames(fold,scope):
    out=O/'parts'/fold;v=json.loads((out/'verification.json').read_text())
    if not v['complete']:raise ValueError('Fold not independently verified')
    check_hashes(out,v['frame_sha256']);frames={}
    for key in v['done']:
        name,seed=key.split(':');f=read_bootstrap(out/(key.replace(':','_')+'_bootstrap.csv.gz'))
        if scope=='additional400':f=f.loc[~f.stock_code.isin(v['original100'])].reset_index(drop=True)
        frames[(name,int(seed))]=f
    return frames


def bootstrap_part(args,protocol,identity,deadline):
    root=O/'bootstrap-parts'/args.scope/f'block_{args.block}'/args.fold;root.mkdir(parents=True,exist_ok=True);state_path=root/'state.json';key={'identity':identity,'scope':args.scope,'block':args.block,'fold':args.fold,'repeats':protocol['bootstrap']['repeats']}
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['key']!=key:raise ValueError('Bootstrap checkpoint changed')
        check_hashes(root,state['files_sha256']) if state['files_sha256'] else None
        if state['complete']:return {'complete':True}
    else:state={'complete':False,'key':key,'files_sha256':{},'models':{}}
    rng=np.random.default_rng(protocol['bootstrap']['seed']);counts=None;frames=None
    for fold in protocol['folds']:
        ff=scoped_frames(fold,args.scope);first=next(iter(ff.values()));days=sorted(first.date.unique());cc=date_resample_counts(len(days),args.block,protocol['bootstrap']['repeats'],rng)
        if fold==args.fold:frames=ff;counts=cc;break
    first=next(iter(frames.values()));days=sorted(first.date.unique());mapping={d:i for i,d in enumerate(days)};known=first.label_bin>=0;y=first.loc[known,'label_bin'].to_numpy()>=2;di=first.loc[known,'date'].map(mapping).to_numpy(int)
    for (name,seed),f in frames.items():
        label=f'{name}:{seed}'
        if label in state['models']:continue
        if time.monotonic()>=deadline:save(state_path,state);return {'complete':False,'models_completed':len(state['models'])}
        if not f[['date','stock_code','label_bin']].equals(first[['date','stock_code','label_bin']]):raise ValueError('Unpaired whole-date bootstrap')
        a=weighted_ap_replicates(y,f.loc[known,'p_loss_5pct'].to_numpy(),di,counts);path=root/(label.replace(':','_')+'.npy');np.save(path,a,allow_pickle=False);state['models'][label]=path.name;state['files_sha256'][path.name]=digest(path);save(state_path,state)
    state['complete']=True;save(state_path,state);return {'complete':True,'models_completed':len(state['models'])}


def finish(protocol,identity):
    records=[];search=[];checks={}
    for fold in protocol['folds']:
        d=json.loads((O/'parts'/fold/'verification.json').read_text())
        if not d['complete'] or d['identity']!=identity:raise ValueError('Incomplete independent folds')
        check_hashes(O/'parts'/fold,d['frame_sha256']);records.extend(d['records']);search.extend(d['search_reports']);checks[fold]=d['input_checks']
    cfg=json.loads((E/'configuration_lock.json').read_text())['selected_configs']
    for family in protocol['neural_variants']:
        values={lr:float(np.mean([r['selected_mean_AP'] for r in search if r['config']['family']==family and r['config']['learning_rate']==lr])) for lr in protocol['learning_rates']}
        if cfg[family]['learning_rate']!=max(protocol['learning_rates'],key=lambda lr:values[lr]):raise ValueError('Global validation-only LR differs')
    table=pd.DataFrame(records);table.to_csv(O/'per_seed_metrics.csv',index=False);summary=table.groupby(['model','scope','fold']).mean(numeric_only=True).groupby(['model','scope']).mean(numeric_only=True).reset_index().drop(columns=['seed'],errors='ignore');summary.to_csv(O/'equal_fold_metrics.csv',index=False);CI=[]
    for scope in ('all500','additional400'):
        for block in protocol['bootstrap']['blocks']:
            fold_values=[]
            for fold in protocol['folds']:
                root=O/'bootstrap-parts'/scope/f'block_{block}'/fold;d=json.loads((root/'state.json').read_text())
                if not d['complete']:raise ValueError('Bootstrap part incomplete')
                check_hashes(root,d['files_sha256']);aps={label:np.load(root/p,allow_pickle=False) for label,p in d['models'].items()};names={label.split(':')[0] for label in aps};means={name:np.mean([a for label,a in aps.items() if label.split(':')[0]==name],axis=0) for name in names};fold_values.append({n:means[a]-means[b] for n,(a,b) in COMPARISONS.items()})
            values={}
            for name in COMPARISONS:
                delta=np.mean([f[name] for f in fold_values],axis=0);valid=np.isfinite(delta)
                if not valid.any():raise ValueError('No valid paired-date bootstrap')
                values[name]={'CI95_delta_AP':np.quantile(delta[valid],[.025,.975]).tolist(),'valid_repeats':int(valid.sum())}
            CI.append({'scope':scope,'block_sessions':block,'repeats':protocol['bootstrap']['repeats'],'comparisons':values,'method':'paired_whole_date_overlapping_moving_blocks_equal_fold_seed_metrics'})
    doc={'complete':True,'neural_final_runs_verified':40,'neural_search_runs_verified':16,'new_tree_variants_verified':12,'old_anchors_verified':8,'summary':clean(summary.to_dict('records')),'bootstrap':CI,'input_checks':checks,'all_members_unknown_probabilities_selection_calibration_metrics_SHA_verified':True,'no_model_training_or_inference_performed':True,'historical_not_prospective_confirmation':True,'exact_ADGAT_reproduction':False,'formal_graph_accepted':False,'test_used_to_select':False,'identity':identity,'evaluator_sha256':digest(__file__),'execution_mode':'independent_registered_bounded_verification_and_bootstrap_parts'};save(O/'independent_evaluation.json',doc);save(O/'receipt.json',{'complete':True,'files_sha256':{p.name:digest(p) for p in O.iterdir() if p.is_file()}});save(R/'durable_training_status.json',{'complete':True,'stage':'training_and_independent_evaluation_complete','neural_runs_completed':40,'evaluation_output':str(O),'evaluation_sha256':digest(O/'independent_evaluation.json'),'metrics':doc['summary'],'bootstrap':CI});return {'complete':True,'neural_runs_verified':40}


def evaluate_stage(args,protocol,identity,deadline):
    cp=json.loads((E/'checkpoint.json').read_text());lock=json.loads((E/'all_training_locked_before_test.json').read_text())
    if not cp['complete'] or len(cp['completed_folds'])!=4 or lock['identity']!=identity or lock['test_used']:raise ValueError('All locked historical reports required for independent evaluation')
    if args.task=='verify':return verify_fold(args,protocol,identity,deadline)
    if args.task=='ci':return bootstrap_part(args,protocol,identity,deadline)
    return finish(protocol,identity)
