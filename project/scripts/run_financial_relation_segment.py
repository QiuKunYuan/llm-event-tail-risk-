"""Registered finite stages, never relaunches the stopped two-hour all-in-one job."""
import argparse
import contextlib
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import joblib
import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from financial_relation_stage12_data import FinancialFold
from financial_relation_bounded_training import train_group
from run_financial_relation_stage12 import FactorizedTrees,config,inference,artifacts
from run_optimized_stage12_search import require_record
from run_optimized_stage12_final import calibrate_and_report
from run_stage12_experiments import prediction_frame
from frozen_event_cache_io import atomic_json
from model_execution_policy import require_model_execution
from validation_io import sha256
from evaluate_stage12_results import check_hashes

W=Path('/home/admin/workspace');REPO=W/'llm-event-tail-risk-';R=W/'.thesis-validation/financial-relation-stage12-20261228-v1';S=R/'segments-v1';E=R/'experiments-v1';I=R/'inputs-v1';P=REPO/'project/config/financial_relation_stage12_protocol.json';COMMON=S/'common.json'
RUNTIME=['run_financial_relation_segment.py','financial_relation_bounded_training.py','evaluate_financial_relation_segments.py','training_journal.py']


def initialize():
    S.mkdir(exist_ok=True)
    if COMMON.exists():return json.loads(COMMON.read_text())
    cp=json.loads((E/'checkpoint.json').read_text());record=W/'训练实验记录/financial-relation-stage12-20261228-v1/训练前记录.json';original=json.loads(record.read_text())
    for name in ('financial_relation_stage12_data.py','financial_relation_stage12_model.py','optimized_stage12_model.py','research_model.py','run_financial_relation_stage12.py'):
        path=REPO/'project/scripts'/name
        if sha256(path)!=original['code_sha256'][str(path)]:raise ValueError('Original mathematical implementation changed')
    atomic_json(S/'original_stopped_checkpoint.json',cp)
    identity={'inputs':{f:sha256(I/f/'manifest.json') for f in json.loads(P.read_text())['folds']},'protocol_sha256':sha256(P),'code_sha256':{n:sha256(REPO/'project/scripts'/n) for n in RUNTIME},'original_execution_identity':cp['identity'],'original_record_sha256':sha256(record),'training_record':{'mode':'independent_registered_bounded_segments','journal_directory':str(W/'训练实验记录'),'original_record_sha256':sha256(record)},'scope':'unchanged_financial_models_labels_and_budget_with_480second_checkpoint_stages'}
    common={'schema':'financial-bounded-segments-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'identity':identity,'original_checkpoint_sha256':sha256(S/'original_stopped_checkpoint.json'),'original_mathematical_sources_unchanged':True,'maximum_stage_seconds':480,'old_long_job_not_restarted':True}
    atomic_json(COMMON,common);cp['identity']=identity;cp['segmented_execution']=True;cp['active']=None;atomic_json(E/'checkpoint.json',cp);return common


def require_common():
    c=json.loads(COMMON.read_text());identity=c['identity']
    if sha256(P)!=identity['protocol_sha256']:raise ValueError('Frozen protocol changed')
    for n,h in identity['code_sha256'].items():
        if sha256(REPO/'project/scripts'/n)!=h:raise ValueError('Frozen stage runtime changed')
    return c


def settings(protocol,trial):
    n,leaves=protocol['tree_settings'][trial]
    return {'n_estimators':n,'num_leaves':leaves,'learning_rate':protocol['tree_learning_rate'],'min_child_samples':protocol['tree_min_child_samples'],'n_jobs':protocol['CPU_threads'],'random_state':protocol['tree_seed'],'verbosity':-1}


def tree_component(args,protocol,identity,deadline,record):
    require_model_execution('training',profile='stage12_candidate_baselines');data=FinancialFold(I/args.fold,False);name=args.variant;cfg=settings(protocol,args.trial);root=S/'tree-components'/args.fold/name/f'trial_{args.trial}';root.mkdir(parents=True,exist_ok=True);meta=root/f'component_{args.component}.json';model_path=root/f'component_{args.component}.joblib';txt=root/f'component_{args.component}.txt'
    if (E/args.fold/'baselines'/(name+'_selection_report.json')).exists():return {'complete':True,'reused_selected_variant':True}
    key={'identity':identity,'data_identity':data.identity,'variant':name,'trial':args.trial,'component':args.component,'settings':cfg}
    previous=None
    if meta.exists():
        previous=json.loads(meta.read_text())
        if previous['key']!=key or sha256(txt)!=previous['booster_sha256']:raise ValueError('Tree component checkpoint changed')
        if previous['complete']:
            if sha256(model_path)!=previous['model_sha256']:raise ValueError('Completed tree component changed')
            return {'complete':True,'reused_component':True}
    x=data.table('train',name=='tree_relation_factorized');y=np.asarray([m['label_bin'] for m in data.frame_metadata('train')]);known=y>=0;x=x[known];y=y[known]
    if args.component==0:target=y>=2
    elif args.component==1:mask=y<2;x=x[mask];target=y[mask]==0
    else:mask=y>=2;x=x[mask];target=y[mask]==3
    if np.unique(target).tolist()!=[False,True]:raise ValueError('Conditional labels missing')
    if time.monotonic()>=deadline:return {'complete':False,'reason':'budget_before_fit'}
    done=0 if previous is None else previous['iterations'];remaining=cfg['n_estimators']-done
    if remaining<=0:raise ValueError('Interrupted component has no remaining boosting iterations')
    actual={**cfg,'n_estimators':remaining};interrupted=[False]
    def wall_callback(env):
        if time.monotonic()>=deadline:
            interrupted[0]=True;raise lgb.callback.EarlyStopException(env.iteration-1,env.evaluation_result_list or [])
    wall_callback.before_iteration=True;wall_callback.order=0
    model=lgb.LGBMClassifier(objective='binary',**actual);model.fit(x,target.astype(int),init_model=str(txt) if previous else None,callbacks=[wall_callback]);iterations=model.booster_.current_iteration()
    if iterations==0 and interrupted[0]:return {'complete':False,'reason':'wall_budget_before_first_boosting_iteration'}
    model.booster_.save_model(str(txt),num_iteration=-1)
    complete=not interrupted[0];doc={'complete':complete,'key':key,'iterations':iterations,'booster_sha256':sha256(txt),'stage_record':record,'stopped_only_for_wall_budget':interrupted[0]}
    if complete:joblib.dump(model,model_path);doc['model_sha256']=sha256(model_path)
    atomic_json(meta,doc);return {'complete':complete,'iterations':iterations,'expected':cfg['n_estimators']}


def select_tree(args,protocol,identity):
    data=FinancialFold(I/args.fold,False);name=args.variant;out=E/args.fold/'baselines';path=out/(name+'_selection_report.json')
    if path.exists():
        report=json.loads(path.read_text());check_hashes(out,{name+'.joblib':report['model_sha256'],name+'_selection.npz':report['selection_sha256']});return {'complete':True,'reused_selection':True}
    x=data.table('selection',name=='tree_relation_factorized');y=np.asarray([m['label_bin'] for m in data.frame_metadata('selection')]);known=y>=0;trials=[];best=None
    for trial in range(len(protocol['tree_settings'])):
        root=S/'tree-components'/args.fold/name/f'trial_{trial}';models=[]
        for component in range(3):
            meta=json.loads((root/f'component_{component}.json').read_text())
            if not meta['complete'] or sha256(root/f'component_{component}.joblib')!=meta['model_sha256']:raise ValueError('Tree components not complete')
            models.append(joblib.load(root/f'component_{component}.joblib'))
        cfg=settings(protocol,trial);model=FactorizedTrees(cfg);model.models=models;p=model.predict_proba(x);ap=float(average_precision_score(y[known]>=2,p[known,2:].sum(1)));trials.append({'settings':cfg,'selection_AP':ap})
        if best is None or ap>best[0]:best=(ap,model,p,cfg)
    ap,model,p,cfg=best;joblib.dump(model,out/(name+'.joblib'));np.savez_compressed(out/(name+'_selection.npz'),probability=p);report={'complete':True,'model':name,'identity':{**identity,**data.identity},'feature_dim':x.shape[1],'selected_settings':cfg,'selection_AP':ap,'trials':trials,'model_sha256':sha256(out/(name+'.joblib')),'selection_sha256':sha256(out/(name+'_selection.npz')),'test_used_to_select':False,'segmented_training':True};atomic_json(path,report);return {'complete':True}


def seal_selection(protocol,identity):
    cp=json.loads((E/'checkpoint.json').read_text());search=[]
    for fold in protocol['folds']:
        root=E/fold;reports=[]
        for family in protocol['neural_variants']:
            for lr in protocol['learning_rates']:
                p=root/'search'/f'{family}_lr{lr}'/'group_report.json';d=json.loads(p.read_text())
                if not d['complete'] or d['calibration_or_test_used_to_select']:raise ValueError('Original search incomplete')
                check_hashes(p.parent,d['files_sha256']);reports.append(d)
        trees=[]
        for name in protocol['tree_variants']:
            p=root/'baselines'/(name+'_selection_report.json');d=json.loads(p.read_text())
            if not d['complete'] or d['test_used_to_select']:raise ValueError('Tree search incomplete')
            check_hashes(p.parent,{name+'.joblib':d['model_sha256'],name+'_selection.npz':d['selection_sha256']});trees.append(d)
        atomic_json(root/'search_reports.json',reports);atomic_json(root/'baselines/selection_reports.json',trees);cp['search_folds'][fold]={**{str(p.relative_to(root)):sha256(p) for p in (root/'search').rglob('*') if p.is_file()},'search_reports.json':sha256(root/'search_reports.json'),**{str(p.relative_to(root)):sha256(p) for p in (root/'baselines').rglob('*') if p.is_file()}};search.extend(reports)
    means={f'{family}_{lr}':float(np.mean([r['selected_mean_AP'] for r in search if r['config']['family']==family and r['config']['learning_rate']==lr])) for family in protocol['neural_variants'] for lr in protocol['learning_rates']};chosen={family:config(protocol,family,max(protocol['learning_rates'],key=lambda lr:means[f'{family}_{lr}'])) for family in protocol['neural_variants']};atomic_json(E/'configuration_lock.json',{'complete':True,'selected_configs':chosen,'equal_fold_selection_AP':means,'test_used':False,'identity':identity});cp['active']=None;atomic_json(E/'checkpoint.json',cp);return {'complete':True,'all_search_and_baselines_locked':True}


def lock_training(protocol,identity):
    cp=json.loads((E/'checkpoint.json').read_text())
    for fold in protocol['folds']:
        root=E/fold;groups={}
        for family in protocol['neural_variants']:
            p=root/family/'group_report.json';d=json.loads(p.read_text())
            if not d['complete'] or d['seeds']!=protocol['seeds']:raise ValueError('Five-seed group incomplete')
            check_hashes(p.parent,d['files_sha256']);groups[family]=d
        atomic_json(root/'epoch_lock.json',{'choices':{n:{'epoch':d['selected_epoch'],'selection_AP':d['selected_mean_AP'],'group_report_sha256':sha256(root/n/'group_report.json')} for n,d in groups.items()},'test_used':False});cp['training_folds'][fold]={str(p.relative_to(root)):sha256(p) for n in groups for p in (root/n).rglob('*') if p.is_file()};cp['training_folds'][fold]['epoch_lock.json']=sha256(root/'epoch_lock.json')
    atomic_json(E/'all_training_locked_before_test.json',{'identity':identity,'training_folds':cp['training_folds'],'search_folds':cp['search_folds'],'test_used':False});cp['active']=None;atomic_json(E/'checkpoint.json',cp);return {'complete':True,'all_40_final_runs_locked':True}


def reports(args,protocol,identity,deadline):
    lock=json.loads((E/'all_training_locked_before_test.json').read_text())
    if lock['test_used'] or lock['identity']!=identity or len(lock['training_folds'])!=4:raise PermissionError('Global training-before-test lock missing')
    data=FinancialFold(I/args.fold,True);root=E/args.fold;selected=json.loads((E/'configuration_lock.json').read_text())['selected_configs'];results=[]
    targets=[(family,seed) for family in protocol['neural_variants'] for seed in protocol['seeds']]+[(name,protocol['tree_seed']) for name in protocol['tree_variants']]
    for name,seed in targets:
        path=root/name/f'seed_{seed}' if name in selected else root/'baselines'/name
        if (path/'report.json').exists():
            d=json.loads((path/'report.json').read_text());check_hashes(path,d['files_sha256']);results.append(d);continue
        if time.monotonic()>=deadline:return {'complete':False,'reports_completed':len(results)}
        if name in selected:
            cfg=selected[name];group=json.loads((root/name/'group_report.json').read_text());epoch=group['selected_epoch'];weight=root/name/f'epoch_{epoch}_seed_{seed}.pt';model=FinancialSpillover(cfg);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));frames={}
            for role in ('calibration','test'):
                pred=inference(model,data,role,protocol['date_batch_size']);frames[role]=prediction_frame(data.frame_metadata(role),pred['probability'],pred['candidate_graph_available'],pred['raw_graph_weight'])
            meta={'model':name,'seed':seed,'config':cfg,'selected_epoch':epoch,'identity':identity,'weights_sha256':sha256(weight),'exact_ADGAT_reproduction':False}
        else:
            selection=json.loads((root/'baselines'/(name+'_selection_report.json')).read_text());model=joblib.load(root/'baselines'/(name+'.joblib'));frames={role:prediction_frame(data.frame_metadata(role),model.predict_proba(data.table(role,name=='tree_relation_factorized'))) for role in ('calibration','test')};meta={'model':name,'seed':seed,'selected_settings':selection['selected_settings'],'identity':identity,'model_sha256':selection['model_sha256'],'exact_ADGAT_reproduction':False}
        results.append(calibrate_and_report(frames['calibration'],frames['test'],data,path,meta))
    atomic_json(root/'reports.json',results);cp=json.loads((E/'checkpoint.json').read_text());cp['completed_folds'][args.fold]=artifacts(root);cp['active']=None;cp['complete']=len(cp['completed_folds'])==4;atomic_json(E/'checkpoint.json',cp);return {'complete':True,'reports_completed':len(results)}


def main(args):
    if not 10<=args.seconds<=480:raise ValueError('Stage wall budget must be <=480 seconds')
    started=time.monotonic();record=require_record();common=require_common();identity=common['identity'];protocol=json.loads(P.read_text());torch.set_num_threads(protocol['CPU_threads']);deadline=started+args.seconds
    lock=(S/'stage.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another stage is still running')
    declaration=json.loads(Path(record['record_path']).read_text());prior=json.loads(Path(declaration['stage_input_state']).read_text())
    for path,h in prior['mutable_inputs'].items():
        if sha256(path)!=h:raise ValueError('Stage checkpoint changed after registration')
    for profile in ('stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'):require_model_execution('inference',profile=profile)
    cp=json.loads((E/'checkpoint.json').read_text())
    if cp['identity']!=identity:raise ValueError('Global segment identity changed')
    cp['active']={'phase':'registered_bounded_stage','task':args.task,'fold':args.fold,'family':args.family};atomic_json(E/'checkpoint.json',cp);atomic_json(R/'durable_training_status.json',{'complete':False,'stage':'registered_bounded_stage','task':args.task,'fold':args.fold,'trainer_pid':os.getpid()})
    log=S/'logs';log.mkdir(exist_ok=True)
    with (log/(Path(record['record_path']).parent.name+'.log')).open('a',buffering=1) as stream,contextlib.redirect_stdout(stream):
        if args.task=='tree':result=tree_component(args,protocol,identity,deadline,record)
        elif args.task=='tree-select':result=select_tree(args,protocol,identity)
        elif args.task=='seal':result=seal_selection(protocol,identity)
        elif args.task=='train':
            selected=json.loads((E/'configuration_lock.json').read_text());cfg=selected['selected_configs'][args.family];data=FinancialFold(I/args.fold,False);result=train_group(data,cfg,protocol,protocol['seeds'],E/args.fold/args.family,{**identity,**data.identity,'config':cfg,'phase':'final'},deadline,record)
        elif args.task=='lock':result=lock_training(protocol,identity)
        elif args.task=='report':result=reports(args,protocol,identity,deadline)
        else:
            from evaluate_financial_relation_segments import evaluate_stage
            result=evaluate_stage(args,protocol,identity,deadline)
    summary={'task':args.task,'fold':args.fold,'family':args.family,'variant':args.variant,'trial':args.trial,'component':args.component,'block':args.block,'scope':args.scope,'complete':result['complete'],'elapsed_seconds':time.monotonic()-started,'record':record};atomic_json(S/'last_stage.json',summary)
    if args.task!='finish':atomic_json(R/'durable_training_status.json',{'complete':False,'stage':'waiting_next_registered_segment','last_segment':summary,'no_training_process_claimed_running':True})
    print(json.dumps(summary),flush=True)


# The model class is imported globally so old __main__.FactorizedTrees pickles
# resolve to the exact original implementation during report-only loading.
from financial_relation_stage12_model import FinancialSpillover
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=['tree','tree-select','seal','train','lock','report','verify','ci','finish'],required=True);p.add_argument('--fold',choices=['2021','2022','2023','2024-partial'],default='2021');p.add_argument('--family',choices=['price','relation'],default='price');p.add_argument('--variant',choices=['tree_price_factorized','tree_relation_factorized'],default='tree_price_factorized');p.add_argument('--trial',type=int,choices=[0,1,2],default=0);p.add_argument('--component',type=int,choices=[0,1,2],default=0);p.add_argument('--scope',choices=['all500','additional400'],default='all500');p.add_argument('--block',type=int,choices=[20,5,60],default=20);p.add_argument('--seconds',type=int,default=480);args=p.parse_args();main(args)
