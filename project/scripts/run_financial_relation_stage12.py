"""Finite registered CPU price/stock-relation development and locked reporting.

Two learning rates only; historical test windows already observed, no victory claim.
Strong price trees and same-information graph trees remain explicit controls.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import joblib
from lightgbm import LGBMClassifier

from financial_relation_stage12_data import FinancialFold
from financial_relation_stage12_model import FinancialSpillover,training_loss
from run_optimized_stage12_search import require_record,chunks
from run_optimized_stage12_final import calibrate_and_report
from run_candidate_cpu_baselines import atomic_torch
from run_stage12_experiments import prediction_frame
from model_execution_policy import require_model_execution
from frozen_event_cache_io import atomic_json
from validation_io import sha256,new_private_directory
from sklearn.metrics import average_precision_score


def inference(model,data,role,batch_size):
    require_model_execution('inference',profile='stage12_candidate_graph' if model.graph_enabled else 'stage12_candidate_price')
    model.eval();parts=[];availability=[];weights=[]
    with torch.inference_mode():
        for days in chunks(data.days(role),batch_size):
            b=data.batch(days,role,model.graph_enabled);o=model(b);member=b['member'].numpy();parts.append(o['probability'].numpy()[member]);availability.append(o['graph_available'].numpy()[member]);weights.append(o['graph_weight'].numpy()[member])
    p=np.concatenate(parts)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-6):raise ValueError('Invalid financial probabilities')
    return {'probability':p,'candidate_graph_available':np.concatenate(availability),'raw_graph_weight':np.concatenate(weights)}


def train_group(data,config,protocol,seeds,out,identity):
    require_model_execution('training',profile='stage12_candidate_graph' if config['family']=='relation' else 'stage12_candidate_price')
    out.mkdir(exist_ok=True);report_path=out/'group_report.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if report['identity']!=identity or not report['complete']:raise ValueError('Completed group identity changed')
        for rel,h in report['files_sha256'].items():
            if sha256(out/rel)!=h:raise ValueError('Completed group artifact changed')
        return report
    models=[];optimizers=[];schedulers=[];rngs=[]
    for seed in seeds:
        torch.manual_seed(seed);model=FinancialSpillover(config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=protocol['weight_decay'])
        models.append(model);optimizers.append(optimizer);schedulers.append(torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-5));rngs.append(torch.get_rng_state())
    cp=out/'checkpoint.pt';side=out/'checkpoint.json';state={'epoch':0,'next_seed':0,'next_batch':0,'sum_loss':0.,'targets':0,'steps':[0]*len(seeds),'history':{str(s):[] for s in seeds},'group_history':[],'best_AP':-1.,'best_epoch':0,'stale':0}
    if cp.exists():
        meta=json.loads(side.read_text())
        if meta['identity']!=identity or sha256(cp)!=meta['sha256']:raise ValueError('Training checkpoint changed')
        saved=torch.load(cp,map_location='cpu',weights_only=True);state=saved['state'];rngs=saved['rngs']
        for i in range(len(seeds)):models[i].load_state_dict(saved['models'][i]);optimizers[i].load_state_dict(saved['optimizers'][i]);schedulers[i].load_state_dict(saved['schedulers'][i])
        for seed in seeds:
            for h in state['history'][str(seed)]:
                if sha256(out/f"epoch_{h['epoch']}_seed_{seed}.pt")!=h['weights_sha256'] or sha256(out/f"selection_epoch_{h['epoch']}_seed_{seed}.npz")!=h['selection_sha256']:raise ValueError('Selection history changed')
    def save():
        atomic_torch(cp,{'models':[m.state_dict() for m in models],'optimizers':[o.state_dict() for o in optimizers],'schedulers':[s.state_dict() for s in schedulers],'rngs':rngs,'state':state});atomic_json(side,{'identity':identity,'sha256':sha256(cp),'state':state})
    y=np.asarray([m['label_bin'] for m in data.frame_metadata('selection')]);known=y>=0;size=protocol['date_batch_size']
    while state['epoch']<protocol['max_epochs']:
        if state['epoch']>=protocol['min_epochs'] and state['stale']>=protocol['patience']:break
        epoch=state['epoch']
        for i in range(state['next_seed'],len(seeds)):
            seed=seeds[i];model=models[i];optimizer=optimizers[i];torch.set_rng_state(rngs[i]);model.train();order=np.random.default_rng(seed+1009*epoch).permutation(data.days('train')).tolist();batches=list(chunks(order,size))
            for j in range(state['next_batch'],len(batches)):
                b=data.batch(batches[j],'train',model.graph_enabled);selected=b['member']&(b['label']>=0)
                if selected.any():
                    optimizer.zero_grad(set_to_none=True);o=model(b);loss,_=training_loss(o['probability'][selected],b['label'][selected],config)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['gradient_clip']);optimizer.step();n=int(selected.sum());state['sum_loss']+=float(loss.detach())*n;state['targets']+=n;state['steps'][i]+=1
                state['next_batch']=j+1;rngs[i]=torch.get_rng_state()
                if j%25==0 or j+1==len(batches):save()
            pred=inference(model,data,'selection',size);ap=float(average_precision_score(y[known]>=2,pred['probability'][known,2:].sum(1)));weights=out/f'epoch_{epoch+1}_seed_{seed}.pt';path=out/f'selection_epoch_{epoch+1}_seed_{seed}.npz';atomic_torch(weights,model.state_dict());np.savez_compressed(path,**pred)
            entry={'epoch':epoch+1,'train_objective':state['sum_loss']/max(1,state['targets']),'selection_AP_loss_5pct':ap,'optimizer_steps':state['steps'][i],'learning_rate':optimizer.param_groups[0]['lr'],'weights_sha256':sha256(weights),'selection_sha256':sha256(path)}
            state['history'][str(seed)].append(entry);state.update(next_seed=i+1,next_batch=0,sum_loss=0.,targets=0);rngs[i]=torch.get_rng_state();save()
            print(json.dumps({'stage':'financial_train_epoch','fold':data.manifest['fold']['name'],'model':config['family'],'seed':seed,**entry}),flush=True)
        mean=float(np.mean([state['history'][str(s)][epoch]['selection_AP_loss_5pct'] for s in seeds]));previous=state['best_AP']
        if mean>previous:state['best_AP']=mean;state['best_epoch']=epoch+1
        state['stale']=0 if mean>previous+protocol['minimum_progress'] else state['stale']+1;state['group_history'].append({'epoch':epoch+1,'mean_selection_AP':mean})
        for scheduler in schedulers:scheduler.step(mean)
        state.update(epoch=epoch+1,next_seed=0,next_batch=0);save()
    selected=state['best_epoch'];report={'complete':True,'identity':identity,'config':config,'seeds':seeds,'epochs_completed':state['epoch'],'selected_epoch':selected,'selected_mean_AP':state['best_AP'],'seed_history':state['history'],'group_history':state['group_history'],'calibration_or_test_used_to_select':False,'formal_graph_accepted':False,'files_sha256':{name:sha256(out/name) for s in seeds for name in (f'epoch_{selected}_seed_{s}.pt',f'selection_epoch_{selected}_seed_{s}.npz')}}
    atomic_json(report_path,report);return report


class FactorizedTrees:
    """Exact four-bin chain rule, primary binary risk plus conditional severities."""
    def __init__(self,settings):self.settings=settings;self.models=[]
    def fit(self,x,y):
        selected=[np.ones(len(y),bool),y<2,y>=2];targets=[y>=2,y==0,y==3]
        for mask,target in zip(selected,targets):
            if np.unique(target[mask]).tolist()!=[False,True]:raise ValueError('Conditional training classes missing')
            model=LGBMClassifier(objective='binary',**self.settings);model.fit(x[mask],target[mask].astype(int));self.models.append(model)
        return self
    def predict_proba(self,x):
        p5,q0,q3=[m.predict_proba(x)[:,1] for m in self.models];return np.stack([(1-p5)*q0,(1-p5)*(1-q0),p5*(1-q3),p5*q3],axis=1)


def trees(data,protocol,out,identity):
    require_model_execution('training',profile='stage12_candidate_baselines');require_model_execution('inference',profile='stage12_candidate_baselines');out.mkdir(exist_ok=True);reports=[]
    y={r:np.asarray([m['label_bin'] for m in data.frame_metadata(r)]) for r in ('train','selection')};known=y['train']>=0;selected=y['selection']>=0
    for name in protocol['tree_variants']:
        path=out/(name+'_selection_report.json')
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['identity']!=identity or sha256(out/(name+'.joblib'))!=saved['model_sha256'] or sha256(out/(name+'_selection.npz'))!=saved['selection_sha256']:raise ValueError('Tree selection cache changed')
            reports.append(saved);continue
        graph=name=='tree_relation_factorized';x={r:data.table(r,graph) for r in ('train','selection')};trials=[];best=None
        for estimators,leaves in protocol['tree_settings']:
            settings={'n_estimators':estimators,'num_leaves':leaves,'learning_rate':protocol['tree_learning_rate'],'min_child_samples':protocol['tree_min_child_samples'],'n_jobs':protocol['CPU_threads'],'random_state':protocol['tree_seed'],'verbosity':-1}
            if name.endswith('multiclass'):model=LGBMClassifier(objective='multiclass',num_class=4,**settings).fit(x['train'][known],y['train'][known])
            else:model=FactorizedTrees(settings).fit(x['train'][known],y['train'][known])
            p=model.predict_proba(x['selection']);ap=float(average_precision_score(y['selection'][selected]>=2,p[selected,2:].sum(1)));trials.append({'settings':settings,'selection_AP':ap})
            if best is None or ap>best[0]:best=(ap,model,p,settings)
        ap,model,p,settings=best;joblib.dump(model,out/(name+'.joblib'));np.savez_compressed(out/(name+'_selection.npz'),probability=p)
        report={'complete':True,'model':name,'identity':identity,'feature_dim':x['train'].shape[1],'selected_settings':settings,'selection_AP':ap,'trials':trials,'model_sha256':sha256(out/(name+'.joblib')),'selection_sha256':sha256(out/(name+'_selection.npz')),'test_used_to_select':False};atomic_json(path,report);reports.append(report)
        print(json.dumps({'stage':'financial_tree_selection_complete','fold':data.manifest['fold']['name'],'model':name,'selection_AP':ap}),flush=True)
    atomic_json(out/'selection_reports.json',reports);return reports


def config(protocol,family,lr):
    return {'family':family,'learning_rate':lr,**{k:protocol[k] for k in ('hidden','dropout','binary_weight','graph_dropout')},'rank_weight':0.,'method':'attribute_conditioned_spillover_ADGAT_inspired_not_exact_replication','output':'four_bin_chain_rule'}


def artifacts(root):return {str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()}


def run(inputs,protocol_path,output):
    for profile in ('stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'):require_model_execution('training',profile=profile);require_model_execution('inference',profile=profile)
    record=require_record();protocol=json.loads(Path(protocol_path).read_text());torch.set_num_threads(protocol['CPU_threads']);inputs=Path(inputs);out=Path(output)
    if not out.exists():new_private_directory(out)
    sources=['run_financial_relation_stage12.py','financial_relation_stage12_data.py','financial_relation_stage12_model.py','run_optimized_stage12_search.py','run_optimized_stage12_final.py','run_stage12_experiments.py','probability_calibration.py','optimized_stage12_data.py','optimized_stage12_model.py','research_model.py','model_execution_policy.py','training_journal.py']
    identity={'training_record':record,'protocol_sha256':sha256(protocol_path),'inputs':{f:sha256(inputs/f/'manifest.json') for f in protocol['folds']},'code_sha256':{n:sha256(Path(__file__).with_name(n)) for n in sources},'scope':'finite_historical_CPU_candidate_price_relation_no_exact_replication_no_Qwen'}
    cp=out/'checkpoint.json';state={'complete':False,'identity':identity,'search_folds':{},'training_folds':{},'completed_folds':{},'active':None,'started_at_unix':time.time()}
    if cp.exists():
        state=json.loads(cp.read_text())
        if state['identity']!=identity:raise ValueError('Financial experiment resume identity changed')
    all_search=[]
    for fold in protocol['folds']:
        root=out/fold;root.mkdir(exist_ok=True)
        if fold in state['search_folds']:
            for name,h in state['search_folds'][fold].items():
                if sha256(root/name)!=h:raise ValueError('Completed search changed')
            all_search.extend(json.loads((root/'search_reports.json').read_text()));continue
        data=FinancialFold(inputs/fold,False);search=root/'search';search.mkdir(exist_ok=True);reports=[]
        for family in protocol['neural_variants']:
            for lr in protocol['learning_rates']:
                cfg=config(protocol,family,lr);name=f'{family}_lr{lr}';state['active']={'fold':fold,'phase':'selection_search','model':name};atomic_json(cp,state);reports.append(train_group(data,cfg,protocol,[protocol['search_seed']],search/name,{**identity,**data.identity,'config':cfg,'phase':'search'}))
        trees(data,protocol,root/'baselines',{**identity,**data.identity});atomic_json(root/'search_reports.json',reports);state['search_folds'][fold]={**{str(p.relative_to(root)):sha256(p) for p in search.rglob('*') if p.is_file()},'search_reports.json':sha256(root/'search_reports.json'),**{str(p.relative_to(root)):sha256(p) for p in (root/'baselines').rglob('*') if p.is_file()}};all_search.extend(reports);state['active']=None;atomic_json(cp,state)
    means={f'{family}_{lr}':float(np.mean([r['selected_mean_AP'] for r in all_search if r['config']['family']==family and r['config']['learning_rate']==lr])) for family in protocol['neural_variants'] for lr in protocol['learning_rates']}
    chosen={family:config(protocol,family,max(protocol['learning_rates'],key=lambda lr:means[f'{family}_{lr}'])) for family in protocol['neural_variants']};lock={'complete':True,'selected_configs':chosen,'equal_fold_selection_AP':means,'test_used':False,'identity':identity};atomic_json(out/'configuration_lock.json',lock)
    for fold in protocol['folds']:
        root=out/fold
        if fold in state['training_folds']:
            for name,h in state['training_folds'][fold].items():
                if sha256(root/name)!=h:raise ValueError('Completed final training changed')
            continue
        data=FinancialFold(inputs/fold,False);groups={}
        for family,cfg in chosen.items():
            state['active']={'fold':fold,'phase':'five_seed_training','model':family};atomic_json(cp,state);groups[family]=train_group(data,cfg,protocol,protocol['seeds'],root/family,{**identity,**data.identity,'config':cfg,'phase':'final'})
        atomic_json(root/'epoch_lock.json',{'choices':{name:{'epoch':r['selected_epoch'],'selection_AP':r['selected_mean_AP'],'group_report_sha256':sha256(root/name/'group_report.json')} for name,r in groups.items()},'test_used':False});state['training_folds'][fold]={str(p.relative_to(root)):sha256(p) for name in chosen for p in (root/name).rglob('*') if p.is_file()};state['training_folds'][fold]['epoch_lock.json']=sha256(root/'epoch_lock.json');state['active']=None;atomic_json(cp,state)
    if list(state['training_folds'])!=protocol['folds']:raise ValueError('All four training folds must be locked')
    atomic_json(out/'all_training_locked_before_test.json',{'identity':identity,'training_folds':state['training_folds'],'search_folds':state['search_folds'],'test_used':False})
    reports=[]
    for fold in protocol['folds']:
        root=out/fold
        if fold in state['completed_folds']:
            for name,h in state['completed_folds'][fold].items():
                if sha256(root/name)!=h:raise ValueError('Final report changed')
            reports.extend(json.loads((root/'reports.json').read_text()));continue
        data=FinancialFold(inputs/fold,True);fold_reports=[]
        for family,cfg in chosen.items():
            group=json.loads((root/family/'group_report.json').read_text());epoch=group['selected_epoch']
            for seed in protocol['seeds']:
                path=root/family/f'seed_{seed}';model=FinancialSpillover(cfg);weight=root/family/f'epoch_{epoch}_seed_{seed}.pt';model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));frames={}
                for role in ('calibration','test'):
                    pred=inference(model,data,role,protocol['date_batch_size']);frames[role]=prediction_frame(data.frame_metadata(role),pred['probability'],pred['candidate_graph_available'],pred['raw_graph_weight'])
                fold_reports.append(calibrate_and_report(frames['calibration'],frames['test'],data,path,{'model':family,'seed':seed,'config':cfg,'selected_epoch':epoch,'identity':identity,'weights_sha256':sha256(weight),'exact_ADGAT_reproduction':False}))
        for report in json.loads((root/'baselines/selection_reports.json').read_text()):
            name=report['model'];model=joblib.load(root/'baselines'/(name+'.joblib'));frames={}
            for role in ('calibration','test'):
                p=model.predict_proba(data.table(role,name=='tree_relation_factorized'));frames[role]=prediction_frame(data.frame_metadata(role),p)
            fold_reports.append(calibrate_and_report(frames['calibration'],frames['test'],data,root/'baselines'/name,{'model':name,'seed':protocol['tree_seed'],'selected_settings':report['selected_settings'],'identity':identity,'model_sha256':report['model_sha256'],'exact_ADGAT_reproduction':False}))
        atomic_json(root/'reports.json',fold_reports);state['completed_folds'][fold]=artifacts(root);reports.extend(fold_reports);state['active']=None;atomic_json(cp,state)
    state.update(complete=True,elapsed_seconds=time.time()-state['started_at_unix']);atomic_json(cp,state);print(json.dumps({'stage':'financial_training_and_reporting_complete','neural_runs':40,'reports':len(reports),'elapsed_seconds':state['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    import os
    import subprocess
    import sys
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--old-experiments',type=Path,required=True);p.add_argument('--evaluation-output',type=Path,required=True);a=p.parse_args();status=a.output_dir.parent/'durable_training_status.json'
    try:
        atomic_json(status,{'complete':False,'stage':'training','trainer_pid':os.getpid()});run(a.inputs,a.protocol,a.output_dir)
        atomic_json(status,{'complete':False,'stage':'independent_metrics_and_bootstrap','training_complete':True,'trainer_pid':os.getpid()})
        env=dict(os.environ);env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
        subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate_financial_relation_stage12.py')),'--inputs',str(a.inputs),'--experiments',str(a.output_dir),'--old-experiments',str(a.old_experiments),'--protocol',str(a.protocol),'--output-dir',str(a.evaluation_output)],env=env,check=True)
        verified=json.loads((a.evaluation_output/'independent_evaluation.json').read_text())
        if not verified['complete'] or verified['neural_final_runs_verified']!=40:raise ValueError('Final independent matrix incomplete')
        atomic_json(status,{'complete':True,'stage':'training_and_independent_evaluation_complete','neural_runs_completed':40,'evaluation_output':str(a.evaluation_output),'evaluation_sha256':sha256(a.evaluation_output/'independent_evaluation.json'),'metrics':verified['summary'],'bootstrap':verified['bootstrap']})
    except Exception as exc:
        atomic_json(status,{'complete':False,'stage':'failed_preserve_checkpoint_and_logs','error':str(exc),'automatic_model_changes_or_retries':False});raise
