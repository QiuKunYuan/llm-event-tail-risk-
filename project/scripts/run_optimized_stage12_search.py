"""User-authorized CPU optimization, STRICTLY train/selection only.

A registered pre-training declaration is mandatory even outside the Claude hook.
Test/calibration arrays are unavailable here. No Qwen, GPU, download, or graph acceptance.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import joblib

from optimized_stage12_data import OptimizedFold
from optimized_stage12_model import EnrichedPriceRelation,training_loss
from frozen_event_cache_io import atomic_json
from run_candidate_cpu_baselines import atomic_torch
from model_execution_policy import require_model_execution
from training_journal import validate,command_parts
from validation_io import sha256,new_private_directory


def chunks(values,n):
    for i in range(0,len(values),n):yield values[i:i+n]


def require_record():
    name=os.environ.get('THESIS_TRAINING_RECORD')
    if not name:raise PermissionError('A complete registered pre-training declaration is required')
    record=json.loads(Path(name).read_text());validate(name,record['command'],Path.cwd())
    tokens,_,entry=command_parts(record['command'],Path.cwd());position=next(i for i,t in enumerate(tokens) if Path(t).resolve()==Path(sys.argv[0]).resolve())
    if tokens[position+1:]!=sys.argv[1:]:raise PermissionError('Actual training arguments differ from registered declaration')
    return {'record_path':name,'record_sha256':sha256(name)}


def infer_selection(model,data,role='selection',batch_size=8):
    if role not in ('train','selection'):raise PermissionError('No calibration or test inference in development search')
    require_model_execution('inference',profile='stage12_candidate_graph' if model.graph_enabled else 'stage12_candidate_price')
    model.eval();parts=[];available=[];weight=[]
    with torch.inference_mode():
        for days in chunks(data.days(role),batch_size):
            b=data.batch(days,role,model.graph_enabled);o=model(b);member=b['member'].numpy();parts.append(o['probability'].numpy()[member]);available.append(o['graph_available'].numpy()[member]);weight.append(o['graph_weight'].numpy()[member])
    p=np.concatenate(parts);y=np.asarray([r['label_bin'] for r in data.frame_metadata(role)]);known=y>=0
    if not ((p>=0).all() and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)):raise ValueError('Invalid selection probabilities')
    binary=y[known]>=2
    if not binary.any():raise ValueError('Selection lacks known risk positives')
    ap=float(average_precision_score(binary,p[known,2:].sum(1)))
    return ap,{'probability':p,'candidate_graph_available':np.concatenate(available),'raw_graph_weight':np.concatenate(weight)}


def model_scheduler(optimizer,protocol):
    s=protocol['learning_rate_scheduler'];return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode=s['mode'],factor=s['factor'],patience=s['patience'],min_lr=s['min_lr'])


def fit(data,config,protocol,seed,root,identity):
    require_model_execution('training',profile='stage12_candidate_graph' if config['family']=='graph' else 'stage12_candidate_price')
    torch.manual_seed(seed);model=EnrichedPriceRelation(config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=protocol['weight_decay']);scheduler=model_scheduler(optimizer,protocol)
    root.mkdir(parents=True,exist_ok=True);cp=root/'checkpoint.pt';side=root/'checkpoint.json'
    state={'epoch':0,'next_batch':0,'steps':0,'sum_loss':0.,'sum_nll':0.,'targets':0,'best_AP':-1.,'best_epoch':0,'stale':0,'history':[]}
    if cp.exists():
        meta=json.loads(side.read_text())
        if meta['identity']!=identity or meta['sha256']!=sha256(cp):raise ValueError('Search checkpoint identity changed')
        saved=torch.load(cp,map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);torch.set_rng_state(saved['rng']);state=saved['state']
        for h in state['history']:
            if sha256(root/f"selection_epoch_{h['epoch']}.npz")!=h['selection_sha256']:raise ValueError('Saved selection changed')
    def save():
        atomic_torch(cp,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'rng':torch.get_rng_state(),'state':state})
        atomic_json(side,{'identity':identity,'sha256':sha256(cp),'state':state,'formal_graph_accepted':False})
    batch_size=protocol['date_batch_size_100'] if data.n==100 else protocol['date_batch_size_expanded']
    while state['epoch']<protocol['search_max_epochs']:
        if state['epoch']>=protocol['minimum_epochs_before_early_stop'] and state['stale']>=protocol['early_stop_patience']:break
        epoch=state['epoch'];order=np.random.default_rng(seed+1009*epoch).permutation(data.days('train')).tolist();batches=list(chunks(order,batch_size));model.train()
        for i in range(state['next_batch'],len(batches)):
            b=data.batch(batches[i],'train',model.graph_enabled);known=b['member']&(b['label']>=0)
            if known.any():
                optimizer.zero_grad(set_to_none=True);o=model(b);loss,metrics=training_loss(o['probability'][known],b['label'][known],config)
                if not torch.isfinite(loss):raise ValueError('Nonfinite optimization loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['gradient_clip_norm']);optimizer.step();n=int(known.sum())
                state['sum_loss']+=float(loss.detach())*n;state['sum_nll']+=metrics['four_bin_NLL']*n;state['targets']+=n;state['steps']+=1
            state['next_batch']=i+1
            if i%25==0 or i+1==len(batches):save()
        ap,values=infer_selection(model,data,batch_size=batch_size);path=root/f'selection_epoch_{epoch+1}.npz';np.savez_compressed(path,**values)
        previous=state['best_AP'];improved=ap>previous
        if improved:
            state['best_AP']=ap;state['best_epoch']=epoch+1;atomic_torch(root/'best.pt',model.state_dict())
            atomic_json(root/'best.json',{'epoch':epoch+1,'selection_AP':ap,'weights_sha256':sha256(root/'best.pt'),'selection_sha256':sha256(path)})
        state['stale']=0 if ap>previous+protocol['minimum_AP_progress'] else state['stale']+1
        entry={'epoch':epoch+1,'train_objective':state['sum_loss']/max(1,state['targets']),'train_four_bin_NLL':state['sum_nll']/max(1,state['targets']),
            'selection_AP_loss_5pct':ap,'learning_rate':optimizer.param_groups[0]['lr'],'optimizer_steps':state['steps'],'selection_sha256':sha256(path)}
        state['history'].append(entry);scheduler.step(ap);state.update(epoch=epoch+1,next_batch=0,sum_loss=0.,sum_nll=0.,targets=0);save();atomic_json(root/'history.json',state['history'])
        print(json.dumps({'stage':'search_epoch','fold':data.manifest['fold']['name'],'config':config['id'],**entry}),flush=True)
    best=json.loads((root/'best.json').read_text())
    if sha256(root/'best.pt')!=best['weights_sha256']:raise ValueError('Best model changed')
    report={'complete':True,'config':config,'seed':seed,'fold':data.manifest['fold']['name'],'epochs_completed':state['epoch'],'best_epoch':state['best_epoch'],
        'best_selection_AP_loss_5pct':state['best_AP'],'stop_reason':'selection_early_stop' if state['epoch']<protocol['search_max_epochs'] else 'max_epochs',
        'identity':identity,'best_weights_sha256':best['weights_sha256'],'history_sha256':sha256(root/'history.json'),'calibration_or_test_inferred':False,'formal_graph_accepted':False}
    atomic_json(root/'report.json',report);return report


def raw_summary(data,role):
    data.days(role);parts=[]
    for j in range(0,len(data.a[role]['member']),32):
        member=np.asarray(data.a[role]['member'][j:j+32]);parts.append(np.asarray(data.a[role]['x'][j:j+32])[member,:70])
    return np.concatenate(parts).astype('float32')


def baseline_search(data,protocol,out):
    require_model_execution('training',profile='stage12_candidate_baselines');require_model_execution('inference',profile='stage12_candidate_baselines');out.mkdir(exist_ok=True)
    x={r:data.table(r) for r in ('train','selection')};raw={r:raw_summary(data,r) for r in ('train','selection')}
    y={r:np.asarray([m['label_bin'] for m in data.frame_metadata(r)]) for r in ('train','selection')};known=y['train']>=0;selection=y['selection']>=0;result=[]
    for name,settings in [('logit_summary70',[{'C':v} for v in protocol['baselines']['logit_summary70_C']]),('logit_summary205',[{'C':v} for v in protocol['baselines']['logit_summary205_C']]),
                          ('lightgbm_summary205',[{'n_estimators':n,'num_leaves':l} for n,l in protocol['baselines']['tree_settings']])]:
        report_path=out/(name+'_report.json')
        if report_path.exists():
            saved=json.loads(report_path.read_text())
            if saved.get('data_identity')!=data.identity:raise ValueError('Baseline data identity changed')
            if saved['complete'] and (sha256(out/(name+'_model.joblib'))!=saved['model_sha256'] or sha256(out/(name+'_selection.npz'))!=saved['selection_sha256']):raise ValueError('Baseline artifact changed')
            result.append(saved);continue
        trials=[];best=None;xx=raw if name.endswith('70') else x
        for cfg in settings:
            if name.startswith('logit'):
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=protocol['baselines']['logit_max_iter'],random_state=42,solver='lbfgs',**cfg))
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter('always',ConvergenceWarning)
                    with threadpool_limits(limits=2):model.fit(xx['train'][known],y['train'][known])
                converged=not any(issubclass(n.category,ConvergenceWarning) for n in notices)
            else:
                model=LGBMClassifier(objective='multiclass',num_class=4,learning_rate=protocol['baselines']['tree_learning_rate'],min_child_samples=protocol['baselines']['min_child_samples'],n_jobs=2,verbosity=-1,random_state=42,**cfg)
                model.fit(xx['train'][known],y['train'][known]);converged=True
            if model.classes_.tolist()!=[0,1,2,3]:raise ValueError('Baseline missing risk class')
            p=model.predict_proba(xx['selection']);ap=float(average_precision_score(y['selection'][selection]>=2,p[selection,2:].sum(1)))
            trials.append({'settings':cfg,'selection_AP':ap,'converged':converged})
            if converged and (best is None or ap>best[0]):best=(ap,model,cfg,p)
        report={'model':name,'trials':trials,'complete':best is not None,'feature_dim':xx['train'].shape[1],'test_or_calibration_inferred':False,'data_identity':data.identity}
        if best:
            ap,model,cfg,p=best;joblib.dump(model,out/(name+'_model.joblib'));np.savez_compressed(out/(name+'_selection.npz'),probability=p)
            report.update(selected_settings=cfg,selection_AP=ap,model_sha256=sha256(out/(name+'_model.joblib')),selection_sha256=sha256(out/(name+'_selection.npz')))
        atomic_json(out/(name+'_report.json'),report);result.append(report)
        print(json.dumps({'stage':'baseline_selection_complete','fold':data.manifest['fold']['name'],'model':name,'selection_AP':report.get('selection_AP'),'complete':report['complete']}),flush=True)
    atomic_json(out/'completed.json',{'complete':all(r['complete'] for r in result),'reports':result});return result


def run(inputs,protocol_path,output):
    for profile in ('stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'):
        require_model_execution('training',profile=profile);require_model_execution('inference',profile=profile)
    record=require_record();protocol=json.loads(Path(protocol_path).read_text());torch.set_num_threads(protocol['CPU_threads']);out=Path(output)
    identity={'training_record':record,'protocol_sha256':sha256(protocol_path),'input_manifests':{fold:sha256(Path(inputs)/fold/'manifest.json') for fold in protocol['search_folds']},
        'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('run_optimized_stage12_search.py','optimized_stage12_data.py','optimized_stage12_model.py','research_model.py','model_execution_policy.py','training_journal.py')},
        'scope':'train_selection_only_no_test_or_calibration_no_Qwen_no_GPU_no_formal_graph'}
    if not out.exists():new_private_directory(out)
    checkpoint=out/'checkpoint.json'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        if state['identity']!=identity:raise ValueError('Search resume identity changed')
    else:state={'complete':False,'identity':identity,'completed_folds':{},'active':None,'started_at_unix':time.time()};atomic_json(checkpoint,state)
    all_reports=[]
    for fold in protocol['search_folds']:
        if fold in state['completed_folds']:
            for rel,h in state['completed_folds'][fold]['files_sha256'].items():
                if sha256(out/fold/rel)!=h:raise ValueError('Completed development artifact changed')
            all_reports.extend(json.loads((out/fold/'reports.json').read_text()));continue
        data=OptimizedFold(Path(inputs)/fold,allow_test=False);foldout=out/fold;foldout.mkdir(exist_ok=True);reports=[]
        for config in protocol['models']:
            state['active']={'fold':fold,'config':config['id']};atomic_json(checkpoint,state)
            root=foldout/config['id'];reports.append(fit(data,config,protocol,protocol['search_seed'],root,{**identity,**data.identity,'config':config,'seed':protocol['search_seed']}))
        rr=baseline_search(data,protocol,foldout/'baselines')
        if not all(r['complete'] for r in rr):raise ValueError('Baseline numerical convergence incomplete; keep failure and do not complete search')
        atomic_json(foldout/'reports.json',reports);state['completed_folds'][fold]={'neural_runs':len(reports),'files_sha256':{str(p.relative_to(foldout)):sha256(p) for p in foldout.rglob('*') if p.is_file()}};all_reports.extend(reports)
        state['active']=None;atomic_json(checkpoint,state)
    means={config['id']:float(np.mean([r['best_selection_AP_loss_5pct'] for r in all_reports if r['config']['id']==config['id']])) for config in protocol['models']}
    chosen={family:max([c for c in protocol['models'] if c['family']==family],key=lambda c:(means[c['id']],-protocol['models'].index(c))) for family in ('price','graph')}
    lock={'complete':True,'selected_configs':chosen,'all_equal_fold_selection_AP':means,'scope':'selection_only_development_configuration_lock_not_test_success',
        'input_cohort_size':json.loads((Path(inputs)/protocol['search_folds'][0]/'manifest.json').read_text())['cohort_size'],'test_used':False,'identity':identity}
    atomic_json(out/'configuration_lock.json',lock);state.update(complete=True,active=None,elapsed_seconds=time.time()-state['started_at_unix'],configuration_lock_sha256=sha256(out/'configuration_lock.json'));atomic_json(checkpoint,state)
    print(json.dumps({'stage':'search_all_complete','selected_configs':{k:v['id'] for k,v in chosen.items()},'equal_fold_selection_AP':{k:means[v['id']] for k,v in chosen.items()},'neural_runs':len(all_reports),'elapsed_seconds':state['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run(a.inputs,a.protocol,a.output_dir)
