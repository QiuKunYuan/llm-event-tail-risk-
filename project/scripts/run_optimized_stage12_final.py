"""Locked enriched price/graph configuration, expanded cohort, five-seed training.

Choose common epochs on five-seed selection metrics; calibrate later; one historical
report after locks. Original100 and additional400 separately reported. This is not
fresh prospective confirmation. Requires a NEW registered pre-training declaration.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import torch
import joblib

from optimized_stage12_data import OptimizedFold
from optimized_stage12_model import EnrichedPriceRelation,training_loss
from run_optimized_stage12_search import require_record,chunks,infer_selection,model_scheduler,baseline_search,raw_summary
from model_execution_policy import require_model_execution
from frozen_event_cache_io import atomic_json
from run_candidate_cpu_baselines import atomic_torch
from run_stage12_experiments import prediction_frame,score,threshold_f2
from probability_calibration import BIN_COLUMNS,fit_temperature,temperature_scale
from validation_io import sha256,new_private_directory


def train_group(data,config,protocol,out,identity):
    profile='stage12_candidate_graph' if config['family']=='graph' else 'stage12_candidate_price';require_model_execution('training',profile=profile)
    out.mkdir(exist_ok=True);report_path=out/'group_report.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if report['identity']!=identity or not report['complete']:raise ValueError('Group report changed')
        for rel,h in report['files_sha256'].items():
            if sha256(out/rel)!=h:raise ValueError('Completed group artifact changed')
        return report
    seeds=protocol['final_seeds'];models=[];optimizers=[];schedulers=[];rngs=[]
    for seed in seeds:
        torch.manual_seed(seed);model=EnrichedPriceRelation(config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=protocol['weight_decay'])
        models.append(model);optimizers.append(optimizer);schedulers.append(model_scheduler(optimizer,protocol));rngs.append(torch.get_rng_state())
    cp=out/'group_checkpoint.pt';side=out/'group_checkpoint.json'
    state={'epoch':0,'next_seed':0,'next_batch':0,'sum_loss':0.,'sum_nll':0.,'targets':0,'steps':[0]*len(seeds),
        'history':{str(s):[] for s in seeds},'group_history':[],'best_AP':-1.,'best_epoch':0,'stale':0}
    if cp.exists():
        saved_meta=json.loads(side.read_text())
        if saved_meta['identity']!=identity or sha256(cp)!=saved_meta['sha256']:raise ValueError('Group checkpoint identity changed')
        saved=torch.load(cp,map_location='cpu',weights_only=True);state=saved['state'];rngs=saved['rngs']
        for i in range(len(seeds)):
            models[i].load_state_dict(saved['models'][i]);optimizers[i].load_state_dict(saved['optimizers'][i]);schedulers[i].load_state_dict(saved['schedulers'][i])
        for seed in seeds:
            for h in state['history'][str(seed)]:
                if sha256(out/f"epoch_{h['epoch']}_seed_{seed}.pt")!=h['weights_sha256'] or sha256(out/f"selection_epoch_{h['epoch']}_seed_{seed}.npz")!=h['selection_sha256']:raise ValueError('Completed epoch changed')
    def save():
        atomic_torch(cp,{'models':[m.state_dict() for m in models],'optimizers':[o.state_dict() for o in optimizers],
            'schedulers':[s.state_dict() for s in schedulers],'rngs':rngs,'state':state})
        atomic_json(side,{'identity':identity,'sha256':sha256(cp),'state':state,'formal_graph_accepted':False})
    batch_size=protocol['date_batch_size_expanded'] if data.n>100 else protocol['date_batch_size_100']
    while state['epoch']<protocol['final_max_epochs']:
        if state['epoch']>=protocol['minimum_epochs_before_early_stop'] and state['stale']>=protocol['early_stop_patience']:break
        epoch=state['epoch']
        for i in range(state['next_seed'],len(seeds)):
            seed=seeds[i];model=models[i];optimizer=optimizers[i];torch.set_rng_state(rngs[i]);model.train()
            order=np.random.default_rng(seed+1009*epoch).permutation(data.days('train')).tolist();batches=list(chunks(order,batch_size))
            for batch in range(state['next_batch'],len(batches)):
                b=data.batch(batches[batch],'train',model.graph_enabled);known=b['member']&(b['label']>=0)
                if known.any():
                    optimizer.zero_grad(set_to_none=True);o=model(b);loss,values=training_loss(o['probability'][known],b['label'][known],config)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite final training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['gradient_clip_norm']);optimizer.step();n=int(known.sum())
                    state['sum_loss']+=float(loss.detach())*n;state['sum_nll']+=values['four_bin_NLL']*n;state['targets']+=n;state['steps'][i]+=1
                state['next_batch']=batch+1;rngs[i]=torch.get_rng_state()
                if batch%25==0 or batch+1==len(batches):save()
            ap,predictions=infer_selection(model,data,batch_size=batch_size);weights=out/f'epoch_{epoch+1}_seed_{seed}.pt';selection=out/f'selection_epoch_{epoch+1}_seed_{seed}.npz'
            atomic_torch(weights,model.state_dict());np.savez_compressed(selection,**predictions)
            entry={'epoch':epoch+1,'train_objective':state['sum_loss']/max(1,state['targets']),'train_four_bin_NLL':state['sum_nll']/max(1,state['targets']),
                'selection_AP_loss_5pct':ap,'optimizer_steps':state['steps'][i],'learning_rate':optimizer.param_groups[0]['lr'],
                'weights_sha256':sha256(weights),'selection_sha256':sha256(selection)}
            state['history'][str(seed)].append(entry);state.update(next_seed=i+1,next_batch=0,sum_loss=0.,sum_nll=0.,targets=0);rngs[i]=torch.get_rng_state();save()
            print(json.dumps({'stage':'final_seed_epoch','fold':data.manifest['fold']['name'],'family':config['family'],'seed':seed,**entry}),flush=True)
        mean=float(np.mean([state['history'][str(seed)][epoch]['selection_AP_loss_5pct'] for seed in seeds]));previous=state['best_AP']
        if mean>previous:state['best_AP']=mean;state['best_epoch']=epoch+1
        state['stale']=0 if mean>previous+protocol['minimum_AP_progress'] else state['stale']+1
        state['group_history'].append({'epoch':epoch+1,'five_seed_mean_selection_AP':mean})
        for scheduler in schedulers:scheduler.step(mean)
        state.update(epoch=epoch+1,next_seed=0,next_batch=0);save();atomic_json(out/'group_history.json',state['group_history']);atomic_json(out/'seed_history.json',state['history'])
        print(json.dumps({'stage':'five_seed_group_epoch','fold':data.manifest['fold']['name'],'family':config['family'],'epoch':epoch+1,'mean_selection_AP':mean,'best_epoch':state['best_epoch']}),flush=True)
    selected=state['best_epoch'];files={}
    for seed in seeds:
        for name in (f'epoch_{selected}_seed_{seed}.pt',f'selection_epoch_{selected}_seed_{seed}.npz'):files[name]=sha256(out/name)
    report={'complete':True,'identity':identity,'config':config,'epochs_completed':state['epoch'],'selected_epoch':selected,'selected_five_seed_mean_AP':state['best_AP'],
        'files_sha256':files,'seed_history':state['history'],'group_history':state['group_history'],'stop_reason':'group_selection_early_stop' if state['epoch']<protocol['final_max_epochs'] else 'max_epochs',
        'calibration_or_test_used_to_select':False,'formal_graph_accepted':False}
    atomic_json(report_path,report);return report


def infer_final(model,data,role,batch_size):
    if role not in ('calibration','test'):raise ValueError('Final inference is only after locks')
    require_model_execution('inference',profile='stage12_candidate_graph' if model.graph_enabled else 'stage12_candidate_price')
    model.eval();parts=[];availability=[];weights=[]
    with torch.inference_mode():
        for days in chunks(data.days(role),batch_size):
            b=data.batch(days,role,model.graph_enabled);o=model(b);member=b['member'].numpy();parts.append(o['probability'].numpy()[member])
            availability.append(o['graph_available'].numpy()[member]);weights.append(o['graph_weight'].numpy()[member])
    return prediction_frame(data.frame_metadata(role),np.concatenate(parts),np.concatenate(availability),np.concatenate(weights))


def calibrate_and_report(cal,raw,data,root,meta):
    root.mkdir(exist_ok=True);fold=data.manifest['fold'];known=cal.label_bin>=0
    temperature=fit_temperature(cal.loc[known,list(BIN_COLUMNS)].to_numpy(),cal.loc[known,'label_bin'],cal.loc[known,'date'],cal.loc[known,'outcome_end_ordinal'],int(fold['calibration_start'][:4]),fold['test_start'])
    scaled=temperature_scale(cal[list(BIN_COLUMNS)].to_numpy(),temperature['temperature']);threshold=threshold_f2(scaled[known,2:].sum(1),cal.loc[known,'label_bin']>=2)
    metadata=raw.drop(columns=[*BIN_COLUMNS,'p_loss','p_loss_5pct','p_loss_10pct']).to_dict('records')
    test=prediction_frame(metadata,temperature_scale(raw[list(BIN_COLUMNS)].to_numpy(),temperature['temperature']))
    cal.to_csv(root/'calibration_raw_predictions.csv.gz',index=False,compression='gzip');raw.to_csv(root/'raw_test_predictions.csv.gz',index=False,compression='gzip');test.to_csv(root/'test_predictions.csv.gz',index=False,compression='gzip')
    original=set(data.graph_manifest.get('original100',data.graph_manifest['cohort_codes'][:100]));is_original=test.stock_code.isin(original)
    report={'complete':True,**meta,'fold':fold['name'],'cohort_size':data.n,'temperature':temperature,'test_metrics':score(test,threshold),'raw_test_metrics':score(raw),
        'original100_test_metrics':score(test.loc[is_original],threshold),'additional_stock_test_metrics':score(test.loc[~is_original],threshold) if (~is_original).any() else None,
        'test_used_to_select':False,'historical_test_not_fresh_temporal_confirmation':True,'Qwen_used':False,'GPU_used':False,'formal_graph_accepted':False,
        'files_sha256':{name:sha256(root/name) for name in ('calibration_raw_predictions.csv.gz','raw_test_predictions.csv.gz','test_predictions.csv.gz')}}
    atomic_json(root/'report.json',report)
    print(json.dumps({'stage':'locked_historical_test_report','fold':fold['name'],'model':report['model'],'seed':report['seed'],'AP_loss_5pct':report['test_metrics']['AP_loss_5pct'],
        'additional_stock_AP':None if report['additional_stock_test_metrics'] is None else report['additional_stock_test_metrics']['AP_loss_5pct']}),flush=True)
    return report


def baseline_only(inputs,protocol_path,output):
    require_model_execution('training',profile='stage12_candidate_baselines');require_model_execution('inference',profile='stage12_candidate_baselines')
    record=require_record();protocol=json.loads(Path(protocol_path).read_text());torch.set_num_threads(protocol['CPU_threads']);out=Path(output)
    identity={'training_record':record,'protocol_sha256':sha256(protocol_path),'protocol':protocol,'input_manifests':{f:sha256(Path(inputs)/f/'manifest.json') for f in protocol['search_folds']},
        'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('run_optimized_stage12_final.py','run_optimized_stage12_search.py','optimized_stage12_data.py')},'scope':'500stock_baseline_train_selection_only_no_test'}
    if not out.exists():new_private_directory(out)
    path=out/'checkpoint.json'
    if path.exists():
        state=json.loads(path.read_text())
        if state['identity']!=identity:raise ValueError('Baseline-only resume identity changed')
    else:state={'complete':False,'identity':identity,'completed_folds':{},'started_at_unix':time.time()};atomic_json(path,state)
    for fold in protocol['search_folds']:
        if fold in state['completed_folds']:
            for rel,h in state['completed_folds'][fold].items():
                if sha256(out/fold/rel)!=h:raise ValueError('Completed baseline cache changed')
            continue
        data=OptimizedFold(Path(inputs)/fold,allow_test=False)
        if data.n!=protocol['expanded_cohort_size']:raise ValueError('Wrong baseline cohort')
        root=out/fold;root.mkdir(exist_ok=True);reports=baseline_search(data,protocol,root/'baselines')
        if not all(r['complete'] for r in reports):raise ValueError('Baseline fit numerical convergence incomplete')
        state['completed_folds'][fold]={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()};atomic_json(path,state)
    state.update(complete=True,elapsed_seconds=time.time()-state['started_at_unix']);atomic_json(path,state)
    print(json.dumps({'stage':'expanded_baselines_validation_complete','selected_models':12,'fit_trials':28,'elapsed_seconds':state['elapsed_seconds'],'test_inferred':False}),flush=True)


def load_baselines(data,protocol,out,cache,fold):
    if cache is None:return baseline_search(data,protocol,out)
    cp=json.loads((Path(cache)/'checkpoint.json').read_text())
    if not cp['complete'] or cp['identity']['protocol']!=protocol or cp['identity']['input_manifests'][fold]!=data.identity['prepared_manifest_sha256']:raise ValueError('Expanded baseline cache not complete or mismatched')
    source=Path(cache)/fold
    for rel,h in cp['completed_folds'][fold].items():
        if sha256(source/rel)!=h:raise ValueError('External baseline cache changed')
    source=source/'baselines';out.mkdir(exist_ok=True)
    for p in source.iterdir():
        if p.is_file():
            target=out/p.name
            if target.exists():
                if sha256(target)!=sha256(p):raise ValueError('Baseline copy changed')
            else:shutil.copyfile(p,target)
    reports=json.loads((out/'completed.json').read_text())['reports']
    for report in reports:
        if report['data_identity']!=data.identity:raise ValueError('Baseline feature identity changed')
    return reports


def run(inputs,protocol_path,search_lock,output,baseline_cache=None):
    for profile in ('stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'):
        require_model_execution('training',profile=profile);require_model_execution('inference',profile=profile)
    record=require_record();protocol=json.loads(Path(protocol_path).read_text());lock=json.loads(Path(search_lock).read_text())
    if not lock['complete'] or lock['test_used'] or lock['identity']['protocol_sha256']!=sha256(protocol_path):raise ValueError('Invalid selection-only configuration lock')
    for name in ('optimized_stage12_model.py','optimized_stage12_data.py'):
        if sha256(Path(__file__).with_name(name))!=lock['identity']['code_sha256'][name]:raise ValueError('Locked model/data implementation changed')
    torch.set_num_threads(protocol['CPU_threads']);out=Path(output)
    identity={'training_record':record,'protocol_sha256':sha256(protocol_path),'configuration_lock_sha256':sha256(search_lock),'baseline_cache_sha256':None if baseline_cache is None else sha256(Path(baseline_cache)/'checkpoint.json'),
        'inputs':{fold:sha256(Path(inputs)/fold/'manifest.json') for fold in protocol['search_folds']},
        'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('run_optimized_stage12_final.py','run_optimized_stage12_search.py','optimized_stage12_model.py','optimized_stage12_data.py','training_journal.py','research_model.py','probability_calibration.py','run_stage12_experiments.py','model_execution_policy.py')},
        'scope':'expanded_candidate500_price_peer_locked_historical_evaluation_not_formal_market_or_Qwen'}
    if not out.exists():new_private_directory(out)
    checkpoint=out/'checkpoint.json'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        if state['identity']!=identity:raise ValueError('Final resume identity changed')
    else:state={'complete':False,'identity':identity,'completed_training_folds':{},'completed_folds':{},'active':None,'started_at_unix':time.time()};atomic_json(checkpoint,state)
    # Lock ALL training/epochs/baselines before reporting ANY historical test fold.
    for fold in protocol['search_folds']:
        foldout=out/fold
        if fold in state['completed_training_folds']:
            for rel,h in state['completed_training_folds'][fold]['files_sha256'].items():
                if sha256(foldout/rel)!=h:raise ValueError('Completed training fold changed')
            continue
        foldout.mkdir(exist_ok=True);data=OptimizedFold(Path(inputs)/fold,allow_test=False)
        if data.n!=protocol['expanded_cohort_size']:raise ValueError('Wrong expanded cohort size')
        groups={}
        for family,config in lock['selected_configs'].items():
            state['active']={'fold':fold,'phase':'five_seed_training','family':family};atomic_json(checkpoint,state)
            groups[family]=train_group(data,config,protocol,foldout/family,{**identity,**data.identity,'family':family,'config':config})
        baselineout=foldout/'baselines';baseline_reports=load_baselines(data,protocol,baselineout,baseline_cache,fold)
        if not all(r['complete'] for r in baseline_reports):raise ValueError('Final baseline numerical fit incomplete')
        choices={family:{'epoch':report['selected_epoch'],'five_seed_selection_AP':report['selected_five_seed_mean_AP'],'group_report_sha256':sha256(foldout/family/'group_report.json')} for family,report in groups.items()}
        atomic_json(foldout/'epoch_and_baseline_lock.json',{'choices':choices,'baseline_report_sha256':sha256(baselineout/'completed.json'),'test_used':False})
        state['completed_training_folds'][fold]={'files_sha256':{str(p.relative_to(foldout)):sha256(p) for p in foldout.rglob('*') if p.is_file()}}
        state['active']=None;atomic_json(checkpoint,state)
    if list(state['completed_training_folds'])!=protocol['search_folds']:raise ValueError('All folds must be locked before test')
    atomic_json(out/'all_training_locked_before_test.json',{'identity':identity,'training_folds':state['completed_training_folds'],'test_used':False})
    reports=[]
    for fold in protocol['search_folds']:
        foldout=out/fold
        if fold in state['completed_folds']:
            for rel,h in state['completed_folds'][fold]['files_sha256'].items():
                if sha256(foldout/rel)!=h:raise ValueError('Completed final fold changed')
            reports.extend(json.loads((foldout/'reports.json').read_text()));continue
        groups={family:json.loads((foldout/family/'group_report.json').read_text()) for family in lock['selected_configs']}
        baselineout=foldout/'baselines';baseline_reports=json.loads((baselineout/'completed.json').read_text())['reports']
        data=OptimizedFold(Path(inputs)/fold,allow_test=True);fold_reports=[];batch_size=protocol['date_batch_size_expanded']
        for family,config in lock['selected_configs'].items():
            selected=groups[family]['selected_epoch']
            for seed in protocol['final_seeds']:
                root=foldout/family/f'seed_{seed}'
                if (root/'report.json').exists():
                    old=json.loads((root/'report.json').read_text())
                    if old['identity']!=identity:raise ValueError('Saved final report identity changed')
                    for name,h in old['files_sha256'].items():
                        if sha256(root/name)!=h:raise ValueError('Saved final prediction changed')
                    fold_reports.append(old);continue
                model=EnrichedPriceRelation(config);weights=foldout/family/f'epoch_{selected}_seed_{seed}.pt';model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
                cal=infer_final(model,data,'calibration',batch_size);raw=infer_final(model,data,'test',batch_size)
                fold_reports.append(calibrate_and_report(cal,raw,data,root,{'model':family,'config':config,'seed':seed,'selected_epoch':selected,'identity':identity,'weights_sha256':sha256(weights)}))
        for baseline in baseline_reports:
            name=baseline['model'];root=baselineout/name
            if (root/'report.json').exists():
                old=json.loads((root/'report.json').read_text())
                if old['identity']!=identity:raise ValueError('Saved baseline final identity changed')
                for rel,h in old['files_sha256'].items():
                    if sha256(root/rel)!=h:raise ValueError('Saved baseline prediction changed')
                fold_reports.append(old);continue
            model=joblib.load(baselineout/(name+'_model.joblib'));frames={}
            for role in ('calibration','test'):
                require_model_execution('inference',profile='stage12_candidate_baselines')
                x=raw_summary(data,role) if name.endswith('70') else data.table(role)
                frames[role]=prediction_frame(data.frame_metadata(role),model.predict_proba(x))
            fold_reports.append(calibrate_and_report(frames['calibration'],frames['test'],data,root,{'model':name,'seed':42,'selected_settings':baseline['selected_settings'],'identity':identity,'weights_sha256':baseline['model_sha256']}))
        atomic_json(foldout/'reports.json',fold_reports);reports.extend(fold_reports)
        state['completed_folds'][fold]={'neural_runs':len(lock['selected_configs'])*len(protocol['final_seeds']),'baseline_runs':len(baseline_reports),'files_sha256':{str(p.relative_to(foldout)):sha256(p) for p in foldout.rglob('*') if p.is_file()}};state['active']=None;atomic_json(checkpoint,state)
    rows=[]
    for r in reports:
        for scope,key in [('all500','test_metrics'),('original100','original100_test_metrics'),('additional400','additional_stock_test_metrics')]:
            if r[key] is not None:rows.append({'fold':r['fold'],'model':r['model'],'seed':r['seed'],'scope':scope,**r[key]})
    pd.DataFrame(rows).to_csv(out/'per_seed_metrics.csv',index=False)
    summary=pd.DataFrame(rows).groupby(['model','scope','fold']).mean(numeric_only=True).groupby(['model','scope']).mean(numeric_only=True).reset_index();summary.to_csv(out/'equal_fold_metrics.csv',index=False)
    state.update(complete=True,active=None,elapsed_seconds=time.time()-state['started_at_unix']);atomic_json(checkpoint,state)
    print(json.dumps({'stage':'expanded500_all_complete','neural_runs':len(lock['selected_configs'])*len(protocol['final_seeds'])*len(protocol['search_folds']),'baseline_runs':12,'elapsed_seconds':state['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--search-lock',type=Path);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--baseline-cache',type=Path);p.add_argument('--baselines-only',action='store_true')
    a=p.parse_args()
    if a.baselines_only:baseline_only(a.inputs,a.protocol,a.output_dir)
    else:
        if a.search_lock is None:p.error('--search-lock required for neural final training')
        run(a.inputs,a.protocol,a.search_lock,a.output_dir,a.baseline_cache)
