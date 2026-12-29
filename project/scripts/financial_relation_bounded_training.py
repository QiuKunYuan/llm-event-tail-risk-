"""Checkpoint-boundary wall limits, unchanged financial model/loss/epoch budget."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from financial_relation_stage12_model import FinancialSpillover,training_loss
from run_financial_relation_stage12 import inference
from run_optimized_stage12_search import chunks
from run_candidate_cpu_baselines import atomic_torch
from model_execution_policy import require_model_execution
from frozen_event_cache_io import atomic_json
from validation_io import sha256


def expired(deadline):return time.monotonic()>=deadline


def train_group(data,config,protocol,seeds,out,identity,deadline,record):
    require_model_execution('training',profile='stage12_candidate_graph' if config['family']=='relation' else 'stage12_candidate_price')
    out.mkdir(exist_ok=True);report_path=out/'group_report.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if report['identity']!=identity or not report['complete']:raise ValueError('Completed bounded group identity changed')
        for rel,h in report['files_sha256'].items():
            if sha256(out/rel)!=h:raise ValueError('Completed bounded group artifact changed')
        return report
    models=[];optimizers=[];schedulers=[];rngs=[]
    for seed in seeds:
        torch.manual_seed(seed);model=FinancialSpillover(config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=protocol['weight_decay'])
        models.append(model);optimizers.append(optimizer);schedulers.append(torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-5));rngs.append(torch.get_rng_state())
    cp=out/'checkpoint.pt';side=out/'checkpoint.json';state={'epoch':0,'next_seed':0,'next_batch':0,'sum_loss':0.,'targets':0,'steps':[0]*len(seeds),'history':{str(s):[] for s in seeds},'group_history':[],'best_AP':-1.,'best_epoch':0,'stale':0};records=[]
    if cp.exists():
        meta=json.loads(side.read_text())
        if meta['identity']!=identity or sha256(cp)!=meta['sha256']:raise ValueError('Bounded checkpoint changed')
        saved=torch.load(cp,map_location='cpu',weights_only=True);state=saved['state'];rngs=saved['rngs'];records=meta['segment_records']
        for i in range(len(seeds)):models[i].load_state_dict(saved['models'][i]);optimizers[i].load_state_dict(saved['optimizers'][i]);schedulers[i].load_state_dict(saved['schedulers'][i])
        for seed in seeds:
            for h in state['history'][str(seed)]:
                if sha256(out/f"epoch_{h['epoch']}_seed_{seed}.pt")!=h['weights_sha256'] or sha256(out/f"selection_epoch_{h['epoch']}_seed_{seed}.npz")!=h['selection_sha256']:raise ValueError('Bounded selection history changed')
    if record not in records:records.append(record)
    def save():
        atomic_torch(cp,{'models':[m.state_dict() for m in models],'optimizers':[o.state_dict() for o in optimizers],'schedulers':[s.state_dict() for s in schedulers],'rngs':rngs,'state':state});atomic_json(side,{'identity':identity,'sha256':sha256(cp),'state':state,'segment_records':records})
    def pause():
        save();return {'complete':False,'reason':'normal_wall_budget_checkpoint_boundary','epoch':state['epoch'],'next_seed':state['next_seed'],'next_batch':state['next_batch'],'steps':state['steps']}
    y=np.asarray([m['label_bin'] for m in data.frame_metadata('selection')]);known=y>=0;size=protocol['date_batch_size']
    while state['epoch']<protocol['max_epochs']:
        if state['epoch']>=protocol['min_epochs'] and state['stale']>=protocol['patience']:break
        epoch=state['epoch']
        for i in range(state['next_seed'],len(seeds)):
            if expired(deadline):return pause()
            seed=seeds[i];model=models[i];optimizer=optimizers[i];torch.set_rng_state(rngs[i]);model.train();order=np.random.default_rng(seed+1009*epoch).permutation(data.days('train')).tolist();batches=list(chunks(order,size))
            for j in range(state['next_batch'],len(batches)):
                if expired(deadline):rngs[i]=torch.get_rng_state();return pause()
                b=data.batch(batches[j],'train',model.graph_enabled);selected=b['member']&(b['label']>=0)
                if selected.any():
                    optimizer.zero_grad(set_to_none=True);o=model(b);loss,_=training_loss(o['probability'][selected],b['label'][selected],config)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite bounded training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['gradient_clip']);optimizer.step();n=int(selected.sum());state['sum_loss']+=float(loss.detach())*n;state['targets']+=n;state['steps'][i]+=1
                state['next_batch']=j+1;rngs[i]=torch.get_rng_state()
                if j%25==0 or j+1==len(batches):save()
            pred=inference(model,data,'selection',size);ap=float(average_precision_score(y[known]>=2,pred['probability'][known,2:].sum(1)));weights=out/f'epoch_{epoch+1}_seed_{seed}.pt';path=out/f'selection_epoch_{epoch+1}_seed_{seed}.npz';atomic_torch(weights,model.state_dict());np.savez_compressed(path,**pred)
            entry={'epoch':epoch+1,'train_objective':state['sum_loss']/max(1,state['targets']),'selection_AP_loss_5pct':ap,'optimizer_steps':state['steps'][i],'learning_rate':optimizer.param_groups[0]['lr'],'weights_sha256':sha256(weights),'selection_sha256':sha256(path)}
            state['history'][str(seed)].append(entry);state.update(next_seed=i+1,next_batch=0,sum_loss=0.,targets=0);rngs[i]=torch.get_rng_state();save()
        mean=float(np.mean([state['history'][str(s)][epoch]['selection_AP_loss_5pct'] for s in seeds]));previous=state['best_AP']
        if mean>previous:state['best_AP']=mean;state['best_epoch']=epoch+1
        state['stale']=0 if mean>previous+protocol['minimum_progress'] else state['stale']+1;state['group_history'].append({'epoch':epoch+1,'mean_selection_AP':mean})
        for scheduler in schedulers:scheduler.step(mean)
        state.update(epoch=epoch+1,next_seed=0,next_batch=0);save()
    selected=state['best_epoch'];report={'complete':True,'identity':identity,'config':config,'seeds':seeds,'epochs_completed':state['epoch'],'selected_epoch':selected,'selected_mean_AP':state['best_AP'],'seed_history':state['history'],'group_history':state['group_history'],'segment_records':records,'calibration_or_test_used_to_select':False,'formal_graph_accepted':False,'files_sha256':{name:sha256(out/name) for s in seeds for name in (f'epoch_{selected}_seed_{s}.pt',f'selection_epoch_{selected}_seed_{s}.npz')}}
    atomic_json(report_path,report);return report
