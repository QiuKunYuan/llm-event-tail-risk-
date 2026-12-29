"""Versioned bounded trainer with generation checkpoints; not run by code audits."""
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from checkpoint_store_v2 import CheckpointStore,atomic_json,digest
from financial_relation_stage12_model import FinancialSpillover,training_loss
from run_financial_relation_stage12 import inference
from run_optimized_stage12_search import chunks
from run_candidate_cpu_baselines import atomic_torch
from model_execution_policy import require_model_execution


def train_group(data,config,protocol,root,identity,deadline,record):
    require_model_execution('training',profile='stage12_candidate_graph' if config['family']=='relation' else 'stage12_candidate_price')
    seeds=protocol['seeds'];models=[];optimizers=[];schedulers=[];rngs=[]
    for seed in seeds:
        torch.manual_seed(seed);model=FinancialSpillover(config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=protocol['weight_decay']);models.append(model);optimizers.append(optimizer);schedulers.append(torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-5));rngs.append(torch.get_rng_state())
    store=CheckpointStore(root/'checkpoints-v2',identity);state={'epoch':0,'seed':0,'batch':0,'sum_loss':0.,'targets':0,'history':{str(s):[] for s in seeds},'best_AP':-1.,'best_epoch':0,'stale':0,'records':[]}
    loaded=store.load()
    if loaded:
        path,_=loaded;saved=torch.load(path,map_location='cpu',weights_only=True);state=saved['state'];rngs=saved['rngs']
        for i in range(len(seeds)):models[i].load_state_dict(saved['models'][i]);optimizers[i].load_state_dict(saved['optimizers'][i]);schedulers[i].load_state_dict(saved['schedulers'][i])
        for seed in seeds:
            for h in state['history'][str(seed)]:
                if digest(root/f"epoch_{h['epoch']}_seed_{seed}.pt")!=h['weights_sha256'] or digest(root/f"selection_epoch_{h['epoch']}_seed_{seed}.npz")!=h['selection_sha256']:raise ValueError('Committed history changed')
    if record not in state['records']:state['records'].append(record)
    def save():
        payload={'models':[m.state_dict() for m in models],'optimizers':[o.state_dict() for o in optimizers],'schedulers':[s.state_dict() for s in schedulers],'rngs':rngs,'state':state}
        store.publish(lambda path:atomic_torch(path,payload),{'epoch':state['epoch'],'seed':state['seed'],'batch':state['batch']})
    def paused():
        save();return {'complete':False,'reason':'safe_wall_boundary','epoch':state['epoch'],'seed':state['seed'],'batch':state['batch']}
    y=np.asarray([m['label_bin'] for m in data.frame_metadata('selection')]);known=y>=0;size=protocol['date_batch_size']
    while state['epoch']<protocol['max_epochs']:
        if state['epoch']>=protocol['min_epochs'] and state['stale']>=protocol['patience']:break
        epoch=state['epoch']
        for i in range(state['seed'],len(seeds)):
            if time.monotonic()>=deadline:return paused()
            seed=seeds[i];model=models[i];optimizer=optimizers[i];torch.set_rng_state(rngs[i]);model.train();order=np.random.default_rng(seed+1009*epoch).permutation(data.days('train')).tolist();batches=list(chunks(order,size))
            for j in range(state['batch'],len(batches)):
                if time.monotonic()>=deadline:rngs[i]=torch.get_rng_state();return paused()
                b=data.batch(batches[j],'train',model.graph_enabled);selected=b['member']&(b['label']>=0)
                if selected.any():
                    optimizer.zero_grad(set_to_none=True);o=model(b);loss,_=training_loss(o['probability'][selected],b['label'][selected],config)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite objective')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['gradient_clip']);optimizer.step();n=int(selected.sum());state['sum_loss']+=float(loss.detach())*n;state['targets']+=n
                state['batch']=j+1;rngs[i]=torch.get_rng_state()
                if j%25==0 or j+1==len(batches):save()
            if time.monotonic()>=deadline:return paused()
            p=inference(model,data,'selection',size);ap=float(average_precision_score(y[known]>=2,p['probability'][known,2:].sum(1)));weight=root/f'epoch_{epoch+1}_seed_{seed}.pt';pred=root/f'selection_epoch_{epoch+1}_seed_{seed}.npz';atomic_torch(weight,model.state_dict());np.savez_compressed(pred,**p)
            state['history'][str(seed)].append({'epoch':epoch+1,'selection_AP_loss_5pct':ap,'weights_sha256':digest(weight),'selection_sha256':digest(pred),'train_objective':state['sum_loss']/max(state['targets'],1)});state.update(seed=i+1,batch=0,sum_loss=0.,targets=0);rngs[i]=torch.get_rng_state();save()
        mean=float(np.mean([state['history'][str(s)][epoch]['selection_AP_loss_5pct'] for s in seeds]));previous=state['best_AP']
        if mean>previous:state['best_AP']=mean;state['best_epoch']=epoch+1
        state['stale']=0 if mean>previous+protocol['minimum_progress'] else state['stale']+1
        for scheduler in schedulers:scheduler.step(mean)
        state.update(epoch=epoch+1,seed=0,batch=0);save()
    report={'schema':'bounded-group-v2','complete':True,'identity':identity,'config':config,'seeds':seeds,'epochs_completed':state['epoch'],'selected_epoch':state['best_epoch'],'seed_history':state['history'],'records':state['records'],'test_used_to_select':False,'new_version_not_v1_checkpoint':True};atomic_json(root/'group_report_v2.json',report);return report
