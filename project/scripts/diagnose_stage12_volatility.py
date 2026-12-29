"""Analytic price-risk mechanism diagnostic, train/selection only, NO training.

This is a transparent reference score, not the performance of the neural method.
All variants are reported, never chosen with test outcomes. No Qwen/GPU/model load.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.metrics import average_precision_score
from model_execution_policy import require_model_execution
from validation_io import sha256,new_private_directory
from frozen_event_cache_io import atomic_json


def diagnose(inputs,output):
    require_model_execution('inference',profile='stage12_candidate_baselines')
    out=new_private_directory(output);rows=[]
    for fold in ('2021','2022','2023','2024-partial'):
        root=Path(inputs)/fold;m=json.loads((root/'manifest.json').read_text());role='selection'
        for name in ('x.npy','member.npy','label.npy'):
            if sha256(root/role/name)!=m['roles'][role]['files_sha256'][name]:raise ValueError('Diagnostic input changed')
        x=np.load(root/role/'x.npy',mmap_mode='r',allow_pickle=False);member=np.load(root/role/'member.npy',mmap_mode='r',allow_pickle=False);y=np.load(root/role/'label.npy',mmap_mode='r',allow_pickle=False)
        known=member&(y>=0);yy=np.asarray(y[known])>=2
        vol20=np.asarray(x[:,:,98])[known];vol60=np.asarray(x[:,:,107])[known]
        for name,vol in [('past_vol20',vol20),('past_vol60',vol60),('max_vol20_60',np.maximum(vol20,vol60))]:
            scale=np.sqrt(5)*np.log1p(np.clip(vol,.004,.2));z=np.log(.95)/scale
            probability=.925*ndtr(z)+.075*ndtr(z/2.6)
            ap=float(average_precision_score(yy,probability));rows.append({'fold':fold,'model':name,'cohort':m['cohort_size'],'selection_AP_loss_5pct':ap,'known_selection':len(yy),
                'past_volatility_only_no_fitted_weights':True,'test_used':False,'source_manifest_sha256':sha256(root/'manifest.json')})
    import pandas as pd
    pd.DataFrame(rows).to_csv(out/'per_fold_selection.csv',index=False)
    means={name:float(np.mean([r['selection_AP_loss_5pct'] for r in rows if r['model']==name])) for name in ('past_vol20','past_vol60','max_vol20_60')}
    atomic_json(out/'diagnostic.json',{'complete':True,'scope':'analytic_price_volatility_selection_diagnostic_not_neural_training_result','rows':rows,'equal_fold_selection_AP':means,
        'optimizer_steps':0,'test_inference_or_labels_used':False,'ordinary_loss_probability_not_assessed':True,'code_sha256':sha256(__file__)})
    print(json.dumps({'stage':'analytic_volatility_diagnostic_complete','cohort':m['cohort_size'],'equal_fold_selection_AP':means,'optimizer_steps':0,'test_used':False}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();diagnose(a.inputs,a.output_dir)
