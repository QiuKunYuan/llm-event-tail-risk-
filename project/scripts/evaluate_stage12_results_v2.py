"""Versioned empty/unknown-safe metrics; known-outcome v1 numbers stay unchanged."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate_stage12_results import metrics as metrics_v1

BINS=[f'prob_bin_{i}' for i in range(4)]
RISKS={'p_loss':1,'p_loss_5pct':2,'p_loss_10pct':3}


def validated_frame(frame):
    required={'date','stock_code','label_bin',*BINS}
    if not required<=set(frame.columns):raise ValueError('Missing probability/member columns')
    f=frame.copy();y=f.label_bin
    if pd.api.types.is_bool_dtype(y.dtype) or not y.isin([-1,0,1,2,3]).all() or f[['date','stock_code']].isna().any().any() or f.duplicated(['date','stock_code']).any():raise ValueError('Invalid label/member schema')
    p=f[BINS].to_numpy(float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.allclose(p.sum(1),1,atol=1e-6,rtol=0):raise ValueError('Invalid four-bin probability')
    values={'p_loss':1-p[:,0],'p_loss_5pct':p[:,2:].sum(1),'p_loss_10pct':p[:,3]}
    for name,value in values.items():
        if name in f and not np.allclose(f[name],value,atol=1e-7,rtol=0):raise ValueError('Non-nested/inconsistent risk score')
        f[name]=value
    return f


def undefined_risk(f,column,threshold):
    n=len(f);selected=sum(max(1,int(np.ceil(len(g)*.1))) for _,g in f.groupby('date'))
    return {'AP':None,'ROC_AUC':None,'Brier':None,'binary_NLL':None,'ECE_10_bins':None,
            'prediction_members':n,'known_outcomes':0,'unknown_outcomes':n,'known_positives':0,
            'known_prevalence':None,'expected_member_fraction':float(f[column].mean()) if n else None,
            'realized_member_fraction_bounds':[0.,1.] if n else None,'threshold':threshold,
            'precision':None,'recall':None,'FNR':None,'false_positive_count':0 if threshold is not None else None,
            'unknown_alert_count':int((f[column]>=threshold).sum()) if threshold is not None else None,
            'daily_Top10_precision':None,'daily_Top10_recall':None,
            'Top10_selected_from_all_prediction_members':selected,'Top10_selected_unknown':selected,
            'Top10_pooled_precision_bounds':[0.,1.] if selected else None}


def metrics(frame,threshold=None):
    if threshold is not None and (not np.isfinite(threshold) or not 0<=threshold<=1):raise ValueError('Invalid frozen alert threshold')
    f=validated_frame(frame);known=f.label_bin>=0
    if known.any():
        out=metrics_v1(f,threshold)
        for name,cut in RISKS.items():
            y=f.loc[known,'label_bin'].to_numpy()>=cut
            out['risks'][name]['ROC_AUC']=float(roc_auc_score(y,f.loc[known,name])) if len(np.unique(y))==2 else None
        return out
    out={'four_bin_NLL':None,'four_bin_Brier':None,
         'risks':{name:undefined_risk(f,name,threshold if cut==2 else None) for name,cut in RISKS.items()}}
    if 'candidate_graph_available' in f:
        a=f.candidate_graph_available.to_numpy();w=f.raw_candidate_graph_weight.to_numpy()
        if not np.isin(a,[0.,1.]).all() or not np.isfinite(w).all() or ((w<0)|(w>a+1e-6)).any():raise ValueError('Invalid graph weight')
        out.update(candidate_graph_available_fraction=float(a.mean()) if len(a) else None,raw_mean_graph_weight=float(w.mean()) if len(w) else None)
    return out
