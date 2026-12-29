"""Independent saved validation-probability audit, never model inference/test access."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from evaluate_stage12_results import digest,save,check_hashes


def probabilities(path):
    with np.load(path,allow_pickle=False) as z:
        p=z['probability'].copy()
        if 'candidate_graph_available' in z.files:
            a=z['candidate_graph_available'];w=z['raw_graph_weight']
            if not np.isin(a,[0,1]).all() or not np.isfinite(w).all() or (w<0).any() or (w>a+1e-6).any():raise ValueError('Invalid graph metadata')
    if p.ndim!=2 or p.shape[1]!=4 or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.allclose(p.sum(1),1,atol=1e-6):raise ValueError('Invalid saved validation probabilities')
    return p


def ap(p,labels):
    known=labels>=0
    if len(p)!=len(labels):raise ValueError('Validation prediction membership count differs')
    return float(average_precision_score(labels[known]>=2,p[known,2:].sum(1)))


def verify(inputs,search,baseline500,output):
    inputs=Path(inputs);search=Path(search);baseline500=Path(baseline500);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite selection verification')
    cp=json.loads((search/'checkpoint.json').read_text());lock=json.loads((search/'configuration_lock.json').read_text())
    if not cp['complete'] or not lock['complete'] or lock['test_used']:raise ValueError('Completed selection-only search required')
    neural=[];baselines=[]
    for fold in lock['identity']['input_manifests']:
        root=search/fold;check_hashes(root,cp['completed_folds'][fold]['files_sha256'])
        metadata=json.loads((inputs/fold/'selection/metadata.json').read_text());y=np.asarray([r['label_bin'] for r in metadata]);reports=json.loads((root/'reports.json').read_text())
        for report in reports:
            modelroot=root/report['config']['id'];history=json.loads((modelroot/'history.json').read_text())
            if report['calibration_or_test_inferred'] or report['formal_graph_accepted'] or report['epochs_completed']!=len(history):raise ValueError('Search scope/history changed')
            values=[]
            for h in history:
                path=modelroot/f"selection_epoch_{h['epoch']}.npz"
                if digest(path)!=h['selection_sha256']:raise ValueError('Selection file changed')
                value=ap(probabilities(path),y)
                if not np.isclose(value,h['selection_AP_loss_5pct'],atol=1e-10,rtol=0):raise ValueError('Independent selection AP differs')
                values.append(value)
            best=max(range(len(values)),key=lambda i:(values[i],-i))
            if best+1!=report['best_epoch'] or not np.isclose(values[best],report['best_selection_AP_loss_5pct'],atol=1e-10,rtol=0):raise ValueError('Best epoch differs')
            if digest(modelroot/'best.pt')!=report['best_weights_sha256']:raise ValueError('Best weights changed')
            neural.append({'fold':fold,'model':report['config']['id'],'family':report['config']['family'],'selection_AP':values[best],'epochs':len(history)})
        for name in ('logit_summary70','logit_summary205','lightgbm_summary205'):
            path=root/'baselines'/(name+'_report.json');report=json.loads(path.read_text());p=root/'baselines'/(name+'_selection.npz')
            if not report['complete'] or report['test_or_calibration_inferred'] or digest(p)!=report['selection_sha256']:raise ValueError('Invalid baseline validation evidence')
            value=ap(probabilities(p),y)
            if not np.isclose(value,report['selection_AP'],atol=1e-10,rtol=0):raise ValueError('Baseline selection AP differs')
            baselines.append({'cohort':100,'fold':fold,'model':name,'selection_AP':value})
    means={name:float(np.mean([r['selection_AP'] for r in neural if r['model']==name])) for name in lock['all_equal_fold_selection_AP']}
    for name,value in means.items():
        if not np.isclose(value,lock['all_equal_fold_selection_AP'][name],atol=1e-10,rtol=0):raise ValueError('Equal-fold configuration means differ')
    for family,config in lock['selected_configs'].items():
        eligible=[r['model'] for r in neural if r['family']==family]
        if means[config['id']]!=max(means[k] for k in eligible):raise ValueError('Configuration not selection maximum')
    bcp=json.loads((baseline500/'checkpoint.json').read_text())
    if not bcp['complete']:raise ValueError('Expanded baseline search incomplete')
    for fold,hashes in bcp['completed_folds'].items():
        check_hashes(baseline500/fold,hashes);data=Path(inputs).parent/'input500-v1'/fold
        if digest(data/'manifest.json')!=bcp['identity']['input_manifests'][fold]:raise ValueError('Expanded input changed')
        y=np.asarray([r['label_bin'] for r in json.loads((data/'selection/metadata.json').read_text())])
        for name in ('logit_summary70','logit_summary205','lightgbm_summary205'):
            root=baseline500/fold/'baselines';report=json.loads((root/(name+'_report.json')).read_text());p=root/(name+'_selection.npz');value=ap(probabilities(p),y)
            if not report['complete'] or report['test_or_calibration_inferred'] or digest(p)!=report['selection_sha256'] or not np.isclose(value,report['selection_AP'],atol=1e-10,rtol=0):raise ValueError('Expanded baseline differs')
            if digest(root/(name+'_model.joblib'))!=report['model_sha256']:raise ValueError('Expanded baseline weights changed')
            baselines.append({'cohort':500,'fold':fold,'model':name,'selection_AP':value})
    result={'complete':True,'neural_validation_runs_verified':len(neural),'baseline_validation_models_verified':len(baselines),
        'scope':'independent_validation_only_NOT_test_improvement','neural':neural,'baselines':baselines,'equal_fold_neural_AP':means,
        'selected_configs':lock['selected_configs'],'search_lock_sha256':digest(search/'configuration_lock.json'),'source_code_sha256':digest(__file__),
        'model_inference_or_training_performed':False,'test_or_calibration_used':False}
    save(out,result);print(json.dumps({'validation_neural_runs_verified':len(neural),'baseline_models_verified':len(baselines),'test_used':False}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--search',type=Path,required=True);p.add_argument('--baseline500',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();verify(a.inputs,a.search,a.baseline500,a.output)
