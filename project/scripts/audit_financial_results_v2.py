"""Strict v2 audit of EXISTING artifacts only; no model loading/training/prediction."""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluation_contract_v2 import MatrixSpec,validate_reports,validate_groups,validate_bootstrap_part
from execution_contract_v2 import sha
from evaluate_stage12_results import check_hashes


def audit(root,protocol_path,old_root,deep=False):
    root=Path(root);e=root/'experiments-v1';o=root/'independent-segmented-v1';p=json.loads(Path(protocol_path).read_text());d=json.loads((o/'independent_evaluation.json').read_text());cp=json.loads((e/'checkpoint.json').read_text());lock=json.loads((e/'all_training_locked_before_test.json').read_text())
    if d.get('complete') is not True or cp.get('complete') is not True or lock['test_used'] is not False or lock['identity']!=d['identity'] or cp['identity']!=d['identity']:raise ValueError('Missing or inconsistent global completion/lock')
    spec=MatrixSpec(tuple(p['folds']),tuple(p['neural_variants']),tuple(p['seeds']),tuple(p['tree_variants'])+('old_lightgbm_summary205','old_logit_summary70'),p['tree_seed'],p['bootstrap']['repeats']);reports=[];groups=[];search_keys=set()
    for fold in p['folds']:
        if fold not in cp['completed_folds'] or fold not in lock['training_folds']:raise ValueError('Missing fold in global lock')
        check_hashes(e/fold,cp['completed_folds'][fold]);current=json.loads((e/fold/'reports.json').read_text())
        for report in json.loads((e/fold/'search_reports.json').read_text()):
            key=(fold,report['config']['family'],report['config']['learning_rate'])
            if key in search_keys or report['complete'] is not True or report['seeds']!=[p['search_seed']] or report['calibration_or_test_used_to_select'] is not False:raise ValueError('Invalid or duplicate original search')
            search_keys.add(key)
        for report in current:
            rr=e/fold/report['model']/f"seed_{report['seed']}" if report['model'] in p['neural_variants'] else e/fold/'baselines'/report['model'];check_hashes(rr,report['files_sha256']);reports.append(report)
        for name in ('lightgbm_summary205','logit_summary70'):
            rr=Path(old_root)/fold/'baselines'/name;report=json.loads((rr/'report.json').read_text());check_hashes(rr,report['files_sha256']);reports.append({**report,'model':'old_'+name})
        for model in p['neural_variants']:
            g=json.loads((e/fold/model/'group_report.json').read_text());check_hashes(e/fold/model,g['files_sha256']);groups.append({**g,'fold':fold,'model':model})
        manifest=root/'inputs-v1'/fold/'manifest.json'
        if sha(manifest)!=d['identity']['inputs'][fold]:raise ValueError('Input manifest identity changed')
        if deep:
            m=json.loads(manifest.read_text())
            for role,info in m['roles'].items():check_hashes(manifest.parent/role,info['files_sha256'])
            old=Path(m['old_inputs'])
            if sha(old/'manifest.json')!=m['old_manifest_sha256']:raise ValueError('Base input manifest changed')
            om=json.loads((old/'manifest.json').read_text())
            for role,info in om['roles'].items():check_hashes(old/role,info['files_sha256'])
    expected_search={(f,m,lr) for f in p['folds'] for m in p['neural_variants'] for lr in p['learning_rates']}
    if search_keys!=expected_search:raise ValueError('Incomplete original selection matrix')
    counts=validate_reports(reports,spec);group_count=validate_groups(groups,spec);parts=0
    for scope in ('all500','additional400'):
        for block in p['bootstrap']['blocks']:
            for fold in p['folds']:
                rr=o/'bootstrap-parts'/scope/f'block_{block}'/fold;part=json.loads((rr/'state.json').read_text());check_hashes(rr,part['files_sha256']);arrays={key:np.load(rr/name,allow_pickle=False) for key,name in part['models'].items()};validate_bootstrap_part(part,arrays,spec,d['identity'],fold,scope,block);parts+=1
    math=cp['identity']['original_execution_identity']['code_sha256'];repo=Path(__file__).resolve().parents[2]
    for name,h in math.items():
        if name=='training_journal.py':continue  # Registry changed for the explicitly new segmented execution; historical copy is retained.
        if sha(repo/'project/scripts'/name)!=h:raise ValueError('Original mathematical dependency changed')
    return {'complete':True,'strict_matrix':counts,'group_count':group_count,'selection_runs':len(search_keys),'bootstrap_parts':parts,'replicates_per_part':spec.repeats,'deep_inputs_checked':deep,'original_result_sha256':sha(o/'independent_evaluation.json'),'old_results_not_rewritten':True,'no_model_training_loading_or_inference':True,'historical_not_prospective_confirmation':True}


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',required=True);a.add_argument('--protocol',required=True);a.add_argument('--old-root',required=True);a.add_argument('--deep',action='store_true');a.add_argument('--output',required=True);args=a.parse_args();result=audit(args.root,args.protocol,args.old_root,args.deep);out=Path(args.output)
    if out.exists():raise FileExistsError('Do not replace an audit attempt')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps(result))
