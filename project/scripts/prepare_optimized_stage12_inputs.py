"""Prepare versioned optimized price inputs only; no model execution."""
import argparse
import json
from pathlib import Path
from optimized_stage12_data import prepare_fold
from frozen_event_cache_io import atomic_json
from validation_io import sha256,new_private_directory


def prepare(workspace,relations,output,folds):
    out=Path(output)
    if not out.exists():new_private_directory(out)
    identity={'relations_sha256':sha256(Path(relations)/'manifest.json'),'folds':list(folds),
        'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('prepare_optimized_stage12_inputs.py','optimized_stage12_data.py')}}
    statepath=out/'checkpoint.json'
    if statepath.exists():
        state=json.loads(statepath.read_text())
        if state['identity']!=identity:raise ValueError('Preparation identity changed')
    else:state={'complete':False,'identity':identity,'folds':{}}
    for fold in folds:
        if fold in state['folds']:
            if sha256(out/fold/'manifest.json')!=state['folds'][fold]:raise ValueError('Prepared fold changed')
            continue
        prepare_fold(Path(workspace)/'清洗数据'/f'actual-loss-fold-{fold}-v1',relations,out/fold)
        state['folds'][fold]=sha256(out/fold/'manifest.json');atomic_json(statepath,state)
    state['complete']=True;atomic_json(statepath,state)
    print(json.dumps({'stage':'all_prepared','folds':folds,'cohort_size':json.loads((out/folds[0]/'manifest.json').read_text())['cohort_size']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--relations',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--folds',nargs='+',default=['2021','2022','2023','2024-partial']);a=p.parse_args();prepare(a.workspace,a.relations,a.output_dir,a.folds)
