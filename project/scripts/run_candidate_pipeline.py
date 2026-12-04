"""Resumable CPU candidate pipeline; never optimizes a financial model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from validation_io import REPO, fingerprints, sha256, unchanged

STAGES = ('panel', 'index', 'verification')


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def stage_command(stage, returns, calendar, protocol, directory, completed):
    scripts = Path(__file__).resolve().parent
    common = [sys.executable, '-u']
    if stage == 'panel':
        return common + [str(scripts/'build_loss_panel.py'), '--returns', str(returns), '--calendar', str(calendar), '--output-dir', str(directory)]
    if stage == 'index':
        return common + [str(scripts/'build_loss_index.py'), '--panel-dir', completed['panel']['directory'], '--calendar', str(calendar), '--protocol', str(protocol), '--output-dir', str(directory)]
    return common + [str(scripts/'verify_loss_index.py'), '--returns', str(returns), '--panel-dir', completed['panel']['directory'], '--index-dir', completed['index']['directory'], '--calendar', str(calendar), '--protocol', str(protocol), '--output-dir', str(directory)]


def accepted_stage(stage, directory, completed):
    names = {'panel':'panel_report.json', 'index':'index_report.json', 'verification':'verification_report.json'}
    path = directory/names[stage]
    report = json.loads(path.read_text())
    if report.get('formal_training_allowed') is not False:
        raise ValueError('Candidate stage may not authorize training')
    if stage == 'panel':
        if report['prediction_candidates'] <= 0 or report['fully_certified_universe'] or report['fully_certified_outcomes'] != 0:
            raise ValueError('Invalid candidate panel scope')
        if sha256(directory/'actual_loss_candidate_panel.csv.gz') != report['panel_sha256']:
            raise ValueError('Panel artifact does not match report')
    elif stage == 'index':
        if report['rows'] != completed['panel']['rows'] or not report['purge_checks_passed'] or not report['sorted_unique_keys']:
            raise ValueError('Index population or purge disagrees')
        if report['target_version_id'] != completed['panel']['target_version_id']:
            raise ValueError('Index changed its target identity')
        if sha256(directory/'actual_loss_company_day_index.csv.gz') != report['index_sha256']:
            raise ValueError('Index artifact does not match report')
        for view in report['fold_views']['views'].values():
            if sha256(directory/view['file']) != view['sha256']:
                raise ValueError('Canonical view does not match report')
    else:
        if not report.get('passed') or report['rows'] != completed['index']['rows'] or report['target_version_id'] != completed['index']['target_version_id']:
            raise ValueError('Independent readback failed')
        if report['fully_certified_total_return'] or report['fully_certified_listing_universe']:
            raise ValueError('Readback is not financial source certification')
    return {'directory':str(directory), 'report':str(path), 'report_sha256':sha256(path),
            'rows':report.get('rows', report.get('prediction_candidates')),
            'target_version_id':report['target_version_id'], 'status':'completed_candidate_only'}


def run_pipeline(returns, calendar, protocol, output_root, resume=False, stop_after=None, runner=subprocess.run):
    inputs = [Path(returns).resolve(), Path(calendar).resolve(), Path(protocol).resolve()]
    root = Path(output_root).resolve()
    if Path(output_root).is_symlink() or root == REPO or REPO in root.parents:
        raise ValueError('All candidate outputs must be private and outside Git')
    if not all(p.is_file() for p in inputs):
        raise FileNotFoundError('Candidate source/calendar/protocol missing')
    code = Path(__file__).resolve().parent
    versions = fingerprints(inputs + [Path(__file__), code/'build_loss_panel.py',code/'build_loss_index.py',
                                        code/'verify_loss_index.py',code/'loss_targets.py',code/'validation_io.py',code/'point_in_time.py',code/'build_fold_index.py'])
    state_path = root/'pipeline-state.json'
    if resume:
        state = json.loads(state_path.read_text())
        if state['input_and_code_sha256'] != versions:
            raise ValueError('Resume input or code identity changed')
        for stage in STAGES:
            if stage in state['completed']:
                result = state['completed'][stage]
                if sha256(result['report']) != result['report_sha256']:
                    raise ValueError('Completed stage report changed')
                accepted_stage(stage, Path(result['directory']), state['completed'])
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        state = {'schema':'candidate-pipeline-v1','scope':'observed_unverified_candidate_only',
                 'input_and_code_sha256':versions,'attempts':{},'completed':{},'active':None,
                 'formal_training_allowed':False,'financial_training_performed':False}
        atomic_json(state_path, state)
    for stage in STAGES:
        if stage in state['completed']:
            continue
        attempt = state['attempts'].get(stage,0) + 1
        directory = root/f'{stage}-attempt-{attempt}'
        if directory.exists():
            raise FileExistsError(directory)
        state['attempts'][stage] = attempt
        state['active'] = {'stage':stage,'attempt':attempt,'directory':str(directory),'status':'running'}
        atomic_json(state_path,state)
        command = stage_command(stage,*inputs,directory,state['completed'])
        with (root/f'{stage}-attempt-{attempt}.log').open('x') as log:
            result = runner(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'), check=False)
        if result.returncode:
            state['active']['status']='failed_incomplete_attempt_preserved'
            state['active']['returncode']=result.returncode
            atomic_json(state_path,state)
            raise RuntimeError(f'{stage} failed; log and incomplete attempt preserved')
        state['completed'][stage] = accepted_stage(stage,directory,state['completed'])
        state['active']=None
        unchanged(versions)
        atomic_json(state_path,state)
        print('Completed CPU candidate stage', stage, state['completed'][stage]['rows'],flush=True)
        if stop_after == stage:
            return state
    state['pipeline_complete'] = True
    state['source_certification_complete'] = False
    state['next_stage'] = 'source_identity_and_modality_preparation_not_financial_training'
    atomic_json(state_path,state)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['returns','calendar','protocol','output-root']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after',choices=STAGES)
    a=p.parse_args()
    result=run_pipeline(a.returns,a.calendar,a.protocol,a.output_root,a.resume,a.stop_after)
    print(json.dumps({'scope':result['scope'],'completed':list(result['completed']),
                      'formal_training_allowed':False,'financial_training_performed':False},indent=2))


if __name__=='__main__':
    main()
