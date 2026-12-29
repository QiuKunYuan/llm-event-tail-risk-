"""Portable v2 preflight/bounded neural stage, never adopts a completed v1 identity."""
import argparse
import json
import os
from pathlib import Path
import time
from execution_contract_v2 import check_lifecycle,safe_path,verify_common,validate_record,sha
from model_execution_policy import require_model_execution
from checkpoint_store_v2 import atomic_json


def run(args,argv):
    repository=Path(__file__).resolve().parents[2];workspace=Path(args.workspace).resolve()
    inputs=safe_path(args.inputs,workspace);protocol_path=safe_path(args.protocol,workspace);common_path=safe_path(args.common,workspace);output=safe_path(args.output,workspace)
    check_lifecycle(output,args.task)
    if args.task=='train':
        record=os.environ.get('THESIS_TRAINING_RECORD')
        if not record:raise PermissionError('Fresh portable v2 declaration required before model loading')
        require_model_execution('training',repository=repository,profile='stage12_candidate_graph' if args.family=='relation' else 'stage12_candidate_price')
        declaration=validate_record(record,argv,Path(__file__),workspace,Path.cwd())
    common=json.loads(common_path.read_text());protocol=json.loads(protocol_path.read_text());verify_common(common,protocol_path,inputs,Path(__file__),workspace)
    if args.task=='preflight':return {'complete':True,'input_manifest_frozen':True,'dependency_closure_checked':True,'no_model_loaded':True,'no_training_permission_granted':True}
    if not 10<=args.seconds<=480 or protocol.get('cohort_size')!=500 or protocol.get('feature_dim')!=311 or protocol.get('Qwen_used') is not False or protocol.get('GPU_used') is not False or protocol.get('formal_graph_accepted') is not False:raise ValueError('Only declared candidate500 CPU schema is supported; not a full-market/Qwen entry')
    deadline=time.monotonic()+args.seconds
    from financial_relation_stage12_data import FinancialFold
    from run_financial_relation_stage12 import config
    from bounded_training_v2 import train_group
    import torch
    if not 1<=protocol['CPU_threads']<=2:raise ValueError('Unsupported CPU thread budget')
    torch.set_num_threads(protocol['CPU_threads']);data=FinancialFold(inputs,False)
    if data.n!=500:raise ValueError('Input cohort differs from declared scope')
    cfg=config(protocol,args.family,args.learning_rate);identity={'version':2,'common_sha256':sha(common_path),'input_manifest_sha256':sha(inputs/'manifest.json'),'config':cfg}
    marker=output/'execution-v2.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('v2 output identity changed')
    output.mkdir(parents=True,exist_ok=True);atomic_json(marker,identity)
    record_ref={'path':record,'sha256':sha(record),'experiment_id':declaration['experiment_id']}
    return train_group(data,cfg,protocol,output,identity,deadline,record_ref)


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=['preflight','train'],required=True);p.add_argument('--workspace',default=str(Path(__file__).resolve().parents[3]));p.add_argument('--inputs',required=True);p.add_argument('--protocol',required=True);p.add_argument('--common',required=True);p.add_argument('--output',required=True);p.add_argument('--family',choices=['price','relation'],default='price');p.add_argument('--learning-rate',type=float,choices=[.001,.0003],default=.001);p.add_argument('--seconds',type=int,default=480);return p


if __name__=='__main__':
    import sys
    print(json.dumps(run(parser().parse_args(),sys.argv[1:]),ensure_ascii=False))
