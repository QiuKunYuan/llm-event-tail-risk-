"""Inventory local resources and write frozen job specifications; execute no model."""
import argparse
import importlib.util
import json
from pathlib import Path

from validation_io import fingerprints, new_private_directory, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--rules',type=Path,required=True)
    parser.add_argument('--token-policy',type=Path,required=True)
    parser.add_argument('--local-model-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    dataset=json.loads((args.dataset_dir/'dataset_report.json').read_text())
    protocol=json.loads(args.protocol.read_text())
    policy=json.loads(args.token_policy.read_text())
    from event_producer_sources import validate_policy
    validate_policy(policy)
    dependencies={name:importlib.util.find_spec(name) is not None for name in ('torch','transformers','peft','tokenizers','safetensors','bitsandbytes')}
    cuda=False
    if dependencies['torch']:
        import torch
        cuda=torch.cuda.is_available()
    local=None;artifact_error=None
    if args.local_model_dir is not None:
        from local_event_producer import local_artifacts
        try:
            model,tokens=local_artifacts(args.local_model_dir)
            local={'path':str(args.local_model_dir.resolve()),'model_files':fingerprints(model.values()),'tokenizer_files':fingerprints(tokens.values())}
        except (ValueError,OSError) as error:artifact_error=str(error)
    out=new_private_directory(args.output_dir)
    inputs=fingerprints([args.dataset_dir/'dataset_report.json',args.protocol,args.rules,args.token_policy,Path(__file__)])
    variants=['main']+protocol['controls']+protocol['ablations']
    jobs=[]
    for fold in protocol['folds']:
        for seed in protocol['seeds']:
            for variant in variants:
                jobs.append({'fold':fold['name'],'seed':seed,'variant':variant,'frozen_fold':fold,
                    'primary_metric':protocol['primary_metric'],'target_definition':protocol['target']['definition'],
                    'purge_rule':protocol['purge_rule'],'requires_explicit_execution':True,'executed':False,
                    'real_multimodal_inputs_or_formal_graph_certified':False})
    write_json(out/'risk_experiment_job_matrix.json',{'jobs':jobs,'jobs_count':len(jobs),
        'scope':'specifications only, not completed fits','protocol_sha256':inputs[str(args.protocol.resolve())]})
    train=['python3','project/scripts/train_qlora.py','--train',str(args.dataset_dir/'train.jsonl'),
        '--validation',str(args.dataset_dir/'validation.jsonl'),'--model','<existing-local-Qwen3-model-directory>',
        '--rules',str(args.rules),'--token-policy',str(args.token_policy),
        '--allow-reviewed-candidates','--output-dir','<new-private-training-output>']
    evaluation=['python3','project/scripts/evaluate_event_extractor.py','--data',str(args.dataset_dir/'test.jsonl'),
        '--model','<existing-local-Qwen3-model-directory>','--rules',str(args.rules),'--token-policy',str(args.token_policy),
        '--allow-reviewed-candidates','--output-dir','<new-private-test-output>']
    report={'complete':True,'schema':'extraction-file-launch-preparation-v1','dataset_candidate_rows':dataset['rows_by_split'],
        'prior_user_confirmed_unchanged_seed_members':dataset.get('unchanged_prior_confirmation_members'),
        'dependencies_available':dependencies,'CUDA_available':cuda,'selected_local_model_artifacts':local,
        'local_model_artifact_error':artifact_error,'actual_token_budget_verified':False,
        'body_character_max':dataset['source_character_max'],'target_character_max':dataset['target_character_max'],
        'tokenization_contract':'shared body-isolated prompt ids; training completion-only labels; evaluation/producer same prompt',
        'adapter_contract':'local base/tokenizer/adapter/rules/policy/dataset hashes must match',
        'token_budget_policy':policy,'long_sources_or_targets':'retain input and record unavailability; never silently truncate',
        'risk_matrix_job_count':len(jobs),'training_command_template':train,'test_command_template':evaluation,
        'commands_executed':False,'candidate_dataset_needs_user_acceptance_before_Gold_claims':True,
        'model_execution_requires_separate_user_instruction':True,'automatic_GPU_rental_or_model_download':False,
        'input_sha256':inputs,'blocking_conditions':['explicit_model_execution_instruction','existing_complete_local_model_and_tokenizer',
            'GPU_and_model_dependencies','real_token_budget_validation','reviewed_candidate_acceptance_for_use'],
        'independent_formal_graph_certification_is_separate':True}
    write_json(out/'launch_preparation_report.json',report)
    print(json.dumps({k:report[k] for k in ('complete','dependencies_available','CUDA_available','actual_token_budget_verified','risk_matrix_job_count','commands_executed','blocking_conditions')},ensure_ascii=False))


if __name__=='__main__':main()
