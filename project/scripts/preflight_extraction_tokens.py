"""Check real local tokenizer budgets without loading a neural model or downloading."""
import argparse
from collections import Counter
import json
from pathlib import Path

from event_producer_sources import validate_policy
from event_producer_tokens import tokenize_body, tokenize_supervised, TokenPolicyUnavailable
from local_event_producer import local_artifacts
from validation_io import fingerprints, new_private_directory, unchanged, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    parser.add_argument('--local-model-dir',type=Path,required=True)
    parser.add_argument('--rules',type=Path,required=True)
    parser.add_argument('--token-policy',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    _,tokens=local_artifacts(args.local_model_dir)
    policy=validate_policy(json.loads(args.token_policy.read_text()))
    rules=json.loads(args.rules.read_text())
    paths=[args.rules,args.token_policy,Path(__file__),*tokens.values()]
    paths += [args.dataset_dir/(split+'.jsonl') for split in ('train','validation','test')]
    before=fingerprints(paths)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(args.local_model_dir),use_fast=True,local_files_only=True,trust_remote_code=False)
    out=new_private_directory(args.output_dir);records=[];counts=Counter()
    for split in ('train','validation','test'):
        for line in (args.dataset_dir/(split+'.jsonl')).read_text().split('\n'):
            if not line:continue
            item=json.loads(line);body=item['source_text'];target=json.loads(item['messages'][-1]['content'])
            row={'record_id':item['record_id'],'split':split,'token_budget_passed':False}
            try:
                prompt,interval=tokenize_body(tokenizer,body,policy,rules)
                supervised,meta=tokenize_supervised(tokenizer,body,target,policy,rules)
                if supervised['input_ids'][:len(prompt['input_ids'])].tolist()!=prompt['input_ids'].tolist():
                    raise ValueError('Training/evaluation/production prompt token ids differ')
                row.update(token_budget_passed=True,prompt_tokens=len(prompt['input_ids']),body_tokens=interval['end']-interval['start'],
                           completion_tokens=meta['completion_tokens'],total_tokens=len(supervised['input_ids']))
            except (TokenPolicyUnavailable,ValueError) as error:
                row['unavailable_reason']=str(error)
            counts[split+('/passed' if row['token_budget_passed'] else '/unavailable')]+=1;records.append(row)
    unchanged(before)
    with (out/'token_budget_records.jsonl').open('x',encoding='utf-8') as stream:
        for row in records:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(out/'token_budget_report.json',{'complete':True,'actual_local_tokenizer_used':True,
        'counts':dict(counts),'source_records_retained_and_no_truncation':True,
        'neural_model_loaded_or_inference_executed':False,'model_download_performed':False,
        'tokenizer_class':type(tokenizer).__name__,'input_sha256':before})
    print(json.dumps(dict(counts)))


if __name__=='__main__':main()
