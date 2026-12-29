"""Local frozen Qwen producer: source preflight by default, explicit CUDA inference only.

Never downloads/installs/rents, labels gold or approves financial training. Real
weights and tokenizer must be complete local safe artifacts. Body token boundaries
are isolated and full-body-only; unsupported/long sources remain unavailable.
Validated generators stream hidden states through the legacy CPU cache writer,
so only one event's states (not a whole shard) occupy host memory. Shards and their
identity are atomic; resume preserves failed attempts and rejects mixed versions.
"""
from __future__ import annotations
import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
from build_fold_index import certified_calendar
from build_sft_dataset import SYSTEM_PROMPT, system_prompt
from event_producer_sources import paired_sources, validate_policy, feature_window, preflight, with_source_quality
from event_producer_tokens import tokenize_body, TokenPolicyUnavailable
from frozen_event_cache_io import (atomic_json, artifact_identity, digest_json, load_cache,
                                   write_cache)
from validation_io import fingerprints, new_private_directory, sha256, unchanged

SCHEMA='local-event-producer-sharded-v1'
TOKENIZER_FILES={'tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt',
                 'added_tokens.json','chat_template.jinja'}


def local_artifacts(directory):
    root=Path(directory).resolve()
    if not root.is_dir():raise ValueError('Complete local model directory required; no model-id downloads')
    config=root/'config.json'
    if not config.is_file() or json.loads(config.read_text()).get('model_type')!='qwen3':
        raise ValueError('Local Qwen3 configuration required')
    if (root/'adapter_config.json').exists() or (root/'adapter_model.safetensors').exists():
        raise ValueError('This version supports frozen base only; SFT adapter token-policy alignment is not implemented')
    weights=sorted(root.glob('*.safetensors'))
    if not weights:raise ValueError('Local safe model weights required')
    models={'config.json':config,**{p.name:p for p in weights}}
    for p in root.glob('*.safetensors.index.json'):
        doc=json.loads(p.read_text())
        names=set(doc.get('weight_map',{}).values())
        if not names or any(Path(n).name!=n or not (root/n).is_file() for n in names):
            raise ValueError('Missing/unsafe local weight index shards')
        models[p.name]=p
    tokens={n:root/n for n in sorted(TOKENIZER_FILES) if (root/n).is_file()}
    if 'tokenizer.json' not in tokens or 'tokenizer_config.json' not in tokens:
        raise ValueError('Complete local fast tokenizer required')
    if any(p.is_symlink() and p.resolve().parent!=root for p in [*models.values(),*tokens.values()]):
        raise ValueError('Artifact bundle must not escape the selected local directory')
    return models,tokens


class LocalQwenEngine:
    profile='local_frozen_qwen3_cuda'
    def __init__(self, directory, policy, rules=None, adapter_directory=None, adapter_binding_path=None):
        from model_execution_policy import require_model_execution
        require_model_execution('inference')
        self.model_files,self.tokenizer_files=local_artifacts(directory)
        self.base_model_files=dict(self.model_files)
        if adapter_directory is not None:
            if policy['adapter_supported_in_this_version'] is not True or rules is None or adapter_binding_path is None:
                raise ValueError('Adapter requires v2 policy, shared rules and an explicit artifact binding')
            from extraction_runtime_contract import validate_adapter_binding
            adapter_files=validate_adapter_binding(adapter_directory,adapter_binding_path,self.base_model_files,
                                                   self.tokenizer_files,policy,rules)
            self.model_files.update({'adapter::'+name:path for name,path in adapter_files.items()})
            self.model_files['adapter::binding']=Path(adapter_binding_path)
        elif adapter_binding_path is not None:
            raise ValueError('Adapter binding supplied without an adapter')
        before=fingerprints([*self.model_files.values(),*self.tokenizer_files.values()])
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Actual CUDA device required; no CPU 8B fallback or rental')
        if policy['compute_dtype']=='bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Actual GPU does not support this frozen bf16 policy; create a new fp16 policy')
        from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
        import transformers,bitsandbytes
        dtype=torch.bfloat16 if policy['compute_dtype']=='bf16' else torch.float16
        self.tokenizer=AutoTokenizer.from_pretrained(str(directory),use_fast=True,local_files_only=True,trust_remote_code=False)
        if not self.tokenizer.is_fast or not self.tokenizer.chat_template:raise ValueError('Local fast tokenizer/chat template required')
        self.model=AutoModelForCausalLM.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,
            use_safetensors=True,torch_dtype=dtype,device_map={'':0},quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
        if adapter_directory is not None:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,str(adapter_directory),is_trainable=False,local_files_only=True)
        self.model.eval();self.policy=policy
        unchanged(before)
        self.runtime={'profile':self.profile,'torch':torch.__version__,'transformers':transformers.__version__,
                      'bitsandbytes':bitsandbytes.__version__,'cuda':torch.version.cuda,'GPU':torch.cuda.get_device_name(0),
                      'compute_dtype':policy['compute_dtype'],'do_sample':False,'GPU_bit_exact_determinism_certified':False}

    def infer(self, arrays):
        import torch
        ids=torch.from_numpy(arrays['input_ids'][None,:]).to(self.model.device)
        mask=torch.from_numpy(arrays['attention_mask'][None,:].astype('int64')).to(self.model.device)
        with torch.inference_mode():
            output=self.model(input_ids=ids,attention_mask=mask,output_hidden_states=True,return_dict=True,use_cache=False)
            states=output.hidden_states[self.policy['hidden_layer']][0].float().cpu().numpy()
            del output
            generated=self.model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=self.policy['max_new_tokens'],
                do_sample=False,pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id)
        raw=self.tokenizer.decode(generated[0,len(arrays['input_ids']):].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
        return states,raw


def chunks(iterator,size):
    iterator=iter(iterator)
    while True:
        chunk=list(islice(iterator,size))
        if not chunk:return
        yield chunk


def execute_shards(pairs, engine, policy, output_dir, *, variant, source_identity,
                   scope='candidate_local_frozen_inference', resume=False, stop_after_shards=None, rules=None):
    validate_policy(policy)
    if variant not in ('original','anonymous'):raise ValueError('Original and anonymous need separate cache namespaces')
    if scope not in ('candidate_local_frozen_inference','synthetic_cpu_only'):raise ValueError('Unsupported inference scope')
    if scope!='synthetic_cpu_only' and not isinstance(engine,LocalQwenEngine):
        raise ValueError('Supplied/fake states cannot be relabeled as real local Qwen inference')
    if scope=='synthetic_cpu_only' and getattr(engine,'profile',None)!='synthetic_cpu_only':
        raise ValueError('Bounded synthetic engine must explicitly declare synthetic scope')
    out=Path(output_dir).resolve()
    if resume:
        state=json.loads((out/'checkpoint.json').read_text())
    else:
        out=new_private_directory(out);out.chmod(0o700);state=None
    resolved={'policy':policy,'system_prompt':system_prompt(rules),'chat_template':engine.tokenizer.chat_template,
              'runtime':engine.runtime,'source_kind':'earnings_only','producer_code_sha256':sha256(Path(__file__)),
              'token_code_sha256':sha256(Path(__file__).with_name('event_producer_tokens.py')),
              'interchange_code_sha256':sha256(Path(__file__).with_name('frozen_event_cache_io.py'))}
    template=out/'resolved_template.json'
    if resume:
        if json.loads(template.read_text())!=resolved:raise ValueError('Resume resolved prompt/runtime/code changed')
    else:atomic_json(template,resolved)
    identity=artifact_identity(engine.model_files,engine.tokenizer_files,template,
                               hidden_layer=-1,max_body_tokens=policy['max_body_tokens'],truncation='reject')
    run_identity=digest_json({'identity':identity,'source_identity':source_identity,'variant':variant,'scope':scope})
    if resume:
        if state['schema']!=SCHEMA or state['run_identity']!=run_identity:raise ValueError('Resume source/model/tokenizer/policy/variant changed')
        state['complete']=False;state['active']=None
        atomic_json(out/'checkpoint.json',state)
    else:
        state={'schema':SCHEMA,'run_identity':run_identity,'variant':variant,'scope':scope,'complete':False,
               'completed_shards':{},'attempts':{},'active':None,'actual_Qwen_outputs_generated':False}
        atomic_json(out/'checkpoint.json',state)
    saved_sources={str(p):sha256(p) for p in [*engine.model_files.values(),*engine.tokenizer_files.values()]}
    start,end=source_identity['event_feature_window']
    processed=0;produced=0;unavailable=0
    for ordinal,chunk in enumerate(chunks(pairs,policy['shard_events'])):
        if scope=='synthetic_cpu_only' and processed+len(chunk)>8:raise ValueError('Synthetic fixtures limited to eight source pairs')
        key=str(ordinal);source_digest=digest_json(chunk);processed+=len(chunk)
        if key in state['completed_shards']:
            saved=state['completed_shards'][key];root=out/saved['directory']
            if saved['source_digest']!=source_digest or sha256(root/'shard_index.json')!=saved['index_sha256']:
                raise ValueError('Resume shard source/index changed')
            index=json.loads((root/'shard_index.json').read_text())
            if index['run_identity']!=run_identity or index['variant']!=variant or index['source_digest']!=source_digest:
                raise ValueError('Resume shard identity/variant differs')
            if index['cache_sha256'] is not None:
                cache,_=load_cache(root/'cache/frozen_event_cache.json',expected_sha256=index['cache_sha256'])
                if any(cache[k]!=v for k,v in identity.items()) or len(cache['records'])!=index['produced']:
                    raise ValueError('Resume cache model identity or record count differs')
            produced+=index['produced'];unavailable+=index['unavailable'];continue
        attempt=state['attempts'].get(key,0)+1;state['attempts'][key]=attempt
        name=f'shard_{ordinal:05d}_attempt_{attempt}';root=new_private_directory(out/name)
        state['active']={'shard':ordinal,'attempt':attempt,'directory':name};atomic_json(out/'checkpoint.json',state)
        records=[];accepted=[]
        for pair in chunk:
            source=pair[variant]
            record={'source_position':pair['position'],'original_event_id':pair['original']['event_id'],
                    'event_id':source['event_id'],'stock_code':source['stock_code'],'body_sha256':source['body_sha256'],
                    'publication_date':source['publication_date'],'available_date':source['available_date'],'variant':variant}
            reason=None
            if pair['kind']!='earnings':reason='native_lawsuit_retained_not_earnings_direction_task'
            elif not start<=source['available_date']<=end:reason='outside_feature_window_source_retained'
            elif pair.get('source_unavailable_reason'):reason=pair['source_unavailable_reason']
            if reason is None:
                try:arrays,token_range=tokenize_body(engine.tokenizer,source['body'],policy,rules=rules)
                except TokenPolicyUnavailable as exc:reason=str(exc)
            if reason is None:
                record['body_vector_available']=True;record['unavailable_reason']=None
                accepted.append((source,arrays,token_range))
            else:record['body_vector_available']=False;record['unavailable_reason']=reason
            records.append(record)
        def items():
            for source,arrays,token_range in accepted:
                states,raw=engine.infer(arrays)
                yield source|{'arrays':arrays|{'hidden_states':states},'token_range':token_range,'raw_output':raw}
        cache_sha=None
        if accepted:
            write_cache(root/'cache',identity,items(),scope='synthetic_cpu_only' if scope=='synthetic_cpu_only' else 'supplied_frozen_states_not_certified')
            cache_sha=sha256(root/'cache/frozen_event_cache.json')
        index={'schema':SCHEMA,'source_digest':source_digest,'run_identity':run_identity,'variant':variant,
               'produced':len(accepted),'unavailable':len(chunk)-len(accepted),'records':records,'cache_sha256':cache_sha,
               'JSON_failure_does_not_erase_body':True,'human_gold_or_semantic_correctness_certified':False}
        atomic_json(root/'shard_index.json',index)
        state['completed_shards'][key]={'directory':name,'source_digest':source_digest,'index_sha256':sha256(root/'shard_index.json')}
        produced+=len(accepted);unavailable+=len(chunk)-len(accepted)
        state['active']=None;state['actual_Qwen_outputs_generated']=scope!='synthetic_cpu_only' and produced>0
        atomic_json(out/'checkpoint.json',state)
        print(json.dumps({'stage':'shard_committed','variant':variant,'source_pairs_processed':processed,'vectors':produced,'unavailable':unavailable}),flush=True)
        if stop_after_shards is not None and len(state['completed_shards'])>=stop_after_shards:return state
    for path,h in {**saved_sources,**source_identity.get('sources_sha256',{})}.items():
        if sha256(path)!=h:raise ValueError('Local artifact/source bytes changed during inference')
    for name,key in [('local_event_producer.py','producer_code_sha256'),('event_producer_tokens.py','token_code_sha256'),('frozen_event_cache_io.py','interchange_code_sha256')]:
        if sha256(Path(__file__).with_name(name))!=resolved[key]:raise ValueError('Producer/interchange code changed during inference')
    if not processed:raise ValueError('Empty producer input')
    state.update(complete=True,active=None,source_pairs_processed=processed,vectors_produced=produced,unavailable_events=unavailable,
                 formal_financial_training_allowed=False,semantic_inference_certified=False,SFT_adapter_alignment_verified=False)
    atomic_json(out/'checkpoint.json',state);atomic_json(out/'producer_index.json',state)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','anonymous','bindings','calendar','policy','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--local-model-dir',type=Path);p.add_argument('--variant',choices=('original','anonymous'),default='original')
    p.add_argument('--run-local-inference',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--rules',type=Path);p.add_argument('--adapter-dir',type=Path);p.add_argument('--adapter-binding',type=Path)
    p.add_argument('--source-quality-ledger',type=Path)
    a=p.parse_args()
    rules=json.loads(a.rules.read_text()) if a.rules else None
    system_prompt(rules)
    if not a.run_local_inference:
        if a.resume:raise ValueError('Preflight creates a new receipt; it does not resume inference')
        report=preflight(a.original,a.anonymous,a.bindings,a.calendar,a.policy,a.output_dir)
        if a.source_quality_ledger:
            protected=fingerprints([a.original,a.anonymous,a.bindings,a.calendar,a.source_quality_ledger])
            sessions=certified_calendar(json.loads(a.calendar.read_text()))
            pairs=with_source_quality(paired_sources(a.original,a.anonymous,a.bindings,sessions),a.source_quality_ledger)
            total=unavailable=0
            for pair in pairs:
                total+=1;unavailable+=bool(pair.get('source_unavailable_reason'))
            unchanged(protected)
            atomic_json(a.output_dir/'source_quality_preflight.json',{'complete':True,'source_pairs':total,
                'source_quality_unavailable':unavailable,'input_sha256':protected,'models_executed':False})
        print(json.dumps(report,ensure_ascii=False,indent=2));return
    if a.local_model_dir is None:raise ValueError('Explicit existing local model directory required; no download')
    policy=validate_policy(json.loads(a.policy.read_text()));sessions=certified_calendar(json.loads(a.calendar.read_text()))
    sources=fingerprints([a.original,a.anonymous,a.bindings,a.calendar,a.policy])
    if a.rules:sources.update(fingerprints([a.rules]))
    engine=LocalQwenEngine(a.local_model_dir,policy,rules=rules,adapter_directory=a.adapter_dir,adapter_binding_path=a.adapter_binding)
    pairs=paired_sources(a.original,a.anonymous,a.bindings,sessions)
    if a.source_quality_ledger:
        sources.update(fingerprints([a.source_quality_ledger]))
        pairs=with_source_quality(pairs,a.source_quality_ledger)
    source_identity={'sources_sha256':sources,'event_feature_window':feature_window(policy,sessions)}
    state=execute_shards(pairs,engine,policy,a.output_dir,variant=a.variant,source_identity=source_identity,resume=a.resume,rules=rules)
    unchanged(sources)
    print(json.dumps({k:v for k,v in state.items() if k not in ('completed_shards','attempts')},indent=2))


if __name__=='__main__':main()
