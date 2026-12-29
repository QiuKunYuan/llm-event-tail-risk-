"""Read-only original/anonymous input pairing and source-only producer preflight.

No tokenizer/model is loaded. Character statistics are NOT token budgets. Every
source row survives the audit; production eligibility is a separate dated view.
No announcement text, routes, event ids or private paths enter the public summary.
"""
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import gzip
import importlib.util
import json

import numpy as np
from build_fold_index import certified_calendar
from frozen_event_cache_io import atomic_json, digest_json
from input_transform_controls import SOURCE_FIELDS, anonymize_source, validate_source
from validate_input_controls import POLICY as ANONYMOUS_POLICY
from point_in_time import available_session
from validation_io import fingerprints, new_private_directory, sha256, unchanged

POLICY_KEYS = {'version','event_kind','base_model_type','tokenization','hidden_layer','pooling','max_body_tokens',
               'max_prompt_tokens','max_new_tokens','max_total_tokens','truncation','enable_thinking','do_sample',
               'compute_dtype','quantization','shard_events','prediction_start','prediction_end','event_history_sessions',
               'local_files_only','trust_remote_code','allow_model_download','allow_automatic_GPU_rental',
               'adapter_supported_in_this_version','SFT_tokenization_alignment_verified','human_gold_or_semantic_certification_granted'}


def validate_policy(policy):
    if type(policy) is not dict or set(policy)!=POLICY_KEYS or policy['version'] not in ('local-frozen-qwen3-producer-v1','local-frozen-qwen3-producer-v2'):
        raise ValueError('Exact versioned local producer policy required')
    for key,value in {'event_kind':'earnings','base_model_type':'qwen3','tokenization':'body_boundary_isolated_chat_segments_v1',
                      'hidden_layer':-1,'pooling':'mean_float32','truncation':'reject','quantization':'4bit_nf4_double'}.items():
        if type(policy[key]) is not type(value) or policy[key]!=value: raise ValueError('Unsupported producer policy')
    for key in ('max_body_tokens','max_prompt_tokens','max_new_tokens','max_total_tokens','shard_events','event_history_sessions'):
        if type(policy[key]) is not int or policy[key]<1: raise ValueError('Positive integer budgets required')
    if (policy['max_body_tokens']>policy['max_prompt_tokens'] or
            policy['max_prompt_tokens']+policy['max_new_tokens']>policy['max_total_tokens'] or
            policy['max_total_tokens']>2048 or policy['shard_events']>64 or policy['event_history_sessions']!=60):
        raise ValueError('Body/prompt/generation/shard budgets violate the frozen preparation boundary')
    if policy['adapter_supported_in_this_version'] is not (policy['version']=='local-frozen-qwen3-producer-v2'):
        raise ValueError('Adapter support must match the explicitly selected producer version')
    for key in ('enable_thinking','do_sample','trust_remote_code','allow_model_download','allow_automatic_GPU_rental',
                'SFT_tokenization_alignment_verified','human_gold_or_semantic_certification_granted'):
        if policy[key] is not False: raise ValueError('Producer cannot authorize downloads, SFT alignment, GPU rental or gold')
    if policy['local_files_only'] is not True or policy['compute_dtype'] not in ('bf16','fp16'):
        raise ValueError('Local-only supported compute policy required')
    from datetime import date
    if date.fromisoformat(policy['prediction_start'])>=date.fromisoformat(policy['prediction_end']):
        raise ValueError('Invalid dated production window')
    return policy


def json_lines(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if not line.strip(): raise ValueError('Blank source line would change membership/order')
            yield json.loads(line)


def paired_sources(original, anonymous, bindings, sessions):
    policy_sha=digest_json(ANONYMOUS_POLICY)
    seen=set()
    for position, rows in enumerate(zip_longest(json_lines(original),json_lines(anonymous),json_lines(bindings)),1):
        raw,anon,binding=rows
        if any(r is None for r in rows): raise ValueError('Original/anonymous/binding membership differs')
        source={key:raw[key] for key in SOURCE_FIELDS};validate_source(source)
        if raw.get('kind') not in ('earnings','lawsuit') or source['event_id'] in seen: raise ValueError('Wrong/duplicate original event identity')
        seen.add(source['event_id'])
        if available_session(source['publication_date'],sessions)!=source['available_date']:
            raise ValueError('Date-only source must use the next observed market session')
        expected,meta=anonymize_source(source,binding['spans'],policy_sha256=policy_sha)
        if anon!=expected or binding!=meta|{'spans':binding['spans']}:
            raise ValueError('Anonymous input/source policy or routing binding differs')
        yield {'position':position,'kind':raw['kind'],'original':source,'anonymous':anon,'binding':meta}


def with_source_quality(pairs, ledger_path):
    """Bind source-only quality to original events, not labels or LLM confidence."""
    ledger=iter(json_lines(ledger_path))
    for pair in pairs:
        if pair['kind']=='earnings':
            row=next(ledger,None)
            source=pair['original']
            if row is None or row.get('revised_event_id')!=source['event_id'] or row.get('body_sha256')!=source['body_sha256']:
                raise ValueError('Source quality ledger identity/body differs from original input')
            flags=row.get('flags')
            if not isinstance(flags,list) or any(type(flag) is not str or not flag for flag in flags):
                raise ValueError('Source quality flags must be an explicit string list')
            if row.get('source_complete_field_or_restored') is not (not bool(flags)):
                raise ValueError('Source quality completeness flag contradicts source issues')
            pair={**pair,'source_unavailable_reason':'source_quality_unresolved' if flags else None}
        yield pair
    if next(ledger,None) is not None:
        raise ValueError('Source quality ledger has unmatched extra events')


def feature_window(policy,sessions):
    first=sessions.index(policy['prediction_start']);last=sessions.index(policy['prediction_end'])
    return sessions[max(0,first-policy['event_history_sessions']+1)],sessions[last]


def preflight(original,anonymous,bindings,calendar,policy_path,output_dir):
    paths=[Path(p).resolve() for p in (original,anonymous,bindings,calendar,policy_path)]
    original,anonymous,bindings,calendar,policy_path=paths
    policy=validate_policy(json.loads(policy_path.read_text()))
    sessions=certified_calendar(json.loads(calendar.read_text()));start,end=feature_window(policy,sessions)
    code=[Path(__file__),Path(__file__).with_name('input_transform_controls.py'),Path(__file__).with_name('frozen_event_cache_io.py')]
    before=fingerprints([*paths,*code])
    counts=Counter();lengths={'original':[],'anonymous':[]};eligible=0
    for row in paired_sources(original,anonymous,bindings,sessions):
        counts[row['kind']]+=1;counts['source_rows']+=1
        inside=start<=row['original']['available_date']<=end
        if inside:counts['within_event_feature_window']+=1
        if inside and row['kind']=='earnings':eligible+=1
        counts['bodies_changed_by_anonymization']+=row['original']['body_sha256']!=row['anonymous']['body_sha256']
        for variant in lengths:lengths[variant].append(len(row[variant]['body']))
    if not counts['source_rows']:raise ValueError('No paired source inputs')
    unchanged(before)
    out=new_private_directory(output_dir);out.chmod(0o700)
    dependencies={name:importlib.util.find_spec(name) is not None for name in ('transformers','peft','tokenizers','safetensors','bitsandbytes')}
    import torch
    summary={'schema':'event-producer-source-preflight-v1','scope':'full_original_anonymous_source_audit_NOT_model_inference',
             'source_counts':dict(counts),'source_pairing_and_next_session_dates_passed':True,
             'eligible_earnings_records_for_production':eligible,'event_feature_window_start':start,'event_feature_window_end':end,
             'source_outside_window_retained':True,
             'character_diagnostics':{k:{'min':min(v),'max':max(v),'median':float(np.median(v)),
                 'above_1024_characters':sum(n>1024 for n in v)} for k,v in lengths.items()},
             'character_counts_are_token_counts':False,'actual_token_budget_validation_completed':False,
             'dependencies_available':dependencies,'CUDA_available':torch.cuda.is_available(),
             'local_model_artifacts_checked':False,'model_inference_performed':False,'real_Qwen_vectors_generated':False,
             'producer_policy_sha256':sha256(policy_path),'source_artifacts_sha256':sorted(set(before.values())),
             'adapter_or_SFT_alignment_accepted':False,'semantic_correctness_or_gold_certified':False,
             'formal_financial_training_allowed':False,'source_files_unchanged':True}
    atomic_json(out/'source_preflight_summary.json',summary)
    atomic_json(out/'private_source_bindings.json',{'input_and_code_sha256':before,'policy':policy})
    atomic_json(out/'checkpoint.json',{'complete':True,'stage':'completed_source_pair_preflight_no_inference',
                                      'summary_sha256':sha256(out/'source_preflight_summary.json')})
    return summary
