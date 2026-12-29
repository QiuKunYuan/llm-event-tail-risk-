"""Boundary-isolated body tokenization; no model load, downloads or gold inputs.

The chat text matches the existing SFT system/user wording, but separately encoding
prefix/body/suffix deliberately prevents BPE tokens mixing body and wrappers.
This is a NEW frozen token policy; old whole-chat SFT/evaluation ids are not assumed
compatible. Real adapters remain blocked until that alignment is implemented.
"""
import numpy as np

from build_sft_dataset import SYSTEM_PROMPT, system_prompt, user_prompt
from event_producer_sources import validate_policy


class TokenPolicyUnavailable(ValueError):
    pass


def tokenize_body(tokenizer, body, policy, rules=None):
    validate_policy(policy)
    if not getattr(tokenizer,'is_fast',False):raise TokenPolicyUnavailable('fast_offset_tokenizer_required')
    if not isinstance(body,str) or not body.strip():raise TokenPolicyUnavailable('empty_source_body')
    if any(s and s in body for s in getattr(tokenizer,'all_special_tokens',())):
        raise TokenPolicyUnavailable('source_contains_reserved_chat_token')
    prompt_system=system_prompt(rules)
    messages=[{'role':'system','content':prompt_system},{'role':'user','content':user_prompt(body)}]
    try:
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    except TypeError as exc:raise TokenPolicyUnavailable('chat_template_requires_thinking_control') from exc
    user=user_prompt(body)
    if type(prompt) is not str or prompt.count(user)!=1:raise TokenPolicyUnavailable('body_not_preserved_in_rendered_user_message')
    prefix_length=len(user_prompt(''))-len('\n</公告正文>')
    start=prompt.index(user)+prefix_length;end=start+len(body)
    if prompt[start:end]!=body:raise TokenPolicyUnavailable('source_character_range_mismatch')
    encoded=[]
    for segment in (prompt[:start],body,prompt[end:]):
        item=tokenizer(segment,add_special_tokens=False,return_offsets_mapping=True)
        ids=np.asarray(item['input_ids'],dtype='int64');offsets=np.asarray(item['offset_mapping'],dtype='int64')
        if ids.ndim!=1 or offsets.shape!=(len(ids),2) or (ids<0).any():raise TokenPolicyUnavailable('tokenizer_offset_shape')
        if tokenizer.decode(ids.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)!=segment:
            raise TokenPolicyUnavailable('tokenizer_normalization_changes_source_or_wrapper')
        encoded.append((ids,offsets))
    body_ids,body_offsets=encoded[1];n=len(body_ids);prompt_length=sum(len(p[0]) for p in encoded)
    if not n:raise TokenPolicyUnavailable('empty_body_tokenization')
    if n>policy['max_body_tokens']:raise TokenPolicyUnavailable('body_token_budget_exceeded_source_retained')
    if prompt_length>policy['max_prompt_tokens'] or prompt_length+policy['max_new_tokens']>policy['max_total_tokens']:
        raise TokenPolicyUnavailable('prompt_generation_budget_exceeded_source_retained')
    covered=0;previous=-1
    for left,right in body_offsets:
        if not 0<=left<right<=len(body) or left>covered or left<previous:
            raise TokenPolicyUnavailable('body_character_offset_gap_or_order')
        covered=max(covered,int(right));previous=int(left)
    if covered!=len(body):raise TokenPolicyUnavailable('body_character_coverage_incomplete')
    ids=np.concatenate([p[0] for p in encoded]);roles=np.full(prompt_length,'wrapper',dtype='U9')
    # Prefix system text is already excluded even when tokenizer offsets cross a
    # system/wrapper boundary. Mark only unambiguously inside-system prefix tokens.
    system_start=prompt.find(prompt_system,0,start);system_end=system_start+len(prompt_system)
    if system_start>=0:
        for i,(left,right) in enumerate(encoded[0][1]):
            if system_start<=left<right<=system_end:roles[i]='system'
    left=len(encoded[0][0]);right=left+n;roles[left:right]='body'
    offsets=np.full((prompt_length,2),-1,dtype='int64');offsets[left:right]=body_offsets
    arrays={'input_ids':ids,'attention_mask':np.ones(prompt_length,bool),'token_roles':roles,'body_offsets':offsets}
    token_range={'start':left,'end':right,'char_start':0,'char_end':len(body),'prompt_length':prompt_length}
    return arrays,token_range


def tokenize_supervised(tokenizer, body, target, policy, rules=None):
    """Use the same isolated prompt ids as production; supervise completion only."""
    import json
    from annotation_validation import label_value
    if type(target) is not dict or set(target) != {'direction', 'causes', 'evidence'}:
        raise TokenPolicyUnavailable('exact_supervised_target_schema_required')
    label_value({'forecast_text': body, 'direction': target['direction'],
                 'causes_json': json.dumps(target['causes'], ensure_ascii=False),
                 'evidence_json': json.dumps(target['evidence'], ensure_ascii=False)})
    arrays, token_range = tokenize_body(tokenizer, body, policy, rules=rules)
    messages = [{'role': 'system', 'content': system_prompt(rules)},
                {'role': 'user', 'content': user_prompt(body)}]
    answer = json.dumps(target, ensure_ascii=False, separators=(',', ':'))
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}],
                                         tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not isinstance(full, str) or not full.startswith(prefix):
        raise TokenPolicyUnavailable('supervised_chat_prefix_changed')
    tail = full[len(prefix):]
    if answer not in tail:
        raise TokenPolicyUnavailable('supervised_answer_not_preserved')
    encoded = tokenizer(tail, add_special_tokens=False, return_offsets_mapping=True)
    tail_ids = np.asarray(encoded['input_ids'], dtype='int64')
    if tail_ids.ndim != 1 or not len(tail_ids) or (tail_ids < 0).any():
        raise TokenPolicyUnavailable('invalid_supervised_completion_ids')
    if tokenizer.decode(tail_ids.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False) != tail:
        raise TokenPolicyUnavailable('supervised_completion_normalized')
    if len(tail_ids) > policy['max_new_tokens'] or len(arrays['input_ids']) + len(tail_ids) > policy['max_total_tokens']:
        raise TokenPolicyUnavailable('supervised_completion_budget_exceeded_source_retained')
    prompt_length = len(arrays['input_ids'])
    ids = np.concatenate([arrays['input_ids'], tail_ids])
    labels = np.concatenate([np.full(prompt_length, -100, dtype='int64'), tail_ids])
    return {'input_ids': ids, 'attention_mask': np.ones(len(ids), bool), 'labels': labels}, {
        **token_range, 'completion_start': prompt_length, 'completion_tokens': len(tail_ids),
        'prompt_ids_equal_production': True, 'body_never_supervised_or_pooled_with_answer': True}
