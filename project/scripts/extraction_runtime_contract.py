"""File bindings shared by SFT, evaluation and frozen event production.

Hashes establish artifact identity, not training quality, Gold or permission to run.
"""
import json
from pathlib import Path

from build_sft_dataset import system_prompt
from frozen_event_cache_io import digest_json
from validation_io import fingerprints

SCHEMA = 'extraction-adapter-binding-v1'
TARGETS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}


def adapter_files(directory):
    root = Path(directory).resolve()
    required = [root / 'adapter_config.json', root / 'adapter_model.safetensors']
    if not root.is_dir() or any(not p.is_file() for p in required):
        raise ValueError('Complete local safe adapter required; never download')
    if any(p.resolve().parent != root for p in required):
        raise ValueError('Adapter artifacts cannot escape their selected directory')
    config = json.loads(required[0].read_text())
    targets = config.get('target_modules')
    if (config.get('peft_type') != 'LORA' or type(config.get('r')) is not int or config['r'] < 1 or
            not isinstance(targets, list) or not targets or not set(targets) <= TARGETS):
        raise ValueError('Unsupported adapter configuration')
    return {p.name: p for p in required}


def named_hashes(files):
    hashed = fingerprints(files.values())
    return {name: hashed[str(Path(path).resolve())] for name, path in files.items()}


def adapter_binding(directory, model_files, tokenizer_files, policy, rules, dataset_hashes=None):
    files = adapter_files(directory)
    return {'schema': SCHEMA, 'model_files_sha256': named_hashes(model_files),
            'tokenizer_files_sha256': named_hashes(tokenizer_files), 'adapter_files_sha256': named_hashes(files),
            'policy_sha256': digest_json(policy), 'rules_sha256': digest_json(rules),
            'system_prompt_sha256': digest_json(system_prompt(rules)),
            'dataset_files_sha256': dataset_hashes or {},
            'tokenization': 'shared_body_isolated_prompt_supervised_completion_v1',
            'hash_binding_is_not_Gold_or_financial_certification': True}


def validate_adapter_binding(directory, binding_path, model_files, tokenizer_files, policy, rules):
    binding = json.loads(Path(binding_path).read_text())
    expected = adapter_binding(directory, model_files, tokenizer_files, policy, rules,
                               binding.get('dataset_files_sha256'))
    if binding != expected:
        raise ValueError('Adapter/base/tokenizer/rules/token policy binding mismatch')
    return adapter_files(directory)
