"""Current user execution permission, separate from historical experiment artifacts.

Reading data/annotation files does not authorize fitting a model. Missing policy
fails closed. A future policy change alone is not a user instruction; AGENTS.md
requires a separate explicit request before enabling any model execution.
"""
import json
from pathlib import Path


def require_model_execution(kind, repository=None, profile=None):
    if kind not in ('training','inference'):
        raise ValueError('Unknown model execution kind')
    root=Path(repository) if repository is not None else Path(__file__).resolve().parents[2]
    path=root/'project/config/model_execution_policy.json'
    if not path.is_file():
        raise PermissionError('Model execution policy is absent; no execution is authorized')
    policy=json.loads(path.read_text(encoding='utf-8'))
    field='training_allowed' if kind=='training' else 'model_inference_allowed'
    reference=policy.get('explicit_new_user_execution_instruction')
    if policy.get(field) is not True or type(reference) is not str or not reference.strip():
        raise PermissionError('User paused model execution. Prepare annotation/code/data only; wait for a separate explicit instruction.')
    allowed=policy.get('allowed_execution_profiles')
    if allowed is not None and (not isinstance(allowed,list) or profile not in allowed):
        raise PermissionError('Execution is limited to the explicitly authorized stage12 candidate profile; Qwen and other model execution remain blocked.')
    return policy
