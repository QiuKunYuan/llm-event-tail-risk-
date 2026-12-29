"""Portable, fail-closed execution contracts; records are not user permission."""
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
from training_journal import REQUIRED,ENV_ALLOW,SECRET_PATTERN


FORBIDDEN={'.ssh','.aliyun','.ossutil','credentials','.git'}
FIT_TASKS={'train','tree','tree-select','seal'}


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def safe_path(path,workspace):
    p=Path(path).expanduser().resolve();root=Path(workspace).resolve()
    if p!=root and root not in p.parents or any(part.lower() in FORBIDDEN for part in p.parts):raise ValueError('Path outside authorized workspace or credential area')
    return p


def check_lifecycle(output,task):
    root=Path(output)
    if task in FIT_TASKS and ((root/'all_training_locked_before_test.json').exists() or list(root.rglob('*test_predictions*'))):raise PermissionError('Fitting/selection after historical-test lock is forbidden')
    if root.exists() and any(root.iterdir()) and not (root/'execution-v2.json').exists():raise PermissionError('Do not take over a v1 or unrelated output directory')


def dependencies(entry):
    root=Path(entry).resolve().parent;seen={};pending=[Path(entry).resolve()]
    while pending:
        p=pending.pop()
        if p in seen:continue
        seen[p]=sha(p);tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.ImportFrom) and node.module:names=[node.module.split('.')[0]]
            elif isinstance(node,ast.Import):names=[a.name.split('.')[0] for a in node.names]
            for name in names:
                candidate=root/(name+'.py')
                if candidate.is_file():pending.append(candidate)
    return {str(p):h for p,h in seen.items()}


def verify_hashes(values,workspace):
    if not isinstance(values,dict) or not values:raise ValueError('Nonempty hash map required')
    for path,h in values.items():
        if not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h) or sha(safe_path(path,workspace))!=h:raise ValueError('Frozen dependency/input changed')


def verify_common(common,protocol,inputs,entry,workspace):
    if common.get('schema')!='execution-freeze-v2' or common.get('protocol_sha256')!=sha(protocol):raise ValueError('Wrong common version or protocol')
    expected=dependencies(entry)
    if not set(expected)<=set(common.get('code_sha256',{})):raise ValueError('Incomplete actual dependency closure')
    verify_hashes(common['code_sha256'],workspace);verify_hashes(common['input_manifest_sha256'],workspace)
    if common['input_manifest_sha256'].get(str(Path(inputs).resolve()/'manifest.json'))!=sha(Path(inputs)/'manifest.json'):raise ValueError('Input manifest is not frozen')


def command_tokens(command,entry,cwd):
    tokens=shlex.split(command)
    if any(re.search(r'[;&|`<>\n]|\$\(',t) for t in tokens):raise ValueError('Only one direct recorded command allowed')
    tokens=[t for t in tokens if not t.startswith('THESIS_TRAINING_RECORD=')];i=0
    while i<len(tokens) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',tokens[i]):
        if tokens[i].split('=',1)[0] not in ENV_ALLOW:raise ValueError('Unsupported runtime environment')
        i+=1
    if i+1>=len(tokens) or not re.fullmatch(r'python[0-9.]*',Path(tokens[i]).name):raise ValueError('Direct Python launcher required')
    p=Path(tokens[i+1]);p=p if p.is_absolute() else Path(cwd)/p
    if p.resolve()!=Path(entry).resolve():raise ValueError('Wrong canonical trainer entry')
    return tokens,tokens[i+2:]


def validate_record(record_path,argv,entry,workspace,cwd):
    path=safe_path(record_path,workspace);doc=json.loads(path.read_text());receipt=json.loads((path.parent/'记录校验.json').read_text())
    if doc.get('schema')!='training-declaration-v2' or doc.get('record_kind')!='planned_before_execution' or receipt.get('record_sha256')!=sha(path) or doc.get('results') is not None:raise PermissionError('Immutable pre-training record required')
    for key in REQUIRED:
        if not doc.get(key) or isinstance(doc[key],str) and doc[key].strip() in {'TODO','待填写','待确认'}:raise ValueError('Incomplete pre-training declaration')
    if SECRET_PATTERN.search(json.dumps(doc,ensure_ascii=False)):raise ValueError('Credentials forbidden in records')
    if Path(doc['working_directory']).resolve()!=Path(cwd).resolve():raise ValueError('Recorded cwd differs')
    _,args=command_tokens(doc['command'],entry,cwd)
    if args!=list(argv):raise ValueError('Actual argv differs from record')
    closure=dependencies(entry)
    if not set(closure)<=set(doc.get('code_sha256',{})):raise ValueError('Record omits runtime dependencies')
    verify_hashes(doc['code_sha256'],workspace);verify_hashes(doc['input_manifest_sha256'],workspace)
    return doc


def register_record(spec,journal,entry,workspace):
    """Register a fresh portable v2 declaration; does not fit or grant permission."""
    if spec.get('schema')!='training-declaration-v2' or SECRET_PATTERN.search(json.dumps(spec,ensure_ascii=False)):raise ValueError('Wrong schema or credential-bearing declaration')
    for key in REQUIRED:
        if not spec.get(key) or isinstance(spec[key],str) and spec[key].strip() in {'TODO','待填写','待确认'}:raise ValueError('Missing declaration field')
    if not set(dependencies(entry))<=set(spec.get('code_sha256',{})):raise ValueError('Incomplete declaration dependency closure')
    safe_path(spec['working_directory'],workspace)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{2,100}',spec['experiment_id']) or spec.get('results') is not None:raise ValueError('Invalid declaration identity/results')
    command_tokens(spec['command'],entry,spec['working_directory']);verify_hashes(spec['code_sha256'],workspace);verify_hashes(spec['input_manifest_sha256'],workspace)
    directory=safe_path(journal,workspace)/spec['experiment_id'];directory.mkdir(parents=True,exist_ok=False,mode=0o700)
    doc={**spec,'record_kind':'planned_before_execution','recorded_at_utc':datetime.now(timezone.utc).isoformat(),'journal_is_execution_authorization':False};path=directory/'训练前记录.json';path.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False));path.chmod(0o600);receipt=directory/'记录校验.json';receipt.write_text(json.dumps({'record_sha256':sha(path)}));receipt.chmod(0o600);return path
