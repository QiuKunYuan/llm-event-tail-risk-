"""Local immutable pre-training declarations and a Claude Bash preflight hook.

This tool never executes a trainer, reads credentials, or grants model permission.
Historical reconstructions are deliberately ineligible as pre-training records.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

WORKSPACE=Path('/home/admin/workspace')
JOURNAL=WORKSPACE/'训练实验记录'
REPOSITORY=WORKSPACE/'llm-event-tail-risk-'
TRAINERS={'run_stage12_experiments.py','run_candidate_cpu_baselines.py','train_research_model.py','train_qlora.py','run_loss_baselines.py','run_optimized_stage12_search.py','run_optimized_stage12_final.py','run_financial_relation_stage12.py','run_financial_relation_segment.py'}
REQUIRED=('experiment_id','title','training_object','purpose','hypothesis','algorithm','training_method','data_scope','target','split_and_selection','hyperparameters','evaluation','stop_rule','authorization_reference','limitations')
LABELS=dict(zip(REQUIRED[2:],('训练对象与参数范围','目的','可检验假设','算法与损失','训练方法','数据总体与输入','标签与监督目标','时点划分与选轮','超参数与硬件','对照和评价规则','停止与恢复规则','执行许可引用','限制与未确认事项')))
ENV_ALLOW={'PYTHONPATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','TOKENIZERS_PARALLELISM','THESIS_TRAINING_RECORD'}
SECRET_PATTERN=re.compile(r'(?i)(access[_-]?key|secret[_-]?key|api[_-]?key|authorization\s*:|password\s*[=:]|--token\b|AKIA[A-Z0-9]{16})')


def now():return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def safe_path(path,root=WORKSPACE):
    p=Path(path).expanduser()
    if not p.is_absolute():raise ValueError('Provenance paths must be absolute')
    p=p.resolve();root=Path(root).resolve()
    if p!=root and root not in p.parents:raise ValueError('Provenance must stay inside the local research workspace')
    if any(part.lower() in {'.aliyun','.ossutil','credentials','.ssh'} for part in p.parts):raise ValueError('Never read credential files')
    return p


def command_parts(command,cwd):
    lexer=shlex.shlex(command,posix=True,punctuation_chars=';&|');lexer.whitespace_split=True;lexer.commenters=''
    tokens=list(lexer);without_record=[];record=None;entry=None;segment=0
    for i,token in enumerate(tokens):
        if token in {';','&&','||','|','&'}:segment=i+1
        if token.startswith('THESIS_TRAINING_RECORD='):
            if record is not None:raise ValueError('Duplicate training record declaration')
            record=token.split('=',1)[1];continue
        without_record.append(token)
        if Path(token).name in TRAINERS:
            prefix=tokens[segment:i+1];position=0
            while position<len(prefix) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',prefix[position]):position+=1
            if position<len(prefix) and Path(prefix[position]).name in {'env','nice','time','nohup'}:
                position+=1
                while position<len(prefix) and (prefix[position].startswith('-') or re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',prefix[position])):position+=1
            program=Path(prefix[position]).name if position<len(prefix) else ''
            launched=bool(re.fullmatch(r'python(?:[0-9.]+)?',program)) or program in {'torchrun','accelerate'} or position==len(prefix)-1
            if not launched:continue
            if entry is not None:raise ValueError('One launch command per training declaration')
            entry=Path(token)
            if not entry.is_absolute():entry=Path(cwd)/entry
            entry=entry.resolve()
    return without_record,record,entry


def check_spec(spec):
    if not isinstance(spec,dict) or spec.get('schema')!='training-declaration-v1':raise ValueError('Unsupported declaration schema')
    for field in REQUIRED:
        value=spec.get(field)
        if not isinstance(value,(str,dict,list)) or not value or isinstance(value,str) and value.strip() in {'待填写','TODO','待确认'}:raise ValueError('Complete training field required: '+field)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{2,100}',spec['experiment_id']):raise ValueError('Use a stable safe experiment ID')
    if SECRET_PATTERN.search(json.dumps(spec,ensure_ascii=False)):raise ValueError('Do not put credential values or credential arguments in training records')
    cwd=safe_path(spec['working_directory']);command=spec['command'];tokens,_,entry=command_parts(command,cwd)
    if not tokens or entry is None or entry.parent!=REPOSITORY/'project/scripts':raise ValueError('Use one actual known project trainer entry')
    if any(re.search(r'[;&|`<>\n]|\$\(',t) for t in tokens):raise ValueError('Training command must be a single launch, no shell chains or substitutions')
    for token in tokens:
        match=re.match(r'^([A-Za-z_][A-Za-z0-9_]*)=',token)
        if match and match[1] not in ENV_ALLOW:raise ValueError('Only non-secret runtime environment assignments are recorded')
    for field in ('code_sha256','input_manifest_sha256'):
        entries=spec.get(field)
        if not isinstance(entries,dict) or not entries:raise ValueError('Named exact hashes required: '+field)
        for name,expected in entries.items():
            if not isinstance(expected,str) or not re.fullmatch(r'[0-9a-f]{64}',expected):raise ValueError('Invalid provenance digest')
            if sha(safe_path(name))!=expected:raise ValueError('Code or input changed: '+str(name))
    if str(entry) not in spec['code_sha256']:raise ValueError('Bind the actual trainer source hash')
    if spec.get('results') is not None:raise ValueError('A pre-training declaration cannot contain completed results')
    return tokens,entry


def register(spec_path,journal=JOURNAL):
    spec=json.loads(Path(spec_path).read_text());check_spec(spec)
    journal=Path(journal);journal.mkdir(mode=0o700,parents=True,exist_ok=True)
    directory=journal/spec['experiment_id'];directory.mkdir(mode=0o700,exist_ok=False)
    record={**spec,'record_kind':'planned_before_execution','recorded_at_utc':now(),'journal_is_execution_authorization':False}
    path=directory/'训练前记录.json'
    with path.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    path.chmod(0o600)
    with (directory/'记录校验.json').open('x') as f:json.dump({'schema':'training-record-receipt-v1','record_sha256':sha(path),'record_kind':'planned_before_execution'},f,indent=2)
    lines=['# '+record['title'],'','记录时间：'+record['recorded_at_utc'],'状态：训练前声明；不代表已授权或已执行。','']
    for field in REQUIRED[2:]:lines.extend(['## '+LABELS[field],json.dumps(record[field],ensure_ascii=False,indent=2) if not isinstance(record[field],str) else record[field],''])
    lines.extend(['## 启动命令','```bash',f'THESIS_TRAINING_RECORD={shlex.quote(str(path))} '+spec['command'],'```','', '代码和输入SHA见同目录JSON；本文件不含预测或权重。'])
    (directory/'训练说明.md').write_text('\n'.join(lines)+'\n')
    return path


def validate(record_path,command,cwd,journal=JOURNAL):
    path=safe_path(record_path,Path(journal))
    if path.name!='训练前记录.json':raise ValueError('Use the registered immutable pre-training JSON')
    record=json.loads(path.read_text());receipt=json.loads((path.parent/'记录校验.json').read_text())
    if record.get('record_kind')!='planned_before_execution' or receipt.get('record_kind')!='planned_before_execution':raise ValueError('Retrospective records never satisfy a pre-training requirement')
    if sha(path)!=receipt['record_sha256']:raise ValueError('Registered declaration changed; register a new experiment version')
    planned,_=check_spec(record);actual,_,entry=command_parts(command,cwd)
    if planned!=actual or Path(cwd).resolve()!=Path(record['working_directory']).resolve():raise ValueError('Actual command/cwd differs from training declaration')
    return record


def hook(payload):
    if payload.get('tool_name')!='Bash':return {}
    command=payload.get('tool_input',{}).get('command','');cwd=payload.get('cwd',str(WORKSPACE))
    try:tokens,record,entry=command_parts(command,cwd)
    except ValueError:return {'hookSpecificOutput':{'hookEventName':'PreToolUse','permissionDecision':'deny','permissionDecisionReason':'Training command parsing failed; use a single recorded launch.'}}
    if entry is None or '--help' in tokens or '-h' in tokens:return {}
    if entry.name=='train_research_model.py' and '--validate-only' in tokens:return {}
    try:
        if record is None:raise ValueError('Missing THESIS_TRAINING_RECORD')
        declaration=validate(record,command,cwd)
        directory=Path(record).resolve().parent
        with (directory/'启动前核验.jsonl').open('a') as f:
            f.write(json.dumps({'checked_at_utc':now(),'experiment_id':declaration['experiment_id'],'event':'tool_preflight_checked_NOT_training_started',
                'record_sha256':sha(record),'model_execution_permission_granted':False},ensure_ascii=False)+'\n')
        return {'hookSpecificOutput':{'hookEventName':'PreToolUse','additionalContext':'训练前声明与代码/输入/启动命令已核；本核验不授权模型执行，仍须原policy和用户许可。'}}
    except (ValueError,KeyError,FileNotFoundError,TypeError) as exc:
        return {'hookSpecificOutput':{'hookEventName':'PreToolUse','permissionDecision':'deny','permissionDecisionReason':'训练前记录门禁：'+str(exc)+'。先在固定训练实验记录目录登记本次目的、算法、参数、数据、停止与评价规则；不使用事后记录代替。'}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('register');a.add_argument('--spec',type=Path,required=True)
    b=sub.add_parser('validate');b.add_argument('--record',type=Path,required=True);b.add_argument('--command',required=True);b.add_argument('--cwd',type=Path,default=WORKSPACE)
    sub.add_parser('hook');args=p.parse_args()
    if args.action=='register':print(register(args.spec))
    elif args.action=='validate':validate(args.record,args.command,args.cwd);print('Pre-training record verified; no training or permission granted.')
    else:print(json.dumps(hook(json.load(sys.stdin)),ensure_ascii=False))
