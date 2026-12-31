"""Explicit public path rules; ignored extensions alone are not a release gate."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from module_catalog import owner

ANNOTATIONS={f'标注工作区/{name}.xlsx' for name in ['先做_200条_A','独立试标_42条_B','已标注_200条_A','已标注_42条_B','先做_200条_A_正文核查v2','独立试标_42条_B_正文核查v2','已标注_200条_A_正文核查v2','已标注_42条_B_正文核查v2']}
PRIVATE_PREFIX=('研究资料/','RESSET论文数据/','清洗数据/','训练实验记录/','.thesis-validation/','论文/','本地内容检查_','data/raw/','project/outputs/')
DATA_SUFFIX={'.npy','.npz','.pt','.pth','.safetensors','.joblib','.sqlite','.sqlite3','.jsonl','.log','.deb'}
SECRET=re.compile(rb'(?m)^-----BEGIN [^\n]*PRIVATE KEY-----|\b(?:AKIA[A-Z0-9]{16}|LTAI[A-Za-z0-9]{20,})\b')
PRIVATE_LABEL=re.compile(r'\b(?:B145|B190|B215|B239|A696|A982|A1112|A1221)\b')
MODEL_RELEASE='models/financial-relation-500-20261229'
MODEL_MANIFEST_SHA256='6fe45ea84ca5cbd1f86424c34fa2dfa56ebf9b1bdae91c6ed605243e5ac60191'
MODEL_DOCUMENTS={'models/README.md',MODEL_RELEASE+'/README.md',MODEL_RELEASE+'/manifest.json'}


def model_release_files():
    # Only this reviewed, hash-pinned final-weight release is an authorized exception.
    path=Path(__file__).resolve().parents[2]/MODEL_RELEASE/'manifest.json'
    try:content=path.read_bytes()
    except OSError as e:raise ValueError('Reviewed model manifest missing') from e
    if hashlib.sha256(content).hexdigest()!=MODEL_MANIFEST_SHA256:raise ValueError('Reviewed model manifest changed')
    files={}
    for item in json.loads(content)['artifacts']:
        p=Path(item['path'])
        if p.is_absolute() or '..' in p.parts or p.suffix not in {'.pt','.txt'}:raise ValueError('Invalid model artifact path')
        name=MODEL_RELEASE+'/'+str(p)
        if name in files:raise ValueError('Duplicate model artifact')
        files[name]=item['sha256']
    return files


def check_path(path,content,tracked=(),historical=False):
    p=Path(path)
    if str(p)=='project/outputs/.gitkeep' and not content.strip() and str(p) in tracked:return
    if p.is_absolute() or '..' in p.parts or any(x in {'.git','.ssh','.aliyun','.ossutil','credentials'} for x in p.parts) or (str(p).startswith(PRIVATE_PREFIX) and str(p)!='研究资料/README.md'):raise ValueError('Private/external release path')
    if str(p)=='project/config/model_execution_policy.json':
        if historical:
            d=json.loads(content)
            if d.get('training_allowed') is False and d.get('model_inference_allowed') is False and not d.get('explicit_new_user_execution_instruction'):return
        raise ValueError('Local execution authorization is not a public config')
    if str(p)=='project/config/model_execution_policy.example.json':
        d=json.loads(content)
        if d.get('training_allowed') is not False or d.get('model_inference_allowed') is not False or d.get('allowed_execution_profiles') or d.get('explicit_new_user_execution_instruction'):raise ValueError('Example must not carry execution permission')
    model_artifact=False
    if str(p).startswith('models/'):
        if str(p)==MODEL_RELEASE+'/manifest.json':
            if hashlib.sha256(content).hexdigest()!=MODEL_MANIFEST_SHA256:raise ValueError('Unreviewed model manifest')
        elif str(p) not in MODEL_DOCUMENTS:
            expected=model_release_files().get(str(p))
            if expected is None or hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Unapproved or changed model artifact')
            model_artifact=True
    if (p.suffix in DATA_SUFFIX and not model_artifact) or str(p).endswith(('.csv.gz','.tar.gz')):raise ValueError('Private artifact type')
    if p.suffix=='.xlsx' and str(p) not in ANNOTATIONS:raise ValueError('Unapproved annotation workbook')
    if p.suffix=='.zip' and str(p)!='docs/开题报告/北理工专硕/开题报告-邱琨原-LaTeX源码.zip':raise ValueError('Unreviewed archive')
    if p.suffix=='.py' and str(p).startswith(('project/scripts/','scripts/')):owner(p)
    elif str(p) in ANNOTATIONS:pass
    elif model_artifact or str(p) in MODEL_DOCUMENTS:pass
    elif str(p) in tracked:pass
    elif str(p)=='研究资料/README.md':pass
    elif str(p).startswith(('docs/模块/','docs/数据准备/')) and p.suffix in {'.md','.json'}:pass
    elif p.parent==Path('project/config') and p.suffix=='.json':pass
    elif str(p) in {'README.md','AGENTS.md','CLAUDE.md','.gitignore'}:pass
    else:raise ValueError('Path not explicitly approved for new public material')
    if len(content)>20*1024**2:raise ValueError('Oversized release file')
    if SECRET.search(content):raise ValueError('Credential material in release content')
    if p.suffix in {'.md','.json','.txt'} and PRIVATE_LABEL.search(content.decode('utf-8',errors='ignore')):raise ValueError('Private full-batch label detail in public text')


def review(repository,paths,tracked=None):
    root=Path(repository);tracked=set(tracked if tracked is not None else subprocess.check_output(['git','-C',str(root),'ls-files'],text=True).splitlines());errors=[]
    for path in paths:
        p=root/path
        if not p.exists():continue  # Approved deletions contain no release bytes.
        if p.is_symlink():errors.append({'path':path,'reason':'No public external symlink'});continue
        try:check_path(path,p.read_bytes(),tracked)
        except (ValueError,UnicodeError) as e:errors.append({'path':path,'reason':str(e)})
    return errors
