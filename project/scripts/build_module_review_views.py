"""Build generated code catalogs and PRIVATE relative-link inspection views only."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from module_catalog import MODULES,catalog
from evaluation_contract_v2 import feature_contract

DIRS={'00':'00_总览与研究合同','01':'01_来源与资料核查','02':'02_五日标签索引与缓存','03':'03_标注与监督数据','04':'04_Qwen与事件缓存','05':'05_候选关系与控制','06':'06_风险模型与限时执行','07':'07_独立评价与统计','08':'08_文稿与交付','09':'09_历史复现与安全发布'}
FORBIDDEN={'.git','.claude','.ssh','.aliyun','.ossutil','credentials'}


def private_group(name):
    low=name.lower()
    if any(x in low for x in ('credential','secret','token','oauth','aliyun','oss-','browser')):return None
    if 'text-repair' in low or 'text-review' in low:return '03'
    if 'full-preparation' in low:return '00'
    if '训练实验记录' in name:return '06'
    if '论文' in name and 'RESSET' not in name:return '08'
    if 'RESSET' in name or 'source' in low or 'dresstk' in low or 'download' in low:return '01'
    if 'annotation' in low or '标注' in name:return '03'
    if 'event' in low or 'extraction' in low or 'sft' in low:return '04'
    if 'shareholder' in low or 'holding' in low or 'control' in low:return '05'
    if 'actual-loss' in low or 'fold' in low or 'label' in low or '清洗数据' in name:return '02'
    if 'stage12' in low or 'candidate-cpu' in low:return '06'
    if '实验展示' in name or '训练结果' in name or '优化结果' in name:return '07'
    if 'report' in low or 'proposal' in low or 'bit-' in low:return '08'
    return '09'


def link(path,target):
    if path.exists() or path.is_symlink():raise FileExistsError('Do not replace an inspection link')
    path.symlink_to(os.path.relpath(target,path.parent),target_is_directory=target.is_dir())


def build(workspace,repository,view):
    w=Path(workspace).resolve();r=Path(repository).resolve();v=Path(view).resolve()
    if v.exists() or w not in v.parents or r==v or r in v.parents:raise ValueError('New private view must remain outside Git')
    rows=catalog(r);v.mkdir(mode=0o700);entries=[];excluded=[]
    for code in DIRS:
        d=v/DIRS[code];d.mkdir();(d/'代码_仅查看').mkdir();(d/'资料_私有').mkdir();link(d/'模块说明.md',r/'docs/模块'/DIRS[code]/'README.md')
        (d/'README.md').write_text(f'# {DIRS[code]}\n\n按模块说明检查代码与资料。代码链接只供查看；运行须用仓库project/scripts标准路径和记录门禁。私有资料不发布，不代表可独立搬走的数据包。\n')
    link(v/DIRS['00']/'当前进展.md',r/'docs/交接/实验接手入口.md')
    for row in rows:
        source=r/row['path'];d=v/DIRS[row['module']]/'代码_仅查看';name=('root_'+source.name) if row['path'].startswith('scripts/') else source.name;link(d/name,source)
    sources=[]
    for p in sorted(w.iterdir()):
        if p==r or p==v or p.name in FORBIDDEN or p.name.startswith(('.python','.resset','.venvs','.tmp','__MACOSX')):continue
        if p.name=='.thesis-validation':
            sources.extend(sorted(p.iterdir()));continue
        if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.json','.ini','.conf','.pem','.key'}:excluded.append({'kind':'unknown_image_or_configuration','indexed':False});continue
        sources.append(p)
    for source in sources:
        code=private_group(source.name)
        if source.resolve()!=w and w not in source.resolve().parents:excluded.append({'kind':'external_workspace_target','indexed':False});continue
        if not source.exists():excluded.append({'kind':'missing_or_retired_source','indexed':False});continue
        if code is None or source.name in FORBIDDEN:excluded.append({'kind':'credential_or_external_service_area','indexed':False});continue
        d=v/DIRS[code]/'资料_私有';name=source.name
        if (d/name).exists() or (d/name).is_symlink():name='private_'+name
        link(d/name,source);entries.append({'module':code,'source':str(source.relative_to(w)),'link':str((d/name).relative_to(v)),'kind':'directory' if source.is_dir() else 'file','exists':source.exists()})
    for p in v.rglob('*'):
        if p.is_symlink() and not p.exists():raise ValueError('Broken inspection link')
    (v/'README.md').write_text('# 本地逐模块检查入口\n\n按00—09依次检查。原文件没有移动，未复制大数据；全部资料链接仍指原位置。此目录留本地，不能推Git或当作独立备份。凭据/未知配置/用户图片不索引。环境目录只在原工作区保留，不作为研究数据。\n\n'+ '\n'.join(f'- [{DIRS[k]}]({DIRS[k]}/README.md)' for k in DIRS)+'\n')
    (v/'本地定位清单.json').write_text(json.dumps({'entries':entries,'excluded':excluded,'code_files':len(rows),'no_raw_text_copied':True},ensure_ascii=False,indent=2)+'\n')
    public=r/'docs/模块/代码文件清单.json'
    if public.exists():raise FileExistsError('Generated public catalog already exists; use explicit new artifact version')
    public.write_text(json.dumps({'schema':'module-catalog-v1','modules':MODULES,'files':rows,'generated_from':'project/scripts/module_catalog.py'},ensure_ascii=False,indent=2)+'\n')
    feature=r/'docs/模块/06_风险模型与限时执行/特征合同311.json'
    if feature.exists():raise FileExistsError('Feature catalog already exists')
    feature.write_text(json.dumps({'schema':'price-feature-names-v2','features':feature_contract(),'normalization':'all311 train-input-only mean/std; clip8; names describe pre-normalization semantics','all106_features_independently_recomputed':False},ensure_ascii=False,indent=2)+'\n')
    return {'complete':True,'view':str(v),'code_files':len(rows),'private_entries':len(entries),'modules':len(DIRS),'module_counts':dict(Counter(x['module'] for x in rows)),'excluded_areas':len(excluded),'no_original_files_moved':True,'no_large_data_copied':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--repository',required=True);p.add_argument('--view',required=True);a=p.parse_args();print(json.dumps(build(a.workspace,a.repository,a.view),ensure_ascii=False))
