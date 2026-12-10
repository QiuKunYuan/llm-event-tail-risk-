"""Revised 200/42 pilot from original locked train members with source text checks.

Do not fabricate lost text. Keep the 1500 main and 300 double members unchanged;
replace only flagged pilot selections, preserving good old members first. Revision
and row mapping are explicit. The remaining 1300/258 are NOT certified complete.
No model execution, gold generation or source overwriting.
"""
import argparse
from pathlib import Path
import csv
import json
import shutil

from annotation_validation import load_pack,selection
from annotation_workbench import save_annotation_book,metadata
from annotation_workbook_io import read_workbook
from validation_io import new_private_directory,sha256,write_json

NAMES={'pilot_a':'先做_200条_A_正文核查v2.xlsx','pilot_b':'独立试标_42条_B_正文核查v2.xlsx'}


def choose_pilot(main,pilot,double,good_ids):
    train={r['record_id']:r for r in main if r['proposed_split']=='train' and r['record_id'] in good_ids}
    old_ids={r['record_id'] for r in pilot};double_ids={r['record_id'] for r in double}
    def rank(key):
        r=train[key]
        return (key not in old_ids,r['publication_date'],r['stock_code'],key)
    b=sorted(set(train)&double_ids,key=rank)[:42]
    rest=sorted(set(train)-double_ids,key=rank)[:158]
    if len(b)!=42 or len(rest)!=158:raise ValueError('Too few complete-source training candidates, do not fabricate replacements')
    ids=set(b+rest)
    rows=[r for r in main if r['record_id'] in ids]
    rows.sort(key=lambda r:(r['publication_date'],r['stock_code'],r['record_id']))
    if len(rows)!=200 or len(ids&double_ids)!=42:raise ValueError('Revised overlap/membership mismatch')
    return rows


def build(workspace,audit_path,output_dir):
    workspace=Path(workspace);old=workspace/'.thesis-validation/annotation-pack-final'
    audit=json.loads(Path(audit_path).read_text());by_id={r['record_id']:r for r in audit['records']}
    if audit['locked_records']!=1500 or audit['original_source_unchanged'] is not True:raise ValueError('Original source audit is incomplete')
    paths={k:old/name for k,name in {'main':'earnings_annotations_1500_annotator_a.csv','pilot':'earnings_pilot_200_annotator_a.csv','double':'earnings_annotations_double_300_annotator_b.csv'}.items()}
    before={k:sha256(p) for k,p in paths.items()}
    tables={}
    for key,path in paths.items():
        with path.open(encoding='utf-8-sig',newline='') as f:tables[key]=list(csv.DictReader(f))
    good={key for key,r in by_id.items() if not r['flags']}
    pilot=choose_pilot(tables['main'],tables['pilot'],tables['double'],good)
    out=new_private_directory(output_dir);out.chmod(0o700)
    for key in ('main','double'):shutil.copyfile(paths[key],out/paths[key].name)
    pilot_path=out/paths['pilot'].name
    with pilot_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(tables['pilot'][0]));writer.writeheader();writer.writerows(pilot)
    package=load_pack(out)
    old_pack=load_pack(old)
    if package['package_id']==old_pack['package_id']:raise ValueError('A changed pilot must have a new package identity')
    published={}
    for name in ('pilot_a','pilot_b'):
        rows=selection(package,name);book=out/NAMES[name]
        role='A' if name=='pilot_a' else 'B'
        info=metadata(package,name,role,{'text_revision':'source_XML_textchecked_v2',
             'old_package_id':old_pack['package_id'],'full_announcement_PDF_verified':'no'})
        save_annotation_book(book,rows,info)
        parsed=read_workbook(book)
        if len(parsed['待标注'])-1!=len(rows) or any(by_id[r['record_id']]['flags'] for r in rows):raise ValueError('Revised workbook contains a flagged source')
        if any(parsed['待标注'][i+1][1]!=r['forecast_text'] for i,r in enumerate(rows)):raise ValueError('Source text changed while exporting')
        published[NAMES[name]]={'rows':len(rows),'sha256':sha256(book),'record_ids':[r['record_id'] for r in rows]}
    old_rows=tables['pilot'];new_position={r['record_id']:i+2 for i,r in enumerate(pilot)}
    mapping=[]
    for i,row in enumerate(old_rows,2):
        key=row['record_id'];mapping.append({'old_excel_row':i,'record_id':key,'new_excel_row':new_position.get(key),
             'status':'retained_source_unchanged' if key in new_position else 'removed_from_pilot_source_text_flagged',
             'source_flags':by_id[key]['flags'],'source_workbook':by_id[key]['workbook'],'source_row':by_id[key]['source_row']})
    report={'version':'textchecked-annotation-pilot-v2','old_package_id':old_pack['package_id'],'new_package_id':package['package_id'],
            'original_main_1500_unchanged':sha256(out/paths['main'].name)==before['main'],
            'original_double_300_unchanged':sha256(out/paths['double'].name)==before['double'],
            'pilot_size':200,'double_overlap':42,'retained_old_A_members':len(set(new_position)&{r['record_id'] for r in old_rows}),
            'replaced_A_members':len({r['record_id'] for r in old_rows}-set(new_position)),
            'workbooks':published,'row_mapping':mapping,'source_texts_not_rewritten':True,'source_original_XML_screen_passed':True,
            'source_near_byte_boundary_or_unfinished_excluded':True,'full_announcement_PDF_completeness_certified':False,
            'remaining_1300_258_text_completeness_certified':False,'human_gold_count':0,'model_execution_performed':False}
    if not report['original_main_1500_unchanged'] or not report['original_double_300_unchanged']:raise ValueError('Locked main/double changed')
    write_json(out/'text_revision_report.json',report)
    write_json(out/'sampling_report.json',{'source_revision':'original_main_unchanged_pilot_text_screen_revision_v2',
       'sample_size':1500,'pilot_size':200,'double_annotation_size':300,'pilot_double_overlap':42,
       'text_source_screening_does_not_change_risk_prediction_universe':True})
    for key,path in paths.items():
        if sha256(path)!=before[key]:raise ValueError('Original pack was altered')
    print(json.dumps({'pilot':200,'B':42,'retained_A':report['retained_old_A_members'],'replaced_A':report['replaced_A_members'],
                      'old_package_id':old_pack['package_id'],'new_package_id':package['package_id'],'source_originals_unchanged':True}))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.workspace,a.audit,a.output_dir)


if __name__=='__main__':main()
