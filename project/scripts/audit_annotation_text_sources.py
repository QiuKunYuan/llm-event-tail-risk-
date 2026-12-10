"""Independent original-XML audit of locked annotation text, with no model use.

A nonempty cell and lossless export do not prove a complete source paragraph.
Conservatively flag source byte-boundary fragments, unfinished sentences and
unbalanced punctuation. These are screening rules, not proof of original-PDF
completeness. Do not synthesize continuations or change risk/event populations.
"""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import date
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from annotation_validation import canonical_newlines
from annotation_workbook_io import read_workbook
from validation_io import sha256,new_private_directory,write_json

NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def canonical(text):return canonical_newlines(text).strip()


def text_flags(raw):
    text=canonical(raw);flags=[]
    try:byte_length=len(raw.encode('gbk'))
    except UnicodeEncodeError:byte_length=None;flags.append('unverifiable_GBK_byte_length')
    if byte_length is not None and byte_length>=499:flags.append('source_near_500_byte_boundary')
    if not text:flags.append('empty_text')
    elif text[-1] not in '。！？；.!?;':flags.append('unfinished_or_unpunctuated_source_ending')
    pairs={'（':'）','(' : ')','[':']','【':'】','“':'”','‘':'’','{':'}'}
    stack=[]
    for char in text:
        if char in pairs:stack.append(pairs[char])
        elif char in pairs.values():
            if not stack or stack.pop()!=char:flags.append('unbalanced_punctuation');break
    if stack and 'unbalanced_punctuation' not in flags:flags.append('unbalanced_punctuation')
    return flags,byte_length


def source_key(row):
    return tuple(row.get(k,'').strip() for k in ('stock_code','publication_date','report_date','forecast_object'))+(canonical(row['forecast_text']),)


def all_sheets(book):
    root=ET.fromstring(book.read('xl/workbook.xml'))
    rels={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))}
    for sheet in root.find(f'{{{NS}}}sheets'):
        target=rels[sheet.attrib[f'{{{REL}}}id']]
        yield sheet.attrib['name'],target.lstrip('/') if target.startswith('/') else 'xl/'+target


def cells(row,shared):
    result={}
    for cell in row.findall(f'{{{NS}}}c'):
        ref=cell.attrib['r'];column=''.join(c for c in ref if c.isalpha())
        if cell.attrib.get('t')=='s':value=shared[int(cell.find(f'{{{NS}}}v').text)]
        elif cell.attrib.get('t')=='inlineStr':value=''.join(x.text or '' for x in cell.iter(f'{{{NS}}}t'))
        else:
            node=cell.find(f'{{{NS}}}v');value=node.text or '' if node is not None else ''
        result[column]=value
    return result


def audit(workspace,output_dir):
    workspace=Path(workspace);repo=workspace/'llm-event-tail-risk-';private=workspace/'.thesis-validation'
    source=workspace/'RESSET论文数据/01-事件文本/RESSET 股票_业绩预告.zip'
    before=sha256(source);out=new_private_directory(output_dir)
    pack=private/'annotation-pack-final'
    tables={}
    for name in ('earnings_annotations_1500_annotator_a.csv','earnings_pilot_200_annotator_a.csv','earnings_annotations_double_300_annotator_b.csv'):
        with (pack/name).open(encoding='utf-8-sig',newline='') as f:tables[name]=list(csv.DictReader(f))
    main=tables['earnings_annotations_1500_annotator_a.csv'];lookup=defaultdict(list)
    for row in main:lookup[source_key(row)].append(row['record_id'])
    matches=defaultdict(list);lengths=Counter();endings=Counter();source_rows=0
    aliases={'stock_code':'A股股票代码_A_StkCd','publication_date':'信息发布日期_InfoPubDt',
             'report_date':'截止日期_EndDt','forecast_object':'预测对象()_FrcstObj','forecast_text':'业绩预测内容描述_FrcstCon'}
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            if not member.filename.endswith('.xlsx'):continue
            with tempfile.TemporaryFile(dir=out) as carrier:
                with archive.open(member) as stream:shutil.copyfileobj(stream,carrier)
                carrier.seek(0)
                with zipfile.ZipFile(carrier) as book:
                    shared=[]
                    if 'xl/sharedStrings.xml' in book.namelist():
                        with book.open('xl/sharedStrings.xml') as stream:
                            for _,element in ET.iterparse(stream,events=('end',)):
                                if element.tag==f'{{{NS}}}si':
                                    shared.append(''.join(t.text or '' for t in element.iter(f'{{{NS}}}t')));element.clear()
                    for sheet,path in all_sheets(book):
                        headers=None
                        with book.open(path) as stream:
                            for _,element in ET.iterparse(stream,events=('end',)):
                                if element.tag!=f'{{{NS}}}row':continue
                                row=cells(element,shared)
                                if headers is None:
                                    headers={value:column for column,value in row.items()}
                                    if not set(aliases.values())<=set(headers):raise ValueError('Original source headers differ')
                                else:
                                    source_rows+=1
                                    raw={key:row.get(headers[value],'') for key,value in aliases.items()}
                                    flags,byte_length=text_flags(raw['forecast_text'])
                                    lengths[byte_length]+=1;endings['flagged']+=bool(flags)
                                    key=source_key(raw)
                                    if key in lookup:
                                        for record_id in lookup[key]:matches[record_id].append({'workbook':member.filename,'sheet':sheet,
                                           'source_row':int(element.attrib['r']),'raw_text':raw['forecast_text'],'raw_GBK_bytes':byte_length,
                                           'flags':flags,'canonical_source_matches_annotation':True,
                                           'source_result_summary':row.get(headers.get('业绩预测结果说明_ResStat',''),'')})
                                element.clear()
    if sha256(source)!=before:raise ValueError('Original archive changed')
    records=[]
    for row in main:
        candidates=matches[row['record_id']]
        if not candidates:raise ValueError('Locked annotation not found in original source XML')
        if len({canonical(x['raw_text']) for x in candidates})!=1:raise ValueError('Ambiguous source text')
        selected=candidates[0]
        records.append({'record_id':row['record_id'],'split':row['proposed_split'],'source_matches':len(candidates),**selected})
    by_id={r['record_id']:r for r in records}
    current={}
    for name in ('先做_200条_A.xlsx','独立试标_42条_B.xlsx'):
        table=read_workbook(repo/'标注工作区'/name)['待标注'][1:]
        checks=[{'excel_row':i+2,'record_id':r[0],'flags':by_id[r[0]]['flags'],'source_row':by_id[r[0]]['source_row'],
                 'source_xml_matches':canonical(r[1])==canonical(by_id[r[0]]['raw_text'])} for i,r in enumerate(table)]
        if not all(x['source_xml_matches'] for x in checks):raise ValueError('GitHub workbook source mismatch')
        current[name]={'records':len(checks),'flagged':sum(bool(x['flags']) for x in checks),'rows':checks}
    report={'scope':'original_XML_source_text_screen_not_original_announcement_PDF_certification','original_source_sha256':before,
            'source_rows_inspected':source_rows,'source_GBK_length_counts':dict(lengths),'source_flagged_records':endings['flagged'],
            'locked_records':len(records),'qualified_train_records':sum(not r['flags'] and r['split']=='train' for r in records),
            'original_source_unchanged':True,'GitHub_current_workbooks':current,'records':records}
    write_json(out/'private_text_audit.json',report)
    print(json.dumps({'source_rows':source_rows,'matched_locked_records':len(records),'qualified_train_records':report['qualified_train_records'],
                      'A_flagged':current['先做_200条_A.xlsx']['flagged'],'B_flagged':current['独立试标_42条_B.xlsx']['flagged']},ensure_ascii=False))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();audit(a.workspace,a.output_dir)


if __name__=='__main__':main()
