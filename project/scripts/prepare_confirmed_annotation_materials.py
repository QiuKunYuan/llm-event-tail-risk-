"""Prepare user-confirmed pilot supervision and screened remaining annotation books.

This is static file conversion, not model extraction/training/inference. Preserve
locked membership, original texts and AI-assisted/user-review provenance. Hold
suspect source texts for evidence instead of inventing continuations or labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from annotation_validation import (VERSION, canonical_newlines, label_value, load_pack,
                                   preflight_gold, selection, unique_rows)
from annotation_workbench import (CSV_FIELDS, DROPDOWNS, HEADERS, import_book, metadata,
                                  table_cells, write_csv)
from annotation_workbook_io import read_workbook, write_workbook
from apply_annotation_pilot_rules import shared_guide
from audit_annotation_text_sources import text_flags
from build_sft_dataset import system_prompt
from validation_io import fingerprints, new_private_directory, sha256, unchanged, write_json

SCREEN_VERSION = 'remaining-original-XML-screen-v3-2026-12-16'
CONFIRMATION_ID = 'user-confirmed-A200-2026-12-16'
USER_STATEMENT = '31条低置信已确认 你开始抽取数据集 剩余标注你给我表我来标注'
EXTRA_HEADERS = ['正文检查状态（勿改）', '正文疑点（勿改）', '原始文件（勿改）',
                 '原始行号（勿改）', '源GBK字节（勿改）']
BOOK_NAMES = {'remaining_a': '待标注_1300条_A_正文筛查v3.xlsx',
              'remaining_b': '独立待标注_258条_B_正文筛查v3.xlsx'}
FLAG_LABELS = {'source_near_500_byte_boundary': '原字段接近499/500字节边界',
               'unfinished_or_unpunctuated_source_ending': '句末缺少终止标点或疑似未结束',
               'unbalanced_punctuation': '括号或引号不闭合', 'empty_text': '正文为空',
               'unverifiable_GBK_byte_length': 'GBK字节长度无法核验'}


def confirm_pilot(rows, pack, confirmed):
    if confirmed is not True:
        raise PermissionError('Require the current explicit user review confirmation')
    table = unique_rows(rows)
    if set(table) != set(pack['pilot']):
        raise ValueError('User confirmation covers only the locked A pilot')
    accepted = []
    for row in rows:
        if row.get('work_status') != '已填写' or row.get('proposed_split') != 'train':
            raise ValueError('Pilot must be fully filled and training-only')
        label_value(row)
        revised = dict(row)
        revised.update(review_status='accepted', needs_adjudication='no',
                       reviewer=CONFIRMATION_ID, annotation_version=VERSION,
                       review_confirmation_id=CONFIRMATION_ID,
                       review_confirmation_basis=USER_STATEMENT)
        accepted.append(revised)
    preflight_gold(accepted, pack['main'], set(pack['pilot']))
    return accepted


def checked_audit(pack, audit):
    if audit.get('original_source_unchanged') is not True or audit.get('locked_records') != len(pack['main']):
        raise ValueError('Require the full saved original-XML source audit')
    records = unique_rows(audit['records'])
    if set(records) != set(pack['main']):
        raise ValueError('Original audit membership differs from the locked main pack')
    for key, row in pack['main'].items():
        source = records[key]
        if (source.get('split') != row['proposed_split'] or
                canonical_newlines(source['raw_text']).strip() != canonical_newlines(row['forecast_text']).strip()):
            raise ValueError('Annotation text/split no longer matches original XML')
        flags, size = text_flags(source['raw_text'])
        if flags != source['flags'] or size != source['raw_GBK_bytes']:
            raise ValueError('Saved text-screen results changed or were modified')
    return records


def source_columns(audit_row):
    flags = audit_row['flags']
    return ['暂停待补证' if flags else '可标注',
            '；'.join(FLAG_LABELS[flag] for flag in flags) if flags else '未检出本次筛查疑点；不等公告PDF全文认证',
            audit_row['workbook'], str(audit_row['source_row']),
            '' if audit_row['raw_GBK_bytes'] is None else str(audit_row['raw_GBK_bytes'])]


def ordered_remaining(pack, name, audit):
    rows = selection(pack, name)
    return sorted(rows, key=lambda row: (bool(audit[row['record_id']]['flags']),
                  row['publication_date'], row['stock_code'], row['record_id']))


def verify_remaining_book(path, pack, name, audit):
    sheets = read_workbook(path)
    if sheets['待标注'][0] != HEADERS + EXTRA_HEADERS:
        raise ValueError('Changed remaining-workbook column schema')
    expected = ordered_remaining(pack, name, audit)
    data = sheets['待标注'][1:]
    if len(data) != len(expected):
        raise ValueError('Changed remaining membership/count')
    for cells, row in zip(data, expected):
        if cells[:2] != table_cells(row)[:2] or cells[12:18] != table_cells(row)[12:18]:
            raise ValueError('Changed locked source cells or ordering')
        if cells[18:] != source_columns(audit[row['record_id']]):
            raise ValueError('Changed source-screening status; never trust user-editable quality claims')
        if audit[row['record_id']]['flags'] and (any(cells[2:9]) or cells[9] != '未完成' or any(cells[10:12])):
            raise ValueError('A held source must not be completed or guessed before new evidence')
    return sheets


def write_remaining(pack, records, rules, audit_sha, output):
    workbooks, ledgers = {}, {}
    for name, filename in BOOK_NAMES.items():
        role = 'A' if name == 'remaining_a' else 'B'
        rows = ordered_remaining(pack, name, records)
        ready = sum(not records[row['record_id']]['flags'] for row in rows)
        hold = len(rows) - ready
        guide = [['操作', '说明'], ['本批', f'{role}共{len(rows)}条；可标注{ready}条，暂停待补证{hold}条。'],
                 ['先做哪些', f'待标注页第2至{ready + 1}行可先做；S列可筛选可标注。后面的暂停项不要填C—L。'],
                 ['暂停项', '原文有字节边界、断句或标点疑点，不等每条均已证明截断。不要补字、猜方向或填不明确凑数。'],
                 ['独立性', 'B只给原文和来源，不含A答案；第二位先独立完成，再比较，不能看答案后假称盲标。'],
                 ['当前总样本', '原1500和双标300不变，200/42已经包含其中；剩余1300/258不额外加样本。'],
                 *shared_guide(rules)[1:]]
        info = metadata(pack, name, role, {'annotation_rules_version': rules['version'],
                 'source_screening_version': SCREEN_VERSION, 'source_audit_sha256': audit_sha,
                 'usable_rows': str(ready), 'held_rows': str(hold),
                 'held_sources_must_remain_unfilled': 'yes', 'full_announcement_PDF_verified': 'no'})
        sheets = {'说明': guide,
                  '待标注': [HEADERS + EXTRA_HEADERS] +
                    [table_cells(row) + source_columns(records[row['record_id']]) for row in rows],
                  '包信息': [['字段', '值']] + [[key, value] for key, value in info.items()]}
        path = output / filename
        write_workbook(path, sheets, editable={'待标注': set(range(2, 12))},
                       dropdowns={'待标注': DROPDOWNS}, adaptive_rows=True)
        actual = verify_remaining_book(path, pack, name, records)
        if actual != sheets:
            raise AssertionError('Remaining workbook roundtrip changed cells')
        # Base importer verifies locked role/source membership; all labels stay empty.
        _, issues, report = import_book(path, pack)
        if report['counts'].get('unfinished') != len(rows) or len(issues) != len(rows):
            raise AssertionError('Remaining workbook accidentally contains prefilled answers')
        workbooks[filename] = {'role': role, 'selection': name, 'rows': len(rows), 'ready': ready,
                               'hold': hold, 'sha256': sha256(path), 'labels_filled': 0,
                               'ready_excel_rows': [2, ready + 1],
                               'split_quality_counts': dict(Counter(row['proposed_split'] + '/' +
                               ('hold' if records[row['record_id']]['flags'] else 'ready') for row in rows))}
        ledgers[name] = [{'record_id': row['record_id'], 'excel_row': i, 'split': row['proposed_split'],
                          'source_status': source_columns(records[row['record_id']])[0],
                          'flags': records[row['record_id']]['flags']} for i, row in enumerate(rows, 2)]
    manifest = {'version': SCREEN_VERSION, 'package_id': pack['package_id'],
                'rules_version': rules['version'], 'original_main_and_double_unchanged': True,
                'sampling_changed': False, 'source_texts_rewritten': False, 'workbooks': workbooks,
                'all_remaining_sources_ready': False, 'full_announcement_PDF_verified': False,
                'model_execution_performed': False}
    write_json(output / '本批manifest.json', manifest)
    return manifest, ledgers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('a', 'b', 'pack', 'rules', 'audit', 'source-archive', 'dataset-dir', 'remaining-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--confirm-user-pilot-review', action='store_true')
    args = parser.parse_args()
    if not args.confirm_user_pilot_review:
        raise PermissionError('No user pilot review confirmation supplied')
    if args.dataset_dir.exists() or args.remaining_dir.exists():
        raise FileExistsError('Use new private output directories; never overwrite existing material')
    pack = load_pack(args.pack)
    checked = [args.a, args.b, args.rules, args.audit, args.source_archive, Path(__file__)]
    checked += [Path(__file__).with_name(name) for name in
                ('annotation_validation.py', 'annotation_workbench.py', 'annotation_workbook_io.py',
                 'build_sft_dataset.py', 'audit_annotation_text_sources.py', 'apply_annotation_pilot_rules.py')]
    before = {**pack['hashes'], **fingerprints(checked)}
    rules = json.loads(args.rules.read_text(encoding='utf-8'))
    system_prompt(rules)
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    if sha256(args.source_archive) != audit['original_source_sha256']:
        raise ValueError('Original archive no longer matches the reviewed source audit')
    records = checked_audit(pack, audit)
    a_rows, a_issues, _ = import_book(args.a, pack)
    b_rows, b_issues, _ = import_book(args.b, pack)
    if a_issues or b_issues:
        raise ValueError('Current completed pilot has source/format issues')
    for book in (args.a, args.b):
        if dict(read_workbook(book)['包信息'][1:]).get('annotation_rules_version') != rules['version']:
            raise ValueError('Completed books differ from the confirmed common rule version')
    a_table = unique_rows(a_rows)
    if any(a_table[row['record_id']]['direction'] != row['direction'] for row in b_rows):
        raise ValueError('Unresolved current pilot directions')
    if sum(row['annotator_confidence'] == '低' for row in a_rows) != 31:
        raise ValueError('User confirmation refers to the current 31 low-confidence A records')
    accepted = confirm_pilot(a_rows, pack, True)
    dataset = new_private_directory(args.dataset_dir)
    remaining = new_private_directory(args.remaining_dir)
    dataset.chmod(0o700)
    remaining.chmod(0o700)
    confirmation = {'version': CONFIRMATION_ID, 'user_statement': USER_STATEMENT,
                    'user_confirmed_pilot_records': 200, 'reviewed_low_confidence_records': 31,
                    'human_acceptance_is_user_assertion_not_independent_semantic_certification': True,
                    'AI_assisted_origin_preserved': True, 'independent_human_double_annotation_verified': False,
                    'model_execution_authorized': False, 'A_workbook_sha256': sha256(args.a),
                    'B_reference_workbook_sha256': sha256(args.b), 'rules_sha256': sha256(args.rules)}
    write_json(dataset / 'review_confirmation.json', confirmation)
    accepted_path = dataset / 'user_confirmed_pilot.csv'
    write_csv(accepted_path, accepted, CSV_FIELDS + ['review_confirmation_id', 'review_confirmation_basis'])
    with (dataset / 'annotations.jsonl').open('x', encoding='utf-8', newline='\n') as target:
        for row in accepted:
            item = {'record_id': row['record_id'], 'family_id': row['family_id'],
                    'source_text': row['forecast_text'], 'publication_date': row['publication_date'],
                    'split': row['proposed_split'], 'labels': label_value(row, require_review=True),
                    'rules_version': rules['version'], 'review_confirmation_id': CONFIRMATION_ID}
            target.write(json.dumps(item, ensure_ascii=False) + '\n')
    subprocess.run([sys.executable, str(Path(__file__).with_name('build_sft_dataset.py')),
                    '--input', str(accepted_path), '--pack', str(args.pack), '--stage', 'pilot',
                    '--rules', str(args.rules), '--output-dir', str(dataset / 'sft')], check=True)
    manifest, ledgers = write_remaining(pack, records, rules, sha256(args.audit), remaining)
    write_json(dataset / 'remaining_source_ledger.json', ledgers)
    a_info = manifest['workbooks'][BOOK_NAMES['remaining_a']]
    b_info = manifest['workbooks'][BOOK_NAMES['remaining_b']]
    instructions = (f'剩余标注材料（{SCREEN_VERSION}）\n\n'
        f'A表{a_info["rows"]}条中先标{a_info["ready"]}条；B表{b_info["rows"]}条中先标{b_info["ready"]}条。\n'
        f'A待标注页第2—{a_info["ready"] + 1}行、B第2—{b_info["ready"] + 1}行是可标注区，也可筛选S列“可标注”。\n'
        f'暂停待补证的A{a_info["hold"]}/B{b_info["hold"]}行保持未完成，不猜补，不用“不明确”替代缺失正文。\n'
        '只填C—L；A/B及M—W来源/检查列不改，不插行删行，不用宏公式。\n'
        '新规则详见每份工作簿“说明”。B不含A答案，第二位先独立完成。\n'
        '返回时保留全表（包括未填暂停项），保存为已标注_1300条_A_正文筛查v3.xlsx及已标注_258条_B_正文筛查v3.xlsx。\n'
        '本批未在GitHub发布，不把工作区路径当公开下载链接；不启动训练。\n')
    (remaining / '使用说明.txt').write_text(instructions, encoding='utf-8')
    zip_path = remaining / '剩余标注材料_20261216.zip'
    names = [*BOOK_NAMES.values(), '使用说明.txt', '本批manifest.json']
    with ZipFile(zip_path, 'x', ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(remaining / name, arcname=name)
    with ZipFile(zip_path) as archive:
        if archive.testzip() is not None or sorted(archive.namelist()) != sorted(names):
            raise AssertionError('Transfer archive failed CRC/member checks')
    chat_rows = [json.loads(line) for line in (dataset / 'sft/train.jsonl').read_text().splitlines()]
    if len(chat_rows) != 200 or (dataset / 'sft/validation.jsonl').stat().st_size or (dataset / 'sft/test.jsonl').stat().st_size:
        raise AssertionError('Pilot chat data must contain 200 training records and no held-out records')
    for row, source in zip(chat_rows, accepted):
        if row['source_text'] != source['forecast_text'] or json.loads(row['messages'][-1]['content']) != label_value(source):
            raise AssertionError('Static dataset conversion changed source or labels')
        if row['messages'][0]['content'] != system_prompt(rules):
            raise AssertionError('SFT target prompt differs from current common annotation rules')
    unchanged(before)
    report = {'version': 'confirmed-pilot-and-screened-remaining-v1', 'preparation_complete': True,
              'package_id': pack['package_id'], 'rules_version': rules['version'],
              'user_confirmed_pilot_supervision': 200, 'pilot_train_only': True,
              'B42_is_reference_not_42_additional_training_examples': True,
              'full_1500_supervision_complete': False, 'source_and_label_texts_not_rewritten': True,
              'remaining_manifest': manifest, 'transfer_zip_sha256': sha256(zip_path),
              'token_budget_verified': False, 'event_producer_prompt_alignment_complete': False,
              'model_training_executed': False, 'model_inference_executed': False,
              'GitHub_or_other_external_publication_performed': False,
              'input_and_code_sha256': before,
              'dataset_output_sha256': fingerprints(path for path in dataset.rglob('*') if path.is_file()),
              'remaining_output_sha256': fingerprints(path for path in remaining.iterdir() if path.is_file())}
    write_json(dataset / 'preparation_report.json', report)
    print(json.dumps({'pilot_supervision': 200, 'train': 200, 'validation': 0, 'test': 0,
                      'remaining_A': {key: a_info[key] for key in ('rows', 'ready', 'hold')},
                      'remaining_B': {key: b_info[key] for key in ('rows', 'ready', 'hold')},
                      'preparation_report_sha256': sha256(dataset / 'preparation_report.json'),
                      'transfer_zip_sha256': sha256(zip_path), 'model_execution': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
