"""Apply the user's five-row A-policy resolution; publish only the named A/B copies.

No model execution, automatic Gold approval, or claim of independent annotation.
Original uploads and the locked package are never overwritten.
"""
import argparse
import copy
import json
from pathlib import Path

from annotation_workbench import DROPDOWNS, HEADERS, import_book, write_csv
from annotation_validation import load_pack
from annotation_workbook_io import read_workbook, write_workbook
from validation_io import fingerprints, new_private_directory, sha256, unchanged, write_json

ROW_PAIRS = ((18, 5), (50, 10), (61, 12), (96, 18), (132, 28))
OUTPUT_NAMES = {'A': '已标注_200条_A_正文核查v2.xlsx', 'B': '已标注_42条_B_正文核查v2.xlsx'}
RULE_KEYS = ('source_text_policy', 'direction_policy', 'interval_policy', 'metric_policy',
             'period_policy', 'cause_policy', 'evidence_policy', 'completion_policy',
             'provenance_policy', 'gold_policy')


def shared_guide(rules):
    if rules.get('version') != 'annotation-rules-A-v1-2026-12-15':
        raise ValueError('Unknown rule version; do not silently replace the user-confirmed policy')
    if any(type(rules.get(k)) is not str or not rules[k].strip() for k in RULE_KEYS):
        raise ValueError('Missing shared annotation rules')
    if rules.get('training_allowed') is not False or rules.get('model_inference_allowed') is not False:
        raise ValueError('Annotation preparation never authorizes model execution')
    titles = ('正文与来源', '变化方向', '区间偏向', '指标优先级', '期间优先级',
              '原因', '逐字证据', '填写与置信度', '来源与独立性', '金标边界')
    return [['操作', '说明'], ['共同规则版本', rules['version']],
            ['本次修改', '用户确认沿用A：B第5、10、12、18、28行方向统一为不明确；保留原文、原因、证据与原提交。'],
            ['只填C—L', 'A/B及M—R源列不能改，正文不补写，不插行、删行，不用宏、公式或外链。'],
            *[[title, rules[key]] for title, key in zip(titles, RULE_KEYS)],
            ['保存与协作', '指定200A/42B完成副本按用户指令上传GitHub；可能公开，不扩大全量数据或剩余批次。'],
            ['显示', '正文单元格可查看编辑栏或调整行高；显示适配不认证原公告PDF全文。']]


def resolve_sheets(a, b, rules):
    guide = shared_guide(rules)
    revised = {'A': copy.deepcopy(a), 'B': copy.deepcopy(b)}
    if a['待标注'][0] != HEADERS or b['待标注'][0] != HEADERS:
        raise ValueError('Changed workbook schema')
    if len(a['待标注']) != 201 or len(b['待标注']) != 43:
        raise ValueError('Expected exact 200/42 pilot workbooks')
    left = {row[0]: row for row in a['待标注'][1:]}
    right = {row[0]: row for row in b['待标注'][1:]}
    if len(left) != 200 or len(right) != 42 or not set(right) <= set(left):
        raise ValueError('Missing, duplicate or non-overlapping members')
    expected_ids, changes = set(), []
    for a_line, b_line in ROW_PAIRS:
        first, second = a['待标注'][a_line - 1], b['待标注'][b_line - 1]
        if first[0] != second[0] or first[2] != '不明确' or second[2] not in ('恶化', '改善'):
            raise ValueError('Uploads differ from the five-row user-authorized resolution')
        expected_ids.add(first[0])
        target = revised['B']['待标注'][b_line - 1]
        original_note = target[10]
        target[2] = '不明确'
        target[10] = ('按用户2026-12-15确认沿用A口径修订：正文只给本期盈亏，缺少整体比较基准或明确变化方向，'
                      '现标不明确；保留原因和逐字证据，不补写同比变化。修订前备注：' + original_note)
        changes.append({'record_id': first[0], 'A_excel_row': a_line, 'B_excel_row': b_line,
                        'old_direction': second[2], 'new_direction': '不明确',
                        'old_note': original_note, 'new_note': target[10]})
    actual_ids = {key for key, row in right.items() if row[2] != left[key][2]}
    if actual_ids != expected_ids:
        raise ValueError('Additional or missing direction differences; do not silently resolve them')
    if revised['A']['待标注'] != a['待标注']:
        raise AssertionError('A answers must not change')
    for original, result in zip(b['待标注'][1:], revised['B']['待标注'][1:]):
        allowed = {2, 10} if original[0] in expected_ids else set()
        if any(x != y for c, (x, y) in enumerate(zip(original, result)) if c not in allowed):
            raise AssertionError('Changed a non-authorized annotation or source field')
    for role in ('A', 'B'):
        revised[role]['说明'] = copy.deepcopy(guide)
        metadata = revised[role]['包信息']
        existing = {row[0] for row in metadata[1:]}
        if {'annotation_rules_version', 'direction_resolution', 'automatic_gold_approval'} & existing:
            raise ValueError('Already-resolved workbook; preserve its version instead of overwriting')
        metadata.extend([['annotation_rules_version', rules['version']],
                         ['direction_resolution', 'user_confirmed_A_policy_five_B_rows_2026-12-15'],
                         ['automatic_gold_approval', 'no']])
    return revised, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True)
    parser.add_argument('--b', type=Path, required=True)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--publish-dir', type=Path, required=True)
    parser.add_argument('--confirm-user-resolution', action='store_true')
    args = parser.parse_args()
    if not args.confirm_user_resolution:
        raise PermissionError('Require the separately confirmed five-row user resolution')
    repository = Path(__file__).resolve().parents[2]
    if args.publish_dir.resolve() != repository / '标注工作区':
        raise ValueError('Only the explicit annotation collaboration directory is publishable')
    targets = [args.publish_dir / OUTPUT_NAMES[role] for role in ('A', 'B')]
    manifest_path = args.publish_dir / '已标注修订_manifest.json'
    if any(path.exists() for path in targets + [manifest_path]):
        raise FileExistsError('Never overwrite existing user-completed workbooks or their manifest')
    pack = load_pack(args.pack)
    checked = [args.a, args.b, args.rules, Path(__file__), repository / 'project/config/model_execution_policy.json']
    checked += [Path(__file__).with_name(name) for name in
                ('annotation_workbench.py', 'annotation_validation.py', 'annotation_workbook_io.py', 'validation_io.py')]
    before = {**pack['hashes'], **fingerprints(checked)}
    a_rows, a_issues, _ = import_book(args.a, pack)
    b_rows, b_issues, _ = import_book(args.b, pack)
    if a_issues or b_issues:
        raise ValueError('Resolve source/format issues before applying direction agreement')
    rules = json.loads(args.rules.read_text(encoding='utf-8'))
    revised, changes = resolve_sheets(read_workbook(args.a), read_workbook(args.b), rules)
    out = new_private_directory(args.output_dir)
    private_books, summaries, imported = {}, {}, {}
    for role in ('A', 'B'):
        path = out / OUTPUT_NAMES[role]
        write_workbook(path, revised[role], editable={'待标注': set(range(2, 12))},
                       dropdowns={'待标注': DROPDOWNS}, adaptive_rows=True)
        rows, issues, summary = import_book(path, pack)
        if issues:
            raise AssertionError('Resolved workbook failed import')
        if read_workbook(path) != revised[role]:
            raise AssertionError('Workbook roundtrip changed stored cells')
        private_books[role], summaries[role] = path, summary
        imported[role] = {r['record_id']: r for r in rows}
        write_csv(out / f'{role}_修订草稿_非Gold.csv', rows)
    if any(imported['A'][key]['direction'] != row['direction'] for key, row in imported['B'].items()):
        raise AssertionError('The authorized five-row resolution did not align all 42 directions')
    unchanged(before)
    public_books = {}
    for role in ('A', 'B'):
        path = args.publish_dir / OUTPUT_NAMES[role]
        write_workbook(path, revised[role], editable={'待标注': set(range(2, 12))},
                       dropdowns={'待标注': DROPDOWNS}, adaptive_rows=True)
        if read_workbook(path) != revised[role]:
            raise AssertionError('Published copy differs from validated private workbook')
        public_books[role] = {'file': path.name, 'rows': len(imported[role]), 'sha256': sha256(path)}
    manifest = {'version': 'user-confirmed-A-pilot-resolution-v1', 'rules_version': rules['version'],
                'rules_sha256': sha256(args.rules), 'package_id': pack['package_id'],
                'workbooks': public_books, 'A_annotation_cells_changed': 0, 'B_direction_cells_changed': 5,
                'B_resolution_notes_changed': 5, 'source_and_evidence_cells_changed': 0,
                'shared_guide_rows_identical': True, 'source_full_announcement_PDF_verified': False,
                'post_resolution_equal_direction_pairs': 42, 'post_resolution_total_pairs': 42,
                'post_resolution_comparison_is_not_independent_human_agreement': True,
                'A_low_confidence_requires_review': sum(r['annotator_confidence'] == '低' for r in a_rows),
                'human_gold_approved': 0, 'training_executed': False, 'model_inference_executed': False,
                'remaining_1300_258_ready': False}
    write_json(manifest_path, manifest)
    unchanged(before)
    report = {**manifest, 'resolution_complete': True, 'user_instruction': rules['user_instruction'],
              'changes': changes, 'import_summaries': summaries, 'original_uploads_unchanged': True,
              'input_and_code_sha256': before, 'public_manifest_sha256': sha256(manifest_path),
              'public_workbooks': public_books}
    write_json(out / 'resolution_report.json', report)
    print(json.dumps({'resolution_report_sha256': sha256(out / 'resolution_report.json'),
                      'changed_B_directions': 5, 'source_and_evidence_cells_changed': 0,
                      'equal_direction_pairs': 42, 'originals_unchanged': True,
                      'human_gold_approved': 0, 'public_workbooks': public_books}, ensure_ascii=False))


if __name__ == '__main__':
    main()
