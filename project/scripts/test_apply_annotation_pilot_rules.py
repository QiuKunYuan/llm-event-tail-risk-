"""File-only tests of the explicitly authorized five-row resolution."""
import copy
import json
from pathlib import Path
import unittest

from annotation_workbench import HEADERS
from apply_annotation_pilot_rules import ROW_PAIRS, resolve_sheets, shared_guide

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    a_rows = []
    for i in range(200):
        row = [''] * 18
        row[0], row[1], row[2], row[10] = f'synthetic-{i}', f'虚构正文{i}。', '改善', '虚构原备注'
        a_rows.append(row)
    for a_line, _ in ROW_PAIRS:
        a_rows[a_line - 2][2] = '不明确'
    chosen = {b_line - 2: a_line - 2 for a_line, b_line in ROW_PAIRS}
    available = iter(i for i in range(200) if i not in chosen.values())
    b_rows = [copy.deepcopy(a_rows[chosen[i] if i in chosen else next(available)]) for i in range(42)]
    for n, (_, b_line) in enumerate(ROW_PAIRS):
        b_rows[b_line - 2][2] = '改善' if n == 4 else '恶化'
    def sheets(rows):
        return {'说明': [['旧说明', '虚构测试']], '待标注': [HEADERS] + rows,
                '包信息': [['字段', '值'], ['version', 'annotation-workbench-v1']]}
    return sheets(a_rows), sheets(b_rows)


class PilotResolutionTests(unittest.TestCase):
    def setUp(self):
        self.rules = json.loads((ROOT / '标注工作区/当前标注规则.json').read_text())

    def test_exact_five_directions_and_notes_only_with_shared_rules(self):
        a, b = fixture()
        original = copy.deepcopy((a, b))
        revised, changes = resolve_sheets(a, b, self.rules)
        self.assertEqual((a, b), original)
        self.assertEqual(revised['A']['待标注'], a['待标注'])
        self.assertEqual(len(changes), 5)
        self.assertEqual(revised['A']['说明'], revised['B']['说明'])
        changed = []
        for line, (before, after) in enumerate(zip(b['待标注'][1:], revised['B']['待标注'][1:]), 2):
            columns = {c for c, (x, y) in enumerate(zip(before, after)) if x != y}
            if columns:
                self.assertEqual(columns, {2, 10})
                self.assertEqual(after[2], '不明确')
                self.assertIn(before[10], after[10])
                changed.append(line)
        self.assertEqual(changed, [p[1] for p in ROW_PAIRS])
        self.assertIn(['automatic_gold_approval', 'no'], revised['B']['包信息'])

    def test_extra_direction_difference_is_not_silently_resolved(self):
        a, b = fixture()
        b['待标注'][1][2] = '恶化'
        with self.assertRaises(ValueError):
            resolve_sheets(a, b, self.rules)

    def test_wrong_row_identity_or_A_direction_is_rejected(self):
        for field, value in ((0, 'unknown-member'), (2, '改善')):
            a, b = fixture()
            a['待标注'][ROW_PAIRS[0][0] - 1][field] = value
            with self.assertRaises(ValueError):
                resolve_sheets(a, b, self.rules)

    def test_unsupported_or_model_authorizing_rules_are_rejected(self):
        for field, value in (('version', 'unknown'), ('training_allowed', True),
                             ('model_inference_allowed', True), ('evidence_policy', '')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                shared_guide({**self.rules, field: value})

    def test_reapplying_to_resolved_books_is_refused(self):
        a, b = fixture()
        revised, _ = resolve_sheets(a, b, self.rules)
        with self.assertRaises(ValueError):
            resolve_sheets(revised['A'], revised['B'], self.rules)

    def test_published_copies_match_manifest_and_shared_guide_without_gold(self):
        from annotation_workbook_io import read_workbook
        from validation_io import sha256
        workspace = ROOT / '标注工作区'
        manifest = json.loads((workspace / '已标注修订_manifest.json').read_text())
        self.assertEqual(manifest['rules_sha256'], sha256(workspace / '当前标注规则.json'))
        self.assertEqual(manifest['human_gold_approved'], 0)
        self.assertEqual(manifest['B_direction_cells_changed'], 5)
        self.assertEqual(manifest['source_and_evidence_cells_changed'], 0)
        books = {}
        for role, count in (('A', 200), ('B', 42)):
            entry = manifest['workbooks'][role]
            path = workspace / entry['file']
            self.assertEqual(sha256(path), entry['sha256'])
            books[role] = read_workbook(path)
            self.assertEqual(len(books[role]['待标注']) - 1, count)
            info = dict(books[role]['包信息'][1:])
            self.assertEqual(info['annotation_rules_version'], self.rules['version'])
            self.assertEqual(info['automatic_gold_approval'], 'no')
        self.assertEqual(books['A']['说明'], books['B']['说明'])
        left = {r[0]: r for r in books['A']['待标注'][1:]}
        self.assertTrue(all(left[r[0]][2] == r[2] for r in books['B']['待标注'][1:]))


if __name__ == '__main__':
    unittest.main()
