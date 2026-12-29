"""Synthetic file-only supervision, rule prompt and held-source tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from annotation_validation import VERSION
from annotation_workbook_io import read_workbook, write_workbook
from audit_annotation_text_sources import text_flags
from build_sft_dataset import SYSTEM_PROMPT, system_prompt
from prepare_confirmed_annotation_materials import (BOOK_NAMES, checked_audit, confirm_pilot,
                                                   verify_remaining_book, write_remaining)

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    rows = []
    for i in range(5):
        day = '2018-02-12' if i < 3 else '2020-02-12' if i == 3 else '2021-02-12'
        text = f'虚构{i}，净利润同比增长20%，原因是销量增加。' if i < 4 else '虚构4，原始正文未结束'
        rows.append({'record_id': f'synthetic-{i}', 'family_id': f'synthetic-family-{i}',
                     'forecast_object': '1', 'stock_code': '000001', 'publication_date': day,
                     'report_date': day, 'forecast_text': text,
                     'proposed_split': 'train' if i < 3 else 'validation' if i == 3 else 'test'})
    pack = {'main': {r['record_id']: r for r in rows},
            'pilot': {r['record_id']: r for r in rows[:3]},
            'double': {rows[1]['record_id']: rows[1], rows[4]['record_id']: rows[4]},
            'package_id': 'synthetic-material-pack'}
    completed = [{**r, 'direction': '改善', 'causes_json': '["销量增加"]',
                  'evidence_json': json.dumps([r['forecast_text']], ensure_ascii=False),
                  'work_status': '已填写', 'annotator_confidence': '低', 'annotator_note': '虚构人工复核疑问',
                  'review_status': 'pending', 'needs_adjudication': 'yes', 'reviewer': '',
                  'annotation_version': VERSION} for r in rows[:3]]
    sources = []
    for i, row in enumerate(rows):
        flags, size = text_flags(row['forecast_text'])
        sources.append({'record_id': row['record_id'], 'split': row['proposed_split'],
                        'raw_text': row['forecast_text'], 'flags': flags, 'raw_GBK_bytes': size,
                        'workbook': 'synthetic_source.xlsx', 'source_row': i + 2})
    audit = {'original_source_unchanged': True, 'locked_records': len(rows), 'records': sources}
    return pack, completed, audit


class ConfirmedMaterialTests(unittest.TestCase):
    def setUp(self):
        self.pack, self.rows, self.audit = fixture()
        self.rules = json.loads((ROOT / '标注工作区/当前标注规则.json').read_text())

    def test_acceptance_requires_explicit_confirmation_and_preserves_labels(self):
        before = copy.deepcopy(self.rows)
        with self.assertRaises(PermissionError):
            confirm_pilot(self.rows, self.pack, False)
        accepted = confirm_pilot(self.rows, self.pack, True)
        self.assertEqual(self.rows, before)
        for row, original in zip(accepted, self.rows):
            self.assertEqual(row['review_status'], 'accepted')
            self.assertEqual(row['needs_adjudication'], 'no')
            self.assertEqual(row['annotator_confidence'], '低')
            self.assertEqual(row['evidence_json'], original['evidence_json'])
            self.assertTrue(row['reviewer'].startswith('user-confirmed-A200'))

    def test_unfinished_nontrain_or_tampered_source_cannot_be_accepted(self):
        for field, value in (('work_status', '未完成'), ('proposed_split', 'test'),
                             ('forecast_text', '改写源正文')):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                confirm_pilot(rows, self.pack, True)

    def test_current_rules_are_bound_to_prompt_and_legacy_default_unchanged(self):
        self.assertEqual(system_prompt(), SYSTEM_PROMPT)
        prompt = system_prompt(self.rules)
        for key in ('direction_policy', 'interval_policy', 'metric_policy', 'period_policy'):
            self.assertIn(self.rules[key], prompt)
        with self.assertRaises(ValueError):
            system_prompt({**self.rules, 'version': 'unknown'})

    def test_audit_flags_and_membership_cannot_be_forged(self):
        checked = checked_audit(self.pack, self.audit)
        self.assertTrue(checked['synthetic-4']['flags'])
        for change in ('flags', 'membership', 'source'):
            audit = copy.deepcopy(self.audit)
            if change == 'flags': audit['records'][-1]['flags'] = []
            elif change == 'membership': audit['records'].pop()
            else: audit['records'][0]['raw_text'] += '改写'
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked_audit(self.pack, audit)

    def test_remaining_books_keep_members_and_empty_answers_with_source_gate(self):
        audit = checked_audit(self.pack, self.audit)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, ledgers = write_remaining(self.pack, audit, self.rules, 'a' * 64, root)
            self.assertEqual(manifest['workbooks'][BOOK_NAMES['remaining_a']]['rows'], 2)
            self.assertEqual(manifest['workbooks'][BOOK_NAMES['remaining_a']]['ready'], 1)
            self.assertEqual(manifest['workbooks'][BOOK_NAMES['remaining_a']]['hold'], 1)
            for name, filename in BOOK_NAMES.items():
                sheets = verify_remaining_book(root / filename, self.pack, name, audit)
                self.assertTrue(all(not any(row[2:9]) and row[9] == '未完成' for row in sheets['待标注'][1:]))
                self.assertEqual(len(ledgers[name]), len(sheets['待标注']) - 1)

    def test_held_sources_cannot_be_marked_safe_or_completed(self):
        audit = checked_audit(self.pack, self.audit)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_remaining(self.pack, audit, self.rules, 'a' * 64, root)
            original = read_workbook(root / BOOK_NAMES['remaining_a'])
            for mutation in ('quality', 'answer'):
                sheets = copy.deepcopy(original)
                held = sheets['待标注'][-1]
                if mutation == 'quality': held[18] = '可标注'
                else: held[2], held[9] = '不明确', '已填写'
                path = root / (mutation + '.xlsx')
                write_workbook(path, sheets)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    verify_remaining_book(path, self.pack, 'remaining_a', audit)


if __name__ == '__main__':
    unittest.main()
