"""Public progress and evidence boundaries; not financial-performance tests."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from preparation_progress import load_progress, validate_progress, validate_audit_summary, progress_snapshot

ROOT = Path(__file__).resolve().parents[2]


class PreparationProgressTests(unittest.TestCase):
    def setUp(self):
        self.p = load_progress(ROOT)
        self.facts = json.loads((ROOT/'docs/开题报告/北理工专硕/latex/data/audit-summary.json').read_text())

    def test_current_snapshot_and_frozen_computation(self):
        self.assertEqual(self.p['research_scope']['outcome_input_end'], '2024-07-31')
        self.assertIsNone(self.p['integrated_candidate_counts'])
        self.assertEqual(validate_audit_summary(self.facts, ROOT), self.facts)
        self.assertEqual(self.facts['preparation_progress'], progress_snapshot(ROOT))

    def test_new_sources_are_not_a_rebuilt_old_candidate_index(self):
        self.assertEqual(self.p['STAR_study_alignment']['study_rows'], 425527)
        self.assertEqual(self.p['STAR_study_alignment']['matched_listing_dates'], 575)
        self.assertEqual(self.p['archived_ordinary_candidate']['rows'], 7901837)
        self.assertFalse(self.p['archived_ordinary_candidate']['integrated_with_new_sources'])
        self.assertFalse(self.p['readiness']['complete_real_multimodal_assembly'])
        self.assertEqual(self.p['readiness']['human_accepted_gold'], 0)

    def test_reject_unknown_and_private_row_fields_recursively(self):
        for location in [[], ['sources','STAR_returns'], ['STAR_study_alignment'], ['readiness']]:
            p = deepcopy(self.p)
            node = p
            for key in location: node = node[key]
            node['raw_stock_rows'] = [{'stock_code':'SYNTHETIC'}]
            with self.assertRaises(ValueError): validate_progress(p)

    def test_reject_row_payloads_in_scalar_counts(self):
        for value in ['SYNTHETIC-ID', ['SYNTHETIC'], {'raw':'SYNTHETIC'}, True]:
            p = deepcopy(self.p)
            p['sources']['STAR_quotes']['rows'] = value
            with self.assertRaises(ValueError): validate_progress(p)

    def test_dictionary_is_not_received_data(self):
        p = deepcopy(self.p)
        p['sources']['DRETM_series']['rows'] = 1
        with self.assertRaises(ValueError): validate_progress(p)
        self.assertFalse(self.p['sources']['DRETM_series']['received'])
        p = deepcopy(self.p)
        p['sources']['DRETM_series']['received'] = True
        with self.assertRaises(ValueError): validate_progress(p)

    def test_reject_fake_gates_and_training(self):
        for key in ['accepted_graph','real_Qwen_body_cache','financial_training_completed','full_matrix_executed','integrated_candidate_index_built']:
            p = deepcopy(self.p)
            p['readiness'][key] = True
            with self.assertRaises(ValueError): validate_progress(p)
        p = deepcopy(self.p)
        p['target_semantics']['market_or_industry_subtracted'] = True
        with self.assertRaises(ValueError): validate_progress(p)

    def test_reject_inflated_independent_reconstruction_or_missing_coverage(self):
        p = deepcopy(self.p)
        p['ordinary_reconciliation']['full_independent_XML_reconstruction'] = True
        with self.assertRaises(ValueError): validate_progress(p)
        p = deepcopy(self.p)
        p['ordinary_reconciliation']['July_unmatched_keys'] = 0
        with self.assertRaises(ValueError): validate_progress(p)

    def test_audit_bundle_json_rejects_unreviewed_fields_and_credentials(self):
        for name, value in [('raw_rows', ['SYNTHETIC']), ('source_members', {'SYNTHETIC':'row'})]:
            facts = deepcopy(self.facts)
            facts[name] = value
            with self.assertRaises(ValueError): validate_audit_summary(facts, ROOT)
        facts = deepcopy(self.facts)
        facts['source_note'] = 'Signature=SYNTHETIC-SECRET'
        with self.assertRaises(ValueError): validate_audit_summary(facts, ROOT)

    def test_snapshot_boolean_cannot_be_integer_or_diverge(self):
        facts = deepcopy(self.facts)
        facts['preparation_progress']['accepted_graph'] = 0
        with self.assertRaises(ValueError): validate_audit_summary(facts, ROOT)
        facts = deepcopy(self.facts)
        facts['preparation_progress']['STAR_study_codes'] += 1
        with self.assertRaises(ValueError): validate_audit_summary(facts, ROOT)

    def test_unreviewed_remaining_arrays_or_future_study_extension_rejected(self):
        p = deepcopy(self.p)
        p['remaining'] = [{'raw':'SYNTHETIC'}]
        with self.assertRaises(ValueError): validate_progress(p)
        p = deepcopy(self.p)
        p['research_scope']['outcome_input_end'] = '2026-11-02'
        with self.assertRaises(ValueError): validate_progress(p)


if __name__ == '__main__':
    unittest.main()
