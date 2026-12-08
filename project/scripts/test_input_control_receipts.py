"""Reject private fields and readiness upgrades; matrix remains preparation only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from frozen_event_cache_io import text_hash
from input_control_receipts import DATES, INFORMATION_DATES, RUNTIME, load_receipt, validate_receipt
from input_transform_controls import CONTROL_NAMES
import prepare_experiment_matrix as matrix

ROOT = Path(__file__).resolve().parents[2]


def receipt():
    return {'schema': 'input-controls-cpu-validation-v1',
            'scope': 'CPU_candidate_input_controls_not_financial_results',
            'implemented_controls': list(CONTROL_NAMES), 'candidate_validation_passed': True,
            'graph': {'snapshots': [{'asof': day, 'edges': 10, 'unknown_sector_blocked_edges': 3,
                       'attempted_swaps': 100, 'successful_swaps': 20, 'final_changed_edge_slots': 5,
                       'new_pairs': 5} for day in DATES], 'degree_and_holder_sector_invariants_passed': True,
                      'weighted_holder_strength_preserved': False, 'adequate_randomization_certified': False,
                      'historical_sector_mapping_certified': False, 'accepted_edges': 0},
            'anonymous': {'source_ready_rows': 8, 'rows_with_replacements': 3, 'literal_replacements': 5,
                          'unchanged_body_rows': 5, 'source_readback_passed': True, 'latest_names_used': False,
                          'anonymity_certified': False, 'real_anonymous_vectors_generated': False,
                          'original_embeddings_reusable': False, 'routing_identity_in_prompt': False,
                          'cache_status': 'unavailable_no_frozen_model'},
            'information': [{'date': day, 'candidate_rows': 4, 'native_features': 3, 'modes_checked': 6,
                             'independent_source_counts_passed': True, 'body_vectors_available': False,
                             'predicted_fields_available': False, 'native_survives_missing_body_and_json': True}
                            for day in INFORMATION_DATES],
            'source_and_code_unchanged': True, 'source_sha256': [text_hash('synthetic source')],
            'private_artifact_inventory_sha256': text_hash('synthetic inventory'),
            'real_Qwen_cache_generated': False, 'neural_native_adapter_implemented': False,
            'full_multimodal_training_batches_ready': False, 'formal_optimization_launched': False,
            'GPU_used': False, 'human_gold_count': 0, 'runtime_dependencies': list(RUNTIME)}


class ReceiptTests(unittest.TestCase):
    def test_valid_closed_schema_without_readiness_upgrades(self):
        original = receipt(); before = copy.deepcopy(original)
        self.assertEqual(validate_receipt(original), original)
        self.assertEqual(original, before)

    def test_unknown_nested_private_fields_rejected(self):
        for location, key, value in [('root', 'private_path', '/private/records'), ('anonymous', 'body', '原始正文'),
                                      ('graph', 'holder_ids', ['private-id']), ('information', 'stock_codes', ['000001'])]:
            report = receipt()
            target = report if location == 'root' else report[location][0] if location == 'information' else report[location]
            target[key] = value
            with self.subTest(location=location), self.assertRaises(ValueError): validate_receipt(report)

    def test_certification_real_cache_gold_and_training_upgrades_rejected(self):
        for key, value in [('formal_optimization_launched', True), ('GPU_used', True), ('human_gold_count', 1),
                           ('human_gold_count', False), ('real_Qwen_cache_generated', True),
                           ('neural_native_adapter_implemented', True), ('full_multimodal_training_batches_ready', True)]:
            report = receipt(); report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)
        for key in ('historical_sector_mapping_certified', 'adequate_randomization_certified', 'weighted_holder_strength_preserved'):
            report = receipt(); report['graph'][key] = True
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)

    def test_booleans_cannot_be_counts_or_integers_as_flags(self):
        report = receipt(); report['graph']['snapshots'][0]['edges'] = True
        with self.assertRaises(ValueError): validate_receipt(report)
        report = receipt(); report['anonymous']['source_readback_passed'] = 1
        with self.assertRaises(ValueError): validate_receipt(report)
        report = receipt(); report['information'][0]['native_features'] = True
        with self.assertRaises(ValueError): validate_receipt(report)

    def test_snapshot_dates_order_and_count_conservation_rejected(self):
        for key, value in [('asof', '2026-12-08'), ('unknown_sector_blocked_edges', 11), ('successful_swaps', 101),
                           ('final_changed_edge_slots', 11), ('new_pairs', 6), ('edges', -1)]:
            report = receipt(); report['graph']['snapshots'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)
        report = receipt(); report['graph']['snapshots'].reverse()
        with self.assertRaises(ValueError): validate_receipt(report)

    def test_empty_real_graph_receipt_refused_even_with_true_invariant_flags(self):
        report = receipt()
        for row in report['graph']['snapshots']:
            for key in set(row) - {'asof'}: row[key] = 0
        with self.assertRaises(ValueError): validate_receipt(report)

    def test_anonymous_bounds_and_false_public_safety_rejected(self):
        for key, value in [('rows_with_replacements', 9), ('unchanged_body_rows', 9), ('literal_replacements', 2),
                           ('latest_names_used', True), ('anonymity_certified', True), ('original_embeddings_reusable', True),
                           ('cache_status', 'real_cache_ready')]:
            report = receipt(); report['anonymous'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)

    def test_missing_controls_or_runtime_dependencies_rejected(self):
        for key in ('implemented_controls', 'runtime_dependencies'):
            report = receipt(); report[key].pop()
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)

    def test_bad_hash_private_paths_duplicate_and_object_entries_rejected(self):
        for value in ([], ['/private/file'], ['a' * 64, 'a' * 64], [{'path': '/private/file'}]):
            report = receipt(); report['source_sha256'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): validate_receipt(report)

    def test_information_has_positive_rows_and_no_false_available_vectors(self):
        for key, value in [('candidate_rows', 0), ('body_vectors_available', True), ('predicted_fields_available', True),
                           ('modes_checked', 5), ('independent_source_counts_passed', False)]:
            report = receipt(); report['information'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_receipt(report)

    def test_matrix_without_receipt_does_not_claim_controls_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = matrix.preflight(ROOT / 'project/config/experiment_protocol.json', Path(tmp) / 'matrix')
            self.assertEqual(result['pending_input_transform_controls'], list(CONTROL_NAMES))
            self.assertEqual(result['validated_input_transform_controls'], [])
            self.assertIsNone(result['input_controls_receipt_sha256'])

    def test_matrix_with_receipt_records_candidate_controls_but_still_blocks_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'receipt.json'; path.write_text(json.dumps(receipt()))
            load_receipt(path)
            result = matrix.preflight(ROOT / 'project/config/experiment_protocol.json', Path(tmp) / 'matrix',
                                      input_controls_receipt=path)
            self.assertEqual(result['pending_input_transform_controls'], [])
            self.assertEqual(result['validated_input_transform_controls'], list(CONTROL_NAMES))
            self.assertEqual(result['declared_neural_jobs'], 240)
            self.assertTrue(set(RUNTIME) <= set(result['blockers']))
            self.assertFalse(result['formal_optimization_launched']); self.assertFalse(result['GPU_required_now'])
            self.assertEqual(result['input_transform_runtime_dependencies'], list(RUNTIME))

    def test_bad_receipt_refused_before_output_directory_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'receipt.json'; bad = receipt(); bad['human_gold_count'] = 200
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError): matrix.preflight(ROOT / 'project/config/experiment_protocol.json',
                                                                Path(tmp) / 'bad', input_controls_receipt=path)
            self.assertFalse((Path(tmp) / 'bad').exists())


if __name__ == '__main__': unittest.main()
