"""Public CPU status rejects private rows and unearned stage upgrades."""
from copy import deepcopy
from pathlib import Path
import unittest

from cpu_preparation_progress import load_state, validate_state


class CPUPreparationProgressTests(unittest.TestCase):
    def setUp(self):
        self.state = load_state(Path(__file__).resolve().parents[2])

    def test_current_candidate_status_not_financial_training(self):
        self.assertTrue(self.state['merged_candidate_readback']['passed'])
        self.assertFalse(self.state['financial_training_completed'])
        self.assertFalse(self.state['real_Qwen_cache_generated'])

    def test_private_fields_refused_at_each_level(self):
        for field in ('stock_code', 'body', 'nodes', 'edges', 'Signature', 'private_path'):
            for location in ('source_merge', 'candidate_event_versions', 'candidate_holdings_graph'):
                state = deepcopy(self.state); state[location][field] = 'private_fixture'
                with self.subTest(field=field, location=location), self.assertRaises(ValueError):
                    validate_state(state)

    def test_boolean_not_integer_and_no_negative_counts(self):
        for value in (True, -1, 8.0, '8'):
            state = deepcopy(self.state); state['merged_candidate_panel']['rows'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): validate_state(state)

    def test_population_and_unknown_conservation(self):
        for location, field in (('source_merge', 'ordinary_rows'),
                                ('merged_candidate_panel', 'unknown_outcomes'),
                                ('merged_candidate_readback', 'rows')):
            state = deepcopy(self.state); state[location][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError): validate_state(state)

    def test_certification_and_gold_cannot_be_self_upgraded(self):
        for field in ('real_Qwen_cache_generated', 'accepted_graph_certified',
                      'historical_full_A_share_census_certified', 'financial_training_completed',
                      'GPU_rented', 'human_gold_count'):
            state = deepcopy(self.state); state[field] = 1 if field == 'human_gold_count' else True
            with self.subTest(field=field), self.assertRaises(ValueError): validate_state(state)
        state = deepcopy(self.state); state['candidate_holdings_graph']['accepted_edges'] = 1
        with self.assertRaises(ValueError): validate_state(state)

    def test_hash_not_private_path(self):
        state = deepcopy(self.state); state['source_merge']['source_csv_sha256'] = '/private/returns.csv'
        with self.assertRaises(ValueError): validate_state(state)

    def test_unfinished_controls_and_external_requirements_cannot_disappear(self):
        for location, field in ((None, 'external_requirements'),
                               ('CPU_batch_and_matrix_preflight', 'pending_input_transform_controls')):
            for value in ([], ['private_text'], [{'body': 'private'}]):
                state = deepcopy(self.state)
                target = state if location is None else state[location]
                target[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError): validate_state(state)

    def test_planned_jobs_not_execution_and_bin_total_checked(self):
        state = deepcopy(self.state); state['CPU_batch_and_matrix_preflight']['formal_optimization_launched'] = True
        with self.assertRaises(ValueError): validate_state(state)
        state = deepcopy(self.state); state['merged_candidate_panel']['loss_bin_counts']['0'] += 1
        with self.assertRaises(ValueError): validate_state(state)
        state = deepcopy(self.state); state['CPU_batch_and_matrix_preflight']['declared_neural_jobs_not_executed'] = 420
        with self.assertRaises(ValueError): validate_state(state)


if __name__ == '__main__': unittest.main()
