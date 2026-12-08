"""Synthetic input-control invariants; no real embeddings or financial claims."""
import copy
from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

import input_transform_controls as c
from frozen_event_cache_io import load_cache, text_hash
from test_frozen_event_cache_io import fixture, identity
from validation_io import sha256

DAY = '2020-01-06'
CUTOFF = date.fromisoformat(DAY).toordinal()


def edge(company, holder, sector='A', index=0):
    return {'edge_id': text_hash(f'synthetic:{company}:{holder}:{index}'), 'issuer': company,
            'holder': holder, 'share': .03 + index * .001, 'age_sessions': index,
            'sector': sector, 'sector_source_ordinal': CUTOFF - 20 if sector is not None else 0,
            'sector_available_ordinal': CUTOFF - 19 if sector is not None else 0,
            'sector_effective_ordinal': CUTOFF - 20 if sector is not None else 0,
            'edge_source_ordinal': CUTOFF - 10, 'edge_available_ordinal': CUTOFF - 9,
            'accepted_complete': False}


def graph():
    return [edge(f'C{i}', f'H{i}', 'A', i) for i in range(5)] + [
        edge(f'D{i}', f'J{i}', 'B', i) for i in range(5)] + [edge('unknown', 'private', None)]


def group(names, count=2):
    shape = (count, len(names))
    return {'values': np.arange(np.prod(shape), dtype='float32').reshape(shape),
            'mask': np.ones(shape, dtype=bool), 'source_ordinal': np.full(shape, CUTOFF - 3, dtype='int64'),
            'available_ordinal': np.full(shape, CUTOFF - 2, dtype='int64'), 'feature_names': names,
            'source_sha256': text_hash('synthetic artifact:' + str(names))}


def groups():
    return {'body': group(['body0', 'body1']), 'native': group(['lawsuit_count_5']),
            'predicted': group(['direction_改善', 'direction_恶化'])}


class GraphControlTests(unittest.TestCase):
    def test_rewire_preserves_degrees_sector_histogram_and_slot_values(self):
        original = graph(); before = copy.deepcopy(original)
        result, ledger, report = c.rewire_graph(original, DAY, seed=42, attempts_per_edge=7)
        self.assertEqual(original, before)
        self.assertEqual(c.graph_invariants(original), c.graph_invariants(result))
        self.assertGreater(report['successful_swaps'], 0)
        self.assertGreater(report['final_changed_edge_slots'], 0)
        source = {r['edge_id']: r for r in original}
        for row, origin in zip(result, ledger):
            self.assertEqual(row['holder'], source[origin['holder_origin_edge_id']]['holder'])
            self.assertEqual(row['sector'], source[origin['holder_origin_edge_id']]['sector'])
            for field in c.EDGE_FIELDS - {'holder'}:
                self.assertEqual(row[field], source[row['edge_id']][field])
        self.assertEqual(len({(r['issuer'], r['holder']) for r in result}), len(result))
        self.assertFalse(report['adequate_randomization_certified'])
        self.assertFalse(report['weighted_holder_strength_preserved'])
        self.assertFalse(report['component_structure_preserved'])
        self.assertFalse(report['formal_training_allowed'])

    def test_seed_reproducible_independent_of_input_order_and_global_rng(self):
        first = c.rewire_graph(graph(), DAY, seed=2024)
        import random
        random.seed(88); random.random()
        second = c.rewire_graph(list(reversed(graph())), DAY, seed=2024)
        self.assertEqual(first, second)

    def test_unknown_sector_blocked_not_shared_as_a_sector(self):
        rows = [edge('A', 'X', None), edge('B', 'Y', None)]
        result, _, report = c.rewire_graph(rows, DAY, seed=7)
        self.assertEqual(report['unknown_sector_blocked_edges'], 2)
        self.assertEqual(report['attempted_swaps'], 0)
        self.assertEqual(report['final_changed_edge_slots'], 0)
        self.assertEqual(sorted(rows, key=lambda r: r['edge_id']), result)

    def test_complete_bipartite_graph_cannot_swap_and_reports_zero(self):
        rows = [edge(i, j) for i in ('A', 'B') for j in ('X', 'Y')]
        _, _, report = c.rewire_graph(rows, DAY, seed=42)
        self.assertEqual(report['successful_swaps'], 0)
        self.assertEqual(report['new_pairs'], 0)

    def test_no_cross_sector_swaps(self):
        rows = [edge('A', 'X', 'first'), edge('B', 'Y', 'second')]
        result, _, report = c.rewire_graph(rows, DAY, seed=42)
        self.assertEqual(report['successful_swaps'], 0)
        self.assertEqual(c.graph_invariants(result), c.graph_invariants(rows))

    def test_duplicates_and_conflicting_company_mapping_rejected(self):
        for rows in ([edge('A', 'X'), edge('A', 'X')],
                     [edge('A', 'X', 'A'), edge('A', 'Y', 'B')]):
            with self.assertRaises(ValueError): c.rewire_graph(rows, DAY, seed=42)

    def test_future_missing_dates_and_known_sector_without_evidence_rejected(self):
        for key, value in [('edge_available_ordinal', CUTOFF + 1), ('edge_source_ordinal', 0),
                           ('sector_available_ordinal', CUTOFF + 1), ('sector_effective_ordinal', CUTOFF + 1),
                           ('sector_source_ordinal', 0), ('sector_available_ordinal', True)]:
            row = edge('A', 'X'); row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): c.rewire_graph([row], DAY, seed=42)

    def test_accepted_edges_unknown_fields_and_bad_shares_rejected(self):
        for key, value in [('accepted_complete', True), ('share', -1), ('share', 2), ('share', float('nan')),
                           ('share', True), ('age_sessions', -1), ('confidence', .99), ('label_bin', 3)]:
            row = edge('A', 'X'); row[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError): c.rewire_graph([row], DAY, seed=42)
        with self.assertRaises(ValueError): c.rewire_graph(graph(), DAY, seed=True)
        with self.assertRaises(ValueError): c.rewire_graph(graph(), DAY, seed=42, scope='accepted_financial_graph')

    def test_empty_graph_is_explicit_no_mixing(self):
        rows, ledger, report = c.rewire_graph([], DAY, seed=42)
        self.assertEqual(rows, []); self.assertEqual(ledger, [])
        self.assertEqual(report['edges'], 0); self.assertEqual(report['new_pairs'], 0)


class AnonymousControlTests(unittest.TestCase):
    def setUp(self):
        self.source = {'event_id': text_hash('synthetic-company-event'), 'stock_code': '000001',
                       'publication_date': '2020-01-03', 'available_date': DAY,
                       'body': '甲公司（000001）预计下降20%，2020年收入100万元。'}
        self.source['body_sha256'] = text_hash(self.source['body'])
        self.spans = [{'start': 0, 'end': 3, 'kind': 'company', 'literal': '甲公司', 'source_sha256': text_hash('source name')},
                      {'start': 4, 'end': 10, 'kind': 'security', 'literal': '000001', 'source_sha256': text_hash('source code')}]
        self.policy = text_hash('exact literal spans v1')

    def test_only_exact_supplied_identity_spans_replaced_financial_numbers_preserved(self):
        before = copy.deepcopy(self.source)
        ready, binding = c.anonymize_source(self.source, self.spans, policy_sha256=self.policy)
        self.assertEqual(ready['body'], '[公司]（[证券]）预计下降20%，2020年收入100万元。')
        self.assertEqual(ready['stock_code'], self.source['stock_code'])
        self.assertNotEqual(ready['event_id'], self.source['event_id'])
        self.assertEqual(self.source, before)
        self.assertFalse(binding['public_text_release_allowed'])
        self.assertFalse(binding['original_embeddings_reusable'])
        self.assertFalse(binding['routing_identity_is_prompt_input'])

    def test_no_spans_still_has_separate_control_event_id(self):
        ready, binding = c.anonymize_source(self.source, [], policy_sha256=self.policy)
        self.assertEqual(ready['body_sha256'], self.source['body_sha256'])
        self.assertNotEqual(ready['event_id'], self.source['event_id'])
        self.assertEqual(binding['replacements'], 0)

    def test_span_order_stable_and_policy_changes_identity(self):
        a = c.anonymize_source(self.source, self.spans, policy_sha256=self.policy)
        self.assertEqual(a, c.anonymize_source(self.source, list(reversed(self.spans)), policy_sha256=self.policy))
        b = c.anonymize_source(self.source, self.spans, policy_sha256=text_hash('policy2'))
        self.assertNotEqual(a[0]['event_id'], b[0]['event_id'])

    def test_overlap_wrong_literal_bounds_unknown_kind_and_unsigned_span_rejected(self):
        for key, value in [('start', -1), ('end', 200), ('literal', '不是原文'), ('kind', 'financial_number'),
                           ('source_sha256', ''), ('start', True), ('gold', '恶化')]:
            spans = copy.deepcopy(self.spans); spans[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.anonymize_source(self.source, spans, policy_sha256=self.policy)
        spans = copy.deepcopy(self.spans); spans.append(copy.deepcopy(spans[0]))
        with self.assertRaises(ValueError): c.anonymize_source(self.source, spans, policy_sha256=self.policy)

    def test_changed_source_bad_date_and_labels_rejected(self):
        for key, value in [('body_sha256', text_hash('changed')), ('available_date', '2020-01-03'),
                           ('confidence', 1), ('gold', '恶化')]:
            source = self.source | {key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.anonymize_source(source, self.spans, policy_sha256=self.policy)

    def test_anonymous_cache_requires_new_body_source_binding_and_new_key(self):
        original = fixture(); source = {k: original[k] for k in c.SOURCE_FIELDS}
        ready, _ = c.anonymize_source(source, [], policy_sha256=self.policy)
        anonymous = original | ready
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'anonymous'
            result = c.write_anonymous_cache(output, identity(), [source], {source['event_id']: []},
                                            [anonymous], policy_sha256=self.policy, scope='synthetic_cpu_only')
            self.assertTrue((output / 'anonymous_source_bindings.json').exists())
            self.assertFalse(result['real_qwen_cache_available'])
            loaded, arrays = load_cache(output / 'frozen_event_cache.json', expected_sha256=sha256(output / 'frozen_event_cache.json'))
            self.assertEqual(loaded['records'], result['records'])
            self.assertTrue(arrays['body_available'].all())
            with self.assertRaises(ValueError):
                c.write_anonymous_cache(Path(tmp) / 'wrong', identity(), [source], {source['event_id']: []},
                                        [original], policy_sha256=self.policy, scope='synthetic_cpu_only')
            self.assertFalse((Path(tmp) / 'wrong').exists())

    def test_transformed_range_must_describe_anonymous_body_not_original_tokenization(self):
        original = fixture(); source = {k: original[k] for k in c.SOURCE_FIELDS}
        spans = [{'start': 0, 'end': 2, 'kind': 'company', 'literal': '下降', 'source_sha256': text_hash('synthetic alias')}]
        ready, _ = c.anonymize_source(source, spans, policy_sha256=self.policy)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            c.write_anonymous_cache(Path(tmp) / 'wrong-range', identity(), [source], {source['event_id']: spans},
                                    [original | ready], policy_sha256=self.policy, scope='synthetic_cpu_only')

    def test_duplicate_or_missing_source_membership_rejected(self):
        source = {k: fixture()[k] for k in c.SOURCE_FIELDS}
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            c.write_anonymous_cache(Path(tmp) / 'bad', identity(), [source, source], {}, [], policy_sha256=self.policy)


class InformationControlTests(unittest.TestCase):
    def test_all_six_views_same_feature_order_dimension_and_masked_disabled_groups(self):
        source = groups(); names = None
        for mode in c.INFORMATION_MODES:
            view = c.information_view(source, count=2, asof=DAY, mode=mode)
            self.assertEqual(view['values'].shape, (2, 5))
            if names is None: names = view['feature_names']
            self.assertEqual(names, view['feature_names'])
            active = mode.split('_')
            for i, name in enumerate(names):
                self.assertEqual(view['mask'][:, i].all(), name.split(':')[0] in active)
                if name.split(':')[0] not in active: self.assertFalse(view['values'][:, i].any())
            self.assertFalse(view['native_depends_on_json_or_body'])
            self.assertFalse(view['neural_native_adapter_implemented'])
            self.assertFalse(view['training_statistics_fitted'])

    def test_native_survives_missing_body_and_invalid_predicted_json_masks(self):
        source = groups(); source['body']['mask'][:] = False; source['predicted']['mask'][:] = False
        view = c.information_view(source, count=2, asof=DAY, mode='body_native_predicted')
        self.assertTrue(view['mask'][:, 2].all())
        self.assertFalse(view['mask'][:, :2].any()); self.assertFalse(view['mask'][:, 3:].any())

    def test_inactive_nonfinite_values_are_masked_not_observed_or_imputed(self):
        source = groups(); source['body']['values'][:] = np.nan; source['body']['mask'][:] = False
        view = c.information_view(source, count=2, asof=DAY, mode='body_only')
        self.assertTrue(np.isfinite(view['values']).all()); self.assertFalse(view['mask'].any())
        source['body']['mask'][:] = True
        with self.assertRaises(ValueError): c.information_view(source, count=2, asof=DAY, mode='body_only')

    def test_future_group_is_rejected_even_when_disabled_by_control(self):
        source = groups(); source['predicted']['available_ordinal'][:] = CUTOFF + 1
        with self.assertRaises(ValueError): c.information_view(source, count=2, asof=DAY, mode='native_only')

    def test_gold_confidence_outcomes_and_unknown_group_fields_rejected(self):
        for name in ('gold_direction', 'label_bin', 'future_return', 'outcome_end', 'confidence', 'semantic_quality'):
            source = groups(); source['native']['feature_names'] = [name]
            with self.subTest(name=name), self.assertRaises(ValueError):
                c.information_view(source, count=2, asof=DAY, mode='native_only')
        source = groups(); source['native']['gold'] = '恶化'
        with self.assertRaises(ValueError): c.information_view(source, count=2, asof=DAY, mode='native_only')

    def test_dtypes_shapes_missing_source_and_bad_mode_rejected(self):
        for key, value in [('mask', np.ones((2, 1), dtype='int64')), ('values', np.zeros((1, 1), dtype='float32')),
                           ('source_sha256', ''), ('source_ordinal', np.zeros((2, 1), dtype='int64'))]:
            source = groups(); source['native'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.information_view(source, count=2, asof=DAY, mode='native_only')
        with self.assertRaises(ValueError): c.information_view(groups(), count=True, asof=DAY, mode='native_only')
        with self.assertRaises(ValueError): c.information_view(groups(), count=2, asof=DAY, mode='gold_only')

    def test_empty_predicted_body_dimensions_are_explicit_unavailable(self):
        source = {'body': group([]), 'native': group(['lawsuit_count_5']), 'predicted': group([])}
        view = c.information_view(source, count=2, asof=DAY, mode='body_native_predicted')
        self.assertEqual(view['values'].shape, (2, 1)); self.assertTrue(view['mask'].all())

    def test_input_arrays_not_mutated(self):
        source = groups(); before = copy.deepcopy(source)
        c.information_view(source, count=2, asof=DAY, mode='body_only')
        for name in source:
            for key in ('values', 'mask', 'source_ordinal', 'available_ordinal'):
                np.testing.assert_array_equal(source[name][key], before[name][key])


if __name__ == '__main__': unittest.main()
