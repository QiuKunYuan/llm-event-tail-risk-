"""Closed-schema public CPU control receipts; never approve training or certification."""
import json
from pathlib import Path

from frozen_event_cache_io import is_hash
from input_transform_controls import CONTROL_NAMES

DATES = ('2021-06-30', '2021-12-31', '2022-06-30', '2022-12-30',
         '2023-06-30', '2023-12-29', '2024-06-28', '2024-07-24')
INFORMATION_DATES = ('2021-01-04', '2024-07-24')
RUNTIME = ('accepted_graph_and_historical_sector_evidence', 'real_separate_anonymous_Qwen_producer',
           'complete_real_information_matched_batches_and_training_adapter')


def exact(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError('Unknown/missing receipt fields: private rows and paths are forbidden')


def literal(value, expected):
    if type(value) is not type(expected) or value != expected:
        raise ValueError('Receipt literal type/value mismatch; cannot promote certification')


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError('Count must be nonnegative integer, never boolean')


def validate_receipt(report):
    exact(report, {'schema', 'scope', 'implemented_controls', 'candidate_validation_passed', 'graph', 'anonymous',
                   'information', 'source_and_code_unchanged', 'source_sha256', 'private_artifact_inventory_sha256',
                   'real_Qwen_cache_generated', 'neural_native_adapter_implemented', 'full_multimodal_training_batches_ready',
                   'formal_optimization_launched', 'GPU_used', 'human_gold_count', 'runtime_dependencies'})
    literal(report['schema'], 'input-controls-cpu-validation-v1')
    literal(report['scope'], 'CPU_candidate_input_controls_not_financial_results')
    literal(report['implemented_controls'], list(CONTROL_NAMES))
    literal(report['runtime_dependencies'], list(RUNTIME))
    for key in ('candidate_validation_passed', 'source_and_code_unchanged'):
        literal(report[key], True)
    for key in ('real_Qwen_cache_generated', 'neural_native_adapter_implemented', 'full_multimodal_training_batches_ready',
                'formal_optimization_launched', 'GPU_used'):
        literal(report[key], False)
    literal(report['human_gold_count'], 0)
    hashes = report['source_sha256']
    if (type(hashes) is not list or not hashes or any(not is_hash(h) for h in hashes) or
            hashes != sorted(set(hashes)) or not is_hash(report['private_artifact_inventory_sha256'])):
        raise ValueError('Exact SHA256 identities required, no private paths')
    graph = report['graph']
    exact(graph, {'snapshots', 'degree_and_holder_sector_invariants_passed', 'weighted_holder_strength_preserved',
                  'adequate_randomization_certified', 'historical_sector_mapping_certified', 'accepted_edges'})
    literal(graph['degree_and_holder_sector_invariants_passed'], True)
    for key in ('weighted_holder_strength_preserved', 'adequate_randomization_certified', 'historical_sector_mapping_certified'):
        literal(graph[key], False)
    literal(graph['accepted_edges'], 0)
    snapshots = graph['snapshots']
    if type(snapshots) is not list or len(snapshots) != len(DATES):
        raise ValueError('Eight independent graph snapshots required')
    for day, row in zip(DATES, snapshots):
        exact(row, {'asof', 'edges', 'unknown_sector_blocked_edges', 'attempted_swaps', 'successful_swaps',
                    'final_changed_edge_slots', 'new_pairs'})
        literal(row['asof'], day)
        for key in set(row) - {'asof'}: count(row[key])
        if row['edges'] == 0:
            raise ValueError('Empty real candidate graph cannot validate a rewire control')
        if (row['unknown_sector_blocked_edges'] > row['edges'] or
                row['successful_swaps'] > row['attempted_swaps'] or row['final_changed_edge_slots'] > row['edges'] or
                row['new_pairs'] > row['final_changed_edge_slots']):
            raise ValueError('Graph control counts violate conservation')
    anonymous = report['anonymous']
    exact(anonymous, {'source_ready_rows', 'rows_with_replacements', 'literal_replacements', 'unchanged_body_rows',
                      'source_readback_passed', 'latest_names_used', 'anonymity_certified', 'real_anonymous_vectors_generated',
                      'original_embeddings_reusable', 'routing_identity_in_prompt', 'cache_status'})
    for key in ('source_ready_rows', 'rows_with_replacements', 'literal_replacements', 'unchanged_body_rows'):
        count(anonymous[key])
    if (anonymous['rows_with_replacements'] > anonymous['source_ready_rows'] or
            anonymous['unchanged_body_rows'] > anonymous['source_ready_rows'] or
            anonymous['literal_replacements'] < anonymous['rows_with_replacements']):
        raise ValueError('Anonymous input counts violate bounds')
    literal(anonymous['source_readback_passed'], True)
    for key in ('latest_names_used', 'anonymity_certified', 'real_anonymous_vectors_generated',
                'original_embeddings_reusable', 'routing_identity_in_prompt'):
        literal(anonymous[key], False)
    literal(anonymous['cache_status'], 'unavailable_no_frozen_model')
    information = report['information']
    if type(information) is not list or len(information) != len(INFORMATION_DATES):
        raise ValueError('Two limited native-control validation dates required')
    for day, row in zip(INFORMATION_DATES, information):
        exact(row, {'date', 'candidate_rows', 'native_features', 'modes_checked', 'independent_source_counts_passed',
                    'body_vectors_available', 'predicted_fields_available', 'native_survives_missing_body_and_json'})
        literal(row['date'], day); count(row['candidate_rows'])
        if row['candidate_rows'] == 0: raise ValueError('Empty native validation rejected')
        literal(row['native_features'], 3); literal(row['modes_checked'], 6)
        for key in ('independent_source_counts_passed', 'native_survives_missing_body_and_json'):
            literal(row[key], True)
        for key in ('body_vectors_available', 'predicted_fields_available'):
            literal(row[key], False)
    return report


def load_receipt(path):
    return validate_receipt(json.loads(Path(path).read_text(encoding='utf-8')))
