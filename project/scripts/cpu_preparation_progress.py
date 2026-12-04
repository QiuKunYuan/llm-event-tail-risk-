"""Validate public CPU-stage aggregates, never approve training or copy private rows."""
from __future__ import annotations

import json
from pathlib import Path

HASH = 'sha256'
SCHEMA = {
    'schema_version': {'autonomous-cpu-preparation-v1'},
    'baseline_commit': {'a5a2b7c0a2c2b27d089b79699b3903dc3287e90a'},
    'scope': {'independent_CPU_preparation_until_external_stage_boundary'},
    'phase': {'CPU_candidates_ready_external_review_required'},
    'source_merge': {
        'status': {'completed_source_and_full_readback_candidate_only'},
        'rows': int, 'ordinary_rows': int, 'STAR_rows': int,
        'source_csv_sha256': HASH, 'completed_receipt_sha256': HASH,
        'quote_or_return_observed_codes': int, 'quote_only_not_return_panel_codes': int,
    },
    'merged_candidate_panel': {
        'status': {'completed_mathematical_candidate_only'},
        'rows': int, 'known_candidate_outcomes': int, 'unknown_outcomes': int,
        'loss_bin_counts': {str(i): int for i in range(4)},
        'target_version_id': HASH, 'panel_sha256': HASH, 'completed_receipt_sha256': HASH,
    },
    'merged_candidate_index': {
        'status': {'completed_candidate_only'}, 'rows': int, 'folds': int,
        'index_sha256': HASH, 'completed_receipt_sha256': HASH,
    },
    'merged_candidate_readback': {
        'status': {'passed_full_independent_candidate_readback'}, 'rows': int,
        'passed': True, 'completed_receipt_sha256': HASH,
    },
    'candidate_event_versions': {
        'status': {'completed_original_source_candidates_and_CPU_cache_IO'},
        'source_rows': int, 'earnings_rows': int, 'lawsuit_rows': int,
        'producer_ready_body_rows': int, 'native_lawsuit_company_day_rows': int,
        'completed_receipt_sha256': HASH, 'acceptance_receipt_sha256': HASH,
        'historical_version_certified': False, 'revision_lineage_certified': False,
    },
    'candidate_holdings_graph': {
        'status': {'completed_candidate_structure_not_accepted'},
        'source_rows': int, 'candidate_rows': int, 'disclosure_candidates': int,
        'strict_structure_candidates': int, 'physical_snapshots': int,
        'latest_non_natural_candidate_edges': int, 'latest_candidate_issuers': int,
        'latest_shared_holder_candidates': int, 'accepted_edges': {0},
        'completed_receipt_sha256': HASH,
    },
    'CPU_batch_and_matrix_preflight': {
        'status': {'passed_limited_real_inputs_and_preparation_only_matrix'},
        'real_validation_dates': int, 'real_validation_samples': int,
        'stock_features': int, 'untrained_forward_passed': True,
        'quote_report_sha256': HASH, 'real_manifest_sha256': HASH,
        'matrix_receipt_sha256': HASH, 'declared_neural_jobs_not_executed': int,
        'synthetic_neural_smoke_runs': int, 'synthetic_tabular_smoke_passed': True,
        'pending_input_transform_controls': [
            {'degree_sector_preserving_graph_rewire', 'anonymous_text_cache',
             'native_vs_predicted_fields_information_controls'}],
        'formal_optimization_launched': False,
    },
    'real_Qwen_cache_generated': False, 'human_gold_count': {0},
    'accepted_graph_certified': False, 'historical_full_A_share_census_certified': False,
    'financial_training_completed': False, 'GPU_rented': False,
    'external_requirements': [{'ordinary_stock_master_and_DRETM_delivery',
                              'independent_manual_annotations',
                              'restricted_source_and_entity_evidence',
                              'personal_review_and_later_GPU'}],
}


def _validate(value, specification, location='CPU progress'):
    if type(specification) is dict:
        if type(value) is not dict or set(value) != set(specification):
            raise ValueError(location + ': unknown/missing aggregate fields')
        for key, expected in specification.items():
            _validate(value[key], expected, location + '.' + key)
    elif type(specification) is list:
        if type(value) is not list or not value:
            raise ValueError(location + ': nonempty unique enum list required')
        for item in value:
            _validate(item, specification[0], location)
        if len(value) != len(set(value)):
            raise ValueError(location + ': duplicate enum list entries')
    elif specification is int:
        if type(value) is not int or value < 0:
            raise ValueError(location + ': nonnegative integer required, not boolean')
    elif type(specification) is set:
        if not any(type(value) is type(item) and value == item for item in specification):
            raise ValueError(location + ': unsupported status or enum')
    elif specification == HASH:
        if (type(value) is not str or len(value) != 64 or
                any(c not in '0123456789abcdef' for c in value)):
            raise ValueError(location + ': exact SHA256 required, never a private path')
    elif type(value) is not type(specification) or value != specification:
        raise ValueError(location + ': stage evidence cannot grant certification or training')


def validate_state(state):
    _validate(state, SCHEMA)
    source, panel = state['source_merge'], state['merged_candidate_panel']
    if source['rows'] != source['ordinary_rows'] + source['STAR_rows']:
        raise ValueError('Merged source counts do not sum')
    if panel['rows'] != panel['known_candidate_outcomes'] + panel['unknown_outcomes']:
        raise ValueError('Unknown outcomes must remain in the prediction population')
    if sum(panel['loss_bin_counts'].values()) != panel['known_candidate_outcomes']:
        raise ValueError('Four bins apply only to known candidate outcomes')
    if any(state[key]['rows'] != panel['rows'] for key in
           ('merged_candidate_index', 'merged_candidate_readback')):
        raise ValueError('Index/readback populations differ from the candidate panel')
    events = state['candidate_event_versions']
    if (events['source_rows'] != events['earnings_rows'] + events['lawsuit_rows'] or
            events['producer_ready_body_rows'] > events['source_rows']):
        raise ValueError('Restored source/producer-ready body counts differ')
    graph = state['candidate_holdings_graph']
    if (graph['candidate_rows'] > graph['source_rows'] or
            graph['strict_structure_candidates'] > graph['disclosure_candidates']):
        raise ValueError('Graph structural candidates exceed their source population')
    if state['merged_candidate_index']['folds'] != 4:
        raise ValueError('Existing four-fold numerical protocol must not change')
    batch = state['CPU_batch_and_matrix_preflight']
    if batch['declared_neural_jobs_not_executed'] != 4 * 5 * 12:
        raise ValueError('Declared jobs are not the four-fold five-seed twelve-mode plan')
    if set(batch['pending_input_transform_controls']) != SCHEMA['CPU_batch_and_matrix_preflight']['pending_input_transform_controls'][0]:
        raise ValueError('Pending information controls cannot silently disappear')
    if set(state['external_requirements']) != SCHEMA['external_requirements'][0]:
        raise ValueError('External dependencies cannot silently disappear')
    return state


def load_state(repository):
    path = Path(repository) / 'project/config/cpu_preparation_state.json'
    return validate_state(json.loads(path.read_text(encoding='utf-8')))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    arguments = parser.parse_args()
    load_state(arguments.repository)
    print('Public CPU preparation aggregates validated; financial training remains blocked.')
