"""Closed public progress schema, separate from the frozen numerical protocol."""
from datetime import date
import hashlib
import json
from pathlib import Path
import re

SOURCE_IDS = {'ordinary_returns','ordinary_quotes','ordinary_july','code_history','delist_information',
              'STAR_quotes','STAR_returns','STAR_stock_master','earnings_announcements','lawsuits',
              'shareholders','industry_returns','industry_history','ordinary_stock_master','DRETM_series'}
AUDIT_SCOPES = {'historical_full_source','full_core_fields_resumed','full_supplement_keys',
                'code_begin_dates_not_listing_dates','listing_date_range_not_delisting_census',
                'full_source_keys','full_observed_study_listing_date_match',
                'historical_received_not_graph_accepted','historical_recovered_fields','not_received','dictionary_only'}
REMAINING = {'ordinary_listing_identity_baseline','explicit_market_series_delivery_and_scope',
             'source_precedence_and_targeted_valuation_rules','accepted_manual_annotations',
             'accepted_holding_versions_and_entities','new_merged_candidate_products_and_readback',
             'real_event_version_flow_and_frozen_cache','complete_real_multimodal_assembly',
             'formal_optimizer_scheduler_and_GPU_smoke'}


def keys(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError('Unreviewed or missing public fields')


def integer(value, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not int or value < 0:
        raise ValueError('Public count must be a nonnegative integer')


def boolean(value):
    if type(value) is not bool:
        raise ValueError('Expected an explicit boolean')


def iso(value, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not str or date.fromisoformat(value).isoformat() != value:
        raise ValueError('Expected canonical ISO date')


def sha(value, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not str or not re.fullmatch('[a-f0-9]{64}', value):
        raise ValueError('Expected SHA256, not source contents or credentials')


def counts(value, names, booleans=()):
    keys(value, names)
    for name, item in value.items():
        boolean(item) if name in booleans else integer(item)


def validate_progress(p):
    keys(p, ['schema_version','revision','as_of','frozen_computation','target_semantics','research_scope',
             'sources','ordinary_reconciliation','STAR_study_alignment','delist_scope','market_scope',
             'archived_ordinary_candidate','integrated_candidate_counts','readiness','remaining'])
    if p['schema_version'] != 'preparation-progress-v1':
        raise ValueError('Unknown progress schema')
    iso(p['revision']); iso(p['as_of'])
    c = p['frozen_computation']
    keys(c, ['protocol_version','protocol_sha256','project_sha256'])
    if c['protocol_version'] != 'actual-loss-four-bin-v1-2026-11-26':
        raise ValueError('A progress revision cannot replace the numerical contract')
    sha(c['protocol_sha256']); sha(c['project_sha256'])
    t = p['target_semantics']
    keys(t, ['revision','interpretation','strict_nonreinvested_holding_period_return',
             'supplied_vendor_daily_dividend_interpretation_obtained','complete_special_event_valuation_certified',
             'numerical_target_changed','market_or_industry_subtracted'])
    if t['revision'] != 'vendor-Dret-cumulative-v1' or t['interpretation'] != 'five-market-session compounded cumulative daily return with cash-dividend effects':
        raise ValueError('Unreviewed semantic interpretation')
    for name in set(t)-{'revision','interpretation'}:
        boolean(t[name])
    if any(t[name] for name in ['strict_nonreinvested_holding_period_return','complete_special_event_valuation_certified','numerical_target_changed','market_or_industry_subtracted']):
        raise ValueError('Do not assert new numerical targets or financial certification')
    keys(p['research_scope'], ['prediction_start','prediction_end','history_start','outcome_input_end','STAR_history_start'])
    for value in p['research_scope'].values(): iso(value)
    if p['research_scope']['prediction_end'] != '2024-07-24' or p['research_scope']['outcome_input_end'] != '2024-07-31':
        raise ValueError('A source vintage must not extend the study')
    keys(p['sources'], SOURCE_IDS)
    for item in p['sources'].values():
        keys(item, ['received','rows','observed_codes','date_from','date_to','audit_scope','receipt_sha256'])
        boolean(item['received']); integer(item['rows'], True); integer(item['observed_codes'], True)
        iso(item['date_from'], True); iso(item['date_to'], True); sha(item['receipt_sha256'], True)
        if item['audit_scope'] not in AUDIT_SCOPES:
            raise ValueError('Unreviewed audit scope')
        if item['received'] and (any(item[n] is None for n in ['rows','date_from','date_to']) or item['audit_scope'] in {'not_received','dictionary_only'}):
            raise ValueError('Received series requires actual source rows and date evidence')
        if not item['received'] and any(item[n] is not None for n in ['rows','observed_codes','date_from','date_to']):
            raise ValueError('Dictionary-only or missing data cannot carry source-row claims')
    o = p['ordinary_reconciliation']
    counts(o, ['shared_keys','both_valid_Dret_disagreements','old_valid_new_unavailable',
               'before_July_old_keys_absent_from_quotes','before_July_absent_keys_with_valid_old_return',
               'July_old_keys','July_matched_keys','July_unmatched_keys','July_source_rows','August1_extra_rows',
               'sampled_independent_XML_cases','full_independent_XML_reconstruction'], ['full_independent_XML_reconstruction'])
    if o['full_independent_XML_reconstruction'] or o['July_matched_keys']+o['July_unmatched_keys'] != o['July_old_keys']:
        raise ValueError('Do not inflate sampled checks or hide missing outcomes')
    s = p['STAR_study_alignment']
    counts(s, ['study_rows','study_codes','matched_return_price_keys','return_price_missing_keys',
               'matched_listing_dates','listing_date_missing_codes','listing_date_conflicts','reverse_eligible_codes',
               'study_delistings_by_cutoff','independent_exchange_census_certified'], ['independent_exchange_census_certified'])
    if s['independent_exchange_census_certified']:
        raise ValueError('Internal matching is not an independent exchange census')
    counts(p['delist_scope'], ['source_rows','nonempty_delisting_dates','delisting_dates_by_cutoff','rows_not_assumed_A_share_delistings'], ['rows_not_assumed_A_share_delistings'])
    m = p['market_scope']
    keys(m, ['DRETM_dictionary_obtained','DRETM_zero_A_scope','observed_prefix_first3_groups','groups_with_multiple_values',
             'full_grouping_receipt_sha256','official_market_group_identity_certified','three_factor_flag_identity_certified'])
    for n in ['DRETM_dictionary_obtained','official_market_group_identity_certified','three_factor_flag_identity_certified']: boolean(m[n])
    integer(m['observed_prefix_first3_groups']); integer(m['groups_with_multiple_values']); sha(m['full_grouping_receipt_sha256'])
    if m['DRETM_zero_A_scope'] != 'supplier_all_exchanges_A_share_flag_not_coverage_certification' or m['official_market_group_identity_certified'] or m['three_factor_flag_identity_certified']:
        raise ValueError('Do not infer all-market identity from grouped columns')
    a = p['archived_ordinary_candidate']
    keys(a, ['rows','complete_candidate_outcomes','unknown_outcomes','target_version_id','receipt_sha256',
             'universe_status','engineering_readback_passed','integrated_with_new_sources'])
    for n in ['rows','complete_candidate_outcomes','unknown_outcomes']: integer(a[n])
    sha(a['target_version_id']); sha(a['receipt_sha256']); boolean(a['engineering_readback_passed']); boolean(a['integrated_with_new_sources'])
    if a['universe_status'] != 'OBSERVED_UNVERIFIED' or a['integrated_with_new_sources'] or a['rows'] != a['complete_candidate_outcomes']+a['unknown_outcomes']:
        raise ValueError('Keep archived candidate identity and coverage distinct')
    if p['integrated_candidate_counts'] is not None:
        raise ValueError('No merged candidate product has been built')
    r = p['readiness']
    keys(r, ['human_accepted_gold','accepted_graph','real_Qwen_body_cache','complete_real_multimodal_assembly',
             'integrated_candidate_index_built','historical_A_share_census_certified','special_event_valuation_certified',
             'full_matrix_executed','financial_training_completed','financial_optimizer_access','baseline_regression_tests_passed'])
    integer(r['human_accepted_gold']); integer(r['baseline_regression_tests_passed'])
    for n in set(r)-{'human_accepted_gold','baseline_regression_tests_passed','financial_optimizer_access'}:
        boolean(r[n])
        if r[n]: raise ValueError('Unverified preparation or training milestone')
    if r['human_accepted_gold'] != 0 or r['financial_optimizer_access'] != 'synthetic_only':
        raise ValueError('Do not fabricate accepted annotations or unlock optimization')
    if type(p['remaining']) is not list or not all(type(v) is str for v in p['remaining']) or set(p['remaining']) != REMAINING or len(p['remaining']) != len(REMAINING):
        raise ValueError('Unreviewed remaining task or row array')
    return p


def progress_snapshot(root):
    p = load_progress(root)
    return {
        'revision': p['revision'],
        'progress_json_sha256': hashlib.sha256((Path(root)/'project/config/preparation_progress.json').read_bytes()).hexdigest(),
        'ordinary_base_rows': p['sources']['ordinary_quotes']['rows'],
        'ordinary_July_source_rows': p['ordinary_reconciliation']['July_source_rows'],
        'ordinary_July_unmatched_keys': p['ordinary_reconciliation']['July_unmatched_keys'],
        'STAR_study_rows': p['STAR_study_alignment']['study_rows'],
        'STAR_study_codes': p['STAR_study_alignment']['study_codes'],
        'STAR_master_rows': p['sources']['STAR_stock_master']['rows'],
        'STAR_master_listing_matches': p['STAR_study_alignment']['matched_listing_dates'],
        'STAR_study_delistings': p['STAR_study_alignment']['study_delistings_by_cutoff'],
        'archived_ordinary_candidate_rows': p['archived_ordinary_candidate']['rows'],
        'integrated_candidate_counts': p['integrated_candidate_counts'],
        'ordinary_stock_master_received': p['sources']['ordinary_stock_master']['received'],
        'DRETM_series_received': p['sources']['DRETM_series']['received'],
        'human_gold_count': p['readiness']['human_accepted_gold'],
        'accepted_graph': p['readiness']['accepted_graph'],
        'real_Qwen_body_cache': p['readiness']['real_Qwen_body_cache'],
        'complete_real_features': p['readiness']['complete_real_multimodal_assembly'],
        'formal_training_completed': p['readiness']['financial_training_completed'],
        'financial_optimizer_access': p['readiness']['financial_optimizer_access'],
        'target_semantic_revision': p['target_semantics']['revision'],
    }


def validate_audit_summary(facts, root):
    text_fields = {'snapshot_date','scope','primary_target_design','historical_label_semantics','source_note'}
    count_fields = {'daily_return_missing','industry_daily_rows','industry_daily_missing','industry_history_rows',
                    'industry_history_missing','daily_returns_rows','label_rows','label_p10_positive','label_p05_positive',
                    'shareholder_rows','shareholder_in_information_window','shareholder_outside_information_window',
                    'enterprise_attribute_rows','enterprise_rows_missing_GDID','candidate_groups_all_dates',
                    'strict_unique_rank_groups_all_dates','candidate_groups_in_information_window',
                    'strict_unique_rank_groups_in_information_window','groups_with_duplicate_ranks',
                    'duplicate_rank_comparison_units','same_raw_holdings_comparison_units',
                    'multiple_names_per_GDID','multiple_GDID_per_raw_name','human_gold_count'}
    flags = {'actual_loss_certification_completed','listed_universe_certification_completed','formal_features_assembled',
             'main_graph_ready','formal_model_training_completed'}
    nested = {'market_candidate_subset_audit','history_fields_recovery_audit','shareholder_missing',
              'publication_year_rows','preparation_progress','actual_loss_candidate_counts'}
    keys(facts, text_fields | count_fields | flags | nested)
    for name in text_fields:
        if type(facts[name]) is not str or len(facts[name]) > 2000:
            raise ValueError('Public source description must be bounded text')
    iso(facts['snapshot_date'])
    for name in count_fields: integer(facts[name])
    for name in flags:
        boolean(facts[name])
        if facts[name]: raise ValueError('No new financial or graph certification')
    if facts['human_gold_count'] != 0 or facts['actual_loss_candidate_counts'] is not None:
        raise ValueError('Do not invent accepted annotations or merged candidate counts')
    counts(facts['shareholder_missing'], ['A_StkCd','GDID','PctTrdShr','InfoSource'])
    keys(facts['publication_year_rows'], [str(y) for y in range(2015,2027)])
    for n in facts['publication_year_rows'].values(): integer(n)
    subset = facts['market_candidate_subset_audit']
    keys(subset, ['audit_date','receipt_sha256','requested_historical_dates','conflicting_dates','conflicting_security_rows',
                  'missing_market_values','invalid_market_values','scope','market_series_identity_certified',
                  'forward_only_market_masked_sector_unknown_events_graph_empty'])
    iso(subset['audit_date']); sha(subset['receipt_sha256'])
    for n in ['requested_historical_dates','conflicting_dates','conflicting_security_rows','missing_market_values','invalid_market_values']: integer(subset[n])
    for n in ['market_series_identity_certified','forward_only_market_masked_sector_unknown_events_graph_empty']: boolean(subset[n])
    if type(subset['scope']) is not str or len(subset['scope']) > 1000 or subset['market_series_identity_certified']:
        raise ValueError('Unreviewed historical subset scope')
    recovery = facts['history_fields_recovery_audit']
    keys(recovery, ['audit_date','receipt_sha256','industry_rows','status_rows','old_industry_columns_literal_equal_rows',
                    'old_status_columns_literal_equal_rows','recovered_industry_execution_classification_source_missing',
                    'recovered_status_isin_missing','original_sources_unchanged','historical_intervals_certified'])
    iso(recovery['audit_date']); sha(recovery['receipt_sha256'])
    for n in set(recovery)-{'audit_date','receipt_sha256','original_sources_unchanged','historical_intervals_certified'}: integer(recovery[n])
    boolean(recovery['original_sources_unchanged']); boolean(recovery['historical_intervals_certified'])
    if recovery['historical_intervals_certified']: raise ValueError('Recovered fields are not full interval certification')
    expected_snapshot = progress_snapshot(root)
    keys(facts['preparation_progress'], expected_snapshot)
    if any(type(facts['preparation_progress'][k]) is not type(v) or facts['preparation_progress'][k] != v for k, v in expected_snapshot.items()):
        raise ValueError('Public report snapshot differs from reviewed canonical progress')
    serialized = json.dumps(facts, ensure_ascii=False)
    if re.search(r'OSSAccessKeyId|Signature=|TMP\.[A-Za-z0-9]{20}|PRIVATE KEY|gh[pousr]_[A-Za-z0-9]{25}|/home/|https?://|\bC[0-9]{6}\b', serialized):
        raise ValueError('Public aggregates cannot contain credentials, private paths or row identifiers')
    return facts


def load_progress(root):
    p = validate_progress(json.loads((Path(root)/'project/config/preparation_progress.json').read_text(encoding='utf-8')))
    for name, field in [('experiment_protocol.json','protocol_sha256'),('project.json','project_sha256')]:
        actual = hashlib.sha256((Path(root)/'project/config'/name).read_bytes()).hexdigest()
        if actual != p['frozen_computation'][field]:
            raise ValueError('Frozen computational configuration changed')
    return p
