"""Generate a private current-agent index from explicitly selected saved artifacts.

No source rows are read; this does not run builders/trainers, infer missing data,
accept graphs, or approve training. Update the registry explicitly when replacing
an artifact version, never select a supposedly latest file by mtime.
"""
import argparse
import json
from pathlib import Path
import subprocess

from frozen_event_cache_io import atomic_json
from validation_io import sha256

REGISTRY = {
    'market_calendar': 'label-reference-20261124/market_calendar.json',
    'primary_returns': 'autonomous-cpu-prep-20261204/source-merge-v1/primary_daily_returns.csv.gz',
    'source_merge_report': 'autonomous-cpu-prep-20261204/source-merge-v1/source_merge_report.json',
    'quote_identity_manifest': 'autonomous-cpu-prep-20261204/source-merge-v1/quote_identity_manifest.json',
    'pipeline_checkpoint': 'autonomous-cpu-prep-20261204/candidate-pipeline-v1/pipeline-state.json',
    'candidate_panel': 'autonomous-cpu-prep-20261204/candidate-pipeline-v1/panel-attempt-1/actual_loss_candidate_panel.csv.gz',
    'candidate_index': 'autonomous-cpu-prep-20261204/candidate-pipeline-v1/index-attempt-1/actual_loss_company_day_index.csv.gz',
    'independent_verification': 'autonomous-cpu-prep-20261204/candidate-pipeline-v1/verification-attempt-1/verification_report.json',
    'event_checkpoint': 'autonomous-cpu-prep-20261204/events-v1/checkpoint.json',
    'event_report': 'autonomous-cpu-prep-20261204/events-v1/event_panel_report.json',
    'unavailable_real_cache': 'autonomous-cpu-prep-20261204/events-v1/frozen_event_cache.json',
    'candidate_graph_report': 'autonomous-cpu-prep-20261204/holdings-graph-v1/aggregate_graph_stats.json',
    'limited_real_price_manifest': 'autonomous-cpu-prep-20261204/real-quote-batches-v1/manifest.json',
    'controls_checkpoint': 'input-controls-20261208-v2/checkpoint.json',
    'controls_receipt': 'input-controls-20261208-v2/input_controls_receipt.json',
    'controls_matrix_receipt': 'input-controls-matrix-20261208-v1/matrix_preflight.json',
    'delivery_checkpoint': 'delivery-recheck-20261208-v3/checkpoint.json',
    'private_delivery_inventory': 'delivery-recheck-20261208-v3/private_delivery_inventory.json',
    'delivery_summary': 'delivery-recheck-20261208-v3/delivery_recheck_summary.json',
    'human_annotation_sampling_report': 'annotation-pack-final/sampling_report.json',
    'human_annotation_kit_manifest': 'annotation-workbench-v2-20261124/kit_manifest.json',
    'cleaned_data_manifest': '../清洗数据/actual-loss-v1/manifest.json',
    'cleaned_catalog_checkpoint': '../清洗数据/actual-loss-v1/checkpoint.json',
    'full_fold_cache_manifest': '../清洗数据/actual-loss-fold-2021-v1/manifest.json',
    'full_fold_cache_checkpoint': '../清洗数据/actual-loss-fold-2021-v1/checkpoint.json',
    'pilot_checkpoint': 'candidate-cpu-baselines-20261209-v2/checkpoint.json',
    'pilot_completion': 'candidate-cpu-baselines-20261209-v2/pilot_completion.json',
    'pilot_logit_report': 'candidate-cpu-baselines-20261209-v2/logit_report.json',
    'pilot_lightgbm_report': 'candidate-cpu-baselines-20261209-v2/lightgbm_report.json',
    'pilot_price_gru_report': 'candidate-cpu-baselines-20261209-v2/price_gru_report.json',
    'annotation_start_package_receipt': 'annotation-start-kit-20261209-v1/package_receipt.json',
    'event_producer_source_preflight': 'event-producer-preflight-20261210-v1/source_preflight_summary.json',
    'event_producer_preflight_checkpoint': 'event-producer-preflight-20261210-v1/checkpoint.json',
    'current_annotation_text_source_audit': 'annotation-text-audit-20261210-v1/private_text_audit.json',
    'current_annotation_revision_report': 'annotation-pack-textchecked-v2-20261210/text_revision_report.json',
    'current_annotation_sampling_report': 'annotation-pack-textchecked-v2-20261210/sampling_report.json',
    'current_uploaded_annotation_review': 'annotation-upload-review-20261215-v2/review_report.json',
    'current_annotation_user_resolution': 'annotation-pilot-resolution-20261215-v1/resolution_report.json',
    'confirmed_pilot_review_receipt': 'annotation-supervision-20261216-v1/review_confirmation.json',
    'confirmed_pilot_preparation_report': 'annotation-supervision-20261216-v1/preparation_report.json',
    'confirmed_pilot_sft_report': 'annotation-supervision-20261216-v1/sft/dataset_report.json',
    'screened_remaining_manifest': '../标注材料_20261216/本批manifest.json',
    'full_614_source_review_receipt': 'full-source-verification-614-20261216-v1/checkpoint.json',
    'full_614_source_review_ledger': 'full-source-verification-614-20261216-v1/per_record_verification_ledger.json',
    'official_source_access_preflight': 'official-source-access-preflight-20261216.json',
    'all_source_direct_read_report': 'all-original-text-review-20261216-v1/direct_read_final_report.json',
    'all_source_direct_read_ledger': 'all-original-text-review-20261216-v1/all1500_direct_field_review_final.jsonl',
    'all_problem_source_repair_checkpoint': 'all-original-text-repair-20261217-v1/checkpoint.json',
    'all_problem_source_repair_ledger': 'all-original-text-repair-20261217-v1/repair_638_ledger.json',
    'official_source_transport_diagnosis': 'official-source-access-diagnosis-20261217.json',
    'explicit_official_HTTPS_retrieval_authorization': 'official_HTTPS_retrieval_authorization_20261217.json',
    'current_official_candidate_acquisition_progress': 'all-original-text-repair-20261217-v1/acquisition_checkpoint.json',
    'current_historical_source_identity_progress': 'all-original-text-repair-20261217-v1/historical_identity_candidates/checkpoint.json',
    'current_strict_source_restore_report': 'all-original-text-repair-20261217-v1/strict-source-verification-attempt-2/verification_report.json',
    'direct_source_restore_batch_1': 'all-original-text-repair-20261217-v1/verified_repairs_batch_01/verification_receipt.json',
    'direct_source_restore_batch_2': 'all-original-text-repair-20261217-v1/verified_repairs_batch_02/verification_receipt.json',
    'current_637_source_restore_progress': 'all-original-text-repair-20261217-v1/merge_637_verified_sources/checkpoint.json',
    'current_637_source_restore_ledger': 'all-original-text-repair-20261217-v1/merge_637_verified_sources/verified_source_overrides.jsonl',
    'current_remaining_source': 'all-original-text-repair-20261217-v1/merge_637_verified_sources/remaining_source.json',
    'all_638_source_restore_report': 'all-original-text-repair-20261217-v1/merge_638_verified_sources/checkpoint.json',
    'restored_annotation_bundle_validation': 'annotation-pack-restored-v4-20261217/independent_bundle_validation.json',
    'restored_annotation_light_bundle_validation': 'annotation-pack-restored-v4-20261217/light_bundle_validation_receipt.json',
    'restored_annotation_v4_main': 'annotation-pack-restored-v4-20261217/earnings_annotations_1500_annotator_a.csv',
    'restored_annotation_v4_pilot': 'annotation-pack-restored-v4-20261217/earnings_pilot_200_annotator_a.csv',
    'restored_annotation_v4_double': 'annotation-pack-restored-v4-20261217/earnings_annotations_double_300_annotator_b.csv',
    'remaining_uploaded_annotation_review': 'annotation-pack-source-corrected-v5-final-20261218/review_completion_report.json',
    'remaining_source_slice_diagnosis': 'annotation-upload-review-20261218-v4-v1/source_slice_diagnostic.json',
    'remaining_corrected_source_map': 'annotation-pack-source-corrected-v5-final-20261218/source_selection_corrections.json',
    'remaining_review_delivery_receipt': 'annotation-pack-source-corrected-v5-final-20261218/delivery_receipt.json',
    'remaining_review_independent_validation': 'annotation-pack-source-corrected-v5-final-20261218/independent_review_validation.json',
    'remaining_corrected_v5_main': 'annotation-pack-source-corrected-v5-final-20261218/earnings_annotations_1500_annotator_a.csv',
    'remaining_corrected_v5_pilot': 'annotation-pack-source-corrected-v5-final-20261218/earnings_pilot_200_annotator_a.csv',
    'remaining_corrected_v5_double': 'annotation-pack-source-corrected-v5-final-20261218/earnings_annotations_double_300_annotator_b.csv',
    'annotation_exclusion_view_report': 'annotation-exclusion-view-20261218-v1/exclusion_report.json',
    'annotation_exclusion_view_ids': 'annotation-exclusion-view-20261218-v1/exclusion_ids.json',
    'annotation_exclusion_A_view': 'annotation-exclusion-view-20261218-v1/A1296_candidate_view.jsonl',
    'annotation_exclusion_B_view': 'annotation-exclusion-view-20261218-v1/B254_candidate_view.jsonl',
    'four_annotation_completion_report': 'annotation-pack-four-completed-20261218-v1/completion_report.json',
    'four_annotation_completion_delivery': 'annotation-pack-four-completed-20261218-v1/delivery_receipt.json',
    'full_file_preparation_checkpoint': 'full-preparation-20261218-v1/checkpoint.json',
    'unified_annotation_preparation_report': 'full-preparation-20261218-v1/annotations-v2/unification_report.json',
    'unified_annotation_preparation_A': 'full-preparation-20261218-v1/annotations-v2/canonical_A1500.jsonl',
    'unified_annotation_preparation_B': 'full-preparation-20261218-v1/annotations-v2/canonical_B300.jsonl',
    'extraction_candidate_dataset_report': 'full-preparation-20261218-v1/extraction-dataset-v2/dataset_report.json',
    'revised_event_source_audit': 'full-preparation-20261218-v1/input-audit-v3/input_preparation_report.json',
    'revised_anonymous_preparation_report': 'full-preparation-20261218-v1/anonymous-revised-v1/anonymous_preparation_report.json',
    'revised_paired_source_quality_preflight': 'full-preparation-20261218-v1/paired-source-preflight-v1/source_quality_preflight.json',
    'extraction_model_launch_preparation_report': 'full-preparation-20261218-v1/launch-v2/launch_preparation_report.json',
    'full_file_preparation_independent_validation': 'full-preparation-20261218-v1/independent_validation_final.json',
    'four_numeric_fold_cache_validation': 'full-preparation-20261218-v1/numeric_fold_cache_validation.json',
    'full_file_preparation_delivery': 'full-preparation-20261218-v1/delivery_receipt.json',
    'cleaned_announcement_extraction_catalog': '../清洗数据/announcement-extraction-v1/manifest.json',
    'numeric_fold_2022_cache_manifest': '../清洗数据/actual-loss-fold-2022-v1/manifest.json',
    'numeric_fold_2023_cache_manifest': '../清洗数据/actual-loss-fold-2023-v1/manifest.json',
    'numeric_fold_2024_partial_cache_manifest': '../清洗数据/actual-loss-fold-2024-partial-v1/manifest.json',
    'training_onboarding_manual': '../llm-event-tail-risk-/docs/数据准备/从零开始的训练与实验手册.md',
    'training_onboarding_receipt': 'training-onboarding-20261222-v1/manual_receipt.json',
    'training_smoke_candidate_manifest': '../训练入门材料_20261222/静态smoke候选/smoke_manifest.json',
    'training_smoke_candidate_train': '../训练入门材料_20261222/静态smoke候选/train.jsonl',
    'training_smoke_candidate_validation': '../训练入门材料_20261222/静态smoke候选/validation.jsonl',
    'price_graph_before_Qwen_execution_order': '../llm-event-tail-risk-/docs/数据准备/实验执行顺序-先价格关系后公告.md',
    'stage12_checkpoint': 'stage12-20261224-v1/checkpoint.json',
    'stage12_candidate_relation_manifest': 'stage12-20261224-v1/relations-v1/manifest.json',
    'stage12_real_batch_preflight': 'stage12-20261224-v1/real_batch_preflight.json',
    'stage12_experiments_checkpoint': 'stage12-20261224-v1/experiments-v1/checkpoint.json',
    'stage12_independent_relation_validation': 'stage12-20261224-v1/independent_relation_validation.json',
    'stage12_first_fold_independent_evaluation': 'stage12-20261224-v1/evaluation-first-fold-v1/independent_evaluation.json',
    'stage12_first_fold_metrics': 'stage12-20261224-v1/evaluation-first-fold-v1/equal_fold_metrics.csv',
    'stage12_presentation_palette_validation': 'stage12-20261224-v1/presentation_palette_validation.txt',
    'stage12_real_PDF_engineering_smoke': 'stage12-20261224-v1/pdf-real-first-fold-smoke-v4/receipt.json',
    'stage12_full_independent_evaluation': 'stage12-20261224-v1/evaluation-full-v1/independent_evaluation.json',
    'stage12_full_equal_fold_metrics': 'stage12-20261224-v1/evaluation-full-v1/equal_fold_metrics.csv',
    'stage12_final_presentation_receipt': 'stage12-20261224-v1/presentation-v4/presentation_receipt.json',
    'stage12_final_delivery_receipt': 'stage12-20261224-v1/final_delivery_receipt.json',
    'stage12_compact_handoff': 'stage12-20261224-v1/handoff.md',
    'fixed_training_journal_readme': '../训练实验记录/README.md',
    'fixed_training_journal_template': '../训练实验记录/训练前记录模板.json',
    'stage12_retrospective_training_journal': '../训练实验记录/stage12-20261224-retrospective-v1/实验追溯记录.json',
    'training_journal_setup_receipt': 'training-journal-20261224-v1/receipt.json',
    'optimized_stage12_checkpoint': 'optimized-stage12-20261225-v1/checkpoint.json',
    'optimized_stage12_compact_handoff': 'optimized-stage12-20261225-v1/handoff.md',
    'optimized_stage12_input100_checkpoint': 'optimized-stage12-20261225-v1/input100-v1/checkpoint.json',
    'optimized_stage12_input500_checkpoint': 'optimized-stage12-20261225-v1/input500-v1/checkpoint.json',
    'optimized_stage12_search_checkpoint': 'optimized-stage12-20261225-v1/search100-v1/checkpoint.json',
    'optimized_stage12_baseline500_checkpoint': 'optimized-stage12-20261225-v1/baseline500-v1/checkpoint.json',
    'optimized_stage12_final500_checkpoint': 'optimized-stage12-20261225-v1/final500-v1/checkpoint.json',
    'optimized_stage12_selection_validation': 'optimized-stage12-20261225-v1/selection_independent_validation.json',
    'optimized_stage12_final_training_declaration': '../训练实验记录/optimized-stage12-final500-20261225-v1/训练前记录.json',
    'optimized_stage12_control_configuration_lock': 'optimized-stage12-20261225-v1/configuration_lock_with_matched_control.json',
    'optimized_stage12_final_independent_evaluation': 'optimized-stage12-20261225-v1/independent_final500-v1/independent_evaluation.json',
    'optimized_stage12_final_metrics_delivery': 'optimized-stage12-20261225-v1/final500_metrics_delivery_receipt_v2.json',
    'optimized_stage12_final_training_metrics_record': '../训练实验记录/optimized-stage12-final500-20261225-v1/最终指标与验收.json',
    'financial_relation_checkpoint': 'financial-relation-stage12-20261228-v1/experiments-v1/checkpoint.json',
    'financial_relation_segment_common': 'financial-relation-stage12-20261228-v1/segments-v1/common.json',
    'financial_relation_segment_handoff': 'financial-relation-stage12-20261228-v1/segments-v1/handoff.md',
    'financial_relation_global_training_lock': 'financial-relation-stage12-20261228-v1/experiments-v1/all_training_locked_before_test.json',
    'financial_relation_independent_evaluation': 'financial-relation-stage12-20261228-v1/independent-segmented-v1/independent_evaluation.json',
    'financial_relation_final_delivery': 'financial-relation-stage12-20261228-v1/delivery_receipt.json',
    'workspace_cleanup_receipt': 'cleanup-workspace-20261228-v1/cleanup_receipt.json',
}


def checkpoint_status(doc, key='complete'):
    if type(doc) is not dict or type(doc.get(key)) is not bool:
        raise ValueError('Checkpoint completion must be explicit boolean')
    return 'saved_complete_verify_hashes_before_reuse' if doc[key] else 'incomplete_do_not_claim_complete'


def private_target(workspace, repository):
    root = Path(workspace).resolve() / '.thesis-validation'
    repository = Path(repository).resolve()
    if root == repository or repository in root.parents:
        raise ValueError('Private index must remain outside Git')
    target = root / 'agent-handoff-current.json'
    if target.exists():
        old = json.loads(target.read_text())
        if old.get('schema') != 'agent-private-handoff-v1':
            raise ValueError('Never overwrite an unrelated existing private file')
    root.mkdir(parents=True, exist_ok=True)
    return target


def stage12_policy_scope(repository):
    path=Path(repository)/'project/config/model_execution_policy.json'
    if not path.is_file():return []
    policy=json.loads(path.read_text());profiles=policy.get('allowed_execution_profiles',[])
    expected={'stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'}
    if (policy.get('training_allowed') is True and policy.get('model_inference_allowed') is True
        and isinstance(profiles,list) and set(profiles)==expected
        and bool(policy.get('explicit_new_user_execution_instruction'))
        and policy.get('Qwen_training_or_inference_allowed') is False
        and policy.get('automatic_GPU_rental_or_model_download_allowed') is False
        and policy.get('formal_graph_acceptance_granted') is False):return sorted(expected)
    return []


def build(workspace, repository):
    workspace, repository = Path(workspace).resolve(), Path(repository).resolve()
    target = private_target(workspace, repository)
    private = target.parent
    records = []; statuses = {}
    for name, relative in REGISTRY.items():
        path = private / relative
        if not path.is_file():
            records.append({'name': name, 'path': str(path), 'status': 'not_located_in_selected_registry'})
            continue
        records.append({'name': name, 'path': str(path), 'status': 'located',
                        'sha256': sha256(path), 'bytes': path.stat().st_size})
        if name.endswith('checkpoint'):
            doc = json.loads(path.read_text())
            statuses[name] = checkpoint_status(doc, 'pipeline_complete' if name == 'pipeline_checkpoint' else 'complete')
            if name == 'pipeline_checkpoint': statuses['pipeline_active'] = doc['active']
            if name == 'pilot_checkpoint': statuses['pilot_active_model'] = doc['active_model']
    first_two_complete = all(statuses.get(k, '').startswith('saved_complete') for k in
                             ('full_fold_cache_checkpoint', 'pilot_checkpoint'))
    upload_review_located = any(r['name'] == 'current_uploaded_annotation_review' and
                                r['status'] == 'located' for r in records)
    next_work = (['read_saved_local_upload_review_not_a_new_GitHub_pull',
                  'human_compare_current_A_B_submissions_without_certifying_independence',
                  'unify_five_no_baseline_cases_and_version_shared_rules_without_automatic_Gold_approval']
                 if upload_review_located else
                 ['user_edits_200_A_and_independent_42_B_in_GitHub_annotation_workspace',
                  'fetch_review_and_fast_forward_user_annotation_updates',
                  'read_only_source_field_and_evidence_validation_then_human_review'])
    user_resolution_located = any(r['name'] == 'current_annotation_user_resolution' and
                                  r['status'] == 'located' for r in records)
    if user_resolution_located:
        next_work = ['read_user_confirmed_five_row_resolution_and_shared_A_rules',
                     'human_review_remaining_low_confidence_without_automatic_Gold_approval',
                     'resolve_remaining_source_completeness_before_extending_annotation']
    confirmed_pilot_located = any(r['name'] == 'confirmed_pilot_review_receipt' and
                                  r['status'] == 'located' for r in records)
    if confirmed_pilot_located:
        next_work = ['read_confirmed_200_training_only_supervision_and_screened_remaining_materials',
                     'user_labels_only_source_screen_passed_rows_and_returns_full_workbooks',
                     'hold_flagged_sources_for_evidence_without_guessing_or_changing_membership',
                     'preserve_validation_test_labels_for_evaluation_and_check_event_prompt_alignment']
    full_source_review_located = any(r['name'] == 'full_614_source_review_receipt' and
                                     r['status'] == 'located' for r in records)
    if full_source_review_located:
        next_work = ['read_all_614_ledger_rows_without_confusing_local_checks_with_official_verification',
                     'obtain_trusted_official_source_access_or_matching_original_PDFs_without_TLS_bypass',
                     'verify_every_official_document_and_preserve_user_labels_before_any_new_all_clear_pack',
                     'locate_actual_updated_annotation_workbooks_before_asserting_1321_evidence_checks']
    direct_read_located = any(r['name'] == 'all_source_direct_read_report' and
                              r['status'] == 'located' for r in records)
    if direct_read_located:
        next_work = ['read_all_1500_direct_full_field_reviews_not_just_old_screen_flags',
                     'repair_visible_incomplete_sources_and_resolve_format_or_uncertain_sources_without_guessing',
                     'preserve_existing_annotations_and_version_source_changes_before_rechecking_evidence',
                     'do_not_release_old_remaining_workbooks_as_all_clear_or_pack_unresolved_sources']
    source_repair_located = any(r['name'] == 'all_problem_source_repair_checkpoint' and
                                r['status'] == 'located' for r in records)
    if source_repair_located:
        next_work = ['read_current_638_problem_source_repair_ledger_not_old_614_scope',
                     'obtain_explicit_permission_before_system_verified_HTTPS_fetching_outside_browser_only_rule',
                     'verify_official_identity_PDF_and_text_hashes_and_version_source_changes_without_guessing',
                     'preserve_user_annotations_and_do_not_pack_until_all_source_problems_are_resolved']
    HTTPS_authorization_receipt_located = any(r['name'] == 'explicit_official_HTTPS_retrieval_authorization' and
                                             r['status'] == 'located' for r in records)
    if source_repair_located and HTTPS_authorization_receipt_located:
        next_work = ['read_actual_explicit_verified_HTTPS_authorization_scope_before_any_source_fetch',
                     'reuse_completed_630_group_and_historical_lookup_candidate_documents_not_redownload_everything',
                     'resolve_remaining_complete_section_and_special_source_concerns_without_future_document_backfill',
                     'preserve_source_anomaly_evidence_user_labels_and_all_locked_members_until_all_clear_pack_gate_passes']
    nearly_complete_sources_located = any(r['name'] == 'current_637_source_restore_progress' and
                                          r['status'] == 'located' for r in records)
    if nearly_complete_sources_located:
        next_work = ['read_verified_637_source_overrides_and_the_single_unresolved_original_record',
                     'respect_official_only_scope_until_user_explicitly_allows_verified_public_original_PDF_mirror',
                     'resolve_the_last_source_without_guessing_replacing_members_or_publishing_private_data',
                     'then_build_versioned_full_member_annotation_books_and_verify_source_maps_readback_and_ZIP_before_delivery']
    restored_bundle_located = any(r['name'] == 'restored_annotation_bundle_validation' and
                                  r['status'] == 'located' for r in records)
    if restored_bundle_located:
        next_work = ['read_actual_v4_bundle_validation_and_full_source_scope_not_old_637_hold',
                     'use_source_complete_1300_A_and_258_B_and_preserve_existing_user_completed_workbooks',
                     'recover_existing_answers_by_record_ID_only_after_actual_completed_files_are_received',
                     'recheck_changed_source_evidence_without_claiming_automatic_Gold_or_independent_blind_agreement',
                     'keep_actual_token_budget_and_producer_alignment_pending_before_any_model_execution']
    remaining_review_located = any(r['name'] == 'remaining_uploaded_annotation_review' and
                                   r['status'] == 'located' for r in records)
    if remaining_review_located:
        next_work = ['read_actual_1300_A_258_B_original_submissions_and_final_private_review',
                     'use_corrected_v5_source_selections_not_v4_splitlines_sections',
                     'review_23_completed_direction_disagreements_and_additional_cause_findings_without_auto_Gold',
                     'preserve_original_answers_and_reselect_evidence_for_changed_sources',
                     'complete_four_B_source_defect_rows_without_copying_A_or_faking_independent_annotations',
                     'preserve_original_source_period_conflicts_and_keep_private_remaining_materials_off_public_GitHub']
    exclusion_view_located = any(r['name'] == 'annotation_exclusion_view_report' and
                                 r['status'] == 'located' for r in records)
    if exclusion_view_located:
        next_work = ['read_user_requested_four_record_annotation_exclusion_view_and_keep_original_sampling_frame',
                     'do_not_require_four_unfinished_B_records_to_be_completed_or_filter_financial_prediction_population',
                     'resolve_remaining_source_evidence_and_direction_cause_review_without_auto_Gold',
                     'prepare_time_split_extraction_supervision_and_token_prompt_adapter_checks_without_model_execution']
    four_completion_located = any(r['name'] == 'four_annotation_completion_report' and
                                  r['status'] == 'located' for r in records)
    if four_completion_located:
        next_work = ['read_user_authorized_four_completed_rows_and_full_A1300_B258_new_books',
                     'stop_using_superseded_four_record_exclusion_view_and_do_not_request_B4_again',
                     'preserve_assistant_completion_provenance_without_claiming_independent_blind_B_or_Gold',
                     'resolve_other_source_migration_and_semantic_review_items_using_full_v5_source_cache',
                     'prepare_extraction_supervision_and_token_prompt_adapter_checks_without_model_execution']
    full_preparation_located = any(r['name'] == 'full_file_preparation_checkpoint' and
                                  r['status'] == 'located' for r in records)
    if full_preparation_located:
        next_work = ['read_full_file_preparation_checkpoint_current_stages_and_independent_receipts',
                     'reuse_unified_1500_300_sources_and_candidate_time_splits_without_auto_Gold',
                     'preserve_source_quality_unknowns_and_original_company_day_prediction_members',
                     'use_completed_numeric_caches_only_when_actual_manifest_and_validation_exist',
                     'require_existing_GPU_model_tokenizer_resources_for_real_token_preflight_and_execution',
                     'keep_independent_graph_certification_and_private_data_release_as_separate_gates']
    onboarding_located = any(r['name'] == 'training_onboarding_receipt' and r['status'] == 'located' for r in records)
    if onboarding_located:
        next_work = ['read_training_onboarding_manual_and_32_16_static_smoke_candidate_scope',
                     'real_risk_training_entry_is_still_synthetic_only_implement_real_batch_and_training_bridge',
                     'require_real_token_preflight_before_using_smoke_candidates_and_separate_execution_permission',
                     'start_Qwen_base_validation_and_authorized_QLoRA_smoke_then_full_validation_not_test_tuning',
                     'preserve_candidate_provenance_formal_graph_gate_and_existing_numeric_caches']
    reordered_located = any(r['name'] == 'price_graph_before_Qwen_execution_order' and r['status'] == 'located' for r in records)
    if reordered_located:
        next_work = ['read_updated_price_then_graph_then_Qwen_execution_order_without_changing_numeric_protocol',
                     'implement_real_price_only_and_no_event_price_graph_batch_training_bridge_without_fitting',
                     'respect_zero_accepted_graph_edges_and_independent_identity_version_gate',
                     'defer_Qwen_resources_and_extraction_to_stage_three_keep_price_event_full_controls',
                     'do_not_freeze_price_baseline_weights_or_claim_independent_expert_training_by_default']
    stage12_located=any(r['name']=='stage12_checkpoint' and r['status']=='located' for r in records)
    execution_profiles=stage12_policy_scope(repository) if stage12_located else []
    if execution_profiles:
        next_work=['read_stage12_checkpoint_and_current_real_training_task_before_any_restart',
                   'verify_immutable_run_identity_and_do_not_launch_duplicate_output_writer',
                   'complete_real_price_price_graph_candidate_CPU_matrix_and_independent_metrics_bootstrap',
                   'preserve_fixed100_scope_unknown_members_and_zero_formal_graph_acceptance',
                   'deliver_real_development_results_without_claiming_full_market_or_Qwen_completion',
                   'require_separate_explicit_permission_for_any_execution_outside_stage12_profiles']
    else:next_work.append('wait_for_separate_explicit_user_instruction_before_any_model_execution')
    stage12_saved_complete=(statuses.get('stage12_checkpoint','').startswith('saved_complete') and
        all(any(r['name']==name and r['status']=='located' for r in records) for name in ('stage12_full_independent_evaluation','stage12_final_delivery_receipt')))
    if execution_profiles and stage12_saved_complete:
        next_work=['read_final_stage12_delivery_and_independent_receipts_verify_saved_hashes_before_reuse',
                   'do_not_retrain_or_retune_completed_locked_test_matrix',
                   'use_verified_aggregate_PDF_Excel_for_presentation_without_publishing_private_products',
                   'stage3_Qwen_frozen_event_and_full_three_expert_work_still_requires_resources_and_new_permission',
                   'independent_institution_version_certification_and_full_market_expansion_remain_separate',
                   'require_separate_explicit_permission_for_any_execution_outside_stage12_profiles']
    optimization_located=any(r['name']=='optimized_stage12_checkpoint' and r['status']=='located' for r in records)
    if execution_profiles and optimization_located:
        next_work=['read_optimized_stage12_checkpoint_compact_handoff_and_registered_active_task_before_restart',
                   'do_not_duplicate_final500_output_writers_or_change_bound_code_inputs',
                   'complete_500_stock_five_seed_three_group_60_run_training_then_global_lock_before_test',
                   'independently_verify_test_calibration_probabilities_unknown_members_and_date_bootstrap',
                   'compare_graph_to_matched_TCN_control_not_different_GRU_encoder',
                   'validation_AP_improvement_is_not_test_or_prospective_accuracy_evidence',
                   'require_separate_explicit_permission_for_any_execution_outside_stage12_profiles']
    optimization_saved_complete=(statuses.get('optimized_stage12_checkpoint','').startswith('saved_complete') and
        all(any(r['name']==name and r['status']=='located' for r in records) for name in ('optimized_stage12_final_independent_evaluation','optimized_stage12_final_metrics_delivery')))
    if execution_profiles and optimization_saved_complete:
        next_work=['read_completed_final500_metrics_delivery_and_independent_receipts_verify_hashes',
                   'report_primary_AP_below_strong_baselines_and_small_negative_matched_graph_increment',
                   'do_not_retrain_or_retune_seen_tests_to_force_a_win_or_claim_accurate_prediction',
                   'future_training_selection_only_development_needs_explicit_new_confirmation_scope',
                   'Qwen_formal_graph_and_full_market_work_remain_separate_not_completed',
                   'require_separate_explicit_permission_for_any_execution_outside_stage12_profiles']
    financial_saved_complete=(statuses.get('financial_relation_checkpoint','').startswith('saved_complete') and
        all(any(r['name']==name and r['status']=='located' for r in records) for name in ('financial_relation_independent_evaluation','financial_relation_final_delivery')))
    if execution_profiles and financial_saved_complete:
        next_work=['read_completed_financial_relation_segmented_results_and_verify_saved_hashes',
                   'report_small_tree_point_improvement_without_claiming_stable_gain_from_CI_crossing_zero',
                   'report_neural_models_still_below_strong_trees_and_no_stable_relation_increment',
                   'do_not_retrain_or_retune_seen_tests_or_relaunch_stopped_two_hour_job',
                   'ADGAT_inspired_adaptation_is_not_exact_paper_replication_or_full_Qwen_completion',
                   'require_new_confirmation_scope_and_explicit_permission_for_further_model_execution']
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repository), *args], text=True).strip()
    index = {'schema': 'agent-private-handoff-v1', 'public_entry': str(repository / 'docs/交接/实验接手入口.md'),
             'git_head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
             'working_tree_dirty': bool(git('status', '--porcelain')),
             'priority': 'user_authorized_stage12_candidate_CPU_execution' if execution_profiles else 'GitHub_annotation_collaboration_only_training_paused_by_user',
             'current_model_training_authorized': bool(execution_profiles), 'current_model_inference_authorized': bool(execution_profiles),
             'authorized_execution_profiles_only': execution_profiles,'unrestricted_model_execution_authorized':False,
             'Qwen_execution_authorized':False,'formal_graph_acceptance_authorized':False,
             'stage12_checkpoint_located':stage12_located,
             'stage12_results_saved_complete_verify_hashes_before_reuse':stage12_saved_complete,
             'optimized_stage12_checkpoint_located':optimization_located,
             'optimized_stage12_location_is_test_success_or_model_permission':False,
             'optimized_stage12_results_saved_complete_verify_hashes_before_reuse':optimization_saved_complete,
             'financial_relation_results_saved_complete_verify_hashes_before_reuse':financial_saved_complete,
             'financial_relation_completion_is_stable_performance_or_unrestricted_permission':False,
             'historical_CPU_training_was_scope_error_not_permission': True,
             'selected_artifacts': records, 'checkpoint_status': statuses,
             'artifact_registry_is_explicit_not_mtime_inferred': True, 'index_is_training_approval': False,
             'raw_rows_or_credentials_included': False,
             'first_two_development_steps_saved_complete': first_two_complete,
             'uploaded_annotation_review_receipt_located': upload_review_located,
             'user_resolution_receipt_located': user_resolution_located,
             'confirmed_pilot_review_receipt_located': confirmed_pilot_located,
             'full_source_review_receipt_located': full_source_review_located,
             'full_source_receipt_location_is_pack_approval': False,
             'all_source_direct_read_receipt_located': direct_read_located,
             'direct_read_receipt_location_is_pack_approval': False,
             'all_problem_source_repair_checkpoint_located': source_repair_located,
             'source_repair_checkpoint_location_is_pack_approval': False,
             'source_repair_checkpoint_location_is_fetching_authorization': False,
             'explicit_HTTPS_authorization_receipt_located': HTTPS_authorization_receipt_located,
             'authorization_receipt_location_alone_approves_fetching': False,
             'candidate_acquisition_or_restore_report_location_is_all_clear_pack_approval': False,
             'uploaded_receipt_location_is_human_review_approval': False,
             'remaining_uploaded_annotation_review_located': remaining_review_located,
             'remaining_review_location_is_Gold_or_training_approval': False,
             'annotation_exclusion_view_located': exclusion_view_located,
             'annotation_exclusion_is_Gold_or_training_approval': False,
             'full_file_preparation_checkpoint_located': full_preparation_located,
             'full_file_preparation_is_Gold_or_model_authorization': False,
             'training_onboarding_receipt_located': onboarding_located,
             'training_manual_or_static_smoke_is_model_execution_authorization': False,
             'real_risk_training_entry_implementation_still_pending': onboarding_located and not stage12_located,
             'complete_Qwen_multimodal_formal_risk_entry_still_pending':True,
             'next_work': next_work,
             'code_sha256': sha256(Path(__file__)), 'public_release_receipt_location': 'latest-publication.json'}
    atomic_json(target, index)
    target.chmod(0o600)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--repository', type=Path, required=True)
    a = p.parse_args()
    index = build(a.workspace, a.repository)
    print(json.dumps({'selected_artifacts': len(index['selected_artifacts']),
                      'located_artifacts': sum(r['status'] == 'located' for r in index['selected_artifacts']),
                      'checkpoint_status': index['checkpoint_status'], 'index_is_training_approval': False}))


if __name__ == '__main__': main()
