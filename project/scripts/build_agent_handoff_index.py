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
    next_work.append('wait_for_separate_explicit_user_instruction_before_any_model_execution')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repository), *args], text=True).strip()
    index = {'schema': 'agent-private-handoff-v1', 'public_entry': str(repository / 'docs/交接/实验接手入口.md'),
             'git_head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
             'working_tree_dirty': bool(git('status', '--porcelain')),
             'priority': 'GitHub_annotation_collaboration_only_training_paused_by_user',
             'current_model_training_authorized': False, 'current_model_inference_authorized': False,
             'historical_CPU_training_was_scope_error_not_permission': True,
             'selected_artifacts': records, 'checkpoint_status': statuses,
             'artifact_registry_is_explicit_not_mtime_inferred': True, 'index_is_training_approval': False,
             'raw_rows_or_credentials_included': False,
             'first_two_development_steps_saved_complete': first_two_complete,
             'uploaded_annotation_review_receipt_located': upload_review_located,
             'user_resolution_receipt_located': user_resolution_located,
             'uploaded_receipt_location_is_human_review_approval': False,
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
