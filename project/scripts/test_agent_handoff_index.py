"""Private, non-authorizing handoff index helpers; no vendor data required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_agent_handoff_index import build, checkpoint_status, private_target

ROOT = Path(__file__).resolve().parents[2]


class AgentIndexTests(unittest.TestCase):
    def setUp(self):
        def fake_git(command,**kwargs):
            if 'rev-parse' in command:return '0'*40+'\n'
            if 'branch' in command:return 'fixture-branch\n'
            return ''
        self.git_fixture=patch('build_agent_handoff_index.subprocess.check_output',side_effect=fake_git);self.git_fixture.start();self.addCleanup(self.git_fixture.stop)

    def test_completion_is_boolean_and_incomplete_is_not_upgraded(self):
        self.assertIn('saved_complete', checkpoint_status({'complete': True}))
        self.assertIn('incomplete', checkpoint_status({'complete': False}))
        for doc in ({}, {'complete': 'yes'}, {'complete': 1}, []):
            with self.assertRaises(ValueError): checkpoint_status(doc)

    def test_private_output_refuses_git_tree_or_unrelated_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError): private_target(root, root)
            private = root / '.thesis-validation'; private.mkdir()
            (private / 'agent-handoff-current.json').write_text('{"unrelated": true}')
            with self.assertRaises(ValueError): private_target(root, ROOT)

    def test_missing_registry_files_are_explicit_and_index_never_approves_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = build(Path(tmp), ROOT)
            self.assertFalse(index['index_is_training_approval'])
            self.assertFalse(index['raw_rows_or_credentials_included'])
            self.assertTrue(all(r['status'] == 'not_located_in_selected_registry' for r in index['selected_artifacts']))
            path = Path(tmp) / '.thesis-validation/agent-handoff-current.json'
            self.assertEqual(json.loads(path.read_text()), index)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(build(Path(tmp), ROOT)['git_head'], index['git_head'])

    def test_local_upload_receipt_changes_next_work_without_approving_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/annotation-upload-review-20261215-v2'
            private.mkdir(parents=True)
            # The index locates and hashes the receipt; it never reads per-row answers.
            (private / 'review_report.json').write_text('{"review_complete": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['uploaded_annotation_review_receipt_located'])
            self.assertFalse(index['uploaded_receipt_location_is_human_review_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('read_saved_local_upload_review_not_a_new_GitHub_pull', index['next_work'])
            self.assertIn('human_compare_current_A_B_submissions_without_certifying_independence', index['next_work'])
            self.assertIn('unify_five_no_baseline_cases_and_version_shared_rules_without_automatic_Gold_approval', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_user_resolution_receipt_advances_review_not_training_or_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/annotation-pilot-resolution-20261215-v1'
            private.mkdir(parents=True)
            (private / 'resolution_report.json').write_text('{"resolution_complete": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['user_resolution_receipt_located'])
            self.assertFalse(index['uploaded_receipt_location_is_human_review_approval'])
            self.assertFalse(index['index_is_training_approval'])
            self.assertIn('human_review_remaining_low_confidence_without_automatic_Gold_approval', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_confirmed_pilot_receipt_moves_to_screened_rows_without_model_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/annotation-supervision-20261216-v1'
            private.mkdir(parents=True)
            (private / 'review_confirmation.json').write_text('{"user_confirmed_pilot_records": 0}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['confirmed_pilot_review_receipt_located'])
            self.assertFalse(index['uploaded_receipt_location_is_human_review_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('user_labels_only_source_screen_passed_rows_and_returns_full_workbooks', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_full_source_ledger_location_never_approves_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/full-source-verification-614-20261216-v1'
            private.mkdir(parents=True)
            (private / 'checkpoint.json').write_text('{"all_614_full_text_verified": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['full_source_review_receipt_located'])
            self.assertFalse(index['full_source_receipt_location_is_pack_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertIn('verify_every_official_document_and_preserve_user_labels_before_any_new_all_clear_pack', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_direct_full_field_review_does_not_approve_a_new_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/all-original-text-review-20261216-v1'
            private.mkdir(parents=True)
            (private / 'direct_read_final_report.json').write_text('{"all_clear_pack_allowed": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['all_source_direct_read_receipt_located'])
            self.assertFalse(index['direct_read_receipt_location_is_pack_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertIn('do_not_release_old_remaining_workbooks_as_all_clear_or_pack_unresolved_sources', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_repair_scope_location_does_not_approve_fetching_packing_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/all-original-text-repair-20261217-v1'
            private.mkdir(parents=True)
            (private / 'checkpoint.json').write_text('{"complete": false, "all_clear_pack_allowed": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['all_problem_source_repair_checkpoint_located'])
            self.assertFalse(index['source_repair_checkpoint_location_is_pack_approval'])
            self.assertFalse(index['source_repair_checkpoint_location_is_fetching_authorization'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('incomplete', index['checkpoint_status']['all_problem_source_repair_checkpoint'])
            self.assertIn('read_current_638_problem_source_repair_ledger_not_old_614_scope', index['next_work'])
            self.assertIn('obtain_explicit_permission_before_system_verified_HTTPS_fetching_outside_browser_only_rule', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_remaining_upload_review_supersedes_v4_without_approving_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/annotation-pack-source-corrected-v5-final-20261218'
            private.mkdir(parents=True)
            (private / 'review_completion_report.json').write_text('{"complete": true, "automatic_Gold_approval": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['remaining_uploaded_annotation_review_located'])
            self.assertFalse(index['remaining_review_location_is_Gold_or_training_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('use_corrected_v5_source_selections_not_v4_splitlines_sections', index['next_work'])
            self.assertIn('preserve_original_answers_and_reselect_evidence_for_changed_sources', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_exclusion_view_supersedes_requests_to_complete_four_B_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/annotation-exclusion-view-20261218-v1'
            private.mkdir(parents=True)
            (private / 'exclusion_report.json').write_text('{"complete": true, "exclusion_count_unique": 4}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['annotation_exclusion_view_located'])
            self.assertFalse(index['annotation_exclusion_is_Gold_or_training_approval'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('do_not_require_four_unfinished_B_records_to_be_completed_or_filter_financial_prediction_population', index['next_work'])
            self.assertNotIn('complete_four_B_source_defect_rows_without_copying_A_or_faking_independent_annotations', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    def test_full_file_preparation_is_not_model_or_gold_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/full-preparation-20261218-v1'
            private.mkdir(parents=True)
            (private / 'checkpoint.json').write_text('{"complete": true, "model_training_allowed": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['full_file_preparation_checkpoint_located'])
            self.assertFalse(index['full_file_preparation_is_Gold_or_model_authorization'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('read_full_file_preparation_checkpoint_current_stages_and_independent_receipts', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')

    @patch('build_agent_handoff_index.stage12_policy_scope',new=lambda repository:['stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'])
    def test_current_stage12_checkpoint_limits_existing_permission_to_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'.thesis-validation/stage12-20261224-v1';private.mkdir(parents=True)
            (private/'checkpoint.json').write_text('{"complete": false}')
            index=build(Path(tmp),ROOT)
            self.assertTrue(index['stage12_checkpoint_located']);self.assertTrue(index['current_model_training_authorized'])
            self.assertEqual(set(index['authorized_execution_profiles_only']),{'stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'})
            self.assertFalse(index['unrestricted_model_execution_authorized']);self.assertFalse(index['Qwen_execution_authorized'])
            self.assertFalse(index['formal_graph_acceptance_authorized']);self.assertFalse(index['index_is_training_approval'])
            self.assertIn('incomplete',index['checkpoint_status']['stage12_checkpoint'])
            self.assertEqual(index['next_work'][-1],'require_separate_explicit_permission_for_any_execution_outside_stage12_profiles')

    @patch('build_agent_handoff_index.stage12_policy_scope',new=lambda repository:['stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'])
    def test_completed_stage12_handoff_does_not_request_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'.thesis-validation/stage12-20261224-v1';private.mkdir(parents=True)
            (private/'checkpoint.json').write_text('{"complete": true}')
            (private/'evaluation-full-v1').mkdir();(private/'evaluation-full-v1/independent_evaluation.json').write_text('{"complete": true}')
            (private/'final_delivery_receipt.json').write_text('{"complete": true}')
            index=build(Path(tmp),ROOT)
            self.assertTrue(index['stage12_results_saved_complete_verify_hashes_before_reuse'])
            self.assertIn('do_not_retrain_or_retune_completed_locked_test_matrix',index['next_work'])
            self.assertNotIn('complete_real_price_price_graph_candidate_CPU_matrix_and_independent_metrics_bootstrap',index['next_work'])
            self.assertFalse(index['Qwen_execution_authorized']);self.assertFalse(index['index_is_training_approval'])

    @patch('build_agent_handoff_index.stage12_policy_scope',new=lambda repository:['stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'])
    def test_new_optimization_checkpoint_advances_work_not_test_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'.thesis-validation'
            for name in ('stage12-20261224-v1','optimized-stage12-20261225-v1'):(private/name).mkdir(parents=True)
            (private/'stage12-20261224-v1/checkpoint.json').write_text('{"complete":true}')
            (private/'optimized-stage12-20261225-v1/checkpoint.json').write_text('{"complete":false}')
            index=build(Path(tmp),ROOT)
            self.assertTrue(index['optimized_stage12_checkpoint_located']);self.assertFalse(index['optimized_stage12_location_is_test_success_or_model_permission'])
            self.assertIn('complete_500_stock_five_seed_three_group_60_run_training_then_global_lock_before_test',index['next_work'])
            self.assertIn('incomplete',index['checkpoint_status']['optimized_stage12_checkpoint']);self.assertFalse(index['Qwen_execution_authorized'])

    @patch('build_agent_handoff_index.stage12_policy_scope',new=lambda repository:['stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'])
    def test_completed_optimization_reports_negative_results_not_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'.thesis-validation'
            for name in ('stage12-20261224-v1','optimized-stage12-20261225-v1'):(private/name).mkdir(parents=True)
            (private/'stage12-20261224-v1/checkpoint.json').write_text('{"complete":true}')
            root=private/'optimized-stage12-20261225-v1';(root/'checkpoint.json').write_text('{"complete":true}')
            (root/'independent_final500-v1').mkdir();(root/'independent_final500-v1/independent_evaluation.json').write_text('{"complete":true}')
            (root/'final500_metrics_delivery_receipt_v2.json').write_text('{"complete":true}')
            index=build(Path(tmp),ROOT)
            self.assertTrue(index['optimized_stage12_results_saved_complete_verify_hashes_before_reuse'])
            self.assertIn('report_primary_AP_below_strong_baselines_and_small_negative_matched_graph_increment',index['next_work'])
            self.assertNotIn('complete_500_stock_five_seed_three_group_60_run_training_then_global_lock_before_test',index['next_work'])
            self.assertFalse(index['Qwen_execution_authorized']);self.assertFalse(index['index_is_training_approval'])

    @patch('build_agent_handoff_index.stage12_policy_scope',new=lambda repository:['stage12_candidate_price','stage12_candidate_graph','stage12_candidate_baselines'])
    def test_completed_financial_segments_do_not_claim_stable_gain_or_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'.thesis-validation';stage=private/'stage12-20261224-v1';stage.mkdir(parents=True);(stage/'checkpoint.json').write_text('{"complete":true}')
            root=private/'financial-relation-stage12-20261228-v1';(root/'experiments-v1').mkdir(parents=True);(root/'experiments-v1/checkpoint.json').write_text('{"complete":true}');(root/'independent-segmented-v1').mkdir();(root/'independent-segmented-v1/independent_evaluation.json').write_text('{"complete":true}');(root/'delivery_receipt.json').write_text('{"complete":true}')
            index=build(Path(tmp),ROOT)
            self.assertTrue(index['financial_relation_results_saved_complete_verify_hashes_before_reuse']);self.assertFalse(index['financial_relation_completion_is_stable_performance_or_unrestricted_permission'])
            self.assertIn('do_not_retrain_or_retune_seen_tests_or_relaunch_stopped_two_hour_job',index['next_work']);self.assertFalse(index['Qwen_execution_authorized'])

    def test_onboarding_manual_does_not_unlock_training_or_hide_real_entry_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / '.thesis-validation/training-onboarding-20261222-v1'
            private.mkdir(parents=True)
            (private / 'manual_receipt.json').write_text('{"complete": true, "model_execution_performed": false}')
            index = build(Path(tmp), ROOT)
            self.assertTrue(index['training_onboarding_receipt_located'])
            self.assertFalse(index['training_manual_or_static_smoke_is_model_execution_authorization'])
            self.assertTrue(index['real_risk_training_entry_implementation_still_pending'])
            self.assertFalse(index['current_model_training_authorized'])
            self.assertFalse(index['current_model_inference_authorized'])
            self.assertIn('real_risk_training_entry_is_still_synthetic_only_implement_real_batch_and_training_bridge', index['next_work'])
            self.assertEqual(index['next_work'][-1], 'wait_for_separate_explicit_user_instruction_before_any_model_execution')


if __name__ == '__main__': unittest.main()
