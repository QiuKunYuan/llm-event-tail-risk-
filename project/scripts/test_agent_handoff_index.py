"""Private, non-authorizing handoff index helpers; no vendor data required."""
import json
from pathlib import Path
import tempfile
import unittest

from build_agent_handoff_index import build, checkpoint_status, private_target

ROOT = Path(__file__).resolve().parents[2]


class AgentIndexTests(unittest.TestCase):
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


if __name__ == '__main__': unittest.main()
