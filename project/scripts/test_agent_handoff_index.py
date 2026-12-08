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


if __name__ == '__main__': unittest.main()
