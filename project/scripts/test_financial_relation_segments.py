"""Read-only/unit stage tests; no optimizer steps or financial scores."""
import argparse
import tempfile
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from financial_relation_bounded_training import expired
from run_financial_relation_segment import main,settings
from training_journal import hook


class SegmentTests(unittest.TestCase):
    def test_budget_boundary(self):
        self.assertTrue(expired(time.monotonic()-1));self.assertFalse(expired(time.monotonic()+100))
    def test_reject_long_stage_before_loading_any_model(self):
        with self.assertRaises(ValueError):main(argparse.Namespace(seconds=481))
    def test_new_entry_requires_training_record(self):
        d=hook({'tool_name':'Bash','cwd':'/home/admin/workspace','tool_input':{'command':'python3 /home/admin/workspace/llm-event-tail-risk-/project/scripts/run_financial_relation_segment.py --task train'}})
        self.assertEqual(d['hookSpecificOutput']['permissionDecision'],'deny')
    def test_tree_grid_unchanged(self):
        p={'tree_settings':[[120,15],[240,31],[480,31]],'tree_learning_rate':.03,'tree_min_child_samples':64,'CPU_threads':2,'tree_seed':42}
        self.assertEqual(settings(p,2)['n_estimators'],480);self.assertEqual(settings(p,0)['num_leaves'],15)
    def test_independent_evaluation_refuses_missing_global_lock(self):
        import evaluate_financial_relation_segments as e
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'checkpoint.json').write_text('{"complete":false,"completed_folds":{}}');(root/'all_training_locked_before_test.json').write_text('{"identity":{},"test_used":false}')
            with patch.object(e,'E',root):
                with self.assertRaises(ValueError):e.evaluate_stage(argparse.Namespace(task='verify'),{}, {},time.monotonic()+100)


if __name__=='__main__':unittest.main()
