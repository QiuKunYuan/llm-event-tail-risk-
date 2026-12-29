"""Final-stage file permission and phase-order contracts; no optimizer steps."""
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from run_optimized_stage12_final import baseline_only,run,train_group,load_baselines


class OptimizedFinalContracts(unittest.TestCase):
    def test_baseline_launch_missing_record_refused_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'never-created'
            with patch.dict('os.environ',{},clear=True):
                with self.assertRaises(PermissionError):baseline_only(tmp,tmp,out)
            self.assertFalse(out.exists())

    def test_neural_launch_missing_record_refused_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'never-created'
            with patch.dict('os.environ',{},clear=True):
                with self.assertRaises(PermissionError):run(tmp,tmp,tmp,out)
            self.assertFalse(out.exists())

    def test_group_incomplete_report_refused_without_model_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'group_report.json').write_text(json.dumps({'identity':{'old':True},'complete':False}))
            with self.assertRaises(ValueError):train_group(None,{'family':'price'},None,root,{'new':True})
            self.assertFalse((root/'group_checkpoint.pt').exists())

    def test_all_folds_training_lock_precedes_test_access(self):
        source=inspect.getsource(run)
        self.assertLess(source.index('all_training_locked_before_test.json'),source.index('allow_test=True'))
        self.assertIn('completed_training_folds',source)

    def test_incomplete_external_baseline_cache_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'checkpoint.json').write_text('{"complete":false}')
            d=SimpleNamespace(identity={'prepared_manifest_sha256':'not-used'})
            with self.assertRaises(ValueError):load_baselines(d,{},root/'out',root,'2021')
            self.assertFalse((root/'out').exists())


if __name__=='__main__':unittest.main()
