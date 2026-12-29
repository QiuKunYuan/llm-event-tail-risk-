"""Permission/file-only tests; never import or train a model."""
import json
from pathlib import Path
import tempfile
import unittest

from model_execution_policy import require_model_execution

ROOT=Path(__file__).resolve().parents[2]


class ModelExecutionPauseTests(unittest.TestCase):
    def test_current_training_and_inference_are_paused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/'project/config/model_execution_policy.json';target.parent.mkdir(parents=True);target.write_text(json.dumps({'training_allowed':False,'model_inference_allowed':False,'allowed_execution_profiles':[]}))
            for kind in ('training','inference'):
                with self.subTest(kind=kind),self.assertRaises(PermissionError):require_model_execution(kind,root)

    def test_missing_policy_or_flag_without_new_instruction_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(PermissionError):require_model_execution('training',root)
            target=root/'project/config/model_execution_policy.json';target.parent.mkdir(parents=True)
            target.write_text(json.dumps({'training_allowed':True,'explicit_new_user_execution_instruction':None}))
            with self.assertRaises(PermissionError):require_model_execution('training',root)

    def test_invalid_execution_kind_is_not_silently_allowed(self):
        with self.assertRaises(ValueError):require_model_execution('training_and_anything',ROOT)


if __name__=='__main__':unittest.main()
