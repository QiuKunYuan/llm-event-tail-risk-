"""Checkpoint/ordering guards for candidate orchestration, not financial tests."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import run_candidate_pipeline as p


class CandidatePipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.inputs=[self.root/n for n in ['returns.csv','calendar.json','protocol.json']]
        for f in self.inputs:f.write_text('synthetic fixture')
        self.output=self.root/'out'

    def tearDown(self):
        self.tmp.cleanup()

    def fake_accept(self,stage,directory,completed):
        directory.mkdir(exist_ok=True)
        path=directory/'receipt.json';path.write_text(json.dumps({'stage':stage,'fixture':True}))
        return {'directory':str(directory),'report':str(path),'report_sha256':p.sha256(path),
                'rows':3,'target_version_id':'a'*64,'status':'completed_candidate_only'}

    def test_reuse_completed_stage_and_do_not_optimize(self):
        commands=[]
        def runner(cmd,**kwargs):commands.append(cmd);return SimpleNamespace(returncode=0)
        with patch.object(p,'accepted_stage',side_effect=self.fake_accept):
            first=p.run_pipeline(*self.inputs,self.output,stop_after='panel',runner=runner)
            self.assertEqual(list(first['completed']),['panel'])
            result=p.run_pipeline(*self.inputs,self.output,resume=True,runner=runner)
        self.assertEqual(len(commands),3)
        self.assertTrue(result['pipeline_complete'])
        self.assertFalse(result['formal_training_allowed'])
        self.assertTrue(all('train_research_model.py' not in ' '.join(c) for c in commands))

    def test_changed_input_refuses_resume(self):
        with patch.object(p,'accepted_stage',side_effect=self.fake_accept):
            p.run_pipeline(*self.inputs,self.output,stop_after='panel',runner=lambda *a,**k:SimpleNamespace(returncode=0))
            self.inputs[0].write_text('changed')
            with self.assertRaisesRegex(ValueError,'identity changed'):
                p.run_pipeline(*self.inputs,self.output,resume=True)

    def test_failed_attempt_preserved_and_new_attempt_allocated(self):
        with self.assertRaises(RuntimeError):
            p.run_pipeline(*self.inputs,self.output,runner=lambda *a,**k:SimpleNamespace(returncode=7))
        state=json.loads((self.output/'pipeline-state.json').read_text())
        self.assertEqual(state['active']['status'],'failed_incomplete_attempt_preserved')
        with patch.object(p,'accepted_stage',side_effect=self.fake_accept):
            result=p.run_pipeline(*self.inputs,self.output,resume=True,stop_after='panel',runner=lambda *a,**k:SimpleNamespace(returncode=0))
        self.assertEqual(result['attempts']['panel'],2)
        self.assertTrue((self.output/'panel-attempt-1.log').exists())

    def test_repository_output_and_overwrite_refused(self):
        with self.assertRaises(ValueError):p.run_pipeline(*self.inputs,p.REPO/'bad')
        self.output.mkdir()
        with self.assertRaises(FileExistsError):p.run_pipeline(*self.inputs,self.output)

    def test_commands_preserve_exact_source_and_sequence(self):
        commands=[p.stage_command(stage,*self.inputs,self.root/stage,
                                  {'panel':{'directory':'private-panel'},'index':{'directory':'private-index'}})
                  for stage in p.STAGES]
        self.assertIn(str(self.inputs[0]),commands[0])
        self.assertIn('private-panel',commands[1])
        self.assertIn('private-index',commands[2])
        self.assertIn(str(self.inputs[2]),commands[2])


if __name__=='__main__':unittest.main()
