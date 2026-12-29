"""Local training-record contracts only: no model fit/inference or credential reads."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import training_journal as tj


class TrainingJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();workspace=Path(self.temp.name)/'workspace';workspace.mkdir();repository=workspace/'llm-event-tail-risk-';(repository/'project/scripts').mkdir(parents=True);self.root=workspace/'fixtures';self.root.mkdir()
        original_safe=tj.safe_path
        for name,value in [('WORKSPACE',workspace),('REPOSITORY',repository),('safe_path',lambda path,root=None:original_safe(path,workspace if root is None else root))]:
            patcher=patch.object(tj,name,value);patcher.start();self.addCleanup(patcher.stop)
        self.input=self.root/'input_manifest.json';self.input.write_text('{}')
        self.entry=tj.REPOSITORY/'project/scripts/run_stage12_experiments.py';self.entry.write_text('# Synthetic trainer fixture; never executed.\n')
        self.spec={field:'file-contract test fixture, NOT an executed financial experiment' for field in tj.REQUIRED}
        self.spec.update(schema='training-declaration-v1',experiment_id='journal-test-v1',title='Test declaration, no model execution',
            working_directory=str(tj.WORKSPACE),command=f'python3 {self.entry} --workspace {tj.WORKSPACE} --output-dir {self.root}/never-executed',
            code_sha256={str(self.entry):tj.sha(self.entry)},input_manifest_sha256={str(self.input):tj.sha(self.input)},results=None)
        self.specpath=self.root/'spec.json';self.specpath.write_text(json.dumps(self.spec));self.journal=self.root/'journal'

    def tearDown(self):self.temp.cleanup()

    def registered(self):return tj.register(self.specpath,self.journal)

    def test_immutable_pretraining_record_without_execution(self):
        record=self.registered();doc=tj.validate(record,self.spec['command'],tj.WORKSPACE,self.journal)
        self.assertFalse(doc['journal_is_execution_authorization']);self.assertEqual(doc['record_kind'],'planned_before_execution')
        self.assertFalse((self.root/'never-executed').exists());self.assertEqual(record.stat().st_mode&0o777,0o600)
        with self.assertRaises(FileExistsError):self.registered()

    def test_missing_purpose_refuses_registration(self):
        self.spec['purpose']='待填写';self.specpath.write_text(json.dumps(self.spec))
        with self.assertRaises(ValueError):self.registered()
        self.assertFalse(self.journal.exists())

    def test_changed_record_or_input_refuses_resume(self):
        record=self.registered();self.input.write_text('{"changed":true}')
        with self.assertRaises(ValueError):tj.validate(record,self.spec['command'],tj.WORKSPACE,self.journal)
        self.input.write_text('{}');record.write_text(record.read_text()+' ')
        with self.assertRaises(ValueError):tj.validate(record,self.spec['command'],tj.WORKSPACE,self.journal)

    def test_wrong_launch_command_refuses(self):
        record=self.registered()
        with self.assertRaises(ValueError):tj.validate(record,self.spec['command']+' --seeds 7',tj.WORKSPACE,self.journal)

    def test_retrospective_cannot_be_used_as_pretraining(self):
        record=self.registered();doc=json.loads(record.read_text());doc['record_kind']='retrospective_after_execution';record.write_text(json.dumps(doc))
        receipt=record.parent/'记录校验.json';receipt.write_text(json.dumps({'record_kind':'retrospective_after_execution','record_sha256':tj.sha(record)}))
        with self.assertRaises(ValueError):tj.validate(record,self.spec['command'],tj.WORKSPACE,self.journal)

    def test_secret_assignments_or_shell_chains_not_recorded(self):
        for command in ['API_KEY=dummy '+self.spec['command'],self.spec['command']+' && true']:
            spec={**self.spec,'command':command}
            with self.assertRaises(ValueError):tj.check_spec(spec)

    def test_read_only_and_help_commands_not_blocked(self):
        for command in [f'rg -n GRU {self.entry}',f'rg -n python3 {self.entry}',f'python3 {self.entry} --help','git status --short']:
            self.assertEqual(tj.hook({'tool_name':'Bash','tool_input':{'command':command}}),{})
        self.assertEqual(tj.hook({'tool_name':'Read','tool_input':{'file_path':str(self.entry)}}),{})

    def test_missing_record_blocks_known_training_without_running_it(self):
        result=tj.hook({'tool_name':'Bash','cwd':str(tj.WORKSPACE),'tool_input':{'command':self.spec['command']}})
        self.assertEqual(result['hookSpecificOutput']['permissionDecision'],'deny');self.assertFalse((self.root/'never-executed').exists())

    def test_shell_chain_or_direct_trainer_still_requires_record(self):
        for command in [self.spec['command']+';true','true && '+self.spec['command'],str(self.entry)+' --output-dir '+str(self.root/'never-executed')]:
            result=tj.hook({'tool_name':'Bash','cwd':str(tj.WORKSPACE),'tool_input':{'command':command}})
            self.assertEqual(result['hookSpecificOutput']['permissionDecision'],'deny')
        self.assertFalse((self.root/'never-executed').exists())

    def test_valid_hook_logs_preflight_not_training_start(self):
        record=self.registered();command=f'THESIS_TRAINING_RECORD={record} '+self.spec['command']
        real_validate=tj.validate
        with patch.object(tj,'validate',side_effect=lambda path,cmd,cwd:real_validate(path,cmd,cwd,self.journal)):
            result=tj.hook({'tool_name':'Bash','cwd':str(tj.WORKSPACE),'tool_input':{'command':command}})
        self.assertNotIn('permissionDecision',result['hookSpecificOutput'])
        lines=(record.parent/'启动前核验.jsonl').read_text().splitlines();event=json.loads(lines[0])
        self.assertFalse(event['model_execution_permission_granted']);self.assertIn('NOT_training_started',event['event'])
        self.assertFalse((self.root/'never-executed').exists())


if __name__=='__main__':unittest.main()
