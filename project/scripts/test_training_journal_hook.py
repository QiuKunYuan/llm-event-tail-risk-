"""Parser regression tests; never launches any trainer."""
import json
from pathlib import Path
import subprocess
import unittest
from training_journal_hook import dispatch,is_syntax_compilation

SCRIPT=str(Path(__file__).with_name('run_optimized_stage12_final.py'))


class JournalDispatchTests(unittest.TestCase):
    def test_standard_compilation_only(self):
        for command in [f'python3 -m py_compile {SCRIPT}',f'OMP_NUM_THREADS=2 python3 -m py_compile {SCRIPT}']:
            self.assertTrue(is_syntax_compilation(command))
        for command in [f'python3 {SCRIPT} -m py_compile',f'python3 -m py_compile {SCRIPT} && python3 {SCRIPT}',f'python3 {SCRIPT}']:
            self.assertFalse(is_syntax_compilation(command))

    def test_actual_training_without_record_still_denied(self):
        out=dispatch({'tool_name':'Bash','tool_input':{'command':f'python3 {SCRIPT}'}})
        self.assertEqual(out['hookSpecificOutput']['permissionDecision'],'deny')

    def test_raw_stdin_pipe_contract_no_trainer_executed(self):
        payload={'tool_name':'Bash','tool_input':{'command':f'python3 -m py_compile {SCRIPT}'}}
        out=subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('training_journal_hook.py'))],input=json.dumps(payload),text=True,capture_output=True,check=True)
        answer=json.loads(out.stdout);self.assertNotIn('permissionDecision',answer['hookSpecificOutput'])
        self.assertIn('py_compile',answer['hookSpecificOutput']['additionalContext'])


if __name__=='__main__':unittest.main()
