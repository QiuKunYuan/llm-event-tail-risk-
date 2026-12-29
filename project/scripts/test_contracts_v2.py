"""Pure fixture execution/transaction tests; no model or optimizer is constructed."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from checkpoint_store_v2 import CheckpointStore
from execution_contract_v2 import check_lifecycle,dependencies,register_record,validate_record,verify_common,sha
from run_financial_relation_v2 import run
from training_journal import REQUIRED


class ContractsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.entry=self.root/'entry.py';self.entry.write_text('from dep import value\n');self.dep=self.root/'dep.py';self.dep.write_text('value=1\n');self.inputs=self.root/'input';self.inputs.mkdir();(self.inputs/'manifest.json').write_text('{}');self.protocol=self.root/'protocol.json';self.protocol.write_text('{}')
    def test_lifecycle_rejects_locked_and_unrelated_outputs(self):
        out=self.root/'out';out.mkdir();(out/'all_training_locked_before_test.json').write_text('{}')
        with self.assertRaises(PermissionError):check_lifecycle(out,'train')
        with self.assertRaises(PermissionError):check_lifecycle(out,'preflight')
    def test_actual_entry_rejects_before_reading_data_or_loading_model(self):
        out=self.root/'out';out.mkdir();(out/'all_training_locked_before_test.json').write_text('{}')
        args=argparse.Namespace(workspace=str(self.root),inputs=str(self.inputs),protocol=str(self.protocol),common=str(self.root/'missing'),output=str(out),task='train')
        with self.assertRaises(PermissionError):run(args,[])
    def common(self):return {'schema':'execution-freeze-v2','protocol_sha256':sha(self.protocol),'code_sha256':dependencies(self.entry),'input_manifest_sha256':{str(self.inputs/'manifest.json'):sha(self.inputs/'manifest.json')}}
    def test_complete_dependency_closure_and_input_binding(self):
        c=self.common();verify_common(c,self.protocol,self.inputs,self.entry,self.root);self.dep.write_text('value=2\n')
        with self.assertRaises(ValueError):verify_common(c,self.protocol,self.inputs,self.entry,self.root)
    def test_missing_dependency_and_changed_input_are_rejected(self):
        c=self.common();del c['code_sha256'][str(self.dep)]
        with self.assertRaises(ValueError):verify_common(c,self.protocol,self.inputs,self.entry,self.root)
        c=self.common();(self.inputs/'manifest.json').write_text('{"changed":true}')
        with self.assertRaises(ValueError):verify_common(c,self.protocol,self.inputs,self.entry,self.root)
    def spec(self):
        d={k:'synthetic file test, never executed' for k in REQUIRED};d.update(schema='training-declaration-v2',experiment_id='v2-fixture',command=f'python3 {self.entry} --task train',working_directory=str(self.root),code_sha256=dependencies(self.entry),input_manifest_sha256={str(self.inputs/'manifest.json'):sha(self.inputs/'manifest.json')},results=None);return d
    def test_record_argv_cwd_immutability(self):
        p=register_record(self.spec(),self.root/'journal',self.entry,self.root);validate_record(p,['--task','train'],self.entry,self.root,self.root)
        with self.assertRaises(ValueError):validate_record(p,['--task','other'],self.entry,self.root,self.root)
        with self.assertRaises(ValueError):validate_record(p,['--task','train'],self.entry,self.root,self.inputs)
        p.write_text(p.read_text()+' ')
        with self.assertRaises(PermissionError):validate_record(p,['--task','train'],self.entry,self.root,self.root)
    def test_retrospective_and_incomplete_declarations_refused(self):
        d=self.spec();d['purpose']='TODO'
        with self.assertRaises(ValueError):register_record(d,self.root/'journal',self.entry,self.root)
        self.assertFalse((self.root/'journal').exists());p=register_record(self.spec(),self.root/'journal',self.entry,self.root);d=json.loads(p.read_text());d['record_kind']='retrospective_after_execution';p.write_text(json.dumps(d));(p.parent/'记录校验.json').write_text(json.dumps({'record_sha256':sha(p)}))
        with self.assertRaises(PermissionError):validate_record(p,['--task','train'],self.entry,self.root,self.root)
    def test_generation_faults_keep_last_valid_checkpoint(self):
        for boundary in ('after_data','after_metadata','before_pointer'):
            store=CheckpointStore(self.root/boundary,{'fixture':2});store.publish_bytes(b'old')
            def fail(stage):
                if stage==boundary:raise RuntimeError('injected interruption')
            with self.assertRaises(RuntimeError):store.publish_bytes(b'new',fault=fail)
            path,_=store.load();self.assertEqual(path.read_bytes(),b'old')
    def test_checkpoint_corruption_and_wrong_identity_refused(self):
        store=CheckpointStore(self.root/'store',{'fixture':2});store.publish_bytes(b'old');path,_=store.load();path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):store.load()
        with self.assertRaises(ValueError):CheckpointStore(store.root,{'other':3}).load()
    def test_generation_retention_and_path_escape(self):
        store=CheckpointStore(self.root/'store',{'fixture':2})
        for value in (b'one',b'two',b'three'):store.publish_bytes(value)
        self.assertEqual(len(list(store.root.glob('*.bin'))),2);store.pointer.write_text('{"generation":"../../escape"}')
        with self.assertRaises(ValueError):store.load()


if __name__=='__main__':unittest.main()
