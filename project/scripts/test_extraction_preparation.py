"""File/tokenizer fixtures only; no training, model inference or downloads."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from annotation_validation import SOURCE_FIELDS
from event_producer_sources import validate_policy
from event_producer_tokens import tokenize_body, tokenize_supervised, TokenPolicyUnavailable
from extraction_runtime_contract import adapter_binding, validate_adapter_binding
from prepare_extraction_dataset import export_candidates
from test_local_event_producer import SyntheticTokenizer, policy

ROOT=Path(__file__).resolve().parents[2]


class SupervisedTokenizer(SyntheticTokenizer):
    def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,enable_thinking):
        assert not tokenize and enable_thinking is False
        prefix='<system>'+messages[0]['content']+'</system><user>'+messages[1]['content']+'</user><assistant>'
        return prefix if len(messages)==2 else prefix+messages[2]['content']+'</assistant>'
    def __call__(self,text,**kwargs):
        if text.startswith('{'):self.bodies.add(text)
        return super().__call__(text,**kwargs)


def row(key='one',split='train',body='同比上涨。',direction='改善'):
    value={f:'value' for f in SOURCE_FIELDS}
    value.update(record_id=key,forecast_text=body,proposed_split=split,publication_date='2019-01-01',
                 direction=direction,causes_json='[]',evidence_json=json.dumps([body],ensure_ascii=False),
                 human_gold=False,model_training_ready=False,review_status='pending_user_acceptance',needs_adjudication='no')
    return value


class ExtractionPreparationTests(unittest.TestCase):
    def test_shared_rules_prompt_ids_match_supervised_prefix_and_labels_exclude_body(self):
        rules=json.loads((ROOT/'标注工作区/当前标注规则.json').read_text())
        tok=SupervisedTokenizer(['上涨。']);p=policy()
        prompt,interval=tokenize_body(tok,'上涨。',p,rules=rules)
        target={'direction':'改善','causes':[],'evidence':['上涨。']}
        encoded,meta=tokenize_supervised(tok,'上涨。',target,p,rules=rules)
        n=len(prompt['input_ids'])
        np.testing.assert_array_equal(encoded['input_ids'][:n],prompt['input_ids'])
        self.assertTrue((encoded['labels'][:n]==-100).all())
        np.testing.assert_array_equal(encoded['labels'][n:],encoded['input_ids'][n:])
        self.assertEqual(meta['start'],interval['start'])
        self.assertEqual(meta['completion_start'],n)

    def test_nonliteral_supervised_evidence_rejected(self):
        with self.assertRaises(ValueError):
            tokenize_supervised(SupervisedTokenizer(),'上涨。',{'direction':'改善','causes':[],'evidence':['下跌']},policy())

    def test_long_completion_rejected_not_truncated(self):
        body='长'*600
        with self.assertRaisesRegex(TokenPolicyUnavailable,'completion_budget'):
            tokenize_supervised(SupervisedTokenizer([body]),body,{'direction':'不明确','causes':[],'evidence':[body]},policy())

    def test_v2_support_is_not_actual_alignment_or_execution_approval(self):
        p=policy();p['version']='local-frozen-qwen3-producer-v2';p['adapter_supported_in_this_version']=True
        self.assertIs(validate_policy(p),p)
        p['SFT_tokenization_alignment_verified']=True
        with self.assertRaises(ValueError):validate_policy(p)

    def test_candidate_export_retains_held_members_and_never_approves_gold(self):
        rows=[row(),row('held','validation')];rows[1]['needs_adjudication']='yes';rows[1]['hold_reason']='source conflict'
        pack={'main':{r['record_id']:{f:r[f] for f in SOURCE_FIELDS} for r in rows}}
        rules=json.loads((ROOT/'标注工作区/当前标注规则.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            report=export_candidates(rows,pack,rules,Path(tmp))
            self.assertEqual(report['canonical_members'],2);self.assertEqual(report['eligible_candidate_members'],1)
            self.assertFalse(report['human_Gold_approved'])
            self.assertTrue((Path(tmp)/'held_records.jsonl').read_text())
            item=json.loads((Path(tmp)/'train.jsonl').read_text())
            self.assertFalse(item['human_gold']);self.assertEqual(item['messages'][1]['role'],'user')

    def test_changed_source_is_not_silently_exported(self):
        value=row();pack={'main':{'one':{f:value[f] for f in SOURCE_FIELDS}}};value['forecast_text']='modified'
        with tempfile.TemporaryDirectory() as tmp,self.assertRaises(ValueError):
            export_candidates([value],pack,json.loads((ROOT/'标注工作区/当前标注规则.json').read_text()),Path(tmp))

    def test_conflicting_duplicate_directions_are_held_without_dropping_source_frame(self):
        rows=[row(),row('two',direction='恶化')]
        pack={'main':{r['record_id']:{f:r[f] for f in SOURCE_FIELDS} for r in rows}}
        with tempfile.TemporaryDirectory() as tmp:
            report=export_candidates(rows,pack,json.loads((ROOT/'标注工作区/当前标注规则.json').read_text()),Path(tmp))
            self.assertEqual(report['held_members'],2);self.assertEqual(report['canonical_members'],2)

    def test_adapter_binding_refuses_changed_rules_weights_or_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);adapter=root/'adapter';adapter.mkdir()
            (adapter/'adapter_config.json').write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
            (adapter/'adapter_model.safetensors').write_bytes(b'synthetic fixture, not real weights')
            base=root/'base.fixture';base.write_text('synthetic base')
            token=root/'token.fixture';token.write_text('synthetic tokenizer')
            model={'base':base};tokens={'token':token};rules=json.loads((ROOT/'标注工作区/当前标注规则.json').read_text())
            p=policy();binding=adapter_binding(adapter,model,tokens,p,rules)
            path=root/'binding.json';path.write_text(json.dumps(binding))
            validate_adapter_binding(adapter,path,model,tokens,p,rules)
            changed=deepcopy(rules);changed['direction_policy']+='changed'
            with self.assertRaises(ValueError):validate_adapter_binding(adapter,path,model,tokens,p,changed)
            base.write_text('changed')
            with self.assertRaises(ValueError):validate_adapter_binding(adapter,path,model,tokens,p,rules)

    def test_train_module_import_has_no_model_dependency_or_execution(self):
        from train_qlora import ChatJsonlDataset
        self.assertTrue(callable(ChatJsonlDataset))

    def test_quality_ledger_mismatches_are_rejected_and_unknown_source_is_unavailable(self):
        from event_producer_sources import with_source_quality
        from test_local_event_producer import pairs
        pair=pairs()[0]
        record={'revised_event_id':pair['original']['event_id'],'body_sha256':pair['original']['body_sha256'],
                'flags':['source_unresolved'],'source_complete_field_or_restored':False}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'quality.jsonl';path.write_text(json.dumps(record)+'\n')
            result=list(with_source_quality([pair],path))
            self.assertEqual(result[0]['source_unavailable_reason'],'source_quality_unresolved')
            record['body_sha256']='0'*64;path.write_text(json.dumps(record)+'\n')
            with self.assertRaises(ValueError):list(with_source_quality([pair],path))

    def test_quality_unavailable_prevents_even_synthetic_model_calls(self):
        from test_local_event_producer import SyntheticEngine,pairs
        from local_event_producer import execute_shards
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=SyntheticEngine(root)
            pair=pairs()[0];pair['source_unavailable_reason']='source_quality_unresolved'
            state=execute_shards([pair],engine,policy(),root/'out',variant='original',
                source_identity={'event_feature_window':['2020-01-02','2021-01-04']},scope='synthetic_cpu_only')
            self.assertEqual(engine.calls,0);self.assertEqual(state['vectors_produced'],0)

    def test_actual_entrypoints_refuse_execution_before_optional_model_dependencies(self):
        import subprocess,sys
        cases=[('train_qlora.py',['--train','missing','--validation','missing']),
               ('evaluate_event_extractor.py',['--data','missing','--output-dir','missing-output'])]
        for name,args in cases:
            result=subprocess.run([sys.executable,str(ROOT/'project/scripts'/name),*args],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('PermissionError',result.stderr)
            self.assertNotIn("No module named 'peft'",result.stderr)


if __name__=='__main__':unittest.main()
