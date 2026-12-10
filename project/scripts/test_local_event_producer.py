"""Bounded synthetic engines/tokenizers only; never real Qwen output or gold."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from event_producer_sources import validate_policy
from event_producer_tokens import TokenPolicyUnavailable,tokenize_body
from frozen_event_cache_io import load_cache,text_hash,write_cache
from local_event_producer import execute_shards,local_artifacts
from test_frozen_event_cache_io import fixture,identity
from validation_io import sha256

ROOT=Path(__file__).resolve().parents[2]


def policy():return json.loads((ROOT/'project/config/frozen_producer_policy.json').read_text())


class SyntheticTokenizer:
    is_fast=True
    chat_template='synthetic_test_chat_not_Qwen'
    all_special_tokens=['<|synthetic_reserved|>']
    def __init__(self,bodies=('下降。',)):
        self.bodies=set(bodies);self.tokens={};self.texts={}
    def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return '<system>'+messages[0]['content']+'</system><user>'+messages[1]['content']+'</user><assistant>'
    def __call__(self,text,*,add_special_tokens,return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        pieces=list(text) if text in self.bodies else [text]
        ids=[];offsets=[];pos=0
        for piece in pieces:
            if piece not in self.tokens:
                identifier=len(self.tokens)+1;self.tokens[piece]=identifier;self.texts[identifier]=piece
            ids.append(self.tokens[piece]);offsets.append([pos,pos+len(piece)]);pos+=len(piece)
        return {'input_ids':ids,'offset_mapping':offsets}
    def decode(self,ids,*,skip_special_tokens,clean_up_tokenization_spaces):
        return ''.join(self.texts[int(i)] for i in ids)


class SyntheticEngine:
    profile='synthetic_cpu_only'
    def __init__(self,root,bodies=('下降。',),raw='valid'):
        self.tokenizer=SyntheticTokenizer(bodies);self.runtime={'profile':self.profile,'not_real_inference':True}
        self.model_files={'synthetic_model':root/'model.fixture'};self.tokenizer_files={'synthetic_tokenizer':root/'tokenizer.fixture'}
        self.model_files['synthetic_model'].write_text('synthetic no weights')
        self.tokenizer_files['synthetic_tokenizer'].write_text('synthetic tokenizer fixture')
        self.calls=0;self.raw=raw
    def infer(self,arrays):
        self.calls+=1;states=np.full((len(arrays['input_ids']),2),1000,dtype='float32')
        for j,i in enumerate(np.flatnonzero(arrays['token_roles']=='body')):states[i]=[2*j+1,2*j+3]
        output=json.dumps({'direction':'恶化','causes':[],'evidence':['下降']},ensure_ascii=False) if self.raw=='valid' else 'not json'
        return states,output


def pairs(n=1,body='下降。'):
    result=[]
    for i in range(n):
        src={'event_id':text_hash('synthetic-source-'+str(i)),'stock_code':'synthetic-route',
             'publication_date':'2020-01-03','available_date':'2020-01-06','body':body,'body_sha256':text_hash(body)}
        anon=src|{'event_id':text_hash('synthetic-anonymous-'+str(i))}
        result.append({'position':i+1,'kind':'earnings','original':src,'anonymous':anon,'binding':{'synthetic':True}})
    return result


class ProducerTests(unittest.TestCase):
    def test_exact_boundary_body_offsets_no_prompt_or_answer_pooling(self):
        p=policy();tok=SyntheticTokenizer();arrays,ranges=tokenize_body(tok,'下降。',p)
        self.assertEqual(ranges['end']-ranges['start'],3)
        self.assertEqual(arrays['token_roles'].tolist(),['wrapper','body','body','body','wrapper'])
        self.assertEqual(arrays['body_offsets'].tolist(),[[-1,-1],[0,1],[1,2],[2,3],[-1,-1]])
        self.assertFalse((arrays['token_roles']=='generated').any())

    def test_policy_refuses_downloads_gold_adapter_alignment_and_bad_budgets(self):
        for key,value in [('allow_model_download',True),('local_files_only',False),('SFT_tokenization_alignment_verified',True),
                           ('max_body_tokens',99999),('max_total_tokens',4096),('shard_events',True),('truncation','prefix')]:
            p=policy();p[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_policy(p)

    def test_tokenizer_failure_long_body_reserved_tokens_and_offsets_are_explicit(self):
        tok=SyntheticTokenizer();tok.is_fast=False
        with self.assertRaises(TokenPolicyUnavailable):tokenize_body(tok,'下降。',policy())
        with self.assertRaises(TokenPolicyUnavailable):tokenize_body(SyntheticTokenizer(),'<|synthetic_reserved|>',policy())
        body='长'*1025
        with self.assertRaisesRegex(TokenPolicyUnavailable,'budget'):tokenize_body(SyntheticTokenizer([body]),body,policy())
        class Gap(SyntheticTokenizer):
            def __call__(self,text,**kwargs):
                result=super().__call__(text,**kwargs)
                if text=='下降。':result['offset_mapping'][0]=[1,2]
                return result
        with self.assertRaises(TokenPolicyUnavailable):tokenize_body(Gap(),'下降。',policy())

    def test_generator_cache_streams_and_still_rejects_empty_or_ninth_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_cache(root/'one',identity(),(fixture() for _ in range(1)),scope='synthetic_cpu_only')
            with self.assertRaises(ValueError):write_cache(root/'empty',identity(),iter([]),scope='synthetic_cpu_only')
            self.assertFalse((root/'empty').exists())
            def many():
                for i in range(9):yield fixture()|{'event_id':text_hash('synthetic-'+str(i))}
            with self.assertRaises(ValueError):write_cache(root/'nine',identity(),many(),scope='synthetic_cpu_only')
            self.assertFalse((root/'nine').exists())

    def test_shard_roundtrip_body_json_failure_and_explicit_synthetic_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=SyntheticEngine(root,raw='failure')
            state=execute_shards(pairs(),engine,policy(),root/'out',variant='original',source_identity={'event_feature_window':['2020-01-02','2021-01-04']},scope='synthetic_cpu_only')
            self.assertTrue(state['complete']);self.assertEqual(engine.calls,1);self.assertFalse(state['actual_Qwen_outputs_generated'])
            shard=root/'out'/state['completed_shards']['0']['directory'];cache_path=shard/'cache/frozen_event_cache.json'
            doc,arrays=load_cache(cache_path,expected_sha256=sha256(cache_path))
            np.testing.assert_array_equal(arrays['events'][0],[3,5])
            self.assertTrue(arrays['body_available'][0]);self.assertFalse(arrays['event_json_valid'][0]);self.assertFalse(arrays['field_mask'].any())
            self.assertFalse(doc['real_qwen_cache_available'])

    def test_resume_skips_committed_shards_and_refuses_changed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=SyntheticEngine(root);p=policy();p['shard_events']=1
            source={'event_feature_window':['2020-01-02','2021-01-04']}
            first=execute_shards(pairs(2),engine,p,root/'out',variant='original',source_identity=source,scope='synthetic_cpu_only',stop_after_shards=1)
            self.assertFalse(first['complete']);self.assertEqual(engine.calls,1)
            second=execute_shards(pairs(2),engine,p,root/'out',variant='original',source_identity=source,scope='synthetic_cpu_only',resume=True)
            self.assertTrue(second['complete']);self.assertEqual(engine.calls,2)
            with self.assertRaises(ValueError):execute_shards(pairs(2),engine,p,root/'out',variant='anonymous',source_identity=source,scope='synthetic_cpu_only',resume=True)
            with self.assertRaises(ValueError):execute_shards(pairs(2),engine,p|{'max_body_tokens':1000},root/'out',variant='original',source_identity=source,scope='synthetic_cpu_only',resume=True)

    def test_original_and_anonymous_recompute_even_with_identical_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=SyntheticEngine(root);source={'event_feature_window':['2020-01-02','2021-01-04']}
            for variant in ('original','anonymous'):
                execute_shards(pairs(),engine,policy(),root/variant,variant=variant,source_identity=source,scope='synthetic_cpu_only')
            self.assertEqual(engine.calls,2)
            a=json.loads((root/'original/shard_00000_attempt_1/cache/frozen_event_cache.json').read_text())
            b=json.loads((root/'anonymous/shard_00000_attempt_1/cache/frozen_event_cache.json').read_text())
            self.assertNotEqual(set(a['records']),set(b['records']))

    def test_long_or_native_sources_stay_in_ledger_without_fake_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);body='长'*1025;engine=SyntheticEngine(root,[body])
            pair=pairs(body=body);pair.append(pairs()[0]|{'position':2,'kind':'lawsuit'})
            state=execute_shards(pair,engine,policy(),root/'out',variant='original',source_identity={'event_feature_window':['2020-01-02','2021-01-04']},scope='synthetic_cpu_only')
            self.assertEqual(engine.calls,0);self.assertEqual(state['vectors_produced'],0);self.assertEqual(state['unavailable_events'],2)
            index=json.loads((root/'out/shard_00000_attempt_1/shard_index.json').read_text())
            self.assertIsNone(index['cache_sha256']);self.assertEqual(len(index['records']),2)
            self.assertFalse(list((root/'out').rglob('*.npz')))

    def test_fake_engine_cannot_claim_real_local_inference(self):
        with tempfile.TemporaryDirectory() as tmp,self.assertRaises(ValueError):
            root=Path(tmp);execute_shards(pairs(),SyntheticEngine(root),policy(),root/'out',variant='original',source_identity={'event_feature_window':['2020-01-02','2021-01-04']})

    def test_local_artifact_inventory_refuses_remote_ids_missing_shards_and_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError):local_artifacts(root/'Qwen-not-local')
            (root/'config.json').write_text('{"model_type":"qwen3"}')
            (root/'model.safetensors').write_bytes(b'synthetic not weights')
            (root/'tokenizer.json').write_text('{}');(root/'tokenizer_config.json').write_text('{}')
            models,tokens=local_artifacts(root);self.assertIn('model.safetensors',models);self.assertIn('tokenizer.json',tokens)
            (root/'model.safetensors.index.json').write_text('{"weight_map":{"w":"missing.safetensors"}}')
            with self.assertRaises(ValueError):local_artifacts(root)
            (root/'model.safetensors.index.json').unlink();(root/'adapter_config.json').write_text('{}')
            with self.assertRaises(ValueError):local_artifacts(root)


if __name__=='__main__':unittest.main()
