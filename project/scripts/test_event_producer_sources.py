"""Synthetic source pairing tests: no model/token inference or actual gold."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from event_producer_sources import paired_sources,feature_window
from frozen_event_cache_io import digest_json,text_hash
from input_transform_controls import anonymize_source
from validate_input_controls import POLICY

SESSIONS=['2017-01-03','2017-01-04','2017-01-05','2017-01-06']


def source():
    body='甲公司预计下降。'
    return {'event_id':text_hash('synthetic original'),'stock_code':'synthetic-route',
            'publication_date':'2017-01-03','available_date':'2017-01-04','body':body,'body_sha256':text_hash(body)}


def inputs(root):
    original=source();spans=[{'start':0,'end':3,'kind':'company','literal':'甲公司','source_sha256':text_hash('synthetic name')}]
    anonymous,binding=anonymize_source(original,spans,policy_sha256=digest_json(POLICY))
    values=[original|{'kind':'earnings'},anonymous,binding|{'spans':spans}]
    paths=[root/'original.jsonl.gz',root/'anonymous.jsonl.gz',root/'bindings.jsonl.gz']
    for path,value in zip(paths,values):
        with gzip.open(path,'wt') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    return paths,values


class SourcePairTests(unittest.TestCase):
    def test_original_anonymous_bound_and_routing_not_part_of_model_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths,_=inputs(Path(tmp));rows=list(paired_sources(*paths,SESSIONS))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['anonymous']['body'],'[公司]预计下降。')
            self.assertEqual(rows[0]['kind'],'earnings')
            self.assertNotIn('synthetic-route',rows[0]['anonymous']['body'])

    def test_truncated_mismatched_or_relabelled_source_is_rejected(self):
        for change in ('truncated','body','route','policy','duplicate'):
            with tempfile.TemporaryDirectory() as tmp:
                paths,values=inputs(Path(tmp))
                if change=='truncated':
                    with gzip.open(paths[1],'wt') as f:f.write('')
                elif change=='duplicate':
                    for path,value in zip(paths,values):
                        with gzip.open(path,'at') as f:f.write(json.dumps(value)+'\n')
                else:
                    if change=='body':values[1]['body']='changed'
                    elif change=='route':values[1]['stock_code']='future-route'
                    else:values[2]['policy_sha256']=text_hash('different policy')
                    for path,value in zip(paths,values):
                        with gzip.open(path,'wt') as f:f.write(json.dumps(value)+'\n')
                with self.subTest(change=change),self.assertRaises(ValueError):list(paired_sources(*paths,SESSIONS))

    def test_blank_lines_cannot_silently_change_pair_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths,_=inputs(Path(tmp))
            with gzip.open(paths[0],'at') as f:f.write('\n')
            with self.assertRaises(ValueError):list(paired_sources(*paths,SESSIONS))

    def test_feature_window_uses_market_sessions_not_calendar_days(self):
        policy={'prediction_start':'2017-01-05','prediction_end':'2017-01-06','event_history_sessions':2}
        self.assertEqual(feature_window(policy,SESSIONS),('2017-01-04','2017-01-06'))


if __name__=='__main__':unittest.main()
