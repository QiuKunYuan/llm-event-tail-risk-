"""Stage12 contract tests, no optimizer steps or synthetic financial-score claims."""
import json
from pathlib import Path
import tempfile
import unittest
from datetime import date
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from stage12_model_data import Stage12Dataset,CandidatePriceRelationModel
from research_model import peer_messages
from model_execution_policy import require_model_execution
from run_stage12_experiments import threshold_f2,prediction_frame,score,artifact_hashes,verify_artifacts,run


def fixture(n=4):
    return {'seq':torch.ones(n,5,4),'seq_mask':torch.ones(n,5,4,dtype=torch.bool),
        'market_seq':torch.ones(1,5,2),'market_mask':torch.ones(1,5,2,dtype=torch.bool),'market_index':torch.zeros(n,dtype=torch.long),
        'sector_seq':torch.ones(1,5,1),'sector_mask':torch.ones(1,5,1,dtype=torch.bool),'sector_index':torch.zeros(n,dtype=torch.long),
        'edges':torch.empty(2,0,dtype=torch.long),'share':torch.empty(0),'edge_age':torch.empty(0)}


class Stage12Tests(unittest.TestCase):
    def test_permission_is_profile_limited_even_when_training_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'project/config').mkdir(parents=True)
            (root/'project/config/model_execution_policy.json').write_text(json.dumps({'training_allowed':True,'model_inference_allowed':True,
                'explicit_new_user_execution_instruction':'explicit stage12 request','allowed_execution_profiles':['stage12_candidate_price']}))
            require_model_execution('training',root,'stage12_candidate_price')
            for profile in (None,'Qwen','stage12_candidate_graph'):
                with self.assertRaises(PermissionError):require_model_execution('training',root,profile)

    def test_no_graph_same_model_exact_price_fallback(self):
        torch.manual_seed(42);model=CandidatePriceRelationModel(True);model.eval();out=model(fixture())
        torch.testing.assert_close(out['probability'],out['price_probability'],rtol=0,atol=0)
        self.assertFalse(out['formal_graph_accepted']);self.assertTrue((out['graph_weight']==0).all())

    def test_single_holder_has_no_peer_and_shared_holder_excludes_self(self):
        m=torch.tensor([[10.],[30.]])
        c=torch.tensor([0,1]);h=torch.tensor([0,0]);w=torch.tensor([.2,.3])
        value,mass=peer_messages(m,c,h,w,2)
        torch.testing.assert_close(value[:,0],torch.tensor([30.,10.]))
        value,mass=peer_messages(m[:1],c[:1],h[:1],w[:1],1)
        self.assertEqual(mass.item(),0);self.assertEqual(value.item(),0)

    def test_candidate_probabilities_nested_and_weight_reliability_bound(self):
        b=fixture();b['edges']=torch.tensor([[0,1],[0,0]]);b['share']=torch.tensor([.2,.3]);b['edge_age']=torch.tensor([2.,3.])
        model=CandidatePriceRelationModel(True);model.eval();o=model(b);p=o['probability']
        torch.testing.assert_close(p.sum(1),torch.ones(4));self.assertTrue((p>=0).all())
        self.assertTrue((o['graph_weight']<=o['graph_reliability']+1e-6).all())
        self.assertTrue(((1-p[:,0])>=p[:,2:].sum(1)-1e-6).all())
        self.assertTrue((p[:,2:].sum(1)>=p[:,3]).all())

    def test_negative_shares_or_future_edges_not_accepted(self):
        b=fixture();b['edges']=torch.tensor([[0,1],[0,0]]);b['share']=torch.tensor([-.1,.3]);b['edge_age']=torch.tensor([2.,3.])
        with self.assertRaises(ValueError):CandidatePriceRelationModel(True)(b)
        b['share']=torch.tensor([.1,.3]);b['edge_age'][0]=-1
        with self.assertRaises(ValueError):CandidatePriceRelationModel(True)(b)

    def test_date_batches_keep_institution_namespaces_disjoint(self):
        d=Stage12Dataset.__new__(Stage12Dataset);d.si=np.arange(100);d.days=[f'2020-01-{i+1:02d}' for i in range(31)]+[f'2020-02-{i+1:02d}' for i in range(29)]+[f'2020-03-{i+1:02d}' for i in range(20)]
        d.ordinal=np.asarray([date.fromisoformat(s).toordinal() for s in d.days]);d.groups={'train':{}}
        for day in (65,66):d.groups['train'][day]=(np.ones(100,bool),np.zeros(100,'int64'),np.zeros(100,'int64'),np.zeros(100,'int64'),np.zeros(100,'int64'))
        d.a={'stock':np.ones((100,80,4),'float32'),'stock_mask':np.ones((100,80,4),bool),'market':np.ones((80,2),'float32'),'market_mask':np.ones((80,2),bool),
             'sector_mapping':np.zeros((100,80),'int16'),'sector':np.ones((1,80,1),'float32'),'sector_mask':np.zeros((1,80,1),bool)}
        for name in ('mapping_source','mapping_available','mapping_effective'):d.a[name]=np.zeros((100,80),'int32')
        d.graph=lambda day,active:(np.asarray([0,1]),np.asarray([0,0]),np.asarray([.1,.2],'float32'),np.asarray([2.,2.],'float32'))
        b=d.batch([65,66],'train',True)
        self.assertEqual(b['edges'].tolist(),[[0,1,100,101],[0,0,1,1]])
        self.assertEqual(tuple(b['seq'].shape),(200,60,4));self.assertEqual(tuple(b['market_seq'].shape),(2,60,2))

    def test_threshold_optimized_only_by_calibration_values_matches_bruteforce(self):
        p=np.asarray([.2,.2,.4,.7,.8]);y=np.asarray([0,1,1,0,1]);actual=threshold_f2(p,y)
        values=[]
        for t in np.unique(np.r_[0.,p,1.]):
            a=p>=t;tp=(a&(y==1)).sum();fp=(a&(y==0)).sum();fn=(~a&(y==1)).sum()
            values.append((5*tp/max(5*tp+4*fn+fp,1),float(t)))
        self.assertEqual(actual,max(values)[1])

    def test_completed_artifacts_require_exact_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'weights.bin').write_bytes(b'original');(root/'completed.json').write_text('{}')
            hashes=artifact_hashes(root);self.assertNotIn('completed.json',hashes);verify_artifacts(root,hashes)
            (root/'weights.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_artifacts(root,hashes)
            with self.assertRaises(ValueError):verify_artifacts(root,{})

    def test_execution_denied_before_creating_output(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'must-not-exist'
            with patch('run_stage12_experiments.require_model_execution',side_effect=PermissionError('denied')):
                with self.assertRaises(PermissionError):run(tmp,tmp,out,['2021'],[42])
            self.assertFalse(out.exists())

    def test_unknown_members_retained_and_not_negative_labels(self):
        meta=[{'date':'2021-01-04','stock_code':str(i),'label_bin':y} for i,y in enumerate([0,2,-1])]
        p=np.asarray([[.7,.1,.1,.1],[.1,.1,.7,.1],[.1,.1,.1,.7]])
        f=prediction_frame(meta,p);result=score(f,.5)
        self.assertEqual(result['prediction_members'],3);self.assertEqual(result['known_outcomes'],2);self.assertEqual(result['unknown_outcomes'],1)
        self.assertEqual(result['AP_loss_5pct'],average_precision_score([0,1],[.2,.8]))


if __name__=='__main__':unittest.main()
