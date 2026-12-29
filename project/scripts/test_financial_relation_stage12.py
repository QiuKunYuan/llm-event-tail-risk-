"""Tensor/feature tests only, no optimizer steps or financial performance."""
import unittest
import numpy as np
import torch
from financial_relation_stage12_data import extra_features,pair_graph,graph_summary,PEER_FEATURES
from financial_relation_stage12_model import FinancialSpillover,four_bins


class FeatureTests(unittest.TestCase):
    def inputs(self,n=3):
        rng=np.random.default_rng(42);raw=np.zeros((n,60,4));raw[:,:,0]=rng.normal(0,.02,(n,60));raw[:,:,1]=10*np.cumprod(1+raw[:,:,0],axis=1);raw[:,:,2]=np.log1p(1000);raw[:,:,3]=np.log1p(10000)
        return raw,np.ones_like(raw,dtype=bool),np.zeros((n,60)),np.zeros((n,60)),np.ones((n,60,2),bool)
    def test_shape_and_missing(self):
        args=list(self.inputs());args[1][1]=False;args[4][1]=False;x,s,m=extra_features(*args)
        self.assertEqual(x.shape,(3,106));self.assertEqual(s.shape,(3,20,8));self.assertTrue(np.isfinite(x).all());self.assertTrue((s[1]==0).all());self.assertFalse(m[1].any())
    def test_unit_invariance_relative_volume(self):
        args=list(self.inputs());x,_,_=extra_features(*args);raw=args[0].copy();raw[:,:,2]=np.log1p(np.expm1(raw[:,:,2])*100);raw[:,:,3]=np.log1p(np.expm1(raw[:,:,3])*100);args[0]=raw;xx,_,_=extra_features(*args)
        np.testing.assert_allclose(x[:,:64],xx[:,:64],atol=1e-4)
    def graph(self):
        return {'member':torch.tensor([1,1,1,1],dtype=torch.bool),'edges':torch.tensor([[0,1,2,3],[0,0,1,1]]),'share':torch.tensor([.2,.3,.1,.4]),'edge_age':torch.tensor([0.,2.,5.,8.])}
    def test_graph_no_self_and_no_date_crossing(self):
        w,a=pair_graph(self.graph(),2);self.assertEqual(w.shape,(2,2,2));self.assertTrue((np.diagonal(w,axis1=1,axis2=2)==0).all());self.assertTrue((a>=0).all());self.assertGreater(w[0,0,1],0)
    def test_singleton_and_unknown_not_negative(self):
        b=self.graph();b['member'][1]=False;w,_=pair_graph(b,2);self.assertTrue((w[0]==0).all());self.assertEqual(len(PEER_FEATURES),33)
    def test_negative_age_rejected(self):
        b=self.graph();b['edge_age'][0]=-1
        with self.assertRaises(ValueError):pair_graph(b,2)
    def test_graph_summary_empty(self):
        g=graph_summary(np.ones((2,311)),np.zeros((2,2)),np.zeros((2,2)));self.assertEqual(g.shape,(2,69));self.assertTrue((g==0).all())


class ModelTests(unittest.TestCase):
    def batch(self):
        return {'x':torch.randn(6,311),'sequence':torch.randn(6,20,8),'sequence_mask':torch.ones(6,20,8,dtype=torch.bool),'peer_weight':torch.zeros(2,3,3),'peer_age':torch.zeros(2,3,3),'cohort_size':3}
    def test_factorization_nested(self):
        p=four_bins(torch.randn(40,3));torch.testing.assert_close(p.sum(1),torch.ones(40));self.assertTrue((p>=0).all());self.assertTrue((p[:,3]<=p[:,2:].sum(1)).all())
    def test_empty_graph_exact_price_fallback(self):
        m=FinancialSpillover({'family':'relation'}).eval();b=self.batch();o=m(b);torch.testing.assert_close(o['probability'],o['price_probability'],rtol=0,atol=0);self.assertTrue((o['graph_weight']==0).all())
    def test_gradient_and_initial_residual(self):
        torch.manual_seed(42);m=FinancialSpillover({'family':'relation','graph_dropout':0});b=self.batch();b['peer_weight'][:,0,1]=.2;b['peer_weight'][:,1,0]=.2;o=m(b);torch.testing.assert_close(o['graph_probability'],o['price_probability']);loss=-o['probability'][:,2].log().mean();loss.backward();self.assertGreater(float(m.delta.weight.grad.abs().sum()),0);self.assertFalse(o['formal_graph_accepted'])
    def test_self_edges_rejected(self):
        m=FinancialSpillover({'family':'relation'});b=self.batch();b['peer_weight'][0,0,0]=1
        with self.assertRaises(ValueError):m(b)
    def test_unknown_loss_rejected(self):
        from optimized_stage12_model import training_loss
        with self.assertRaises(ValueError):training_loss(four_bins(torch.randn(2,3)),torch.tensor([2,-1]),{})
    def test_new_trainer_requires_record(self):
        from training_journal import hook
        result=hook({'tool_name':'Bash','cwd':'/home/admin/workspace','tool_input':{'command':'python3 /home/admin/workspace/llm-event-tail-risk-/project/scripts/run_financial_relation_stage12.py --inputs /tmp/unavailable'}})
        self.assertEqual(result['hookSpecificOutput']['permissionDecision'],'deny')
    def test_independent_probability_validator(self):
        from evaluate_financial_relation_stage12 import valid_probability
        valid_probability(np.full((3,4),.25),3)
        with self.assertRaises(ValueError):valid_probability(np.full((3,4),.3),3)


if __name__=='__main__':unittest.main()
