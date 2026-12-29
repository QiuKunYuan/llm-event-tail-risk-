"""File/tensor contracts only, never a financial performance result."""
import unittest
import numpy as np
import torch
from optimized_stage12_data import return_features,OptimizedFold
from optimized_stage12_model import EnrichedPriceRelation,training_loss,CausalSequence


def fixture(n=4):
    return {'x':torch.randn(n,205),'sequence':torch.randn(n,20,3),'sequence_mask':torch.ones(n,20,3,dtype=torch.bool),
        'edges':torch.empty((2,0),dtype=torch.long),'share':torch.empty(0),'edge_age':torch.empty(0)}


class OptimizedStage12Tests(unittest.TestCase):
    def test_multiscale_features_correct_compound_and_missing_count(self):
        r=np.zeros((2,60,3));r[0,:,0]=.01;m=np.ones_like(r,dtype=bool);m[1,:,0]=False;r[1,:,0]=np.nan
        x=return_features(r,m);self.assertEqual(x.shape,(2,135));self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(float(x[0,9+6]),1.01**5-1,places=6);self.assertEqual(x[1,9+7],0);self.assertEqual(x[1,9+6],0)

    def test_invalid_observed_returns_rejected(self):
        r=np.zeros((1,60,3));m=np.ones_like(r,dtype=bool);r[0,0,0]=-1.1
        with self.assertRaises(ValueError):return_features(r,m)
        r[0,0,0]=np.nan
        with self.assertRaises(ValueError):return_features(r,m)

    def test_all_price_encoders_valid_normalized_probabilities(self):
        for encoder in ('stats','tcn','gru'):
            model=EnrichedPriceRelation({'family':'price','encoder':encoder});model.eval();o=model(fixture())
            torch.testing.assert_close(o['probability'].sum(1),torch.ones(4));self.assertTrue((o['graph_weight']==0).all())
            self.assertFalse(o['formal_graph_accepted'])

    def test_missing_and_singleton_graph_exact_price_fallback(self):
        model=EnrichedPriceRelation({'family':'graph','encoder':'stats'});model.eval();b=fixture();o=model(b)
        torch.testing.assert_close(o['probability'],o['price_probability'],rtol=0,atol=0)
        b['edges']=torch.tensor([[0],[0]]);b['share']=torch.tensor([.2]);b['edge_age']=torch.tensor([5.]);o=model(b)
        torch.testing.assert_close(o['probability'],o['price_probability'],rtol=0,atol=0);self.assertEqual(o['graph_available'].sum(),0)

    def test_graph_reliability_bounds_and_invalid_edges(self):
        model=EnrichedPriceRelation({'family':'graph','encoder':'tcn'});model.eval();b=fixture();b['edges']=torch.tensor([[0,1],[0,0]])
        b['share']=torch.tensor([.2,.3]);b['edge_age']=torch.tensor([5.,8.]);o=model(b)
        self.assertTrue((o['graph_weight']<=o['graph_reliability']+1e-6).all());self.assertEqual(o['graph_available'].tolist(),[1,1,0,0])
        b['edge_age'][0]=-1
        with self.assertRaises(ValueError):model(b)
        b['edge_age'][0]=2;b['share'][0]=float('nan')
        with self.assertRaises(ValueError):model(b)

    def test_proper_NLL_and_binary_auxiliary_unknown_refused(self):
        p=torch.tensor([[.4,.3,.2,.1],[.1,.2,.3,.4]],requires_grad=True);y=torch.tensor([0,3])
        loss,terms=training_loss(p,y,{'binary_weight':.5,'rank_weight':.1});self.assertTrue(torch.isfinite(loss));loss.backward();self.assertTrue(torch.isfinite(p.grad).all())
        with self.assertRaises(ValueError):training_loss(p,torch.tensor([-1,3]),{})

    def test_causal_convolution_prefix_unaffected_by_later_history(self):
        layer=CausalSequence();x=torch.randn(2,6,20);changed=x.clone();changed[:,:,10:]+=20
        a=layer.first(torch.nn.functional.pad(x,(2,0)));b=layer.first(torch.nn.functional.pad(changed,(2,0)))
        torch.testing.assert_close(a[:,:,:10],b[:,:,:10],rtol=0,atol=0)

    def test_empty_short_sequence_zero_state(self):
        layer=CausalSequence();x=torch.randn(4,20,3);mask=torch.zeros_like(x,dtype=torch.bool)
        torch.testing.assert_close(layer(x,mask),torch.zeros(4,64),rtol=0,atol=0)

    def test_search_inference_refuses_test_before_any_data_or_model_call(self):
        from run_optimized_stage12_search import infer_selection
        with self.assertRaises(PermissionError):infer_selection(None,None,role='test')
        with self.assertRaises(PermissionError):infer_selection(None,None,role='calibration')

    def test_search_missing_record_refuses_before_launch(self):
        from unittest.mock import patch
        from run_optimized_stage12_search import require_record
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaises(PermissionError):require_record()

    def test_development_dataset_does_not_allow_test(self):
        d=OptimizedFold.__new__(OptimizedFold);d.a={'train':{}}
        with self.assertRaises(PermissionError):d.days('test')
        with self.assertRaises(PermissionError):d.frame_metadata('calibration')
        with self.assertRaises(PermissionError):d.table('test')


if __name__=='__main__':unittest.main()
