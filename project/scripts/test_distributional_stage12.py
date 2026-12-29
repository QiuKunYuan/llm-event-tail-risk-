"""Untrained mechanism prototype contracts, not financial results."""
import math
import unittest
import torch
from distributional_stage12_model import loss_bin_probabilities,DistributionalPriceRelation


class DistributionalContracts(unittest.TestCase):
    def test_four_bins_equal_normal_log_return_CDF_partition(self):
        mean=torch.tensor([0.],dtype=torch.float64);sigma=torch.tensor([.05],dtype=torch.float64)
        p=loss_bin_probabilities(mean,sigma,0.,3.)
        expected=.5*(1+torch.erf(torch.tensor(math.log(.95)/.05,dtype=torch.float64)/math.sqrt(2)))
        self.assertAlmostEqual(float(p[0,2:].sum()),float(expected),places=12);self.assertAlmostEqual(float(p.sum()),1.,places=12)

    def test_positive_scale_and_valid_tail_mixture_required(self):
        for scale,w,k in [(0.,.1,2.),(.05,1.2,2.),(.05,.1,.5)]:
            with self.assertRaises(ValueError):loss_bin_probabilities(torch.zeros(1),torch.tensor([scale]),w,k)

    def fixture(self):
        return {'x':torch.randn(4,205),'edges':torch.empty((2,0),dtype=torch.long),'share':torch.empty(0),'edge_age':torch.empty(0)}

    def test_missing_graph_exact_fallback_and_no_certification(self):
        m=DistributionalPriceRelation({'family':'graph'},{'mean':[0.]*205,'scale':[1.]*205});m.eval();o=m(self.fixture())
        torch.testing.assert_close(o['probability'],o['price_probability'],rtol=0,atol=0);self.assertFalse(o['formal_graph_accepted'])
        self.assertTrue((o['latent_log_return_scale']>0).all())

    def test_peer_weights_bounded_and_nested_probability(self):
        b=self.fixture();b['edges']=torch.tensor([[0,1],[0,0]]);b['share']=torch.tensor([.2,.3]);b['edge_age']=torch.tensor([5.,8.])
        m=DistributionalPriceRelation({'family':'graph'},{'mean':[0.]*205,'scale':[1.]*205});m.eval();o=m(b);p=o['probability']
        torch.testing.assert_close(p.sum(1),torch.ones(4));self.assertTrue((o['graph_weight']<=o['graph_reliability']+1e-6).all())
        self.assertTrue(((1-p[:,0])>=p[:,2:].sum(1)-1e-6).all());self.assertTrue((p[:,2:].sum(1)>=p[:,3]).all())

    def test_parameter_gradients_finite_without_optimizer(self):
        m=DistributionalPriceRelation({'family':'price'},{'mean':[0.]*205,'scale':[1.]*205});o=m(self.fixture());loss=-torch.log(o['probability'].clamp_min(1e-8))[:,0].mean();loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))


if __name__=='__main__':unittest.main()
