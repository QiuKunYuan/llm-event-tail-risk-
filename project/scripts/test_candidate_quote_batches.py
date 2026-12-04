"""Past-only quote transforms; no financial optimization/score tests."""
from copy import deepcopy
import unittest
import numpy as np
from build_candidate_quote_batches import extend_batch


class CandidateQuoteTests(unittest.TestCase):
    def setUp(self):
        self.original={'seq':np.array([[[.01],[.02]]],dtype=np.float32),'seq_mask':np.ones((1,2,1),dtype=bool),
                       'seq_source_ordinal':np.array([[[737795],[737796]]],dtype=np.int64),
                       'seq_available_ordinal':np.array([[[737795],[737796]]],dtype=np.int64)}
        self.q={'raw':{'stock_code':'000001','date':'2021-01-05'},'numeric':{'close':10.,'volume':100.,'amount':1000.},
                'source_sha256':'a'*64,'source_kind':'synthetic_fixture','source_locator':'row1'}

    def test_masks_and_raw_return_unchanged(self):
        a,p=extend_batch(self.original,['2021-01-04','2021-01-05'],['000001'],{('000001','2021-01-05'):self.q})
        self.assertEqual(a['seq'].shape,(1,2,4))
        np.testing.assert_array_equal(a['seq'][:,:,0],self.original['seq'][:,:,0])
        self.assertFalse(a['seq_mask'][0,0,1:].any())
        self.assertTrue(a['seq_mask'][0,1].all())
        self.assertAlmostEqual(float(a['seq'][0,1,2]),np.log1p(100),places=5)
        self.assertEqual(len(p),3)

    def test_key_mismatch_refused(self):
        q=deepcopy(self.q);q['raw']['date']='2026-01-01'
        with self.assertRaises(ValueError):extend_batch(self.original,['2021-01-04','2021-01-05'],['000001'],{('000001','2021-01-05'):q})

    def test_missing_or_negative_not_zero_valid(self):
        q=deepcopy(self.q);q['numeric']={'close':None,'volume':-1,'amount':None}
        a,p=extend_batch(self.original,['2021-01-04','2021-01-05'],['000001'],{('000001','2021-01-05'):q})
        self.assertFalse(a['seq_mask'][:,:,1:].any());self.assertEqual(p,[])

    def test_history_mismatch_refused(self):
        with self.assertRaises(ValueError):extend_batch(self.original,['2021-01-05'],['000001'],{})


if __name__=='__main__':unittest.main()
