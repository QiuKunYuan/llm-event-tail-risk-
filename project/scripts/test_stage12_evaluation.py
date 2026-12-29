"""Pure saved-result evaluation tests; no model fitting or inference."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_stage12_results import weighted_ap_replicates,date_resample_counts,calibration_threshold,binary_metrics,check_members,check_hashes,digest


class Stage12EvaluationTests(unittest.TestCase):
    def test_weighted_AP_exact_with_ties_zero_weights_and_date_multiplicity(self):
        y=np.asarray([0,1,1,0,1,0,1]);p=np.asarray([.2,.2,.7,.8,.7,.4,.1]);days=np.asarray([0,0,1,1,2,2,2])
        counts=np.asarray([[1,1,1],[2,0,1],[0,3,0],[0,0,3]])
        actual=weighted_ap_replicates(y,p,days,counts,batch_size=2)
        expected=[average_precision_score(y,p,sample_weight=c[days]) for c in counts]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)

    def test_random_weighted_AP_matches_sklearn_many_tied_ranks(self):
        rng=np.random.default_rng(42);y=rng.integers(0,2,301);p=rng.integers(0,20,301)/20;days=rng.integers(0,30,301)
        counts=rng.integers(0,6,(45,30));actual=weighted_ap_replicates(y,p,days,counts)
        expected=[average_precision_score(y,p,sample_weight=c[days]) for c in counts]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)

    def test_no_sampled_positives_undefined_not_zero(self):
        actual=weighted_ap_replicates([0,1],[.8,.9],[0,1],np.asarray([[2,0],[1,1]]))
        self.assertTrue(np.isnan(actual[0]));self.assertEqual(actual[1],1.)

    def test_moving_blocks_full_date_count_and_long_block_whole_fold(self):
        counts=date_resample_counts(27,5,30,np.random.default_rng(42))
        self.assertTrue((counts.sum(1)==27).all());self.assertTrue((counts>=0).all())
        np.testing.assert_equal(date_resample_counts(7,60,8,np.random.default_rng(42)),np.ones((8,7),int))

    def test_F2_independent_threshold_matches_exhaustive_confusion_counts(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            p=rng.integers(0,20,31)/20;y=rng.integers(0,2,31).astype(bool)
            expected=[]
            for t in np.unique(np.r_[0,p,1]):
                a=p>=t;tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum())
                expected.append((5*tp/max(5*tp+4*fn+fp,1),float(t)))
            self.assertAlmostEqual(calibration_threshold(p,y),max(expected)[1])
        self.assertIsNone(calibration_threshold(np.asarray([.8,.9]),np.asarray([False,False])))

    def test_Top10_selects_unknown_before_filtering(self):
        f=pd.DataFrame({'date':['2021-01-04']*10,'stock_code':[str(i) for i in range(10)],'label_bin':[-1,2]+[0]*8,
            'p_loss_5pct':[.99,.8]+[.1]*8})
        m=binary_metrics(f,'p_loss_5pct',2,.5)
        self.assertEqual(m['Top10_selected_from_all_prediction_members'],1);self.assertEqual(m['Top10_selected_unknown'],1)
        self.assertIsNone(m['daily_Top10_precision']);self.assertEqual(m['unknown_alert_count'],1)
        self.assertEqual(m['realized_member_fraction_bounds'],[.1,.2]);self.assertEqual(m['recall'],1.)

    def test_hash_validation_rejects_modified_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'result.csv';p.write_text('original');hashes={'result.csv':digest(p)};check_hashes(root,hashes)
            p.write_text('modified')
            with self.assertRaises(ValueError):check_hashes(root,hashes)
            with self.assertRaises(ValueError):check_hashes(root,{})


if __name__=='__main__':unittest.main()
