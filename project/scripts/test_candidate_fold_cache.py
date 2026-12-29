"""Training-only transforms and historical mapping tests, not financial evidence."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np

from build_candidate_fold_cache import covered_history, fit_scale, normalized, load_sector_history, finite, source_paths


class FoldCacheHelpers(unittest.TestCase):
    def test_history_coverage_runs_backwards_not_into_future(self):
        np.testing.assert_array_equal(covered_history([0,0,1,0,0],3),[1,1,1,0,0])
        np.testing.assert_array_equal(covered_history([1,0,0],60),[1,0,0])

    def test_training_only_unique_observations_ignore_future_and_missing(self):
        values=np.array([[[1.],[3.],[999.],[np.nan]]],dtype='float32')
        mask=np.array([[[1],[1],[1],[0]]],bool)
        result=fit_scale(values,mask,np.array([[1,1,0,1]],bool))
        self.assertEqual(result['median'],[2.]);self.assertEqual(result['scale'],[1.])
        self.assertEqual(result['observed_training_input_counts'],[2])
        np.testing.assert_array_equal(normalized(values,mask,result)[0,3],[0.])

    def test_empty_or_constant_feature_has_finite_neutral_scale(self):
        values=np.ones((1,3,2),'float32'); mask=np.ones(values.shape,bool);mask[:,:,1]=False
        result=fit_scale(values,mask,np.ones((1,3),bool))
        self.assertEqual(result['scale'],[1.,1.]);self.assertEqual(result['observed_training_input_counts'],[3,0])
        self.assertTrue(np.isfinite(normalized(values,mask,result)).all())

    def test_publication_next_market_day_and_effective_date_control_mapping(self):
        sessions=['2020-01-02','2020-01-03','2020-01-06','2020-01-07']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'history.csv'
            fields=['stock_code','publication_date','effective_date','classification_standard','industry_sector','cancel_date']
            with path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                writer.writerow(dict(zip(fields,['synthetic','2020-01-03','2020-01-02','22.0','C','2022-01-01'])))
            mapping,source,available,effective=load_sector_history(path,{'synthetic':0},sessions,{'C':1})
            self.assertEqual(mapping.tolist(),[[0,0,1,1]])
            self.assertTrue((source[0,2:]<=available[0,2:]).all())
            self.assertEqual(effective[0,0],0)

    def test_nonfinite_blank_and_unrepresentable_values_are_not_observed(self):
        for value in ('',None,'nan','inf','not numeric'):
            self.assertIsNone(finite(value))
        self.assertEqual(finite('0'),0.)

    def test_explicit_frozen_fold_paths_do_not_reuse_2021_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(source_paths(tmp)['view'].name,'actual_loss_index_view_2021.csv.gz')
            for fold in ('2022','2023','2024-partial'):
                self.assertEqual(source_paths(tmp,fold)['view'].name,f'actual_loss_index_view_{fold}.csv.gz')
            with self.assertRaises(ValueError):source_paths(tmp,'../other')


if __name__=='__main__':unittest.main()
