"""Synthetic gate/probability tests for the bounded real-candidate pilot entry."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from build_candidate_fold_cache import DTYPE
from run_candidate_cpu_baselines import check_protocol, ap5, prediction_frame

ROOT=Path(__file__).resolve().parents[2]


class CandidatePilotTests(unittest.TestCase):
    def setUp(self):self.cfg=json.loads((ROOT/'project/config/candidate_cpu_pilot.json').read_text())

    def test_explicit_opt_in_is_required_and_formal_flags_stay_false(self):
        check_protocol(self.cfg,True)
        with self.assertRaises(ValueError):check_protocol(self.cfg,False)
        for key in ('formal_financial_training_allowed','GPU_allowed','graph_or_human_or_Qwen_certification_granted'):
            cfg=copy.deepcopy(self.cfg);cfg[key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):check_protocol(cfg,True)

    def test_scope_fold_seed_cohort_and_cpu_budget_cannot_expand_silently(self):
        for key,value in [('version','formal'),('fold','2022'),('seed',7),('CPU_threads',32),('history_sessions',252)]:
            cfg=copy.deepcopy(self.cfg);cfg[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):check_protocol(cfg,True)
        cfg=copy.deepcopy(self.cfg);cfg['pilot_cohort']['stocks']=5000
        with self.assertRaises(ValueError):check_protocol(cfg,True)

    def test_model_budget_or_unknown_settings_are_rejected(self):
        for name,key,value in [('logit','max_iter',100000),('lightgbm','n_estimators',100000),('price_gru','epochs',100),('price_gru','lr',2)]:
            cfg=copy.deepcopy(self.cfg);cfg['models'][name][0][key]=value
            with self.subTest(name=name,key=key),self.assertRaises(ValueError):check_protocol(cfg,True)
        cfg=copy.deepcopy(self.cfg);cfg['models']['logit'][0]['future_features']=True
        with self.assertRaises(ValueError):check_protocol(cfg,True)

    def test_selection_ap_excludes_unknown_but_does_not_label_it_safe(self):
        p=np.array([[.7,.2,.08,.02],[.1,.1,.5,.3],[.001,.001,.001,.997]])
        self.assertEqual(ap5(p,[0,2,-1]),1.)
        self.assertEqual(ap5(p[:2],[0,2]),1.)
        with self.assertRaises(ValueError):ap5(p,[-1,-1,-1])

    def test_all_unknown_prediction_members_and_source_rows_are_preserved(self):
        members=np.array([(0,0,2,3,7,737800,737800),(1,0,-1,3,8,737800,0)],dtype=DTYPE)
        dataset=SimpleNamespace(members=members,days=np.array(['2021-01-04']),codes=np.array(['synthetic-a','synthetic-b']))
        p=np.array([[.1,.2,.4,.3],[.4,.3,.2,.1]])
        frame=prediction_frame(dataset,np.array([0,1]),p)
        self.assertEqual(len(frame),2);self.assertEqual(frame['label_loss_5pct'].tolist(),[1,-1])
        self.assertEqual(frame['source_view_row'].tolist(),[7,8])
        self.assertTrue((frame.p_loss_10pct<=frame.p_loss_5pct).all())
        self.assertTrue((frame.p_loss_5pct<=frame.p_loss).all())


if __name__=='__main__':unittest.main()
