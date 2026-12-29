"""Synthetic probability/matrix tests; no real data or model training."""
import copy
import json
import unittest
import numpy as np
import pandas as pd
from evaluation_contract_v2 import MatrixSpec,validate_reports,validate_bootstrap_part,validate_groups,feature_contract
from evaluate_stage12_results_v2 import metrics,validated_frame
from evaluate_stage12_results import metrics as old_metrics


class EvaluationV2Tests(unittest.TestCase):
    def frame(self,labels=(0,2)):
        p=np.array([[.6,.3,.08,.02],[.1,.2,.6,.1]]);f=pd.DataFrame(p,columns=[f'prob_bin_{i}' for i in range(4)]);f['date']='2021-01-04';f['stock_code']=['SYNTH_A','SYNTH_B'];f['label_bin']=labels;return validated_frame(f)
    def test_known_metrics_preserved(self):
        f=self.frame();old=old_metrics(f,.2);new=metrics(f,.2)
        for name in new['risks']:new['risks'][name].pop('ROC_AUC')
        self.assertEqual(old,new)
    def test_all_unknown_is_not_a_negative_class(self):
        f=self.frame((-1,-1));d=metrics(f,.2);r=d['risks']['p_loss_5pct'];self.assertIsNone(d['four_bin_NLL']);self.assertIsNone(r['AP']);self.assertIsNone(r['known_prevalence']);self.assertEqual(r['unknown_outcomes'],2);self.assertEqual(r['realized_member_fraction_bounds'],[0.,1.]);self.assertEqual(r['unknown_alert_count'],1);json.dumps(d,allow_nan=False)
    def test_empty_scope_is_defined_as_missing_metrics(self):
        d=metrics(self.frame().iloc[:0]);self.assertIsNone(d['risks']['p_loss_5pct']['expected_member_fraction']);self.assertIsNone(d['risks']['p_loss_5pct']['realized_member_fraction_bounds']);json.dumps(d,allow_nan=False)
    def test_probability_and_member_schema(self):
        f=self.frame();f.loc[0,'prob_bin_0']=.9
        with self.assertRaises(ValueError):metrics(f)
        f=self.frame();f['p_loss_5pct']=.99
        with self.assertRaises(ValueError):metrics(f)
        f=self.frame();f.loc[1,'stock_code']='SYNTH_A'
        with self.assertRaises(ValueError):metrics(f)
    def spec(self):return MatrixSpec(('f1','f2'),('price','relation'),(1,2),('tree','old_tree'),7,5)
    def reports(self):return [{'fold':f,'model':m,'seed':s,'complete':True,'test_used_to_select':False,'GPU_used':False,'Qwen_used':False,'formal_graph_accepted':False} for f,m,s in sorted(self.spec().expected())]
    def test_matrix_counts_are_derived(self):
        self.assertEqual(validate_reports(self.reports(),self.spec()),{'reports':12,'neural_runs':8,'baseline_reports':4})
    def test_missing_duplicate_extra_and_scope_refused(self):
        reports=self.reports()
        for bad in (reports[:-1],reports+[reports[0]],reports+[{**reports[0],'seed':99}]):
            with self.assertRaises(ValueError):validate_reports(bad,self.spec())
        bad=copy.deepcopy(reports);bad[0]['GPU_used']=True
        with self.assertRaises(ValueError):validate_reports(bad,self.spec())
    def part(self):
        identity={'fixture':2};s=self.spec();a={f'{m}:{seed}':np.linspace(.1,.9,5) for m,seed in s.models()};p={'complete':True,'key':{'identity':identity,'fold':'f1','scope':'all500','block':20,'repeats':5},'models':{key:key+'.npy' for key in a}};return p,a,identity
    def test_ci_axes_identity_models_and_replicates(self):
        p,a,i=self.part();self.assertEqual(validate_bootstrap_part(p,a,self.spec(),i,'f1','all500',20),6)
        for change in ({'fold':'f2'},{'scope':'additional400'},{'block':5},{'identity':{}},{'repeats':4}):
            bad=copy.deepcopy(p);bad['key'].update(change)
            with self.assertRaises(ValueError):validate_bootstrap_part(bad,a,self.spec(),i,'f1','all500',20)
        bad={**a};bad.pop(next(iter(bad)))
        with self.assertRaises(ValueError):validate_bootstrap_part(p,bad,self.spec(),i,'f1','all500',20)
        bad={**a};bad[next(iter(bad))]=np.ones(4)
        with self.assertRaises(ValueError):validate_bootstrap_part(p,bad,self.spec(),i,'f1','all500',20)
    def test_group_matrix_and_common_epoch_history(self):
        groups=[{'fold':f,'model':m,'complete':True,'seeds':[1,2],'selected_epoch':1,'epochs_completed':1,'seed_history':{'1':[{}],'2':[{}]}} for f in self.spec().folds for m in self.spec().neural]
        self.assertEqual(validate_groups(groups,self.spec()),4)
        with self.assertRaises(ValueError):validate_groups(groups[:-1],self.spec())
        with self.assertRaises(ValueError):validate_groups(groups+[groups[0]],self.spec())
        bad=copy.deepcopy(groups);bad[0]['selected_epoch']=0
        with self.assertRaises(ValueError):validate_groups(bad,self.spec())
        bad=copy.deepcopy(groups);bad[0]['seed_history']['1']=[]
        with self.assertRaises(ValueError):validate_groups(bad,self.spec())
    def test_feature_names_match_actual_layout(self):
        f=feature_contract();self.assertEqual(len(f),311);self.assertEqual(f[70]['name'],'stock_mean_1');self.assertEqual(f[221]['name'],'log_volume_relative_z_5');self.assertEqual(f[307]['name'],'stock_tail_observed_wealth_drawdown_60')


if __name__=='__main__':unittest.main()
