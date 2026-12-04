"""Validate aggregate-only plot inputs, not financial graph conclusions."""
from copy import deepcopy
import unittest
from render_candidate_graph_diagnostics import checked_data,tex


class GraphPlotInputTests(unittest.TestCase):
    def setUp(self):
        self.data={'scope':'unaccepted_candidate_holdings_graph','candidate_only':True,
                   'source_report_sha256':'a'*64,'snapshots':[
                       {'date':'2021-06-30','candidate_companies':100,'shared_companies':80,'candidate_edges':300},
                       {'date':'2022-06-30','candidate_companies':120,'shared_companies':95,'candidate_edges':360}]}

    def test_data_and_numeric_source_table(self):
        self.assertEqual(checked_data(self.data),self.data)
        source=tex(self.data)
        self.assertIn('2022-06-30&120&95&360',source)
        self.assertNotIn('write18',source)
        self.assertIn('未认证',source)

    def test_private_ids_unknown_fields_refused(self):
        d=deepcopy(self.data);d['snapshots'][0]['stock_code']='SYNTHETIC'
        with self.assertRaises(ValueError):checked_data(d)
        d=deepcopy(self.data);d['raw_nodes']=[]
        with self.assertRaises(ValueError):checked_data(d)

    def test_not_financial_or_accepted_claim(self):
        d=deepcopy(self.data);d['candidate_only']=False
        with self.assertRaises(ValueError):checked_data(d)

    def test_no_negative_injected_or_shared_over_population(self):
        for value in [-1,'\\input{secret}',True]:
            d=deepcopy(self.data);d['snapshots'][0]['candidate_edges']=value
            with self.assertRaises(ValueError):checked_data(d)
        d=deepcopy(self.data);d['snapshots'][0]['shared_companies']=101
        with self.assertRaises(ValueError):checked_data(d)

    def test_unique_ordered_dates_required(self):
        d=deepcopy(self.data);d['snapshots'].reverse()
        with self.assertRaises(ValueError):checked_data(d)


if __name__=='__main__':unittest.main()
