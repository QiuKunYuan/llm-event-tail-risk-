"""Point-in-time/source-local helpers for the private candidate validation CLI."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from frozen_event_cache_io import digest_json, text_hash
from input_transform_controls import SOURCE_FIELDS
from validate_input_controls import candidate_sectors, literal_spans, build_information_views, edge_rows

SESSIONS = ['2020-01-02', '2020-01-03', '2020-01-06', '2020-01-07']


class CandidateValidationTests(unittest.TestCase):
    def test_industry_candidate_uses_only_observable_effective_rows_and_no_future_cancel(self):
        headers = ['company_code', 'publication_date', 'effective_date', 'industry_code', 'classification_standard',
                   'cancel_date', 'if_performed']
        rows = [['C', '2020-01-02', '2020-01-02', 'A', '22.0', '2021-01-01', '2.0'],
                ['C', '2020-01-06', '2020-01-06', 'B', '22.0', '', '1.0'],
                ['D', '2020-01-02', '2020-01-07', 'A', '22.0', '', '1.0'],
                ['E', '2020-01-02', '', 'A', '22.0', '', '1.0']]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'industry.csv'
            with path.open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(headers); writer.writerows(rows)
            mapping = candidate_sectors(path, SESSIONS, '2020-01-06')
            self.assertEqual(set(mapping), {'C'}); self.assertEqual(mapping['C'][0], 'A')
            self.assertEqual(candidate_sectors(path, SESSIONS, '2020-01-07')['C'][0], 'B')
            rows[0][5] = '2022-01-01'; rows[0][6] = '1.0'
            with path.open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(headers); writer.writerows(rows)
            self.assertEqual(candidate_sectors(path, SESSIONS, '2020-01-06'), mapping)

    def test_ambiguous_latest_sector_stays_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'industry.csv'
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['company_code', 'publication_date', 'effective_date', 'industry_code', 'classification_standard'])
                for sector in ('A', 'B'): writer.writerow(['C', '2020-01-02', '2020-01-02', sector, '22.0'])
            self.assertEqual(candidate_sectors(path, SESSIONS, '2020-01-06'), {})

    def test_literal_span_inventory_does_not_read_latest_company_name_or_mask_financial_numbers(self):
        source = {'body': '旧公司，000001，净利润100万元，2020年。'}
        raw = {'最新公司全称_LComNm': '旧公司', 'A股股票代码_A_StkCd': '000001'}
        spans = literal_spans(source, raw, text_hash('source raw'))
        self.assertEqual([s['literal'] for s in spans], ['000001'])
        raw['最新公司全称_LComNm'] = '其他未来名字'
        self.assertEqual(literal_spans(source, raw, text_hash('source raw')), spans)
        raw['事件主体名称_SubNm'] = '旧公司'
        self.assertEqual([s['literal'] for s in literal_spans(source, raw, text_hash('source raw'))], ['旧公司', '000001'])

    def test_integer_holder_attributes_retain_non_natural_edges_not_a_vacuous_graph(self):
        import gzip
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sectors = root / 'sector.csv'
            sectors.write_text('company_code,publication_date,effective_date,industry_code,classification_standard\n')
            path = root / 'graph.jsonl.gz'
            base = {'holder_attribute': 2, 'asof': '2020-01-06', 'accepted': False, 'accepted_complete': False,
                    'raw_ComCd': 'C', 'source_sha256': text_hash('source'), 'source_row_position': 1,
                    'issuer_node': 'C', 'holder_node': 'H', 'share': .1,
                    'available_date': '2020-01-03', 'publication_date': '2020-01-02'}
            with gzip.open(path, 'wt') as f:
                f.write(json.dumps(base) + '\n'); f.write(json.dumps(base | {'holder_attribute': 1}) + '\n')
            rows = edge_rows(path, sectors, SESSIONS, '2020-01-06')
            self.assertEqual(len(rows), 1); self.assertEqual(rows[0]['holder'], 'H')
            self.assertIsNone(rows[0]['sector'])
            with gzip.open(path, 'wt') as f: f.write(json.dumps(base | {'holder_attribute': '2'}) + '\n')
            with self.assertRaises(ValueError): edge_rows(path, sectors, SESSIONS, '2020-01-06')

    def test_security_codes_inside_financial_numbers_or_ascii_words_not_replaced(self):
        source = {'body': '证券（000001），收益0.000001，金额10000001，标记A000001。'}
        raw = {'A股股票代码_A_StkCd': '000001'}
        spans = literal_spans(source, raw, text_hash('source'))
        self.assertEqual(len(spans), 1)
        self.assertEqual(source['body'][spans[0]['start'] - 1], '（')

    def test_native_control_keeps_only_already_observable_members_and_needs_no_body_or_json(self):
        con = sqlite3.connect(':memory:')
        con.execute('CREATE TABLE events (kind TEXT, stock_code TEXT, publication_date TEXT, available_date TEXT, content_sha256 TEXT)')
        for row in [('lawsuit', 'old', '2020-01-02', '2020-01-03', text_hash('old')),
                    ('lawsuit', 'future', '2020-01-06', '2020-01-07', text_hash('future')),
                    ('earnings', 'earnings_only', '2020-01-02', '2020-01-03', text_hash('earnings'))]:
            con.execute('INSERT INTO events VALUES (?,?,?,?,?)', row)
        with tempfile.TemporaryDirectory() as tmp:
            result = build_information_views(con, SESSIONS, Path(tmp), text_hash('ledger'), ['2020-01-06'])
            self.assertEqual(result[0]['candidate_rows'], 1)
            self.assertTrue(result[0]['native_survives_missing_body_and_json'])
            doc = json.loads((Path(tmp) / 'information_members_2020-01-06.json').read_text())
            self.assertEqual(doc['stock_codes'], ['old'])
            import numpy as np
            with np.load(Path(tmp) / 'information_2020-01-06_native_only.npz', allow_pickle=False) as arrays:
                self.assertEqual(arrays['values'].tolist(), [[1, 1, 1]])
                self.assertTrue(arrays['mask'].all())
        con.close()


if __name__ == '__main__': unittest.main()
