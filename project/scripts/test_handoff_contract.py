"""Portable handoff entry and public aggregate guards; no private data required."""
import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'docs/交接/实验接手入口.md'


class HandoffContractTests(unittest.TestCase):
    def test_cross_agent_entrypoints_and_current_priority(self):
        agents = (ROOT / 'AGENTS.md').read_text()
        claude = (ROOT / 'CLAUDE.md').read_text()
        text = ENTRY.read_text()
        self.assertIn('docs/交接/实验接手入口.md', agents)
        self.assertIn('AGENTS.md', claude)
        for token in ('唯一当前接手入口', '个人学籍', '暂缓', '每轮实际', 'agent-handoff-current.json',
                      'git status --short', 'git rev-parse HEAD', '--validate-only', 'PYTHONPATH'):
            self.assertIn(token, text)
        self.assertIn('不是阻止现有候选实验准备', text)

    def test_public_delivery_recheck_has_only_closed_aggregate_fields(self):
        report = json.loads((ROOT / 'docs/数据核查/已交付资料复核-2026-12-08.json').read_text())
        expected = {'schema', 'source_archives_inspected', 'worksheets_inspected', 'top_level_archives_inspected',
                    'nested_original_archives_hash_matched', 'table_counts', 'worksheets_with_embedded_market_returns',
                    'worksheets_with_security_identity_fields', 'source_archives_unchanged', 'standalone_DRETM_location',
                    'ordinary_stock_master_location', 'embedded_market_information_already_delivered',
                    'partial_listing_date_facts_already_delivered', 'whole_historical_A_share_census_certified',
                    'personal_information_required_for_CPU_experiment_preparation',
                    'standalone_tables_required_before_existing_candidate_preparation', 'private_inventory_sha256',
                    'inventory_scope', 'not_a_full_record_or_market_scope_certification'}
        self.assertEqual(set(report), expected)
        self.assertEqual(set(report['table_counts']), {'standalone_DRETM', 'ordinary_stock_master', 'company_CINFO',
                                                      'STAR_stock_master', 'has_listing_date_field', 'has_establishment_date_field'})
        for name in ('source_archives_inspected', 'worksheets_inspected', 'top_level_archives_inspected',
                     'nested_original_archives_hash_matched', 'worksheets_with_embedded_market_returns',
                     'worksheets_with_security_identity_fields'):
            self.assertIs(type(report[name]), int); self.assertGreater(report[name], 0)
        for value in report['table_counts'].values():
            self.assertIs(type(value), int); self.assertGreaterEqual(value, 0)
        for name in ('whole_historical_A_share_census_certified', 'personal_information_required_for_CPU_experiment_preparation',
                     'standalone_tables_required_before_existing_candidate_preparation'):
            self.assertIs(report[name], False)
        self.assertIs(report['embedded_market_information_already_delivered'], True)
        self.assertRegex(report['private_inventory_sha256'], r'^[0-9a-f]{64}$')
        for key, status in [('standalone_DRETM', 'standalone_DRETM_location'),
                            ('ordinary_stock_master', 'ordinary_stock_master_location')]:
            expected_status = 'located' if report['table_counts'][key] else 'not_located_in_audited_files'
            self.assertEqual(report[status], expected_status)

    def test_handoff_binds_unchanged_protocol_and_retains_real_stage_boundaries(self):
        text = ENTRY.read_text()
        protocol = ROOT / 'project/config/experiment_protocol.json'
        self.assertIn(hashlib.sha256(protocol.read_bytes()).hexdigest(), text)
        for token in ('OBSERVED_UNVERIFIED', 'unavailable_no_frozen_model', '正式接受0', '人工Gold仍0',
                      '不伪造曲线', '240声明', '控制v1', '当前只用v2', '缺PYTHONPATH'):
            self.assertIn(token, text)

    def test_handoff_markdown_links_resolve_without_private_data(self):
        for path in (ENTRY, ROOT / 'AGENTS.md', ROOT / 'CLAUDE.md'):
            for href in re.findall(r'\]\(([^)]+)\)', path.read_text()):
                if '://' in href or href.startswith('#'): continue
                self.assertTrue((path.parent / href.split('#')[0]).exists(), (path.name, href))


if __name__ == '__main__': unittest.main()
