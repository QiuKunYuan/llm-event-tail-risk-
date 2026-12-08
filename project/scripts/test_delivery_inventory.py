"""Synthetic archive/header fixtures, never real vendor data or acquisition claims."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

import audit_delivery_inventory as a
from validation_io import sha256


def workbook(sheets):
    buffer = io.BytesIO()
    root = ET.Element(f'{{{a.MAIN_NS}}}workbook')
    group = ET.SubElement(root, f'{{{a.MAIN_NS}}}sheets')
    rels = ET.Element(f'{{{a.PKG_REL_NS}}}Relationships')
    with zipfile.ZipFile(buffer, 'w') as book:
        for i, (name, values) in enumerate(sheets, 1):
            ET.SubElement(group, f'{{{a.MAIN_NS}}}sheet', {'name': name, 'sheetId': str(i),
                f'{{{a.REL_NS}}}id': f'rId{i}', 'state': 'hidden' if i == 2 else 'visible'})
            ET.SubElement(rels, f'{{{a.PKG_REL_NS}}}Relationship', {'Id': f'rId{i}',
                'Type': a.REL_NS + '/worksheet', 'Target': f'worksheets/sheet{i}.xml'})
            sheet = ET.Element(f'{{{a.MAIN_NS}}}worksheet')
            data = ET.SubElement(sheet, f'{{{a.MAIN_NS}}}sheetData')
            row = ET.SubElement(data, f'{{{a.MAIN_NS}}}row', {'r': '1'})
            for value in values:
                cell = ET.SubElement(row, f'{{{a.MAIN_NS}}}c', {'t': 'inlineStr'})
                string = ET.SubElement(cell, f'{{{a.MAIN_NS}}}is')
                ET.SubElement(string, f'{{{a.MAIN_NS}}}t').text = value
            book.writestr(f'xl/worksheets/sheet{i}.xml', ET.tostring(sheet))
        book.writestr('xl/workbook.xml', ET.tostring(root))
        book.writestr('xl/_rels/workbook.xml.rels', ET.tostring(rels))
    return buffer.getvalue()


class DeliveryInventoryTests(unittest.TestCase):
    def test_original_variable_suffixes_preserve_underscore_names(self):
        self.assertEqual(a.variables(['A股股票代码_A_StkCd', '证券代码_R_SecuCode', '日期_Date', 'ISIN']),
                         {'A_StkCd', 'R_SecuCode', 'Date', 'ISIN'})

    def test_embedded_market_fields_not_a_standalone_DRETM_delivery(self):
        result = a.classify('RESSET_DRET_1.xlsx', 'DRET', ['股票代码_StkCd', '等权收益_EqRet', '流通收益_MvRet'])
        self.assertFalse(result['standalone_DRETM'])
        self.assertEqual(result['embedded_market_return_fields'], ['EqRet', 'MvRet'])

    def test_all_six_actual_market_return_aliases_preserved(self):
        fields = ['Dreteq', 'Drettmv', 'Dretmc', 'Dareteq', 'Darettmv', 'Daretmc']
        result = a.classify('DRESSTK.xlsx', 'DRESSTK', fields)
        self.assertEqual(result['embedded_market_return_fields'], sorted(fields))

    def test_partial_delist_listing_facts_not_full_master_or_establishment_date(self):
        result = a.classify('RESSET_DELINFO.xlsx', 'DELINFO', ['股票上市日_LstDt', '股票代码_StkCd'])
        self.assertTrue(result['has_listing_date_field']); self.assertFalse(result['ordinary_stock_master'])
        company = a.classify('CINFO.xlsx', 'CINFO', ['公司成立日_EstDt'])
        self.assertTrue(company['company_CINFO']); self.assertFalse(company['has_listing_date_field'])

    def test_STAR_master_is_not_ordinary_master(self):
        result = a.classify('STIBLSTKINFO.xlsx', 'STIBLSTKINFO', ['上市日_LstDt'])
        self.assertTrue(result['STAR_stock_master']); self.assertFalse(result['ordinary_stock_master'])

    def test_all_sheets_including_hidden_second_table_are_inspected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path = root / 'source.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('generic.xlsx', workbook([('DRET', ['StkCd', 'EqRet']), ('DRETM', ['Date', 'Exchflg', 'Mktflg'])]))
            result = a.inspect_archive(path, root)
            self.assertEqual(len(result['worksheets']), 2)
            self.assertTrue(result['worksheets'][1]['classification']['standalone_DRETM'])

    def test_duplicate_headers_and_uninspected_data_members_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, members in [('duplicate', {'bad.xlsx': workbook([('DRET', ['Date', 'Date'])])}),
                                  ('csv', {'not_inspected.csv': b'Date,value\n'})]:
                path = root / (name + '.zip')
                with zipfile.ZipFile(path, 'w') as archive:
                    for member, data in members.items(): archive.writestr(member, data)
                with self.subTest(name=name), self.assertRaises(ValueError): a.inspect_archive(path, root)

    def test_nested_original_hash_match_and_raw_archives_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sources = root / 'RESSET论文数据'; sources.mkdir()
            path = sources / 'RESSET-source.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('DRET.xlsx', workbook([('DRET', ['Date', 'StkCd', 'EqRet'])]))
            before = sha256(path)
            with zipfile.ZipFile(root / 'original-bundle.zip', 'w') as archive:
                archive.write(path, 'source.zip')
            report = a.run(root, root / 'inventory')
            self.assertTrue(report['embedded_market_information_already_delivered'])
            self.assertEqual(report['standalone_DRETM_location'], 'not_located_in_audited_files')
            self.assertFalse(report['standalone_tables_required_before_existing_candidate_preparation'])
            self.assertEqual(sha256(path), before)
            self.assertTrue(json.loads((root / 'inventory/checkpoint.json').read_text())['complete'])

    def test_unknown_nested_delivery_blocks_absence_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / 'new-delivery.zip', 'w') as archive:
                archive.writestr('not-yet-unpacked.zip', b'new unknown bytes')
            with self.assertRaises(ValueError): a.run(root, root / 'inventory')
            self.assertTrue((root / 'inventory/incomplete_inventory.json').exists())
            self.assertFalse((root / 'inventory/delivery_recheck_summary.json').exists())


if __name__ == '__main__': unittest.main()
