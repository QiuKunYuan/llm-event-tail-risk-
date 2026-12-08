"""Read-only delivery inventory: archive members and ALL worksheet headers.

A missing standalone table is not missing market/identity information. Embedded
market returns, partial listing facts and a complete historical census are separate
states. This inventory does not certify scope, record completeness or valuation.
No raw rows, credentials or model artifacts are printed or written to public files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from resset_xlsx_audit import MAIN_NS, REL_NS, PKG_REL_NS, first_row, resolve_shared_strings
from validation_io import new_private_directory, sha256
from frozen_event_cache_io import atomic_json


def display_name(name):
    try:
        return name.encode('cp437').decode('utf-8')
    except (UnicodeError, LookupError):
        return name


def all_sheets(book):
    workbook = ET.fromstring(book.read('xl/workbook.xml'))
    relationships = ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
    targets = {r.attrib['Id']: r.attrib['Target'] for r in relationships.findall(f'{{{PKG_REL_NS}}}Relationship')
               if r.attrib.get('Type', '').endswith('/worksheet')}
    result = []
    for sheet in workbook.findall(f'{{{MAIN_NS}}}sheets/{{{MAIN_NS}}}sheet'):
        target = targets.get(sheet.attrib[f'{{{REL_NS}}}id'])
        if target is None:
            raise ValueError('Unresolved worksheet relationship')
        path = target.lstrip('/') if target.startswith('/') else str(PurePosixPath('xl') / target)
        result.append((sheet.attrib['name'], path))
    if not result:
        raise ValueError('Workbook has no worksheets')
    return result


def headers(book, path):
    cells = first_row(book, path)
    strings = resolve_shared_strings(book, {i for _, i in cells if i is not None})
    values = [strings[i] if i is not None else value for value, i in cells]
    if not values or len(values) != len(set(values)):
        raise ValueError('Missing or duplicate worksheet header')
    return values


def variables(values):
    result = set()
    for value in values:
        if isinstance(value, str):
            match = re.search(r'(?:^|_)([A-Za-z][A-Za-z0-9_]*)$', value)
            if match:
                result.add(match.group(1))
    return result


def classify(member, sheet, values):
    name = (member + ' ' + sheet).upper()
    fields = variables(values)
    standalone_market = 'DRETM' in name and 'STIB' not in name
    star_master = 'STIBLSTKINFO' in name
    ordinary_master = 'LSTKINFO' in name and not star_master
    company_info = 'CINFO' in name
    return {'standalone_DRETM': standalone_market,
            'ordinary_stock_master': ordinary_master,
            'company_CINFO': company_info,
            'STAR_stock_master': star_master,
            'has_listing_date_field': bool(fields & {'LstDt', 'ListDt', 'ListingDate'}),
            'has_establishment_date_field': bool(fields & {'EstDt', 'EstDate'}),
            'embedded_market_return_fields': sorted(f for f in fields if f.lower() in
                {'eqret', 'mvret', 'tmvret', 'eqcapret', 'mvcapret', 'tmvcapret',
                 'dreteq', 'dretmv', 'drettmv', 'dretmc', 'dareteq', 'darettmv', 'daretmc'} or
                any(token in f.lower() for token in ('eqret', 'mvret', 'capret'))),
            'market_flag_fields': sorted(fields & {'Exchflg', 'Mktflg', 'ExchFlg', 'MktFlg'}),
            'security_identity_fields': sorted(fields & {'CompanyCode', 'ComCd', 'StkCd', 'A_StkCd',
                                                       'Stkcd', 'R_SecuCode', 'ISIN', 'SecuCd'})}


def inspect_archive(path, output):
    worksheets = []; unexpected_members = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            suffix = Path(member.filename).suffix.lower()
            if suffix == '.xlsx':
                # Seekable temporary carrier only; original archive bytes never change.
                with tempfile.TemporaryFile(dir=output) as carrier:
                    with archive.open(member) as source:
                        shutil.copyfileobj(source, carrier)
                    carrier.seek(0)
                    with zipfile.ZipFile(carrier) as book:
                        for sheet, sheet_path in all_sheets(book):
                            values = headers(book, sheet_path)
                            worksheets.append({'member': display_name(member.filename), 'sheet': sheet,
                                               'sheet_path': sheet_path, 'headers': values,
                                               'classification': classify(member.filename, sheet, values)})
            elif suffix in {'.xls', '.csv', '.gz', '.zip'}:
                unexpected_members.append(display_name(member.filename))
    if unexpected_members:
        raise ValueError('Uninspected data members remain in a source archive')
    return {'path': str(path), 'sha256': sha256(path), 'worksheets': worksheets,
            'scope': 'all_worksheet_headers_not_full_row_audit'}


def top_level_inventory(workspace, source_reports):
    """Inspect every top-level ZIP central directory; bind duplicate nested originals."""
    known_hashes = {r['sha256'] for r in source_reports}
    inventory = []
    for path in sorted(workspace.glob('*.zip')):
        nested = []; xlsx = []; other_data = []
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                name = member.filename.lower()
                if name.endswith('.zip'):
                    with archive.open(member) as source:
                        digest = hashlib.file_digest(source, 'sha256').hexdigest()
                    nested.append({'member': display_name(member.filename), 'sha256': digest,
                                   'already_audited_source_bytes': digest in known_hashes})
                elif name.endswith('.xlsx'):
                    xlsx.append(display_name(member.filename))
                elif name.endswith(('.xls', '.csv', '.csv.gz')):
                    other_data.append(display_name(member.filename))
        inventory.append({'path': str(path), 'sha256': sha256(path), 'nested_archives': nested,
                          'xlsx_members': xlsx, 'other_data_members': other_data})
    return inventory


def source_archives(workspace):
    paths = set((workspace / 'RESSET论文数据').rglob('*.zip'))
    for path in (workspace / '.thesis-validation').rglob('*.zip'):
        if 'raw' in path.parts and path.name.startswith('RESSET'):
            paths.add(path)
    return sorted(p.resolve() for p in paths)


def run(workspace, output_dir):
    workspace = Path(workspace).resolve()
    output = new_private_directory(output_dir)
    reports = []; errors = []
    paths = source_archives(workspace)
    before = {str(p): sha256(p) for p in paths}
    atomic_json(output / 'checkpoint.json', {'complete': False, 'stage': 'started', 'sources': before})
    for path in paths:
        try:
            report = inspect_archive(path, output)
            if report['sha256'] != before[str(path)]:
                raise ValueError('Source archive changed during inspection')
            reports.append(report)
        except Exception as exc:
            errors.append({'path': str(path), 'error_type': type(exc).__name__, 'error': str(exc)})
    top = top_level_inventory(workspace, reports)
    unresolved = [r for r in top if r['xlsx_members'] or r['other_data_members'] or
                  any(not n['already_audited_source_bytes'] for n in r['nested_archives'])]
    if errors or unresolved:
        atomic_json(output / 'incomplete_inventory.json', {'reports': reports, 'top_level': top,
                                                         'errors': errors, 'unresolved': unresolved})
        raise ValueError('Inventory incomplete; do not infer missing deliveries')
    assert all(sha256(p) == h for p, h in before.items())
    worksheets = [sheet for r in reports for sheet in r['worksheets']]
    totals = {key: sum(bool(s['classification'][key]) for s in worksheets) for key in
              ('standalone_DRETM', 'ordinary_stock_master', 'company_CINFO', 'STAR_stock_master',
               'has_listing_date_field', 'has_establishment_date_field')}
    market = [s for s in worksheets if s['classification']['embedded_market_return_fields']]
    identity = [s for s in worksheets if s['classification']['security_identity_fields']]
    private = {'source_reports': reports, 'top_level_inventory': top, 'totals': totals,
               'sources_unchanged': True, 'all_source_worksheet_headers_inspected': True,
               'scope': 'located_workspace_archives_NOT_all_past_user_messages_or_complete_record_certification'}
    atomic_json(output / 'private_delivery_inventory.json', private)
    public = {'schema': 'delivery-recheck-20261208-v1', 'source_archives_inspected': len(reports),
              'worksheets_inspected': len(worksheets), 'top_level_archives_inspected': len(top),
              'nested_original_archives_hash_matched': sum(len(r['nested_archives']) for r in top),
              'table_counts': totals, 'worksheets_with_embedded_market_returns': len(market),
              'worksheets_with_security_identity_fields': len(identity), 'source_archives_unchanged': True,
              'standalone_DRETM_location': 'not_located_in_audited_files' if totals['standalone_DRETM'] == 0 else 'located',
              'ordinary_stock_master_location': 'not_located_in_audited_files' if totals['ordinary_stock_master'] == 0 else 'located',
              'embedded_market_information_already_delivered': bool(market),
              'partial_listing_date_facts_already_delivered': totals['has_listing_date_field'] > 0,
              'whole_historical_A_share_census_certified': False,
              'personal_information_required_for_CPU_experiment_preparation': False,
              'standalone_tables_required_before_existing_candidate_preparation': False,
              'private_inventory_sha256': sha256(output / 'private_delivery_inventory.json'),
              'inventory_scope': 'all_located_original_source_archives_and_all_their_worksheet_headers',
              'not_a_full_record_or_market_scope_certification': True}
    atomic_json(output / 'delivery_recheck_summary.json', public)
    atomic_json(output / 'checkpoint.json', {'complete': True, 'stage': 'completed_header_inventory',
                'summary_sha256': sha256(output / 'delivery_recheck_summary.json'), 'sources': before})
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.workspace, a.output_dir), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
