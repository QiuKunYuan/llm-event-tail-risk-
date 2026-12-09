"""Private versioned reuse folder for existing cleaned/candidate artifacts.

Creates explicit relative symlinks, not copies or a new cleaning computation.
Original products and numerical identities stay untouched. A symlink is NOT
filesystem write protection: consumers must read only, and migration needs targets.
Raw exports, old residual labels, synthetic results and unaccepted training claims
are never mixed into the current actual-loss data catalog.
"""
import argparse
import json
import os
from pathlib import Path

from frozen_event_cache_io import atomic_json, digest_json
from validation_io import new_private_directory, sha256

SCHEMA = 'cleaned-data-reuse-catalog-v1'


def registry(workspace):
    workspace = Path(workspace).resolve()
    private = workspace / '.thesis-validation'
    cpu = private / 'autonomous-cpu-prep-20261204'
    items = {
        '01_returns/primary_daily_returns.csv.gz': cpu / 'source-merge-v1/primary_daily_returns.csv.gz',
        '01_returns/source_merge_report.json': cpu / 'source-merge-v1/source_merge_report.json',
        '01_returns/quote_identity_manifest.json': cpu / 'source-merge-v1/quote_identity_manifest.json',
        '02_calendar/market_calendar.json': private / 'label-reference-20261124/market_calendar.json',
        '03_history/industry_history.csv.gz': private / 'recovered-history-20261126/industry_history.csv.gz',
        '03_history/status_history.csv.gz': private / 'recovered-history-20261126/status_history.csv.gz',
        '03_history/industry_daily.csv.gz': workspace / 'RESSET论文数据/processed/industry_daily.csv.gz',
        '04_targets/actual_loss_candidate_panel.csv.gz': cpu / 'candidate-pipeline-v1/panel-attempt-1/actual_loss_candidate_panel.csv.gz',
        '04_targets/panel_report.json': cpu / 'candidate-pipeline-v1/panel-attempt-1/panel_report.json',
        '04_targets/actual_loss_company_day_index.csv.gz': cpu / 'candidate-pipeline-v1/index-attempt-1/actual_loss_company_day_index.csv.gz',
        '04_targets/index_report.json': cpu / 'candidate-pipeline-v1/index-attempt-1/index_report.json',
        '04_targets/verification_report.json': cpu / 'candidate-pipeline-v1/verification-attempt-1/verification_report.json',
        '06_holdings/aggregate_graph_stats.json': cpu / 'holdings-graph-v1/aggregate_graph_stats.json',
        '07_validation_batches/real_quote': cpu / 'real-quote-batches-v1',
        '08_input_controls/candidate_controls': private / 'input-controls-20261208-v2',
    }
    for fold in ('2021', '2022', '2023', '2024-partial'):
        name = f'actual_loss_index_view_{fold}.csv.gz'
        items['04_targets/' + name] = cpu / 'candidate-pipeline-v1/index-attempt-1' / name
    for name in ('event_candidates.csv.gz', 'event_candidates.sqlite', 'frozen_producer_ready_inputs.jsonl.gz',
                 'lawsuit_native_asof_5_20_60.csv.gz', 'event_panel_report.json', 'frozen_event_cache.json'):
        items['05_events/' + name] = cpu / 'events-v1' / name
    for day in ('2021-06-30', '2021-12-31', '2022-06-30', '2022-12-30',
                '2023-06-30', '2023-12-29', '2024-06-28', '2024-07-24'):
        name = f'private_candidate_edges_{day}.jsonl.gz'
        items['06_holdings/' + name] = cpu / 'holdings-graph-v1' / name
    return dict(sorted(items.items()))


def fingerprint(path):
    path = Path(path)
    if path.is_file():
        return {'kind': 'file', 'bytes': path.stat().st_size, 'sha256': sha256(path)}
    if path.is_dir():
        files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
        if not files:
            raise ValueError('Empty artifact directory cannot become a data catalog entry')
        return {'kind': 'directory', 'bytes': sum(p.stat().st_size for p in path.rglob('*') if p.is_file()),
                'files': files, 'sha256': digest_json(files)}
    raise ValueError('Selected current artifact not located; do not replace it with old processed outputs')


def output_root(workspace, output):
    parent = Path(workspace).resolve() / '清洗数据'
    output = Path(output).resolve()
    if output == parent or parent not in output.parents:
        raise ValueError('Catalog must be a new version directory inside the private cleaned-data folder')
    return output


def verify(workspace, output):
    output = output_root(workspace, output)
    doc = json.loads((output / 'manifest.json').read_text())
    required = {'schema', 'scope', 'layout', 'read_only_usage', 'filesystem_write_protection',
                'new_cleaning_computation_performed', 'standalone_portable_copy', 'financial_training_allowed',
                'historical_universe_certified', 'real_Qwen_cache_generated', 'entries'}
    if set(doc) != required or doc['schema'] != SCHEMA or doc['scope'] != 'existing_actual_loss_candidate_products':
        raise ValueError('Unknown data catalog schema or scope')
    if doc['layout'] != 'relative_symlink_reuse_not_duplicate_data' or doc['read_only_usage'] is not True or any(
            doc[k] is not False for k in ('filesystem_write_protection', 'new_cleaning_computation_performed',
            'standalone_portable_copy', 'financial_training_allowed', 'historical_universe_certified', 'real_Qwen_cache_generated')):
        raise ValueError('Catalog cannot promote access protection, new cleaning or financial certification')
    expected = registry(workspace)
    if set(doc['entries']) != set(expected):
        raise ValueError('Catalog membership differs from current explicit registry')
    for name, source in expected.items():
        link = output / name
        record = doc['entries'][name]
        if not link.is_symlink() or link.resolve() != source.resolve() or record != {'source': str(source.resolve()), **fingerprint(source)}:
            raise ValueError('Broken/repointed link or changed source bytes')
    return doc


def build(workspace, output):
    output = output_root(workspace, output)
    sources = registry(workspace)
    before = {name: {'source': str(path.resolve()), **fingerprint(path)} for name, path in sources.items()}
    root = new_private_directory(output); root.chmod(0o700)
    atomic_json(root / 'checkpoint.json', {'schema': SCHEMA, 'complete': False, 'stage': 'linking_existing_products'})
    try:
        for name, source in sources.items():
            link = root / name; link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(source.resolve(), link.parent), target_is_directory=source.is_dir())
        doc = {'schema': SCHEMA, 'scope': 'existing_actual_loss_candidate_products',
               'layout': 'relative_symlink_reuse_not_duplicate_data', 'read_only_usage': True,
               'filesystem_write_protection': False, 'new_cleaning_computation_performed': False,
               'standalone_portable_copy': False, 'financial_training_allowed': False,
               'historical_universe_certified': False, 'real_Qwen_cache_generated': False, 'entries': before}
        atomic_json(root / 'manifest.json', doc)
        verify(workspace, root)
        atomic_json(root / 'checkpoint.json', {'schema': SCHEMA, 'complete': True, 'stage': 'verified_reuse_catalog',
                    'entries': len(before), 'manifest_sha256': sha256(root / 'manifest.json'), 'source_files_unchanged': True})
        return doc
    except Exception as exc:
        atomic_json(root / 'checkpoint.json', {'schema': SCHEMA, 'complete': False, 'stage': 'failed',
                    'error_type': type(exc).__name__})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    doc = verify(a.workspace, a.output_dir) if a.verify_only else build(a.workspace, a.output_dir)
    print(json.dumps({'schema': doc['schema'], 'entries': len(doc['entries']), 'layout': doc['layout'],
                      'source_hashes_verified': True, 'new_cleaning_computation_performed': False,
                      'financial_training_allowed': False}))


if __name__ == '__main__': main()
