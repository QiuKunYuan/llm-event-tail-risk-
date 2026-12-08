"""Private candidate input-control validation, never financial training or certification.

Uses already completed CPU products: eight candidate holdings snapshots, recovered
industry changes, original event candidates and the unchanged market calendar.
No downloads, optimizers or model inference. Anonymous input rows and edge ledgers
stay outside Git. Only the explicitly constructed aggregate receipt may be public.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np

from build_event_version_panel import AsOfEventPanel, atomic_gzip
from build_fold_index import certified_calendar
from build_holdings_candidate_graph import ASOFS
from frozen_event_cache_io import atomic_json, digest_json, text_hash, unavailable_cache
from input_transform_controls import (CONTROL_NAMES, INFORMATION_MODES, SOURCE_FIELDS,
                                      anonymize_source, graph_invariants, information_view, ordinal, rewire_graph)
from point_in_time import available_session
from validation_io import csv_rows, fingerprints, new_private_directory, sha256, unchanged

SCHEMA = 'input-controls-cpu-validation-v1'
POLICY = {'version': 'source-local-literal-anonymization-v1',
          'source_fields': ['A股股票代码_A_StkCd', '事件主体名称_SubNm', '交易对象名称_ObjNm'],
          'forbidden_fields': ['最新公司全称_LComNm'],
          'replacement': 'fixed company/security placeholders',
          'routing_identity_in_prompt': False, 'regex_financial_number_removal': False,
          'security_code_inside_ascii_number_or_word': 'do_not_replace',
          'source_identity_is_historically_certified': False}


def candidate_sectors(path, sessions, asof):
    """Observable/effective recovered change rows only; no latest-name/quote backfill.

    The historical change table is not a complete initial industry master. Missing
    or ambiguous mappings stay unknown. Future cancellation and if_performed flags
    are NOT consulted; interval semantics remain uncertified.
    """
    candidates = defaultdict(list)
    for row in csv_rows(path):
        pub, effective = row['publication_date'], row['effective_date']
        if not pub or not effective or pub > asof or effective > asof:
            continue
        try:
            ordinal(pub); ordinal(effective)
            available = available_session(pub, sessions)
        except ValueError:
            continue
        if not available or available > asof or row['classification_standard'] != '22.0':
            continue
        if not row['company_code'] or not row['industry_code']:
            continue
        candidates[row['company_code']].append((effective, available, pub, row['industry_code']))
    result = {}
    for company, entries in candidates.items():
        latest = max((r[0], r[1]) for r in entries)
        versions = {r for r in entries if (r[0], r[1]) == latest}
        if len({r[3] for r in versions}) != 1:
            continue
        chosen = max(versions)
        result[company] = (chosen[3], ordinal(chosen[2]), ordinal(chosen[1]), ordinal(chosen[0]))
    return result


def edge_rows(path, sector_path, sessions, asof):
    mapping = candidate_sectors(sector_path, sessions, asof)
    positions = {day: i for i, day in enumerate(sessions)}
    result = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            raw = json.loads(line)
            if type(raw['holder_attribute']) is not int:
                raise ValueError('Candidate snapshot requires integer holder-attribute enums')
            if raw['holder_attribute'] not in {2, 3}:
                continue
            if raw['asof'] != asof or raw['accepted'] is not False or raw['accepted_complete'] is not False:
                raise ValueError('Original candidate graph scope changed')
            sector = mapping.get(raw['raw_ComCd'], (None, 0, 0, 0))
            result.append({'edge_id': digest_json({'source_sha256': raw['source_sha256'],
                           'source_row_position': raw['source_row_position'], 'asof': asof}),
                           'issuer': raw['issuer_node'], 'holder': raw['holder_node'], 'share': raw['share'],
                           'age_sessions': positions[asof] - positions[raw['available_date']],
                           'sector': sector[0], 'sector_source_ordinal': sector[1],
                           'sector_available_ordinal': sector[2], 'sector_effective_ordinal': sector[3],
                           'edge_source_ordinal': ordinal(raw['publication_date']),
                           'edge_available_ordinal': ordinal(raw['available_date']), 'accepted_complete': False})
    return result


def literal_spans(source, raw, evidence_hash):
    """Source-local codes and disclosed counterpart names; never latest company names."""
    candidates = []
    for field, kind in [('A股股票代码_A_StkCd', 'security'), ('事件主体名称_SubNm', 'company'),
                        ('交易对象名称_ObjNm', 'company')]:
        literal = raw.get(field, '')
        if not isinstance(literal, str) or len(literal.strip()) < 2:
            continue
        # Participant placeholders denote source-local names, not certified firms.
        start = source['body'].find(literal)
        while start >= 0:
            end = start + len(literal)
            left = source['body'][start - 1] if start else ''
            right = source['body'][end] if end < len(source['body']) else ''
            inside_word_or_number = kind == 'security' and (
                (left.isascii() and (left.isalnum() or left in '._') and bool(left)) or
                (right.isascii() and (right.isalnum() or right == '_') and bool(right)))
            if not inside_word_or_number:
                candidates.append({'start': start, 'end': end, 'kind': kind,
                                   'literal': literal, 'source_sha256': evidence_hash})
            start = source['body'].find(literal, end)
    # Prefer a longer literal when source fields overlap; the discarded candidates
    # are not substituted with regexes or future/current aliases.
    selected = []; end = 0
    for span in sorted(candidates, key=lambda s: (s['start'], -s['end'], s['kind'])):
        if span['start'] >= end:
            selected.append(span); end = span['end']
    return selected


def build_anonymous_inputs(con, ready_path, output, policy_sha):
    counts = Counter()
    with gzip.open(ready_path, 'rt', encoding='utf-8') as stream, \
            atomic_gzip(output / 'anonymous_producer_ready_inputs.jsonl.gz') as ready_stream, \
            atomic_gzip(output / 'anonymous_source_bindings.jsonl.gz') as binding_stream:
        for line in stream:
            row = json.loads(line); source = {key: row[key] for key in SOURCE_FIELDS}
            original = con.execute('SELECT stock_code,publication_date,available_date,body,body_sha256,raw_source_json,raw_content_sha256 FROM events WHERE event_id=?',
                                   (source['event_id'],)).fetchone()
            if original is None or any(source[key] != value for key, value in zip(
                    ('stock_code', 'publication_date', 'available_date', 'body', 'body_sha256'), original[:5])):
                raise ValueError('Ready input differs from original event ledger')
            raw = json.loads(original[5])
            spans = literal_spans(source, raw, original[6])
            ready, binding = anonymize_source(source, spans, policy_sha256=policy_sha)
            ready_stream.write(json.dumps(ready, ensure_ascii=False) + '\n')
            binding_stream.write(json.dumps(binding | {'spans': spans}, ensure_ascii=False) + '\n')
            counts['source_ready_rows'] += 1
            counts['rows_with_replacements'] += bool(spans)
            counts['literal_replacements'] += len(spans)
            counts['unchanged_body_rows'] += ready['body_sha256'] == source['body_sha256']
    # Independently read back each transformed row and bind it to the original source.
    readback = 0
    with gzip.open(output / 'anonymous_producer_ready_inputs.jsonl.gz', 'rt') as ready_stream, \
            gzip.open(output / 'anonymous_source_bindings.jsonl.gz', 'rt') as binding_stream:
        from itertools import zip_longest
        for left, right in zip_longest(ready_stream, binding_stream):
            if left is None or right is None:
                raise ValueError('Anonymous input/binding cardinality mismatch')
            row, binding = json.loads(left), json.loads(right)
            original = con.execute('SELECT stock_code,publication_date,available_date,body,body_sha256 FROM events WHERE event_id=?',
                                   (binding['original_event_id'],)).fetchone()
            source = dict(zip(('stock_code', 'publication_date', 'available_date', 'body', 'body_sha256'), original))
            source['event_id'] = binding['original_event_id']
            expected, expected_binding = anonymize_source(source, binding['spans'], policy_sha256=policy_sha)
            if row != expected or binding != expected_binding | {'spans': binding['spans']}:
                raise ValueError('Anonymous transformed input/source readback mismatch')
            readback += 1
    if readback != counts['source_ready_rows']:
        raise ValueError('Incomplete anonymous input readback')
    unavailable_cache(output / 'anonymous_frozen_event_cache.json')
    return {**dict(counts), 'source_readback_passed': True, 'latest_names_used': False,
            'anonymity_certified': False, 'real_anonymous_vectors_generated': False,
            'original_embeddings_reusable': False, 'routing_identity_in_prompt': False,
            'cache_status': 'unavailable_no_frozen_model'}


def build_information_views(con, sessions, output, source_sha, dates):
    query = AsOfEventPanel(con, sessions); report = []
    names = ['lawsuit_count_' + str(w) for w in (5, 20, 60)]
    for day in dates:
        cutoff = ordinal(day)
        stocks = [r[0] for r in con.execute("SELECT DISTINCT stock_code FROM events WHERE kind='lawsuit' AND stock_code!='' AND publication_date<=? AND available_date!='' AND available_date<=? ORDER BY stock_code", (day, day))]
        if not stocks:
            raise ValueError('No observable candidate members for native validation date')
        rows = [query.lawsuit_features(stock, day) for stock in stocks]
        values = np.array([[row[n] for n in names] for row in rows], dtype='float32')
        # Independent direct-source date-cut counts, not JSON or body masks.
        positions = {d: i for i, d in enumerate(sessions)}
        independent = defaultdict(set)
        lower = sessions[max(0, positions[day] - 59)]
        for stock, content, available in con.execute("SELECT stock_code,content_sha256,available_date FROM events WHERE kind='lawsuit' AND stock_code!='' AND publication_date<=? AND available_date>=? AND available_date<=?", (day, lower, day)):
            independent[stock].add((content, available))
        for i, stock in enumerate(stocks):
            expected = [sum(positions[day] - positions[a] < window for _, a in independent[stock]) for window in (5, 20, 60)]
            if values[i].tolist() != expected:
                raise ValueError('Native windows differ from independent source counts')
        def group(feature_names, data, mask):
            return {'feature_names': feature_names, 'values': data, 'mask': mask,
                    'source_ordinal': np.full(data.shape, cutoff, dtype='int64'),
                    'available_ordinal': np.full(data.shape, cutoff, dtype='int64'), 'source_sha256': source_sha}
        empty = np.empty((len(stocks), 0), dtype='float32')
        groups = {'body': group([], empty, np.empty(empty.shape, dtype=bool)),
                  'native': group(names, values, np.ones(values.shape, dtype=bool)),
                  'predicted': group([], empty, np.empty(empty.shape, dtype=bool))}
        for mode in INFORMATION_MODES:
            view = information_view(groups, count=len(stocks), asof=day, mode=mode)
            np.savez_compressed(output / f'information_{day}_{mode}.npz', values=view['values'], mask=view['mask'])
        atomic_json(output / f'information_members_{day}.json', {'date': day, 'stock_codes': stocks,
                    'source_sha256': source_sha, 'feature_names': names,
                    'scope': 'already_observable_lawsuit_companies_NOT_full_A_share_zero_event_population',
                    'derived_snapshot_source_and_available_ordinal': cutoff})
        report.append({'date': day, 'candidate_rows': len(stocks), 'native_features': 3, 'modes_checked': 6,
                       'independent_source_counts_passed': True, 'body_vectors_available': False,
                       'predicted_fields_available': False, 'native_survives_missing_body_and_json': True})
    return report


def run(root, sector_history, calendar, output_dir):
    root = Path(root).resolve(); sector_history = Path(sector_history).resolve(); calendar = Path(calendar).resolve()
    graph_paths = [root / f'holdings-graph-v1/private_candidate_edges_{day}.jsonl.gz' for day in ASOFS]
    database = root / 'events-v1/event_candidates.sqlite'
    ready_path = root / 'events-v1/frozen_producer_ready_inputs.jsonl.gz'
    code = [Path(__file__), Path(__file__).with_name('input_transform_controls.py'),
            Path(__file__).with_name('input_control_receipts.py'), Path(__file__).with_name('validation_io.py'),
            Path(__file__).with_name('point_in_time.py'), Path(__file__).with_name('build_fold_index.py'),
            Path(__file__).with_name('frozen_event_cache_io.py'), Path(__file__).with_name('build_event_version_panel.py')]
    before = fingerprints([calendar, sector_history, database, ready_path, *graph_paths, *code])
    sessions = certified_calendar(json.loads(calendar.read_text()))
    output = new_private_directory(output_dir); output.chmod(0o700)
    atomic_json(output / 'checkpoint.json', {'complete': False, 'stage': 'started', 'input_and_code_sha256': before})
    try:
        snapshots = []
        for day, path in zip(ASOFS, graph_paths):
            source = edge_rows(path, sector_history, sessions, day)
            rewired, ledger, report = rewire_graph(source, day, seed=42)
            if graph_invariants(source) != graph_invariants(rewired):
                raise AssertionError('Independent degree/sector readback failed')
            with atomic_gzip(output / f'rewired_{day}.jsonl.gz') as stream:
                for row, origin in zip(rewired, ledger):
                    stream.write(json.dumps(row | origin, ensure_ascii=False) + '\n')
            readback = []
            with gzip.open(output / f'rewired_{day}.jsonl.gz', 'rt') as stream:
                for line in stream:
                    row = json.loads(line); row.pop('holder_origin_edge_id'); readback.append(row)
            if readback != rewired or digest_json(readback) != report['output_sha256']:
                raise ValueError('Rewired artifact readback mismatch')
            atomic_json(output / f'graph_report_{day}.json', report)
            snapshots.append({key: report[key] for key in ('asof', 'edges', 'unknown_sector_blocked_edges',
                             'attempted_swaps', 'successful_swaps', 'final_changed_edge_slots', 'new_pairs')})
        con = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
        try:
            anonymous = build_anonymous_inputs(con, ready_path, output, digest_json(POLICY))
            information = build_information_views(con, sessions, output, before[str(database)], ('2021-01-04', '2024-07-24'))
        finally:
            con.close()
        unchanged(before)
        private_artifacts = {p.name: sha256(p) for p in output.iterdir() if p.is_file() and p.name != 'checkpoint.json'}
        atomic_json(output / 'private_artifact_hashes.json', private_artifacts)
        report = {'schema': SCHEMA, 'scope': 'CPU_candidate_input_controls_not_financial_results',
                  'implemented_controls': list(CONTROL_NAMES), 'candidate_validation_passed': True,
                  'graph': {'snapshots': snapshots, 'degree_and_holder_sector_invariants_passed': True,
                            'weighted_holder_strength_preserved': False, 'adequate_randomization_certified': False,
                            'historical_sector_mapping_certified': False, 'accepted_edges': 0},
                  'anonymous': anonymous, 'information': information,
                  'source_and_code_unchanged': True, 'source_sha256': sorted(set(before.values())),
                  'private_artifact_inventory_sha256': sha256(output / 'private_artifact_hashes.json'),
                  'real_Qwen_cache_generated': False, 'neural_native_adapter_implemented': False,
                  'full_multimodal_training_batches_ready': False, 'formal_optimization_launched': False,
                  'GPU_used': False, 'human_gold_count': 0,
                  'runtime_dependencies': ['accepted_graph_and_historical_sector_evidence',
                                           'real_separate_anonymous_Qwen_producer',
                                           'complete_real_information_matched_batches_and_training_adapter']}
        from input_control_receipts import validate_receipt
        validate_receipt(report)
        atomic_json(output / 'input_controls_receipt.json', report)
        atomic_json(output / 'checkpoint.json', {'complete': True, 'stage': 'completed_candidate_controls',
                    'receipt_sha256': sha256(output / 'input_controls_receipt.json'), 'input_and_code_sha256': before})
        return report
    except Exception as exc:
        atomic_json(output / 'checkpoint.json', {'complete': False, 'stage': 'failed',
                    'error_type': type(exc).__name__, 'input_and_code_sha256': before})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--completed-cpu-root', type=Path, required=True)
    p.add_argument('--sector-history', type=Path, required=True)
    p.add_argument('--calendar', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    result = run(a.completed_cpu_root, a.sector_history, a.calendar, a.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__': main()
