"""CPU input controls, not financial results or an authority to accept real graphs.

Rewiring preserves unweighted company/holder degrees and each holder's historical
sector composition. Shares and ages stay on company edge slots; weighted holder
strength, components and financial efficacy are NOT invariants. Unknown sectors
are blocked, not pooled. Text controls replace only supplied exact source spans;
routing identities never become prompt text. Anonymous bodies require a separate
producer/cache, not renamed original vectors. Native and predicted information
remain separate, masked, point-in-time columns; no human labels enter this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import math
import random

import numpy as np

from frozen_event_cache_io import digest_json, is_hash, text_hash, write_cache

CONTROL_NAMES = ('degree_sector_preserving_graph_rewire', 'anonymous_text_cache',
                 'native_vs_predicted_fields_information_controls')
EDGE_FIELDS = {'edge_id', 'issuer', 'holder', 'share', 'age_sessions', 'sector',
               'sector_source_ordinal', 'sector_available_ordinal', 'sector_effective_ordinal',
               'edge_source_ordinal', 'edge_available_ordinal', 'accepted_complete'}
SOURCE_FIELDS = {'event_id', 'stock_code', 'publication_date', 'available_date', 'body', 'body_sha256'}
SPAN_FIELDS = {'start', 'end', 'kind', 'literal', 'source_sha256'}
INFORMATION_MODES = ('body_only', 'native_only', 'predicted_only', 'body_native',
                     'body_predicted', 'body_native_predicted')


def ordinal(day):
    value = date.fromisoformat(day)
    if value.isoformat() != day:
        raise ValueError('Canonical ISO market cutoff required')
    return value.toordinal()


def validate_edges(rows, asof, scope):
    if scope not in {'synthetic_cpu_only', 'candidate_graph_not_accepted'}:
        raise ValueError('Rewire accepts synthetic or explicitly unaccepted candidate scope only')
    cutoff = ordinal(asof)
    ids, pairs, company_sectors = set(), set(), {}
    for row in rows:
        if (set(row) != EDGE_FIELDS or not is_hash(row['edge_id']) or
                any(type(row[k]) is not str or not row[k] for k in ('issuer', 'holder')) or
                row['accepted_complete'] is not False):
            raise ValueError('Exact unaccepted edge identity required; never promote certification')
        if row['edge_id'] in ids or (row['issuer'], row['holder']) in pairs:
            raise ValueError('Duplicate edge identity or company-holder pair')
        ids.add(row['edge_id']); pairs.add((row['issuer'], row['holder']))
        share = row['share']
        if type(share) not in (int, float) or not math.isfinite(share) or not 0 <= share <= 1:
            raise ValueError('Share must be a finite fraction, without percent rescaling')
        if type(row['age_sessions']) is not int or row['age_sessions'] < 0:
            raise ValueError('Nonnegative market-session age required')
        source, available = (row[k] for k in ('edge_source_ordinal', 'edge_available_ordinal'))
        if any(type(n) is not int for n in (source, available)) or not 0 < source <= available <= cutoff:
            raise ValueError('Future or missing edge source/availability')
        sector = row['sector']
        ds = tuple(row[k] for k in ('sector_source_ordinal', 'sector_available_ordinal', 'sector_effective_ordinal'))
        if any(type(n) is not int for n in ds):
            raise ValueError('Sector provenance must use integer ordinals')
        if sector is None:
            if ds != (0, 0, 0):
                raise ValueError('Unknown sector cannot carry guessed dates')
        elif type(sector) is not str or not sector or not 0 < ds[0] <= ds[1] <= cutoff or not 0 < ds[2] <= cutoff:
            raise ValueError('Sector must be effective and observable at this cutoff')
        evidence = (sector, ds)
        if row['issuer'] in company_sectors and company_sectors[row['issuer']] != evidence:
            raise ValueError('Conflicting historical sector mapping for one company')
        company_sectors[row['issuer']] = evidence
    return cutoff


def graph_invariants(rows):
    return (Counter(r['issuer'] for r in rows), Counter(r['holder'] for r in rows),
            Counter((r['holder'], r['sector']) for r in rows))


def rewire_graph(rows, asof, *, seed, attempts_per_edge=10, scope='candidate_graph_not_accepted'):
    """Same-sector bipartite double-edge swaps with explicit realized mixing counts."""
    rows = sorted((dict(r) for r in rows), key=lambda r: r['edge_id'])
    validate_edges(rows, asof, scope)
    if type(seed) is not int or type(attempts_per_edge) is not int or not 1 <= attempts_per_edge <= 100:
        raise ValueError('Integer seed and bounded attempt budget required')
    original = [dict(r) for r in rows]
    origins = [r['edge_id'] for r in rows]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row['sector'] is not None:
            groups[row['sector']].append(i)
    pairs = {(r['issuer'], r['holder']) for r in rows}
    rng = random.Random(seed)
    attempted = successful = 0
    for sector in sorted(groups):
        group = groups[sector]
        if len(group) < 2:
            continue
        for _ in range(attempts_per_edge * len(group)):
            attempted += 1
            i, j = rng.sample(group, 2)
            a, b = rows[i], rows[j]
            if a['issuer'] == b['issuer'] or a['holder'] == b['holder']:
                continue
            pa, pb = (a['issuer'], b['holder']), (b['issuer'], a['holder'])
            if pa in pairs or pb in pairs:
                continue
            pairs.remove((a['issuer'], a['holder'])); pairs.remove((b['issuer'], b['holder']))
            pairs.update((pa, pb))
            a['holder'], b['holder'] = b['holder'], a['holder']
            origins[i], origins[j] = origins[j], origins[i]
            successful += 1
    validate_edges(rows, asof, scope)
    if graph_invariants(original) != graph_invariants(rows):
        raise AssertionError('Rewire degree/sector invariants violated')
    for before, after in zip(original, rows):
        if any(before[k] != after[k] for k in EDGE_FIELDS - {'holder'}):
            raise AssertionError('Company slot share/age/source changed')
    changed = sum(a['holder'] != b['holder'] for a, b in zip(original, rows))
    original_pairs = {(r['issuer'], r['holder']) for r in original}
    report = {'control': CONTROL_NAMES[0], 'scope': scope, 'asof': asof, 'seed': seed,
              'edges': len(rows), 'unknown_sector_blocked_edges': sum(r['sector'] is None for r in rows),
              'attempted_swaps': attempted, 'successful_swaps': successful,
              'final_changed_edge_slots': changed, 'new_pairs': len(pairs - original_pairs),
              'company_degree_preserved': True, 'holder_degree_preserved': True,
              'holder_sector_composition_preserved': True, 'company_share_age_slots_preserved': True,
              'weighted_holder_strength_preserved': False, 'component_structure_preserved': False,
              'adequate_randomization_certified': False, 'accepted_edges': 0,
              'formal_training_allowed': False, 'financial_results': False,
              'input_sha256': digest_json(original), 'output_sha256': digest_json(rows)}
    ledger = [{'edge_id': row['edge_id'], 'holder_origin_edge_id': origin}
              for row, origin in zip(rows, origins)]
    return rows, ledger, report


def validate_source(source):
    if set(source) != SOURCE_FIELDS or not is_hash(source['event_id']) or not source['stock_code']:
        raise ValueError('Exact source-ready identity required, not quality/labels/confidence')
    if type(source['body']) is not str or not source['body'].strip() or text_hash(source['body']) != source['body_sha256']:
        raise ValueError('Nonempty original body with matching hash required')
    if ordinal(source['publication_date']) >= ordinal(source['available_date']):
        raise ValueError('Source availability must follow date-only publication')


def anonymize_source(source, spans, *, policy_sha256):
    """Replace supplied literal spans, not arbitrary numbers/dates or inferred entities.

    Company/security placeholders are fixed across events; no unique pseudonym leaks
    identity. Unmatched aliases/indirect clues can remain: this is an information
    control, never a claim that text is safe for public disclosure.
    """
    validate_source(source)
    if not is_hash(policy_sha256):
        raise ValueError('Frozen anonymization policy SHA256 required')
    if any(type(s) is not dict or set(s) != SPAN_FIELDS or
           type(s['start']) is not int or type(s['end']) is not int for s in spans):
        raise ValueError('Exact span schema and integer offsets required')
    ordered = sorted((dict(s) for s in spans), key=lambda s: (s['start'], s['end']))
    body = source['body']; cursor = 0; pieces = []
    for span in ordered:
        if (set(span) != SPAN_FIELDS or type(span['start']) is not int or type(span['end']) is not int or
                span['kind'] not in {'company', 'security'} or not is_hash(span['source_sha256']) or
                not 0 <= span['start'] < span['end'] <= len(body) or span['start'] < cursor or
                span['literal'] != body[span['start']:span['end']]):
            raise ValueError('Exact nonoverlapping source-backed character spans required')
        pieces.extend((body[cursor:span['start']], '[公司]' if span['kind'] == 'company' else '[证券]'))
        cursor = span['end']
    pieces.append(body[cursor:]); transformed = ''.join(pieces)
    control = {'control': CONTROL_NAMES[1], 'policy_sha256': policy_sha256,
               'original_event_id': source['event_id'], 'original_body_sha256': source['body_sha256'],
               'spans_sha256': digest_json(ordered), 'transformed_body_sha256': text_hash(transformed),
               'replacements': len(ordered), 'source_evidence_sha256': sorted({s['source_sha256'] for s in ordered}),
               'source_mapping_certified': False, 'public_text_release_allowed': False,
               'original_embeddings_reusable': False, 'routing_identity_is_prompt_input': False,
               'real_anonymous_vectors_generated': False}
    control_id = digest_json(control)
    ready = source | {'event_id': digest_json({'source_event_id': source['event_id'], 'control_id': control_id}),
                      'body': transformed, 'body_sha256': text_hash(transformed)}
    binding = {'control_id': control_id, **control, 'transformed_event_id': ready['event_id']}
    return ready, binding


def write_anonymous_cache(directory, identity, sources, spans_by_id, items, *, policy_sha256,
                          scope='supplied_frozen_states_not_certified'):
    """Bind new producer declarations to independently recomputed anonymous bodies."""
    sources = list(sources)
    if len({s['event_id'] for s in sources}) != len(sources) or set(spans_by_id) != {s['event_id'] for s in sources}:
        raise ValueError('One exact span inventory per unique original source event required')
    expected = {}; bindings = []
    for source in sources:
        ready, binding = anonymize_source(source, spans_by_id[source['event_id']], policy_sha256=policy_sha256)
        expected[ready['event_id']] = ready; bindings.append(binding)
    if len(items) != len(expected) or len({item['event_id'] for item in items}) != len(expected):
        raise ValueError('Anonymous producer membership differs from transformed sources')
    for item in items:
        ready = expected.get(item['event_id'])
        if ready is None or any(item[k] != ready[k] for k in SOURCE_FIELDS):
            raise ValueError('Original/relabelled body or routing dates cannot enter anonymous cache')
    result = write_cache(directory, identity, items, scope=scope)
    from frozen_event_cache_io import atomic_json
    from pathlib import Path
    atomic_json(Path(directory) / 'anonymous_source_bindings.json',
                {'policy_sha256': policy_sha256, 'bindings': bindings,
                 'original_embeddings_reusable': False, 'producer_inference_certified': False,
                 'real_anonymous_vectors_generated': False})
    return result


GROUP_FIELDS = {'values', 'mask', 'source_ordinal', 'available_ordinal', 'feature_names', 'source_sha256'}


def validate_information_group(group, count, cutoff, name):
    if set(group) != GROUP_FIELDS or not is_hash(group['source_sha256']):
        raise ValueError('Exact feature-only group with source artifact hash required')
    values, mask, source, available = (group[k] for k in ('values', 'mask', 'source_ordinal', 'available_ordinal'))
    names = group['feature_names']
    if (type(names) is not list or any(type(n) is not str or not n for n in names) or len(set(names)) != len(names) or
            any(token in n.lower() for n in names for token in ('gold', 'label', 'future', 'outcome', 'confidence', 'semantic_quality'))):
        raise ValueError('Feature names cannot contain targets, human gold or self-confidence')
    if (values.shape != (count, len(names)) or values.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            mask.shape != values.shape or mask.dtype != np.dtype('bool') or
            source.shape != values.shape or available.shape != values.shape or
            source.dtype != np.dtype('int64') or available.dtype != np.dtype('int64')):
        raise ValueError('Feature/mask/date shape or dtype mismatch')
    if (not np.isfinite(values[mask]).all() or
            ((source[mask] <= 0) | (source[mask] > available[mask]) | (available[mask] > cutoff)).any()):
        raise ValueError('Nonfinite observed information or future feature provenance')


def information_view(groups, *, count, asof, mode):
    """Fixed-union tabular comparison input, NOT a falsely valid neural JSON field.

    Price inputs, prediction membership, outcomes, fitting and sampling are supplied
    separately by the future assembler and must be matched across these six views.
    Native availability is independent of predicted JSON and body success. Missing
    values stay masked. No all-period normalization or human-gold quality is fitted.
    """
    if type(count) is not int or count < 1 or set(groups) != {'body', 'native', 'predicted'} or mode not in INFORMATION_MODES:
        raise ValueError('Exact three groups and declared information control mode required')
    cutoff = ordinal(asof)
    enabled = {'body_only': {'body'}, 'native_only': {'native'}, 'predicted_only': {'predicted'},
               'body_native': {'body', 'native'}, 'body_predicted': {'body', 'predicted'},
               'body_native_predicted': {'body', 'native', 'predicted'}}[mode]
    columns = []; masks = []; names = []; provenance = {}
    for name in ('body', 'native', 'predicted'):
        group = groups[name]
        validate_information_group(group, count, cutoff, name)
        active = group['mask'].copy() if name in enabled else np.zeros_like(group['mask'])
        columns.append(np.where(active, group['values'], 0).astype('float32'))
        masks.append(active)
        names.extend(name + ':' + feature for feature in group['feature_names'])
        provenance[name] = group['source_sha256']
    return {'values': np.concatenate(columns, axis=1), 'mask': np.concatenate(masks, axis=1),
            'feature_names': names, 'group_source_sha256': provenance, 'mode': mode, 'asof': asof,
            'scope': 'information_control_tabular_input_not_financial_results',
            'native_depends_on_json_or_body': False, 'neural_native_adapter_implemented': False,
            'training_statistics_fitted': False, 'formal_training_allowed': False}
