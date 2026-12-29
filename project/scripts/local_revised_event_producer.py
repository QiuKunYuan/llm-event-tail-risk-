"""Source-only preflight for revised original events; inference requires a separate flag.

Revised original bodies do not reuse old anonymous spans or vectors. The source join
ledger binds each body and conservative availability to its original event identity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from build_fold_index import certified_calendar
from event_producer_sources import feature_window, json_lines, validate_policy, with_source_quality
from frozen_event_cache_io import atomic_json, digest_json
from input_transform_controls import SOURCE_FIELDS, validate_source
from local_event_producer import LocalQwenEngine, execute_shards
from point_in_time import available_session
from validation_io import fingerprints, new_private_directory, unchanged


def revised_pairs(queue, join_ledger, sessions):
    bindings = {}
    for row in json_lines(join_ledger):
        if row.get('status') != 'exact_raw_source_join':
            continue
        key = row['event_id']
        if row['body_changed']:
            key = digest_json({'original_event_id': key, 'source_revision': 'source_corrected_input_queue_v1',
                               'body_sha256': row['new_body_sha256'], 'available_date': row['revised_available_date']})
        if key in bindings:
            raise ValueError('Ambiguous revised source identity')
        bindings[key] = row
    seen = set()
    for position, raw in enumerate(json_lines(queue), 1):
        source = {key: raw[key] for key in SOURCE_FIELDS}
        validate_source(source)
        if source['event_id'] in seen or raw['kind'] not in ('earnings', 'lawsuit'):
            raise ValueError('Wrong or duplicate source event')
        seen.add(source['event_id'])
        binding = bindings.get(source['event_id'])
        if binding and binding['body_changed']:
            if (source['body_sha256'] != binding['new_body_sha256'] or source['body'] != binding['source_text'] or
                    source['publication_date'] != binding['publication_date'] or
                    source['available_date'] != available_session(binding['source_publication_lower_bound'], sessions)):
                raise ValueError('Revised body or conservative time bound differs from its source join')
        elif source['available_date'] != available_session(source['publication_date'], sessions):
            raise ValueError('Unchanged source must use the next observed market session')
        yield {'position': position, 'kind': raw['kind'], 'original': source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('queue', 'source-joins', 'calendar', 'policy', 'rules', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--local-model-dir', type=Path)
    parser.add_argument('--adapter-dir', type=Path)
    parser.add_argument('--adapter-binding', type=Path)
    parser.add_argument('--run-local-inference', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--source-quality-ledger', type=Path)
    args = parser.parse_args()
    policy = validate_policy(json.loads(args.policy.read_text()))
    rules = json.loads(args.rules.read_text())
    sessions = certified_calendar(json.loads(args.calendar.read_text()))
    before = fingerprints([args.queue, args.source_joins, args.calendar, args.policy, args.rules, Path(__file__)])
    start, end = feature_window(policy, sessions)
    if args.source_quality_ledger:before.update(fingerprints([args.source_quality_ledger]))
    def input_pairs():
        pairs=revised_pairs(args.queue,args.source_joins,sessions)
        return with_source_quality(pairs,args.source_quality_ledger) if args.source_quality_ledger else pairs
    if not args.run_local_inference:
        if args.resume:
            raise ValueError('Source-only preflight has no model shards to resume')
        counts = Counter()
        for pair in input_pairs():
            counts['all_sources'] += 1
            counts[pair['kind']] += 1
            counts['source_quality_unavailable'] += bool(pair.get('source_unavailable_reason'))
            if pair['kind'] == 'earnings' and start <= pair['original']['available_date'] <= end:
                counts['earnings_in_feature_window'] += 1
        out = new_private_directory(args.output_dir)
        unchanged(before)
        atomic_json(out / 'preflight_report.json', {'complete': True, 'source_counts': dict(counts),
            'revised_body_identity_and_conservative_dates_verified': True,
            'anonymous_source_spans_or_vectors_reusable': False, 'actual_tokens_or_model_execution_performed': False,
            'input_sha256': before})
        print(json.dumps({'complete': True, 'source_counts': dict(counts), 'models_executed': False}))
        return
    if args.local_model_dir is None:
        raise ValueError('Select complete existing local model artifacts; no downloads')
    engine = LocalQwenEngine(args.local_model_dir, policy, rules, args.adapter_dir, args.adapter_binding)
    identity = {'sources_sha256': before, 'event_feature_window': [start, end]}
    execute_shards(input_pairs(), engine, policy, args.output_dir,
                   variant='original', source_identity=identity, resume=args.resume, rules=rules)
    unchanged(before)


if __name__ == '__main__':
    main()
