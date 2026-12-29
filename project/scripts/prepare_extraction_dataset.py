"""Export versioned extraction candidates without granting Gold or model execution."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from annotation_validation import label_value, load_pack, preflight_gold, source_matches, unique_rows
from build_sft_dataset import system_prompt, user_prompt
from validation_io import csv_rows, fingerprints, new_private_directory, sha256, unchanged, write_json

SCHEMA = 'extraction-candidate-dataset-v1'


def candidate_item(row, prompt):
    target = label_value(row)
    return {'record_id': row['record_id'], 'family_id': row['family_id'],
            'source_text': row['forecast_text'], 'publication_date': row['publication_date'],
            'split': row['proposed_split'], 'human_gold': False, 'model_execution_authorized': False,
            'review_status': row['review_status'], 'revision_history': row.get('revision_history', []),
            'messages': [{'role': 'system', 'content': prompt},
                         {'role': 'user', 'content': user_prompt(row['forecast_text'])},
                         {'role': 'assistant', 'content': json.dumps(target, ensure_ascii=False, separators=(',', ':'))}]}


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def export_candidates(rows, pack, rules, output):
    table = unique_rows(rows)
    if set(table) != set(pack['main']):
        raise ValueError('Keep every locked source member in the canonical input')
    prompt = system_prompt(rules)
    held, eligible = [], []
    contents = defaultdict(list)
    for key, row in table.items():
        if not source_matches(row, pack['main'][key]):
            raise ValueError('Candidate source differs from the selected source pack')
        label_value(row)
        if row.get('human_gold') is not False or row.get('model_training_ready') is not False:
            raise ValueError('Candidate exporter cannot approve Gold or execution')
        contents[' '.join(row['forecast_text'].split())].append(row)
    conflicts = {r['record_id'] for group in contents.values()
                 if len({r['direction'] for r in group}) > 1 for r in group}
    for row in table.values():
        if row['needs_adjudication'] == 'yes' or row['record_id'] in conflicts:
            held.append({'record_id': row['record_id'], 'split': row['proposed_split'],
                         'reason': row.get('hold_reason') or 'same normalized source has conflicting directions'})
        else:
            eligible.append(candidate_item(row, prompt))
    for split in ('train', 'validation', 'test'):
        write_jsonl(output / (split + '.jsonl'), [r for r in eligible if r['split'] == split])
    write_jsonl(output / 'held_records.jsonl', held)
    body_lengths = [len(r['source_text']) for r in eligible]
    target_lengths = [len(r['messages'][-1]['content']) for r in eligible]
    return {'schema': SCHEMA, 'canonical_members': len(table), 'eligible_candidate_members': len(eligible),
            'rows_by_split': dict(Counter(r['split'] for r in eligible)), 'held_members': len(held),
            'normalized_body_duplicate_groups': sum(len(g) > 1 for g in contents.values()),
            'normalized_body_conflicting_direction_members': len(conflicts),
            'direction_counts': dict(Counter(json.loads(r['messages'][-1]['content'])['direction'] for r in eligible)),
            'direction_counts_by_split': {split:dict(Counter(json.loads(r['messages'][-1]['content'])['direction'] for r in eligible if r['split']==split)) for split in ('train','validation','test')},
            'absent_direction_classes_reported_not_synthetically_added': True,
            'source_character_max': max(body_lengths, default=0), 'target_character_max': max(target_lengths, default=0),
            'character_counts_are_tokens': False, 'actual_token_budget_verified': False,
            'human_Gold_approved': False, 'model_execution_authorized': False,
            'time_splits_preserved_and_test_not_training': True,
            'system_prompt_sha256': __import__('hashlib').sha256(prompt.encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--confirmed-pilot', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    pack = load_pack(args.pack)
    paths = [args.input, args.rules, Path(__file__)]
    if args.confirmed_pilot is not None:
        paths.append(args.confirmed_pilot)
    before = {**pack['hashes'], **fingerprints(paths)}
    rows = [json.loads(line) for line in args.input.read_text().split('\n') if line]
    rules = json.loads(args.rules.read_text())
    output = new_private_directory(args.output_dir)
    report = export_candidates(rows, pack, rules, output)
    if args.confirmed_pilot is not None:
        original_seed = list(csv_rows(args.confirmed_pilot))
        stable = [row for row in original_seed if row['record_id'] in pack['pilot'] and
                  source_matches(row, pack['main'][row['record_id']])]
        preflight_gold(stable, pack['main'], {r['record_id'] for r in stable})
        items = [candidate_item(dict(r, review_status='user_confirmed_prior_source'), system_prompt(rules)) for r in stable]
        for item in items:
            item['human_gold'] = True
            item['human_acceptance_basis'] = 'prior explicit pilot confirmation, unchanged source only'
        write_jsonl(output / 'unchanged_user_confirmed_pilot.jsonl', items)
        report.update(prior_confirmed_pilot_members=len(original_seed), unchanged_prior_confirmation_members=len(stable),
                      changed_pilot_members_not_reapproved=len(original_seed)-len(stable))
    report.update(package_id=pack['package_id'], input_sha256=before, rules_version=rules['version'])
    write_json(output / 'evaluation_spec.json', {
        'scope': 'held-out candidate extraction evaluation; explicit confirmation required before formal Gold claims',
        'direction_labels': ['改善', '恶化', '基本稳定', '混合', '不明确'],
        'primary': ['direction_macro_F1_present_gold_classes', 'direction_accuracy', 'strict_JSON_parse_rate'],
        'fixed_five_class_macro_F1_also_reported': True,
        'absent_gold_class_is_not_evidence_of_learned_class': True,
        'secondary': ['cause_exact_phrase_micro_PRF', 'evidence_exact_span_micro_PRF',
                      'evidence_literal_support_precision', 'sample_evidence_coverage'],
        'parse_failure_counts_as_direction_error': True, 'empty_evidence_is_not_perfect_support': True,
        'cause_paraphrase_exact_match_limitation_reported': True, 'validation_selects_test_only_reports': True,
        'test_answers_never_prompts_or_training': True, 'independent_blind_kappa_permitted': False})
    unchanged(before)
    report['files_sha256'] = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    write_json(output / 'dataset_report.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
