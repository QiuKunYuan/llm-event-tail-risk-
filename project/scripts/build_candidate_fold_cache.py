"""Full one-fold OBSERVED_UNVERIFIED input cache; no optimizer or certification.

Shared stock/date and category/date arrays avoid materializing millions of 60-day
windows. All active prediction members, including unknown labels, are retained.
The market input is explicitly OUR equal-weight valid observed Dret proxy, never
an average of inconsistent vendor market fields or a certified DRETM series.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import date
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from build_candidate_price_batches import checked_sources
from frozen_event_cache_io import atomic_json, digest_json
from loss_targets import parse_return
from point_in_time import available_session
from validation_io import csv_rows, fingerprints, new_private_directory, sha256, unchanged

SCHEMA = 'candidate-one-fold-shared-cache-v1'
ROLES = ('train', 'selection', 'calibration', 'test')
DTYPE = np.dtype([('stock', '<i4'), ('day', '<i4'), ('label', 'i1'), ('split', 'u1'),
                  ('source_row', '<i8'), ('outcome_end', '<i4'), ('observed_end', '<i4')])
STOCK_ORDER = ['raw_Dret_candidate', 'raw_close_candidate', 'log1p_volume_candidate', 'log1p_amount_candidate']
MARKET_ORDER = ['observed_source_equal_weight_return_proxy', 'source_valid_return_fraction']
SECTOR_ORDER = ['historically_mapped_industry_return_float_candidate']


def finite(value):
    try: result = float(value)
    except (TypeError, ValueError, OverflowError): return None
    return result if math.isfinite(result) and np.isfinite(np.float32(result)) else None


def covered_history(active, length=60):
    return np.convolve(np.asarray(active, dtype='int32'), np.ones(length, dtype='int32'), 'full')[length-1:length-1+len(active)] > 0


def fit_scale(values, mask, active):
    selected = mask & active[..., None]
    medians = []; scales = []; counts = []
    for j in range(values.shape[-1]):
        v = np.asarray(values[..., j][selected[..., j]], dtype='float64')
        medians.append(float(np.median(v)) if len(v) else 0.)
        sd = float(np.std(v)) if len(v) else 1.
        scales.append(sd if sd > 1e-8 else 1.)
        counts.append(len(v))
    return {'median': medians, 'scale': scales, 'observed_training_input_counts': counts,
            'fit_scope': 'unique_observed_training_input_histories_only', 'outcome_filter_used': False}


def normalized(values, mask, transform):
    return np.where(mask, (values - np.asarray(transform['median'], dtype='float32')) /
                    np.asarray(transform['scale'], dtype='float32'), 0).astype('float32')


def source_paths(workspace, fold_name='2021'):
    if fold_name not in ('2021','2022','2023','2024-partial'):raise ValueError('Unknown frozen fold')
    w = Path(workspace); c = w / '清洗数据/actual-loss-v1'; p = w / '.thesis-validation'
    index = (c / '04_targets/index_report.json').resolve().parent
    return {'returns': (c / '01_returns/primary_daily_returns.csv.gz').resolve(),
            'calendar': (c / '02_calendar/market_calendar.json').resolve(),
            'panel_report': (c / '04_targets/panel_report.json').resolve(),
            'index_report': index / 'index_report.json', 'views_report': index / 'index_views_report.json',
            'view': index / f'actual_loss_index_view_{fold_name}.csv.gz',
            'quotes': (c / '01_returns/quote_identity_manifest.json').resolve(),
            'industry_daily': (c / '03_history/industry_daily.csv.gz').resolve(),
            'industry_history': (c / '03_history/industry_history.csv.gz').resolve()}


def make_array(root, name, shape, dtype):
    result = np.lib.format.open_memmap(root / (name + '.npy'), mode='w+', dtype=dtype, shape=shape)
    result[:] = 0
    return result


def load_sector_history(path, stocks, sessions, sector_ids):
    candidates = defaultdict(list)
    for row in csv_rows(path):
        stock, pub, effective = row['stock_code'], row['publication_date'], row['effective_date']
        if stock not in stocks or not pub or not effective or row['classification_standard'] != '22.0': continue
        try:
            date.fromisoformat(pub); date.fromisoformat(effective)
            available = available_session(pub, sessions)
        except ValueError: continue
        if not available: continue
        try: start = max(sessions.index(available), int(np.searchsorted(sessions, effective)))
        except ValueError: continue
        if start >= len(sessions): continue
        candidates[stock].append((start, effective, available, pub, row['industry_sector']))
    mappings = np.zeros((len(stocks), len(sessions)), dtype='int16')
    source = np.zeros(mappings.shape, dtype='int32'); available_dates = np.zeros_like(source); effective_dates = np.zeros_like(source)
    for stock, rows in candidates.items():
        current = []
        for d in range(len(sessions)):
            current.extend(r for r in rows if r[0] == d)
            if not current: continue
            rank = max((r[1], r[2]) for r in current)
            versions = {r for r in current if (r[1], r[2]) == rank}
            if len({r[4] for r in versions}) != 1: continue
            chosen = max(versions); category = sector_ids.get(chosen[4], 0)
            if category:
                i = stocks[stock]; mappings[i, d] = category
                source[i, d] = date.fromisoformat(chosen[3]).toordinal()
                available_dates[i, d] = date.fromisoformat(chosen[2]).toordinal()
                effective_dates[i, d] = date.fromisoformat(chosen[1]).toordinal()
    return mappings, source, available_dates, effective_dates


def build(workspace, output_dir, pilot_protocol, fold_name='2021'):
    inputs = source_paths(workspace,fold_name)
    before, panel, fold, sessions, _, _ = checked_sources(inputs['returns'], inputs['calendar'], inputs['panel_report'],
        inputs['index_report'], inputs['views_report'], inputs['view'], fold_name)
    cfg = json.loads(Path(pilot_protocol).read_text())
    if cfg['version'] != 'user-authorized-candidate-cpu-pilot-20261209-v1' or cfg['fold'] != '2021': raise ValueError('Explicit pilot protocol required')
    pilot_count=cfg['pilot_cohort']['stocks'] if fold_name=='2021' else 0
    sessions = [d for d in sessions if '2015-01-05' <= d <= fold['test_end']]
    quote_doc = json.loads(inputs['quotes'].read_text())
    extra = [*inputs.values(), Path(pilot_protocol), Path(__file__), *[Path(s['path']) for s in quote_doc['quote_sources']]]
    before.update(fingerprints(extra))
    for src in quote_doc['quote_sources']:
        if before[str(Path(src['path']).resolve())] != src['sha256']: raise ValueError('Quote cache changed')
    out = new_private_directory(output_dir); out.chmod(0o700)
    cp = out / 'checkpoint.json'
    atomic_json(cp, {'complete': False, 'stage': 'source_scan', 'input_and_code_sha256': before})
    stocks = set()
    for row in csv_rows(inputs['returns']):
        if row['date'] <= sessions[-1]: stocks.add(row['stock_code'])
    stocks = sorted(stocks); si = {s:i for i,s in enumerate(stocks)}; di = {d:i for i,d in enumerate(sessions)}
    shape = (len(stocks), len(sessions), 4)
    values = make_array(out, 'stock_raw', shape, 'float32'); masks = make_array(out, 'stock_mask', shape, 'bool')
    seen = np.zeros(shape[:2], bool); total = np.zeros(len(sessions), 'int64'); valid = total.copy(); sums = np.zeros(len(sessions))
    for ordinal, row in enumerate(csv_rows(inputs['returns']), 1):
        if row['date'] > sessions[-1]: continue
        if row['date'] not in di: raise ValueError('Return date not in market calendar')
        i, j = si[row['stock_code']], di[row['date']]
        if seen[i,j]: raise ValueError('Duplicate primary return key')
        seen[i,j] = True; total[j] += 1
        observed = parse_return(row['return'], ordinal)
        if observed.state == 'valid':
            v = finite(observed.value)
            if v is None: raise ValueError('Return cannot be represented in float32')
            values[i,j,0] = v; masks[i,j,0] = True; valid[j] += 1; sums[j] += v
    for src in quote_doc['quote_sources']:
        con = sqlite3.connect(f"file:{src['path']}?mode=ro", uri=True)
        try:
            if src['kind'] == 'ordinary_base_quote':
                rows = con.execute('SELECT stkcd,date,clpr,trdvol,trdsum FROM daily WHERE date>=? AND date<=?', (sessions[0], sessions[-1]))
            else:
                rows = ((stock, day, raw.get('close',''), raw.get('volume',''), raw.get('amount',''))
                        for stock, day, text in con.execute('SELECT stock,date,raw_json FROM quotes WHERE date>=? AND date<=?', (sessions[0], sessions[-1]))
                        for raw in [json.loads(text)])
            for stock, day, close, volume, amount in rows:
                if stock not in si or day not in di: continue
                i,j = si[stock], di[day]
                for k, raw in enumerate((close, volume, amount), 1):
                    v = finite(raw)
                    if v is None or (k == 1 and v <= 0) or (k > 1 and v < 0): continue
                    v = v if k == 1 else math.log1p(v)
                    if masks[i,j,k] and values[i,j,k] != np.float32(v): raise ValueError('Conflicting quote sources')
                    values[i,j,k] = v; masks[i,j,k] = True
        finally: con.close()
    market = np.column_stack((sums / np.maximum(valid,1), valid / np.maximum(total,1))).astype('float32')
    market_mask = np.column_stack((valid > 0, total > 0))
    daily = [r for r in csv_rows(inputs['industry_daily']) if r['date'] in di]
    categories = ['UNKNOWN'] + sorted({r['industry_sector'] for r in daily if r['industry_sector']})
    ci = {s:i for i,s in enumerate(categories) if i}
    sector = np.zeros((len(categories),len(sessions),1),'float32'); sector_mask = np.zeros(sector.shape,bool)
    for row in daily:
        v = finite(row['return_float']); i = ci.get(row['industry_sector'],0); j = di[row['date']]
        if not i or v is None: continue
        if sector_mask[i,j,0] and sector[i,j,0] != np.float32(v): raise ValueError('Conflicting industry/date keys')
        sector[i,j,0] = v; sector_mask[i,j,0] = True
    mapping, mapping_source, mapping_available, mapping_effective = load_sector_history(inputs['industry_history'], si, sessions, ci)
    atomic_json(cp, {'complete': False, 'stage': 'shared_inputs_ready', 'stocks':len(stocks), 'dates':len(sessions)})
    counts = Counter(); anchor = set(); previous = None
    for row in csv_rows(inputs['view']):
        key = row['stock_code'], row['date']
        if previous is not None and key <= previous: raise ValueError('Fold source not sorted/unique')
        previous = key
        if row['split'] not in ROLES: continue
        if row['prediction_member'] != '1' or row['supervised_certified'] != '0' or row['target_version_id'] != panel['target_version_id']:
            raise ValueError('Member scope/source target mismatch')
        counts[row['split']] += 1
        if row['date'] == cfg['pilot_cohort']['anchor_date']: anchor.add(row['stock_code'])
    if any(counts[r] != fold['split_counts'][r]['prediction_candidates'] for r in ROLES):
        raise ValueError('Full fold membership differs from independently verified source counts')
    cohort = sorted(anchor, key=lambda s: digest_json([cfg['seed'],s]))[:pilot_count]
    if len(cohort) != pilot_count: raise ValueError('Pilot anchor cohort too small')
    atomic_json(out/'pilot_cohort.json', {'stocks':cohort,'selection_date':cfg['pilot_cohort']['anchor_date'] if pilot_count else None,
                 'selection_rule':cfg['pilot_cohort']['selection'] if pilot_count else 'no_pilot_sampling_for_this_full_fold_cache',
                 'future_labels_or_survival_used':False})
    members = make_array(out,'members',(sum(counts.values()),),DTYPE)
    train_days = np.zeros(shape[:2],bool); sector_train = np.zeros(sector.shape[:2],bool)
    n = 0; known = Counter(); pilot_counts = Counter(); cohort_ids = {si[s] for s in cohort}
    for source_row,row in enumerate(csv_rows(inputs['view']),1):
        if row['split'] not in ROLES: continue
        i,j = si[row['stock_code']],di[row['date']]; label = int(row['loss_bin']) if row['loss_bin'] else -1
        if label not in (-1,0,1,2,3) or (row['supervised_candidate']=='1') != (label>=0): raise ValueError('Candidate supervision mismatch')
        observed_end = int(row['observed_outcome_end_ordinal'] or 0)
        if (label<0 and observed_end!=0) or (label>=0 and observed_end<=date.fromisoformat(row['date']).toordinal()):
            raise ValueError('Unknown/known outcome endpoint mismatch')
        role = ROLES.index(row['split']); outcome_end = int(row['outcome_end_ordinal'] or 0)
        if role < 3:
            boundary = date.fromisoformat(fold[['selection_start','calibration_start','test_start'][role]]).toordinal()
            if outcome_end >= boundary: raise ValueError('Actual five-session outcome boundary was not purged')
        members[n] = (i,j,label,role,source_row,outcome_end,observed_end); n += 1
        known[row['split']] += label>=0
        if i in cohort_ids: pilot_counts[row['split']] += 1
        if role == 0: train_days[i,j] = True; sector_train[mapping[i,j],j] = True
    if n != len(members): raise ValueError('Member count changed between passes')
    covered = np.stack([covered_history(r) for r in train_days]); sector_covered = np.stack([covered_history(r) for r in sector_train])
    transformations = {'stock':fit_scale(values,masks,covered),
                      'market':fit_scale(market,market_mask,covered.any(0)),
                      'sector':fit_scale(sector,sector_mask,sector_covered)}
    stock_norm = make_array(out,'stock',shape,'float32')
    for start in range(0,len(stocks),64): stock_norm[start:start+64] = normalized(values[start:start+64],masks[start:start+64],transformations['stock'])
    arrays = {'market':normalized(market,market_mask,transformations['market']),'market_mask':market_mask,
              'sector':normalized(sector,sector_mask,transformations['sector']),'sector_mask':sector_mask,
              'sector_mapping':mapping,'mapping_source':mapping_source,'mapping_available':mapping_available,'mapping_effective':mapping_effective}
    for name,a in arrays.items(): np.save(out/(name+'.npy'),a,allow_pickle=False)
    for a in (values,masks,members,stock_norm): a.flush()
    atomic_json(out/'transforms.json',transformations)
    unchanged(before)
    files = {p.name:sha256(p) for p in out.glob('*.npy')}
    manifest = {'schema':SCHEMA,'scope':f'full_active_{fold_name}_fold_OBSERVED_UNVERIFIED_inputs',
                'source_target_version_id':panel['target_version_id'],'fold':fold,'dates':sessions,'stock_codes':stocks,
                'sector_keys':categories,'feature_order':{'stock':STOCK_ORDER,'market':MARKET_ORDER,'sector':SECTOR_ORDER},
                'member_counts':dict(counts),'known_candidate_counts':dict(known),'pilot_member_counts':dict(pilot_counts),
                'files_sha256':files,'input_and_code_sha256':before,'pilot_protocol_sha256':sha256(pilot_protocol),
                'transforms_sha256':sha256(out/'transforms.json'),'pilot_cohort_sha256':sha256(out/'pilot_cohort.json'),
                'market_context':'our_valid_observed_primary_return_mean_not_DRETM_or_certified_market',
                'industry_context':'asof_candidate_mapping_to_current_known_category_past_series_not_historical_company_backfill',
                'future_members_or_outcome_completeness_used_for_membership':False,
                'formal_financial_training_allowed':False,'GPU_used':False,'real_Qwen_available':False,'accepted_graph_edges':0}
    atomic_json(out/'manifest.json',manifest)
    atomic_json(cp,{'complete':True,'stage':'completed_shared_fold_cache','manifest_sha256':sha256(out/'manifest.json')})
    print(json.dumps({'stage':'cache_complete','member_counts':dict(counts),'pilot_member_counts':dict(pilot_counts),'stocks':len(stocks),'dates':len(sessions)}),flush=True)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--pilot-protocol',type=Path,required=True)
    p.add_argument('--fold',choices=('2021','2022','2023','2024-partial'),default='2021')
    a=p.parse_args(); build(a.workspace,a.output_dir,a.pilot_protocol,a.fold)


if __name__=='__main__': main()
