"""Read-only independent source/NPZ/asof audit of private candidate stage12 graphs.

Does not accept any institution, map current names to history, or run a model.
"""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sqlite3
import numpy as np

from evaluate_stage12_results import digest,save,check_hashes


def verify(workspace,relations,output):
    workspace=Path(workspace);root=Path(relations);output=Path(output)
    if output.exists():raise FileExistsError('Never overwrite graph audit')
    m=json.loads((root/'manifest.json').read_text());db=workspace/'.thesis-validation/autonomous-cpu-prep-20261204/holdings-graph-v1/private_candidate_ledger.sqlite3'
    if not m['complete'] or m['accepted_edges'] or m['formal_graph_available'] or m['observed_Acode_is_historically_certified']:raise ValueError('Candidate scope changed')
    for path,sha in m['source_sha256'].items():
        if digest(path)!=sha:raise ValueError('Protected source changed')
    calendar=m['calendar_sessions'];calendar_index={d:i for i,d in enumerate(calendar)};records=m['snapshots'];rows_cache={};lists_cache={};edge_counts=[];ages=[]
    con=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    try:
        for record in records:
            check_hashes(root,{record['path']:record['sha256'],record['source_ref']:record['source_sha256']})
            src=json.loads((root/record['source_ref']).read_text());asof=src['asof']
            if src['mapping_certified'] or asof!=record['asof']:raise ValueError('Source scope/asof changed')
            with np.load(root/record['path'],allow_pickle=False) as z:g={k:z[k].copy() for k in z.files}
            c=g['company'];h=g['holder'];w=g['share'];a=g['available_day'];n=len(c)
            if not (len(h)==len(w)==len(a)==len(src['rows'])==record['candidate_edges']):raise ValueError('Candidate shape differs')
            if ((c<0)|(c>=100)).any() or ((h<0)|(h>=len(src['holders']))).any() or ((a<0)|(a>calendar_index[asof])).any():raise ValueError('Future/out-of-range candidate edge')
            if not np.isfinite(w).all() or ((w<=0)|(w>1)).any() or len(set(zip(c.tolist(),h.tolist())))!=n:raise ValueError('Invalid/duplicate candidate edge')
            groups_per_company={}
            for i,r in enumerate(src['rows']):
                gid=r['group_id']
                if gid not in lists_cache:
                    value=con.execute('SELECT raw_CompanyCode,raw_ComCd,report_date,publication_date,available_date,complete_structure_only FROM disclosures WHERE group_id=?',(gid,)).fetchall()
                    if len(value)!=1 or not value[0][-1]:raise ValueError('Original strict group invalid')
                    lists_cache[gid]=value[0]
                    rows_cache[gid]={row[0]:row[1:] for row in con.execute('SELECT source_row_position,holder_node,share,attribute,raw_json FROM candidate_rows WHERE group_id=?',(gid,))}
                company,comcd,report,pub,avail,strict=lists_cache[gid];raw=rows_cache[gid][r['source_row_position']];node,share,attr,rawjson=raw;original=json.loads(rawjson)
                if r['accepted'] or r['accepted_complete'] or int(r['company_index'])!=int(c[i]) or src['holders'][h[i]]!=node or r['holder_node']!=node:raise ValueError('Candidate source reference differs')
                if str(company)!=str(r['raw_CompanyCode']) or str(comcd)!=str(r['raw_ComCd']) or avail!=r['available_date'] or pub!=r['publication_date']:raise ValueError('Candidate namespace/date differs')
                if original['A_StkCd']!=m['cohort_codes'][c[i]] or original['A_StkCd']!=r['observed_Acode']:raise ValueError('Observed candidate code differs')
                if attr not in (2,3) or not original['GDID'] or not np.isclose(w[i],np.float32(share),rtol=0,atol=0):raise ValueError('Raw candidate holder/share differs')
                if a[i]!=calendar_index[avail] or pub>avail or avail>asof:raise ValueError('Future/publication availability mismatch')
                previous=groups_per_company.setdefault(int(c[i]),gid)
                if previous!=gid:raise ValueError('Multiple selected groups per candidate company')
            degree=Counter(h.tolist());peers={holder for holder,count in degree.items() if count>=2};exposed={int(company) for company,holder in zip(c,h) if int(holder) in peers}
            if len(peers)!=record['shared_holder_candidates'] or len(exposed)!=record['cohort_companies_with_peer_candidates']:raise ValueError('Candidate graph aggregate differs')
            edge_counts.append(n);ages.extend((calendar_index[asof]-a).tolist())
        days=[r['date'] for r in m['day_routing']];expected=[d for d in calendar if '2017-01-03'<=d<='2024-07-24']
        if days!=expected:raise ValueError('Daily graph routing coverage differs')
        peer_sum=0
        for r in m['day_routing']:
            s=r['snapshot'];day=r['date']
            if not 0<=s<len(records) or records[s]['asof']>day or s+1<len(records) and records[s+1]['asof']<=day:raise ValueError('Routing not latest available materialized snapshot')
            peer_sum+=records[s]['cohort_companies_with_peer_candidates']
        if peer_sum!=m['summary']['daily_peer_exposed_company_count']:raise ValueError('Daily graph count differs')
    finally:con.close()
    result={'complete':True,'scope':'strict_structure_original_source_candidate_only_not_institution_or_historical_mapping_certification',
        'candidate_snapshots_verified':len(records),'market_days_verified':len(days),'distinct_original_groups_verified':len(lists_cache),
        'stored_snapshot_edges_verified':sum(edge_counts),'mean_daily_peer_candidate_company_count':peer_sum/len(days),
        'snapshot_edge_count_min_max':[min(edge_counts),max(edge_counts)],'snapshot_edge_age_session_quantiles':np.quantile(ages,[0,.5,.95,1]).tolist() if ages else [],
        'raw_sources_and_snapshots_sha256_verified':True,'candidate_share_holder_code_group_dates_and_no_future_edges_verified':True,
        'accepted_edges':0,'formal_graph_available':False,'source_identity_certified':False,'manifest_sha256':digest(root/'manifest.json'),'verifier_sha256':digest(__file__)}
    save(output,result);print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--relations',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();verify(a.workspace,a.relations,a.output)
