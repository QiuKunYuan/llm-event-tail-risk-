"""Daily point-in-time shared-holder CANDIDATES for a predeclared development cohort.

Uses original namespaces/GDID, blocks ambiguous/latest invalid lists, never certifies
institutions or historical Acode. No labels, models or original database writes.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import numpy as np

from build_fold_index import certified_calendar
from frozen_event_cache_io import atomic_json, digest_json
from validation_io import fingerprints, new_private_directory, sha256, unchanged

SCHEMA='stage12-daily-candidate-relations-v1'


def prepare(workspace,output):
    w=Path(workspace);p=w/'.thesis-validation'
    dbpath=p/'autonomous-cpu-prep-20261204/holdings-graph-v1/private_candidate_ledger.sqlite3'
    cohortpath=w/'清洗数据/actual-loss-fold-2021-v1/pilot_cohort.json'
    calendar=p/'label-reference-20261124/market_calendar.json'
    before=fingerprints([dbpath,cohortpath,calendar,Path(__file__)])
    codes=json.loads(cohortpath.read_text())['stocks']
    if len(codes)!=100 or len(set(codes))!=100:raise ValueError('Fixed original 100-stock cohort required')
    index={s:i for i,s in enumerate(codes)}
    sessions=certified_calendar(json.loads(calendar.read_text()));di={d:i for i,d in enumerate(sessions)}
    days=[d for d in sessions if '2017-01-03'<=d<='2024-07-24']
    out=new_private_directory(output);(out/'snapshots').mkdir()
    con=sqlite3.connect('file:'+str(dbpath)+'?mode=ro',uri=True)
    # One original row supplies the observed code; strict-list checks already reject
    # conflicting codes. It is still explicitly NOT a certified historical crosswalk.
    firstrows=con.execute('SELECT c.group_id,c.raw_json FROM candidate_rows c JOIN '
        '(SELECT group_id,MIN(source_row_position) AS pos FROM candidate_rows WHERE group_id IS NOT NULL GROUP BY group_id) x '
        'ON c.source_row_position=x.pos')
    observed={gid:json.loads(raw)['A_StkCd'] for gid,raw in firstrows}
    groups=[]
    for row in con.execute('SELECT group_id,raw_CompanyCode,raw_ComCd,report_date,publication_date,available_date,complete_structure_only FROM disclosures'):
        gid,company,comcd,report,pub,avail,complete=row
        if avail and avail in di:groups.append((avail,report,pub,gid,company,comcd,bool(complete)))
    groups.sort();latest={};position=0;last_signature=None;snapshots=[];routing=[];decoded={};totals=Counter()
    for day in days:
        while position<len(groups) and groups[position][0]<=day:
            g=groups[position];position+=1;issuer=(g[4],g[5]);priority=(g[1],g[0],g[2])
            prior=latest.get(issuer)
            if prior is None or priority>prior[0]:latest[issuer]=(priority,[g])
            elif priority==prior[0]:prior[1].append(g)
        bycode=defaultdict(list);blocked=Counter()
        for _,versions in latest.values():
            if len(versions)!=1:
                blocked['ambiguous_latest_issuer']+=1;continue
            g=versions[0]
            if not g[6]:blocked['latest_non_strict_issuer']+=1;continue
            code=observed.get(g[3])
            if code in index:bycode[code].append(g)
        selected={code:v[0] for code,v in bycode.items() if len(v)==1}
        blocked['cohort_code_multiple_issuer_namespaces']=sum(len(v)>1 for v in bycode.values())
        signature=digest_json([(code,selected[code][3]) for code in sorted(selected)])
        if signature!=last_signature:
            edges=[];holders=set();refs=[]
            for code,g in sorted(selected.items()):
                gid=g[3]
                if gid not in decoded:
                    decoded[gid]=[(pos,node,float(share),int(attr) if attr is not None else None,json.loads(raw)['GDID'])
                        for pos,node,share,attr,raw in con.execute('SELECT source_row_position,holder_node,share,attribute,raw_json FROM candidate_rows WHERE group_id=? ORDER BY source_row_position',(gid,))]
                for pos,node,share,attr,gdid in decoded[gid]:
                    if attr not in (2,3) or not gdid or share<=0:continue
                    if not np.isfinite(share) or not 0<=share<=1:raise ValueError('Invalid raw fraction')
                    edges.append((index[code],node,share,di[g[0]]));holders.add(node)
                    refs.append({'company_index':index[code],'holder_node':node,'source_row_position':pos,'group_id':gid,
                                 'raw_CompanyCode':g[4],'raw_ComCd':g[5],'observed_Acode':code,
                                 'publication_date':g[2],'available_date':g[0],'accepted':False,'accepted_complete':False})
            hh=sorted(holders);hi={s:i for i,s in enumerate(hh)}
            companies=np.asarray([e[0] for e in edges],dtype='int64');institutions=np.asarray([hi[e[1]] for e in edges],dtype='int64')
            shares=np.asarray([e[2] for e in edges],dtype='float32');available=np.asarray([e[3] for e in edges],dtype='int64')
            if len(set(zip(companies.tolist(),institutions.tolist())))!=len(edges):raise ValueError('Duplicate candidate company-holder pair')
            degree=Counter(institutions.tolist());shared={h for h,d in degree.items() if d>=2}
            exposed={int(c) for c,h in zip(companies,institutions) if int(h) in shared}
            n=len(snapshots);name=f'snapshots/graph_{n:04d}.npz'
            np.savez_compressed(out/name,company=companies,holder=institutions,share=shares,available_day=available)
            refname=f'snapshots/graph_{n:04d}_source.json'
            atomic_json(out/refname,{'asof':day,'holders':hh,'rows':refs,'mapping_certified':False})
            snapshots.append({'path':name,'sha256':sha256(out/name),'source_ref':refname,'source_sha256':sha256(out/refname),
                'asof':day,'signature':signature,'candidate_edges':len(edges),'shared_holder_candidates':len(shared),
                'cohort_companies_with_peer_candidates':len(exposed),'selected_cohort_lists':len(selected),'accepted_edges':0})
            last_signature=signature
        routing.append({'date':day,'snapshot':len(snapshots)-1,'blocked_issuer_counts':dict(blocked)})
        totals['graph_days']+=1;totals['daily_peer_exposed_company_count']+=snapshots[-1]['cohort_companies_with_peer_candidates']
    con.close();unchanged(before)
    manifest={'schema':SCHEMA,'complete':True,'scope':'raw_ID_non_natural_holder_candidates_NOT_certified_institutions_or_formal_graph',
        'cohort_codes':codes,'cohort_selection':'existing_2017-01-03_asof_fixed_100_stock_cohort_no_future_label_or_survival_filter',
        'calendar_sessions':sessions,'source_sha256':before,'snapshots':snapshots,'day_routing':routing,
        'summary':dict(totals),'raw_GDID_name_fuzzy_merge_used':False,'formal_graph_available':False,'accepted_edges':0,
        'Qwen_or_earnings_used':False,'latest_public_report_and_version_precedence':True,
        'observed_Acode_is_historically_certified':False,'structure_quality_is_not_identity_certainty':True}
    atomic_json(out/'manifest.json',manifest)
    print(json.dumps({'graph_days':len(days),'distinct_snapshots':len(snapshots),'average_cohort_peer_exposure':totals['daily_peer_exposed_company_count']/len(days),'accepted_edges':0}),flush=True)
    return manifest


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();prepare(a.workspace,a.output_dir)
