"""Expand asof development cohort and prepare historical candidate graphs; no models.

Original100 retained; additional stocks use only2017-01-03 prediction membership,
not future returns or survival. Candidate IDs never become certified institutions.
"""
from collections import Counter,defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np

from build_fold_index import certified_calendar
from frozen_event_cache_io import atomic_json,digest_json
from validation_io import fingerprints,new_private_directory,sha256,unchanged


def prepare(workspace,output,size=500):
    w=Path(workspace);private=w/'.thesis-validation';cache=w/'清洗数据/actual-loss-fold-2021-v1'
    oldpath=cache/'pilot_cohort.json';calendarpath=private/'label-reference-20261124/market_calendar.json';dbpath=private/'autonomous-cpu-prep-20261204/holdings-graph-v1/private_candidate_ledger.sqlite3'
    before=fingerprints([oldpath,calendarpath,dbpath,cache/'manifest.json',Path(__file__)])
    m=json.loads((cache/'manifest.json').read_text());original=json.loads(oldpath.read_text())['stocks'];members=np.load(cache/'members.npy',mmap_mode='r',allow_pickle=False)
    if sha256(cache/'members.npy')!=m['files_sha256']['members.npy']:raise ValueError('Anchor membership source changed')
    anchor=m['dates'].index('2017-01-03');indices=set()
    for start in range(0,len(members),200000):
        block=members[start:start+200000];indices.update(map(int,block['stock'][block['day']==anchor]))
    population=[m['stock_codes'][i] for i in indices]
    if len(original)!=100 or not set(original)<=set(population) or not 100<size<=min(1000,len(population)):raise ValueError('Invalid asof expansion')
    candidates=sorted(set(population)-set(original),key=lambda s:(hashlib.sha256(('420:'+s).encode()).hexdigest(),s))
    codes=original+candidates[:size-100];index={s:i for i,s in enumerate(codes)}
    calendar=certified_calendar(json.loads(calendarpath.read_text()));di={d:i for i,d in enumerate(calendar)};days=[d for d in calendar if '2017-01-03'<=d<='2024-07-24']
    out=new_private_directory(output);(out/'snapshots').mkdir();atomic_json(out/'cohort.json',{'codes':codes,'original100':original,'anchor_date':'2017-01-03','original_anchor_members':len(population),'selection_uses_future_labels_or_survival':False,'extension_seed':420})
    con=sqlite3.connect('file:'+str(dbpath)+'?mode=ro',uri=True)
    first=con.execute('SELECT c.group_id,c.raw_json FROM candidate_rows c JOIN (SELECT group_id,MIN(source_row_position) pos FROM candidate_rows WHERE group_id IS NOT NULL GROUP BY group_id) x ON c.source_row_position=x.pos')
    observed={gid:json.loads(raw)['A_StkCd'] for gid,raw in first};groups=[]
    for gid,company,comcd,report,pub,avail,strict in con.execute('SELECT group_id,raw_CompanyCode,raw_ComCd,report_date,publication_date,available_date,complete_structure_only FROM disclosures'):
        if avail in di:groups.append((avail,report,pub,gid,company,comcd,bool(strict)))
    groups.sort();latest={};position=0;last=None;snapshots=[];routing=[];decoded={};totals=Counter()
    for day in days:
        while position<len(groups) and groups[position][0]<=day:
            g=groups[position];position+=1;issuer=(g[4],g[5]);priority=(g[1],g[0],g[2]);prior=latest.get(issuer)
            if prior is None or priority>prior[0]:latest[issuer]=(priority,[g])
            elif priority==prior[0]:prior[1].append(g)
        bycode=defaultdict(list);blocked=Counter()
        for _,versions in latest.values():
            cohort_codes={observed.get(g[3]) for g in versions if observed.get(g[3]) in index}
            if not cohort_codes:continue
            for code in cohort_codes:bycode[code].append(versions)
        chosen={}
        for code,issuer_versions in bycode.items():
            if len(issuer_versions)!=1:blocked['multiple_issuer_namespaces']+=1;continue
            versions=issuer_versions[0]
            if len(versions)!=1:blocked['ambiguous_latest_versions']+=1;continue
            g=versions[0]
            if not g[6]:blocked['latest_non_strict']+=1;continue
            chosen[code]=g
        signature=digest_json([(code,chosen[code][3]) for code in sorted(chosen)])
        if signature!=last:
            edges=[];holders=set();refs=[]
            for code,g in sorted(chosen.items()):
                gid=g[3]
                if gid not in decoded:
                    decoded[gid]=[(p,node,float(share),int(attr) if attr is not None else None,json.loads(raw)['GDID']) for p,node,share,attr,raw in con.execute('SELECT source_row_position,holder_node,share,attribute,raw_json FROM candidate_rows WHERE group_id=? ORDER BY source_row_position',(gid,))]
                for p,node,share,attr,gdid in decoded[gid]:
                    if attr not in (2,3) or not gdid or share<=0:continue
                    if not np.isfinite(share) or share>1:raise ValueError('Invalid holder fraction')
                    edges.append((index[code],node,share,di[g[0]]));holders.add(node)
                    refs.append({'company_index':index[code],'holder_node':node,'source_row_position':p,'group_id':gid,'raw_CompanyCode':g[4],'raw_ComCd':g[5],
                        'observed_Acode':code,'publication_date':g[2],'available_date':g[0],'accepted':False,'accepted_complete':False})
            hh=sorted(holders);inverse={h:i for i,h in enumerate(hh)};company=np.asarray([e[0] for e in edges],'int64');holder=np.asarray([inverse[e[1]] for e in edges],'int64')
            share=np.asarray([e[2] for e in edges],'float32');avail=np.asarray([e[3] for e in edges],'int64')
            if len(set(zip(company.tolist(),holder.tolist())))!=len(edges):raise ValueError('Duplicate company-holder pair')
            degree=Counter(holder.tolist());shared={h for h,n in degree.items() if n>=2};exposed={int(c) for c,h in zip(company,holder) if int(h) in shared}
            n=len(snapshots);name=f'snapshots/graph_{n:04d}.npz';refname=f'snapshots/graph_{n:04d}_source.json'
            np.savez_compressed(out/name,company=company,holder=holder,share=share,available_day=avail)
            atomic_json(out/refname,{'asof':day,'holders':hh,'rows':refs,'mapping_certified':False})
            snapshots.append({'path':name,'sha256':sha256(out/name),'source_ref':refname,'source_sha256':sha256(out/refname),'asof':day,'signature':signature,
                'candidate_edges':len(edges),'shared_holder_candidates':len(shared),'cohort_companies_with_peer_candidates':len(exposed),'accepted_edges':0})
            last=signature
        routing.append({'date':day,'snapshot':len(snapshots)-1,'blocked_issuer_counts':dict(blocked)})
        totals['graph_days']+=1;totals['daily_peer_exposed_company_count']+=snapshots[-1]['cohort_companies_with_peer_candidates']
    con.close();unchanged(before)
    manifest={'schema':'stage12-daily-candidate-relations-v1','complete':True,'scope':'expanded_asof_candidate_IDs_NOT_certified_institutions',
        'cohort_codes':codes,'cohort_size':size,'original100':original,'cohort_selection':'original100_plus_seed420_asof2017_anchor_no_future_screening',
        'calendar_sessions':calendar,'source_sha256':before,'snapshots':snapshots,'day_routing':routing,'summary':dict(totals),
        'formal_graph_available':False,'accepted_edges':0,'Qwen_or_earnings_used':False,'observed_Acode_is_historically_certified':False,
        'latest_ambiguous_or_non_strict_blocks_older_fallback':True,'raw_GDID_name_fuzzy_merge_used':False,'cohort_sha256':sha256(out/'cohort.json')}
    atomic_json(out/'manifest.json',manifest)
    print(json.dumps({'stage':'expanded_candidate_graph_complete','cohort_size':size,'days':len(days),'snapshots':len(snapshots),
        'average_peer_exposed_companies':totals['daily_peer_exposed_company_count']/len(days),'formal_accepted_edges':0}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--size',type=int,default=500)
    a=p.parse_args();prepare(a.workspace,a.output_dir,a.size)
