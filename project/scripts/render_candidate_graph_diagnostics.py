"""Render only reviewed anonymous candidate-graph aggregates, not risk results."""
import argparse
from datetime import date
import json
from pathlib import Path
import shutil
import subprocess

from validation_io import new_private_directory, sha256, write_json

FIELDS = {'date','candidate_companies','shared_companies','candidate_edges'}


def checked_data(document):
    if type(document) is not dict or set(document) != {'scope','candidate_only','source_report_sha256','snapshots'}:
        raise ValueError('Use the exact anonymous aggregate schema, not edge/node records')
    if document['scope'] != 'unaccepted_candidate_holdings_graph' or document['candidate_only'] is not True:
        raise ValueError('This plot is not accepted graph or financial evidence')
    h=document['source_report_sha256']
    if type(h) is not str or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
        raise ValueError('Source report SHA required')
    if type(document['snapshots']) is not list or not document['snapshots']:
        raise ValueError('No actual snapshot aggregates')
    previous=None
    for row in document['snapshots']:
        if type(row) is not dict or set(row)!=FIELDS:
            raise ValueError('No stock/institution IDs or additional row fields permitted')
        if type(row['date']) is not str or date.fromisoformat(row['date']).isoformat()!=row['date'] or (previous and row['date']<=previous):
            raise ValueError('Sorted unique ISO dates required')
        for key in FIELDS-{'date'}:
            if type(row[key]) is not int or row[key]<0:
                raise ValueError('Counts must be nonnegative integers')
        if row['shared_companies']>row['candidate_companies']:
            raise ValueError('Shared companies must be a subset')
        previous=row['date']
    return document


def tex(document):
    rows=document['snapshots'];xs=','.join(r['date'] for r in rows)
    def coordinates(key):return ' '.join('('+r['date']+','+str(r[key])+')' for r in rows)
    last=rows[-1]
    return r'''\documentclass[UTF8,fontset=fandol]{ctexart}
\usepackage{geometry,pgfplots,booktabs}
\geometry{paperwidth=22cm,paperheight=20cm,margin=12mm}
\pgfplotsset{compat=1.18}
\definecolor{blue}{HTML}{2A78D6}\definecolor{orange}{HTML}{EB6834}
\pagestyle{empty}
\begin{document}\sffamily
\noindent\textbf{候选持股图：日期覆盖与共享结构}\\
\small 原始名单结构候选；节点身份/原版未认证。不是风险预测或训练提升。
\begin{center}\begin{tikzpicture}\begin{axis}[width=19cm,height=8.7cm,
 symbolic x coords={''' + xs + r'''},xtick=data,x tick label style={rotate=35,anchor=east},
 ylabel={候选公司数},ymin=0,enlarge x limits=.12,grid=major,grid style={gray!20},
 axis line style={gray!50},legend style={draw=none,at={(.02,.98)},anchor=north west},
 every axis plot/.append style={line width=1.2pt,mark size=3pt}]
\addplot[blue,mark=*] coordinates {''' + coordinates('candidate_companies') + r'''};\addlegendentry{名单中候选公司}
\addplot[orange,dashed,mark=square*] coordinates {''' + coordinates('shared_companies') + r'''};\addlegendentry{有共享候选机构的公司}
\node[black,anchor=south west,font=\small] at(axis cs:''' + last['date'] + ',' + str(last['candidate_companies']) + '){' + str(last['candidate_companies']) + r'''};
\node[black,anchor=north west,font=\small] at(axis cs:''' + last['date'] + ',' + str(last['shared_companies']) + '){' + str(last['shared_companies']) + r'''};
\end{axis}\end{tikzpicture}\end{center}
\small\begin{center}\begin{tabular}{lrrr}\toprule 日期&候选公司&共享公司&候选边\\\midrule
''' + '\n'.join(r['date']+'&'+str(r['candidate_companies'])+'&'+str(r['shared_companies'])+'&'+str(r['candidate_edges'])+r'\\' for r in rows) + r'''
\bottomrule\end{tabular}\end{center}
\end{document}
'''


def render(input_path,output_dir):
    source=Path(input_path);data=checked_data(json.loads(source.read_text()))
    out=new_private_directory(output_dir)
    (out/'diagnostic.tex').write_text(tex(data),encoding='utf-8')
    if not shutil.which('xelatex') or not shutil.which('pdftoppm'):
        raise RuntimeError('Existing XeLaTeX/pdftoppm required; plot not rendered')
    r=subprocess.run(['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','diagnostic.tex'],cwd=out,capture_output=True,text=True,timeout=120)
    (out/'compile.log').write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError('Candidate aggregate plot compilation failed')
    subprocess.run(['pdftoppm','-singlefile','-r','120','-png',str(out/'diagnostic.pdf'),str(out/'diagnostic')],check=True)
    report={'scope':data['scope'],'candidate_only':True,'source_aggregate_sha256':sha256(source),
            'snapshot_count':len(data['snapshots']),'raw_identifiers_or_risk_predictions_published':False,
            'financial_training_results':False,'PDF_sha256':sha256(out/'diagnostic.pdf'),
            'PNG_sha256':sha256(out/'diagnostic.png'),'visual_review_pending':True}
    write_json(out/'plot_report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aggregates',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();print(json.dumps(render(a.aggregates,a.output_dir),indent=2))


if __name__=='__main__':main()
