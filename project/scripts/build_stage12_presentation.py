"""Build a private Chinese PDF/CSV presentation from independently verified real results.

No PPT, no webpage, no upload. PGFPlots uses the existing TeX environment; no
matplotlib dependency. Charts never read model predictions or invent results.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile
import numpy as np
import pandas as pd

from evaluate_stage12_results import digest,save,check_hashes

NAMES={'price_only':'价格专家','price_graph_no_event':'价格＋候选关系','logit':'Logit（摘要）','lightgbm':'LightGBM（历史）'}
VARIANTS=('price_only','price_graph_no_event')
PREAMBLE=r'''\documentclass[11pt,a4paper,fontset=none]{ctexart}
\usepackage[margin=22mm]{geometry}
\setmainfont{Noto Serif CJK SC}
\setsansfont{Noto Sans CJK SC}
\setCJKmainfont{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\usepackage{amsmath,amssymb,booktabs,array,longtable,graphicx,xcolor,tikz,pgfplots,fancyhdr,hyperref}
\usetikzlibrary{arrows.meta,positioning}
\pgfplotsset{compat=1.18}
\definecolor{PriceBlue}{HTML}{2A78D6}
\definecolor{GraphOrange}{HTML}{EB6834}
\definecolor{Ink}{HTML}{171717}
\definecolor{Muted}{HTML}{52514E}
\definecolor{Grid}{HTML}{E3E3DF}
\definecolor{Surface}{HTML}{FCFCFB}
\color{Ink}
\hypersetup{colorlinks=false,pdfborder={0 0 0}}
\linespread{1.25}
\setlength{\parindent}{2em}
\setlength{\parskip}{4pt}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small 前两阶段真实候选开发实验}
\fancyhead[R]{\small 2026年12月24日}\fancyfoot[C]{\small 固定100股票・非全市场认证结果\quad\thepage}
\setlength{\headheight}{15pt}
\pgfplotsset{stageaxis/.style={width=.92\linewidth,height=6.1cm,axis background/.style={fill=Surface},
  axis line style={draw=Grid},tick style={draw=Grid},tick label style={font=\small,color=Muted,/pgf/number format/fixed,/pgf/number format/precision=3},
  label style={font=\small,color=Ink},title style={font=\small,color=Ink},ymajorgrids=true,grid style={solid,Grid,line width=.3pt},
  legend style={draw=none,fill=none,font=\small,text=Ink},legend cell align=left}}
\begin{document}
'''


def esc(value):
    s=str(value)
    for a,b in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:s=s.replace(a,b)
    return s


def number(v,digits=4):return '—' if v is None or pd.isna(v) else f'{float(v):.{digits}f}'


def table(headers,rows,align=None,size='small'):
    align=align or ('l'+'r'*(len(headers)-1))
    return '\\begin{center}\\'+size+'\n\\begin{tabular}{'+align+'}\\toprule\n'+' & '.join(map(esc,headers))+r' \\ \midrule'+'\n'+ '\n'.join(' & '.join(map(esc,row))+r' \\' for row in rows)+'\n\\bottomrule\\end{tabular}\\end{center}\n'


def section(title):return '\\section*{'+title+'}\n'


def plot(folds,perfold):
    values=[float(v) for a in perfold.values() for v in a];maximum=max(.1,math.ceil((max(values)+.02)*10)/10)
    code=r'\begin{center}\begin{tikzpicture}\begin{axis}[stageaxis,ymin=0,ymax='+str(maximum)+r',ylabel={测试集 AP：五日亏损至少5\%},xlabel={独立测试折},xtick={1,2,3,4},xticklabels={2021,2022,2023,2024上半年+7月},xmin=.7,xmax=4.55,legend style={at={(0.5,1.08)},anchor=south,legend columns=2}]'+'\n'
    for variant,color,mark,style in [('price_only','PriceBlue','*','solid'),('price_graph_no_event','GraphOrange','square*','dashed')]:
        coordinates=' '.join(f'({i+1},{v:.10f})' for i,v in enumerate(perfold[variant]))
        code+=r'\addplot[color='+color+',line width=1.5pt,'+style+',mark='+mark+r',mark size=3pt,mark options={solid,draw=Surface,line width=1pt}] coordinates {'+coordinates+r'};\addlegendentry{'+NAMES[variant]+'}\n'
    for variant,offset in [('price_only',8),('price_graph_no_event',-9)]:
        label='价格' if variant=='price_only' else '关系'
        value=perfold[variant][-1]
        code+=r'\node[anchor=west,xshift=3pt,yshift='+str(offset)+r'pt,font=\scriptsize,text=Ink] at (axis cs:4,'+f'{value:.10f}'+') {'+label+f' {value:.4f}'+'};\n'
    code+=r'\end{axis}\end{tikzpicture}\end{center}'+'\n'
    return code


def learning_chart(fold,history):
    a=history['price_only'];b=history['price_graph_no_event'];low=min(*a,*b);high=max(*a,*b);minimum=math.floor((low-.02)*10)/10;maximum=math.ceil((high+.02)*10)/10
    code=r'\begin{tikzpicture}\begin{axis}[stageaxis,width=.44\linewidth,height=4.1cm,title={'+esc(fold)+r'},xlabel={epoch},ylabel={训练NLL},xmin=.85,xmax=2.15,xtick={1,2},ymin='+str(minimum)+',ymax='+str(maximum)+r',legend style={at={(0.5,1)},anchor=north,legend columns=2,font=\scriptsize}]'+'\n'
    for name,color,mark,style in [('price_only','PriceBlue','*','solid'),('price_graph_no_event','GraphOrange','square*','dashed')]:
        code+=r'\addplot[color='+color+',line width=1.5pt,'+style+',mark='+mark+r',mark size=3pt,mark options={solid,draw=Surface,line width=1pt}] coordinates {'+' '.join(f'({i+1},{v:.10f})' for i,v in enumerate(history[name]))+r'};\addlegendentry{'+('价格' if name=='price_only' else '候选关系')+'}\n'
    return code+r'\end{axis}\end{tikzpicture}'+'\n'


def build(workspace,evaluation,experiments,output):
    workspace=Path(workspace);evaluation=Path(evaluation);experiments=Path(experiments);out=Path(output)
    if out.exists():raise FileExistsError('Never overwrite presentation')
    doc=json.loads((evaluation/'independent_evaluation.json').read_text());receipt=json.loads((evaluation/'receipt.json').read_text())
    if not doc['complete'] or not doc['full_planned_matrix_verified'] or doc['neural_runs_verified']!=40 or doc['baseline_runs_verified']!=8:raise ValueError('Requires actual complete verified matrix')
    check_hashes(evaluation,receipt['files_sha256']);out.mkdir(mode=0o700,parents=True)
    for name in ('per_seed_metrics.csv','split_coverage.csv','equal_fold_metrics.csv','equal_fold_by_seed.csv'):shutil.copyfile(evaluation/name,out/name)
    summary=pd.read_csv(evaluation/'equal_fold_metrics.csv').set_index('model');perseed=pd.read_csv(evaluation/'per_seed_metrics.csv');coverage=pd.read_csv(evaluation/'split_coverage.csv')
    from annotation_workbook_io import write_workbook,read_workbook
    sheets={'范围与口径':[['前两阶段真实候选实验','2026-12-24'],['开发总体','2017-01-03预声明固定100股票，不是全市场'],['训练矩阵','4折×5种子×2变体×2epoch；参考基线仅seed42'],['概率目标','未来五市场日原Dret累计亏损，主AP_loss_5pct'],['时点隔离','selection选轮；后续calibration温度/F2；test只报告'],['关系身份','候选结构，正式接受边0；无公告/Qwen'],['聚合','先每种子指标再四折等权，不平均概率重算AP'],['未知','保留预测，不计为安全负类'],['基线差异','Logit统计摘要；LightGBM840维历史/mask'],['显示数值','工作簿显示四位小数文本；精确可计算数值见同名CSV']]}
    columns=['model','AP_loss_5pct','NLL','Brier_four_bin','ECE_10_bins_loss_5pct','recall_loss_5pct','FNR_loss_5pct','daily_Top10_precision_loss_5pct']
    aliases={'fold':'测试折','model':'模型','seed':'种子','AP_loss_5pct':'至少5%亏损AP','NLL':'四档NLL','Brier_four_bin':'四档Brier',
        'ECE_10_bins_loss_5pct':'5%风险ECE','recall_loss_5pct':'校准阈值召回','FNR_loss_5pct':'校准阈值漏报率','daily_Top10_precision_loss_5pct':'Top10%精度'}
    frames={'四折等权主结果':summary.reset_index()[columns],'逐折逐种子结果':perseed[['fold','seed',*columns]],'预测成员覆盖':coverage}
    for name,frame in frames.items():
        sheets[name]=[[aliases.get(c,c) for c in frame.columns]]
        for values in frame.itertuples(index=False,name=None):
            sheets[name].append(['—' if pd.isna(v) else NAMES.get(v,v) if isinstance(v,str) else f'{v:.4f}' if isinstance(v,float) else str(v) for v in values])
    write_workbook(out/'前两阶段实验结果.xlsx',sheets)
    if read_workbook(out/'前两阶段实验结果.xlsx')!=sheets:raise ValueError('Excel full-cell readback differs')
    folds=doc['folds'];means=perseed.groupby(['fold','model']).mean(numeric_only=True)
    price=float(summary.loc['price_only','AP_loss_5pct']);graph=float(summary.loc['price_graph_no_event','AP_loss_5pct']);delta=graph-price
    ci=next(x for x in doc['bootstrap'] if x['block_sessions']==20)['comparisons']['graph_minus_price']['delta_AP_CI95']
    conclusion=('本轮关系分支的平均AP高于价格分支' if delta>0 else '本轮关系分支未提高平均AP')
    significance=('区间跨越0，不能据此宣称稳定提升。' if ci[0]<=0<=ci[1] else '区间未跨0，但仍仅对应固定100股票的候选开发总体，不可外推为正式全市场结论。')
    text=PREAMBLE+section('前两阶段完成到哪里')
    text+='\\noindent{\\Large\\sffamily 基于多维时序数据融合的短期证券市场风险预测}\\par\n'
    text+='本次在已有真实行情和历史公开持股候选关系上，完成不依赖Qwen的两个风险网络变体。所有结果来自实际CPU优化和保存预测，已独立复算；没有使用合成金融分数、公告向量或第三阶段微调结果。\n'
    text+=table(['已完成对象','实测范围'],[['价格／价格＋候选关系','4折×5种子×2变体＝40次训练'],['训练epoch','每次2轮，共80轮'],['参考基线','4折×Logit／LightGBM，种子42'],['时点关系快照','1836市场日／473个不同快照'],['正式接受边','0；候选身份未自动认证']],align='ll')
    text+='\\subsection*{可以展示的真实结论}\n'
    text+=f'四折等权、先计算每种子指标的价格模型AP为{price:.4f}，价格＋候选关系为{graph:.4f}，差值为{delta:+.4f}。{conclusion}。20日日期配对重采样的95\\%区间为[{ci[0]:+.4f}, {ci[1]:+.4f}]；{significance}\n'
    text+='\\subsection*{这不是“毕设全部实验完成”}\n开发总体固定100只股票，来自2017年1月3日预先声明的股票集合，每日成员沿用原缓存，不按未来存续或结果完整性筛选。市场输入仍含观察代理；持股主体和完整版本尚未独立认证。当前关系邻域只覆盖该100股，不能称全市场传播，也不能称完整三专家已经完成。\n'
    text+='\\newpage\n'+section('任务定义与时间外实验设计')
    text+=r'''主目标保留个股随大盘、行业共同下跌的实际亏损，不减市场、行业、无风险收益或FF3。
\[
R_5=\prod_{k=1}^{5}(1+\mathrm{Dret}_{t+k})-1,
\qquad p_{5\%}=\pi_2+\pi_3.
\]
五日按市场交易日而非个股下五次成交计算。Dret含现金红利效应，上式为该日收益口径的累计／再投资收益，不称严格无再投资持有期收益。
'''
    text+=table(['档位','未来五日累计收益'],[['0','R5 ≥ 0'],['1','−5% < R5 < 0'],['2','−10% < R5 ≤ −5%'],['3','R5 ≤ −10%']],align='ll')
    text+='选择集使用测试年前一年1—8月，校准集为9—12月；边界依实际outcome\\_end执行purge。每变体用五种子平均选择集AP挑两轮中的一轮，温度和F2阈值只在随后校准片拟合，测试结果不挑配置。\n'
    rows=[]
    for fold in folds:
        g=coverage[coverage.fold==fold].set_index('role');rows.append([fold]+[int(g.loc[role,'market_days']) for role in ('train','selection','calibration','test')]+[int(g.loc['test','unknown_outcomes'])])
    text+=table(['折','训练日','选择日','校准日','测试日','未知测试成员'],rows,size='footnotesize')
    text+='未知结果始终有预测，但不作为安全／负类纳入AP、NLL；Top10\\%先对全部预测成员排名，再评已知结果。2024折只覆盖至7月24日。训练集跨折重叠，不能将四折成员数相加为独立样本数。\n'
    text+='\\newpage\n'+section('为什么先价格、再关系，而不是先微调Qwen')
    text+=r'''\begin{center}\begin{tikzpicture}[node distance=10mm,box/.style={draw=Grid,rounded corners=3pt,align=center,text width=42mm,minimum height=13mm,font=\small},a/.style={-{Stealth},draw=Muted}]
\node[box] (input) {个股／市场／行业\\60日历史＋缺失mask};
\node[box,right=of input] (context) {掩码GRU价格上下文\\64＋32＋32＝128维};
\node[box,draw=PriceBlue,below=of context] (price) {价格风险头\\四档softmax};
\node[box,left=of price,draw=GraphOrange] (peer) {同日公司→机构→公司\\去自身的候选peer传播};
\node[box,below=of peer,draw=GraphOrange] (graph) {关系风险头＋可靠性门\\结构可用性／边龄};
\node[box,below=of price] (mix) {概率混合与四档NLL\\无关系时严格价格回退};
\draw[a] (input)--(context);\draw[a] (context)--(price);\draw[a] (context)--(peer);\draw[a] (peer)--(graph);\draw[a] (price)--(mix);\draw[a] (graph)--(mix);
\end{tikzpicture}\end{center}
'''
    text+='三专家设计仍是价格、公告、关系三个风险概率分支。Qwen只是公告专家上游的文本编码／抽取工具，不是独立风险投票专家。价格模型不需要公告；关闭公告时，关系模型仅传播其他公司的价格上下文。两个变体各自联合训练，没有冻结第一个模型再拼装权重。\n'
    text+='当前为独立候选wrapper，保正式图门禁关闭；结构可用性不是机构身份置信，关系年龄为peer权重加权均龄。缺失图时辅助权为0，精确回退价格分支。候选实现还没有完整原生诉讼控制，不能宣称已经复现完整冻结主方法。\n'
    text+='\\newpage\n'+section('主结果：各测试折AP与参考基线')
    pf={v:[float(means.loc[(f,v),'AP_loss_5pct']) for f in folds] for v in VARIANTS};text+=plot(folds,pf)
    rows=[[f]+[number(means.loc[(f,v),'AP_loss_5pct']) for v in ('logit','lightgbm',*VARIANTS)] for f in folds]
    rows.append(['四折等权']+[number(summary.loc[v,'AP_loss_5pct']) for v in ('logit','lightgbm',*VARIANTS)])
    text+=table(['测试折','Logit','LightGBM','价格','价格＋关系'],rows)
    text+='曲线是各折五种子指标均值，不是平均概率后重新计算AP。蓝色圆点为价格，橙色方点为价格＋关系，身份不依排名换色；表格提供精确数值。\n'
    text+='参考基线仅用种子42。LightGBM使用同类个股／市场／行业60日历史和mask共840维；Logit使用末期、滞后、均值、波动与有效率摘要，训练期标准化，故不称其与神经网络使用完全相同的flattened特征。参考基线没有额外公告信息。\n'
    text+='\\newpage\n'+section('实际训练过程：每折五种子平均NLL')
    histories=[];chart_history={}
    for fold in folds:
        chart_history[fold]={}
        for variant in VARIANTS:
            values=[]
            for seed in doc['seeds']:
                h=json.loads((experiments/fold/variant/f'seed_{seed}'/'history.json').read_text());values.append([e['train_NLL'] for e in h])
                for e in h:histories.append({'fold':fold,'variant':variant,'seed':seed,**e})
            chart_history[fold][variant]=np.mean(values,axis=0).tolist()
    text+='\\noindent{}蓝色圆点实线：价格；橙色方点虚线：价格＋候选关系。各子图保持同一指标，纵轴仅局部展示优化变化，不能当作跨折风险规模比较。\n\\begin{center}\n'
    for i,fold in enumerate(folds):text+=learning_chart(fold,chart_history[fold])+('\\par\n' if i%2 else '\\hspace{2mm}\n')
    text+='\\end{center}\n'
    choice_rows=[]
    for fold in folds:
        choices=json.loads((experiments/fold/'selection.json').read_text());choice_rows.append([fold]+[choices[v]['epoch'] for v in VARIANTS])
    text+=table(['折','价格选定轮','关系选定轮'],choice_rows)
    text+='仅进行了预先规定的2轮开发训练；loss下降表示优化实际发生，不证明充分收敛或泛化提升。模型选定轮来自选择集五种子平均AP，不能根据测试表现换轮数。每25个日期批保存可恢复状态及模型／优化器／RNG。\n'
    pd.DataFrame(histories).to_csv(out/'training_history.csv',index=False)
    text+='\\newpage\n'+section('校准与漏报：不只看AP')
    rows=[]
    for name in ('logit','lightgbm',*VARIANTS):
        r=summary.loc[name];rows.append([NAMES[name],number(r.NLL),number(r.Brier_four_bin),number(r.ECE_10_bins_loss_5pct),number(r.recall_loss_5pct),number(r.FNR_loss_5pct)])
    text+=table(['模型','NLL↓','四档Brier↓','ECE↓','召回↑','漏报率↓'],rows,size='footnotesize')
    text+='温度在最终四档混合概率上共同缩放，随后按校准集F2选择绝对预警阈值。NLL、Brier和ECE越低越好，召回与漏报率依该校准阈值报告。阈值不保证测试期全风险捕获；校准后的风险排序可能不同于原始混合，因此原始辅助权的结构界不自动传递到温度缩放后的概率。\n'
    text+=table(['模型','普通亏损AP','至少5% AP','至少10% AP','Top10%精度'],[[NAMES[n],number(summary.loc[n,'AP_loss']),number(summary.loc[n,'AP_loss_5pct']),number(summary.loc[n,'AP_loss_10pct']),number(summary.loc[n,'daily_Top10_precision_loss_5pct'])] for n in ('logit','lightgbm',*VARIANTS)],size='footnotesize')
    text+='三种风险来自同一四档概率，保持普通亏损≥5\\%亏损≥10\\%亏损的嵌套关系。Top10\\%仅为容量指标；全部成员平均p5是预期亏损成员占比，不是指数下跌概率。未知成员不会被自动计作误报或正确安全。\n'
    text+='\\subsection*{关系可用性}\n'
    text+=f"关系模型测试成员的候选图可用比例四折平均为{float(summary.loc['price_graph_no_event','candidate_graph_available_fraction']):.2%}，原始平均图权为{float(summary.loc['price_graph_no_event','raw_mean_graph_weight']):.4f}。".replace('%',r'\%')+'这只是本轮100股票候选结构，不是正式机构身份或全市场图覆盖率。\n'
    text+='\\newpage\n'+section('日期配对区间：提升是否稳定')
    text+='按整日共同抽取股票，使用全部重叠起点的moving blocks。每折抽回原日期数，模型／基线／所有种子共用日期权；先计算每种子AP，再种子均值和四折等权。每个block长度实际1000次重采样。\n'
    cirows=[]
    for boot in doc['bootstrap']:
        for key,label in [('graph_minus_price','关系−价格'),('price_minus_lightgbm','价格−LightGBM'),('graph_minus_lightgbm','关系−LightGBM')]:
            c=boot['comparisons'][key];lo,hi=c['delta_AP_CI95'];cirows.append([boot['block_sessions'],label,f'[{lo:+.4f}, {hi:+.4f}]',c['valid_repeats']])
    text+=table(['block市场日','AP差值','95%区间','有效重复'],cirows,size='footnotesize')
    text+='20日为主分析，5／60日为敏感性，不根据哪个区间更漂亮挑结论。区间包含0时，不称显著提升；即使未含0，也不是因果效应或正式全市场认证。\n'
    text+=f'本轮主比较：{conclusion}，平均差值{delta:+.4f}。{significance}\n'
    text+='\\subsection*{尚未完成的第三阶段}\nQwen基座与QLoRA抽取对照、真实token预算、冻结公告缓存、价格＋公告以及完整三专家尚未执行。正式持股机构／版本证据和全市场邻域仍需闭合。原始数据、逐样本预测、权重与机构ID留在私有目录，本次没有GPU租赁、模型下载或上传。\n'
    text+='\\newpage\n'+section('明日展示的讲述顺序与可复现材料')
    text+='\\subsection*{建议用两分钟讲清楚}\n'
    text+='第一句：我的总体设计是价格、公告、关系三专家，但先验证不依赖大模型的两个分支，Qwen放第三阶段。第二句：前两阶段已在真实数据上完成四折五种子的40次候选训练，预测未来五个市场日累计亏损，不扣大盘共同下跌。第三句：选择、校准、测试分开，并已复核未知成员、概率、温度、阈值和日期配对区间。第四句：按本报告实际数值说明关系是否提高AP；没有提高就明确说未提高，不以训练loss下降替代泛化结果。\n'
    text+='\\subsection*{预期追问}\n为什么不是先微调Qwen？价格和关闭公告的关系传播都不需要文本向量。为什么不直接说三专家完成？公告缓存和完整联合模型未做。为什么只100股？这是预先固定的CPU开发范围，不是正式全A股；成员不是按未来收益筛选。关系身份可靠吗？结构和时点已核，但接受边仍0，身份认证不冒签。为什么两轮？这是固定开发预算，不宣称充分收敛。\n'
    text+='\\subsection*{本机材料}\nPDF、四折／逐种子指标CSV、训练历史CSV、选择轮数、校准参数和bootstrap区间来自独立评价。训练checkpoint、每轮selection、raw-calibration、raw-test、calibrated-test及权重保私有；恢复时先核代码／政策／源／产物SHA，不修改代码后强续旧身份。\n'
    text+='\\noindent\\small 独立评价SHA：\\texttt{'+digest(evaluation/'independent_evaluation.json')[:32]+'}\\par\n'
    text+='\\noindent\\small 训练身份与完整SHA见随附JSON回执；本页不列证券或机构ID。\n\\end{document}\n'
    (out/'前两阶段实验展示.tex').write_text(text)
    notes=f'''前两阶段真实候选实验，2026-12-24
范围：固定100股票，4折，5种子，2变体，每次2epoch；正式图接受边0；无公告/Qwen。
价格 AP={price:.6f}；价格+候选关系 AP={graph:.6f}；delta={delta:+.6f}。
20日配对95%区间={ci}。{conclusion}。{significance}
PDF为展示说明，不是PPT，也不替代原开题报告。
模型和逐样本预测保私有；本包仅聚合结果、图表源码和讲述说明，不上传云端。
'''
    (out/'展示要点.txt').write_text(notes)
    buildlogs=[]
    for attempt in (1,2):
        run=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','前两阶段实验展示.tex'],cwd=out,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/f'compile_{attempt}.txt').write_text(run.stdout);buildlogs.append({'attempt':attempt,'returncode':run.returncode})
        if run.returncode:raise RuntimeError('XeLaTeX compilation failed; preserve output attempt')
    log=(out/'前两阶段实验展示.log').read_text()
    if 'Missing character:' in log or 'Overfull \\hbox' in log or 'Overfull \\vbox' in log:raise ValueError('PDF glyph/layout issue; inspect saved logs')
    info=subprocess.run(['pdfinfo',str(out/'前两阶段实验展示.pdf')],text=True,stdout=subprocess.PIPE,check=True).stdout
    (out/'pdfinfo.txt').write_text(info)
    pages=int(next(line.split(':')[1] for line in info.splitlines() if line.startswith('Pages:')))
    if pages!=8:raise ValueError('Expected eight presentation pages; inspect layout')
    (out/'previews').mkdir()
    subprocess.run(['pdftoppm','-scale-to','1200','-png',str(out/'前两阶段实验展示.pdf'),str(out/'previews/page')],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    docreceipt={'complete':True,'PDF_pages':pages,'independent_evaluation_sha256':digest(evaluation/'independent_evaluation.json'),
        'builder_sha256':digest(__file__),'compile':buildlogs,'no_missing_glyph_or_overfull_box':True,'visual_review_pending':True,
        'palette_validation_sha256':digest(experiments.parent/'presentation_palette_validation.txt'),'scope':'private_aggregate_presentation_only_no_predictions_or_models'}
    save(out/'presentation_receipt.json',docreceipt)
    allowed=['前两阶段实验展示.pdf','前两阶段实验展示.tex','前两阶段实验结果.xlsx','展示要点.txt','per_seed_metrics.csv','split_coverage.csv','equal_fold_metrics.csv','equal_fold_by_seed.csv','training_history.csv','presentation_receipt.json']
    zip_path=out.parent/f'前两阶段实验展示_20261224_{out.name}.zip'
    if zip_path.exists():raise FileExistsError('Never overwrite delivery ZIP')
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for name in allowed:z.write(out/name,name)
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() or set(z.namelist())!=set(allowed):raise ValueError('Delivery ZIP content mismatch')
        for name in allowed:
            if z.read(name)!=(out/name).read_bytes():raise ValueError('Delivery ZIP bytes mismatch')
    save(out/'delivery_receipt.json',{'complete':True,'zip_sha256':digest(zip_path),'zip_bytes':zip_path.stat().st_size,'zip_members':len(allowed),
        'files_sha256':{name:digest(out/name) for name in allowed},'visual_review_pending':True,'no_upload_performed':True})
    print(json.dumps({'presentation_pages':pages,'zip':str(zip_path),'zip_sha256':digest(zip_path),'visual_review_pending':True}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.workspace,a.evaluation,a.experiments,a.output_dir)
