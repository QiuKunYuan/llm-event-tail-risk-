# 一折输入与CPU基线开发试跑

历史记录：2026-12-09。用户最新指出没有授权本地训练；助手此前误把“准备/跑通”扩大为实际CPU训练，属于执行范围错误。当前训练/推理已暂停，此页只保真实发生的产物、日志和方法，不作当前授权或主线验收；不要执行下方历史模型命令。当前仅做[GitHub标注协作](../../标注工作区/README.md)。先前发生的两项处理到**完整2021折候选输入 + 100股票/一种子的真实CPU开发试跑**，不是全市场正式矩阵、主融合模型结果或增益证明。原数值协议、已验源、标签和旧synthetic-only入口未改。

## 1. 完整一折输入已落盘

新目录在仓库外`清洗数据/actual-loss-fold-2021-v1/`。保存真实共享stock/date、market/date、sector/date数组、缺失掩码、时点行业映射、成员结构数组与变换参数，不物化数百万份重复60日窗口，后续可以直接复用。

| 阶段 | 完整观察候选输入成员 | 开发试跑成员（预定100股票） |
|---|---:|---:|
| train | 2,712,689 | 72,600 |
| selection | 645,771 | 15,600 |
| calibration | 337,274 | 7,700 |
| test | 1,158,224 | 24,300 |
| 合计 | 4,853,958 | 120,200 |

完整成员数与此前独立读回的2021折一致。未知结果留在成员数组，只有拟合监督损失时排除未知；不按未来存续、完整收益或缺特征筛预测成员。源行位置、结果端点、四阶段及原源/索引SHA保留。独立核了全折实际outcome_end purge及三模型全部测试成员对应。

股票特征为原Dret、原收盘价、固定log1p成交量/额及掩码。市场特征明确为**本研究按当日有效原Dret计算的等权观察收益代理与有效覆盖率**，不是取某股票的供应商市场列、跨组平均DRETM字段、Rmrf或认证全A股市场收益。行业按当时已经公开且生效的历史变更映射到门类日收益；缺初态、歧义或未知类别保掩码。全折1,411,802/4,853,958成员有可用历史行业映射，不能写成全部行业已补齐。

中位数/标准差只用独立的训练输入历史观测拟合，未用selection/calibration/test；缺失变换后为中性0但掩码false，不能冒充原值0。全量输入缓存不等于全量股票已参与本次模型拟合。

## 2. 先跑可复核的有限真实开发闭环

100股票由2017-01-03当时预测成员的`SHA256(seed, stock)`固定排序选择，在读取未来结果前写入私有名单。不按后来的存续/完整标签挑股票，停止/缺值成员仍按原候选索引保留；这一定义偏向当时已有股票，不代表新上市或科创总体。

三个模型共享同一100股票成员、60日股票/市场/行业信息与掩码。Logit/LightGBM采用840列的显式展平输入，价格GRU使用股票64/市场32/行业32编码；**同信息不等同GRU隐藏表示**。每模型两个开发配置、种子42，selection选配置，calibration拟合共同正四档温度及F2阈值，test只评价。没有事件向量、接受图或人标Gold进入这些基线。

第一版Logit 300迭代未收敛，程序明确失败、没有冒充完成；原v1目录/日志保留。v2显式`--logit-numerical-retry`只将同两种C、同容差的数值迭代上限延至3000，限制CPU/BLAS线程2，不增加选参配置或看测试结果。实际两次收敛用958/1586迭代，树与GRU也已完成；GRU为每配置1轮的开发预算，不是最终训练充分性结论。

## 3. 已验证的开发结果

共同测试成员24,300，已知候选结果21,943、未知2,357。三个模型对全部成员输出有限归一四档概率；unknown不填负类，AP/NLL只评已知子集。独立按源成员/概率导出重算AP，全部一致。

| 模型 | 测试AP（至少5%损失，校准后） | 四档NLL |
|---|---:|---:|
| Logit | 0.193983 | 1.124466 |
| LightGBM | 0.249553 | 1.177385 |
| 价格GRU | 0.221355 | 1.064887 |

AP是排序评价指标，不是预测准确率；例如0.249553不能解释成“准确率24.96%”。这是一次真实候选开发试跑，不是合成结果；也**不是**四折五种子、全股票、重叠移动块CI或主算法提升结论。LightGBM此处排序指标较高而GRU的NLL较低，不能据单个指标宣布整体最佳或论文效果已证实。Daily Top10%在本次预定开发总体内选，不冒称全市场预警容量。

权重、逐样本概率、股票名单和原始数据均保私有；公开仅方法与匿名聚合。

## 4. 实现、恢复和产物

- `build_candidate_fold_cache.py`：检查已有源/标签/四折回执链，建立完整共享缓存和训练期变换；原文件只读。
- `candidate_fold_dataset.py`：mmap/allow_pickle=False加载，逐批取60日历史，日期/类别上下文去重共享；相同信息展平用于表格模型。
- `run_candidate_cpu_baselines.py`：必须显式候选开发开关和冻结的小预算协议；旧训练入口及认证门槛保留。模型边界恢复、GRU batch/optimizer/RNG保存；派生table有SHA，半成品另保不作已完成数据。
- `project/config/candidate_cpu_pilot.json`：候选开发范围与预算独立版本，不改原实验协议。

私有v2在`.thesis-validation/candidate-cpu-baselines-20261209-v2/`，checkpoint complete、active_model=null、三模型报告/权重/预测SHA已核。完整缓存有manifest/checkpoint及共享数组；独立检查在私有`candidate-pilot-independent-check-20261209.json`。v1数值失败不恢复成当前成功版本。

```bash
# 仓库根，已有CPU研究环境；模型/数据均写仓库外
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/admin/workspace/.python-packages:$PWD/project/scripts

# 已完成缓存/模型无需重跑，先核回执。需要恢复相同版本时：
python3 project/scripts/run_candidate_cpu_baselines.py \
  --cache /home/admin/workspace/清洗数据/actual-loss-fold-2021-v1 \
  --protocol project/config/candidate_cpu_pilot.json \
  --output-dir /home/admin/workspace/.thesis-validation/candidate-cpu-baselines-20261209-v2 \
  --candidate-pilot --logit-numerical-retry --resume
```

输入/代码/协议改变后拒绝旧resume，建立新版本/新attempt，不覆盖已验结果。继续正式研究要扩大训练预算/总体/四折五种子、处理人工与接受图、真实独立Qwen/匿名生产、同信息全模态装配及正式优化放行，不能把本开发入口升级成全面认证。

## 5. 用户可以同步标注

先按[200/42新手教学](人工试标从零开始-200与42.md)做A200，第二位独立B42；只填C—L、逐字复制证据，遇歧义待讨论，不标股价涨跌，不让模型代标。程序的第1、2项不等你标完。个人信息暂缓，GPU目前未租未使用。

[唯一接手入口](../交接/实验接手入口.md)记录当前已完成、未完成和真实发布回执。
