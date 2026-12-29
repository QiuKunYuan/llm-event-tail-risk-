# 02 五日标签索引与缓存

## 职责与状态

从原日收益构造未来五个市场日四档实际损失，建立当时预测成员、unknown和时间外划分。四折数值缓存已落盘；最新缓存出现过5817个历史代码，不等每日上市池已完全认证。

## 标准代码

[目标定义](../../../project/scripts/loss_targets.py)、[公开时点](../../../project/scripts/point_in_time.py)、[候选panel](../../../project/scripts/build_loss_panel.py)、[索引](../../../project/scripts/build_loss_index.py)、[独立核验](../../../project/scripts/verify_loss_index.py)、[四折缓存](../../../project/scripts/build_candidate_fold_cache.py)、[批次合同](../../../project/scripts/risk_batch_contract.py)。全部文件见[清单](../代码文件清单.json)。

## 输入输出与关键合同

输入原Dret、市场日历、asof身份/行业和原报价；输出标签/成员/结果结束日、四折共享NPY与manifest。R5=product(1+Dret)-1，不扣市场/行业/因子；低风险不是保证无风险。预测成员不按未来结果完整性或存续筛选，unknown=-1与监督mask分开。

训练归一化只用train输入；selection、calibration和test按实际outcome_end purge。股票60日历史不能偷换成60次有效成交。市场是明确的观察代理，不冒称已认证指数。

## 验证与边界

核原成员、标签、日期、未来信息、数组形状/有限性/缺失、训练统计和SHA。缓存只读，生成新版本，别移动旧身份。全市场宽特征与关系图需流式/稀疏化，本轮不把500直接改成5817训练。不得发布原NPY、源spool或逐公司例外。
