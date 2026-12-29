# 07 独立评价与统计

## 职责与状态

独立核保存预测、原成员、unknown、校准和日期依赖。最新500股结果已核验；主AP点值较旧树微增但CI跨0，神经仍弱，关系没有稳定增量证据。历史窗已观察，不是新的前瞻确认。

## 代码与输入输出

[v1指标与核验](../../../project/scripts/evaluate_stage12_results.py)、[金融关系分段核验](../../../project/scripts/evaluate_financial_relation_segments.py)、[温度校准](../../../project/scripts/probability_calibration.py)、[选择结果核验](../../../project/scripts/verify_optimized_selection.py)。v2评价合同和空集合处理独立版本化，完整归属见[清单](../代码文件清单.json)。

输入为保存的原/校准概率、源成员、锁和校准片；输出指标与配对CI。原预测/证券ID留私有，公开只保允许的聚合。

## 指标与合同

主AP为未来五日至少5%损失，另报AUC、NLL/Brier、ECE、F2阈值精度/召回/FNR。AP不是准确率，ROC-AUC也不是准确率。未知不当负类；全unknown/空集合指标未定义应为None，仍保覆盖和概率汇总。

先每seed指标后四折等权，不以平均概率替代；整日期配对重叠移动块20日主、5/60敏感、1000次。同日期公司/模型/seed共享重采样；完整矩阵、identity/scope/block/fold/数组长度必须核齐，不能写死验收数量。

## 验证与禁止动作

用小fixture核缺seed、重复模型、错误scope、少replicate、缺失锁、未来校准和全unknown。已有结果仅保存产物复核，不加载模型重预测或重新拟合。

公开聚合见[结果聚合20261229](结果聚合20261229.json)；本机最新Excel/CSV/CI包以唯一交接和私有SHA回执定位。不得挑最好年度/块长、拿validation和test相减，或把一次点值提高包装成稳定超越。
