# 01 来源与资料核查

## 职责与状态

核授权原包、字段、收益口径、历史身份和数据优先级。当前普通/科创收益已融合并有候选来源证据；不是全部历史身份与终端估值认证。

## 代码与配置

- [原包盘点](../../../project/scripts/audit_delivery_inventory.py)、[来源映射](../../../project/scripts/audit_source_mapping.py)。
- [候选主源融合](../../../project/scripts/merge_candidate_sources.py)：原Dret优先，不用新行情公式悄悄覆盖主标签。
- [文件与哈希工具](../../../project/scripts/validation_io.py)。
- `scripts/prepare_resset.py`、`resset_xlsx_audit.py`为原始整理兼容工具；完整归属见[清单](../代码文件清单.json)。

## 输入与输出

输入为本机授权ZIP/词典和旧来源记录；输出为私有核查、候选来源manifest、原收益/行业/身份序列。已交市场、身份信息不因独立表未定位被称为“完全没有”。原表、版本和例外保留，不用最新名称/上市状态回填历史。

## 依赖与验证

复用标准库/NumPy及已有SQLite只读源。核字段、唯一键、源SHA、日期、缺值与复核范围；已有清洗数据只verify，不重下大包。参见[数据契约](../../数据准备/实际损失数据契约与补证清单.md)。

禁止把内部对齐当供应商认证、未知估值填0/安全/自动-100%、覆盖原ZIP或发布原行情/公告/股东行。私人来源清单只在本地检查视图。
