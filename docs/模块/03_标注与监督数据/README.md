# 03 标注与监督数据

## 职责与状态

将公告方向、原因与逐字证据分开标注；保来源、版本与人工/助手修订身份。1500主框/300复标和v5源修复已统一，技术候选1496按799/199/498划分；不因此成为独立盲标Gold。

## 代码、规则与资料

[标注校验](../../../project/scripts/annotation_validation.py)、[Excel IO](../../../project/scripts/annotation_workbook_io.py)、[源文本核查](../../../project/scripts/audit_annotation_text_sources.py)、[候选数据准备](../../../project/scripts/prepare_extraction_dataset.py)、[SFT文件转换](../../../project/scripts/build_sft_dataset.py)。完整归属见[清单](../代码文件清单.json)。

[公开协作区](../../../标注工作区/README.md)只含指定200A/42B；[当前A规则](../../../标注工作区/当前标注规则.json)不等旧v1规范。源全文、其余答案/裁决与旧逐行交接在本机私有目录。

## 输入输出与验证

输入锁定成员、原源版本、人标/确认与规则；输出候选JSONL、工作簿、来源/时间划分及评价数据。不能把未决/缺原文填“不明确”，不能把B重复加为训练新样本。

核原成员/顺序/源字段、逐字证据、规则版本、来源修订与时间隔离。格式通过不等语义正确、已填不等Gold；统一后42相同不报告独立一致率。不要重标整表、覆盖用户原稿或将全量文本/答案推Git。
