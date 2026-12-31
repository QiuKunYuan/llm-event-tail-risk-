# 06 风险模型与限时执行

## 职责、版本与状态

价格/公告/关系是风险分支，Qwen不是第四个投票模型。冻结主设计用掩码GRU价格上下文；已做的500股候选替代模型为统计MLP+TCN、属性关系注意力及强树。三路方法与两路候选实验不能混为一谈。

## 标准代码

[主设计/掩码](../../../project/scripts/research_model.py)、[候选数值模型](../../../project/scripts/financial_relation_stage12_model.py)、[311维特征](../../../project/scripts/financial_relation_stage12_data.py)、[v1限时执行](../../../project/scripts/run_financial_relation_segment.py)、[v1断点训练](../../../project/scripts/financial_relation_bounded_training.py)。完整归属见[清单](../代码文件清单.json)。

v1已完成40最终run/300epoch及独立评价，原身份保留；[v2入口](../../../project/scripts/run_financial_relation_v2.py)、[执行合同](../../../project/scripts/execution_contract_v2.py)、[事务checkpoint](../../../project/scripts/checkpoint_store_v2.py)和[特征名称/单位合同](特征合同311.json)单独加固。v2只支持新的candidate500神经限时段/纯preflight，需新v2 common/记录/目录，不是完整全市场/树/Qwen编排，也不硬接旧common/checkpoint身份。本轮只用fixture验证v2，没有重新训练。

## 输入输出与学习方式

输入为过去311维统计、20日8通道/掩码和候选peer；模型输出四档概率。损失为四档NLL+0.5主风险BCE，AdamW/clip/有限验证早停；同轮五seed平均选epoch，不单seed各挑最好。参数选择只用selection，所有折/模型先锁定才cal/test。

强树和神经共享来源/标签/成员/时点，但张量/特征表达不同，不能把信息增多自动归因算法创新。属性关系只是ADGAT启发适配，不是精确复现；神经仍弱于强树。

## 验证与禁止动作

用无optimizer-step合成张量核掩码、概率嵌套、去自身、缺图回退及梯度；用小fixture核记录/argv/cwd/锁后拒绝、依赖变化和事务恢复。480秒是软预算，结束当前安全单元再保存，incomplete不算完成。

本轮不新训练，不租GPU、不下载模型、不改旧预算刷test。用户2026-12-31只要求代码和可发布模型，不上传数据；[最终模型目录](../../../models/README.md)整理本次已完成的40神经模型及12套树模型，提供冻结配置/温度与逐文件SHA，不包含训练数据或优化器断点，也不授予执行许可。全市场需流式特征与稀疏邻域，现有500股实现不是可把常量改成5817就运行的全市场框架。
