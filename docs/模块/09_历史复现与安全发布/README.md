# 09 历史复现与安全发布

## 职责与状态

保旧目标/索引/小跑/失败与停止记录，明确其发生时间和适用范围；只归档允许公开的源码、文档、合成测试、聚合和指定200A/42B协作材料。过去错误执行不成为今后许可。

## 代码与配置

[执行策略](../../../project/scripts/model_execution_policy.py)、[v1训练记录](../../../project/scripts/training_journal.py)、[hook](../../../project/scripts/training_journal_hook.py)、[安全回归](../../../project/scripts/run_safe_regression.py)、[公开白名单核验](../../../project/scripts/publication_guard.py)。完整归属见[清单](../代码文件清单.json)。

旧`build_labels`/`build_tail_risk_labels`、旧FF3数据与reports保历史，不作当前五日实际损失标签。本机许可策略保原SHA但不随公开clone追踪，公开只有默认关闭example；例子、记录、Git操作和测试通过都不是许可。

## 输入输出与依赖

输入为已填训练声明、代码/输入SHA、现有产物、暂存/待推文件；输出前置校验、私有日志、测试与发布回执。Git不读取私钥/Token，不改永久remote或容器框架。

## 验证与发布边界

训练/拟合入口自己核验记录与生命周期，不只靠Bash hook；源变、错argv/cwd、锁后拟合立即拒绝。安全测试以显式清单与隔离fixture运行，含拟合/optimizer.step、真实Qwen/GPU、网络和渲染者不混入默认集。

暂存和拟推提交逐文件白名单审查，不git add .、不force。真实SSH/认证/分支关系通过后普通推送，独立ls-remote确认ref=commit。当前用户目标为git@github.com:QiuKunYuan/llm-event-tail-risk-.git；本地commit不冒充远端发布。

不发布原数据/匿名正文、全量标注/裁决、图身份、逐样本预测或训练声明；凭据始终禁止发布。用户2026-12-31最新要求不上传数据、可发布模型则推送，取代本轮全量资料计划。仅新增[已核最终模型](../../../models/README.md)例外：40神经state_dict及12套树模型，manifest与每个权重路径/内容SHA固定，不开放其它数据/断点或因已暂存而放行研究资料。模型文件均适合普通Git，不用LFS、不新增费用，也不授予训练/推理许可。原件仍实体位于本地`研究资料/`，旧工作区位置仅为恢复兼容链接；旧完整交接在私有基线保留，当前只以唯一接手入口为准。
