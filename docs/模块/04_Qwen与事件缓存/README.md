# 04 Qwen与事件缓存

## 职责与状态

Qwen只作为公告上游抽取/编码工具。token、completion-only、规则与adapter文件合同已准备；真实本地模型/分词器/GPU生产尚未验证，不宣称Qwen已训练或风险AP已提升。

## 标准代码

[运行合同](../../../project/scripts/extraction_runtime_contract.py)、[token规则](../../../project/scripts/event_producer_tokens.py)、[adapter/token预检](../../../project/scripts/preflight_extraction_tokens.py)、[本地生产器](../../../project/scripts/local_revised_event_producer.py)、[抽取评价](../../../project/scripts/evaluate_event_extractor.py)、[QLoRA入口](../../../project/scripts/train_qlora.py)、[缓存IO](../../../project/scripts/frozen_event_cache_io.py)。其余文件见[清单](../代码文件清单.json)。

## 输入、输出与依赖

输入已授权原正文/匿名控制、人工监督、实际本地model/tokenizer/adapter/模板；输出预测字段/正文向量、缺失原因和来源绑定。原文/匿名分别编码，正文可用与JSON合法分开，测试Gold不喂风险预测器。模型自报confidence不是证据正确率。

transformers/peft/tokenizers/CUDA等真实依赖单独预检；阅读、合成token测试或文件生成不触发下载/训练。缺资源如实保未完成，不自动安装模型。

## 验证与禁止动作

验证提示/token/证据范围/adapter哈希、completion-only监督、生产与评价一致、超长与源质量降级。真实Qwen须另有执行许可；新v2风险入口加固不把旧Qwen入口认证成可直接运行。禁止发原文/权重/标注到未批准平台，或把Qwen当独立第四风险专家。
