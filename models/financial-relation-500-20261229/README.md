# 金融关系500股实验：锁定最终模型

版本：2026-12-29完成的历史候选实验；2026-12-31按用户模型发布指令整理。**没有在本轮重训、加载pickle或运行预测。** 原始数据、图身份、完整标注、预测矩阵和优化器断点不包含在内。

## 内容

| 模型 | 逻辑模型数 | 权重文件数 | 文件布局 |
|---|---:|---:|---|
| 统计MLP＋TCN价格分支 | 20 | 20 | `<fold>/price/seed_<seed>.pt` |
| 属性关系注意力分支 | 20 | 20 | `<fold>/relation/seed_<seed>.pt` |
| LightGBM价格多分类 | 4 | 4 | `<fold>/tree_price_multiclass/multiclass.txt` |
| LightGBM价格风险链 | 4 | 12 | `<fold>/tree_price_factorized/{p5,q0,q3}.txt` |
| LightGBM关系风险链 | 4 | 12 | `<fold>/tree_relation_factorized/{p5,q0,q3}.txt` |

共52个逻辑模型、68个权重文件，78,272,043字节（约78.27MB）。最大单文件6,943,520字节，均可使用普通Git，不需要LFS或新增付费容量。

折为`2021`、`2022`、`2023`、`2024-partial`；神经种子为42、2024、7、123、3407，树种子42。神经按同一折/分支的五种子selection均值选共同epoch，不重新按测试指标挑权重。2021/2023选epoch1，2022/2024-partial选epoch5。

## 来源与文件校验

[manifest.json](manifest.json)记录每个模型的配置、冻结温度、源模型SHA和每个权重文件的大小/SHA。原独立结果SHA为`5a478a9e6039df01d7c76cfe7f71763a8941e9d060c6c77979ecd7464bcef58f`；发布模型对应这次已完成实验，不是新训练结果。

- `.pt`是原selected-epoch `state_dict`的逐字节副本。通过完成group/final报告双重SHA核验，并静态核Torch ZIP成员和pickle globals，确认没有额外数据附件；没有反序列化或执行pickle。它不是包含优化器/RNG/训练状态的checkpoint。
- `.txt`是从原SHA已核的joblib中**静态、按pickle Unicode字段长度提取的原LightGBM Booster文本**，保留该字段UTF-8字节。没有`joblib.load`、重新拟合或重新预测。原joblib包装不上传，避免绑定Python类和不必要的pickle反序列化风险。
- `p5/q0/q3`顺序与原`FactorizedTrees.models`一致：主5%损失概率、未达5%损失条件下非亏损概率、已达5%损失条件下至少10%损失概率。组合四档为`[(1-p5)*q0,(1-p5)*(1-q0),p5*(1-q3),p5*q3]`。

发布门禁固定此manifest的SHA，并逐文件核路径/内容SHA；它不是放开所有`.pt`或`models/`下的文件。

## 使用边界

神经实现见[FinancialSpillover](../../project/scripts/financial_relation_stage12_model.py)，输入/特征合同见[模型模块](../../docs/模块/06_风险模型与限时执行/README.md)。神经输入为311维统计、20日8通道序列/掩码，关系分支另需候选peer；树价格输入311维，关系输入380维。四档收益风险、unknown和时间切分沿用原研究合同。

`.pt`只应以`torch.load(..., map_location='cpu', weights_only=True)`读取；不要关闭安全加载或自动执行陌生pickle。树文本可由LightGBM原生Booster读取，但本轮没有执行该加载或运行输出等价测试，字节提取核验不冒称重新验证了数值预测。

manifest中的temperature是原calibration期已冻结的正温度，作用于完整四档概率；`calibration_quality_verified=false`仍保原边界，不称正式校准认证。输入数据、图/成员身份和训练期归一化缓存未发布，使用者须依法准备相同合同的输入；此权重包不是下载即可交易的系统。

这是固定2017 asof抽样500股的历史开发结果。关系方法为ADGAT启发任务适配，不是精确复现；神经仍低于强树，没有稳定关系增量证据。未包含真实Qwen/公告分支、全市场训练或正式图认证。模型发布不扩大原模型执行许可。
