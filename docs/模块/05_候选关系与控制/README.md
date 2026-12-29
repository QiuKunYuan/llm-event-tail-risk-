# 05 候选关系与控制

## 职责与状态

保公司/证券/机构命名空间、披露版本和可用日期，构造公司—机构—公司消息并去自身。结构候选可传播不等机构主体已认证；正式接受边仍为0。

## 代码与输入输出

[原候选图](../../../project/scripts/build_holdings_candidate_graph.py)、[500股时点图](../../../project/scripts/prepare_expanded_stage12_graphs.py)、[原行独立核验](../../../project/scripts/verify_stage12_relations.py)、[重连/匿名控制](../../../project/scripts/input_transform_controls.py)、[控制校验](../../../project/scripts/validate_input_controls.py)。完整归属见[清单](../代码文件清单.json)。

输入为原股东名单、来源/排名/比例/公开版本和证券映射；输出候选快照、来源账、可用性/年龄和控制。比例为0—1，不二次除100；去目标整对贡献，独享机构没有跨公司peer；重复pair、负年龄和未来来源拒绝。

## 依赖、验证和局限

原SQLite/CSV只读，使用显式版本与SHA。核最新完整名单替换、并列排名、raw id命名空间、历史行业、度数与行业组成控制，不按名称模糊合并机构。500股之外邻居被截掉，不能把当前无稳定增量推成全市场结论。

图诊断渲染不进默认安全回归；需要新图才加载可视化规范。不得自签accepted=true、上传原节点/股东行/图身份或用未来名单回填历史。
