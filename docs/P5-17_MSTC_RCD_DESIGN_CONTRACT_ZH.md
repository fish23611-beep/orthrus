# P5-17 MSTC-RCD v1 实现合同

基线固定为 `1aea60061500157a1ddfce0540366c18e7755d61`；仅实现代码与合成图 CPU 验收，不开展正式数据训练、真实 TEST 或 GPU 执行。数据集范围仅为 THEIA_E3/E5。

## 固定配置和对照

- A：`mstc_rcd_control.yml` 为与 B 编码器设置相同的成对 Type CE 控制，RCD/TimeGap 均关闭，独立参数。旧 `ablation_no_time.yml` 原样保留并单独做冻结基线回归。
- B：`Type CE + 0.1 * InfoNCE` 训练，Type-only 推理。
- C/D：严格复用 B checkpoint，分别为 Relation-only/Fusion；配置禁止再次进入训练。
- `temperature=0.2`，`K_train=K_eval=4`，融合等权，`semantics_version=rcd_v1`，候选版本 `rcd_sampler_v1`。
- 节点层保留 topk_mean、K=5、include_dst=true、正常 VAL 分位数 q=0.999。

## 编码与状态

冻结基线差异：旧 `ablation_no_time.yml` 为 TimeGap enabled=true、lambda_time=0、scale embedding=false，而 Full/RCD 使用 scale embedding=true。旧 no_time 的 Head 初始化、RNG 和状态路径必须保持原样；结构不匹配的旧 checkpoint 不直接当成成对 A。新增 A 配置用于只改变 RCD 的归因比较，不代表已拥有该配置的正式训练结果。

复用共享三尺度编码器、分位数统计、[8,8,8] 预算、scale embedding 和 gated fusion。真实代码中 short 为不超过 Q50 的历史，medium 为 Q50 到 Q90，long 为大于 Q90 的历史；Q99 留在训练统计中，不是 long 的硬截止。

每个微批先只读编码正例，再把全部有效候选按 `(timestamp,src,dst)` 去重并批量只读编码，正负共享未修改的 HistoryStore。邻居查询维持生产实现的每节点微批最早查询时刻。两次编码均不接收当前关系、当前消息或当前边特征；历史关系特征仍合法使用。所有评分与损失成功后，仅提交一次真实边和候选目录事务。不存在跨微批表征缓存。

候选目录使用逐事件合法前缀维护固定属性、类型、关系端点角色和历史计数，因而不随 DataLoader 批大小改变；它可以登记微批内时间更早的真实事件属性，但这不会把这些事件写入 GNN 历史快照。目录事务在评分结束后统一提交。此区分是候选确定性与现有 snapshot-first 图编码同时成立的合同；并不承诺改变微批大小后图表征或异常分数完全一致。

## 关系方向与候选

THEIA 入库脚本把 EXECUTE/OPEN/READ/RECVFROM/RECVMSG 改为对象→主体，因此对应零基关系 1/2/3/4/5 替换 src；CONNECT/SENDMSG/SENDTO/WRITE/CLONE 替换 dst。CLONE 的对象仍是 subject 类型。

候选必须是时间严格早于当前事件已出现的节点，类型一致，且在此前具有相同关系的相同端点角色。按历史出现次数的 log2 桶距离优先匹配，再用 BLAKE2b(seed,event ID,node ID,版本) 确定排序。节点 ID 只用于去重、索引和确定性排序，不作为兼容性 Head 的直接特征。

排除真实端点、自环，以及当前时刻在已知前缀中出现过的正例。绝不查看后续同刻正例或未来计数。首次出现的被替换端点跳过关系比较，避免“冷正例对热负例”的历史存在性捷径。候选不足时不补重复项，返回 mask 和原因；负候选不写入图或实体目录。

## 损失与验证选择

轻量 MLP 输入 h_src、h_dst、逐元素乘积、绝对差和当前关系 embedding，共享评分正负候选。稳定 logsumexp 计算 InfoNCE；无有效候选样本不进入 RCD 均值。极端 float32 logits 在 float64 中做差，保留反传。

优化目标为所有事件 Type CE 均值加 0.1 倍有效 RCD 样本均值。验证选择采用相同的**全 VAL**两项均值；不把各微批均值简单平均。CSV `loss_joint` 是逐事件表达式，选择器同时读取 `loss_type/loss_rcd/relation_valid` 重建全局目标。成对 A 使用 VAL Type CE；旧 no_time 实际保留零权重 TimeGap Head，选择字段仍为 score_raw，其数值等于 Type CE。

## 分数、参考与缺失

`S_type` 为原逐事件 Type CE。`S_rel=log(1+sum exp((s_neg-s_pos)/0.2))`；无有效候选导出 NaN 和 `relation_valid=false`，不能解释为零异常。

正常 VAL 为唯一校准参考。Type 与 Relation 分开拟合；Relation 先按有效候选数分组，再复用现有 triplet→type_pair→global 层次校准。经验尾概率包括同分数，使用加一平滑；正常 VAL 对自身留一，关系参考在留一后不足两个样本则无效。重新 fit 会清空旧参考。

Fusion 为两个校准分数等权平均，缺关系参考或候选时精确回退 Type 并标记。Relation-only 保留全部事件和节点；缺失关系事件以 `log(N_VAL+1)` 的保守正常参考分辨率上界补值，标记 `relation_imputed`，同时报告事件/节点有效覆盖率。补值不是关系检测证据，不能据此声称 C 与 A 完全可比。

每套原始事件分数一次导出三种模式；每种模式独立聚合正常 VAL 节点并确定阈值。B/C/D 训练路径一致、推理产物路径区分，结构化 checkpoint 记录训练与采样身份；A 不接受 B 参数。RCD 关闭时不构造 Head/目录，不消耗额外 RNG，也不改变旧配置哈希。

## 门禁与科研边界

`PROTOCOL_GATE=PASS`、`DATA_GATE=HOLD`、`NEXT_TRAINING_GATE=HOLD` 保持不变。CPU 功能通过不代表数据准入或检测性能改善。固定语义特征的上游训练语料与污染风险仍需下一阶段按既有门禁核验；本轮未重新审计或更改这些产物。未来真实 TEST 结果只能标记 `EXPLORATORY_CONDITIONAL`，三个 Seed 不代表三个独立攻击场景。
