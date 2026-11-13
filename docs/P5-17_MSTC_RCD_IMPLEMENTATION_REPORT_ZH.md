# P5-17：MSTC-RCD 完整模型改造与 CPU 验收报告

日期：2026-11-13（Asia/Shanghai）。

本轮完成 RCD 候选生成、共享兼容性 Head、InfoNCE 联合训练、独立关系分数、双视角校准融合及生产流水线接入。最终相关 CPU 测试 **413 项通过、0 项失败**，其中新增 RCD 验收 55 项；合成图 CPU smoke 通过。未读取真实 E3/E5 数据片段，未启动 GPU，未执行完整数据训练或正式 TEST，未推送 GitHub。功能通过不表示检测性能提升或数据准入通过。

## A. Git 状态与保护结果

| 项目 | 结果 |
| --- | --- |
| 仓库 | `/home/yby/mstc/code/orthrus` |
| origin | `git@github.com:fish23611-beep/orthrus.git` |
| 改造前 Commit | `1aea60061500157a1ddfce0540366c18e7755d61` |
| 原基线分支 | `fix/u4090-linux-test-contracts`，仍指向上述基线 |
| 独立实施分支 | `feat/p5-17-mstc-rcd-v1` |
| 模型实施 Commit | `d4770481a31c76e5f616ee66662cf79b667553dc` |
| 最终代码验收 Commit | `221404323e433e97b3fbe6664ddc512c8bf3b14b`，补充已训练 Adam 状态恢复检查 |
| 文档提交 | 本报告随后单独本地提交；完整最终 SHA 见交付回复，也可执行下方命令复核 |
| 工作区 | 起点干净；两个代码提交后干净；本报告提交后再次检查工作区 |
| 基线祖先检查 | PASS，基线为本分支祖先 |
| 推送 | 未执行 push；未改写原分支历史 |

报告所在提交可复核：

```bash
git log -1 --format=%H -- docs/P5-17_MSTC_RCD_IMPLEMENTATION_REPORT_ZH.md
git rev-parse HEAD
git status --porcelain=v1
git rev-parse fix/u4090-linux-test-contracts
git merge-base --is-ancestor 1aea60061500157a1ddfce0540366c18e7755d61 HEAD
```

总交付为 23 个文件，包含以下新增和修改：

- 新配置：`config/experiments/mstc_rcd_control.yml`、`mstc_rcd_aux.yml`、`mstc_rcd_relation.yml`、`mstc_rcd_fusion.yml`。
- 新模块：`src/mstc/rcd_sampler.py`、`rcd_head.py`、`rcd_loss.py`、`rcd_scoring.py`。
- 模型与状态：`src/model.py`、`src/mstc/multiscale_encoder.py`、`src/factory.py`。
- 配置和身份：`src/config.py`、`src/data_utils.py`、`src/mstc/experiment_utils.py`。
- 训练、推理与选择：`src/detection/orthrus_gnn_training.py`、`orthrus_gnn_testing.py`、`checkpoint_policy.py`。
- 校准与节点链：`src/mstc/evaluation_runner.py`。
- 验收：`scripts/smoke_mstc_rcd_cpu.py`、`tests/test_mstc_rcd.py`、`tests/test_experiment_configs.py`。
- 中文文档：本报告及 `docs/P5-17_MSTC_RCD_DESIGN_CONTRACT_ZH.md`。

已审查全部新增文件及 Git diff；`git diff --check`、暂存差异检查、禁止产物类型检查、新增行凭证特征检查均通过。没有提交 `analysis/`、`artifacts/`、`.env.local`、权重、数据库备份、运行日志或数组中间产物。原实验产物没有被读取为训练输入或覆盖；验收输出均写入 `/tmp`。

### 冻结代码与文字描述的差异

1. 原 `ablation_no_time.yml` 的 TimeGap 为 **enabled=true、lambda_time=0**，不是移除 Head；并且 scale embedding=false。原模型初始化、时间状态和零权重 Head 全部保留，并对冻结源码做精确非回归。
2. Full 及本次 RCD 设置 scale embedding=true。因此新增 `mstc_rcd_control.yml` 作为编码器配置与 B 一致、仅 Type CE 的成对 A 控制。它与旧 no_time 属于不同的配置身份；不得把结构不匹配的旧 checkpoint 直接用于成对比较。本轮没有寻找或复用旧权重，也没有训练新的正式 A。
3. 真实多尺度 long 为大于 Q90 的历史，无 Q99 硬截止；Q99 仍保留于 TRAIN 时间统计。未按旧文字假定强加 Q99 截断。
4. 原多尺度 forward 内部自动 insert。本次只拆出 `encode_readonly/commit_history`，默认 forward 行为保持；RCD 两次只读评分结束后统一提交真实历史。
5. 原层次校准已有按事件位置的留一法，复用该逻辑，无需重写。旧 no_time 的选择字段实际仍为 `score_raw`；由于 TimeGap 权重为零，其数值等于 Type CE。成对 A 无 TimeGap Head，直接选 `loss_type`。

## B. 模型架构与生产接入

| 模块 | 实现与边界 |
| --- | --- |
| 多尺度因果表示 | 复用 HistoryStore、MultiScaleNeighborLoader、共享 GNN、short/medium/long、[8,8,8]、gated fusion 和 scale embedding |
| 候选目录 | 真实事件的合法逐事件前缀；仅已见类型、角色、历史次数与固定属性；无 full_data/标签访问 |
| 关系兼容性 | 关系 embedding + h_src、h_dst、乘积和绝对差的轻量共享 MLP；正负批量同 Head |
| 联合训练 | `mean(Type CE) + 0.1 * mean(valid InfoNCE)`；禁用独立 TimeGap 目标 |
| Type Score | 原逐事件 Type CE，不修改数学定义 |
| Relation Score | 正例相对预定义负候选的 logsumexp 兼容性不足分数；不使用负 logit 直接评分 |
| 双视角校准 | 正常 VAL 两套参考，VAL 留一；Relation 先按有效候选数分组，再层次回退 |
| 融合 | 两个校准分数各 0.5；缺关系证据精确回退 Type，并显式标记 |
| 节点决策 | 每个模式独立 topk_mean、K=5、include_dst=true、正常 VAL q=0.999 阈值 |

正例先执行一次只读三尺度编码。全部有效候选按 `(timestamp,src,dst)` 去重，再执行一次批量三尺度编码；邻居查询和每尺度局部图继续按现有实现去重节点、历史事件。没有逐候选重复完整 GNN，没有跨微批历史表示缓存。当前 relation 只进入候选语义、Head 与监督；当前关系、消息和边特征均不传入当前节点编码。历史边关系特征按原规则使用。

候选目录和 HistoryStore 分工明确：目录可登记微批内时间更早的真实事件固定属性，保证事件级候选不随 DataLoader 划分改变；GNN 始终查询当前微批提交之前的图快照，并保留每节点采用微批最早查询时刻的规则。目录采用写时复制事务，评分成功后和真实图一同提交。已测试 Head 故障不会提前提交目录或真实图。

### A/B/C/D 配置与参数身份

| 模式 | 配置 | 训练 | 推理与参数 |
| --- | --- | --- | --- |
| A | mstc_rcd_control.yml | Type CE | Type-only；独立参数，与 B 编码器结构对齐 |
| B | mstc_rcd_aux.yml | Type CE + 0.1 RCD | Type-only；唯一 RCD 训练配置 |
| C | mstc_rcd_relation.yml | 禁止重复训练 | Relation-only；加载 B checkpoint |
| D | mstc_rcd_fusion.yml | 禁止重复训练 | Fusion；加载 B checkpoint |

B/C/D 的训练路径哈希一致，评分路径按模式区分；C/D 在训练入口读取数据前即拒绝执行。独立推理使用现有统一实验入口的 `--checkpoint` 参数指定 B 权重。校准一套原始事件分数即可导出全部三模式，无需为 C/D 再训练或 replay。

结构化 checkpoint 记录 `rcd_v1`、beta、temperature、K、seed、采样策略/版本及 checkpoint_group；不匹配的训练或候选合同拒绝加载。历史图和目录按原协议不写入权重，恢复后 reset→TRAIN replay→VAL→后续流。模型权重、Adam 已训练的 step/一阶矩/二阶矩、参数组和 epoch 均验证恢复。

RCD Head 在独立 CPU RNG 上初始化，采样使用摘要，无全局随机数消耗；关闭 RCD 不构造 Head/目录，默认 RCD 配置块不进入旧配置哈希。旧 no_time 与冻结模型逐参数、RNG、损失、梯度、更新及 last_seen 精确一致。成对 A/B 的共享编码器和 Type Head 初始参数及后续 RNG 也精确一致。

## C. 关键算法合同

### THEIA 实际方向

已核对 `src/config.py` 的 edge_reversed/rel2id 和 THEIA_E3/E5 入库代码：

| 行为 | 行为主体/对象 | 内部 src→dst | 替换端 |
| --- | --- | --- | --- |
| EXECUTE、OPEN、READ | 进程执行/打开/读取对象 | 对象→主体 | src |
| RECVFROM、RECVMSG | 主体接收网络对象 | 对象→主体 | src |
| CONNECT、SENDMSG、SENDTO、WRITE | 主体操作对象 | 主体→对象 | dst |
| CLONE | 主体克隆另一个 subject | 主体→subject 对象 | dst |

关系零基索引 1/2/3/4/5 替换 src，其余替换 dst。当前关系保持不变，被替换节点必须同类型，并历史已具有同关系同端点角色。

### 合法性、确定性与捷径控制

- 目录仅消费严格递增 `(timestamp,event ID)` 的真实事件。训练由正常 TRAIN 建立；推理随合法历史 replay 和后续真实流更新；无未来统计、攻击标签或全量实体扫描。
- 候选实体首次出现时间必须严格早于事件。使用该节点在相应端点角色首次可见的固定语义特征，不在未来表中查询未知实体属性。
- 先按历史次数 `floor(log2(max(1,count)))` 桶距离匹配，再按 BLAKE2b(版本、seed、event ID、node ID) 排序；无 Python 内置 hash。
- 排除当前真实端点、自环、同刻已知前缀中的正例。后续尚未出现的同刻正例不是合法已知信息，不能向未来查看以消除它们；因此仍有候选假阴性风险。
- 冷启动被替换目标跳过 RCD，原因 `cold_start_target`，降低“无历史正例对有历史负例”的捷径。其它候选缺失使用 `insufficient_type_role_history/no_visible_type_role_candidate`。
- 不重复补足 K；有效数可为 0..4。全部候选仅用于只读计算，永远不加入图或目录。
- 实测固定 seed、跨 checkpoint、跨评分模式、不同 batch size、真实 DataLoader workers=0/2 均得到相同候选。**未承诺不同微批大小的图表征和分数相同**，后者仍遵守原 snapshot-first 规则。

节点 ID 不直接进入 Head，但固定语义和历史结构仍可能间接携带身份；活跃度是前缀累计次数，不等于精确的近期事件强度。以上控制只能减轻捷径，不能证明它完全消失。

### InfoNCE、分数与校准

```text
L_contrast = mean_valid(logsumexp([0, (s_neg-s_pos)/0.2], with mask))
L_total = mean(L_type) + 0.1 * L_contrast
S_type(e) = Type CE(e)
S_rel(e) = logsumexp([0, (s_neg-s_pos)/0.2], with mask)
S_fused(e) = 0.5 * Type_calibrated(e) + 0.5 * Relation_calibrated(e)
```

极端 logits 在 float64 中做差和 logsumexp；反传仍进入 float32 编码器和 Head。无有效候选时损失贡献为可微零；关系证据导出为 NaN 并标记 false，NaN 仅表示缺失分数，不参与损失、均值或校准。

checkpoint 最小化全正常 VAL 的 `mean(Type CE)+beta*mean(valid RCD)`。CSV `loss_joint` 是逐事件表达式，选择器同时读 Type、RCD 和 mask 重建全局目标，避免简单平均微批有效样本均值导致权重漂移。B/C/D 选择相同目标，不读取 TEST 指标。

校准只拟合正常 VAL：经验尾概率使用包含同分数的 `>=` 计数和加一平滑；正常 VAL 留一剔除当前事件恰好一次。Relation 按有效候选数分组，组内再采用现有 triplet→type_pair→global 回退。留一后至少两个关系参考样本；不足、未见候选数或候选缺失均视为关系校准无效。重新 fit 清除旧分布。标签字段不参与计算。

Fusion 缺证据时精确使用 Type 校准分数，标记 `fusion_fallback`。Relation-only 为保留全部合法评价节点，缺证据事件使用 `log(N_VAL+1)` 的保守参考分辨率上界补值并标记 `relation_imputed`；同时保留原关系有效标记，报告事件和节点覆盖率。该补值不是检测证据，可能显著增加 FP，**不能把 C 的补值后全量指标或覆盖子集指标解释成与 A 完全可比的独立关系能力**。

### 产物 schema

原事件字段继续保留；RCD 增加 `score_relation`、`relation_valid`、`loss_rcd`、`loss_joint`、`candidate_count`、`candidate_ids`、`candidate_missing_reason`、sampler 版本/seed、temperature、score_mode。每窗口 JSON 汇总全部批次的覆盖率、有效数量、匹配率、冷启动率、重复/碰撞率及耗时。

双视角输出包括原始字段、两路校准分数、`relation_calibration_valid`、各路回退层级、fallback/imputed 标记。`type/`、`relation/`、`fusion/` 各自输出事件 CSV、节点分数 CSV 和独立 `node_threshold.json`；选定模式同时写兼容旧评估入口的根目录文件。

## D. CPU 验收结果

环境：Python 3.10.19、PyTorch 2.4.1+cu124、PyG 2.8.0.post1。命令均显式屏蔽 GPU；实际只执行 CPU 张量计算。没有运行全仓无关测试或完整 P5-16 协议审计。

### 执行命令

最终相关套件命令（413 PASS、0 FAIL，5.96 秒；18 条既有依赖/Profiler 弃用警告）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/yby/mstc/envs/mstc-pids/bin/python -m pytest -q \
  tests/test_mstc_rcd.py \
  tests/test_multiscale_encoder.py tests/test_multiscale_pipeline_integration.py \
  tests/test_multiscale_sampler.py tests/test_no_future_leakage.py \
  tests/test_history_state.py tests/test_final_temporal_semantics.py \
  tests/test_checkpoint_policy.py tests/test_checkpoint_resume.py \
  tests/test_experiment_configs.py tests/test_calibration.py \
  tests/test_calibration_runner.py tests/test_mstc_evaluation_calibration_adapter.py \
  tests/test_mstc_node_evaluation.py tests/test_epoch_selection.py \
  tests/test_test_replay_protocol.py tests/test_val_test_data_flow.py \
  tests/test_e2e_smoke_synthetic.py tests/test_artifact_paths.py \
  tests/test_run_metadata.py tests/test_environment_dump.py \
  tests/test_run_experiment.py tests/test_time_statistics_lifecycle.py \
  tests/test_runtime_profiler.py
```

独立 smoke 与默认 64 维成本对照：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/yby/mstc/envs/mstc-pids/bin/python scripts/smoke_mstc_rcd_cpu.py \
  --output /tmp/p5-17-rcd-cpu-final

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/yby/mstc/envs/mstc-pids/bin/python scripts/smoke_mstc_rcd_cpu.py \
  --output /tmp/p5-17-profile --profile-mode no_time

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/yby/mstc/envs/mstc-pids/bin/python scripts/smoke_mstc_rcd_cpu.py \
  --output /tmp/p5-17-profile --profile-mode rcd
```

下面各项均由 `tests/test_mstc_rcd.py` 上述命令实际执行；需要单项复核可添加 `::测试名`，方向与极端值包含参数化子用例。

| 验收项 | 测试名/证据 | 最终状态 |
| --- | --- | --- |
| 1. 分支与基线 | test_branch_and_immutable_baseline | PASS |
| 2. 关系、类型、角色匹配 | test_candidate_type_role_positive_exclusion_and_unique | PASS |
| 3. THEIA 实际方向 | test_theia_actual_direction，十类关系与两套入库代码 | PASS |
| 4. 真实正例排除 | test_candidate_type_role_positive_exclusion_and_unique | PASS |
| 5. 同刻已知冲突排除 | test_known_same_timestamp_positive_conflict | PASS |
| 6. 活跃度不含未来 | test_prefix_activity_and_future_invisible，逐节点前缀计数精确核对 | PASS |
| 7. 候选可见性 | 同上及 first_t 检查；新增未知实体不进入过去候选 | PASS |
| 8. snapshot-first | test_snapshot_first_and_negative_never_inserted | PASS |
| 9. 负例不写历史 | 同上；两次只读查询快照完全一致，真实边只 insert 一次 | PASS |
| 10. seed 可重复 | test_sampler_does_not_consume_global_rng 及跨批测试 | PASS |
| 11. VAL 跨 checkpoint 稳定 | test_checkpoint_restore_shared_modes_and_fixed_val_candidates | PASS |
| 12. batch size/workers 稳定 | test_candidates_independent_of_batch_size_workers_and_global_rng、test_real_dataloader_worker_counts_preserve_candidates | PASS |
| 13. 缺候选与 mask | test_first_interaction_and_missing_masks、test_new_target_with_populated_pool_skips_cold_start_shortcut | PASS |
| 14. 极端 logits | test_masked_infonce_extreme_logits_and_zero_candidate，最高 3e38 | PASS |
| 15. RCD 到共享 GNN 梯度 | test_rcd_only_gradients_reach_shared_encoder_and_head，仅反传 RCD 损失 | PASS |
| 16. RCD 到 Head 梯度 | 同上；Type Head 无梯度，排除 Type CE 伪证据 | PASS |
| 17. no_time 精确非回归 | test_disabled_rcd_exact_no_time_frozen_commit_regression，原配置与成对 A 两条路径 | PASS |
| 18. checkpoint 恢复 | test_checkpoint_restore_shared_modes_and_fixed_val_candidates、独立 smoke 的已训练 Adam 恢复 | PASS |
| 19. Relation 异常方向 | test_relation_score_direction_and_mathematical_definition | PASS |
| 20. Fusion fallback | test_calibration_loo_ties_tiny_unseen_and_missing、候选数参考不足测试 | PASS |
| 21. 校准与标签隔离 | test_calibration_reference_isolated_from_query_scores_and_labels | PASS |
| 22. 独立阈值/全节点 | test_three_modes_thresholds_independent_and_all_nodes_preserved | PASS |
| 23. CPU 完整反传 | test_real_cpu_complete_smoke_and_no_cuda、test_default_dimension_model_cpu_forward_backward | PASS |
| 当前关系不进编码器 | test_current_relation_not_passed_to_encoder、test_encoder_fetches_only_history_events_and_unknown_relations_fallback | PASS |
| A/B 参数和 RNG 对齐 | test_paired_a_and_b_share_encoder_type_initialization_and_rng | PASS |
| A 不能加载 B | test_a_control_rejects_b_parameters | PASS |
| C/D 禁止训练/共享路径 | test_c_d_training_rejected_before_data_access、test_config_shared_training_paths_and_isolated_scoring | PASS |
| 生产训练梯度诊断 | test_production_training_loop_logs_gradients | PASS |
| 生产逐事件导出 | test_production_event_csv_exports_all_rcd_evidence | PASS |
| 三模式节点产物 | test_production_evaluation_writes_three_independent_node_artifacts | PASS |
| 故障不提前提交历史 | test_failed_head_leaves_true_history_and_catalogue_unmodified | PASS |
| 旧 checkpoint 配置哈希 | test_disabled_rcd_preserves_legacy_checkpoint_config_hash | PASS |
| 重新校准清空旧参考 | test_refit_discards_old_relation_reference | PASS |

### 实际出现的失败与修复

- 初轮快照测试把 history_state_dict 的整数元数据当作 Tensor 调用 clone；改为完整深拷贝和递归逐字段比较，保持“整个历史状态不变”的要求。
- 原配置测试把所有非 baseline YAML 都固定认为 temporal_v2。扩展为仅对三个 RCD 模式严格断言 rcd_v1，其余原配置断言不变；成对 A 仍为 temporal_v2。没有删除测试或降低原语义要求。
- 加入冷启动跳过后，当前关系隔离测试假定每次必有第二次候选编码，产生列表索引越界；改为分别收集两次正例编码后精确比较，继续断言当前关系不传入编码器。
- 审查中发现重复 fit 可能遗留旧候选数分组参考；已清空旧参考并新增专门回归。
- 旧 no_time 的 Head/scale embedding 差异已通过保留旧配置、增加精确基线回归及成对 A 配置解决；没有悄悄修改旧模型合同。

最终没有失败用例；18 条警告来自已安装 PyG、W&B、Matplotlib 和既有 Profiler 的弃用接口，不影响本轮 CPU 结果。未运行整套仓库所有测试，413 为上述与改动相关的套件数。

### 合成图 smoke 实测

真实 GraphTransformer + 三尺度编码器 + Type Head + RCD Head，36 个正常训练事件、24 个正常验证事件、12 个后续合成查询事件。后续查询只是合成图时间延续，文件名沿用生产 schema 的 test，不是正式 TEST。

| 项目 | 实测 |
| --- | --- |
| 最后训练批 Type CE | 2.1514267921 |
| 最后训练批 RCD Loss | 1.3655522024 |
| Joint Loss | 2.2879820124 |
| 共享 GNN 梯度范数 | 0.3321014274 |
| RCD Head 梯度范数 | 0.1138690005 |
| 参数更新 | PASS |
| 权重、已训练优化器状态和 epoch 恢复 | PASS |
| reset→TRAIN replay→正常 VAL→合成后续查询 | PASS |
| 三模式节点数量 | 均为 9，未删缺关系节点 |
| Type / Relation / Fusion 阈值 | 1.3538275566 / 1.5528669031 / 1.2337014023 |
| GPU / 正式 TEST | 均未执行 |

原始验收依据保留在 `/tmp/p5-17-regression-final.log`、`/tmp/p5-17-smoke-final.log`、`/tmp/p5-17-rcd-cpu-final/smoke_summary.json` 及相应 scores 目录；这些临时日志和权重不进入 Git。

## E. 性能成本与覆盖率

默认 64 维编码器的两个独立 CPU 进程对照，均为相同 36 个合成事件、批大小 4、9 次 Adam 更新、单线程、dropout=0：

| 指标 | 成对 no_time | RCD | 差异 |
| --- | --- | --- | --- |
| 参数量 | 784,857 | 802,554 | +17,697，约 +2.25% |
| 训练耗时 | 0.061586 秒 | 0.125648 秒 | 约 2.04 倍 |
| 进程峰值 RSS | 617.445 MiB | 619.895 MiB | +2.449 MiB |
| 扣除导入后基值的最终 RSS 增量 | 30.563 MiB | 32.668 MiB | +2.105 MiB |
| 候选生成 | 无 | 0.003039 秒 | 新增 |
| 两次共享编码合计 | 原编码路径 | 0.052659 秒 | 已包含正例和批量候选 |
| Head 与稳定对比计算 | 无 | 0.001895 秒 | 新增 |

17,697 个新参数的 float32 参数自身约 0.0675 MiB，连同梯度及两个 Adam 矩约 0.270 MiB；其它增量来自图激活、目录、Python 容器和分配器。以上极小图计时和进程 RSS 有测量噪声，只能证明工程开销存在，不能推算正式 E3/E5 吞吐或显存。

可快速复跑的完整 smoke 使用 8 维真实编码器：新增 3,361 参数，总参数 10,294；本次训练约 0.082511 秒，成对控制约 0.036497 秒，约 2.26 倍；峰值 RSS 604.160 MiB。默认 64 维完整 forward/backward 已另外通过，未用替身 GNN 替代默认模型验证。

| 候选统计（36 个合成训练事件） | 数值 |
| --- | --- |
| negative coverage | 83.3333% |
| 有效候选总数 / 每事件均数 | 103 / 2.8611 |
| 类型匹配率 | 100% |
| 活跃度 log2 桶精确匹配率 | 83.4951% |
| 冷启动目标比例 | 16.6667% |
| 重复率 / 输出正例碰撞率 | 0% / 0% |
| 缺失/不足原因 | 冷启动跳过 6；候选不足 8；满足 K=4 共 22 |
| 合成正常 VAL / 查询关系校准事件覆盖率 | 均 100% |
| 合成正常 VAL / 查询关系节点覆盖率 | 均 100% |
| 合成正常 VAL / 查询 Fusion fallback | 均 0% |

专门缺失测试的 Fusion fallback 为 25%，并核验未降低 Type 分数和未删除节点；不能用上述合成图 100% 推断真实数据覆盖率。

瓶颈是逐事件对类型/角色池排序、CPU 属性目录，以及额外一套批量候选 GNN 激活。目录的固定属性缓存与节点数增长，图激活随候选并集和邻居覆盖增加。CUDA 尚未执行：潜在风险包括额外显存峰值、CPU/GPU 属性搬运、统计导出的同步、确定性 scatter/索引算子支持和 float64 对比计算成本。既有确定性推理要求的 CUBLAS_WORKSPACE_CONFIG 仍适用；未为加速更改因果性或使用较低精度。

## F. 科研风险、限制与门禁

1. **候选假阴性**：未观察交互不代表恶意，替代节点可能合法；只排除已知前缀冲突，无法无泄漏地排除未来正常交互。
2. **身份与活跃度捷径**：不把 ID 直接送入 Head、进行类型/角色/频率匹配只能缓解；语义向量和邻居结构仍可能编码身份，累计频率不能完全匹配近期活动。
3. **合法首次交互和冷启动**：冷目标跳过关系比较会降低 coverage。首次关系角色、稀有对象及正常创新交互仍可能偏高；Relation-only 保守补值可能增加 FP，需独立解释。
4. **两路相关性**：Type 和 Relation 共享编码器，二者不独立。固定等权只是工程起点，不能宣称互补收益或概率意义。
5. **分布漂移**：关系/候选数分组正常参考可能变稀疏，VAL 到未来流可能漂移；必须监控 fallback、K 分布、角色覆盖和校准层级。
6. **任务与检测不一致**：InfoNCE 训练的是预定义替代任务兼容性，不是攻击分类、精确正常概率或因果干预效果；不能提前承诺攻击节点排序提升。
7. **真实数据与语义特征准入**：本轮只用合成图，未验证真实 TRAIN 是否满足正常性、事件目录和固定语义特征的上游语料来源；旧 Word2Vec/sidecar 的既有风险未被本次代码功能验证消除。必须沿用 P5-16 数据门禁，不能用 CPU PASS 替代数据审查。
8. **旧 checkpoint 复用**：旧 no_time 存在结构配置差异，尚未确认任何旧权重匹配新成对 A。若不匹配必须独立授权训练 A，不能复用 B 或将旧结构差异混入收益。
9. **验证范围**：CUDA、真实数据负候选覆盖、长程目录内存、真实攻击排序与检测指标均未验；本轮没有 MCC/AP/AUROC 改善结论。

门禁原样保持：

```text
PROTOCOL_GATE=PASS
DATA_GATE=HOLD
NEXT_TRAINING_GATE=HOLD
```

本轮没有 TEST 标签训练/校准、TEST 指标选 checkpoint、旧 TEST 调 beta/temperature/K/alpha、修改标签或划分。未来真实 TEST 结果标记 `EXPLORATORY_CONDITIONAL`；三个 Seed 不等于三个独立攻击场景。未解决的问题均为数据准入、CUDA/规模运行和研究有效性待验证，不存在已知未修复的本轮 CPU 功能失败。

## G. P5-18 建议与准入结论

代码具备进入 P5-18 GPU smoke 准备的条件；**当前门禁和授权并未放行实际 GPU 运行或正式训练**。下一阶段建议：

1. 单独授权后，先核验数据门禁与固定语义属性来源，准备仅正常 TRAIN/VAL、最多 2-window 的受控 GPU smoke 入口；现有完整推理入口最终会打开 TEST，不能直接当成仅 TRAIN/VAL smoke 使用。
2. 完成默认维度的 forward/backward、两路梯度、checkpoint/replay、候选稳定性、显存峰值和诊断导出；固定 beta=0.1、temperature=0.2、K=4、alpha=0.5。
3. 在少量正常 TRAIN/VAL 上检查候选缺失、类型/角色与活动匹配、冷启动、关系参考样本数和 fallback，不能以攻击标签调参。
4. 首轮以成对 A 对 B 验证辅助训练；C/D 共用 B 参数，所有分数一次导出，逐模式使用独立正常 VAL 节点阈值。旧 no_time 可以作为另一个保留配置对照，明确其 scale embedding/Head 差异。
5. 仅获单独正式训练授权且数据门禁放行后，再考虑 E3/E5 三 Seed。节点排序重点报告 MCC、AP、AUROC、Precision、Recall、FP、FPR、Recall@100/500/1000/5000，同时报告全节点数、关系 coverage 和补值率。
6. 多尺度消融保持采样/评分固定；采样条件消融保持编码器、训练损失和评分固定；之后才讨论两路融合，防止把三模块收益混为一谈。

未来 GPU 长任务命令交付必须明确普通 SSH / Dev Container / DSW 的运行环境，包含后台启动、PID 保存、日志路径、GPU 监控以及任务结束后的退出码文件检查；不得使用 exit/logout/exec 结束用户 SSH 会话。本报告没有启动 GPU 任务，也没有给出会绕过 HOLD 门禁或误触正式 TEST 的运行命令。

正式训练仍受 DATA_GATE 和 NEXT_TRAINING_GATE=HOLD 阻碍；CPU PASS 仅完成 P5-17 功能验收。
