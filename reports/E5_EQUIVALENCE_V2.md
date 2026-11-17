# E5 Golden Reference 等价验收（V2）

Golden：`/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1`。所有新结果位于 `/mnt/datadisk/yby/mstc/artifacts/test_performance_v2_20261117`，没有覆盖原文件。

## 已通过的实际数据验收

- 原版真实 GPU 评分 504,699 条、新版 823,186 条，覆盖早段、最大中段和真实晚段，输出每条记录的全部 CSV 字段均与 Golden 字符串 exact equality；原浮点结果不使用容差。
- 已保存的全部 **14,605,144 条**事件，用冻结分布的新 TEST 校准器重新计算 type、relation、calibration level、validity、imputation score、fusion 等字段，与 Golden 字段逐条 exact equality。
- 从全部 14605144 行事件重新独立计算节点 Top-5，747452 个固定节点的分数与 Golden exact equality；numeric node ID tie break 排名 exact，阈值预测及全部节点指标 exact。
- 全量 endpoint proxy CSV 重新导出，SHA256 与 Golden 完全相同：`3daad9ca508a2c06d5e766707e62e4695ffd2fe39145c7b4873cf86211527166`；事件 proxy 指标 exact。
- 522 个冻结输入（34,625,941,353 字节）完整 SHA256 再核对全部一致。
- 合成 fixture 上，直接加载 `e998634` 原评估器并与新版对照，B/C/D 的全部 event/node CSV、metrics、checkpoint manifest、config、threshold 及 diagnostics JSON 字节完全一致。
- 原校准器 VAL LOO 前后不变；新 TEST 视图拒绝用作 VAL LOO；自环端点 multiplicity、重复分数/tie、极端值、稀疏节点 fallback、时间/提交顺序、native fixed-team、冻结启动器行为有回归测试。

完整节点CSV SHA256：`57fdde08ea0964629be06c50e1595b6a091f64be37a24b0bd203239913f44476`；diagnostics JSON与Golden字节一致。最终native二进制实际调用路径为`src/mstc/_test_rotate/_rcd_native.cpython-310-x86_64-linux-gnu.so`，SHA256为`ee81f67337df2853b696c3f8bdda68a8be1700f56a2b6089e1fb1c5b0a4046d2`，实际执行12367070834个四消息向量组，包含额外profiler微批，证明未回退旧实现。

最终回归：**195 passed，2 warnings，37.40秒，真实退出码0**。证据：`regression_final.log`、`regression_final.json`。两条warning为既有PyG依赖提示。

## 适用范围

本轮没有重新执行全量 14605144 条 GNN forward，因此没有“新版全量重新评分 CSV 的 SHA256”这一证据，不能把全量已保存 raw 分数的校准验收冒充全量 GNN 重新评分。全量 GNN 路径的证据为有界真实评分逐字段对照 + 原模型浮点实现未改、native整数实现经摘要/Top-K/事务精确对照 + prefix replay 等价回归。

图历史/候选状态的 score-vs-replay 精确比较由现有回归覆盖；本轮没有宣称对原四小时进程已经消失的内存状态做过全量逐字节比较。新版完整节点 CSV 和 diagnostics JSON 从全部已保存事件重新构建后，均与 Golden SHA256 exact；不是仅验证 TP/FP/FN/TN。

真实作业命令、环境、日志及 exit_code：各实验子目录。第一次 `long_baseline` 因未初始化 Ground Truth 只读目录而提前失败，保留失败证据；修复依赖后 `long_baseline_r2` 成功。源目录使用原有只读 Ground Truth 子模块路径，性能基准 audit hook 禁止打开标签文件。

## 冻结协议

`L_train=L_type+0.1*L_RCD`、`score_raw=loss_type`、512 微批、原 float32、完整 TRAIN+VAL、因果 score/query/commit 顺序、层次关系校准、VAL LOO、Top-5 mean、q=.999、阈值 `7.4787770767369395` 与 Recall@K 口径均保持。

checkpoint SHA256：`c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8`。

calibrator SHA256：`7f0447ae117acc620cbf5f487ba587f6bd347a569b0486d1c0437a392dee6595`。
