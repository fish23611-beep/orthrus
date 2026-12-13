# MSTC-PIDS Plan A 论文展示终验

**2026-12-08（北京时间） · Protocol 1 · α = 1.00 × val_max · Figure 2 Rev 3**

完成 24 组逐种子核验、8 组本地 Mean ± SD、8 组 Best Seed 汇总和 Figure 2 三格式输出。共同 UUID 范围复核为 THEIA_E3 699,295 个节点、118 个 GT，THEIA_E5 747,452 个节点、69 个 GT。全程使用 CPU，仅解析归档、计数已有标签、汇总统计和渲染图表。

## 1. 实际数据来源与版本

- 正式数值使用 /mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json 的 table1_main_comparison。本次交付采用 Table 2 编号，历史归档将同一检测对比编为 Table 1，其效率 Table 2 仅用于交叉核对 Figure 2 显存。MSTC-PIDS 冻结主条目为 MSTC-PIDS (Ours, alpha=1.00)，本地其余三种方法使用对应正式条目。未纳入 α=1.05、val_top2、val_top3 的结果。
- 版本与协议依据来自 /mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/ 的 audit_bundle_manifest.json、audit_bundle.txt、tables/FINAL_TABLES_PLAN_A.md 和 server_audit/SERVER_FULL_CONSISTENCY_AUDIT.md。2026-12-01 审计包登记冻结提交 d9d3479ecb02144b5f7647e817f6913b694f6241、FROZEN_FRAMEWORK_SPEC_PLAN_A.json 与 mstc_plan_a_alpha100_final.yml。协议为 train_only，type_label_smoothing=0.0，Plan A 的峰值锚点采用 α=1.00 × val_max。历史工作树 /tmp/orthrus-mstc-phase2-20261122 已不存在，版本依据来自正式审计包。
- ORTHRUS 使用 Native VMO 和选中 epoch 6 的结果。逐种子对照 /mnt/datadisk/yby/mstc/main_comparison/final_unified_comparison.json 及 /mnt/datadisk/yby/mstc/main_comparison/local_seeds/native_orthrus/{dataset}/seed{seed}_summary.json。既有服务器审计记录了 ORTHRUS 的节点 ID 与 UUID ADP 平局规则，最大差约 5.11×10⁻⁹，本次沿用正式归档 ADP。
- VELOX 与 ProvFusion 对照 /mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json、final_unified_comparison.json 和 /mnt/datadisk/yby/baselines/{velox_artifacts,provfusion_artifacts}/exports/{dataset}_seed{seed}_export.npz。VELOX 使用正式导出及其中的已选模型 epoch。ProvFusion 使用 native 分支，即 Group B 原生 FP32、训练集词表，ADP 采用论文 §5.1.3 的投票与视图分数排序。
- MSTC-PIDS 对照 /mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_3seed_gating_forensics.json 的逐种子 variants/val_max_1.00。正式重算记录的 Seed 0 来源为 /mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/{dataset}/seed0-12epoch-20261122/，Seed 1、2 来源为 /mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids/{dataset}/seed{seed}-12epoch/。历史法证记录的选中 epoch 按 Seed 0、1、2 排列，E3 为 12、8、12，E5 为 12、11、10。
- 公共节点来自 /mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache/{dataset}/compact_test.npz。UUID 和 GT 来自 /mnt/datadisk/yby/mstc/artifacts/u4090_{e3|e5}/graph_construction/{dataset}/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/ 中的 node_id_to_uuid.pkl 和 ground_truth_nodes.pkl。已计数 VELOX 和 ProvFusion 的全部 12 份冻结二元标签导出，每份全覆盖公共 UUID。
- 显存坐标与测量范围读取 /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/figure2_verified_source_data.csv。绘图以 /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/generate_figure2_final_rev2.py 为基底。显存交叉核对使用冻结 JSON 的 table2_efficiency_rtx4090、VELOX 六份 timing JSON 和 /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/PLAN_A_SUBMISSION_AUDIT_SUPPLEMENT.md。
- PIDSMaker 的 10 行保留原 best-of-five 口径、原显示精度与 k 单位，ORTHRUS-ano 的两行保留原论文单点口径。原归档另列 PIDSMaker 的校准参考，ORTHRUS 在 E3 和 E5 分别为 4/27（MCC 0.07）、2/3（0.13），VELOX 分别为 10/1（0.28）、2/0（0.17）。斜杠前后为 TP 和 FP。

## 2. Table 2 完整结果

本地所有种子均进入未舍入均值与样本标准差。LaTeX 将本地各单元的均值与 ± SD 分行排版，以便在双栏中阅读。

### THEIA_E3

| Method | Group / statistic | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THREATRACE† | A / Literature, best of 5 | 118 | 701k | — | — | 0.00 | 1.00 | 0.0003* | 0.00 | — | — | 0.10 |
| NODLINK† | A / Literature, best of 5 | 94 | 445k | — | — | 0.00 | 0.80 | 0.0004* | -0.00 | — | — | 0.50 |
| MAGIC† | A / Literature, best of 5 | 74 | 196k | — | — | 0.00 | 0.63 | 0.0008* | -0.00 | — | — | 0.00 |
| FLASH† | A / Literature, best of 5 | 3 | 8k | — | — | 0.00 | 0.03 | 0.0007* | 0.00 | — | — | 0.05 |
| KAIROS† | A / Literature, best of 5 | 2 | 337 | — | — | 0.01 | 0.02 | 0.0088* | 0.00 | — | — | 0.50 |
| ORTHRUS-ano‡ | B / Literature, single result | 8 | 0 | — | — | 1.00 | — | — | 0.26 | — | — | — |
| ORTHRUS | A / Local, mean ± SD | 10.33 ± 0.58 | 44.67 ± 1.15 | 699132.33 ± 1.15 | 107.67 ± 0.58 | 0.1878 ± 0.0045 | 0.0876 ± 0.0049 | 0.1194 ± 0.0054 | 0.1281 ± 0.0051 | 0.7702 ± 0.0090 | 0.0459 ± 0.0191 | 0.5637 ± 0.2551 |
| VELOX | A / Local, mean ± SD | 5.33 ± 9.24 | 152.67 ± 257.51 | 699024.33 ± 257.51 | 112.67 ± 9.24 | 0.0114 ± 0.0198 | 0.0452 ± 0.0783 | 0.0183 ± 0.0316 | 0.0226 ± 0.0392 | 0.8566 ± 0.0187 | 0.0203 ± 0.0320 | 0.1210 ± 0.1976 |
| ProvFusion (Group B FP32) | B / Local, mean ± SD | 83.00 ± 5.29 | 35.67 ± 22.30 | 699141.33 ± 22.30 | 35.00 ± 5.29 | 0.7163 ± 0.1133 | 0.7034 ± 0.0448 | 0.7043 ± 0.0445 | 0.7070 ± 0.0430 | 0.9874 ± 0.0016 | 0.6444 ± 0.0663 | 0.9945 ± 0.0093 |
| MSTC-PIDS (Ours) | A / Local, mean ± SD | 11.67 ± 10.12 | 3.00 ± 3.61 | 699174.00 ± 3.61 | 106.33 ± 10.12 | 0.5382 ± 0.4743 | 0.0989 ± 0.0857 | 0.1666 ± 0.1443 | 0.2301 ± 0.1998 | 0.8535 ± 0.0094 | 0.1804 ± 0.0139 | 0.9532 ± 0.0406 |

### THEIA_E5

| Method | Group / statistic | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THREATRACE† | A / Literature, best of 5 | 64 | 722k | — | — | 0.00 | 0.93 | 0.0002* | -0.01 | — | — | 0.05 |
| NODLINK† | A / Literature, best of 5 | 57 | 273k | — | — | 0.00 | 0.83 | 0.0004* | 0.01 | — | — | 0.00 |
| MAGIC† | A / Literature, best of 5 | 68 | 445k | — | — | 0.00 | 0.99 | 0.0003* | 0.00 | — | — | 1.00 |
| FLASH† | A / Literature, best of 5 | 31 | 311k | — | — | 0.00 | 0.45 | 0.0002* | -0.00 | — | — | 0.02 |
| KAIROS† | A / Literature, best of 5 | 2 | 15 | — | — | 0.12 | 0.03 | 0.0465* | 0.05 | — | — | 0.50 |
| ORTHRUS-ano‡ | B / Literature, single result | 2 | 0 | — | — | 1.00 | — | — | 0.17 | — | — | — |
| ORTHRUS | A / Local, mean ± SD | 0.67 ± 1.15 | 4.33 ± 2.52 | 747378.67 ± 2.52 | 68.33 ± 1.15 | 0.0741 ± 0.1283 | 0.0097 ± 0.0167 | 0.0171 ± 0.0296 | 0.0267 ± 0.0463 | 0.8111 ± 0.0060 | 0.0057 ± 0.0022 | 0.1798 ± 0.0733 |
| VELOX | A / Local, mean ± SD | 2.00 ± 0.00 | 3.33 ± 3.06 | 747379.67 ± 3.06 | 67.00 ± 0.00 | 0.5278 ± 0.4111 | 0.0290 ± 0.0000 | 0.0539 ± 0.0022 | 0.1179 ± 0.0458 | 0.8544 ± 0.0058 | 0.0300 ± 0.0004 | 1.0000 ± 0.0000 |
| ProvFusion (Group B FP32) | B / Local, mean ± SD | 3.67 ± 6.35 | 14.33 ± 20.65 | 747368.67 ± 20.65 | 65.33 ± 6.35 | 0.2292 ± 0.3969 | 0.0531 ± 0.0920 | 0.0863 ± 0.1494 | 0.1103 ± 0.1911 | 0.8324 ± 0.0206 | 0.0503 ± 0.0771 | 0.3577 ± 0.5568 |
| MSTC-PIDS (Ours) | A / Local, mean ± SD | 1.33 ± 2.31 | 8.67 ± 15.01 | 747374.33 ± 15.01 | 67.67 ± 2.31 | 0.3333 ± 0.5774 | 0.0193 ± 0.0335 | 0.0365 ± 0.0633 | 0.0802 ± 0.1390 | 0.8307 ± 0.0106 | 0.0093 ± 0.0109 | 0.3630 ± 0.5526 |

- The shared local TEST UUID universe contains 699,295 nodes and 118 ground-truth positives for THEIA_E3, and 747,452 nodes and 69 ground-truth positives for THEIA_E5.
- Local rows show the arithmetic mean ± sample SD over seeds 0, 1, and 2 (ddof = 1). All seeds enter the aggregate. Undefined seed-level Precision, F1, and MCC follow the frozen zero-substitution convention for aggregation. Table S1 shows the archived undefined entries.
- Group A contains the local training-only comparisons. ProvFusion is the native FP32, training-only cross-paradigm comparison in Group B. MSTC-PIDS recorded zero held-out VAL 50/50 false positives for each of its six runs.
- † Bilot et al. (KDD 2026), PIDSMaker Table 1, reports best-of-five runs on its published benchmark. FP values marked k retain the published precision. * denotes F1 derived in the frozen comparison from the published counts. — denotes an unavailable literature entry.
- ‡ Jiang et al. (USENIX Security 2025), ORTHRUS Table 1, reports a single ORTHRUS-ano result per dataset using full-corpus Word2Vec and test-time K-means.

## 3. 逐种子结果与 Best Seed

### Table S1 全部 24 组

#### THEIA_E3

| Method | Seed | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 0 | 10 | 44 | 699133 | 108 | 0.1852 | 0.0847 | 0.1163 | 0.1252 | 0.7605 | 0.0250 | 0.2808 |
| ORTHRUS | 1 | 10 | 44 | 699133 | 108 | 0.1852 | 0.0847 | 0.1163 | 0.1252 | 0.7785 | 0.0501 | 0.6342 |
| ORTHRUS | 2 | 11 | 46 | 699131 | 107 | 0.1930 | 0.0932 | 0.1257 | 0.1340 | 0.7717 | 0.0626 | 0.7761 |
| VELOX | 0 | 0 | 6 | 699171 | 118 | 0.0000 | 0.0000 | 0.0000 | -3.805e-05 | 0.8462 | 0.0019 | 0.0071 |
| VELOX | 1 | 0 | 2 | 699175 | 118 | 0.0000 | 0.0000 | 0.0000 | -2.197e-05 | 0.8453 | 0.0017 | 0.0069 |
| VELOX | 2 | 16 | 450 | 698727 | 102 | 0.0343 | 0.1356 | 0.0548 | 0.0679 | 0.8782 | 0.0572 | 0.3492 |
| ProvFusion (Group B FP32) | 0 | 77 | 19 | 699158 | 41 | 0.8021 | 0.6525 | 0.7196 | 0.7234 | 0.9892 | 0.5767 | 0.9838 |
| ProvFusion (Group B FP32) | 1 | 87 | 61 | 699116 | 31 | 0.5878 | 0.7373 | 0.6541 | 0.6583 | 0.9868 | 0.7093 | 0.9999 |
| ProvFusion (Group B FP32) | 2 | 85 | 27 | 699150 | 33 | 0.7589 | 0.7203 | 0.7391 | 0.7393 | 0.9862 | 0.6471 | 0.9999 |
| MSTC-PIDS (Ours) | 0 | 18 | 7 | 699170 | 100 | 0.7200 | 0.1525 | 0.2517 | 0.3314 | 0.8594 | 0.1874 | 0.9336 |
| MSTC-PIDS (Ours) | 1 | 0 | 0 | 699177 | 118 | — | 0.0000 | — | — | 0.8427 | 0.1894 | 0.9999 |
| MSTC-PIDS (Ours) | 2 | 17 | 2 | 699175 | 101 | 0.8947 | 0.1441 | 0.2482 | 0.3590 | 0.8582 | 0.1644 | 0.9261 |

#### THEIA_E5

| Method | Seed | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 0 | 2 | 7 | 747376 | 67 | 0.2222 | 0.0290 | 0.0513 | 0.0802 | 0.8080 | 0.0069 | 0.2222 |
| ORTHRUS | 1 | 0 | 4 | 747379 | 69 | 0.0000 | 0.0000 | 0.0000 | -2.223e-05 | 0.8072 | 0.0069 | 0.2222 |
| ORTHRUS | 2 | 0 | 2 | 747381 | 69 | 0.0000 | 0.0000 | 0.0000 | -1.572e-05 | 0.8180 | 0.0032 | 0.0952 |
| VELOX | 0 | 2 | 4 | 747379 | 67 | 0.3333 | 0.0290 | 0.0533 | 0.0983 | 0.8593 | 0.0298 | 1.0000 |
| VELOX | 1 | 2 | 0 | 747383 | 67 | 1.0000 | 0.0290 | 0.0563 | 0.1702 | 0.8480 | 0.0297 | 1.0000 |
| VELOX | 2 | 2 | 6 | 747377 | 67 | 0.2500 | 0.0290 | 0.0519 | 0.0851 | 0.8560 | 0.0305 | 1.0000 |
| ProvFusion (Group B FP32) | 0 | 11 | 5 | 747378 | 58 | 0.6875 | 0.1594 | 0.2588 | 0.3310 | 0.8180 | 0.1393 | 1.0000 |
| ProvFusion (Group B FP32) | 1 | 0 | 38 | 747345 | 69 | 0.0000 | 0.0000 | 0.0000 | -0.0001 | 0.8232 | 0.0070 | 0.0609 |
| ProvFusion (Group B FP32) | 2 | 0 | 0 | 747383 | 69 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8560 | 0.0046 | 0.0121 |
| MSTC-PIDS (Ours) | 0 | 4 | 0 | 747383 | 65 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8417 | 0.0217 | 1.0000 |
| MSTC-PIDS (Ours) | 1 | 0 | 26 | 747357 | 69 | 0.0000 | 0.0000 | — | -0.0001 | 0.8205 | 0.0049 | 0.0769 |
| MSTC-PIDS (Ours) | 2 | 0 | 0 | 747383 | 69 | — | 0.0000 | — | — | 0.8300 | 0.0013 | 0.0121 |

- The shared local TEST UUID universe contains 699,295 nodes and 118 ground-truth positives for THEIA_E3, and 747,452 nodes and 69 ground-truth positives for THEIA_E5.
- — denotes an archived undefined value. The baseline evaluators' reported zeros are preserved.
- AUROC, AUPRC, and attack detection percentage (ADP) follow the frozen evaluations. ADP uses label-free score ordering with deterministic ties.

### Table S2 最高 MCC 种子

#### THEIA_E3

| Method | Seed | Top-MCC Tie Seeds | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 2 | — | 11 | 46 | 699131 | 107 | 0.1930 | 0.0932 | 0.1257 | 0.1340 | 0.7717 | 0.0626 | 0.7761 |
| VELOX | 2 | — | 16 | 450 | 698727 | 102 | 0.0343 | 0.1356 | 0.0548 | 0.0679 | 0.8782 | 0.0572 | 0.3492 |
| ProvFusion (Group B FP32) | 2 | — | 85 | 27 | 699150 | 33 | 0.7589 | 0.7203 | 0.7391 | 0.7393 | 0.9862 | 0.6471 | 0.9999 |
| MSTC-PIDS (Ours) | 2 | — | 17 | 2 | 699175 | 101 | 0.8947 | 0.1441 | 0.2482 | 0.3590 | 0.8582 | 0.1644 | 0.9261 |

#### THEIA_E5

| Method | Seed | Top-MCC Tie Seeds | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 0 | — | 2 | 7 | 747376 | 67 | 0.2222 | 0.0290 | 0.0513 | 0.0802 | 0.8080 | 0.0069 | 0.2222 |
| VELOX | 1 | — | 2 | 0 | 747383 | 67 | 1.0000 | 0.0290 | 0.0563 | 0.1702 | 0.8480 | 0.0297 | 1.0000 |
| ProvFusion (Group B FP32) | 0 | — | 11 | 5 | 747378 | 58 | 0.6875 | 0.1594 | 0.2588 | 0.3310 | 0.8180 | 0.1393 | 1.0000 |
| MSTC-PIDS (Ours) | 0 | — | 4 | 0 | 747383 | 65 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8417 | 0.0217 | 1.0000 |

- Highest unrounded MCC wins among defined values. Exact ties for the highest MCC go to the lowest numeric seed ID. Table S1 gives the full set of runs.

8 组的最高 MCC 均为唯一值。THEIA_E3 的 ORTHRUS Seed 0 与 Seed 1 精确并列于 0.12517558194406303，低于 Seed 2。若最高 MCC 精确并列，取最小种子编号。

## 4. Figure 2 Rev 2 与 Rev 3

| 元素 | Rev 2 | Rev 3 |
| --- | --- | --- |
| 实心点 | Best Seed MCC | 三种子平均 MCC |
| 空心点 | 三种子平均 MCC | Best Seed MCC |
| 方法标注 | Best 在前，Mean 在后 | Mean MCC … (Best …)，引线指向均值点 |
| 同方法连接线 | 较深 | 更细、更浅，连接相同报告显存坐标上的两个 MCC |
| 点状前沿 | Best Seed MCC | 未舍入的三种子平均 MCC |

双面板、DejaVu Serif、各方法的颜色、数据标记形状、24 GiB 参考线和 Reserved 标注均沿用 Rev 2。E3 的 ORTHRUS 两个点距很近，空心方框略放大并使用透明内部，让两个原坐标都可辨认。E5 的 91.1% 用 (1 − 1166.60 / 13051.82) × 100 计算，未舍入值为 91.061782954408%，对应图中说明的各自报告测量窗口。

论文图注可使用以下英文文本。

> Filled markers denote mean MCC across three random seeds, while open markers denote the highest MCC among those seeds. The dotted line connects nondominated configurations based on three-seed mean MCC and reported peak GPU memory allocated. MSTC-PIDS, ORTHRUS, and VELOX report post-reset evaluation-stage peaks. ProvFusion reports its post-MAE-reset window peak, including embedding extraction, link-prediction training/inference, kNN, and aggregation, which also equals its overall peak.

## 5. 平均 MCC 帕累托前沿

按数据集最小化报告峰值 Allocated、最大化未舍入的三种子平均 MCC。若 A 的显存 ≤ B 且 MCC ≥ B，且至少一个不等式严格成立，则 A 支配 B。绘图脚本逐对计算，交叉核验另以按显存排序后的 MCC 纪录检查。GiB 坐标用原报告 MiB 除以 1,024。

**THEIA_E3：MSTC-PIDS → ProvFusion。**  
**THEIA_E5：MSTC-PIDS → VELOX。**

| 数据集 | 方法 | Allocated MiB | Reserved MiB | Allocated GiB | Mean MCC | Best MCC | 支配者 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |

| THEIA_E3 | MSTC-PIDS | 866.55 | 902.00 | 0.846240234375 | 0.2301202809626022 | 0.3589977687316238 | 无 |
| THEIA_E3 | ORTHRUS | 2674.39 | 7918.00 | 2.611708984375 | 0.1281256837609379 | 0.1340258873946877 | MSTC-PIDS |
| THEIA_E3 | ProvFusion | 4128.19 | 6294.00 | 4.031435546875 | 0.7070096474775066 | 0.7393392531432995 | 无 |
| THEIA_E3 | VELOX | 5078.61 | 5120.00 | 4.959580078125 | 0.0226215611825670 | 0.0679247071980220 | MSTC-PIDS、ORTHRUS、ProvFusion |
| THEIA_E5 | MSTC-PIDS | 1166.60 | 1182.00 | 1.139257812500 | 0.0802348555268858 | 0.2407612368805907 | 无 |
| THEIA_E5 | VELOX | 2838.47 | 2892.00 | 2.771943359375 | 0.1178715416576287 | 0.1702436754786977 | 无 |
| THEIA_E5 | ORTHRUS | 4033.33 | 11640.00 | 3.938798828125 | 0.0267300456403291 | 0.0802280817751689 | MSTC-PIDS、VELOX |
| THEIA_E5 | ProvFusion | 13051.82 | 20376.00 | 12.745917968750 | 0.1103223180665109 | 0.3310354658014010 | VELOX |

E5 的 VELOX 以 2,838.47 MiB 和平均 MCC 0.11787154165762867 支配 ProvFusion 对应的 13,051.82 MiB 和 0.1103223180665109。

## 6. 数值验收与历史口径差异

逐值对照见 /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/NUMERIC_VERIFICATION.csv。共 1278 条检查，1257 条一致，13 条记录了历史口径差异，8 条记录精确 MCC 并列检查，0 条未解释差异。

| 数据集 | MSTC-PIDS Mean TP | Mean FP | Mean MCC | MCC SD | Best Seed | Best MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| THEIA_E3 | 11.6667 | 3.0000 | 0.2301 | 0.1998 | 2 | 0.3590 |
| THEIA_E5 | 1.3333 | 8.6667 | 0.0802 | 0.1390 | 0 | 0.2408 |

- 24 组 Seed 记录均有唯一键，8 组 Mean ± SD 按 ddof=1 复核。Precision、Recall、F1、MCC 逐种子由混淆矩阵复算。AUROC、AUPRC、ADP 使用既有评估结果。冻结聚合未单列 TN、FN，已用共同分母与 TP、FP 的仿射关系核对。
- MSTC-PIDS 的 E3 Seed 1、E5 Seed 2 的 Precision、F1、MCC 在正式归档为未定义，E5 Seed 1 的 F1 也沿用正式的未定义值。较早的法证在这七格直接写零。Table S1 保留未定义状态，平均与样本 SD 按冻结规则填零。ProvFusion E5 Seed 2 的零值由基线评估器给出。
- MSTC-PIDS 历史法证使用节点 ID 升序打破 ADP 平局，正式归档使用 UUID 升序。最终交付采用正式归档，六组对照如下。

| 数据集 | Seed | 正式 UUID ADP | 历史节点 ID ADP | 正式减历史 |
| --- | ---: | ---: | ---: | ---: |

| THEIA_E3 | 0 | 0.933555481063828 | 0.9335554784287591 | +2.63506894083e-09 |
| THEIA_E3 | 1 | 0.9999163336699055 | 0.999916331396322 | +2.27358354365e-09 |
| THEIA_E3 | 2 | 0.9260768008082085 | 0.9260767914977349 | +9.3104736143e-09 |
| THEIA_E5 | 0 | 0.9999538431899306 | 0.9999538431899306 | +0 |
| THEIA_E5 | 1 | 0.07687692011300752 | 0.07687692011300754 | -1.38777878078e-17 |
| THEIA_E5 | 2 | 0.01207505531114271 | 0.012075055311142713 | -3.46944695195e-18 |

- 8 组绘图的 Mean MCC、Best MCC 和 Best Seed 均通过表间交叉核验。16 项 Allocated/Reserved 坐标与 Rev 2 一致。12 个外引条目的既有主表数值与统计口径通过对照。
- PDF、PNG 实际渲染检查覆盖图例、标记、标注、24 GiB 参考线、点状前沿和测量窗口说明。PDF 嵌入 DejaVu Serif 常规与粗体。SVG 保留 62 个可编辑文本元素。PNG 为 4500 × 2508 px、600 DPI。渲染器报告 0 个文字裁切和 0 个文字边界碰撞。Table 2 与 Table S1 在双栏文档中实际编译并预览，溢出框为 0。

## 7. 原始文件完整性与已知缺项

- 456/456 个相关输入和保护文件的前后 SHA-256 一致。覆盖原版 Figure 2、Rev 1、Rev 2、其他四张图、正式历史表格、冻结主比较以及实际读取的原始评估资产。逐文件路径与哈希见 /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/INPUT_SHA256_BEFORE.txt。
- 当前代码仓库 HEAD 前后均为 99a544390625084a70af53891b960910bdafe391，状态均只有工作开始前存在的 PLAN_A_VERIFIED_DATA_BUNDLE.md 未跟踪项。正式仓库、训练配置、论文正文与历史实验产物均未写入。
- 本地实验和要求的指标齐备。外引基线缺报字段保持空白，冻结逐种子未定义字段保留原状态。独立的历史 /tmp 工作树当前已缺失，正式审计包仍保有版本依据。

### 关键原始文件 SHA-256

| 文件 | SHA-256 |
| --- | --- |

| /mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json | 8168339ec9b4237391dedd1c40b1e5879fea08438c9b4f4b34e46bec8daf3dfe |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/Figure2_Pareto_PlanA_Final.pdf | 9687c7fe55b75321966226e30812e32d6c79f5bcedc06a4051c2f6f4081bb996 |
| /mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/fig2_pareto_efficiency.pdf | a5dce8581054338191fa7c5669a65acb3e98ad4c5d678a88f2120f83acc71a5a |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/generate_figure2_final_rev2.py | 09268e6abd91f9356c9762cc4a54e51a5e5bb8e30aa2bf7935eba9b2040874b8 |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/figure2_verified_source_data.csv | 6f159e89a3520a8eb8071b2e633622e54d17d17ff4acd4302cc27954a8541d4c |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/Figure2_Pareto_PlanA_Final.pdf | 9ae5b5d1f8815aa7681abf75f52315eb7b7570430a803ee91a2b30b26562e45b |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/Figure2_Pareto_PlanA_Final.svg | 6dd77e106052a20f0da002913191c22ddc4731900853ffb8e0771b77b249b64c |
| /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206/Figure2_Pareto_PlanA_Final.png | 27c189dcbe7b554a10708f2fa6a748f2895215a5589e7f7b25d9fcb9fd64916e |

## 8. 交付文件绝对路径

ZIP 内含论文表格、图、生成脚本、中文报告、数值验收及输入哈希快照。外置 SHA-256 清单覆盖 ZIP 与各有效载荷文件。

- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Table2_Main_Mean_SD.md
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Table2_Main_Mean_SD.csv
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Table2_Main_Mean_SD.tex
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/TableS1_All_24_Seed_Results.csv
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/TableS1_All_24_Seed_Results.md
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/TableS1_All_24_Seed_Results.tex
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/TableS2_Best_Seed_Results.csv
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/TableS2_Best_Seed_Results.md
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Figure2_Pareto_Mean_First_Rev3.pdf
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Figure2_Pareto_Mean_First_Rev3.svg
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/Figure2_Pareto_Mean_First_Rev3.png
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/figure2_mean_first_source_data.csv
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/generate_figure2_final_rev3.py
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/generate_presentation_tables.py
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/INPUT_SHA256_BEFORE.txt
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/NUMERIC_VERIFICATION.csv
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/FINAL_PRESENTATION_AUDIT_ZH.md
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/SHA256SUMS.txt
- /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/presentation_mean_first_20261208/MSTC_PIDS_Presentation_Rev3.zip

可在交付目录运行 sha256sum -c SHA256SUMS.txt 核对清单。
