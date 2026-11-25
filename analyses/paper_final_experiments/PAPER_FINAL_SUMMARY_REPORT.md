# MSTC + Peak-Anchor v2.2 SCI 论文全量实验汇总报告

- **正式锁版规范**: `/tmp/orthrus-mstc-phase2-20261122/analyses/freeze_v2_2_sensitivity/FROZEN_FRAMEWORK_SPEC.json` (`protocol=train_only`, `type_label_smoothing=0.0`, `peak_anchor_asym`, `alpha=1.05`, `hub_degree_threshold=200`, `bridge_max_deg=5`, `hourly_rate=1.0/h`)
- **只读保护状态**: `mstc_phase2_1_v1`、`nta_runtime_v3_2_p0_seed0` 等 6 个受保护目录仅只读复用
- **零泄漏审计**: 全部 20 组 Protocol 1 运行均验证 `test_read: false`、`w2v_corpus_scope: train_only`、`type_label_smoothing: 0.0`

## Table 1：主实验对比（双区块分层：文献协议† vs 严格零泄漏 Protocol 1）

| Dataset | Method / Rule | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | VAL 50/50 FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | `Kairos`† | 4 | 0 | 1.00 | - | - | 0.18 | - | - | - |
| THEIA_E3 | `ThreaTrace`† | 88 | 672k | 0.00 | - | - | -0.01 | - | - | - |
| THEIA_E3 | `SIGL`† | 1 | 29 | 0.03 | - | - | 0.02 | - | - | - |
| THEIA_E3 | `MAGIC`† | 115 | 395k | 0.00 | - | - | 0.01 | - | - | - |
| THEIA_E3 | `Flash`† | 22 | 32k | 0.00 | - | - | 0.01 | - | - | - |
| THEIA_E3 | `ORTHRUS-ano`† | 8 | 0 | 1.00 | - | - | 0.26 | - | - | - |
| THEIA_E3 | Native_ORTHRUS_seed0 (VMax+KM) | 4 | 20 | 0.1667 | 0.0339 | 0.0563 | 0.0751 | 0.7605 | 0.0250 | - |
| THEIA_E3 | Native_ORTHRUS_seed0 (VMaxOnly) | 10 | 44 | 0.1852 | 0.0847 | 0.1163 | 0.1252 | 0.7605 | 0.0250 | - |
| THEIA_E3 | Vanilla MSTC (VMax+KM) | 1 | 8 | 0.1111 | 0.0085 | 0.0157 | 0.0306 | 0.6445 | 0.0183 | 0 |
| THEIA_E3 | Vanilla MSTC (VMaxOnly) | 3 | 41 | 0.0682 | 0.0254 | 0.0370 | 0.0415 | 0.6445 | 0.0183 | 0 |
| THEIA_E3 | **Ours (MSTC + Frozen v2.2)** | 18 | 2 | 0.9000 | 0.1525 | 0.2609 | 0.3705 | 0.8594 | 0.1874 | 0 |
| THEIA_E5 | `Kairos`† | 0 | 2 | 0.00 | - | - | 0.00 | - | - | - |
| THEIA_E5 | `ThreaTrace`† | 66 | 739k | 0.00 | - | - | 0.00 | - | - | - |
| THEIA_E5 | `SIGL`† | 0 | 23 | 0.00 | - | - | 0.00 | - | - | - |
| THEIA_E5 | `MAGIC`† | 1 | 297k | 0.00 | - | - | -0.01 | - | - | - |
| THEIA_E5 | `Flash`† | 43 | 296k | 0.00 | - | - | 0.00 | - | - | - |
| THEIA_E5 | `ORTHRUS-ano`† | 2 | 0 | 1.00 | - | - | 0.17 | - | - | - |
| THEIA_E5 | Native_ORTHRUS_seed0 (VMax+KM) | 0 | 4 | 0.0000 | 0.0000 | - | -0.0000 | 0.8080 | 0.0069 | - |
| THEIA_E5 | Native_ORTHRUS_seed0 (VMaxOnly) | 2 | 7 | 0.2222 | 0.0290 | 0.0513 | 0.0802 | 0.8080 | 0.0069 | - |
| THEIA_E5 | Vanilla MSTC (VMax+KM) | 0 | 2 | 0.0000 | 0.0000 | - | -0.0000 | 0.7851 | 0.0102 | 2 |
| THEIA_E5 | Vanilla MSTC (VMaxOnly) | 0 | 4 | 0.0000 | 0.0000 | - | -0.0000 | 0.7851 | 0.0102 | 2 |
| THEIA_E5 | **Ours (MSTC + Frozen v2.2)** | 4 | 0 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8417 | 0.0217 | 0 |

## Table 2：系统效率与显存实测对比（NVIDIA GeForce RTX 4090）

| Dataset | Model | Epochs | Train ev/s | Train Speedup | Infer ev/s | Infer Speedup | Time/Ep (s) | Total (min) | Peak VRAM Train/Infer (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | Native_ORTHRUS_seed0 (6ep, RCD neg) | 6 | 1,032.5 | 1.0x | 1,058.4 | 1.0x | 3935.5 | 415.7 | 1874.7 / 1677.3 |
| THEIA_E3 | Ours (GraphSAGE, 12ep) | 12 | 117,477.9 | 113.8x | 393,238.6 | 371.5x | 34.6 | 7.1 | 566.6 / 419.4 |
| THEIA_E3 | Ours (GATv2, 12ep) | 12 | 75,758.2 | 73.4x | 333,509.2 | 315.1x | 53.6 | 11.1 | 1619.4 / 1418.8 |
| THEIA_E3 | Ours (GraphTransformer, 12ep) | 12 | 81,112.2 | 78.6x | 352,955.8 | 333.5x | 50.1 | 10.4 | 1666.6 / 1768.0 |
| THEIA_E3 | Ours (MSTC, 12ep) | 12 | 51,849.3 | 50.2x | 220,773.3 | 208.6x | 78.4 | 16.1 | 901.4 / 866.5 |
| THEIA_E5 | Native_ORTHRUS_seed0 (6ep, RCD neg) | 6 | 1,674.5 | 1.0x | 942.1 | 1.0x | 7396.4 | 932.6 | 2072.1 / 1674.8 |
| THEIA_E5 | Ours (GraphSAGE, 12ep) | 12 | 104,304.5 | 62.3x | 278,727.1 | 295.8x | 118.7 | 27.9 | 1307.4 / 790.4 |
| THEIA_E5 | Ours (GATv2, 12ep) | 12 | 53,622.0 | 32.0x | 210,145.7 | 223.1x | 231.0 | 55.4 | 3143.6 / 1718.4 |
| THEIA_E5 | Ours (GraphTransformer, 12ep) | 12 | 56,821.0 | 33.9x | 220,382.7 | 233.9x | 218.0 | 51.7 | 3240.1 / 2067.8 |
| THEIA_E5 | Ours (MSTC, 12ep) | 12 | 43,645.9 | 26.1x | 161,530.6 | 171.4x | 283.8 | 66.4 | 1623.8 / 1166.6 |

## Table 3：消融实验结果（MSTC 骨干，Strict Protocol 1）

| Dataset | Variant | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | VAL 50/50 FP | Alert Subgraphs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | **Full Framework (Ours)** | 18 | 2 | 0.9000 | 0.1525 | 0.2609 | 0.3705 | 0.8594 | 0.1874 | 0 | 2 |
| THEIA_E3 | w/o Norm & Cold-Drop | 18 | 10 | 0.6429 | 0.1525 | 0.2466 | 0.3131 | 0.7804 | 0.2021 | 0 | 4 |
| THEIA_E3 | w/o SemHead* | 6 | 7 | 0.4615 | 0.0508 | 0.0916 | 0.1532 | 0.7323 | 0.1649 | 0 | 2 |
| THEIA_E3 | w/o AsymAttr | 5 | 2 | 0.7143 | 0.0424 | 0.0800 | 0.1739 | 0.7438 | 0.0424 | 0 | 1 |
| THEIA_E3 | w/o CoSubgraph (VMaxOnly) | 2 | 13 | 0.1333 | 0.0169 | 0.0301 | 0.0475 | 0.8589 | 0.0151 | 0 | - |
| THEIA_E5 | **Full Framework (Ours)** | 4 | 0 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| THEIA_E5 | w/o Norm & Cold-Drop | 0 | 3 | 0.0000 | 0.0000 | - | -0.0000 | 0.8094 | 0.0006 | 0 | 1 |
| THEIA_E5 | w/o SemHead* | 0 | 0 | - | 0.0000 | - | - | 0.8841 | 0.0016 | 0 | 0 |
| THEIA_E5 | w/o AsymAttr | 4 | 0 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8259 | 0.0263 | 0 | 1 |
| THEIA_E5 | w/o CoSubgraph (VMaxOnly) | 2 | 2 | 0.5000 | 0.0290 | 0.0548 | 0.1204 | 0.8417 | 0.0174 | 0 | - |

> *注：`w/o SemHead` 保留冷启动正则（`node_dropout=0.25, history_drop_prob=0.15`），同口径标准化测速（GPU 0, `0-7,16-23`）训练吞吐率为 E3 `54,897.2 ev/s`、E5 `45,716.7 ev/s`。

## Table 4：跨骨干网络通用性矩阵（4 骨干 x {Vanilla, + Ours}）

| Dataset | Backbone | Vanilla (VMax+KM) TP/FP / Prec / MCC / VAL50 | Vanilla (VMaxOnly) TP/FP / Prec / MCC / VAL50 | + Ours (Frozen v2.2) TP/FP / Prec / MCC / AUROC / AUPRC / VAL50 | ΔMCC / ΔPrec / ΔAUROC / ΔAUPRC (vs VMax+KM) |
| --- | --- | --- | --- | --- | --- |
| THEIA_E3 | GraphSAGE | 2/2 / 0.5000 / 0.0920 / 2 | 18/67 / 0.2118 / 0.1796 / 2 | **0/0 / - / - / 0.9221 / 0.1087 / 0** | -0.0920 / -0.5000 / +0.1611 / +0.0258 |
| THEIA_E5 | GraphSAGE | 2/0 / 1.0000 / 0.1702 / 0 | 2/2 / 0.5000 / 0.1204 / 0 | **0/44 / 0.0000 / -0.0001 / 0.8256 / 0.0007 / 0** | -0.1703 / -1.0000 / +0.0446 / -0.0287 |
| THEIA_E3 | GATv2 | 0/2 / 0.0000 / -0.0000 / 2 | 0/4 / 0.0000 / -0.0000 / 2 | **0/3 / 0.0000 / -0.0000 / 0.9284 / 0.0305 / 0** | -0.0000 / +0.0000 / +0.1189 / +0.0211 |
| THEIA_E5 | GATv2 | 0/14 / 0.0000 / -0.0000 / 0 | 0/23 / 0.0000 / -0.0001 / 0 | **0/0 / - / - / 0.8380 / 0.0004 / 0** | +0.0000 / +0.0000 / +0.0599 / -0.0003 |
| THEIA_E3 | GraphTransformer | 2/7 / 0.2222 / 0.0613 / 0 | 4/30 / 0.1176 / 0.0631 / 0 | **0/8 / 0.0000 / -0.0000 / 0.8814 / 0.1402 / 0** | -0.0614 / -0.2222 / +0.1325 / +0.1191 |
| THEIA_E5 | GraphTransformer | 0/0 / - / - / 0 | 0/0 / - / - / 0 | **0/7 / 0.0000 / -0.0000 / 0.8283 / 0.0016 / 0** | -0.0000 / +0.0000 / +0.0392 / -0.0012 |
| THEIA_E3 | MSTC | 1/8 / 0.1111 / 0.0306 / 0 | 3/41 / 0.0682 / 0.0415 / 0 | **18/2 / 0.9000 / 0.3705 / 0.8594 / 0.1874 / 0** | +0.3398 / +0.7889 / +0.2150 / +0.1690 |
| THEIA_E5 | MSTC | 0/2 / 0.0000 / -0.0000 / 2 | 0/4 / 0.0000 / -0.0000 / 2 | **4/0 / 1.0000 / 0.2408 / 0.8417 / 0.0217 / 0** | +0.2408 / +1.0000 / +0.0566 / +0.0115 |

## Table 5：防泄漏协议对比、Label Smoothing 控制与 `hub_degree_threshold` 稳态平台

| Study / Parameter | Dataset | TP/FP | Prec | Rec | MCC | AUROC | AUPRC | VAL 50/50 FP | Alert Subg. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Protocol 1 (`train_only`, `type_ls=0.0`, P2.1) | THEIA_E3 | 18/2 | 0.9000 | 0.1525 | 0.3705 | 0.8594 | 0.1874 | 0 | 2 |
| Protocol 1 (`train_only`, `type_ls=0.0`, P2.1) | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| Protocol 2 (`paper_w2v` reuse, Frozen v2.2) | THEIA_E3 | 0/0 | - | 0.0000 | - | 0.8498 | 0.1583 | 0 | 0 |
| Protocol 2 (`paper_w2v` reuse, Frozen v2.2) | THEIA_E5 | 0/0 | - | 0.0000 | - | 0.8452 | 0.0014 | 0 | 0 |
| P2.2 Control (`train_only`, `type_ls=0.01`) | THEIA_E3 | 18/2 | 0.9000 | 0.1525 | 0.3705 | 0.8130 | 0.2019 | 0 | 2 |
| P2.2 Control (`train_only`, `type_ls=0.01`) | THEIA_E5 | 0/0 | - | 0.0000 | - | 0.9241 | 0.0019 | 0 | 0 |
| `hub_degree_threshold=80` | THEIA_E3 | 17/2 | 0.8947 | 0.1441 | 0.3590 | 0.8594 | 0.1799 | 0 | 2 |
| `hub_degree_threshold=80` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=100` | THEIA_E3 | 17/2 | 0.8947 | 0.1441 | 0.3590 | 0.8594 | 0.1798 | 0 | 2 |
| `hub_degree_threshold=100` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=120` | THEIA_E3 | 17/2 | 0.8947 | 0.1441 | 0.3590 | 0.8594 | 0.1798 | 0 | 2 |
| `hub_degree_threshold=120` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=150` | THEIA_E3 | 17/2 | 0.8947 | 0.1441 | 0.3590 | 0.8594 | 0.1796 | 0 | 2 |
| `hub_degree_threshold=150` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=180` | THEIA_E3 | 18/2 | 0.9000 | 0.1525 | 0.3705 | 0.8594 | 0.1874 | 0 | 2 |
| `hub_degree_threshold=180` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=200` **(Frozen)** | THEIA_E3 | 18/2 | 0.9000 | 0.1525 | 0.3705 | 0.8594 | 0.1874 | 0 | 2 |
| `hub_degree_threshold=200` **(Frozen)** | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=220` | THEIA_E3 | 18/2 | 0.9000 | 0.1525 | 0.3705 | 0.8594 | 0.1874 | 0 | 2 |
| `hub_degree_threshold=220` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0217 | 0 | 1 |
| `hub_degree_threshold=250` | THEIA_E3 | 18/9 | 0.6667 | 0.1525 | 0.3188 | 0.8594 | 0.1872 | 0 | 3 |
| `hub_degree_threshold=250` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0092 | 0 | 1 |
| `hub_degree_threshold=300` | THEIA_E3 | 18/9 | 0.6667 | 0.1525 | 0.3188 | 0.8594 | 0.1856 | 0 | 3 |
| `hub_degree_threshold=300` | THEIA_E5 | 4/0 | 1.0000 | 0.0580 | 0.2408 | 0.8417 | 0.0092 | 0 | 1 |
| `hub_degree_threshold=500` | THEIA_E3 | 18/22 | 0.4500 | 0.1525 | 0.2619 | 0.8594 | 0.1692 | 0 | 4 |
| `hub_degree_threshold=500` | THEIA_E5 | 4/11 | 0.2667 | 0.0580 | 0.1243 | 0.8417 | 0.0067 | 0 | 2 |

## 零泄漏与清单完整性核查

| Run ID | Dataset | `test_read` | `w2v_corpus_scope` | `type_label_smoothing` | Manifest Path |
| --- | --- | --- | --- | --- | --- |
| `mstc_ours` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/THEIA_E3/seed0-12epoch-20261122/frozen_val_manifest.json` |
| `mstc_ours` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/THEIA_E5/seed0-12epoch-20261122/frozen_val_manifest.json` |
| `ablation_wo_norm_colddrop` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/ablation_wo_norm_colddrop/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `ablation_wo_norm_colddrop` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/ablation_wo_norm_colddrop/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `ablation_wo_semhead` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/ablation_wo_semhead/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `ablation_wo_semhead` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/ablation_wo_semhead/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_mstc_vanilla` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_mstc_vanilla/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_mstc_vanilla` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_mstc_vanilla/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphsage_ours` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphsage_ours/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphsage_ours` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphsage_ours/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphsage_vanilla` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphsage_vanilla/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphsage_vanilla` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphsage_vanilla/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_gatv2_ours` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_gatv2_ours/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_gatv2_ours` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_gatv2_ours/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_gatv2_vanilla` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_gatv2_vanilla/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_gatv2_vanilla` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_gatv2_vanilla/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphtransformer_ours` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphtransformer_ours/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphtransformer_ours` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphtransformer_ours/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphtransformer_vanilla` | THEIA_E3 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphtransformer_vanilla/THEIA_E3/seed0-12epoch/frozen_val_manifest.json` |
| `backbone_graphtransformer_vanilla` | THEIA_E5 | `False` | `train_only` | `0.0` | `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/backbone_graphtransformer_vanilla/THEIA_E5/seed0-12epoch/frozen_val_manifest.json` |
