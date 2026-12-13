# MSTC-PIDS 方案 A（`α = 1.00 × VAL_max`）核验数据总包（PLAN_A_VERIFIED_DATA_BUNDLE）

> **审计模式**：严格只读核查（未修改任何既有归档、代码或 Git 状态，未重跑任何 GPU/CPU 实验）。  
> **核查时间**：2026-12-05  
> **方案 A 主口径冻结基线**：
> - 终稿归档目录：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/`
> - 机读汇总主源：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`
> - 冻结规范与代码仓库：`/tmp/orthrus-mstc-phase2-20261122/`（分支 `paper/mstc-pids-final-20261201`，核心规格文件 `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json`）
> - 统一测试集与原版 GT 规模：
>   - **THEIA_E3**：`699,295` TEST 节点、`118` 恶意 GT 节点（2 攻击）、`4,977,126` TEST 原始事件（`4,063,357` TRAIN 原始事件）
>   - **THEIA_E5**：`747,452` TEST 节点、`69` TEST 内恶意 GT 节点（1 攻击）、`14,605,144` TEST 原始事件（`12,385,364` TRAIN 原始事件）
> - 统计与排序约定：3-seed 样本标准差统一采用 **`ddof = 1`**（单种子出现 `TP=0, FP=0` 导致 `Precision/F1/MCC` 为 `NaN/None` 时，单种子单元格如实标注 `N/A (0/0)`，3-seed 聚合时按归档 `agg_ddof1` 约定以 `0.0` 计入均值与标准差，经程序化复算全部精确吻合至 `1e-12`）；所有本地方法 ADP 均严格无标签窥探（绝不使用 `y_true` 打破平局）。

---

## 表 2：本地 3-Seed 基线与 MSTC-PIDS 主性能

- **主数据来源绝对路径**：
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table1_main_comparison`）
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables/FINAL_TABLES_PLAN_A.md` 与 `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables/FINAL_TABLES_PLAN_A.tex`
  - 上游原始基线 3-seed 记录交叉核验：
    - ORTHRUS：`/mnt/datadisk/yby/mstc/main_comparison/local_seeds/local_3seed_metrics.json`（及 `/mnt/datadisk/yby/mstc/main_comparison/local_seeds/native_orthrus/THEIA_E{3,5}/seed{0,1,2}_summary.json`）
    - VELOX & ProvFusion（原生 FP32，`train_only`）：`/mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json`
- **口径说明**：
  - **MSTC-PIDS**：严格锁定 **方案 A（`alpha = 1.00 × VAL_max`，Protocol 1 `train_only`，`type_ls = 0.0`）**；严禁与旧版 `alpha = 1.05` 混用。Best Seed 按 MCC 最大选取。
  - **ORTHRUS (`Native_ORTHRUS (VMO)`)**：本地 `train_only` 无泄漏复现（6 epochs，`VMaxOnly` 决策规则）；ADP 采用确定性 `node_id` 升序（零 `y_true` 窥探，服务器审计证实与 `node_uuid` 升序最大差 `5.11e-9`，4 位小数完全一致）。
  - **VELOX**：本地 `train_only` 无泄漏复现（8 epochs）；ADP 采用确定性 `node_uuid` 升序。
  - **ProvFusion**：本地单卡 RTX 4090 原生 FP32、去除全库 W2V 泄漏（`train_only`）与标签平局窥探，严格遵循原论文 §5.1.3 规则（`vote_count` 降序 → `max_view_norm_score` 降序 → `node_uuid` 升序）。

### 表 2a：THEIA_E3（699,295 TEST 节点，118 GT 节点）

| 方法 | Alpha / 协议口径 | 种子 / 统计项 | TP | FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP（无标签） | VAL 50/50 FP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 0 | 10 | 44 | 0.185185 | 0.084746 | 0.116279 | 0.125176 | 0.760528 | 0.025034 | 0.280838 | 0 |
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 1 | 10 | 44 | 0.185185 | 0.084746 | 0.116279 | 0.125176 | 0.778453 | 0.050130 | 0.634234 | 0 |
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 2 *(Best)* | 11 | 46 | 0.192982 | 0.093220 | 0.125714 | 0.134026 | 0.771657 | 0.062589 | 0.776106 | 0 |
| **ORTHRUS (`VMO`)** | `train_only` · VMaxOnly | **3-Seed Mean ± Std (`ddof=1`)** | **10.33 ± 0.58** | **44.67 ± 1.15** | **0.1878 ± 0.0045** | **0.0876 ± 0.0049** | **0.1194 ± 0.0054** | **0.1281 ± 0.0051** | **0.7702 ± 0.0090** | **0.0459 ± 0.0191** | **0.5637 ± 0.2551** | 0.00 ± 0.00 |
| VELOX | `train_only` | Seed 0 | 0 | 6 | 0.000000 | 0.000000 | 0.000000 | -0.000038 | 0.846237 | 0.001887 | 0.007057 | N/A |
| VELOX | `train_only` | Seed 1 | 0 | 2 | 0.000000 | 0.000000 | 0.000000 | -0.000022 | 0.845298 | 0.001669 | 0.006902 | N/A |
| VELOX | `train_only` | Seed 2 *(Best)* | 16 | 450 | 0.034335 | 0.135593 | 0.054795 | 0.067925 | 0.878169 | 0.057234 | 0.349175 | N/A |
| **VELOX** | `train_only` | **3-Seed Mean ± Std (`ddof=1`)** | **5.33 ± 9.24** | **152.67 ± 257.51** | **0.0114 ± 0.0198** | **0.0452 ± 0.0783** | **0.0183 ± 0.0316** | **0.0226 ± 0.0392** | **0.8566 ± 0.0187** | **0.0203 ± 0.0320** | **0.1210 ± 0.1976** | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 0 | 77 | 19 | 0.802083 | 0.652542 | 0.719626 | 0.723418 | 0.989182 | 0.576734 | 0.983767 | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 1 | 87 | 61 | 0.587838 | 0.737288 | 0.654135 | 0.658272 | 0.986771 | 0.709272 | 0.999916 | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 2 *(Best)* | 85 | 27 | 0.758929 | 0.720339 | 0.739130 | 0.739339 | 0.986225 | 0.647059 | 0.999916 | N/A |
| **ProvFusion (FP32)** | `train_only` · 无标签 §5.1.3 | **3-Seed Mean ± Std (`ddof=1`)** | **83.00 ± 5.29** | **35.67 ± 22.30** | **0.7163 ± 0.1133** | **0.7034 ± 0.0448** | **0.7043 ± 0.0445** | **0.7070 ± 0.0430** | **0.9874 ± 0.0016** | **0.6444 ± 0.0663** | **0.9945 ± 0.0093** | N/A |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 0 | 18 | 7 | 0.720000 | 0.152542 | 0.251748 | 0.331363 | 0.859444 | 0.187357 | 0.933555 | 0 |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 1 | 0 | 0 | N/A (0/0) | 0.000000 | N/A (0/0) | N/A (0/0) | 0.842672 | 0.189406 | 0.999916 | 0 |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 2 *(Best)* | 17 | 2 | 0.894737 | 0.144068 | 0.248175 | 0.358998 | 0.858243 | 0.164430 | 0.926077 | 0 |
| **MSTC-PIDS (Ours)** | **Plan A (`alpha = 1.00`)** | **3-Seed Mean ± Std (`ddof=1`)** | **11.67 ± 10.12** | **3.00 ± 3.61** | **0.5382 ± 0.4743** | **0.0989 ± 0.0857** | **0.1666 ± 0.1443** | **0.2301 ± 0.1998** | **0.8535 ± 0.0094** | **0.1804 ± 0.0139** | **0.9532 ± 0.0406** | **0.00 ± 0.00** |

### 表 2b：THEIA_E5（747,452 TEST 节点，69 TEST 内 GT 节点）

| 方法 | Alpha / 协议口径 | 种子 / 统计项 | TP | FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP（无标签） | VAL 50/50 FP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 0 *(Best)* | 2 | 7 | 0.222222 | 0.028986 | 0.051282 | 0.080228 | 0.808022 | 0.006936 | 0.222176 | 0 |
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 1 | 0 | 4 | 0.000000 | 0.000000 | 0.000000 | -0.000022 | 0.807201 | 0.006941 | 0.222176 | 0 |
| ORTHRUS (`VMO`) | `train_only` · VMaxOnly | Seed 2 | 0 | 2 | 0.000000 | 0.000000 | 0.000000 | -0.000016 | 0.818048 | 0.003204 | 0.095192 | 0 |
| **ORTHRUS (`VMO`)** | `train_only` · VMaxOnly | **3-Seed Mean ± Std (`ddof=1`)** | **0.67 ± 1.15** | **4.33 ± 2.52** | **0.0741 ± 0.1283** | **0.0097 ± 0.0167** | **0.0171 ± 0.0296** | **0.0267 ± 0.0463** | **0.8111 ± 0.0060** | **0.0057 ± 0.0022** | **0.1798 ± 0.0733** | 0.00 ± 0.00 |
| VELOX | `train_only` | Seed 0 | 2 | 4 | 0.333333 | 0.028986 | 0.053333 | 0.098272 | 0.859323 | 0.029836 | 0.999954 | N/A |
| VELOX | `train_only` | Seed 1 *(Best)* | 2 | 0 | 1.000000 | 0.028986 | 0.056338 | 0.170244 | 0.848024 | 0.029728 | 0.999954 | N/A |
| VELOX | `train_only` | Seed 2 | 2 | 6 | 0.250000 | 0.028986 | 0.051948 | 0.085099 | 0.855999 | 0.030515 | 0.999954 | N/A |
| **VELOX** | `train_only` | **3-Seed Mean ± Std (`ddof=1`)** | **2.00 ± 0.00** | **3.33 ± 3.06** | **0.5278 ± 0.4111** | **0.0290 ± 0.0000** | **0.0539 ± 0.0022** | **0.1179 ± 0.0458** | **0.8544 ± 0.0058** | **0.0300 ± 0.0004** | **1.0000 ± 0.0000** | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 0 *(Best)* | 11 | 5 | 0.687500 | 0.159420 | 0.258824 | 0.331035 | 0.817988 | 0.139266 | 0.999955 | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 1 | 0 | 38 | 0.000000 | 0.000000 | 0.000000 | -0.000069 | 0.823212 | 0.006982 | 0.060931 | N/A |
| ProvFusion (FP32) | `train_only` · 无标签 §5.1.3 | Seed 2 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.856019 | 0.004555 | 0.012120 | N/A |
| **ProvFusion (FP32)** | `train_only` · 无标签 §5.1.3 | **3-Seed Mean ± Std (`ddof=1`)** | **3.67 ± 6.35** | **14.33 ± 20.65** | **0.2292 ± 0.3969** | **0.0531 ± 0.0920** | **0.0863 ± 0.1494** | **0.1103 ± 0.1911** | **0.8324 ± 0.0206** | **0.0503 ± 0.0771** | **0.3577 ± 0.5568** | N/A |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 0 *(Best)* | 4 | 0 | 1.000000 | 0.057971 | 0.109589 | 0.240761 | 0.841708 | 0.021660 | 0.999954 | 0 |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 1 | 0 | 26 | 0.000000 | 0.000000 | N/A (`TP=0`) | -0.000057 | 0.820451 | 0.004932 | 0.076877 | 0 |
| MSTC-PIDS (Ours) | **Plan A (`alpha = 1.00`)** | Seed 2 | 0 | 0 | N/A (0/0) | 0.000000 | N/A (0/0) | N/A (0/0) | 0.830029 | 0.001264 | 0.012075 | 0 |
| **MSTC-PIDS (Ours)** | **Plan A (`alpha = 1.00`)** | **3-Seed Mean ± Std (`ddof=1`)** | **1.33 ± 2.31** | **8.67 ± 15.01** | **0.3333 ± 0.5774** | **0.0193 ± 0.0335** | **0.0365 ± 0.0633** | **0.0802 ± 0.1390** | **0.8307 ± 0.0106** | **0.0093 ± 0.0109** | **0.3630 ± 0.5526** | **0.00 ± 0.00** |

> **注（E5 精确浮点留档）**：VELOX E5 3-seed ADP 精确值为 `0.9999538431899306 ± 1.92e-16`（四位小数 `1.0000 ± 0.0000`）；MSTC-PIDS E5 Seed 1 精确 MCC 为 `-5.667029993346211e-05`；ProvFusion E5 Seed 1 精确 MCC 为 `-6.851160186832045e-05`。

---

## 表 3：单卡 RTX 4090（24 GB）标准化效率与显存/内存基准

- **数据来源绝对路径**：
  - 方案 A 主表汇总：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table2_efficiency_rtx4090`）
  - MSTC-PIDS（含 `ablation_wo_semhead`）独立子进程单卡独享标准基准：`/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/table2_standardized_benchmark.json`（`gpu_id=0`、`core_mask="0-7,16-23"`、`PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`、`bs=2048`）
  - ORTHRUS 逐种子原始效率与显存：`/mnt/datadisk/yby/mstc/main_comparison/local_seeds/local_3seed_metrics.json`
  - VELOX & ProvFusion 逐种子原始耗时与显存（含 Reserved）：`/mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json`
  - 宿主峰值内存（`/usr/bin/time -v` Maximum resident set size kbytes）原始文件：
    - `/mnt/datadisk/yby/baselines/velox_artifacts/exports/THEIA_E5_seed{0,1,2}_rss.txt`
    - `/mnt/datadisk/yby/baselines/provfusion_artifacts/exports/THEIA_E5_seed{1,2}_rss.txt`
- **口径说明**：效率与显存基准不依赖后处理阈值 `alpha`（仅依赖模型训练与前向推理）；**显存与内存换算严格按二进制 `1 GiB = 1,024 MiB`、`1 MiB = 1,024 KiB`**。

### 表 3a：四系统主效率、GPU 显存与宿主内存汇总

| 数据集 | 系统 | 训练耗时口径与数值 (s) | 测试推理耗时 (s) | 推理吞吐 (events/s) | Train Peak Alloc MiB (GiB) | Eval Peak Alloc MiB (GiB) | Train Peak Resv MiB (GiB) | Eval Peak Resv MiB (GiB) | 宿主峰值 RSS MiB (GiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | ORTHRUS (`VMO`) | 6ep 总训 3-seed 均值: `1028.46` *(S0 `907.86`, S1 `764.34`, S2 `1413.17`)* | `154.23` *(S0 `154.37`, S1 `154.29`, S2 `154.03`)* | `32,270.87` *(3-seed 算术均值)* | `2310.71` (`2.2566`) | `2674.39` (`2.6117`) | `4596.00` (`4.4883`) | `7918.00` (`7.7324`) | NOT_RECORDED |
| THEIA_E3 | VELOX | 8ep 总训 3-seed 均值: `73.41` *(单轮均值 `9.18 s/ep`; S0 `82.46`, S1 `68.89`, S2 `68.88`)* | 纯 GPU 前向 `0.4446` *(含落盘 wall `34.8067`)* | 纯计算 `11,252,700.03` *(wall `143,717.95`)* | `1040.45` (`1.0161`) | `5078.61` (`4.9596`) | `1232.00` (`1.2031`)† | `5120.00` (`5.0000`)† | NOT_RECORDED |
| THEIA_E3 | **MSTC-PIDS (Ours)** | 12ep+val 推算 `968.328` / 纯训 `940.428` *(单轮: 训 `78.369 s/ep` + 验 `2.325 s/ep`, 独立子进程独享)* | **`22.544`** | **`220,773.28`** | **`901.44`** (`0.8803`) | **`866.55`** (`0.8462`) | **`960.00`** (`0.9375`) | **`902.00`** (`0.8809`) | NOT_RECORDED |
| THEIA_E3 | ProvFusion (原生 FP32) | 总训 3-seed 均值 `391.07` *(MAE `31.51` + LP `359.56`)* | `44.9073` *(含 embed+LP test+kNN+agg)* | `110,839.28` *(原始事件口径; DGL 边 `77,314.95`)* | MAE `3947.72` (`3.8552`) / Overall `4128.19` (`4.0314`) | `4128.19` (`4.0314`) | MAE `4184.00` (`4.0859`) / Overall `6294.00` (`6.1465`) | `6294.00` (`6.1465`) | NOT_RECORDED |
| THEIA_E5 | ORTHRUS (`VMO`) | 6ep 总训 3-seed 均值: `7195.63` *(S0 `3937.54`, S1 `8865.48`, S2 `8783.87`)* | `1261.40` *(S0 `1996.91`, S1 `656.19`, S2 `1131.09`)* | **`14,161.28`** *(**确认为 3-seed 算术均值**，见注 1)* | `4148.86` (`4.0516`) | `4033.33` (`3.9388`) | `11688.00` (`11.4141`) | `11640.00` (`11.3672`) | NOT_RECORDED |
| THEIA_E5 | VELOX | 8ep 总训 3-seed 均值: `175.10` *(单轮均值 `21.89 s/ep`; S0 `180.67`, S1 `172.88`, S2 `171.74`)* | 纯 GPU 前向 `0.3435` *(含落盘 wall `227.4094`)* | 纯计算 `42,660,110.56` *(wall `111,732.81`)* | `2001.89` (`1.9550`) | `2838.47` (`2.7719`) | `2280.00` (`2.2266`)† | `2892.00` (`2.8242`)† | 3-seed 峰值 `44,820.01` (`43.7695`, 报 `43.77`) *(见注 2)* |
| THEIA_E5 | **MSTC-PIDS (Ours)** | 12ep+val 推算 `3982.704` / 纯训 `3405.228` *(单轮: 训 `283.769 s/ep` + 验 `48.123 s/ep`, 独立子进程独享)* | **`90.417`** | **`161,530.65`** | **`1623.85`** (`1.5858`) | **`1166.60`** (`1.1393`) | **`1720.00`** (`1.6797`) | **`1182.00`** (`1.1543`) | NOT_RECORDED |
| THEIA_E5 | ProvFusion (原生 FP32) | 总训 3-seed 均值 `1090.97` *(MAE `912.47` + LP `178.50`)* | `116.1293` *(含 embed+LP test+kNN+agg)* | `125,791.33` *(原始事件口径; DGL 边 `98,089.41`)* | MAE `10812.46` (`10.5590`) / Overall `13051.82` (`12.7459`) | `13051.82` (`12.7459`) | MAE S0/1 `13604` (`13.2852`), S2 `12606` (`12.3105`) / Overall `20376.00` (`19.8984`) | `20376.00` (`19.8984`) | 实测峰值 `23,708.13` (`23.1525`, 报 `23.15`) *(见注 2)* |

- **注 1（ORTHRUS E5 推理吞吐口径核实）**：`14,161.28 events/s` **确系 3-seed 算术均值**：`(7313.86 + 22257.51 + 12912.47) / 3 = 14,161.2800 ev/s`。对应逐种子推理耗时为 `1996.91 s` / `656.19 s` / `1131.09 s`（算术均值 `1261.3967 s`）。由 Jensen 不等式，若按总事件数除以平均耗时计算 `14,605,144 / 1261.3967 = 11,578.55 ev/s`（二者不同，论文正文与表注须明确标注为 3-seed 算术均值）。THEIA_E3 同理：3-seed 算术均值为 `32,270.87 ev/s`（`N / mean(t) = 32,270.80 ev/s`）。
- **注 2（宿主峰值内存 RSS 逐种子原始记录）**：
  - VELOX THEIA_E5：`Seed 0 = 45,895,692 KiB = 44,820.01 MiB = 43.7695 GiB`（峰值，`43.77 GiB`）；`Seed 1 = 45,625,036 KiB = 44,555.70 MiB = 43.5114 GiB`；`Seed 2 = 45,309,436 KiB = 44,247.50 MiB = 43.2104 GiB`。
  - ProvFusion THEIA_E5：`Seed 0 = NOT_RECORDED`；`Seed 1 = 24,256,216 KiB = 23,687.71 MiB = 23.1325 GiB`；`Seed 2 = 24,277,128 KiB = 23,708.13 MiB = 23.1525 GiB`（峰值，`23.15 GiB`）。
- **注 3（† VELOX Reserved 显存溯源）**：终稿 `plan_a_alpha100_all_tables.json`（`table2_efficiency_rtx4090`）与 `FINAL_TABLES_PLAN_A.{md,tex}` 中 VELOX 的 Train/Eval Resv 字段为空（`null`/`—`），但上游原始 `/mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json` 中 3 个种子均精确记录了 `peak_train_gpu_resv_mib` 与 `peak_infer_gpu_resv_mib`（E3：`1232.0 / 5120.0 MiB`；E5：`2280.0 / 2892.0 MiB`），上表已据实补全并标注。
- **注 4（MSTC-PIDS 独立标准基准 vs 同进程 3-seed 运行记录区分）**：上表采用单卡独享标准子进程基准（`table2_standardized_benchmark.json`）；在非独享/同进程 3-seed 训练日志（`local_3seed_metrics.json`）中，因 Seed 1/2 在训练后同进程直接推理叠加约 `+1132.8 MiB` 缓存且存在并发调度竞争，其非标准墙钟耗时（E3 训均值 `2592.97 s` / 推 S1&S2 均值 `33.18 s`，E5 训均值 `8606.75 s` / 推 S1&S2 均值 `180.92 s`）不作为标准硬件基准使用。

### 表 3b：MSTC-PIDS 前向语义头（SemHead）训练期额外耗时与显存开销核验

- **来源文件绝对路径**：`/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/table2_standardized_benchmark.json`（`models.mstc_ours` vs `models.ablation_wo_semhead`，完全相同单卡独享子进程基准环境 `gpu_id=0, core_mask="0-7,16-23", bs=2048`）

| 数据集 | 配置 | 训练单轮耗时 (s/ep) | 训练吞吐 (ev/s) | 相对 `w/o SemHead` 额外耗时 (s/ep & %) | 占 Full 训练耗时占比 (%) | 验证单轮耗时 (s/ep) | 推理耗时 (s) *(科研日志口径)* | Train Peak Alloc (MiB) | Eval Peak Alloc (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | `ablation_wo_semhead` | `74.018` | `54,897.24` | — | — | `2.232` | `21.769` | `900.62` (`0.8795 GiB`) | `866.26` (`0.8460 GiB`) |
| THEIA_E3 | **`mstc_ours` (Full)** | **`78.369`** | `51,849.34` | **`+4.351 s` (`+5.88%`, 精确 `+5.8783%`)** | **`5.55%`** *(精确 `5.5519%`)* | `2.325` | `22.544` *(+`0.775 s` / +`3.56%`)* | `901.44` (`0.8803 GiB`) | `866.55` (`0.8462 GiB`) |
| THEIA_E5 | `ablation_wo_semhead` | `270.915` | `45,716.71` | — | — | `46.613` | `87.484` | `1623.03` (`1.5850 GiB`) | `1166.31` (`1.1390 GiB`) |
| THEIA_E5 | **`mstc_ours` (Full)** | **`283.769`** | `43,645.91` | **`+12.854 s` (`+4.74%`, 精确 `+4.7447%`)** | **`4.53%`** *(精确 `4.5297%`)* | `48.123` | `90.417` *(+`2.933 s` / +`3.35%`)* | `1623.85` (`1.5858 GiB`) | `1166.60` (`1.1393 GiB`) |

> **口径注**：训练期前向语义头额外耗时增幅为 **`+5.88%` (THEIA_E3) / `+4.74%` (THEIA_E5)**（即占完整训练耗时的 `5.55%` / `4.53%`，显存增量 `< 1 MiB`）。部署推理期仅使用 `loss_type` 打分通道，移除语义头后额外推理开销为 **`0%`**（上表科研评测代码为记录诊断日志 `loss_fwd`/`fwd_rank` 保留了前向调用，实测多出 `+3.56%` / `+3.35%`）。

---

## 表 4：Seed 0 核心模块消融（严格锁定 `alpha = 1.00`）

- **主数据来源绝对路径（Plan A, `alpha = 1.00`）**：
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table3_module_ablation`）
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables/FINAL_TABLES_PLAN_A.md` 与 `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables/FINAL_TABLES_PLAN_A.tex`
- **旧版 `alpha = 1.05` 对照核验来源绝对路径**：
  - `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/all_experiments_metrics.json`（`ablations`）
- **协议与种子**：MSTC 骨干，Protocol 1（`train_only`，`type_ls = 0.0`），Seed 0。

### 表 4a：递进叠加消融（Vanilla → +Module 1 → +Module 2 → +Module 3 (Full)，`alpha = 1.00`）

| 数据集 | 递进阶段 | 决策规则 | Alpha 口径 | TP | FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP | VAL 50/50 FP | Alert SG |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | 0a. Vanilla MSTC *(主表基线)* | `VMax+KM` | 不涉及 `alpha` | 1 | 8 | 0.111111 | 0.008475 | 0.015748 | 0.030642 | 0.644487 | 0.018317 | 0.160635 | 0 | — |
| THEIA_E3 | *(附)* 0b. Vanilla MSTC | `VMaxOnly` | 不涉及 `alpha` | 3 | 41 | 0.068182 | 0.025424 | 0.037037 | 0.041536 | 0.644487 | 0.018317 | 0.160635 | 0 | — |
| THEIA_E3 | 1b. + Module 1 (`SemNorm+Cold-Drop+SemHead`) *(主表)* | `VMaxOnly (raw)` | 不涉及 `alpha` | 2 | 26 | 0.071429 | 0.016949 | 0.027397 | 0.034716 | 0.743825 | 0.009614 | 0.181734 | 0 | — |
| THEIA_E3 | *(附)* 1a. + Module 1 | `VMax+KM (raw)` | 不涉及 `alpha` | 2 | 14 | 0.125000 | 0.016949 | 0.029851 | 0.045971 | 0.743825 | 0.009614 | 0.181734 | 0 | — |
| THEIA_E3 | 2b. + Module 2 (`AsymAttr`) *(主表)* | `VMaxOnly (asym)` | 不涉及 `alpha` | 2 | 13 | 0.133333 | 0.016949 | 0.030075 | 0.047483 | 0.858911 | 0.015066 | 0.333250 | 0 | — |
| THEIA_E3 | *(附)* 2a. + Module 2 (`AsymAttr`) | `VMax+KM (asym)` | 不涉及 `alpha` | 0 | 4 | 0.000000 | 0.000000 | N/A | -0.000031 | 0.858911 | 0.015066 | 0.333250 | 0 | — |
| THEIA_E3 | 3a. + Module 3a (`CoSubgraph`, 无峰值门控) | `Subgraph_VMaxOnly` | 无峰值门控 | 24 | 31 | 0.436364 | 0.203390 | 0.277457 | 0.297834 | 0.859444 | 0.187357 | 0.973296 | 0 | 9 |
| THEIA_E3 | **3b. + Module 3b (Full Framework, Plan A)** | `Subgraph_PeakAnchor` | **`alpha = 1.00`** | **18** | **7** | **0.720000** | **0.152542** | **0.251748** | **0.331363** | **0.859444** | **0.187357** | **0.933555** | **0** | **3** |
| THEIA_E5 | 0a. Vanilla MSTC *(主表基线)* | `VMax+KM` | 不涉及 `alpha` | 0 | 2 | 0.000000 | 0.000000 | N/A | -0.000016 | 0.785141 | 0.010155 | 0.333287 | 2 | — |
| THEIA_E5 | *(附)* 0b. Vanilla MSTC | `VMaxOnly` | 不涉及 `alpha` | 0 | 4 | 0.000000 | 0.000000 | N/A | -0.000022 | 0.785141 | 0.010155 | 0.333287 | 2 | — |
| THEIA_E5 | 1b. + Module 1 (`SemNorm+Cold-Drop+SemHead`) *(主表)* | `VMaxOnly (raw)` | 不涉及 `alpha` | 2 | 2 | 0.500000 | 0.028986 | 0.054795 | 0.120370 | 0.825852 | 0.016721 | 0.499954 | 0 | — |
| THEIA_E5 | *(附)* 1a. + Module 1 | `VMax+KM (raw)` | 不涉及 `alpha` | 0 | 2 | 0.000000 | 0.000000 | N/A | -0.000016 | 0.825852 | 0.016721 | 0.499954 | 0 | — |
| THEIA_E5 | 2b. + Module 2 (`AsymAttr`) *(主表)* | `VMaxOnly (asym)` | 不涉及 `alpha` | 2 | 2 | 0.500000 | 0.028986 | 0.054795 | 0.120370 | 0.841707 | 0.017391 | 0.499954 | 0 | — |
| THEIA_E5 | *(附)* 2a. + Module 2 (`AsymAttr`) | `VMax+KM (asym)` | 不涉及 `alpha` | 0 | 2 | 0.000000 | 0.000000 | N/A | -0.000016 | 0.841707 | 0.017391 | 0.499954 | 0 | — |
| THEIA_E5 | 3a. + Module 3a (`CoSubgraph`, 无峰值门控) | `Subgraph_VMaxOnly` | 无峰值门控 | 4 | 435 | 0.009112 | 0.057971 | 0.015748 | 0.022758 | 0.841708 | 0.021660 | 0.363590 | 0 | 48 |
| THEIA_E5 | **3b. + Module 3b (Full Framework, Plan A)** | `Subgraph_PeakAnchor` | **`alpha = 1.00`** | **4** | **0** | **1.000000** | **0.057971** | **0.109589** | **0.240761** | **0.841708** | **0.021660** | **0.999954** | **0** | **1** |

### 表 4b：留一法消融（严格锁定 `alpha = 1.00` vs 旧版 `alpha = 1.05` 核对区分）

| 数据集 | 留一法变体 | `alpha=1.00` TP/FP | `alpha=1.00` Prec | `alpha=1.00` Rec | `alpha=1.00` F1 | `alpha=1.00` MCC | AUROC | AUPRC | `alpha=1.00` ADP | V50 FP | Alert SG (`1.00`) | 旧版 `alpha=1.05` 对照 (`TP/FP · Prec · MCC · SG`) | `1.00` vs `1.05` 是否一致 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| THEIA_E3 | **Full Framework (Ours)** | **18 / 7** | **0.720000** | **0.152542** | **0.251748** | **0.331363** | 0.859444 | 0.187357 | 0.933555 | 0 | 3 | `18/2 · 0.9000 · 0.3705 · SG=2` | **不同（严禁混用）** |
| THEIA_E3 | `w/o Norm & Cold-Drop` | **18 / 10** | **0.642857** | **0.152542** | **0.246575** | **0.313101** | 0.780380 | 0.202061 | 0.933555 | 0 | 4 | `18/10 · 0.6429 · 0.3131 · SG=4` | **完全一致** |
| THEIA_E3 | `w/o SemHead` | **24 / 19** | **0.558140** | **0.203390** | **0.298137** | **0.336864** | 0.732347 | 0.164947 | 0.934418 | 0 | 6 | `6/7 · 0.4615 · 0.1532 · SG=2` | **显著不同（严禁混用）** |
| THEIA_E3 | `w/o AsymAttr` | **5 / 2** | **0.714286** | **0.042373** | **0.080000** | **0.173947** | 0.743842 | 0.042394 | 0.673490 | 0 | 1 | `5/2 · 0.7143 · 0.1739 · SG=1` | **完全一致** |
| THEIA_E3 | `w/o CoSubgraph (VMaxOnly)` | **2 / 13** | **0.133333** | **0.016949** | **0.030075** | **0.047483** | 0.858911 | 0.015066 | 0.333250 | 0 | — | `2/13 · 0.1333 · 0.0475 · —` | **完全一致（无峰值门控）** |
| THEIA_E5 | **Full Framework (Ours)** | **4 / 0** | **1.000000** | **0.057971** | **0.109589** | **0.240761** | 0.841708 | 0.021660 | 0.999954 | 0 | 1 | `4/0 · 1.0000 · 0.2408 · SG=1` | **完全一致** |
| THEIA_E5 | `w/o Norm & Cold-Drop` | **0 / 3** | **0.000000** | **0.000000** | N/A | **-0.000019** | 0.809357 | 0.000625 | 0.002336 | 0 | 1 | `0/3 · 0.0000 · -0.000019 · SG=1` | **完全一致** |
| THEIA_E5 | `w/o SemHead` | **0 / 0** | N/A (0/0) | **0.000000** | N/A | N/A (0/0) | 0.884077 | 0.001640 | 0.009478 | 0 | 0 | `0/0 · N/A · N/A · SG=0` | **完全一致** |
| THEIA_E5 | `w/o AsymAttr` | **4 / 0** | **1.000000** | **0.057971** | **0.109589** | **0.240761** | 0.825854 | 0.026263 | 0.999954 | 0 | 1 | `4/0 · 1.0000 · 0.2408 · SG=1` | **完全一致** |
| THEIA_E5 | `w/o CoSubgraph (VMaxOnly)` | **2 / 2** | **0.500000** | **0.028986** | **0.054795** | **0.120370** | 0.841707 | 0.017391 | 0.499954 | 0 | — | `2/2 · 0.5000 · 0.1204 · —` | **完全一致（无峰值门控）** |

> **关键核对结论**：
> 1. `w/o Norm & Cold-Drop`（E3 `18/10, MCC 0.3131`；E5 `0/3, MCC -1.92e-5`）与 `w/o AsymAttr`（E3 `5/2, MCC 0.1739`；E5 `4/0, MCC 0.2408`）在 `alpha=1.00` 与旧版 `alpha=1.05`（`all_experiments_metrics.json`）下**完全一致**。
> 2. E3 `Full` 与 E3 `w/o SemHead` 在 `alpha=1.00` 与 `alpha=1.05` 下存在**本质差异**：`alpha=1.00` 下 E3 `w/o SemHead` 变为 `24/19`（`Prec = 0.5581`, `MCC = 0.3369`, 误报增至 `2.71×`, Precision 骤降 `-16.19 pp`, AUROC 降 `-0.1271`, AUPRC 降 `-0.0224`，且 E5 归零坍塌为 `0/0`），绝不可将旧版 `6/7 (MCC 0.1532)` 混入方案 A 正文表格！

---

## 表 6：参数敏感性、词表协议与负向消融

### 表 6(a)：峰值门控敏感性（`0.90×` / `0.95×` / `1.00×` / `1.05× VAL_max` 及 `val_top2` / `val_top3`）

- **数据来源绝对路径**：
  - 方案 A 全量扫描（`0.90×..1.15× VAL_max` 与 `1.00×/1.05× val_top2` 的 Seed 0 与 3-seed，及 Seed 0 `1.00×/1.05× val_top3`）：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table5_sensitivity_and_dual_protocol.alpha_sweep_seed0_p21`、`alpha_sweep_3seed_p21` 与 `table4_encoder_synergy.*.MSTC.counterfactual_gating`）
  - 3-seed `val_top3`（仅存 `1.05× val_top3` 口径）：`/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_3seed_gating_forensics.json`（`datasets.*.variants_summary.val_top3_1.05`）
- **验证集误报检查**：以下全部门控规则在 E3 与 E5 的全部 3 个种子上，独立留出验证集 50/50 误报 **`VAL 50/50 FP` 均为 `0`（3-seed 均值 `0.00 ± 0.00`）**。

#### 表 6(a)-1：THEIA_E3 峰值门控（Seed 0 与 3-Seed `ddof=1`）

| 门控口径 | 角色 | Seed 0 TP/FP | Seed 0 Prec | Seed 0 MCC | Seed 0 V50 FP | 3-Seed TP (`Mean±Std`) | 3-Seed FP (`Mean±Std`) | 3-Seed Prec (`Mean±Std`) | 3-Seed MCC (`Mean±Std`) | 3-Seed V50 FP | 逐种子 TP/FP (`S0 \| S1 \| S2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.90 × VAL_max` | 敏感度 | 18 / 7 | 0.7200 | 0.3314 | 0 | 17.67 ± 0.58 | 5.00 ± 3.46 | 0.7919 ± 0.1348 | 0.3436 ± 0.0322 | 0.00 ± 0.00 | `18/7 \| 18/1 \| 17/7` |
| `0.95 × VAL_max` | 敏感度 | 18 / 7 | 0.7200 | 0.3314 | 0 | 17.67 ± 0.58 | 3.33 ± 3.21 | 0.8540 ± 0.1190 | 0.3568 ± 0.0245 | 0.00 ± 0.00 | `18/7 \| 18/1 \| 17/2` |
| **`1.00 × VAL_max`** | **主默认（方案 A）** | **18 / 7** | **0.7200** | **0.3314** | **0** | **11.67 ± 10.12** | **3.00 ± 3.61** | **0.5382 ± 0.4743** | **0.2301 ± 0.1998** | **0.00 ± 0.00** | `18/7 \| 0/0 \| 17/2` |
| `1.02 × VAL_max` | 敏感度 | 18 / 7 | 0.7200 | 0.3314 | 0 | 11.67 ± 10.12 | 3.00 ± 3.61 | 0.5382 ± 0.4743 | 0.2301 ± 0.1998 | 0.00 ± 0.00 | `18/7 \| 0/0 \| 17/2` |
| `1.05 × VAL_max` | 保守对照 | 18 / 2 | 0.9000 | 0.3705 | 0 | 6.00 ± 10.39 | 0.67 ± 1.15 | 0.3000 ± 0.5196 | 0.1235 ± 0.2139 | 0.00 ± 0.00 | `18/2 \| 0/0 \| 0/0` |
| `1.08 × VAL_max` | 敏感度 | 18 / 2 | 0.9000 | 0.3705 | 0 | 6.00 ± 10.39 | 0.67 ± 1.15 | 0.3000 ± 0.5196 | 0.1235 ± 0.2139 | 0.00 ± 0.00 | `18/2 \| 0/0 \| 0/0` |
| `1.10 × VAL_max` | 敏感度 | 0 / 0 | N/A | N/A | 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00 ± 0.00 | `0/0 \| 0/0 \| 0/0` |
| `1.15 × VAL_max` | 敏感度 | 0 / 0 | N/A | N/A | 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00 ± 0.00 | `0/0 \| 0/0 \| 0/0` |
| **`1.00 × val_top2`** | **二阶稳健锚定** | **24 / 7** | **0.7742** | **0.3968** | **0** | **21.33 ± 3.79** | **7.67 ± 1.15** | **0.7338 ± 0.0354** | **0.3635 ± 0.0398** | **0.00 ± 0.00** | `24/7 \| 23/9 \| 17/7` |
| `1.05 × val_top2` | 二阶锚定 (`1.05×`) | 24 / 7 | 0.7742 | 0.3968 | 0 | 21.33 ± 3.79 | 7.67 ± 1.15 | 0.7338 ± 0.0354 | 0.3635 ± 0.0398 | 0.00 ± 0.00 | `24/7 \| 23/9 \| 17/7` |
| `1.00 × val_top3` | 三阶锚定 (`1.00×`) | 24 / 13 | 0.6486 | 0.3632 | 0 | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | 仅 Seed 0 有档 (`tau=8.5109`) |
| `1.05 × val_top3` | 三阶锚定 (`1.05×`) | 24 / 13 | 0.6486 | 0.3632 | 0 | 23.00 ± 1.00 | 9.67 ± 3.06 | 0.7087 ± 0.0557 | 0.3711 ± 0.0070 | 0.00 ± 0.00 | `24/13 \| 23/9 \| 22/7` |

#### 表 6(a)-2：THEIA_E5 峰值门控（Seed 0 与 3-Seed `ddof=1`）

| 门控口径 | 角色 | Seed 0 TP/FP | Seed 0 Prec | Seed 0 MCC | Seed 0 V50 FP | 3-Seed TP (`Mean±Std`) | 3-Seed FP (`Mean±Std`) | 3-Seed Prec (`Mean±Std`) | 3-Seed MCC (`Mean±Std`) | 3-Seed V50 FP | 逐种子 TP/FP (`S0 \| S1 \| S2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.90 × VAL_max` | 敏感度 | 4 / 13 | 0.2353 | 0.1168 | 0 | 1.33 ± 2.31 | 14.67 ± 15.57 | 0.0784 ± 0.1358 | 0.0389 ± 0.0674 | 0.00 ± 0.00 | `4/13 \| 0/31 \| 0/0` |
| `0.95 × VAL_max` | 敏感度 | 4 / 13 | 0.2353 | 0.1168 | 0 | 1.33 ± 2.31 | 14.67 ± 15.57 | 0.0784 ± 0.1358 | 0.0389 ± 0.0674 | 0.00 ± 0.00 | `4/13 \| 0/31 \| 0/0` |
| **`1.00 × VAL_max`** | **主默认（方案 A）** | **4 / 0** | **1.0000** | **0.2408** | **0** | **1.33 ± 2.31** | **8.67 ± 15.01** | **0.3333 ± 0.5774** | **0.0802 ± 0.1390** | **0.00 ± 0.00** | `4/0 \| 0/26 \| 0/0` |
| `1.02 × VAL_max` | 敏感度 | 4 / 0 | 1.0000 | 0.2408 | 0 | 1.33 ± 2.31 | 8.67 ± 15.01 | 0.3333 ± 0.5774 | 0.0802 ± 0.1390 | 0.00 ± 0.00 | `4/0 \| 0/26 \| 0/0` |
| `1.05 × VAL_max` | 保守对照 | 4 / 0 | 1.0000 | 0.2408 | 0 | 1.33 ± 2.31 | 8.67 ± 15.01 | 0.3333 ± 0.5774 | 0.0802 ± 0.1390 | 0.00 ± 0.00 | `4/0 \| 0/26 \| 0/0` |
| `1.08 × VAL_max` | 敏感度 | 0 / 0 | N/A | N/A | 0 | 0.00 ± 0.00 | 8.67 ± 15.01 | 0.0000 ± 0.0000 | -0.000019 ± 0.000033 | 0.00 ± 0.00 | `0/0 \| 0/26 \| 0/0` |
| `1.10 × VAL_max` | 敏感度 | 0 / 0 | N/A | N/A | 0 | 0.00 ± 0.00 | 8.67 ± 15.01 | 0.0000 ± 0.0000 | -0.000019 ± 0.000033 | 0.00 ± 0.00 | `0/0 \| 0/26 \| 0/0` |
| `1.15 × VAL_max` | 敏感度 | 0 / 0 | N/A | N/A | 0 | 0.00 ± 0.00 | 6.33 ± 10.97 | 0.0000 ± 0.0000 | -0.000016 ± 0.000028 | 0.00 ± 0.00 | `0/0 \| 0/19 \| 0/0` |
| **`1.00 × val_top2`** | **二阶稳健锚定** | **4 / 16** | **0.2000** | **0.1076** | **0** | **1.33 ± 2.31** | **17.00 ± 17.52** | **0.0667 ± 0.1155** | **0.0359 ± 0.0622** | **0.00 ± 0.00** | `4/16 \| 0/35 \| 0/0` |
| `1.05 × val_top2` | 二阶锚定 (`1.05×`) | 4 / 13 | 0.2353 | 0.1168 | 0 | 1.33 ± 2.31 | 14.67 ± 15.57 | 0.0784 ± 0.1358 | 0.0389 ± 0.0674 | 0.00 ± 0.00 | `4/13 \| 0/31 \| 0/0` |
| `1.00 × val_top3` | 三阶锚定 (`1.00×`) | 4 / 16 | 0.2000 | 0.1076 | 0 | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | **NOT_RECORDED** | 仅 Seed 0 有档 (`tau=11.4182`) |
| `1.05 × val_top3` | 三阶锚定 (`1.05×`) | 4 / 13 | 0.2353 | 0.1168 | 0 | 1.33 ± 2.31 | 18.00 ± 15.13 | 0.0784 ± 0.1358 | 0.0389 ± 0.0674 | 0.00 ± 0.00 | `4/13 \| 0/35 \| 0/6` |

### 表 6(b)：结构参数稳态平台（`hub_degree_threshold` 与 `bridge_max_deg`，Seed 0）

- **方案 A（`alpha = 1.00`）权威数据来源**：
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table5_sensitivity_and_dual_protocol.hub_sweep_alpha100_p21`、`bridge_sweep_alpha100_p21`）
  - `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/fig4_sensitivity_alpha100.csv`
- **旧版 `sensitivity_curves.csv/.json` 口径重要警示**：
  - `/tmp/orthrus-mstc-phase2-20261122/analyses/freeze_v2_2_sensitivity/sensitivity_curves.json` 与 `sensitivity_curves.csv` 的中心参数为 **`peak_anchor_alpha = 1.05`**（版本 `mstc_frozen_framework_v2_2_peak_anchor_20261124`），在 THEIA_E3 上与 `alpha = 1.00` **数值完全不同**！下表以 **Plan A (`alpha = 1.00`)** 为主列，并在最末列单列 `sensitivity_curves.json (alpha = 1.05)` 对照值以严防混用。

| 结构参数 | 取值 | E3 (`α=1.00`) TP/FP | E3 (`α=1.00`) Prec | E3 (`α=1.00`) MCC | E3 V50 | E5 (`α=1.00`) TP/FP | E5 (`α=1.00`) Prec | E5 (`α=1.00`) MCC | E5 V50 | *(旧版 `sensitivity_curves.json`, `α=1.05` 对照)* E3 TP/FP · Prec · MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `hub_degree_threshold` | 80 | 17 / 7 | 0.708333 | 0.319406 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `17/2 · 0.8947 · 0.3590` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | 100 | 17 / 7 | 0.708333 | 0.319406 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `17/2 · 0.8947 · 0.3590` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | 120 | 17 / 7 | 0.708333 | 0.319406 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `17/2 · 0.8947 · 0.3590` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | 150 | 17 / 7 | 0.708333 | 0.319406 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `17/2 · 0.8947 · 0.3590` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | **180** | **18 / 7** | **0.720000** | **0.331363** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | **200 (Default)** | **18 / 7** | **0.720000** | **0.331363** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | **220** | **18 / 7** | **0.720000** | **0.331363** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | 250 | 18 / 14 | 0.562500 | 0.292869 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `18/9 · 0.6667 · 0.3188` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | 300 | 18 / 14 | 0.562500 | 0.292869 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `18/9 · 0.6667 · 0.3188` *(E5 同 `4/0`)* |
| `hub_degree_threshold` | **500** | **18 / 27** | **0.400000** | **0.246941** | 0 | **4 / 11** | **0.266667** | **0.124298** | 0 | `18/22 · 0.4500 · 0.2619` *(E5 同 `4/11`)* |
| `bridge_max_deg` | 2 | 15 / 7 | 0.681818 | 0.294357 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `15/2 · 0.8824 · 0.3349` *(E5 同 `4/0`)* |
| `bridge_max_deg` | **3** | **18 / 7** | **0.720000** | **0.331363** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `bridge_max_deg` | **5 (Default)** | **18 / 7** | **0.720000** | **0.331363** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `bridge_max_deg` | 8 | 18 / 9 | 0.666667 | 0.318849 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `bridge_max_deg` | 10 | 18 / 9 | 0.666667 | 0.318849 | 0 | 4 / 0 | 1.000000 | 0.240761 | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `bridge_max_deg` | **20** | **18 / 23** | **0.439024** | **0.258715** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |
| `bridge_max_deg` | **50** | **18 / 23** | **0.439024** | **0.258715** | 0 | **4 / 0** | **1.000000** | **0.240761** | 0 | `18/2 · 0.9000 · 0.3705` *(E5 同 `4/0`)* |

> **平台区间总结（Plan A, `alpha = 1.00`）**：`hub_degree_threshold` 在 E3 上于 `[180, 220]` 形成最优稳态平台（`18/7, MCC 0.3314`），在 E5 上于 `[80, 300]` 宽区间完全稳态（`4/0, MCC 0.2408`），升至 `500` 后 E3/E5 均发生显著误报退化（E3 FP `7→27`，E5 FP `0→11`）；`bridge_max_deg` 在 E3 上于 `[3, 5]` 形成最优平台（`18/7, MCC 0.3314`），放宽至 `20–50` 时 E3 FP 增至 `23`（注意旧版 `alpha=1.05` 下因阈值更高而掩盖了 `bridge_max_deg=20/50` 的误报上升），E5 在 `[2, 50]` 全区间稳态保持 `4/0`。

### 表 6(c)：特征化协议与负向消融（`Protocol 1` vs `Protocol 2`、`type_ls=0.01`、`Route 2 γ=0.25/0.50`，Seed 0，锁定 `alpha = 1.00`）

- **数据来源绝对路径**：
  - `Protocol 1` / `Protocol 2 (paper_w2v)` / `P2.2 Control (type_ls=0.01)`：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`table5_sensitivity_and_dual_protocol.dual_protocol_and_control`）
  - `Route 2 (gamma=0.25 / 0.50)`：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json`（`route2_negative_ablation_audit`）与原始归档 `/mnt/datadisk/yby/mstc/negative_ablations/route2_rare_weight_probe/probe_metrics.json`（注：原始 `probe_metrics.json` 仅存 `alpha=1.05`，`plan_a_alpha100_all_tables.json` 保留其复算的 `alpha=1.00` 与 `alpha=1.05` 全字段并逐位验证旧档一致性 `archived_alpha_1.05_verified=true`）
- **运行状态核查**：**上述全部 5 项均已在 THEIA_E3 与 THEIA_E5 完整运行（不存在 E3 `NOT_RUN` 项）**。

| 数据集 | 协议 / 负向消融项 | `alpha=1.00` TP/FP | `alpha=1.00` Prec | `alpha=1.00` Rec | `alpha=1.00` MCC | AUROC | AUPRC | `alpha=1.00` ADP | V50 FP | 含 GT 子图 / 候选总数 | 最高含 GT 候选峰值比 (`best_gt_sg_peak / VAL_max`) | 最高良性候选峰值比 (`best_benign_sg_peak / VAL_max`) | 旧版 `alpha=1.05` 对照 (`TP/FP · MCC`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| THEIA_E3 | **Protocol 1 (`train_only`, `type_ls=0.0`)** | **18 / 7** | 0.720000 | 0.152542 | 0.331363 | 0.859444 | 0.187357 | 0.933555 | 0 | `3 / 9` | **`1.0852×`** *(精确 `1.085189`)* | `1.0343×` | `18/2 · 0.3705` |
| THEIA_E3 | Protocol 2 (`paper_w2v` reuse) | **19 / 3** | 0.863636 | 0.161017 | 0.372872 | 0.849811 | 0.158304 | 0.956320 | 0 | `3 / 11` | **`1.0461×`** *(精确 `1.046056`)* | `0.7865×` | `0/0 · N/A` *(峰比 `<1.05` 被截断)* |
| THEIA_E3 | P2.2 Control (`train_only`, `type_ls=0.01`) | **18 / 10** | 0.642857 | 0.152542 | 0.313101 | 0.812971 | 0.201904 | 0.933555 | 0 | `3 / 15` | **`1.0925×`** *(精确 `1.092490`)* | `1.0107×` | `18/2 · 0.3705` |
| THEIA_E3 | Route 2 (`gamma = 0.25`, 负向消融) | **24 / 9** | 0.727273 | 0.203390 | 0.384556 | 0.784963 | 0.256271 | 0.952371 | 0 | `3 / 9` | **`1.0362×`** *(精确 `1.036177`)* | `1.0228×` | `0/0 · N/A` *(峰比 `<1.05` 被截断)* |
| THEIA_E3 | Route 2 (`gamma = 0.50`, 负向消融) | **24 / 25** | 0.489796 | 0.203390 | 0.315555 | 0.850225 | 0.214922 | 0.633390 | 0 | `3 / 14` | **`1.1361×`** *(精确 `1.136105`)* | `1.3554×` | `24/14 · 0.3584` |
| THEIA_E5 | **Protocol 1 (`train_only`, `type_ls=0.0`)** | **4 / 0** | 1.000000 | 0.057971 | 0.240761 | 0.841708 | 0.021660 | 0.999954 | 0 | `1 / 48` | **`1.0748×`** *(精确 `1.074804`)* | `0.9830×` | `4/0 · 0.2408` |
| THEIA_E5 | Protocol 2 (`paper_w2v` reuse) | **0 / 0** | N/A (0/0) | 0.000000 | N/A (0/0) | 0.845241 | 0.001436 | 0.020502 | 0 | `1 / 35` | **`0.5968×`** *(精确 `0.596756`)* | `0.8891×` | `0/0 · N/A` |
| THEIA_E5 | P2.2 Control (`train_only`, `type_ls=0.01`) | **0 / 124** | 0.000000 | 0.000000 | -0.000124 | 0.924094 | 0.001859 | 0.016347 | 0 | `1 / 59` | **`0.9823×`** *(精确 `0.982252`)* | `1.0374×` | `0/0 · N/A` |
| THEIA_E5 | Route 2 (`gamma = 0.25`, 负向消融) | **0 / 3** | 0.000000 | 0.000000 | -0.000019 | 0.810889 | 0.058406 | 0.571382 | 0 | `1 / 20` | **`0.9914×`** *(精确 `0.991415`)* | `1.0498×` | `0/0 · N/A` |
| THEIA_E5 | Route 2 (`gamma = 0.50`, 负向消融) | **0 / 21** | 0.000000 | 0.000000 | -0.000051 | 0.819152 | 0.000838 | 0.014879 | 0 | `0 / 14` | **N/A (`0 GT subgraphs`)** *(全 TEST 最高 GT 节点比 `1.1595×` 但未成簇)* | `1.1808×` | `0/18 · -0.000047` |

---

## 口径自检表

### 1. 发现的 `alpha = 1.05` 与 `alpha = 1.00` 冲突项清单（严禁混用）

| 编号 | 归档 / 仓库文件绝对路径 | 冲突位置 / 字段 | 文件内旧版 `alpha = 1.05` 口径数值 | 方案 A（`alpha = 1.00`）正确数值 | 风险等级与处理原则 |
|---|---|---|---|---|---|
| **C-1** | `/mnt/datadisk/yby/mstc/main_comparison/final_unified_comparison.json` | `datasets.THEIA_E3["MSTC-PIDS (Frozen α=1.05×val_max)"]` | E3 3-seed `6.00±10.39 / 0.67±1.15`, Prec `0.3000`, MCC `0.1235`; Best Seed 0 `18/2 (MCC 0.3705)` | E3 3-seed `11.67±10.12 / 3.00±3.61`, Prec `0.5382`, MCC `0.2301`; Best Seed 2 `17/2 (MCC 0.3590)` | **高危**：表 2 主性能只读 `plan_a_alpha100_all_tables.json` |
| **C-2** | `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/all_experiments_metrics.json`（及同目录 `.csv`、`paper_tables.tex`） | `ablations.full_framework.THEIA_E3` 与 `ablations.wo_semhead.THEIA_E3` | E3 Full `18/2 (Prec 0.9000, MCC 0.3705)`; E3 `w/o SemHead` `6/7 (Prec 0.4615, MCC 0.1532)` | E3 Full `18/7 (Prec 0.7200, MCC 0.3314)`; E3 `w/o SemHead` `24/19 (Prec 0.5581, MCC 0.3369)` | **高危**：表 4 留一法严禁从旧 `all_experiments_metrics.*` 抄数 |
| **C-3** | `/tmp/orthrus-mstc-phase2-20261122/analyses/freeze_v2_2_sensitivity/sensitivity_curves.json` 与 `sensitivity_curves.csv` | `frozen_center_params.peak_anchor_alpha = 1.05` 下的全部 E3 `hub_degree_threshold` 与 `bridge_max_deg` 扫描行 | E3 `hub 180/200/220` 为 `18/2 (MCC 0.3705)`、`500` 为 `18/22`; E3 `bridge 3/5/8/10/20/50` 全为 `18/2 (MCC 0.3705)` | E3 `hub 180/200/220` 为 `18/7 (MCC 0.3314)`、`500` 为 `18/27`; E3 `bridge 3/5` 为 `18/7`、`8/10` 为 `18/9`、`20/50` 为 `18/23 (MCC 0.2587)` | **高危**：表 6(b) 必须以 `plan_a_alpha100_all_tables.json` 的 `hub_sweep_alpha100_p21` / `bridge_sweep_alpha100_p21` 为准 |
| **C-4** | `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/all_experiments_metrics.json` | `table5_protocol_and_sensitivity`（Protocol 2 与 P2.2 Control） | E3 Protocol 2 `0/0`; E3 `type_ls=0.01` `18/2`; E5 `type_ls=0.01` `0/0` | E3 Protocol 2 `19/3 (MCC 0.3729)`; E3 `type_ls=0.01` `18/10 (MCC 0.3131)`; E5 `type_ls=0.01` `0/124 (MCC -0.0001)` | **高危**：表 6(c) 必须用 `plan_a_alpha100_all_tables.json` 的 `alpha_1.00` 分支 |
| **C-5** | `/mnt/datadisk/yby/mstc/negative_ablations/route2_rare_weight_probe/probe_metrics.json` | `probes.{E3,E5}_gamma{025,050}` | E3 `γ=0.25`: `0/0`; E3 `γ=0.50`: `24/14`; E5 `γ=0.25`: `0/0`; E5 `γ=0.50`: `0/18` | E3 `γ=0.25`: `24/9 (MCC 0.3846)`; E3 `γ=0.50`: `24/25 (MCC 0.3156)`; E5 `γ=0.25`: `0/3`; E5 `γ=0.50`: `0/21` | **高危**：均触发 3 门禁 `FAIL`，但具体 TP/FP 须用 `alpha=1.00` 值 |
| **C-6** | `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_figures/figure_source_data.csv` | `Figure 2`、`Figure 4a`、`Table 4a` 行 | 源自旧版 `all_experiments_metrics.csv`（`alpha=1.05`，如 E3 `MSTC_Ours = 18/2, MCC 0.3705`、`w/o SemHead = 6/7`） | 方案 A 终稿图源自 `plan_a_alpha100_all_tables.json`、`fig3_backbone_alpha100.csv`、`fig4_sensitivity_alpha100.csv` | **中危**：旧目录 `analyses/paper_figures/` 为 2026-11-25 历史版，已被 `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/` 取代 |
| **C-7** | `/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_3seed_gating_forensics.json` | `variants_summary.val_top3_1.05` | 3-seed 仅存 `1.05 × val_top3` | 3-seed `1.00 × val_top3` 未运行/未存档（见缺口 G-1） | **中危**：表 6(a) 引用 3-seed `val_top3` 时必须明确注明 `1.05×` 口径 |
| **C-8** | `/tmp/orthrus-mstc-phase2-20261122/src/mstc/co_anomaly_head.py:L0481` | `CoAnomalyDetector.__init__` 类默认参数 | `peak_anchor_alpha: float = 1.05`（且 `hub_degree_threshold=500`, `bridge_max_deg=50` 等 6 项类默认值不同于冻结 YAML） | `config/experiments/mstc_plan_a_alpha100_final.yml` 显式覆写为 `peak_anchor_alpha: 1.00`、`hub_degree_threshold: 200`、`bridge_max_deg: 5` | **工程提示**：开源复现文档须明确提示以方案 A YAML 覆写类默认值 |

### 2. Fig. 2 源数据显存换算专项核查（`1000` vs `1024`）

| 核查文件绝对路径 | 显存字段与换算代码行 | 是否误用 `1000` 而非 `1024`？ | 精确核查细节与数值偏差 |
|---|---|---|---|
| `/tmp/orthrus-mstc-phase2-20261122/analyses/paper_figures/figure_source_data.csv` 与 `generate_paper_figures.py` | `L221, L237, L451-L453, L560`：`peak_mib` 直接取原始 `MiB` 数值映射散点气泡面积（`0.035 * mib * 4 / pi`），图例单位为 `Peak inference GPU memory (MiB)` | **未误用 `1000`**（根本未做 GB/GiB 换算，全程保留 `MiB`） | 但该脚本为 2026-11-25 旧版（`alpha = 1.05`，仅含 ORTHRUS + 4 单尺度/MSTC 骨干，不含 VELOX/ProvFusion） |
| `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/generate_plan_a_figures.py` | **`L359, L363, L368, L372, L377, L386, L390`**：全部执行 `eval_alloc_mib / 1000.0`、`eval_resv_mib / 1000.0`、`overall_resv_mib / 1000.0`；**`L471`** 横轴标题写 `"Peak Eval GPU Memory Alloc (GB, log scale; 1 GB = 1,000 MiB)"` | **确认误用 `/ 1000.0`！** | ① 将 `MiB` 除以 `1000.0` 标作 `"GB"` 是非标准混合换算（既非二进制 `1 GiB = 1024 MiB`，也非十进制 SI `1 GB = 1000^3 B = 953.67 MiB`），导致图中所有 GPU 显存标注较真实 `GiB` 偏高 **`+2.40%`**；② 同图 `L382 / L451` 的 VELOX E5 宿主内存 `43.77 GiB` 又按 `kb / 1024^2` 换算并标注为 `43.8 GiB RAM`，造成**单图内 `MiB/1000`（标 GB）与 `KiB/1024^2`（标 GiB）两套进制混用**。 |

**Fig. 2 显存数值精确偏差对照（`generate_plan_a_figures.py` 的 `/ 1000` vs 标准 `1 GiB = 1024 MiB`）**：

| 数据集 | 系统 | 原始 Eval Alloc (MiB) | Fig. 2 误用 `/ 1000` 数值 (`GB`) | 标准 `/ 1024` 数值 (`GiB`) | 原始 Eval Resv (MiB) | Fig. 2 误用 `/ 1000` Resv (`GB`) | 标准 `/ 1024` Resv (`GiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | MSTC-PIDS | `866.55` | `0.8666` *(图注 `0.87 GB`)* | **`0.8462 GiB`** | `902.00` | `0.9020` | **`0.8809 GiB`** |
| THEIA_E3 | ORTHRUS | `2674.39` | `2.6744` *(图注 `2.67 GB`)* | **`2.6117 GiB`** | `7918.00` | `7.9180` | **`7.7324 GiB`** |
| THEIA_E3 | VELOX | `5078.61` | `5.0786` *(图注 `5.08 GB`)* | **`4.9596 GiB`** | `5120.00` | — *(未绘)* | **`5.0000 GiB`** |
| THEIA_E3 | ProvFusion | `4128.19` | `4.1282` *(图注 `4.13 GB`)* | **`4.0314 GiB`** | `6294.00` | `6.2940` *(图注 `6.29 Resv`)* | **`6.1465 GiB`** |
| THEIA_E5 | MSTC-PIDS | `1166.60` | `1.1666` *(图注 `1.17 GB`)* | **`1.1393 GiB`** | `1182.00` | `1.1820` | **`1.1543 GiB`** |
| THEIA_E5 | ORTHRUS | `4033.33` | `4.0333` *(图注 `4.03 GB`)* | **`3.9388 GiB`** | `11640.00` | `11.6400` | **`11.3672 GiB`** |
| THEIA_E5 | VELOX | `2838.47` | `2.8385` *(图注 `2.84 GB`)* | **`2.7719 GiB`** | `2892.00` | — *(未绘)* | **`2.8242 GiB`** |
| THEIA_E5 | ProvFusion | `13051.82` | `13.0518` *(图注 `13.05 GB`)* | **`12.7459 GiB`** | `20376.00` | `20.3760` *(图注 `20.38 Resv`)* | **`19.8984 GiB`** |

### 3. 残余原始记录缺口清单（严禁估算或补造）

| 编号 | 缺失项 | 影响表格 | 实际核查结果 |
|---|---|---|---|
| **G-1** | 3-Seed `1.00 × val_top3` 指标（THEIA_E3 & THEIA_E5） | 表 6(a) | `plan_a_alpha100_all_tables.json` 仅包含 Seed 0 的 `1.00× / 1.05× val_top3`；`mstc_3seed_gating_forensics.json` 仅包含 3-seed 的 `1.05× val_top3`，全盘无 3-seed `1.00× val_top3` 原始记录，已明确标注 `NOT_RECORDED`。 |
| **G-2** | 宿主峰值内存（Host RSS）部分系统/数据集缺失 | 表 3 | 仅存在 VELOX THEIA_E5（Seed 0/1/2）与 ProvFusion THEIA_E5（Seed 1/2）的 `/usr/bin/time -v` RSS 原始文件；ORTHRUS（E3/E5）、MSTC-PIDS（E3/E5）、VELOX（E3）、ProvFusion（E3 及 E5 Seed 0）均未采集宿主 RSS，已明确标注 `NOT_RECORDED`。 |
| **G-3** | `plan_a_alpha100_all_tables.json` 上游未同步两处字段（仅做提醒，本总包已规避） | 表 2 / 表 3 | ① `table2_efficiency_rtx4090` 中 VELOX 的 `train_resv_mib` / `eval_resv_mib` 为 `null`，但上游原始 `main_comparison_baselines_metrics.json` 实际存有精确值（已在本总包表 3a 补全并注明来源）；② `table1_main_comparison.*.group_a_literature_pidsmaker` 仍残留旧版 USENIX Sec'25 外部文献值（`FINAL_TABLES_PLAN_A.{md,tex}` 已覆写为 KDD'26 Table 1，表 2 仅提取本地 3-seed，不受影响）。 |
| **G-4** | `E5_gamma050`（Route 2）最高含 GT 候选子图峰值比 | 表 6(c) | 非未运行缺口，而是实验结果为 `n_gt_candidate_subgraphs = 0`（无任何含 GT 候选子图成簇），故该比值数学上无定义（记 `N/A (0 GT subgraphs)`；全 TEST 节点级 `max_gt_asym / VAL_max = 1.1595×` 仅作为附加诊断保留）。 |
