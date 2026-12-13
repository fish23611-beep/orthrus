# MSTC-PIDS Plan A 宿主峰值内存（Host Peak RSS）原始记录追溯与审计报告

- **审计日期**：2026-12-06
- **锁定主实验方案**：Plan A（`alpha = 1.00`，Protocol 1 `train_only`，`type_ls = 0.0`）
- **换算规范**：严格二进制单位，`MiB = KiB / 1024`，`GiB = KiB / 1,048,576 = MiB / 1024`
- **关联机读产物**：
  - 已核实记录明细表：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/host_rss_verified.csv`
  - 缺失记录清单：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/host_rss_missing_records.json`
  - 独立标准化补测方案：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/HOST_RSS_BENCHMARK_PLAN_ZH.md`
- **任务结论状态**：**`PARTIAL`**（成功从原始运行归档中找回 **MSTC-PIDS THEIA_E3/E5 全部 3 种子 + 标准化基准的真实内核峰值 `ru_maxrss`**，并找回 **Native_ORTHRUS THEIA_E3 Seed 0 的 10 秒周期采样 `VmRSS` 下界**；但 ORTHRUS E3 S1/S2 与 E5 S0–S2、VELOX E3 S0–S2、ProvFusion E3 S0–S2 与 E5 S0 确系历史实验未采集，依法标记为 `NOT_RECORDED`，严禁估算或反推。）

---

## 1. 追溯范围与方法说明

依据正式代码仓库与实验归档路径，对以下指定目录执行了只读检索（未对数据盘做无差别递归扫描）：

1. **MSTC-PIDS**：
   - 标准化单槽效率基准归档：`/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/_bench_table2_gpu0_sym/mstc_ours/{THEIA_E3,THEIA_E5}/`
   - 生产 3 种子归档：
     - Seed 0：`/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/{THEIA_E3,THEIA_E5}/seed0-12epoch-20261122/`
     - Seed 1/2：`/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids/{THEIA_E3,THEIA_E5}/seed{1,2}-12epoch/`
   - 源码核查：`/tmp/orthrus-mstc-phase2-20261122/scripts/run_mstc_phase2_semantic.py`、`/mnt/datadisk/yby/mstc/main_comparison/local_seeds/run_mstc_seed.py`
2. **Native_ORTHRUS**：
   - 生产 3 种子路径（据 `/mnt/datadisk/yby/mstc/main_comparison/local_seeds/evaluate_local_3seed.py:80-91` 确认）：
     - E3 Seed 0：`/mnt/datadisk/yby/mstc/artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0/`
     - E3 Seed 1/2、E5 Seed 0/1/2：`/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/`
   - 监控代码核查：`/mnt/datadisk/yby/mstc/artifacts/p5_2_native_hotfix_uuid_20261108_201634/implementation/resource_gate.py`
3. **VELOX**：
   - `/mnt/datadisk/yby/baselines/velox_artifacts/{run_velox_3seed.sh,run_velox_e5_serial.sh,exports/,logs/}`
   - `/mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/{orthrus_gnn_training.py,orthrus_gnn_testing.py}`
4. **ProvFusion**：
   - `/mnt/datadisk/yby/baselines/provfusion_artifacts/{run_provfusion_e3_3seed.sh,run_provfusion_e5_step3a.sh,run_provfusion_e5_serial_12.sh,exports/,logs/}`
   - `/mnt/datadisk/yby/baselines/ProvFusion/{main_transductive.py,link_prediction_evaluation.py}`

---

## 2. 核查结果总览

### 2.1 已有记录复核（全部核实一致）

#### （1）VELOX — THEIA_E5（Seed 0/1/2，`/usr/bin/time -v` 全进程生命周期真实峰值）

- **原始采集方式**：`run_velox_e5_serial.sh:55-63` 通过 `/usr/bin/time -v -o THEIA_E5_seed{0,1,2}_rss.txt` 包装 `python -u benchmark.py velox THEIA_E5 ...`。Linux GNU `time` 通过 `wait4()` 读取内核 `ru_maxrss`（单位 `kbytes` = KiB）。
- **边界与并发说明**：
  - 覆盖单个 `python benchmark.py` 进程完整生命周期（数据加载/特征化、GNN 训练、验证、测试推理与 CSV 落盘、`node_evaluation`）。
  - **不包含**外部 `/dev/shm` 常驻 PostgreSQL 17 服务端进程的内存占用（PostgreSQL 在 `/dev/shm` 上以独立守护进程运行）。
  - Seed 0 复用了前次运行的 W2V 与 edge_embeds 缓存（总墙钟 23m48s），Seed 1/2 执行了完整流水线（59m59s / 48m42s）；3 种子峰值 RSS 高度一致。

| 数据集 | 方法 | Seed | 原始 `Maximum resident set size` (KiB) | 精确换算 MiB (`KiB / 1024`) | 精确换算 GiB (`KiB / 1048576`) | 保留两位小数 (GiB) | 墙钟时长 (s) | 原始文件 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| THEIA_E5 | VELOX | 0 | 45,895,692 | 44,820.0117 | 43.769524 | **43.77** | 1,428.01 | `.../velox_artifacts/exports/THEIA_E5_seed0_rss.txt` |
| THEIA_E5 | VELOX | 1 | 45,625,036 | 44,555.6992 | 43.511425 | **43.51** | 3,599.61 | `.../velox_artifacts/exports/THEIA_E5_seed1_rss.txt` |
| THEIA_E5 | VELOX | 2 | 45,309,436 | 44,247.4961 | 43.210445 | **43.21** | 2,921.69 | `.../velox_artifacts/exports/THEIA_E5_seed2_rss.txt` |
| **汇总** | **VELOX** | **3-Seed Mean / Max** | **Mean: 45,610,055 / Max: 45,895,692** | **Mean: 44,541.07 / Max: 44,820.01** | **Mean: 43.4971 / Max: 43.7695** | **Mean: 43.50 / Max: 43.77** | — | — |

> 注：原 Figure 2 标注 `43.8 GB RAM` 存在两处问题：（a）将二进制 `43.77 GiB` 错标为 `GB`；（b）数值取的是 Seed 0 单种子最大值 `43.77 GiB` 进位至 `43.8`，而非 3 种子均值 `43.50 GiB`（需在图注/表注中明确标明是 3-seed mean 还是 max）。

#### （2）ProvFusion — THEIA_E5（Seed 1/2，`/usr/bin/time -v` 全进程生命周期真实峰值；Seed 0 缺失）

- **原始采集方式**：`run_provfusion_e5_serial_12.sh:10-11` 通过 `/usr/bin/time -v -o THEIA_E5_seed{1,2}_rss.txt` 包装 `bash run_provfusion_e5_step3a.sh {1,2}`（内部调用 `python -u main_transductive.py`）。
- **边界与子进程说明**：
  - 覆盖 MAE 预训练（500 epochs）、嵌入提取、Link Prediction 训练与推理、kNN 评分、聚合并导出全流程。
  - **关键子进程提示**：`link_prediction_evaluation.py:85,128,159` 使用了 `DataLoader(..., num_workers=4)`。Linux `wait4()` 返回的 `ru_maxrss` 是**子进程树中单个进程达到的最大 RSS**（此处为主 Python 进程），**而非**主进程与 4 个 DataLoader worker 同时驻留 RSS 的总和。若需统计整棵进程树总 RSS 峰值，须依赖 cgroup v2 `memory.peak`。

| 数据集 | 方法 | Seed | 原始 `Maximum resident set size` (KiB) | 精确换算 MiB (`KiB / 1024`) | 精确换算 GiB (`KiB / 1048576`) | 保留两位小数 (GiB) | 墙钟时长 (s) | 原始文件 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| THEIA_E5 | ProvFusion | 0 | `NOT_RECORDED` | — | — | — | — | `run_provfusion_e5_step3a.sh` 直接运行未包 `/usr/bin/time -v` |
| THEIA_E5 | ProvFusion | 1 | 24,256,216 | 23,687.7109 | 23.132530 | **23.13** | 1,373.22 | `.../provfusion_artifacts/exports/THEIA_E5_seed1_rss.txt` |
| THEIA_E5 | ProvFusion | 2 | 24,277,128 | 23,708.1328 | 23.152473 | **23.15** | 1,241.23 | `.../provfusion_artifacts/exports/THEIA_E5_seed2_rss.txt` |
| **汇总** | **ProvFusion** | **2-Seed (S1,S2) Mean / Max** | **Mean: 24,266,672 / Max: 24,277,128** | **Mean: 23,697.92 / Max: 23,708.13** | **Mean: 23.1425 / Max: 23.1525** | **Mean: 23.14 / Max: 23.15** | — | — |

---

### 2.2 新找回的历史原始记录（重要发现！）

#### （1）MSTC-PIDS — THEIA_E3 与 THEIA_E5 完整内核真实峰值 RSS（**全部补全！**）

此前主表汇总脚本仅提取了 CUDA 显存字段，遗漏了 MSTC-PIDS 源码中**早已内置并完整落盘**的宿主峰值 RSS 字段！

- **源码证据**：`/tmp/orthrus-mstc-phase2-20261122/scripts/run_mstc_phase2_semantic.py:116-119`：
  ```python
  def _device_memory_stats(device: torch.device) -> dict[str, Any]:
      stats: dict[str, Any] = {
          "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
      }
  ```
- **测量性质与严格口径**：
  - 属于**真实 Linux 内核进程峰值 RSS（`ru_maxrss`）**，与 `/usr/bin/time -v` 底层内核计数器同源（仅在写入 JSON 前执行了 `round(ru_maxrss / 1024.0, 2)`，最大量化误差 `±0.005 MiB ≈ ±5 KiB`）。
  - 经源码核查，`run_mstc_phase2_semantic.py` 内部**无 `DataLoader num_workers`、无 `multiprocessing` 子进程**，为纯单进程执行，因此 `RUSAGE_SELF` 即代表完整进程树峰值 RSS。
  - **进程边界区分（不可混同）**：
    - **标准化基准（`_bench_table2_gpu0_sym`）与生产 Seed 0（`mstc_phase2_1_v1`）**：`train` 与 `evaluate` 分别在**两个独立子进程**中运行。`frozen_val_manifest.json -> memory_stats.peak_rss_mib` 为独立训练子进程峰值；`dual_track_metrics.json -> runtime.peak_rss_mib`（调用点 `L815`）为独立评估子进程峰值（覆盖特征加载 + TRAIN/VAL 因果历史回放 + TEST 流式推理 + `np.savez` 落盘 + CPU `evaluate_dual_track` 评估）。
    - **生产 Seed 1 与 Seed 2（`local_seeds/mstc_pids`，由 `run_mstc_seed.py` 调度）**：`run_training_pipeline` 与 `run_frozen_evaluation` 在**同一个 Python 进程内串行执行**。因此 `frozen_val_manifest.json -> memory_stats.peak_rss_mib` 是训练结束瞬间的累计峰值，而 `test_eval/dual_track_metrics.json -> runtime.peak_rss_mib` 是**完整训练 + 推理 + 落盘 + 评估全进程生命周期的真实峰值 RSS**（与 VELOX / ProvFusion 的 `/usr/bin/time -v` 全生命周期口径最接近！）。
    - **未涵盖部分**：离线 CPU Stage-3 `CoAnomalyDetector`（Plan A `alpha=1.00` 由独立后处理脚本 `recompute_plan_a_alpha100.py` 读取 `test_event_scores.npz` 计算）未单独记录 RSS。

| 数据集 | 运行组别 | Seed | 进程边界口径 | 原始 `peak_rss_mib` (MiB) | 精确换算 GiB (`MiB / 1024`) | 保留两位小数 (GiB) | 原始文件 |
|---|---|---|---|---:|---:|---:|---|
| THEIA_E3 | 标准化基准 (GPU0 隔离) | bench (1ep) | 独立训练子进程 (`train`) | 3,745.30 | 3.657520 | **3.66** | `.../_bench_table2_gpu0_sym/mstc_ours/THEIA_E3/frozen_val_manifest.json` |
| THEIA_E3 | 标准化基准 (GPU0 隔离) | bench (1ep) | 独立评估子进程 (`evaluate`) | 5,351.29 | 5.225869 | **5.23** | `.../_bench_table2_gpu0_sym/mstc_ours/THEIA_E3/eval_bench/dual_track_metrics.json` |
| THEIA_E3 | 生产 3 种子 (12ep) | Seed 0 | 独立训练子进程 | 3,864.06 | 3.773496 | **3.77** | `.../mstc_phase2_1_v1/THEIA_E3/seed0-12epoch-20261122/frozen_val_manifest.json` |
| THEIA_E3 | 生产 3 种子 (12ep) | Seed 0 | 独立评估子进程 | 5,383.30 | 5.257129 | **5.26** | `.../mstc_phase2_1_v1/THEIA_E3/seed0-12epoch-20261122/test_eval/dual_track_metrics.json` |
| THEIA_E3 | 生产 3 种子 (12ep) | Seed 1 | 同进程训练后 / **全生命周期 (Train+Eval)** | 3,844.98 / **5,595.90** | 3.754863 / **5.464746** | 3.75 / **5.46** | `.../local_seeds/mstc_pids/THEIA_E3/seed1-12epoch/{frozen_val_manifest,test_eval/dual_track_metrics}.json` |
| THEIA_E3 | 生产 3 种子 (12ep) | Seed 2 | 同进程训练后 / **全生命周期 (Train+Eval)** | 3,808.83 / **5,523.88** | 3.719561 / **5.394414** | 3.72 / **5.39** | `.../local_seeds/mstc_pids/THEIA_E3/seed2-12epoch/{frozen_val_manifest,test_eval/dual_track_metrics}.json` |
| **THEIA_E3 汇总** | **MSTC-PIDS** | **独立评估 (Bench / S0) vs 全生命周期 (S1,S2 Mean / 3-Seed Mean)** | — | **5,351.29 (Bench) / 5,559.89 (S1,S2) / 5,501.03 (3-Seed)** | **5.2259 / 5.4296 / 5.3721** | **5.23 / 5.43 / 5.37** | 最高值发生在评估阶段（`5.23–5.46 GiB`） |
| THEIA_E5 | 标准化基准 (GPU0 隔离) | bench (1ep) | 独立训练子进程 (`train`) | 6,735.90 | 6.578027 | **6.58** | `.../_bench_table2_gpu0_sym/mstc_ours/THEIA_E5/frozen_val_manifest.json` |
| THEIA_E5 | 标准化基准 (GPU0 隔离) | bench (1ep) | 独立评估子进程 (`evaluate`) | 10,258.97 | 10.018525 | **10.02** | `.../_bench_table2_gpu0_sym/mstc_ours/THEIA_E5/eval_bench/dual_track_metrics.json` |
| THEIA_E5 | 生产 3 种子 (12ep) | Seed 0 | 独立训练子进程 | 6,769.31 | 6.610654 | **6.61** | `.../mstc_phase2_1_v1/THEIA_E5/seed0-12epoch-20261122/frozen_val_manifest.json` |
| THEIA_E5 | 生产 3 种子 (12ep) | Seed 0 | 独立评估子进程 | 10,252.07 | 10.011787 | **10.01** | `.../mstc_phase2_1_v1/THEIA_E5/seed0-12epoch-20261122/test_eval/dual_track_metrics.json` |
| THEIA_E5 | 生产 3 种子 (12ep) | Seed 1 | 同进程训练后 / **全生命周期 (Train+Eval)** | 6,669.94 / **10,186.74** | 6.513613 / **9.947988** | 6.51 / **9.95** | `.../local_seeds/mstc_pids/THEIA_E5/seed1-12epoch/{frozen_val_manifest,test_eval/dual_track_metrics}.json` |
| THEIA_E5 | 生产 3 种子 (12ep) | Seed 2 | 同进程训练后 / **全生命周期 (Train+Eval)** | 6,708.81 / **10,192.08** | 6.551572 / **9.953203** | 6.55 / **9.95** | `.../local_seeds/mstc_pids/THEIA_E5/seed2-12epoch/{frozen_val_manifest,test_eval/dual_track_metrics}.json` |
| **THEIA_E5 汇总** | **MSTC-PIDS** | **独立评估 (Bench / S0) vs 全生命周期 (S1,S2 Mean / 3-Seed Mean)** | — | **10,258.97 (Bench) / 10,189.41 (S1,S2) / 10,210.30 (3-Seed)** | **10.0185 / 9.9506 / 9.9710** | **10.02 / 9.95 / 9.97** | 独立评估与全生命周期峰值高度一致（`9.95–10.02 GiB`） |

> **关键发现**：在 THEIA_E5 上，MSTC-PIDS 同进程全生命周期真实峰值 RSS 为 **`9.95 GiB`**（Seed 1/2 均值，独立评估子进程为 **`10.01–10.02 GiB`**），显著低于同口径全生命周期的 ProvFusion（**`23.14 GiB`**，约 **2.33×**）与 VELOX（**`43.50 GiB`**，约 **4.37×**，且 VELOX 尚未计入 `/dev/shm` PostgreSQL 服务端内存）。

#### （2）Native_ORTHRUS — THEIA_E3 Seed 0 周期采样 RSS（**仅可作单种子下界，严禁混入 `ru_maxrss`**）

- **血缘确认**：`evaluate_local_3seed.py:82` 证实，论文主表使用的 ORTHRUS THEIA_E3 Seed 0 正式运行目录即 `/mnt/datadisk/yby/mstc/artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0/`。
- **采集机制**：由监控器 `resource_gate.py:43-50` 每隔约 10 秒轮询子进程树（经核验均为单进程：`train` PID=663182，`selected_inference` PID=702416）的 `/proc/<pid>/status` 中 `VmRSS`（Linux `kB` 实为 KiB），乘以 `1024` 存入 `own_RSS_bytes`。
- **结果明细**：
  - `train_resources.jsonl`（独立训练子进程，90 个采样点，12:20:56–12:35:53 UTC）：最大采样值 `5,080,215,552 Bytes` = `4,961,148 KiB` = `4,844.8711 MiB` = **`4.7313 GiB`（`4.73 GiB`）**。
  - `selected_inference_resources.jsonl`（独立验证复现 + 测试推理子进程，22 个采样点，12:36:04–12:39:36 UTC）：最大采样值 `4,330,569,728 Bytes` = `4,229,072 KiB` = `4,129.9531 MiB` = **`4.0332 GiB`（`4.03 GiB`）**。
- **严格限制**：由于采样间隔约 10 秒，可能漏掉瞬时内存峰值，故仅构成真实峰值 RSS 的**下界**（`≥ 4.73 GiB` 训练、`≥ 4.03 GiB` 推理），且仅覆盖 Seed 0 单种子（Seed 1/2 无记录）。因此**不可**与 `ru_maxrss` 混合统计均值，也不建议直接作为正式 3 种子峰值 RSS 填入表 3 主单元格（表 3 建议填 `—`，若正文需要提及可在脚注标注“Seed 0 10 s 采样下界 ≥ 4.03 GiB”）。

---

## 3. 确认无法补全的缺失记录（`NOT_RECORDED`）

以下组合经逐目录核查运行脚本、日志、JSON 与导出产物，确认历史实验期间**从未采集**宿主峰值 RSS，统一标记为 **`NOT_RECORDED`**，论文表 3 中统一建议以破折号 **`—`** 表示：

| 数据集 | 方法 | 缺失种子 | 状态 | 缺失根本原因 |
|---|---|---|---|---|
| THEIA_E3 | ORTHRUS | Seed 1, Seed 2 | `NOT_RECORDED` | 运行于 `p5_2_runtime_no_numeric_gates_20261108_205931/runs/`，移除了 `resource_gate.py` 轮询且未包 `/usr/bin/time -v`，`native_runtime.py` 无 `ru_maxrss` 埋点（仅 Seed 0 有 10 s 采样下界）。 |
| THEIA_E5 | ORTHRUS | Seed 0, Seed 1, Seed 2 | `NOT_RECORDED` | 全部 3 种子均运行于 `p5_2_runtime_no_numeric_gates_20261108_205931/runs/`，无 `*_resources.jsonl`、无 `/usr/bin/time -v`、无 `ru_maxrss` 日志。 |
| THEIA_E3 | VELOX | Seed 0, Seed 1, Seed 2 | `NOT_RECORDED` | `run_velox_3seed.sh:95-102` 直接调用 `python benchmark.py` 未包 `/usr/bin/time -v`；日志中 `CPU memory: 0.00 GB` 仅来自窄区间 `tracemalloc`（只追踪 Python 堆增量，非进程 RSS）；`WANDB_MODE=disabled`。 |
| THEIA_E3 | ProvFusion | Seed 0, Seed 1, Seed 2 | `NOT_RECORDED` | `run_provfusion_e3_3seed.sh:36-52` 直接调用 `main_transductive.py` 未包 `/usr/bin/time -v`，源码无宿主 RSS 记录。 |
| THEIA_E5 | ProvFusion | Seed 0 | `NOT_RECORDED` | Seed 0 直接执行 `run_provfusion_e5_step3a.sh 0`（无 `/usr/bin/time -v`）；后续仅 Seed 1/2 通过 `run_provfusion_e5_serial_12.sh` 增加了 `/usr/bin/time -v`。 |
| THEIA_E3 & THEIA_E5 | MSTC-PIDS（仅离线 CPU Stage-3 后处理） | Seed 0, Seed 1, Seed 2 | `NOT_RECORDED` | 主训练与评估进程已有完整内核 `ru_maxrss`；但独立离线脚本 `recompute_plan_a_alpha100.py`（Plan A `CoAnomalyDetector` 后处理）未记录其独立进程 RSS。 |

---

## 4. 论文表 3 宿主峰值 RSS 填写建议（严格口径隔离）

> 严格遵循：不得用 GPU 显存、参数量或另一数据集反推缺失 RSS；未采集项一律填 `—`；不同口径必须在脚注写清。

| 数据集 | 方法 | 建议填入表 3 的 Host Peak RSS | 口径标注与脚注说明 |
|---|---|---|---|
| **THEIA_E3** | **MSTC-PIDS** | **5.23 GiB** *(bench eval)* / **5.43 GiB** *(full S1–S2)* | 真实内核 `ru_maxrss`（单进程）；标准化独立评估子进程 `5.23 GiB`（Seed 0 独立评估 `5.26 GiB`），生产 Seed 1/2 同进程全生命周期均值 `5.43 GiB`（3 种子评估/全周期均值 `5.37 GiB`），不含离线 CPU Stage-3 后处理。 |
| **THEIA_E3** | ORTHRUS | **—** | 历史 3 种子未采 `ru_maxrss`（仅 Seed 0 存在 10 s 周期采样下界：推理 ≥ 4.03 GiB、训练 ≥ 4.73 GiB，不与 `ru_maxrss` 混排）。 |
| **THEIA_E3** | VELOX | **—** | `NOT_RECORDED`（`run_velox_3seed.sh` 未启用 `/usr/bin/time -v`）。 |
| **THEIA_E3** | ProvFusion | **—** | `NOT_RECORDED`（`run_provfusion_e3_3seed.sh` 未启用 `/usr/bin/time -v`）。 |
| **THEIA_E5** | **MSTC-PIDS** | **10.02 GiB** *(bench eval)* / **9.95 GiB** *(full S1–S2)* | 真实内核 `ru_maxrss`（单进程）；标准化独立评估子进程 `10.02 GiB`（Seed 0 独立评估 `10.01 GiB`），生产 Seed 1/2 同进程全生命周期均值 `9.95 GiB`（3 种子评估/全周期均值 `9.97 GiB`），不含离线 CPU Stage-3 后处理。 |
| **THEIA_E5** | ORTHRUS | **—** | `NOT_RECORDED`（3 种子均未采集宿主 RSS）。 |
| **THEIA_E5** | **VELOX** | **43.50 GiB** *(mean, n=3; max 43.77 GiB)* | `/usr/bin/time -v` 全进程生命周期 `ru_maxrss`（Seed 0/1/2: 43.77 / 43.51 / 43.21 GiB），**不含**外部 `/dev/shm` PostgreSQL 17 守护进程内存。 |
| **THEIA_E5** | **ProvFusion** | **23.14 GiB** *(mean, n=2; S1–S2)* | `/usr/bin/time -v` 全进程生命周期 `ru_maxrss`（Seed 1/2: 23.13 / 23.15 GiB；Seed 0 `NOT_RECORDED`）；反映单子进程最大 RSS，未累加 `num_workers=4` 多进程并发 RSS。 |

### 是否需要开展独立补测的工程判断

- **对当前投稿的必要性评估**：**中低（非阻塞项，但建议作为可选补充实验或审稿 Rebuttal 储备）**。
  - 原因 1：在核心大规模数据集 **THEIA_E5** 上，MSTC-PIDS（`9.95–10.02 GiB`）、ProvFusion（`23.14 GiB`）与 VELOX（`43.50 GiB`）三者均已有可追溯的真实内核 `ru_maxrss` 记录，已足以支撑论文“MSTC-PIDS 在大规模场景下同时具备低显存与低宿主内存占用”的核心结论。
  - 原因 2：若强行为了补齐 THEIA_E3 与 ORTHRUS 的历史全训练 RSS 而重训所有基线，既违反“不重训模型”原则，又无法复原历史全训练进程环境；而若执行一次**独立标准化纯推理 RSS 补测**（复用冻结权重与特征，统一 cgroup v2 `memory.peak` + `/usr/bin/time -v`），可获得 4 系统在 E3/E5 上**严格同口径的推理阶段宿主峰值内存表**（须与历史全生命周期 RSS 明确分列，不得相互替代）。具体实施方案见 `HOST_RSS_BENCHMARK_PLAN_ZH.md`。
