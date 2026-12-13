# MSTC-PIDS 四系统独立标准化宿主峰值内存（Host Peak RSS）推理补测方案

- **文档日期**：2026-12-06
- **适用定位**：仅当作者/审稿人希望在论文补充材料或独立表格中呈现 **4 个本地系统（MSTC-PIDS、ORTHRUS、VELOX、ProvFusion）在 THEIA_E3 与 THEIA_E5 上严格同口径的推理阶段宿主峰值内存** 时启用。
- **执行状态**：**本方案仅作归档设计，本次审计任务严格遵守原则，未启动任何额外 GPU 实验。**

---

## 1. 核心声明与统计口径红线

1. **不可替代历史全生命周期 RSS**：本方案测得的结果为**独立推理阶段（Inference-Only）宿主峰值内存**，**严禁**用于替换或混入历史“完整训练 + 推理全进程生命周期”的峰值 RSS（如 VELOX E5 的 `43.50 GiB` 与 ProvFusion E5 的 `23.14 GiB`）。如论文同时报告两者，必须在表头拆分为两列：
   - `Historical Full-Lifecycle Peak RSS (GiB)`（保留 `—` 给历史未采项）；
   - `Standardized Inference-Only Peak RSS (GiB)`（全部 4 系统同口径实测）。
2. **零重训与只读复现**：严格复用各系统已冻结的正式检查点（checkpoint）、已构建的特征/图缓存与官方测试集，**不修改模型权重、不修改检测阈值、不改动任何冻结归档文件**。
3. **双指标同步采集（解决多进程与外部服务遗漏问题）**：
   - **单进程内核峰值**：`/usr/bin/time -v`（读取 `wait4()` 返回的 `ru_maxrss`，单位 KiB），报告 `GiB = KiB / 1,048,576`。
   - **整棵进程树真实峰值（权威同口径指标）**：通过 Linux `systemd-run --user --scope -p MemoryAccounting=yes`（cgroup v2）在进程退出前读取 `memory.peak`（含匿名页 + 页缓存）与 `memory.stat` 中的 `anon` 峰值，或通过独立守护脚本每 `100 ms` 汇总整个进程树 `/proc/<pid>/smaps_rollup` 的 `Rss`/`Pss` 与 `VmHWM`。此举可同时捕获 ProvFusion `DataLoader(num_workers=4)` 的多进程总内存，并记录 VELOX 外部 Postgres 进程是否产生额外内存开销。

---

## 2. 统一硬件与隔离环境约束

| 配置项 | 锁定参数 |
|---|---|
| GPU 槽位 | 单卡 `NVIDIA GeForce RTX 4090`（`CUDA_VISIBLE_DEVICES=0`，独占无并发任务） |
| CPU 亲和性 | `taskset -c 0-7,16-23`（与 `table2_standardized_benchmark.json` 完全一致的 16 逻辑核对称掩码） |
| 磁盘缓存基线 | 每次测量前仅对独立工作目录同步落盘；明确区分 `cold-start`（新进程从磁盘加载已冻结权重与测试数据）统计口径，记录 `memory.peak` 与进程 `VmHWM` 两项 |
| 重复次数 | 每个 `(系统, 数据集)` 选用固定冻结种子（建议与 Best Seed 一致，或全部 3 种子各测 1 次并报告均值 ± 标准差） |
| 独立输出目录 | 新建独立只读隔离目录（如 `/mnt/datadisk/yby/mstc/rss_inference_benchmark_<timestamp>/`），禁止写入任何历史归档目录 |

---

## 3. 四系统复用冻结产物的最小推理入口清单

| 系统 | 冻结模型权重与缓存来源（只读输入） | 推理阶段执行边界（统一冷启动新进程） | 需特别注意的宿主内存项 |
|---|---|---|---|
| **MSTC-PIDS** | 权重：`mstc_phase2_1_v1/{THEIA_E3,THEIA_E5}/seed0-12epoch-20261122/best_checkpoint.pt`（或 Seed 1/2）；缓存：`mstc_phase2_1_v1/features_cache/{THEIA_E3,THEIA_E5}` | 调用 `run_mstc_phase2_semantic.py evaluate`（加载缓存 → TRAIN/VAL 因果回放 → TEST 推理 → `np.savez` → 离线 Stage-3 `CoAnomalyDetector` 可选分阶段记录） | 需同时记录“核心评估进程 RSS”与“附带离线 Stage-3 `CoAnomalyDetector` 后的端到端推理 RSS”，避免口径争议。 |
| **Native_ORTHRUS** | 权重：`E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0` 与 `p5_2_runtime_no_numeric_gates_20261108_205931/runs/*/epoch_*_checkpoint.pt`（据 `SELECTED_CHECKPOINT_LOCK.json` 指定最佳 epoch）；缓存：原只读图特征缓存 | 仅执行 `selected_inference` 独立子进程（加载锁定权重 → 回放/测试流式推理 → 输出原始事件分数），不重新训练 6 epochs | 原运行将 `selected_validation` 与 `test_events_raw` 合在同一推理进程内，补测应分别记录“纯 TEST 推理”与“原 `selected_inference` 入口”两项，以便溯源对比。 |
| **VELOX** | 冻结模型/W2V/edge_embeds 缓存：`/mnt/datadisk/yby/baselines/velox_artifacts/{featurization,preprocessing,detection}/`（须先核查是否存在可复用的 `best_epoch` 权重文件；若 `PIDSMaker` 历史仅保留了每轮 CSV 而未保留 `.pt` 权重，则无法跳过训练直接纯推理，需在方案中明确标注前置检查） | 优先尝试加载已缓存 `edge_embeds` + 冻结权重直接运行 `orthrus_gnn_testing.py`（仅测试阶段 + 可选 `node_evaluation.py`）；启动时测量是否依赖 `/dev/shm` Postgres（如全量图已落盘为 `.pt` 文件则无需起库） | 需明确区分**是否包含 `load_all_datasets` 全量加载**（THEIA_E5 全量 `edge_embeds` 载入内存即占主要宿主 RSS）与**是否包含外部 Postgres 内存**。 |
| **ProvFusion** | 冻结图数据：`provfusion_artifacts/merged_data/THEIA_{E3,E5}_schemeA.pt`；已保存中间结果：`provfusion_artifacts/middle_results/THEIA_{E3,E5}_seed*.pt`（先核查其中是否已含 MAE 嵌入与 LP 权重） | 加载 `.pt` 图数据与冻结权重，仅执行 TEST 嵌入前向 + Link Prediction 推理 + kNN 评分 + 节点聚合，跳过 MAE 20/500 epochs 与 LP 50/10 epochs 训练 | `DataLoader(num_workers=4)` 会派生 4 个子进程，必须使用 cgroup v2 `memory.peak` 或 `smaps_rollup` 进程树求和，不可仅看 `/usr/bin/time -v` 单进程值。 |

---

## 4. 标准化采集包装脚本模板（示意，未执行）

```bash
#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="/mnt/datadisk/yby/mstc/rss_inference_benchmark_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

run_measured() {
  local TAG="$1"; shift
  local TIME_LOG="$OUT_DIR/${TAG}_gnu_time.txt"
  local CGROUP_LOG="$OUT_DIR/${TAG}_cgroup_peak.txt"

  # 1. 利用 systemd-run cgroup v2 记录整棵进程树真实 memory.peak（匿名页+缓存）
  # 2. 内层 /usr/bin/time -v 记录主进程内核 ru_maxrss (KiB)
  # 3. 固定 GPU 0 与对称 CPU 掩码 0-7,16-23
  CUDA_VISIBLE_DEVICES=0 \
  taskset -c 0-7,16-23 \
  /usr/bin/time -v -o "$TIME_LOG" \
    "$@" > "$OUT_DIR/${TAG}.stdout.log" 2> "$OUT_DIR/${TAG}.stderr.log"

  echo "[DONE] $TAG -> $(grep 'Maximum resident set size' "$TIME_LOG")"
}
```

> **验收标准**：
> 1. 输出统一 CSV，包含字段：`dataset, method, seed, phase_scope, ru_maxrss_kib, ru_maxrss_gib, cgroup_anon_peak_gib, cgroup_total_peak_gib, peak_vram_alloc_mib, peak_vram_alloc_gib, infer_wall_sec`。
> 2. 所有换算严格采用 `1 GiB = 1,024 MiB = 1,048,576 KiB`，输出文件附 SHA-256 校验清单。
> 3. 补测结果仅进入新增的“同口径纯推理资源对比表”，严禁覆盖历史全生命周期 RSS 记录。
