# Phase 1 验收报告：隔离环境、最小补丁与 `THREATRACE` (`THEIA_E3`) 端到端对齐验证

- **验收时间**：2026-12-09
- **验收结论**：**Phase 1 全部功能门禁 100% PASS**；但 **GPU 独占门禁未满足**（双卡仍均被外部进程 `PID 34627` 占用），已按指令暂停，等待释放/确认空卡槽后启动 Phase 2–3。

---

## 1. 隔离环境、磁盘与 `fuseblk` 冒烟验收

| 验收项 | 实测结果 | 证据路径 / 数值 |
|---|---|---|
| **PIDSMaker 6.0.0 源码锁存** | **PASS**（989 文件，0 `chmod` 错误） | [SRC_SHA256_MANIFEST_ORIGINAL.txt](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/audit/SRC_SHA256_MANIFEST_ORIGINAL.txt)（`28 MiB`） |
| **隔离 Python 3.12 环境** | **PASS**（`/dev/shm` 构建 + 等长前缀重写 + 零 `chmod` 同步，已清空 `/dev/shm` 构建暂存与 `cache/pip`） | `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/envs/pidsmaker6`（**`6.2 GiB`**，38,798 文件 + 1,154 软链）；`torch 2.14.1+cu130`、`torch_geometric 2.8.1`、`duckdb 2.0.1`、`pyarrow 26.0.1`、`gensim 4.4.0`、`nltk 3.10.4` |
| **NLTK 3.10.4 权限兼容** | **PASS**（`NLTK_ALLOW_PROXIED_URLOPEN=1` 拉取 `punkt_tab`） | 持久化备份 `cache/nltk_punkt_tab.tar.gz`（`8.3 MiB`）；运行时 `/dev/shm/yby_pm6_xdg`（`0755`, `15 MiB` RAM） |
| **RTX 4090 CUDA 13.0 计算** | **PASS** | `NVIDIA GeForce RTX 4090` 矩阵乘冒烟通过 |
| **`fuseblk` 软链与原子重命名** | **PASS** | `symlink_directory()` 与同盘 `os.replace()` 均通过 |
| **DuckDB 强制溢出冒烟** | **PASS** | `memory_limit='64MB'` + `temp_directory=/mnt/datadisk/.../tmp/duckdb_spill_smoke` 完成 400,000 行大排序溢出无报错 |
| **Parquet 同源校验** | **PASS** | `ParquetConnection("theia_e3")` 实测 `1,258,362` 节点，样本 `(186100, 'D04FDBD3-0200-0000-0000-000000000020')` 与本地冻结元数据字节级一致 |
| **根盘 `/` 零写入核查** | **PASS** | `~/.cache/pidsmaker` 不存在；`THREATRACE` 完整端到端运行期间 `/` 已用变化为 `-262,144` 字节（`0 MB` 增量）；`cache/pip` 与 `cache/conda_pkgs` 均为 `0 B` |
| **数据盘 `/mnt/datadisk` 余量** | **PASS** | 建环境 + Phase 1 跑通并剪枝大缓存后剩余 **`169.26 GiB`**（远高于 `148 GiB` 安全红线） |

---

## 2. 最小无侵入补丁与工具清单

全部修改仅落在隔离目录 `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/src/`（完整 diff 见 [pidsmaker6_repro_minimal.patch](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/src/patches/pidsmaker6_repro_minimal.patch)）：

1. **`THEIA_E3` 日期与方案 B1 注册**（`pidsmaker/config/config.py`）：`THEIA_E3.train_dates` 收窄为 `["2018-04-02", "2018-04-03", "2018-04-04", "2018-04-05"]`；注册 `min_val_loss` 选模选项。
2. **`Seed 0` 完整锁定**（`pidsmaker/utils/utils.py`, `featurization_flash.py`）：修复 `set_seed` 对 `seed=0` 的短路判断；为 `FLASH` 的 `Word2Vec` 补传 `seed=cfg.featurization.seed`。
3. **方案 B1 严格无泄漏选模与“仅选中轮次测 Test”**（`training_loop.py`, `inference_loop.py`, `tasks/evaluation.py`）：
   - `last_epoch`（`MAGIC` / `FLASH`）：前 `num_epochs-1` 轮跳过推理，仅在末轮（`epoch 11`）执行 1 次 `val + test`；
   - `min_val_loss`（`NODLINK` / `KAIROS`）：各评估节点仅跑 `split="val"` 记录良性 `val_loss` 与最佳权重，训练结束后仅对唯一选中轮次执行 1 次 `split="test"`。
4. **`MAGIC` 严格 `val` 阈值校准**（`magic_knn.py`, `node_evaluation.py`）：对 `val` 同步计算 `magic_score`，并将 `node_evaluation` 阈值来源由 `test_tw_path` 改为 `val_tw_path`（`mean(val_magic_score)`）。
5. **`FLASH` 方案 C1 因果防泄漏特征推断**（`featurization_flash.py`, `feat_inference_flash.py`, `tasks/feat_inference.py`, `data_utils.py`）：`train` 图仅用 `train` 文档、`val` 图用 `train+val`、`test` 按日因果累积 `train+val+test[<=day]`，并在 `data_utils.py` 中对 `flash` 关闭静态 `SharedNodeFeatures` 表防止跨时覆盖。
6. **6 段耗时 / 3 口径显存 / 双口径宿主 RSS 与统一 `.npz` 导出**：新增 [repro_telemetry.py](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0/pidsmaker/utils/repro_telemetry.py)、[run_baseline_measured.py](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/src/patches/run_baseline_measured.py) 与 [evaluate_pidsmaker_unified.py](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/src/patches/evaluate_pidsmaker_unified.py)（同步导出 `test` 节点预测与良性 `val` 节点连续分，离线输出 `val_max / val_p99.9 / val_p99.5` 辅助对照表）。

---

## 3. `THREATRACE` on `THEIA_E3` (`Seed 0`) 端到端功能验收结果

> **重要备注**：本次运行在 GPU 0 存在外部进程 `PID 34627`（占 `4,448 MiB`）的情况下执行，**仅作为 Phase 1 功能/对齐验收，不计入正式独占计时表**；进入 Phase 2 时将在独占空卡槽上复跑干净计时。

### 3.1 UUID 全集对齐与统一无标签评测结果

- 导出文件：[THEIA_E3_threatrace_phase1_accept_seed0_node_preds.npz](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/exports/THEIA_E3/THEIA_E3_threatrace_phase1_accept_seed0_node_preds.npz)
- 评测 JSON：[THEIA_E3_threatrace_phase1_accept_seed0_unified_eval.json](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/metrics/THEIA_E3_threatrace_phase1_accept_seed0_unified_eval.json)

| 核验项 | 实测结果 | 说明 |
|---|---|---|
| **冻结共同全集覆盖率** | **`699,295 / 699,295 (100.0000%)`** | `missing = 0`，`missing_uuid_map = 0` |
| **GT 攻击节点覆盖率** | **`118 / 118 (100.0000%)`** | `missing_gt = 0` |
| **额外尾窗节点溯源 (`extra=1,607`)** | 导出 `700,902` 节点，与本机已验证 `VELOX`（PIDSMaker Postgres 版）导出数 **`700,902` 精确到个位一致** | 根因已法医确证：PIDSMaker `build_default_graphs.py:679` 含 `or is_last_batch` 写出每日末尾不足 15 分钟尾窗，而原版 `orthrus-next` 未刷出尾窗；该 1,607 个节点中含 **`0` 个 GT 节点**，统一评测器已严格投影到冻结 `699,295` 共同分母 |
| **连续分数真实性** | **`33,057` 个不同连续分值** | 非二值伪造排序，AUROC/AUPRC/ADP 完全合法 |
| **原生判决指标** (`threatrace`, `thr=0.0`) | `TP=14`, `FP=258`, `FN=104`, `Prec=0.0515`, `Rec=0.1186`, `F1=0.0718`, `MCC=0.0779`, `AUROC=0.7219`, `AUPRC=0.0101`, `ADP=0.0863`（反向 UUID tie-break `0.0863`） | 零 `y_true` 窥探、零 Accuracy |
| **离线统一验证集阈值辅助表** | `val_max (1.6092)`: `TP=2, FP=134, F1=0.0157, MCC=0.0156`<br>`val_p999 (-0.1118)`: `TP=14, FP=272, F1=0.0693, MCC=0.0760`<br>`val_p995 (-0.1745)`: `TP=14, FP=272, F1=0.0693, MCC=0.0760` | 由导出的 `34,388` 个良性验证节点连续分离线计算 |

### 3.2 六段耗时、三口径显存与双口径宿主内存采集链路验收（非独占参考值）

- 资源 JSON：[THEIA_E3_threatrace_phase1_accept_seed0_resources.json](file:///mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/logs/THEIA_E3_threatrace_phase1_accept_seed0_resources.json)
- **6 段耗时**：预处理 `58.37 s`（构图 `51.15 s` + 特征推断 `7.18 s`）｜纯训练 `11.14 s`（5 子模型）｜验证 `0.162 s`（含落盘 `0.212 s`）｜**纯测试前向推理 `2.421 s`**（含落盘 `3.004 s`）｜后处理+导出 `22.98 s`（完整 `node_evaluation` `28.44 s`）｜端到端墙钟 `119.49 s`。
- **3 口径显存**：PyTorch Alloc 峰值 `train 250.85 MiB` / `test 268.79 MiB`｜PyTorch Reserved 峰值 `train 284.0 MiB` / `test 420.0 MiB`｜NVML 进程级峰值 `934 MiB`。
- **宿主内存**：`/usr/bin/time -v` `ru_maxrss = 4.4835 GiB`｜进程树 `PSS` 峰值 `4.6518 GiB`｜cgroup v2 `memory.peak = 4.8696 GiB`（`anon = 4.2083 GiB`）。
- **缓存清理实测**：验收归档后释放 `0.77 GiB` 重建型中间缓存，`/mnt/datadisk` 剩余 `169.26 GiB`。

---

## 4. GPU 独占门禁状态与暂停说明

2026-12-09 16:12 实测 `nvidia-smi`：

| GPU | 型号 | 已用显存 | 剩余显存 | 外部计算进程 | 独占门禁状态 |
|---|---|---:|---:|---|---|
| **GPU 0** | RTX 4090 (24 GiB) | `4,497 MiB` | `19,585 MiB` | `PID 34627` (`/mnt/datadisk/zzz/project8/lg/.venv/bin/python`, `4,448 MiB`) | **未独占（阻塞）** |
| **GPU 1** | RTX 4090 (24 GiB) | `16,573 MiB` | `7,509 MiB` | `PID 34627` (`/mnt/datadisk/zzz/project8/lg/.venv/bin/python`, `16,550 MiB`) | **未独占（阻塞）** |

**当前已严格执行暂停门禁**：双卡均仍有外部进程 `PID 34627` 占用显存，**尚未启动 Phase 2**。待您释放至少一张完全空闲的 RTX 4090 或确认空卡槽后，即可立刻按单卡独占串行顺序推进 Phase 2（含独占复跑 `THREATRACE` 干净计时 + `MAGIC` / `NODLINK` / `FLASH` / `KAIROS`）与 Phase 3。
