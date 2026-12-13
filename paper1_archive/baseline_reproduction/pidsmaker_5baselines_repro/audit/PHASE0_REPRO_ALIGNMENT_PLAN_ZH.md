# Phase 0 审计报告与对齐方案：基于 PIDSMaker 的 5 外部基线本地同条件复现（THEIA_E3 & THEIA_E5）

> **阶段状态**：Phase 0 只读预检已完成，**未修改任何既有代码仓与归档，未安装依赖，未下载数据，未启动 GPU 训练**。本文档供逐项审阅与决策确认；获批后方可进入 Phase 1–3 执行。
>
> **审计时间**：2026-12-09
> **审计范围**：存储与 `fuseblk` 兼容性、PIDSMaker 版本锁定、数据划分与共同 UUID 全集对齐、5 基线（`THREATRACE` / `NODLINK` / `MAGIC` / `FLASH` / `KAIROS`）源码级泄漏与连续分数真实性核查、资源预算与分阶段执行方案。

---

## 1. 硬件、存储与非 POSIX 数据盘（`fuseblk`）风险审计

### 1.1 宿主机与磁盘实测快照

| 资源项 | 实测规格与状态（2026-12-09） | 备注 / 风险提示 |
|---|---|---|
| **CPU** | Intel Core i9-13900K（13th Gen） | 与本地 4 方法标准化评测掩码 `taskset -c 0-7,16-23`（16 逻辑核）一致 |
| **宿主内存 / Swap** | `125 GiB` 总内存（可用 `111 GiB`），`8.0 GiB` Swap | 远高于 5 基线实测峰值（上游 E5 最大 `15.41 GB` PSS） |
| **GPU（双卡）** | 2 × NVIDIA GeForce RTX 4090（每卡 `24,564 MiB`），驱动 `580.196.07`（CUDA `13.0`） | **当前外部占用告警**：进程 PID `34627`（`.../project8/lg/.venv/bin/python`）正占用 GPU 0 `4,448 MiB`、GPU 1 `16,550 MiB`；进入 Phase 2–3 前必须等待独占空卡槽 |
| **根盘 `/`** | `/dev/nvme0n1p2`，`ext4`，总 `1.8T`，可用 **`127 GiB`**（已用 `93%`） | **硬约束：本任务新增根盘占用目标严格为 `0 MB`** |
| **数据盘 `/mnt/datadisk`** | `/dev/sda`，**`fuseblk`（NTFS）**，总 `7.3T`，可用 **`176 GiB`**（已用 **`98%`**） | **高优先级空间告警**：仅余 `176 GiB`（略高于既有 `download_datasets.py` 的 `150 GiB` 软红线），必须规划磁盘上限与阶段性清理策略 |
| **内存盘 `/dev/shm`** | `tmpfs`，总 `63 GiB`，可用 **`63 GiB`**（已用 `1%`） | 完整 POSIX 文件系统、**零根盘写入**，可用于环境暂存构建与 NLTK 权限兼容 |
| **系统度量工具** | `/usr/bin/time`、`systemd-run --user --scope -p MemoryAccounting=yes`（**实测 PASS**）、`taskset`、`rsync` | 满足单进程 `ru_maxrss` + 整棵进程树 cgroup v2 `memory.peak` 采集条件 |

挂载参数实测（`findmnt`）：
- `/`：`/dev/nvme0n1p2 on / type ext4 (rw,relatime)`
- `/mnt/datadisk`：`/dev/sda on /mnt/datadisk type fuseblk (rw,relatime,user_id=0,group_id=0,default_permissions,allow_other,blksize=4096)`

### 1.2 非 POSIX 数据盘（`fuseblk` / NTFS）专项兼容性核查

基于实测挂载参数、既有 `/mnt/datadisk/yby/envs/{velox,provfusion}` 与 `download_datasets.py` 历史记录，以及对 PIDSMaker 6.0.0 全仓系统调用的静态审计，逐项核查结果如下：

| 核查项 | `fuseblk` 实测/源码状态 | 潜在故障点 | 零根盘占用工程对策 |
|---|---|---|---|
| **符号链接 (`os.symlink`)** | **支持**（`/mnt/datadisk/yby/envs/velox/bin/` 与 `pidsmaker_5_datasets/_venv/bin/` 已有存活软链 `lrwxrwxrwx`） | PIDSMaker `tasks/transformation.py:33` 调用 `symlink_directory()`（`utils.py:508`）链接无变换图目录 | 直接可用；Phase 1 冒烟时再做一次单目录验证 |
| **可执行权限 (`+x`)** | **支持**（挂载参数默认全部文件 `-rwxrwxrwx`；`envs/velox/bin/python` 可直接执行） | 无执行位阻塞 | 直接可用 |
| **`chmod` / `chown` / `shutil.copy2`** | **不兼容（返回 `EPERM`）**：全部文件属主为 `root:root`，非 root 用户 `yby` 调用 `chmod`/`utime` 失败 | ① `pip`/`micromamba`/`uv` 直接向 `/mnt/datadisk` 安装包或缓存 wheel 时 `shutil.copy2` 报 `EPERM`；<br>② **重大隐藏坑**：PIDSMaker 6.0.0 在 `pidsmaker/utils/utils.py:34-56` 导入期调用 `os.chmod(NLTK_DIR, 0o755)`，且 `nltk==3.10.4` **拒绝读取/写入 `0777`（组/其他用户可写）目录**！若 `XDG_CACHE_HOME` 落在 `/mnt/datadisk`，`os.chmod` 报 `OSError` 提前返回，导致 NodLink/FLASH 分词崩溃 | ① **隔离环境搭建**：复用本机已验证的 `/mnt/datadisk/yby/envs/build_baseline_envs.sh` 零根盘方案——在 `/dev/shm`（63 GiB POSIX tmpfs）构建环境、等长前缀重写后 `rsync -rl --no-perms --no-owner --no-group --no-times` 同步至数据盘，**0 MB 根盘写入**；<br>② **NLTK 3.10.4 兼容**：将 `punkt_tab` 压缩归档持久化存于 `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/cache/nltk_punkt_tab.tar.gz`（约 35 MB），每次启动脚本解压至 `/dev/shm/yby_pm6_xdg/pidsmaker/nltk_data`（`chmod 0755`）并导出 `XDG_CACHE_HOME=/dev/shm/yby_pm6_xdg`，**0 MB 根盘写入且 100% 通过 NLTK 3.10.4 安全检查** |
| **原子重命名 (`os.replace`)** | **同盘支持**（`download_datasets.py:242` 在 `/mnt/datadisk` 已验证成功）；**跨设备失败（`EXDEV`）** | PIDSMaker 核心训练/评估不触发跨盘 `os.replace`；但若某些临时写盘后再 `os.replace` 至数据盘，临时文件须同盘 | 常规 `TMPDIR` 设在 `/mnt/datadisk/.../tmp`；仅在需要 POSIX 权限/锁的特定子目录（NLTK、可选 DuckDB spill）定向使用 `/dev/shm` |
| **文件锁 (`flock`/`fcntl`) 与 `mmap`** | `ntfs-3g` 下 POSIX 字节范围锁支持弱且用户态 FUSE 随机 `mmap` I/O 开销高 | PIDSMaker 核心流水线源码经静态检索**无 `flock`/`fcntl`/`mmap` 显式调用**；唯一需验证的是 DuckDB 临时溢出文件与 `torch.load` | Phase 1 执行 1 次只读 DuckDB 查询 + 强制低内存 `temp_directory` 溢出冒烟测试：优先测试 `/mnt/datadisk/.../tmp/duckdb`，若 `fuseblk` 报错或锁异常则切换 `DUCKDB_TEMP_DIRECTORY=/dev/shm/yby_pm6_duckdb_tmp`（**0 MB 根盘**） |
| **DuckDB 临时溢出文件** | `pidsmaker/utils/database.py:69-74` 将 `temp_directory` 设为 `os.path.join(tempfile.gettempdir(), "pidsmaker_duckdb")`，严格尊重 `TMPDIR` | Parquet 按 `timestamp_rec, event_uuid` 预排序，查询不带 `ORDER BY` 且流式 `fetchmany`，本机 125 GiB 内存下通常**不会触发磁盘溢出** | 环境变量统一锁定 `TMPDIR` / `TEMP` / `TMP` / `DUCKDB_TEMP_DIRECTORY`，绝不落入 `/tmp`（根盘） |

> **若数据盘无法承载虚拟环境的最小根盘替代方案（仅作预案，当前评估不需要）**：根据既有 `envs/velox`（4.1 GB）与 `envs/provfusion`（6.3 GB）实测，`/dev/shm` 暂存 + `rsync` 到 `/mnt/datadisk` 已 100% 验证可行，**无需在根盘安装虚拟环境**。仅当 Phase 1 冒烟发现 Python 3.12 + PyTorch 2.14.1 动态库在 `fuseblk` 上出现不可规避的 `mmap`/`dlopen` 异常时，再单独汇报并申请最小根盘替代方案（绝不擅自写入根盘）。

---

## 2. 既有资产盘点与版本精确锁定

### 2.1 服务器既有 PIDSMaker 代码、数据与环境盘点

| 类别 | 现有路径 | 版本 / 规格 / 完整性 | 本任务复用结论 |
|---|---|---|---|
| **Parquet 数据集（主源）** | `/mnt/datadisk/yby/pidsmaker/datasets/` | 已含 `theia_e3`（`0.664 GiB`，11 Parquet 文件 + `manifest.json`）与 `theia_e5`（`3.675 GiB`，14 Parquet 文件 + `manifest.json`），`format_version: 1`，导出时间 `2026-11-26`，源库 `postgres`（`collation: en_US.utf8`）。**已只读校验**：全部文件无缺失、无空文件、`PAR1` 头尾魔数 100% 合法；`theia_e3` 12/12 文件与 HF `aef86195...` 清单字节级完全一致 | **直接只读复用**（`--datasets_dir /mnt/datadisk/yby/pidsmaker/datasets` + `PIDSMAKER_AUTO_DOWNLOAD=0`），**0 GB 重复拷贝、0 网络下载** |
| **PIDSMaker 6.0.0 源码归档** | `/mnt/datadisk/yby/pidsmaker/archives/PIDSMaker/PIDSMaker-main`（28 MB） | `version = "6.0.0"`（无 `.git` 目录，官方 Release 源码包），Python `>=3.11,<3.14`，`torch==2.14.1`（CUDA 13.0，匹配本机驱动 `580.196.07`），`torch_geometric==2.8.1`，`duckdb>=2.0,<3`，`pyarrow==26.0.1`，`gensim==4.4.0`，`nltk==3.10.4` | **推荐锁定版本**（完整复制至隔离目录并计算源码树 SHA-256 清单，绝不修改原归档） |
| **PIDSMaker 5.0.0 / `velox` Git 仓** | `/mnt/datadisk/yby/baselines/PIDSMaker`（78 MB，冻结勿改） | 当前检出 `velox` 分支（`54f687c`，PostgreSQL 旧架构）；`main` = tag **`5.0.0`**（commit `6eaa0c6f`，Python `>=3.9,<3.12`，`torch==2.1.2+cu121`，`duckdb>=1.1,<2`，`pyarrow==21.0.0`，`nltk==3.8.1`）；`origin/upgrade-packages` = `5c9c44e2` | **不改动**；仅当 Phase 1 发现 `torch==2.14.1` wheel 下载受阻时作为备选锁定 `5.0.0`（`6eaa0c6f`） |
| **遗留部分数据集目录** | `/mnt/datadisk/yby/mstc/pidsmaker_5_datasets/`（580 MB） | 仅下载了 `clearscope_e3`（485 MB）及空 `_venv`（Python 3.12.3 无任何三方包） | 不复用、不触碰 |
| **既有 Python 环境** | `/home/yby/mstc/envs/mstc-pids`（Py3.10 + torch 2.4.1）；`/mnt/datadisk/yby/envs/{velox,provfusion}`（Py3.9 + torch 1.13.1） | **全部缺失 `duckdb`、`pyarrow`、`pidsmaker`**，且版本与 PIDSMaker 6.0.0 冲突 | **必须新建完全隔离环境** `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/envs/pidsmaker6` |
| **工具二进制** | `/home/yby/mstc/tools/micromamba`（`2.9.0`）、`/home/yby/mstc/tools/uv/uv`（`0.13.5`）、`/usr/bin/python3.12` | 可直接用于 `/dev/shm` 暂存构建 Python 3.12 环境 | 零根盘新增安装 |

### 2.2 PIDSMaker 5.0.0 vs 6.0.0 核心差异核查与最终版本锁定

通过脚本逐文件比对 `tag 5.0.0 (6eaa0c6f)` 与 `6.0.0 (PIDSMaker-main)` 涉及本任务的 21 个核心配置与模块：
- **100% 字节级一致**：`config/{threatrace,nodlink,magic,flash,kairos}.yml`、`threatrace_detection.py`、`magic_knn.py`、`flash_detection.py`、`node_scoring.py`、`inference_loop.py`、`featurization_fasttext.py`、`feat_inference_HFH.py`、`database.py`。
- **6.0.0 相对 5.0.0 的有益工程增强**：
  1. 新增 `--save_weights`、`--keep_best_epoch_only`、`--from_weights`、`--metrics_file`（在数据盘仅剩 176 GiB 时可显著节省每轮次评估产物磁盘空间）；
  2. `training_loop.py` 新增 `seeded_inference()`，隔离训练与推理 RNG 流（对 NodLink 随机 VAE 推理可复现性关键）；
  3. `feat_inference_flash.py` 支持多进程 `fork` 加速（向量数学完全一致）；
  4. 原生适配 `Python 3.12` + `CUDA 13.0`（本机驱动 `580.196.07` 原生支持，无需降级 CUDA）。
- **锁定原则（严禁混用）**：
  - **拟锁定主线**：**PIDSMaker `6.0.0`**（源 `/mnt/datadisk/yby/pidsmaker/archives/PIDSMaker/PIDSMaker-main`，Phase 1 复制后生成 `SRC_SHA256_MANIFEST.txt` 锁定源码树指纹）+ **Parquet v1 数据集**（`/mnt/datadisk/yby/pidsmaker/datasets/{theia_e3,theia_e5}`）+ **全流程统一使用 6.0.0 的构图/特征化/训练/推理代码**，最后仅导出标准节点预测 `.npz`，交由本机既有冻结的**统一无标签评测器**（与 `evaluate_baselines_unified.py` 完全一致的指标与平局打破逻辑）统一算分。
  - **5 基线实现来源锁定**：全部采用 PIDSMaker 6.0.0 内置官方复现配置与核心模块（`config/{threatrace,nodlink,magic,flash,kairos}.yml`），**严禁使用 `config/tuned_baselines/`**（详见 §4.2，其超参基于测试集 ADP 网格搜索选出，存在严重测试集泄漏）。

### 2.3 隔离存储布局方案（根盘预计新增 `0 MB`）

全部代码、环境、中间产物、日志、评测输出和缓存严格隔离在 `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/` 下：

```text
/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/
├── audit/                       # Phase 0 审计报告、UUID/GT 核验清单、源码 SHA-256 指纹
│   └── PHASE0_REPRO_ALIGNMENT_PLAN_ZH.md
├── src/                         # 隔离代码副本（PIDSMaker 6.0.0 拷贝 + 显式 git/patch 补丁集）
│   ├── PIDSMaker-6.0.0/
│   └── patches/                 # 最小无侵入补丁 diff 文件与独立导出/评测脚本
├── envs/                        # 隔离 Python 3.12 运行环境（经 /dev/shm 构建后 rsync 落盘）
│   └── pidsmaker6/              # 约 6.5–8.0 GiB（完成后清空构建缓存）
├── cache/                       # 全部包/模型缓存（PIP/CONDA/TORCH/HF/NLTK 备份归档）
│   ├── pip/                     # 建完环境后可清空以省空间
│   ├── conda_pkgs/
│   ├── torch/
│   ├── hf/
│   └── nltk_punkt_tab.tar.gz    # ~35 MB，运行时解压至 /dev/shm/yby_pm6_xdg（0755）
├── tmp/                         # TMPDIR / TEMP / TMP / DUCKDB_TEMP_DIRECTORY
├── artifacts/                   # PIDSMaker --artifact_dir（按数据集与基线分目录隔离）
│   ├── THEIA_E3/{threatrace,nodlink,magic,flash,kairos}/
│   └── THEIA_E5/{threatrace,nodlink,magic,flash,kairos}/
├── exports/                     # 统一节点级标准化导出 .npz (node_uuid, node_id, anomaly_score, pred_binary)
│   ├── THEIA_E3/
│   └── THEIA_E5/
├── metrics/                     # 统一评测器输出的 9 方法对齐 JSON/CSV/Markdown 报告
└── logs/                        # 训练/推理 stdout/stderr、/usr/bin/time -v、cgroup v2、NVML 显存采样日志
```

**环境变量强制锁定模板**（Phase 1–3 所有启动脚本统一注入）：
- `PIDSMAKER_DATASETS_DIR=/mnt/datadisk/yby/pidsmaker/datasets`（只读复用）
- `PIDSMAKER_AUTO_DOWNLOAD=0`（禁止隐式拉网下载）
- `PIDSMAKER_ARTIFACT_DIR=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/artifacts/<DATASET>/<METHOD>`
- `TMPDIR` / `TEMP` / `TMP` / `DUCKDB_TEMP_DIRECTORY=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/tmp`
- `PIP_CACHE_DIR=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/cache/pip`
- `CONDA_PKGS_DIRS=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/cache/conda_pkgs`
- `TORCH_HOME=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/cache/torch`
- `HF_HOME=/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/cache/hf`
- `XDG_CACHE_HOME=/dev/shm/yby_pm6_xdg`（规避 `fuseblk` `0777` 权限导致 NLTK 3.10.4 拒读；占用约 35 MB RAM，0 MB 根盘）
- `WANDB_MODE=disabled`、`PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`PYTHONDONTWRITEBYTECODE=1`

---

## 3. 数据划分、构图口径与共同 UUID 集合 100% 对齐核查

### 3.1 现有本地 4 方法（`ORTHRUS / VELOX / ProvFusion / MSTC-PIDS`）冻结基准实测

通过对 `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache/THEIA_{E3,E5}/compact_{train,val,test}.npz` 及 `/mnt/datadisk/yby/mstc/artifacts/u4090_{e3,e5}/.../metadata/` 只读解析，核实精确口径如下：

| 核对项 | `THEIA_E3`（本地冻结基准） | `THEIA_E5`（本地冻结基准） |
|---|---|---|
| **时区与边界** | `US/Eastern`（EDT, UTC-4），`timestamp_rec > start AND timestamp_rec < stop` | `US/Eastern`（EDT, UTC-4），`timestamp_rec > start AND timestamp_rec < stop` |
| **Train 日期与规模** | 配置 `graph_2..graph_5`；**实际有事件日：`2018-04-03, 04-04, 04-05`**（`04-02` 无事件）<br>范围：`2018-04-03 10:02:14` ~ `2018-04-05 12:28:25` EDT<br>事件：`4,063,357`；唯一节点：`410,023` | 配置 `graph_8..graph_10`；**实际有事件日：`2019-05-08, 05-09, 05-10`**<br>范围：`2019-05-08 00:00:01` ~ `2019-05-10 23:57:20` EDT<br>事件：`12,385,364`；唯一节点：`745,773` |
| **Val 日期与规模** | `2018-04-09`（`08:46:55` ~ `18:08:25` EDT）<br>事件：`257,199`；唯一节点：`34,365` | `2019-05-11`（`00:00:00` ~ `23:56:13` EDT）<br>事件：`3,965,758`；唯一节点：`234,896` |
| **Test 日期与共同全集** | **`2018-04-10, 2018-04-12, 2018-04-13`**（跳过 `04-11`）<br>范围：`2018-04-10 12:44:33` ~ `2018-04-13 17:01:03` EDT<br>事件：`4,977,126`；**共同评估节点全集：`699,295`** | **`2019-05-14, 2019-05-15`**（跳过 `05-07,12,13,16,17`）<br>范围：`2019-05-14 00:00:00` ~ `2019-05-15 23:47:31` EDT<br>事件：`14,605,144`；**共同评估节点全集：`747,452`** |
| **GT 攻击节点（原版 ORTHRUS）** | **118**（TEST 内 118/118，2 个攻击：Dropper 61 + Firefox 58，重叠 1） | DB 总 70，**TEST 内 69/70**（1 个攻击：`Firefox_Drakon_APT_BinFmt_Elevate_Inject`） |
| **全库总节点数（3 表合计）** | `1,258,362`（大写带连字符 UUID，如 `D04FDBD3-0200-0000-0000-000000000020`） | `2,286,124`（大写带连字符 UUID，如 `339FECDE-5F20-5046-A82B-C9B59BFDFC01`） |
| **构图参数** | `rel2id` 10 类事件、`time_window_size=15.0` 分钟、`BATCH=1024`、`fuse_edge=True` | 同左 |

### 3.2 PIDSMaker 6.0.0 与 Parquet 数据集逐项对齐核验结果

1. **全库节点数 100% 字节级同源**：
   - `THEIA_E3` Parquet `manifest.json`：`file_node_table (793,899) + netflow_node_table (186,100) + subject_node_table (278,363) = 1,258,362`，与本地 `nid2uuid` (`1,258,362`) **精确到个位一致**。
   - `THEIA_E5` Parquet `manifest.json`：`file_node_table (984,937) + netflow_node_table (36,747) + subject_node_table (1,264,440) = 2,286,124`，与本地 `nid2uuid` (`2,286,124`) **精确到个位一致**。
2. **Ground Truth UUID 集合 100% 精确一致**：
   - 已运行脚本比对 PIDSMaker 6.0.0 `ground_truth/orthrus/{E3,E5}-THEIA/*.csv` 与本地冻结 `ground_truth_nodes.pkl`：`THEIA_E3`（`118 == 118`, `exact_match=True`），`THEIA_E5`（`70 == 70`, `exact_match=True`）。
   - `pidsmaker/utils/labelling.py:179` 直接以精确字符串匹配 `node_uuid`（无大小写变换或连字符剥离），证明 Parquet 内 `node_uuid` 格式与本地冻结集合 100% 同格式（大写带连字符）。
3. **日期切分核对与微小配置对齐点**：
   - `THEIA_E5`：`pidsmaker/config/config.py:23-26` 为 `train: [05-08, 05-09, 05-10]`、`val: [05-11]`、`test: [05-14, 05-15]` —— **100% 完全一致**。
   - `THEIA_E3`：`pidsmaker/config/config.py:46-57` 默认 `train_dates` 为 `04-02 .. 04-08`（比本地配置多列出 `04-06, 04-07, 04-08`），`val_dates: [04-09]`、`test_dates: [04-10, 04-12, 04-13]`。核查 `theia_e3/manifest.json` 与本地 `u4090_e3/nx/graph_{2,6,7,8}` 后确认：**`04-02, 04-06, 04-07, 04-08` 在源数据中均为 0 事件空日**，实际有效训练日均为 `04-03, 04-04, 04-05`。为保证配置哈希与日志口径 100% 一致，仍建议在补丁中将 `THEIA_E3` 的 `train_dates` 显式收窄为 `["2018-04-02", "2018-04-03", "2018-04-04", "2018-04-05"]`（与本地冻结配置完全等价）。
4. **构图与事件过滤口径核对**：
   - PIDSMaker 6.0.0 `schemas.py:339-360`（`rel2id_darpa_tc` 10 类操作）与本地 `relation_mapping.json` 100% 一致；
   - `build_default_graphs.py:62-67, 619-620, 695-743` 使用 `timestamp_rec > start AND timestamp_rec < stop`、`ORDER BY timestamp_rec, event_uuid`、`BATCH=1024`、`time_window_size=15.0`、`fuse_edge=True`，与 `orthrus-next/src/graph_construction/build_orthrus_graphs.py` 完全一致；
   - **逐方法过滤策略对 TEST 节点覆盖率的影响核查**：
     - `THREATRACE` / `FLASH` / `KAIROS`：`cleaning: none`，`transformation: none` → 预期 TEST 节点覆盖率 **100.00%**；
     - `NODLINK`：`cleaning: none`，`transformation: undirected`（仅补反向边，不删点）→ 预期 **100.00%**；
     - `MAGIC`：`cleaning: dedup_window_edges`（`cleaning.py:210-221`，每个 15 分钟窗口内对每个 `(src, op, dst)` 保留首条边；任何存在至少 1 条边的节点必保留至少 1 条边，不丢失节点）→ 预期 **100.00%**。
5. **共同 UUID 全集不得缩水协议（强制门禁）**：
   - Phase 1/2 每次运行后，统一评测脚本严格以冻结全集（`THEIA_E3 = 699,295`、`THEIA_E5 = 747,452`）为固定分母，逐方法输出 `covered_nodes`、`missing_nodes`、`missing_gt_nodes` 及缺失原因。
   - 若实测出现任何未覆盖节点（即使 1 个），**严禁取交集缩小分母**，而是执行与 `evaluate_baselines_unified.py:193-194` 完全一致的**无标签缺失填充协议**：`pred_binary = 0`，`continuous_score = -1e18`（严格低于全部已打分节点，排在排序末尾，且在报告中明确标注缺失数与缺失 GT 数）。

---

## 4. 逐方法（5 基线）源码级数据泄漏、分数真实性与补丁审计

### 4.1 5 基线逐项源码级审计总表

| 基线 | 特征化（Train-Only 审查） | 模型/轮次选择（Val-Only 审查） | 阈值与判决机制（Val-Only vs 原生机制） | 节点级连续分数真实性 & 导出 | 最小无侵入补丁清单 & 保留边界 |
|---|---|---|---|---|---|
| **`THREATRACE`**<br>(`config/threatrace.yml`) | **合规（零泄漏）**<br>`only_type` + 单 15 分钟窗内 `edges_distribution` 原始计数（`scaling: none`，`data_utils.py:544-563`），无跨切分统计拟合 | **合规（零多轮选模泄漏）**<br>`threatrace_training.py:175-178` 仅输出 1 个最终收敛的多子模型集成（`model_epoch_0`）；虽配置写 `best_adp`，但只有单 epoch 无选模空间 | **合规（零测试泄漏，保留原生）**<br>`threshold_method: threatrace` → 固定阈值 `0.0`（`evaluation_utils.py:190-192`），对应原论文 `top1/top2 < 1.5` 判定规则（`threatrace_detection.py:28-38, 58-65`） | **真实连续分数**<br>`max_tw [ log(1.5) - max_k log(p_true / max_{c!=true} p_c) ]`（可由 `node_evaluation.py:437-452` 直接映射 `index_id -> node_uuid` 导出） | **补丁**：① `THEIA_E3 train_dates` 显式收窄；② `deterministic=True` + Seed 0 锁定；③ 统一 `.npz` 导出。<br>**保留原生**：多子模型循环训练 + `ratio_threshold=1.5` 原生判决（无协议改写） |
| **`NODLINK`**<br>(`config/nodlink.yml`) | **合规（零泄漏）**<br>`fasttext` 默认 `training_split: train`（`nodlink.yml:27`，`featurization_fasttext.py:64`，`featurization_utils.py:41-59`）；`NLTKTokenizer` 无状态；`workers=1` 确定性 | **存在严重测试标签选模泄漏（必须修补）**<br>默认 `best_model_selection: best_adp`（`nodlink.yml:69`）在 epoch `0,1,3,5,7,9,11` 中按**测试集 ADP** 挑最佳轮次！且 `validation_wrapper.py:36` 返回 `val_score=0.0`，直接改 `best_val_score` 会退化到 `epoch 0` | **合规（严格 Val-Only，保留原生）**<br>`threshold_method: nodlink` → 良性 `val` 节点重构 MSE 的 `90%` 分位数（`evaluation_utils.py:195-196, 268`）。注：90 分位天然对应约 10% 良性误报率（见上游 E3 ~61k / E5 ~136k FP），须保留为主表原生结果，并在辅助表补齐同 FPR 预算对照 | **真实连续分数**<br>`max_tw [ MSE(x_hat, x) ]`（`reconstruct_node_feat.py` + `node_evaluation.py`）。注：`nodlink_decoder.py:39` 推理含 VAE 采样，已由 `seeded_inference` 在 Seed 0 下锁定可复现 | **补丁**：① 修补选模为严格无泄漏方案（见 §4.2：`min_val_loss` 或 `last_epoch`，待确认）；② 禁用 `--tuned`；③ `deterministic=True` + 导出 `.npz`。<br>**保留原生**：`undirected` + FastText + `SumAggregation` + VAE + `val p90` 阈值 |
| **`MAGIC`**<br>(`config/magic.yml`) | **合规（零泄漏）**<br>`only_type` + `edge_type` one-hot（`magic.yml:217-226`）；k-NN 参考集、标准化 `mean/std` 与平均近邻距离 `mean_distance` 均严格在良性 **`train`** 节点嵌入上拟合（`magic_knn.py:47-72, 122-149`） | **存在严重测试标签选模泄漏（必须修补）**<br>默认 `best_adp` 用测试标签挑轮次。**关键发现**：`reconstruct_masked_feat.py:36` 与 `predict_masked_struct.py:28` 在推理期均直接返回全零 `loss=0.0`，故 **`val_loss` 恒为 0、`val_score` 恒为 0**！只能用固定轮次 **`last_epoch`（`epoch 11`）**（与原论文固定训练轮次一致） | **存在测试分布阈值泄漏（必须修补！）**<br>`node_evaluation.py:101-102, 176-177` 显式传入 **`test_tw_path`** 调用 `get_threshold`（即 **`thr = mean(test_magic_score)`** 窥探完整测试集分布！），且 `magic_knn.py:168-170` 跳过对 `val` 计算 `magic_score` | **真实连续分数**<br>`max_tw [ d_10NN(h_u, TrainRef) / d_bar_train ]`（`magic_knn.py:101-110, 173-189`） | **补丁**：① `magic_knn.py:162-179` 对 `val` 同步计算 `magic_score`；② `node_evaluation.py:101-102, 176-177` 改为读取 **`val_tw_path`** 计算 `mean(val_magic_score)`（严格 Val-Only）；③ `best_model_selection: last_epoch`；④ 禁用 `--tuned`。<br>**标注边界**：须明确标注为 **MAGIC（Val-Calibrated 无泄漏协议适配版）** |
| **`FLASH`**<br>(`config/flash.yml`) | **存在隐蔽跨切分未来边特征泄漏（必须修补！）**<br>① `featurization_flash.py:186-187` 虽按 `training_split: train` 训练 Word2Vec（但 `:195` **漏传 `seed=cfg.featurization.seed`**，默认 gensim `seed=1`）；<br>② **核心泄漏**：`feat_inference_flash.py:68` 调用 `get_node2corpus(cfg, splits=["train", "val", "test"])`，将所有切分的边拼接到同一节点文档再求均值嵌入！经本地实测，导致 **`THEIA_E3` 15.82% 训练节点（64,863）与 52.64% 验证节点（18,091）、`THEIA_E5` 9.08% 训练节点（67,697）与 34.46% 验证节点（80,941）在训练/验证特征中混入未来测试边（含攻击边）**！ | **存在严重测试标签选模泄漏（必须修补）**<br>FLASH 训练 `FlashSnapshotEnsemble` 逐轮累计 12 个快照（`flash_detection.py:57-101`）；默认 `best_adp` 用测试标签挑中间快照前缀（上游 leaderboard 甚至选在 `epoch 0/1`）。改用 **`last_epoch`（`epoch 11`，完整 12 快照集成）** 才是无泄漏原生终点 | **原生机制保留 + 明确披露**<br>① `flash_detection.py:25-32` 对当前单个 15 分钟快照做批内 min-max 置信度归一化（仅依赖当前因果窗口，**非全局测试集回溯泄漏，应保留为算法原生机制**）；<br>② `evaluation_utils.py:193-194` 采用固定阈值 `0.53`（原论文 THEIA 经验常数，本地未用测试标签拟合，须在文中披露其论文先验来源，并在辅助表提供同 FPR 预算对照） | **真实连续分数**<br>`max_tw [ min_snapshot (1 - conf if correct else 1 + conf) ]`，取值连续分布于 `[0, 2]`（`flash_detection.py:35-41, 104-117, 154-162`） | **补丁**：① 修复 `feat_inference_flash.py` + `tasks/feat_inference.py` 为严格防未来泄漏特征推断（`train` 图仅用 `splits=["train"]` 文档，`val` 图用 `["train","val"]` 因果累积，`test` 图按时间顺序因果/分日或按 `["train","val","test"]`——详见 §4.2）；② `featurization_flash.py:195` 传入 `seed=cfg.featurization.seed`；③ `best_model_selection: last_epoch`；④ 禁用 `--tuned`。<br>**标注边界**：明确标注为 **FLASH（因果防泄漏特征适配版）** |
| **`KAIROS`**<br>(`config/kairos.yml`) | **实质合规（无状态哈希，零泄漏）**<br>虽 `kairos.yml:440` 写 `training_split: all`，但源码证实 `feat_inference_HFH.py:12-28`（`sklearn.FeatureHasher`）与 `hierarchical_tokenizer.py:16-44` 均为 **100% 无状态确定性特征哈希**，无词表/IDF/统计拟合 | **存在严重测试标签选模泄漏（必须修补）**<br>默认 `best_adp` 用测试标签挑轮次（上游 leaderboard E3 选 `epoch 7.8`、E5 选 `epoch 7.4`）；其目标 `predict_edge_type` 计算真实良性验证交叉熵损失 `val_loss`，可选 **`min_val_loss`**（严格 Val-Only）或 **`last_epoch`** | **默认 `node_evaluation` 合规（严格 Val-Only + 因果在线记忆）**<br>① `kairos.yml:499-504` 默认使用 `node_evaluation` + `threshold_method: max_val_loss`（良性 `val` 最大边损失，严格 Val-Only）；<br>② `TGNEncoder.forward`（`tgn_encoder.py:73-74, 171-177`）与 `compute_tgn_graphs`（`data_utils.py:1035-1043, 1142-1143`）在测试期按 1024 边批次**先预测再因果更新记忆与近邻**，且每日重置（`reset_state_every_day: True`），属于**严格因果的算法原生在线机制，非数据泄漏，应完整保留**；<br>③ **不启用** `queue_evaluation`（`queue_evaluation.py:332-340` 默认 `include_test_set_in_IDF=True` 全测试集 IDF 泄漏 + 人工关键词白名单 + 时间窗级非节点输出） | **真实连续分数（`node_evaluation` 模式下）**<br>`max_{e incident to u} CE_loss(e)`（含 `srcnode` 与 `dstnode`，`node_evaluation.py:130-140`）。注意：原论文队列模式仅输出时间窗级告警，**不具备合法节点级连续排序**；PIDSMaker 6.0.0 默认节点级实现具备合法连续分数 | **补丁**：① 修补选模为严格无泄漏方案（`min_val_loss` 或 `last_epoch`）；② 禁用 `--tuned`；③ `deterministic=True` + 导出 `.npz`。<br>**标注边界**：明确标注为 **KAIROS（PIDSMaker 节点级无泄漏协议版）**，说明其采用节点最大边损失而非原论文时间窗队列级输出 |

### 4.2 关键协议决策点与最小补丁技术细节（待用户逐项拍板）

1. **决策点 A — 严禁使用 `--tuned`，锁定默认论文超参（推荐）**：
   - `config/tuned_baselines/theia_{e3,e5}/tuned_*.yml` 明确注释由 `adp_score_mean`（测试集指标）网格搜索选出（例如 FLASH 在 E3 上调参后 ADP 从 0.311 暴涨至 0.769，MAGIC 在 E5 上从 0.080 涨至 0.261），属于典型测试集超参过拟合。
   - **建议**：5 个基线全部严格采用 `config/{threatrace,nodlink,magic,flash,kairos}.yml` 默认配置（`num_epochs=12` 等），零测试集调参。
2. **决策点 B — 多轮模型（`NODLINK` / `KAIROS`）的无泄漏 Checkpoint 选择策略**：
   - `THREATRACE` 仅单集成（无选择问题）；`FLASH`（累计 12 快照集成）与 `MAGIC`（推理无 decoder loss）天然锁定 **`last_epoch`（`model_epoch_11`）**。
   - 对于有真实良性验证损失 `val_loss` 的 `NODLINK` 与 `KAIROS`，有两套严格无泄漏方案供确认：
     - **方案 B1（推荐，算法原生验证择优）**：补丁 8 行在 `inference_loop.py:267-270` 同步保存 `val_loss`，并在 `tasks/evaluation.py` 增加 `best_model_selection: min_val_loss`，仅用良性 `val_loss` 选最佳轮次（与本机 VELOX/ORTHRUS 验证早停精神一致）；同时记录 `last_epoch` 供审计对照（主表只锁 1 套规则）。
     - **方案 B2（最简统一）**：全部 4 个多轮基线（`NODLINK` / `MAGIC` / `FLASH` / `KAIROS`）统一采用 `last_epoch`（`model_epoch_11`），且启用 `evaluation.evaluate_selected_epoch_only: True`，可顺带减少约 60% 评估耗时与磁盘。
3. **决策点 C — `FLASH` 特征推断（`feat_inference_flash.py`）因果防泄漏粒度**：
   - **必须修复**：严禁 `train` / `val` 节点嵌入混入 `test` 边！
   - 两档洁净粒度供确认：
     - **方案 C1（推荐，严格切分隔离 + 测试期因果按日累积）**：`train` 图节点由 `splits=["train"]` 文档嵌入；`val` 图节点由 `["train", "val"]` 文档嵌入；`test` 每天图节点仅使用截止当日（`train + val + test[<=day]`）的历史文档嵌入（保证零未来日期泄漏，兼顾 FLASH 流式上下文语义，额外耗时极低，约 +10–30 秒）。
     - **方案 C2（分切分静态隔离）**：`train` 用 `["train"]`、`val` 用 `["train", "val"]`、`test` 用 `["train", "val", "test"]`（彻底消除 `train/val` 泄漏，但在 `test` 内部多日之间仍存在跨日汇总，弱于 C1）。
4. **决策点 D — 保留原生判决 + 增设统一误报预算辅助对照表**：
   - **主表**：完整保留各基线原生二值判决口径（仅把 MAGIC 的 `mean(test)` 改为无泄漏的 `mean(val)`），**绝不强行把 MSTC-PIDS 的 CoSubgraph 或 `1.05×val_max` 套用到外部基线**。
   - **辅助对照表**（离线纯评测后处理，零重训）：基于各方法在良性 `val` 集上的连续分数分布，额外报告统一验证集校准阈值（如 `val_max`、`val_p99.9`、`val_p99.5`）下的 `TP / FP / Prec / Rec / F1 / MCC`，客观解决 `NODLINK (val p90)`、`MAGIC (val mean)`、`FLASH (0.53)` 因原生阈值极松导致 6 万~28 万 FP 而难以直接横向比较 F1/MCC 的问题。
5. **全局确定性与 `Seed 0` 锁定**：
   - 5 个基线均**零 `DGL` 导入**（纯 PyTorch + PyG），无需配置 DGL 种子。
   - 统一锁定：`PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`featurization.seed=0`、`training.seed=0`、`training.deterministic=True`（`torch.use_deterministic_algorithms(True, warn_only=True)` + `cudnn.deterministic=True` + `cudnn.benchmark=False`）、Gensim 单线程（`workers=1`）。
   - 修复两处上游种子细节：`pidsmaker/utils/utils.py:723` 将 `seed = seed or cfg.training.seed` 改为 `cfg.training.seed if seed is None else seed`；`pidsmaker/featurization/featurization_methods/featurization_flash.py:195` 补传 `seed=cfg.featurization.seed`。

---

## 5. 资源预算评估（明确区分上游实测、历史记录与推算值）

### 5.1 显存、宿主内存、磁盘与耗时预算明细

> **数据来源口径声明**：
> - **[上游实测]**：直接摘自 PIDSMaker 6.0.0 仓库 `docs/docs/assets/benchmark/results.csv`（A100 80 GB + EPYC 7343 / Xeon 6326，16 线程，双任务共享服务器，完整从零运行默认配置，GPU 指标为 `torch.cuda.max_memory_reserved`，RAM 为整棵进程树 PSS 峰值，磁盘为未启用 `--keep_best_epoch_only` 的全量产物）。
> - **[历史实测]**：本服务器同硬件 RTX 4090（24 GiB）+ i9-13900K 上已归档的本地 4 方法实测值（见 `FINAL_UNIFIED_COMPARISON_REPORT.md`）。
> - **[本机推算]**：基于上游 `THEIA_E5` / `CADETS_E3` 实测值与 `THEIA_E3` 图规模比值（`THEIA_E3` 约 `4.98M` 测试边，为 `THEIA_E5` `14.61M` 的 `0.34×`，略大于 `CADETS_E3`），结合本机 i9-13900K（高单核主频）+ RTX 4090（单卡独占）+ HDD `fuseblk` I/O 折算得出。

#### 表 5A：`THEIA_E5` 5 基线预算（含上游 A100 实测锚点）

| 基线 | 上游实测 GPU 峰值 Reserved [上游实测] | 本机 4090 (24 GiB) OOM 风险评估 | 上游实测 Host RAM (Tree PSS) [上游实测] | 上游实测 磁盘（全量 / 剪枝后推算） | 上游实测总耗时 [上游实测] | 本机单卡 4090 耗时推算 [本机推算] |
|---|---:|---|---:|---:|---:|---:|
| **`THREATRACE`** | `0.51 GB` | **极低（安全）** | `10.67 GB` | `2.42 GB` / `~2.4 GB` | `7.8 min` | `~6 – 10 min` |
| **`MAGIC`** | `12.38 GB` | **中低（需独占空卡；24 GiB 余量 ~11 GiB）** | `8.14 GB` | `2.53 GB` / `~2.3 GB` | `11.3 min` | `~10 – 16 min` |
| **`NODLINK`** | `9.39 GB` | **低（安全，需独占空卡）** | `12.31 GB` | **`18.77 GB`** / `~18.0 GB` | `27.7 min` | `~22 – 35 min` |
| **`FLASH`** | `0.84 GB` | **极低（安全）** | `11.39 GB` | `4.34 GB` / `~4.0 GB` | `40.4 min` | `~25 – 40 min` |
| **`KAIROS`** | `8.12 GB` | **低（安全，需独占空卡）** | `15.41 GB` | `9.27 GB` / `~4.8 GB` | `69.2 min` | `~45 – 75 min` |
| **THEIA_E5 合计** | Max `12.38 GB` | **全部可在 24 GiB 4090 运行（无已知 OOM）** | Max `15.41 GB` | `37.33 GB` / `~31.5 GB` | `156.4 min` (~2.6 h) | **`~1.8 – 2.9 h`（单卡串行）** |

#### 表 5B：`THEIA_E3` 5 基线预算（全部为 [本机推算]，参考上游 `CADETS_E3` 实测）

| 基线 | 上游 `CADETS_E3` 实测参考 (GPU / RAM / Disk / Time) [上游实测] | 本机 `THEIA_E3` GPU 峰值推算 [本机推算] | 本机 `THEIA_E3` Host RAM 推算 [本机推算] | 本机 `THEIA_E3` 磁盘推算 [本机推算] | 本机单卡 4090 耗时推算 [本机推算] |
|---|---|---|---|---:|---:|
| **`THREATRACE`** | `0.14 GB` / `4.87 GB` / `0.46 GB` / `2.4 min` | `~0.2 – 0.4 GB` | `~5 – 7 GB` | `~0.6 GB` | `~2 – 4 min` |
| **`MAGIC`** | `3.89 GB` / `5.72 GB` / `0.49 GB` / `5.5 min` | `~4.0 – 7.5 GB` | `~5 – 8 GB` | `~0.8 GB` | `~4 – 8 min` |
| **`NODLINK`** | `2.25 GB` / `6.56 GB` / `4.34 GB` / `7.4 min` | `~3.0 – 5.5 GB` | `~6 – 10 GB` | `~5.5 GB` | `~7 – 13 min` |
| **`FLASH`** | `0.25 GB` / `4.88 GB` / `0.76 GB` / `7.9 min` | `~0.3 – 0.6 GB` | `~5 – 8 GB` | `~1.2 GB` | `~8 – 15 min` |
| **`KAIROS`** | `3.65 GB` / `4.95 GB` / `1.43 GB` / `16.4 min` | `~3.5 – 6.0 GB` | `~6 – 10 GB` | `~2.2 GB` | `~15 – 28 min` |
| **THEIA_E3 合计** | — | Max `~7.5 GB` | Max `~10 GB` | **`~10.3 GB`** | **`~0.6 – 1.1 h`（单卡串行）** |

#### 表 5C：磁盘总账与 `/mnt/datadisk` 176 GiB 安全边际预警

| 项目 | 预计数据盘增量 | 预计根盘 `/` 增量 | 说明 |
|---|---:|---:|---|
| 隔离 Python 3.12 环境 (`envs/pidsmaker6`) | `~7.0 GiB` | `0 MB` | `/dev/shm` 构建并清理 pip/conda 临时包后落盘 |
| 隔离源码、日志、导出 `.npz`、NLTK 备份 | `~0.5 GiB` | `0 MB` | 导出文件每个仅 ~25–35 MB |
| `THEIA_E3` 5 基线全量产物（含 `--keep_best_epoch_only`） | `~10.3 GiB` | `0 MB` | [本机推算] |
| `THEIA_E5` 5 基线全量产物（含 `--keep_best_epoch_only`） | `~31.5 GiB` | `0 MB` | [上游实测 + 剪枝推算]（未剪枝 `37.3 GiB`） |
| **全程不清理峰值总计** | **`~49.3 GiB`** | **`0 MB`** | 数据盘剩余由 `176 GiB` 降至 `~126 GiB`（**低于 150 GiB 软线，但仍安全**） |
| **分批归档后清理大缓存模式（推荐）** | **峰值 `~28 GiB`** | **`0 MB`** | 每个基线验收并归档权重 + 导出 `.npz` + 日志后，清理可重建的 `feat_inference`/`construction` 大缓存（尤其 NodLink E5 的 `13.4 GB`），数据盘始终保持 **`>= 148 GiB`** 余量 |

> **显存专项风险复核**：不同于 ProvFusion 在 E5 上将整日 13.16M 双向边一次送入 DGL UDF 导致 OOM，PIDSMaker 6.0.0 的 5 基线均按 **15 分钟时间窗**（MAGIC/FLASH/NODLINK/THREATRACE）或 **1024 边微批次**（KAIROS TGN）分窗送入 GPU，且 MAGIC k-NN 采用分块矩阵乘（`chunk_elems=2**28`，`magic_knn.py:80-95`）+ 唯一嵌入去重，因此 **E5 上无已知 24 GiB OOM 风险**。但执行前**必须确认 GPU 显存空闲**（当前 GPU 1 仅剩 `7.5 GiB`，直接跑 MAGIC/NODLINK/KAIROS 会因外部进程占用而 OOM！）。

---

## 6. 标准化资源与耗时测量范围协议（严格同口径）

为杜绝不同测量窗口混算“加速倍数”，每个 `(数据集, 基线, Seed 0)` 均在**单卡独占 RTX 4090（`CUDA_VISIBLE_DEVICES=<空闲卡>`）+ 对称 CPU 亲和掩码 `taskset -c 0-7,16-23`** 下独立冷启动进程运行，并拆分为以下 **6 个显式耗时段**与 **双维度内存口径**记录：

### 6.1 六段拆分耗时定义

| 耗时阶段 | 精确边界 | 采集方式 |
|---|---|---|
| **1. 预处理耗时 (`t_preprocess`)** | `construction + transformation + featurization + feat_inference + batching`（含子阶段细分） | PIDSMaker `console.task_end` 逐任务墙钟 + 独立 JSON 记录 |
| **2. 训练耗时 (`t_train`)** | 纯模型训练前向+反向+优化器步（**剔除**内联 val/test 推理与磁盘写损失时间） | 在 `training_loop.py` / `threatrace_training.py` 汇总纯 epoch `timer()`（不含 `seeded_inference`） |
| **3. 验证耗时 (`t_val`)** | 所选 epoch 的 `val` 集推理 + 阈值校准（含 MAGIC k-NN 拟合与 `val` 打分） | `inference_loop.py` `split=="val"` + `get_threshold()` 计时 |
| **4. 纯测试推理耗时 (`t_test_infer_pure`)** | 所选 epoch 在 `test` 集上的纯前向/打分时间（**不含** `EdgeLossWriter`/`.npz` 落盘与 `node_evaluation` 后处理） | 在 `inference_loop.py` 围绕 `model(..., inference=True)` 与 `scorer.columns()` 精确 `torch.cuda.synchronize()` + `perf_counter()`；并同步记录吞吐 `test_events / t_test_infer_pure` |
| **5. 检测后处理耗时 (`t_postproc`)** | `node_evaluation` 聚合、阈值判决、UUID 映射与 `.npz` 导出 | `node_evaluation.main()` 独立计时（关闭 `save_figures=False` 避免画图扭曲耗时） |
| **6. 完整端到端耗时 (`t_e2e_wall`)** | 进程启动至退出总墙钟（从空 `artifact_dir` 从零执行） | `/usr/bin/time -v` `Elapsed (wall clock) time` |

> **防混用红线**：对外报告加速倍数时，仅允许在同一测量窗口内对比（例如统一对比 `t_test_infer_pure`，或统一对比含落盘的 `t_test_wall`），绝不将纯前向耗时与含 I/O/后处理的端到端耗时直接相除。

### 6.2 显存与宿主内存双口径采集

- **GPU 显存（三指标同步记录，按阶段重置峰值）**：
  1. `peak_vram_alloc_mib`：`torch.cuda.max_memory_allocated()`（分 `train` / `test_infer` 独立统计）；
  2. `peak_vram_reserved_mib`：`torch.cuda.max_memory_reserved()`（与上游 PIDSMaker benchmark 严格可比）；
  3. `peak_vram_nvml_proc_mib`：外部 200 ms 轮询 `nvidia-smi --query-compute-apps=pid,used_gpu_memory` 采集进程级真实显存峰值（含 CUDA 上下文与 cuBLAS workspace）。
- **宿主内存（覆盖全部 `fork` 子进程）**：
  1. `ru_maxrss_gib`：`/usr/bin/time -v` 主进程内核峰值（`KiB / 1,048,576`）；
  2. `cgroup_peak_gib` 与 `cgroup_anon_peak_gib`：`systemd-run --user --scope -p MemoryAccounting=yes` 读取整棵进程树真实 `memory.peak` 与 `memory.stat` 匿名页峰值；
  3. `tree_pss_peak_gib`：伴随守护脚本每 200 ms 汇总整棵进程树 `/proc/<pid>/smaps_rollup` 的 `Pss` 总和（避免多进程 `fork` 重复计算共享页，与 PIDSMaker 上游 `measure.py` 口径完全对齐）。

---

## 7. 推荐的 Phase 1–3 分步执行顺序与双卡 4090 总耗时预估

### Phase 1：隔离环境搭建、补丁部署与单基线端到端验收（约 25–40 分钟）
1. 创建 `/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/` 目录树，复制 PIDSMaker 6.0.0 至 `src/PIDSMaker-6.0.0/` 并固化源码 SHA-256 指纹。
2. 在 `/dev/shm` 构建隔离 Python 3.12 环境（严格按 PIDSMaker 6.0.0 `pyproject.toml` 锁定版本），同步至 `envs/pidsmaker6/`；验证 `torch` CUDA 13.0、PyG 2.8.1、DuckDB 2.x、PyArrow 26.x、Gensim 4.4、NLTK 3.10.4（`/dev/shm` `0755` `punkt_tab`）、`fuseblk` 软链与 DuckDB `temp_directory` 冒烟全部 PASS，并确认**根盘 `/` 增量 = 0 MB**。
3. 以独立 diff 补丁形式施加经批准的最小无侵入改造（`THEIA_E3 train_dates`、Seed 0 完整锁定、无泄漏选模、`MAGIC` val 阈值校准、`FLASH` 因果防泄漏特征推断、分阶段计时/显存打点、标准节点 `.npz` 导出）。
4. 运行最快基线 **`THREATRACE` on `THEIA_E3` (`Seed 0`)** 作为端到端验收门禁：
   - 核验导出 TEST 节点与本地冻结 `699,295` 集合 **100.00% 对齐**（`0` 缺失节点、`118/118` GT 节点命中）；
   - 核验统一无标签评测器输出完整精确指标（`TP/FP/FN/Prec/Rec/F1/MCC/AUROC/AUPRC/ADP` + 反向 UUID tie-break 校核，零 Accuracy）；
   - 核验 6 段耗时、三口径显存与 cgroup/time 宿主内存日志完备，以及根盘零写入。

### Phase 2：`THEIA_E3` 全 5 基线复现与验收（`Seed 0`，单卡独占）
- 按从快到慢顺序执行，确保每项资源数据无并发干扰：
  1. `THREATRACE`（Phase 1 已完成验收，或以统一最终包装脚本复跑锁定）
  2. `MAGIC`（~4–8 min）
  3. `NODLINK`（~7–13 min）
  4. `FLASH`（~8–15 min）
  5. `KAIROS`（~15–28 min）
- 全部跑完后立刻运行统一评测器，核查 5 基线在 `THEIA_E3` 上的 `699,295` 节点覆盖率、原生判决指标与统一 FPR 预算辅助表，**全部验收通过后再进入 `THEIA_E5`**。

### Phase 3：`THEIA_E5` 全 5 基线复现与 9 方法最终汇总（`Seed 0`，单卡独占）
- 同顺序执行：`THREATRACE`（~6–10 min）→ `MAGIC`（~10–16 min）→ `NODLINK`（~22–35 min）→ `FLASH`（~25–40 min）→ `KAIROS`（~45–75 min）。
- 每完成 1 个基线即核查 `747,452` 节点覆盖率与 `69/69` GT 命中率，归档模型权重、标准化 `.npz`、原始日志与资源 JSON；若开启磁盘保护模式，归档后立即清理可重建的 `feat_inference`/`construction` 大缓存，保持数据盘 `>= 148 GiB` 可用空间。
- 最终生成 9 方法（`ORTHRUS / VELOX / ProvFusion / MSTC-PIDS` 本地既有 Seed 0 与 3-seed 结果 + `THREATRACE / NODLINK / MAGIC / FLASH / KAIROS` 本地 Seed 0 结果）完全同口径的统一主表、统一 FPR 预算辅助对照表与标准化资源对比表。

### 双卡 RTX 4090 总耗时预估（[本机推算]）

| 执行模式 | Phase 1（环境+冒烟） | Phase 2（E3 5 基线） | Phase 3（E5 5 基线） | 总墙钟耗时 | 科学严谨性说明 |
|---|---:|---:|---:|---:|---|
| **单卡严格独占串行（推荐用于正式资源表）** | `~0.5 h` | `~0.6 – 1.1 h` | `~1.8 – 2.9 h` | **`~2.9 – 4.5 h`** | 零 CPU/HDD/PCIe 争抢，壁钟耗时、宿主 RSS 与显存指标 100% 干净可发表 |
| **双卡 4090 并行（2 卡各跑不同基线，待双卡均空闲）** | `~0.5 h` | `~0.4 – 0.7 h` | `~1.1 – 1.7 h` | **`~2.0 – 2.9 h`** | 检测指标（AUC/F1/ADP）与单卡数学等价；但并发读 `/dev/sda` HDD 与共享 CPU 会轻度抬高 wall time，建议若双卡并行则对最终正式计时重跑纯推理段或在单卡下采集最终时间 |

---

## 8. 暂停等待确认清单（请逐项确认后再启动 Phase 1）

在进入任何环境搭建、代码补丁或训练之前，请您确认以下 5 项关键决策：

1. **版本锁定确认**：是否确认锁定 **PIDSMaker `6.0.0`**（`/mnt/datadisk/yby/pidsmaker/archives/PIDSMaker/PIDSMaker-main`）+ 既有 **Parquet v1**（`/mnt/datadisk/yby/pidsmaker/datasets/{theia_e3,theia_e5}`）+ 数据盘隔离 Python 3.12 环境（`/dev/shm` 暂存构建，根盘 `0 MB`）？
2. **超参口径确认**：是否确认全部 5 基线使用默认论文配置 `config/<system>.yml`，**严禁启用**含测试集 ADP 网格搜索泄漏的 `--tuned` 配置？
3. **无泄漏 Checkpoint 选择确认**（`NODLINK` 与 `KAIROS`）：
   - **B1（推荐）**：`THREATRACE` 原生单集成、`FLASH`/`MAGIC` 用 `last_epoch` (`epoch 11`)、`NODLINK`/`KAIROS` 用严格良性 **`min_val_loss`** 择优；
   - 或 **B2**：全部 4 个多轮模型统一用 **`last_epoch` (`epoch 11`)**？
4. **两项算法协议适配确认**：
   - `MAGIC`：将测试集泄漏阈值 `mean(test_magic_score)` 改为严格良性验证集 **`mean(val_magic_score)`**（并在表中显式标注“Val-Calibrated 协议适配版”）；
   - `FLASH`：修复 `feat_inference_flash.py:68` 跨切分未来边泄漏，采用 **方案 C1（`train` 仅用 `train`、`val` 用 `train+val`、`test` 按日因果累积）**（并显式标注“因果防泄漏特征适配版”）；
   - 同时保留 5 基线各自原生二值判决为主表，并增设**基于验证集统一 FPR 预算的辅助对照表**，是否同意？
5. **GPU 独占与数据盘空间策略确认**：
   - 当前 GPU 0/1 仍有外部进程 PID `34627` 占用，是否同意 Phase 1 仅在纯 CPU / 轻度 CUDA 冒烟验证，Phase 2–3 等待空卡槽后按**单卡独占串行**执行（总耗时仅 ~3–4.5 h，资源指标完全干净）？
   - 数据盘当前余 `176 GiB`，是否同意启用 `--keep_best_epoch_only` 并在每个基线验收归档（保留权重 + 导出 `.npz` + 全套日志）后清理可重建的大体积中间特征缓存，以确保 `/mnt/datadisk` 始终维持 `>= 148 GiB` 安全余量？
