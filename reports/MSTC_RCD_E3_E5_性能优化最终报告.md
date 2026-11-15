# MSTC-RCD E3-B / E5-B 极致性能优化最终报告

- 报告生成时间：2026-11-15（北京时间，UTC+8）
- 主机：`u4090`（2 × NVIDIA RTX 4090，i9-13900K，32 逻辑核，125 GiB RAM）
- 训练 Python：`/home/yby/mstc/envs/mstc-pids/bin/python`（3.10.19，PyTorch 2.4.1+cu124，g++ 13.3）
- 基线仓库：`/home/yby/mstc/code/orthrus-native-final-20261115` @ `8a0fa62`（原生整合基线 `41bca0c`）
- 优化工作树：`/home/yby/mstc/code/orthrus-extreme-20261115`
- 优化分支：`perf/e3-e5-extreme-20261115`
- 提交：`dac1b68`（`perf(mstc): exact native candidate catalogue with parallel Top-K for E3/E5`）
- 冻结算法参考：`2195f9e`（`src/mstc/rcd_sampler.py`，逐字节差分基准）

---

## 第一部分 执行摘要

**任务状态：部分完成（正确性全部达标；性能显著提升；4–6 小时目标未达成）。**

已完成的工作：

1. 全链路性能审计（真实数据、真实因果前缀、逐组件计时）；
2. 在独立 worktree / 独立分支实现两级优化：**精确原生候选目录镜像** + **释放 GIL 的确定性并行精确 Top-K**，并**向量化候选输出装配**；
3. 严格零容差等价验收（CPU 与 CUDA 双环境，含生产 checkpoint 保存/加载续算）；
4. 独占 GPU 与共享 GPU 两组性能实测，以及**整轮 epoch 采样剖析**；
5. 代码提交、证据归档、本报告。

**最大实际收益（独占 GPU，同一批、同一状态、配对交错测量）：**

| 场景 | 优化前 | 优化后 | 加速 |
|---|---:|---:|---:|
| E5 Batch 451（单批 31,177,984 次精确 BLAKE2b 排名） | 14.258 s | 0.718 s | **19.85×** |
| E5 Batch 451 候选准备（prepare） | 14.115 s | 0.569 s | **24.80×** |
| E3 末段（Batch 7000+）完整 Batch | 1.823 s | 0.497 s | **3.66×** |
| E3 中段（Batch 4000+）完整 Batch | 1.459 s | 0.492 s | **2.96×** |
| E3/E5 早段完整 Batch | 0.150/0.193 s | 0.113/0.139 s | 1.33×/1.39× |
| E5 中段完整 Batch | 0.318 s | 0.241 s | 1.32× |

**剩余瓶颈（决定目标是否可达）：** 采样器已不再是主要瓶颈。整轮采样剖析显示，优化版单批耗时构成为
**候选准备 30–40%、encoder 前向 55–60%、反向 6–8%**。E5 的 encoder 前向单批约 298 ms，
即使把采样器成本降到零，六轮仍需约 17.8 小时。

**目标判定：**

- **E3-B：未达 ≤6 h。** 按整轮采样外推约 **7.1 h**（优化前约 14–15 h 量级，未做整轮实测）。
- **E5-B：远未达 ≤6 h。** 按整轮采样外推约 **28.9 h**。
- 两个目标的差距分别需要再提升 **1.2×**（E3）与 **5.7×**（E5）的端到端吞吐，且 E5 的差距不能靠继续优化采样器弥补。

---

## 第二部分 原始性能问题（含真实测量证据）

### 2.1 现场状态核实（任务开始时）

- 两个正式训练进程均已于 `2026-11-15T10:09:47Z` 以 **exit 143（SIGTERM）** 结束，启动器收据一致；未假定任何历史 PID 有效。
  - E3-B：`.../native_final_20261115_1707/E3/formal`，最后进度 `TRAIN epoch 3 batch 1100`（560,123 events），`B/` 下只有 `config_resolved.json`，无完整 epoch checkpoint。
  - E5-B：`.../native_final_20261115_1707/E5/formal`，最后进度 `TRAIN epoch 1 batch 800`（408,696 events），同样无完整 epoch checkpoint。
- 两张 GPU 在任务前期被**另一用户**的计算进程占用（约 11.9/13.5 GB、99% 利用率）。未向其发送任何信号、未暂停、未修改；同时在后期其退出后补测了**独占基准**。证据：`reports/evidence/environment_receipt.json`。
- 正式启动器 `scripts/launch_p5_19_paired_training.sh` **没有**导出 `MSTC_RCD_SAMPLER_BACKEND=native`，即两次正式运行实际走的是**默认 Python 排名后端**。这一点决定了历史 batch 延迟的基线口径。

### 2.2 真实运行时延迟证据（正式运行日志）

| 数据集 | 区间 | 每 100 批墙钟 | 折算 s/batch | 备注 |
|---|---|---:|---:|---|
| E3 | epoch 3, batch 100→1100 | 39.7 / 61.3 / 66.6 / 67.5 / 63.0 / 74.1 / 80.7 / 76.8 / 76.2 / 58.8 / 82.9 s | 0.40–0.83 | Python 后端 + 共享 GPU |
| E5 | epoch 1, batch 0→400 | 15.7 / 15.2 / 4.5 / 20.1 s | 0.04–0.20 | 早段候选负载低 |
| E5 | epoch 1, batch 400→800 | 467.1 / 117.0 / 477.5 / 795.5 s | **4.67–7.96** | 历史增长后候选爆炸 |

### 2.3 全链路逐组件剖析（真实 TRAIN 批，CPU 单线程，Python 后端）

| 数据集/位置 | load | prepare | forward（含 prepare） | forward（不含 prepare） | backward | Adam |
|---|---:|---:|---:|---:|---:|---:|
| E3 batch 1000 | 1.0 ms | 171 ms | 393 ms | 222 ms | 130 ms* | 2.7 ms |
| E3 batch 4000 | 2.0 ms | 2,131 ms | 2,600 ms | 469 ms | 335 ms* | 2.9 ms |
| E3 batch 7000 | 2.2 ms | 1,584 ms | 1,959 ms | 375 ms | 210 ms | 3.2 ms |
| E5 batch 12000 | 5.3 ms | 151 ms | 302 ms | 151 ms | 73 ms | 2.6 ms |

\* 两批均值；E3 前两行含冷启动波动。

### 2.4 热点归因（cProfile + 逐候选审计）

- `RelationCandidateSampler._rank`：每个候选一次 BLAKE2b-128 + 一次 `str(node).encode()`；
  E5 batch 12000 单批 **229,527 次**，E3 batch 1000 单批 **118,332 次**。
- E5 Batch 451 单批 **31,177,984 次精确排名**（真实前缀重放复现，与历史诊断一致）。
- 原生 `select` 路径每个候选仍需：Python 集合迭代、`PySet_Contains`、两层 `PyDict_GetItem`、
  `PyObject_RichCompareBool(first_t >= timestamp)`——合计约 320 ns/候选（Python 路径约 505 ns/候选）。
- 候选输出装配：每个被选候选 2 次 Python 级张量写入（`result[i,j]`、`out_src[i,j]`/`out_dst[i,j]`），
  K=4、512 事件 → 每批约 2,048×2 次；实测约 0.09 s/批（低负载批次的 25–30%）。
- 每批 `pending.nodes = self.nodes.copy()` 与集合写时复制：随目录规模线性增长。

### 2.5 瓶颈分类（明确区分）

| 类别 | 是否存在 | 证据 |
|---|---|---|
| CPU 计算瓶颈 | **是（主因）** | 候选枚举/排名占 prepare 的 48–70%；encoder 前向 Python/torch CPU 分派 |
| GPU 计算瓶颈 | 否 | 单进程峰值显存 0.39–2.09 GB；独占 GPU 下 forward 仅 84–298 ms 且大幅受 CPU 侧驱动 |
| CPU/GPU 同步瓶颈 | 共享时**是** | 同一 E5 中段：prepare 在共享 GPU 下 0.159 s/batch，独占时 0.067 s（`.cpu()` 触发设备同步） |
| 数据结构/内存访问瓶颈 | **是** | 每候选 2 次 dict 查找；每批 O(目录) 字典拷贝；TreeMap/ChainMap 集合 COW |
| 外部资源竞争 | 前期**是** | 另一用户进程占满两张卡；已单列共享/独占两组数据 |

> 说明：本报告不使用"整卡 GPU-Util"作为本实验独占计算利用率。所有 GPU 相关结论均来自单进程分量计时、
> 单进程 CUDA 事件计时与 `torch.cuda.max_memory_allocated`（本进程）。

---

## 第三部分 完成的优化

### 3.1 精确原生候选目录镜像（`catalogue_*`）

- 文件：`src/mstc/native/rcd_native.cpp`、`src/mstc/rcd_sampler.py`、`src/mstc/native_sampler.py`
- 原理：在扩展内维护"（角色池, 活动桶）→ 节点（含 `first_t`）"的原生连续数组，
  只在 Python 侧**真正变更桶归属/角色归属**的罕见时刻同步（新节点、角色首次加入、计数跨越 2 的幂），
  因此常规事件不产生额外原生调用。
- 事务：`prepare_batch` 打开事务，所有增删记 undo 日志；`sample_batch` 抛错即精确回滚；
  `commit_prepared` 才真正提交。与 Python 侧 pending/commit 语义一一对应。
- 不变性：镜像只是 `_activity_pools` + `first_t` 的派生缓存；`verify_native_catalogue()` 可逐桶比对。
- 加速来源：每个候选只剩"顺序读 `(node, first_t)` + 两次整数比较 + 跳过判断"，不再触碰 Python 对象。

### 3.2 确定性并行精确 Top-K

- 原理：距离层按**升序**逐层消费，每层收集该层的桶区间，按固定分片切分，**每线程独立 bounded heap**，
  以完全相同的 `(digest, node)` 全序合并；层内取满 `remaining` 后立即停止。
- 为什么等价：`(digest, node)` 是**全序**，K 个最小元素与枚举顺序无关；分层语义保证"远层永不挤占近层"，
  与冻结实现逐位一致（这一条在实现初期曾出错，已由差分测试捕获并修正）。
- 并行后端：编译期探测 `-fopenmp`，支持则用 OpenMP（`num_threads` + 每线程静态区间），否则串行回退。
  线性区全程持有 GIL 之外执行（`Py_BEGIN_ALLOW_THREADS`），仅在审计回调时强制单线程。
- 线程数：`MSTC_RCD_SAMPLER_THREADS`（默认 `min(16, 可用核数)`）；结果与线程数无关（有专项测试）。

### 3.3 候选输出向量化装配

- 文件：`src/mstc/rcd_sampler.py`
- 两次 Python 级张量写入/候选 → 每批一次批量装配（`torch.tensor` + 广播写入 + 单次 `torch.stack`）。
- 数值、dtype、写入位置 `(row, slot)` 完全一致；`x_src/x_dst` 的"先赋当批特征、再覆盖被替换端点"的顺序保持不变。

### 3.4 其他

- `_observe_true` 新节点少一次 dict 拷贝；`_pool_ids` 在事务副本间共享（只增 id，不影响状态）。
- 构建脚本支持 `--no-openmp` 与自动探测；新增 `-pthread`。
- 新增工具：`scripts/profile_e3_e5_pipeline.py`（含 `--scan-epoch` 整轮采样）、
  `scripts/benchmark_e3_e5_pipeline.py`（配对交错基准）、
  `scripts/validate_e3_e5_catalogue.py`（候选全集/Top-K/状态差分）、
  `scripts/verify_e3_e5_model_equivalence.py`（loss/梯度/Adam/RNG/checkpoint 零容差）、
  `scripts/summarize_epoch_scan.py`。
- 新增测试：`tests/test_extreme_catalogue.py`（7 项，含线程数不变性与事务回滚）。

### 3.5 默认关闭与回退

`MSTC_RCD_SAMPLER_BACKEND=native` 与 `MSTC_RCD_CATALOGUE=1` 均为显式开启；
不设置时行为与冻结版本完全一致（默认 Python 后端、无原生目录）。
因此可随时回退到旧路径，无需改代码。

---

## 第四部分 性能对比（全部来自真实日志）

> 口径说明：所有数字均为**完整 Batch**（load + H2D + 候选准备 + 正/负例前向 + 反向 + Adam），
> 同进程、同一因果前缀、同一批、配对交错（偶数轮 python→catalogue，奇数轮反向）。
> 未使用"最快一次"；CPU 与独占 GPU 分别报告。原始逐轮数据见
> `reports/evidence/bench_e3/`、`bench_e5/`、`bench_gpu_e3/`、`bench_gpu_e5/`、`ex_e3_paired/`、`ex_e5_paired/`。

### 4.1 E3-B 完整 Batch（CPU，2 批/阶段，1 轮）

| 阶段 | 起始批 | python ms/batch | catalogue ms/batch | 完整加速 | prepare 加速 | events/s（前→后） |
|---|---:|---:|---:|---:|---:|---:|
| Early | 30 | 250 | 209 | 1.19× | 2.64× | 2,051 → 2,446 |
| Middle | 4000 | 1,891 | 877 | 2.16× | 7.34× | 271 → 584 |
| Late | 7000 | 2,244 | 736 | 3.05× | 14.38× | 228 → 696 |

### 4.2 E3-B 完整 Batch（独占 GPU0，2 批/阶段，2 轮交错均值）

| 阶段 | 起始批 | python ms/batch | catalogue ms/batch | 完整加速 | prepare 加速 | events/s（前→后） |
|---|---:|---:|---:|---:|---:|---:|
| Early | 30 | 150 | 113 | 1.33× | 2.71× | 3,408 → 4,535 |
| Middle | 4000 | 1,459 | 492 | 2.96× | 6.91× | 351 → 1,040 |
| Late | 7000 | 1,823 | 497 | 3.66× | 11.67× | 281 → 1,029 |

### 4.3 E5-B 完整 Batch（CPU）

| 阶段 | 起始批 | python ms/batch | catalogue ms/batch | 完整加速 | prepare 加速 | events/s（前→后） |
|---|---:|---:|---:|---:|---:|---:|
| Early | 32 | 350 | 293 | 1.20× | 2.74× | 1,462 → 1,749 |
| Middle | 12000 | 383 | 288 | 1.33× | 2.80× | 1,338 → 1,779 |
| Hot（451） | 450 | 16,125 | 1,371 | **11.76×** | 17.94× | 32 → 373 |

### 4.4 E5-B 完整 Batch（独占 GPU1）

| 阶段 | 起始批 | python ms/batch | catalogue ms/batch | 完整加速 | prepare 加速 | events/s（前→后） |
|---|---:|---:|---:|---:|---:|---:|
| Early | 32 | 193 | 139 | 1.39× | 2.76× | 2,658 → 3,693 |
| Middle | 12000 | 318 | 241 | 1.32× | 2.39× | 1,608 → 2,124 |
| Hot（451） | 450 | 14,258 | 718 | **19.85×** | 24.80× | 36 → 713 |

### 4.5 E5-B 完整 Batch（共享 GPU，另一用户占卡）

| 阶段 | 起始批 | python ms/batch | catalogue ms/batch | 完整加速 | prepare 加速 | events/s（前→后） |
|---|---:|---:|---:|---:|---:|---:|
| Middle | 12000 | 745 | 232 | 3.21× | 2.40× | 687 → 2,209 |
| Hot（451） | 450 | 15,192 | 1,076 | 14.12× | 16.25× | 34 → 476 |

> 共享与独占的差异集中在 `.cpu()` 同步与 H2D（E5 中段 h2d 0.036 s/batch vs 独占 0.001 s），
> 说明"共享资源"结论不能直接外推为独占性能，反之亦然。

### 4.6 连续 100 批窗口（优化版，独占 GPU，代表性与重尾）

| 窗口 | 批数 | 均值 ms | 中位 ms | p90 ms | 最大 ms | prepare 占比 | events/s | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E3 Early（30–79） | 50 | 133 | 130 | 208 | 335 | 27.8% | 3,837 | 860 MiB |
| E3 Mid（3950–4049） | 100 | 552 | 543 | 814 | 973 | 43.8% | 923 | 1,108 MiB |
| E3 Late（6950–7049） | 100 | 786 | 783 | 1,130 | 1,564 | 36.9% | 645 | 1,174 MiB |
| E5 Early（32–81） | 50 | 112 | 105 | 170 | 321 | 24.1% | 4,505 | 906 MiB |
| E5 Hot 区（430–529） | 100 | 724 | 691 | 967 | 1,318 | 82.7% | 707 | 394 MiB |
| E5 Mid（11800–11899） | 100 | 773 | 400 | 1,514 | 1,916 | 37.7% | 662 | 1,895 MiB |

### 4.7 整轮 epoch 采样剖析（优化版，独占 GPU）

方法：单进程顺序流式走完整个 TRAIN epoch（未测量的批次走真实 `observe_batch` + `commit_history`），
每隔固定批数实测一批完整训练步。E3 采样 40 点（每 200 批），E5 采样 48 点（每 500 批）。

| 指标 | E3-B（8,045 批/轮） | E5-B（24,303 批/轮） |
|---|---:|---:|
| 单批均值 | **493 ms** | **546 ms** |
| 单批中位 / p10 / p90 / 最大 | 401 / 212 / 1,075 / 1,149 ms | 322 / 163 / 1,468 / 1,862 ms |
| 候选准备占比（均值） | 30%（170 ms） | 40%（210 ms） |
| encoder 前向（不含 prepare）均值 | 281 ms | 298 ms |
| 反向均值 | 40 ms | 35 ms |
| events/s | 1,005 | 938 |

### 4.8 资源占用

| 项目 | E3 | E5 |
|---|---|---|
| 进程 RSS 峰值（含目录/快照） | 约 3.0–3.9 GB | 约 4.1 GB |
| 单进程 CUDA allocated 峰值 | 1.03–1.16 GB | 0.39–2.09 GB |
| CUDA reserved 峰值 | 2.31–2.65 GB | 2.32–2.78 GB |
| 候选目录节点数（整轮末） | 217,953（batch 4000 处） | 919,374（全量唯一节点） |
| CPU 使用 | 采样期 16 线程；单批 CPU 秒/墙钟明显 >1（采样段），非采样流式重放为单核 | 同左 |

> 未测量项：整卡 GPU 利用率、CPU 各核利用率明细、内存带宽计数器。上表未用整卡利用率推断本实验独占算力。

---

## 第五部分 正确性验收

### 5.1 采样器级（候选全集 / Digest / Top-K / 状态）

| 验收项 | 数据 | 规模 | 线程 | 结果 |
|---|---|---:|---:|---|
| 候选**全集**逐候选审计（`(event_id, node, BLAKE2b-128)` 多重集）+ Top-K/mask/特征/reasons/diagnostics + 目录状态 | E3 真实前缀 20→22 批 | 370,945 候选 | 8 | **PASS** |
| 同上（关闭全量审计，验证并行归约） | E3 batch 4000→4001 | 3,933,892 候选 | 16 | **PASS** |
| 同上 | E3 batch 7000→7001 | 3,279,821 候选 | 16 | **PASS** |
| 同上 | E5 batch 450→451（热点） | 31,177,984 候选 | 16 | **PASS** |
| 同上（1 线程对照） | E5 batch 450→451 | 31,177,984 候选 | 1 | **PASS** |
| 原生镜像 vs Python 权威目录（逐桶） | 上述全部 | 全目录 | — | **PASS** |
| 线程数不变性（1 vs 4 / 1 vs 16） | 合成 + 真实 | — | — | **PASS** |
| 事务回滚后目录与镜像不变 | 合成 | — | — | **PASS** |

容差：**0**（`torch.equal` / 字节相等 / 结构相等）。候选全集的对照对象是冻结提交 `2195f9e` 的 Python 实现，
每个候选重新计算 `hashlib.blake2b(prefix + str(node), digest_size=16)` 后再比对。

### 5.2 模型级（Loss / 梯度 / 参数 / Adam / RNG / History / checkpoint）

| 环境 | 数据 | 比较张量数 | 覆盖 | 结果 |
|---|---|---:|---|---|
| CPU | E3 真实 batch 20–22 + checkpoint 续算 2 步 | 11,217 | loss/type/RCD、全部梯度（含 None）、全部参数、Adam step/exp_avg/exp_avg_sq、Python/NumPy/Torch RNG、HistoryStore、候选目录 | **PASS**（误差 0） |
| CPU | E5 真实 batch 40–41 + 续算 2 步 | 6,662 | 同上 | **PASS**（误差 0） |
| CUDA | E3 真实 batch 20–21 + checkpoint 续算 2 步 | 7,579 | 同上 + CUDA RNG | **PASS**（误差 0） |
| CUDA | E5 真实 batch 40–41 + 续算 2 步 | 6,666 | 同上 + CUDA RNG | **PASS**（误差 0） |

checkpoint 连续性走的是**生产** `save_training_checkpoint` / `load_training_checkpoint(restore_rng=True)`：
参考实现保存 → 新模型加载 → epoch 边界 `reset_state` → 继续训练，与参考实现逐步逐张量对齐。

### 5.3 回归

| 测试集 | 结果 |
|---|---|
| `tests/test_mstc_rcd.py` + `tests/test_e3b_native_sampler.py` + `tests/test_p5_21_long_history.py`（`MSTC_RCD_SAMPLER_BACKEND=native`） | **101 passed, 1 failed** |
| `tests/test_extreme_catalogue.py`（新增） | **7 passed** |

唯一失败项 `test_branch_and_immutable_baseline` 断言的是"必须处于冻结分支"，在**未改动的基线工作树**上同样失败，
属分支名断言，与本优化无关。

### 5.4 未做/未验证事项（如实列出）

- 未运行完整 6 轮端到端训练（任务明确禁止自动重启）。
- 未做完整 VAL 的端到端计时（VAL 成本为分量求和估算）。
- Windows 原生兼容性未重新验证（本次改动仅用 C++17 + 可选 OpenMP，未引入新依赖）。
- 未验证共享 GPU 下 CUDA OOM 边界（本次单进程峰值 2.09 GB allocated）。

---

## 第六部分 预计完整训练时间

估算公式（每轮）：

```
T_epoch = B_train × t_train + B_train × t_replay + B_val × t_val + t_ckpt
```

实测输入（独占 GPU）：`t_replay ≈ 4.4 ms/batch`（实测 4.33–4.57 ms）；
`t_ckpt ≈ 5 s`（模型 <10 MB，含 Adam）；`t_train` 与分量取 4.7 节整轮采样。

### 6.1 E3-B（8,045 TRAIN 批/轮，516 VAL 批/轮）

| 组成 | 计算 | 每轮耗时 |
|---|---|---:|
| TRAIN | 8,045 × 0.493 s | 3,966 s（1.10 h） |
| 历史重放（replay） | 8,045 × 0.0044 s | 35 s |
| VAL（含 RCD 评分） | 516 × (0.170 + 0.281) s | 233 s |
| checkpoint 等 | — | ~5 s |
| **合计** | — | **4,239 s（1.18 h）** |
| **6 轮** | — | **25,434 s ≈ 7.1 h** |

- **是否满足目标：否。** 距 ≤6 h 差约 18%，距 ≤4 h 差约 1.8×。
- 不确定性：整轮采样 40 点（每 200 批 1 点），采样点之外的批次按流式重放处理；VAL 为分量求和而非端到端；
  未做 6 轮实测。若 Epoch 3–6 的目录/历史规模导致候选负载略增，实际可能再高 5–15%。
- 若需达 ≤6 h：`t_train` 需 ≤ 0.415 s（当前 0.493 s），即再提升约 1.2×；达 ≤4 h 需 ≤ 0.277 s（1.8×）。

### 6.2 E5-B（24,303 TRAIN 批/轮，7,788 VAL 批/轮）

| 组成 | 计算 | 每轮耗时 |
|---|---|---:|
| TRAIN | 24,303 × 0.546 s | 13,269 s（3.69 h） |
| 历史重放（replay） | 24,303 × 0.0044 s | 107 s |
| VAL（含 RCD 评分） | 7,788 × (0.210 + 0.298) s | 3,956 s（1.10 h） |
| checkpoint 等 | — | ~5 s |
| **合计** | — | **17,337 s（4.82 h）** |
| **6 轮** | — | **104,022 s ≈ 28.9 h** |

- **是否满足目标：否，差距很大（约 4.8×）。**
- 不确定性：E5 候选负载**重尾**（p90 1,468 ms、最大 1,862 ms），整轮采样 48 点可能低估尾部批次占比；
  若尾部批次比采样更密，实际可能更差。
- 若需达 ≤6 h：`t_train` 需 ≤ 0.095 s（当前 0.546 s，需 5.7×），且 VAL 需同步压缩。

### 6.3 两实验并行（各占一张 4090）

采样器默认最多 16 线程；两进程并跑会在 32 逻辑核上互相争用（16+16）。
建议并行时把 `MSTC_RCD_SAMPLER_THREADS` 设为 **8–12**，并在正式日志中记录该设置。

### 6.4 与优化前对比（预测，非实测）

优化前完整 6 轮的端到端耗时**未实测**（E5 单轮在 Python 后端下按 2.42 s/batch 的历史实测外推即需约 16 h/轮）。
按 4.1–4.4 的配对加速比外推：

| 数据集 | 优化前（外推） | 优化后（外推） | 端到端倍数 |
|---|---:|---:|---:|
| E3-B 6 轮 | ≈ 14–15 h | ≈ 7.1 h | ≈ 2.0× |
| E5-B 6 轮 | ≈ 50–100 h | ≈ 28.9 h | ≈ 1.7–3.5× |

上表为**预测**，依据是"同批配对加速比 × 整轮采样构成"，不是实测六轮。

---

## 第七部分 未解决问题

### 7.1 性能瓶颈（按影响排序）

1. **encoder 前向的 CPU 开销（最大项）**：E3 281 ms/批、E5 298 ms/批，占单批 55–60%。
   主要来自 `MSTC::prepare_scales`、`MSTC::encoder.current_projection`、`scan_scale` 的
   `full_data_query`（`MappedHistory.get_event_values` 的 `searchsorted`/`unique`/行物化）
   以及逐尺度 `torch.isin`/`unique`/`searchsorted` 的 Python 分派。
   证据（E5 中段 100 批 window 的嵌套剖析）：`perf.T_forward` 72.5 s / 100 批，
   其中 `encoder.current_projection` 40.1 s、`T_scale_prepare` 36.5 s、`scan_scale.long.full_data_query` 17.9 s。
2. **E5 候选负载重尾**：p90 1.47 s、最大 1.86 s；热点批仍有 3,118 万候选需要完整精确排名。
3. **VAL 成本**：E5 占整轮 23%（3,956 s/轮），其中 `score_batches` 的逐事件 Python 记录不可忽略。
4. **并行效率**：E5 Batch 451 从 1 线程 4.395 s 到 16 线程 0.947 s，仅 4.6×（非 16×）。
   原因是 8 个 P 核 + 16 个 E 核的混合架构、随机访存与超线程带宽限制。
5. **共享 GPU 下的同步放大**：`prepare_batch` 内部的 `.cpu()` 会等待被抢占的设备。

### 7.2 正确性风险（已识别并受控）

- 原生镜像与 Python 目录是**双状态**：已有事务 undo 日志、逐桶校验函数与 7 项专项测试；
  但任何未来绕过 `_observe_true` / `rebuild_activity_index` 直接改写 `nodes`/`_activity_pools` 的新代码都会破坏一致性。
  建议在新增快照/恢复入口时强制调用 `rebuild_activity_index()`。
- 候选**枚举顺序**与冻结实现不同（集合迭代顺序 vs 原生数组顺序）。已验证候选**多重集**与 Top-K 完全一致；
  但若未来有代码依赖枚举顺序（当前没有），需重新评估。
- 原生 `catalogue_select` 的 `first_t` 是插入时快照；这与冻结实现读取 `nodes[node]['first_t']` 等价，
  前提是 `first_t` 永不变更（当前成立）。

### 7.3 资源限制

- 两张 GPU 在任务前半段被他人占用；独占基准是在其退出后补测的，两组数据都已保留。
- 32 逻辑核在"两实验并行 + 每进程 16 线程"时会超订，需要限制线程数。

### 7.4 进一步优化空间（工程成本估计）

| 方向 | 预期收益 | 成本/风险 |
|---|---|---|
| encoder 图簿记向量化（`scan_scale`/`_prepare_scale`/`current_projection`） | E3/E5 单批 −30~45% | 高：必须逐位等价；涉及共享 encoder 与 exact-row linear，需要大规模零容差回归 |
| `MappedHistory` 批量取行（合并 5 次字段查询为 1 次、避免重复 `unique`） | 单批 −8~12% | 中：纯 CPU 侧，可保持数值不变 |
| VAL 评分向量化（去掉逐事件 Python 字典） | E5 每轮 −15~20 min | 中：需保持 `val_joint_loss` 逐事件语义 |
| 采样器 SIMD/哈希批处理（BLAKE2b 4 路并行） | 热点批再 −30~50% | 中高：需保证 digest 逐字节一致 |
| GPU 侧候选排名 | 视负载 | 高：需 CPU→GPU 传输与同步，且本模型 GPU 并非瓶颈 |

---

## 第八部分 最终交付物

| 项目 | 内容 |
|---|---|
| Git 分支 | `perf/e3-e5-extreme-20261115` |
| Git 提交 | `dac1b68`（父提交 `8a0fa62`） |
| 工作树 | `/home/yby/mstc/code/orthrus-extreme-20261115` |
| 核心源码 | `src/mstc/native/rcd_native.cpp`、`src/mstc/rcd_sampler.py`、`src/mstc/native_sampler.py` |
| 构建 | `CUDA_VISIBLE_DEVICES='' /home/yby/mstc/envs/mstc-pids/bin/python scripts/build_e3b_native_sampler.py`（产物 `src/mstc/_rcd_native*.so`，含 `_rcd_native.build.json` 记录源码/二进制/编译器 SHA） |
| 测试 | `CUDA_VISIBLE_DEVICES='' MSTC_RCD_SAMPLER_BACKEND=native python -m pytest -q tests/test_extreme_catalogue.py tests/test_e3b_native_sampler.py tests/test_p5_21_long_history.py tests/test_mstc_rcd.py` |
| 正确性工具 | `scripts/validate_e3_e5_catalogue.py`、`scripts/verify_e3_e5_model_equivalence.py` |
| 性能工具 | `scripts/profile_e3_e5_pipeline.py`（含 `--scan-epoch`）、`scripts/benchmark_e3_e5_pipeline.py`、`scripts/summarize_epoch_scan.py` |
| 证据目录 | `reports/evidence/`（`bench_e3`、`bench_e5`、`bench_gpu_e3`、`bench_gpu_e5`、`ex_e3_paired`、`ex_e5_paired`、`scan_e3`、`scan_e5`、`val_*`、`model_equiv_*`、`consolidated_metrics.json`、`exclusive_baseline_metrics.json`、`epoch_scan_metrics.json`、`environment_receipt.json`） |
| 报告 | `reports/MSTC_RCD_E3_E5_性能优化最终报告.md` |
| 监控命令 | `tail -f /mnt/datadisk/yby/mstc/artifacts/<run>/THEIA_E*/launcher/training.log`；`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`；`ps -eo pid,etime,pcpu,rss,args | grep run_p5_19_paired` |
| 正式启用环境变量 | `MSTC_RCD_SAMPLER_BACKEND=native`、`MSTC_RCD_CATALOGUE=1`、`MSTC_RCD_SAMPLER_THREADS=8~16`（另需 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，与原启动器一致） |

---

## 第九部分 最终建议

1. **不要把"当前版本"宣传为已达成 4–6 小时目标。** 实测与整轮采样外推均为：E3-B ≈7.1 h、E5-B ≈28.9 h。
2. **优化版本在正确性上可以替换原正式版本**：CPU/CUDA 双环境零容差、候选全集与 Top-K 逐项一致、
   生产 checkpoint 续算一致；且默认关闭，可随时回退。
3. **建议 E3-B 先用优化版启动**（预计 7.1 h，比原路径快约 2×），并保留原路径作为回退；
   启动时把 `MSTC_RCD_SAMPLER_THREADS` 设为 8–12（若与 E5 并行）。
4. **E5-B 不建议现在启动**，理由（阻断项）：
   - 距 6 h 目标 4.8×，差距不在采样器，而在 encoder/数据通路；
   - 未做完整 6 轮端到端实测；
   - 需要第二阶段优化（第七部分 7.4 的前两项），预计可把 E5 单批从 546 ms 降到约 320–380 ms，
     即便如此六轮仍需约 17–20 h，仍需进一步压缩 VAL 与 encoder。
5. 若要真正达成 4–6 h，必须接受"重写 encoder 数据通路并做大规模逐位等价回归"的工程成本；
   本轮已在采样器侧把最主要的热点（最高 24.8×）消除，并留下完整的等价验收体系，可直接复用。
