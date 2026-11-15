# MSTC-RCD E3-B 候选采样专项优化

本报告针对冻结生产源码 `d8d3553`、收口版本 `2195f9e`；独立工作树为
`/home/yby/mstc/code/orthrus-e3b-sampler-fast`，分支为
`perf/e3b-native-sampler-v1`。仅本地提交，不 push。
最终验证代码树：`43a79e272b48ff0db9cde46b5cb620d6208f1dc5`；算法实现为 `639294d`，后续提交仅完善验证工具。
实现提交：`639294d7d78082744b64bf9a32d375d8abd638a0`（报告为后续独立文档提交）。

## 当前结论与发布门槛

已实现单线程 CPU 原生候选过滤、BLAKE2b-128 排名与精确 Top-K。默认仍为
Python 后端；只有显式设置 `MSTC_RCD_SAMPLER_BACKEND=native` 才启用扩展。
没有修改编码器、损失、超参数、checkpoint 格式或正式训练入口。

**当前不切换正在运行的 E3-B。** GPU 正式任务优先。开始阶段两张 GPU 繁忙，先只运行 CPU 验证；随后只读检查发现
PID 1607127 已不在进程表，GPU 1 无计算进程且正式启动器锁空闲，才按本任务授权
开始 GPU 1 上的有界匹配验证。未向 PID 2531969、1607127 或其他正式进程发送信号，
未自动恢复或启动正式训练。E3-B 所在 GPU 0 不运行本次验证，E5-B 不迁移。
GPU Early/Middle/Late 匹配与真实 Epoch-2 checkpoint 的 16 批连续更新均已
**PASS，最大绝对/相对误差均为 0**。完整候选准备有稳定收益，但 GPU Batch 三轮均值
只达到 Middle **1.812×**、Late **1.519×**（保留波动轮），**未达到 2–3× 端到端目标**。
本轮不为应用该优化主动迁移当前 Seed 0，也没有启动新的正式训练。

## 瓶颈与实现

原先两批 Middle 总计 13.019 s，prepare 12.486 s，`_rank` 9,727,917 次；
Late 总计 20.237 s，prepare 19.384 s，`_rank` 14,886,483 次。这些是带
profiler 的旧记录，不能直接与本报告无 profiler 的 CPU 吞吐相除。

冻结版本已有精确活动桶索引，本次保留它及 Python 事件循环和事务。每个事件仍先
登记当前正例，再按相同距离层、相同桶顺序遍历集合；当前时间的可见性、排除集合、
关系角色、冷启动和历史更新均沿用冻结代码。

每个距离层一次进入 C++：直接迭代现有集合并访问现有目录，完成目标/另一端/已知正例
过滤、`first_t >= timestamp` 排除、十进制 signed int64 ID 编码、BLAKE2b-128
以及 `(digest bytes, signed node ID)` 精确 Top-K。距离层在 Python 中仍按升序合并。
BLAKE2b 参数为 digest_size=16，而非截取默认 64 字节摘要。

原先每个候选都创建 decimal str/bytes、hash copy、digest bytes、三元组并保留
完整 eligible 列表；现在常规路径每个候选使用固定大小 C++ 栈数据，堆中仅保留 K 条，
只为最终选中的候选创建 Python bytes/tuple。候选全集、枚举顺序及精确排名不变。
没有随机抽样、近似排序、并行归约或 RNG 调用。

未新增随历史更新的持久原生索引、候选缓存或节点 ID 映射，避免双份状态、回滚和
checkpoint 恢复时的失配。`prepare_batch` 原有字典浅拷贝、集合 COW、输出特征
拷贝和提交逻辑均保留，全部计入完整 prepare 基准。自定义 `_rank` 覆盖仍走
Python 路径，以保留调试和强制 tie 测试语义。

## 文件与可复现构建

| 文件 | 用途 |
|---|---|
| `src/mstc/rcd_sampler.py` | 每批选择后端，每距离层批量调用，保留原有事务与状态更新 |
| `src/mstc/native_sampler.py` | 显式启用和懒加载；缺少扩展时明确失败，不偷偷编译 |
| `src/mstc/native/rcd_native.cpp` | 公开 CPython API、独立 BLAKE2b、精确有界堆、审计入口 |
| `scripts/build_e3b_native_sampler.py` | 单编译器显式构建，可选 UBSan；记录源文件、二进制、编译器 SHA |
| `tests/test_e3b_native_sampler.py` | 直接加载冻结版本的严格差分、64 位边界、事务、CPU 数值续算 |
| `tests/test_mstc_rcd.py` | 仅将本次授权的新分支加入既有分支约束测试 |
| `scripts/validate_e3b_native_sampler.py` | 真实 TRAIN 快照逐候选审计、交错 prepare 基准 |
| `scripts/benchmark_p5_21_long_history.py` | 显式选择冻结参考提交、在参考 sampler 安装后挂载计时；不改变原默认参考合同 |
| `scripts/probe_e3b_sampler_batches.py` | 复用既有有界 Batch 基准/trace，额外计完整 prepare |
| `scripts/verify_e3b_sampler_resume.py` | 空闲 GPU 上真实 E3-B Epoch 边界续算及 CPU 零容差比较 |
| `.gitignore` | 忽略当前 Python ABI 的本地构建说明文件（`.so` 已由原规则忽略） |

构建只需现有 Python C 头文件、g++ 和 C++17；不新增 pybind11、OpenSSL、Torch C++
ABI 或 CUDA 编译依赖。使用 Python 3.10.19、g++ 13.3、`-O3`，不使用
`-march=native`。40 KiB 左右的 `.so` 不提交，目标环境须用自己的训练 Python 重建。
训练导入时不会编译；默认后端无需编译器或 `.so`。

```bash
cd /home/yby/mstc/code/orthrus-e3b-sampler-fast
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/yby/mstc/envs/mstc-pids/bin/python
nice -n 10 taskset -c 31 "$PY" scripts/build_e3b_native_sampler.py
MSTC_RCD_SAMPLER_BACKEND=native nice -n 10 taskset -c 31 "$PY" -m pytest -q tests/test_e3b_native_sampler.py
```

## 严格差分范围

参考实现通过 `git show 2195f9e:src/mstc/rcd_sampler.py` 动态加载，未拷写或
放宽参考逻辑。新旧结果均由 `tree_errors`/逐字节断言比较，绝对和相对误差必须为 0。

- 先对未改动实现建立基线，10 项差分通过；原生实现最初 24 项通过。
- signed int64 极值、超过 2^53 的 ID、负 seed、空前缀、128 字节摘要分块边界。
- 全十类关系、同时间多事件、冷启动、不足 K、多个距离层、强制摘要 tie、K=1/4/32。
- 候选 ID 与顺序、mask、reason、特征、诊断、关系和活动索引；prepare 父状态不变，
  pending 和 commit 状态一致；reset 和从权威目录重建索引一致。
- Python/NumPy/Torch RNG 前后状态不变。原生实现无持久状态。
- CPU 合成模型使用实际保存/恢复接口，比较 Epoch 边界后连续 9 次更新的 loss、
  全量梯度（包含 None）、参数、Adam、RNG、HistoryStore 和目录；包含有效 RCD 负例。
  这是合成 checkpoint，**不是正式真实 checkpoint 的迁移证明**。
- 最终候选/因果/模型回归 99 项通过，另补充 GPU busy、标签访问、默认后端保护 3 项通过。
- UBSan 原生摘要/选择/数值续算专项 15 项通过，未报告未定义行为；测试完成后恢复
  相同源文件的 release 构建。

真实历史快照仅从既有只读 `snapshots_fast_E3/{Middle,Late}.pt` 读取；数据源仅正常
TRAIN/VAL。完整候选审计分别运行冻结与原生代码，对每个候选重新核对 hashlib 摘要，
流式比较含 event ID、64 位候选 ID、digest 的有序证据，再比较完整输出、observer、
pending/commit 目录和活动索引、RNG，校验原历史快照未被修改。审计不计入性能轮次。
新工作树没有初始化标签子模块；验证入口只替换未使用的标签路径配置检查。
后续入口另有文件审计钩子拒绝访问 Ground_Truth 和 TEST 路径。

## 性能证据

最终实测数据和 SHA 见同目录的证据 JSON；完整本地运行产物保存在此工作树
`artifacts/`，不写正式输出目录。

### 完整候选准备（CPU，三轮交错，无 profiler）

每轮从相同真实快照恢复，从对应 TRAIN batch 起点连续取两批，K=4。包括
prepare 的全部事务复制、过滤、排名、Top-K、mask/reason/特征构造；提交不在 prepare
计时内。计时期间进程 CPU 秒与墙钟之比接近 1，未观察到明显的同核抢占。

| 阶段 | 起始 TRAIN batch | 两批事件数 | 全部排名次数 | 冻结 prepare 均值 | 原生 prepare 均值 | 加速比 | 单轮比值范围 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Middle | 4038 | 800 | 9,727,917 | 12.043 s | 5.239 s | **2.299×** | 2.276–2.315× |
| Late | 7225 | 1013 | 14,886,483 | 18.377 s | 8.059 s | **2.280×** | 2.251–2.298× |

候选枚举数与旧 profile 完全一致。新旧有序枚举摘要（event ID + signed int64 ID +
BLAKE2b digest）相同，Middle 为 `043fe115967b4b3db41afc7f6415dbbfb235f3627a7a1aa8367b65c57beb206e`；
Late 摘要见 [candidate_cpu.json](evidence/e3b_sampler/candidate_cpu.json)。候选输出、
observer、pending/commit 目录/索引、RNG 均 PASS，最大绝对/相对误差均为 0。

Middle 进程高水位约 2612 MiB，Late 约 3444 MiB（包含参考/被测目录和只读快照）。
单个原生库 release SHA256：
`00a3fce105778b3add47432c107d88536a11e7f34393bf20cd79d9c067d2443d`。
完整数值、CPU 秒、RSS、每批时延与构建参数保存在证据 JSON。数据采集时尚未生成
实现提交，已逐文件验证采集的 SHA256 与实现提交的源码内容完全一致。

### 完整 Batch 吞吐

CPU 和 GPU 均为完整两批，包含加载、设备传输、候选准备、正负例前向、反向、Adam。
每阶段三轮旧/新交错；GPU 每轮先独立热身一批，再恢复参数/Adam/RNG/历史/目录，
从相同快照起点计时。GPU 普通吞吐仅批外同步，不启用 trace、profiler 或逐模块同步。
模型参数固定 seed 0 初始化、Adam 从同一初始状态开始；真实已训练 Adam 的连续性由
后面的 Epoch checkpoint 探针独立证明。

| 设备/阶段 | 冻结两批均值 | 新版两批均值 | 完整 Batch 加速比 | 冻结→新版事件/s |
|---|---:|---:|---:|---:|
| CPU Middle | 12.933 s | 7.214 s | **1.793×** | 61.86→110.90 |
| CPU Late | 25.193 s | 20.735 s | **1.215×** | 40.21→48.85 |
| GPU 1 Middle | 12.337 s | 6.808 s | **1.812×** | 64.85→117.51 |
| GPU 1 Late | 20.245 s | 13.328 s | **1.519×** | 50.04→76.01 |

均值加速比统一使用旧总耗时/新总耗时。GPU Middle 单轮 1.767–1.841×；Late 为
1.855/1.165/1.852×，全部保留。Late 两批完整耗时旧版为 19.062/22.605/19.068 s，
新版为 10.276/19.411/10.297 s；两组中位数比 1.852×，不能用它替代三轮均值 1.519×。
CPU Late 也出现大波动（新版 12.539/37.316/12.349 s），没有删去慢轮。

GPU 路径中，完整 prepare 均值 Middle **11.342→5.759 s（1.970×）**，
Late **17.325→8.646 s（2.004×）**。它与前述纯 CPU prepare 是不同口径，包含 GPU 输入
回到 CPU 的操作；均使用相同设备上的旧/新实现配对，没有跨设备相除。

Late 波动主要位于 prepare 之外：旧版该部分 1.685/5.421/1.653 s，新版
1.737/10.552/1.757 s；对应 prepare 新版仅 8.539/8.859/8.540 s。异常轮前向变慢，
反向仍约 0.2 s/批，未观测到 major page fault。尚未确认抖动原因；不能把它归因于
BLAKE2b，也不能仅凭最快轮宣称稳定端到端 2×。本次不重复改写冻结编码器来追数字。

原始与逐轮数据：[GPU 吞吐](evidence/e3b_sampler/gpu_throughput.json)、
[CPU Batch](evidence/e3b_sampler/cpu_batches.json)。CPU/GPU 片段不是完整 Epoch ETA，
不据此直接承诺正式剩余时间可节省多少。


### GPU 严格数值与真实 checkpoint 连续性

GPU 1 空闲后，在同一块 4090 上分别运行冻结与新 sampler。Early/Middle/Late 各连续
2 批，候选、邻居、图记录、loss/type/RCD、梯度、参数、Adam、Python/NumPy/CPU/CUDA
RNG、逐步 HistoryStore/目录全状态摘要、正常 VAL 输出全部一致；各阶段两步均有
非零 RCD 梯度。没有放宽零容差。

随后保护原始真实 Epoch-2 checkpoint：
`3efe184a3ed05b621acde508c6a481d958c4fbefd54d0633fd044d15ddad69a6`。
源文件复制前后 SHA 不变，副本只读。旧代码 `2195f9e` 与新代码 `43a79e2` 从该同一副本
加载完整参数/Adam/RNG，保持配置合同
`aec374f7b1733c93f613533aa919f8c34f1b254af23dea857847a9fce43394c6`，
按真实 Epoch 2→3 边界 reset，不预先 replay；连续 16 批、8192 真实 TRAIN 事件。
比较 **3759 个张量**，最大绝对与相对误差均 **0**。候选/邻居/图、loss、全量梯度
（包括 None）、参数、Adam、RNG、HistoryStore/目录摘要全部 PASS。

额外逐事件审计 24,470 个有效负例的 ID/顺序、mask、reason、关系、距离与合同摘要；
距离 0/1/2/3/4/5/6 分别为 13304/7774/1528/1616/101/118/29，新旧完全相同。
冷启动 1981 个、无可见候选 31 个、历史不足 88 个、ok 6092 个，K 仍为 4，未减少候选。

证据：[GPU trace 比较](evidence/e3b_sampler/gpu_trace_comparison.json)、
[真实续算比较](evidence/e3b_sampler/real_resume_comparison.json)、
[源 checkpoint 与合同/代码收据](evidence/e3b_sampler/real_resume_receipts.json)。

首次 GPU trace 的模型计算、checkpoint 自检和六个 trace 均已完成，但计时后处理误把
额外 VAL 调用算入次数，末尾断言失败。修复了计时挂载与 VAL 范围；独立严格比较已有
完整 trace 得到 PASS，随后三轮吞吐使用最终计时代码并成功退出。未修改模型来适配验证。

## 资源、适用范围与风险

所有测试 CPU affinity 固定为 31，nice=10，OpenMP/OpenBLAS/Torch 单线程。验证进程
使用既有 `/tmp/p5_21_cpu_validation.lock` 序列化真实快照任务。小型单元测试如与
审计重叠，也共用同一个 CPU 核。未读取 TEST 标签。CPU 阶段 CUDA 不可见且没有
GPU 显存分配；后续 GPU 阶段仅显式映射空闲 GPU 1，同时持有 CPU 验证锁和
`/tmp/p5_19_gpu_1.lock`，每次执行前检查 GPU 无外部进程。CPU 与 GPU 数字分别报告。

扩展持有 GIL，同步访问借用的目录引用；没有原生工作线程。持续历史索引内存不增加；
每次选择额外记录量为 O(K)，完整候选全集仍逐个精确计算。单独候选审计峰值如上；完整 CPU Batch 验证进程高水位
约 5783 MiB，GPU 吞吐进程 host RSS 高水位约 7594 MiB。环境为 PyTorch
2.4.1+cu124、4090（驱动和 GPU UUID 记录于证据 JSON）。该进程 PyTorch CUDA
累计高水位 allocated 1016 MiB、reserved 1554 MiB；不是每个 sampler 独立峰值，
不以相减方式推断净显存增量。原生扩展自身不调用 CUDA 分配。验证结束后 GPU 1
计算进程全部退出，GPU 0 的 PID 2531969 继续运行。

RSS 数值包含快照、Python 目录、参考实现和验证状态；同进程 high-water mark 不能证明原生独立峰值内存下降。

E5-B 如将来显式启用同一后端，也会使用同一路径，但本次没有为它完成真实 E5 快照/
GPU 专项证明，不建议一并切换。A 模型未启用 RCD，不调用候选准备；模型和编码器
未改变。其他 Python 用户保持默认后端。新增代码和二进制必须纳入跨版本来源合同，
不能仅依赖旧的 `src/mstc/*.py` 文件列表来识别原生实现。

## 如需切换：严格续训流程

1. 现有进程继续运行。待真实完整 Epoch 的 TRAIN、VAL、checkpoint 和 training_manifest
   收据全部落盘后，在隔离验证目录保护该完整 checkpoint 及合同/收据，记录源路径、
   Epoch、SHA256，并验证复制前后源 SHA 不变。不引用正在写的文件，不覆盖原件。
2. 记录旧生产源码 `d8d3553`、冻结收口 `2195f9e`、本次代码提交、新后端环境变量、
   C++ 源与 `.so`/构建说明 SHA，以及 dataset/source、配置 hash、batch 边界与顺序、
   optimizer、seed、RNG、训练预算合同。除已验证的代码变化外，合同必须相同。
3. 等 GPU 空闲，使用同一块物理 GPU、相同确定性环境，分别从**同一受保护 checkpoint**
   在旧、新源码启动有界 probe；本次提供的探针会检查 GPU busy 并持有验证/正式启动器
   锁。不能为探针终止当前进程。每个 probe 校验 checkpoint 中参数/Adam/RNG 原样加载，
   然后按正式 `train_model` 语义 reset history/catalogue，从下一 Epoch 的 TRAIN 第 0 批开始。
   不在 TRAIN 前 replay，不做跳过前缀或中途恢复。
4. 用 `--compare` 对 trace 中候选、邻居、图记录、loss、全量梯度、参数、Adam、RNG、
   HistoryStore/目录摘要进行零容差比较。Early/Middle/Late 的真实 GPU 匹配 trace 与三轮
   交错吞吐也必须通过，不能拿 CPU 或 hash 微基准替代。
5. 若外层恢复合同要求代码 SHA 相同，先在**新迁移目录**生成有来源和证据 SHA 的兼容
   合同与 manifest，链接到受保护 checkpoint；不修改原 checkpoint 内参数、Adam、RNG、
   Epoch、配置 hash，不宽松跳过 loader 检查。不改写正式来源目录或原收据。
6. 本轮结论是**不强行切换当前 Seed 0**：端到端未达 2–3×，Late 存在未解释抖动，
   且现有循环没有本任务可用的受控 Epoch 边界退出机制，禁止直接终止当前 PID。
   已验证的 Epoch 2→3 连续性是后续迁移基础，不能代替未来真实交接点的最新 checkpoint
   保护与再次核对。没有生成可自动启动正式训练的迁移目录。若后续具备合法交接条件，
   再估算收益：`净节省 = 剩余批次数 × (旧真实平均批耗时 - 新真实平均批耗时)
   - 验证耗时 - 迁移耗时 - 交接成本`。包括剩余 TRAIN、必要 replay/VAL 和初始化，
   不把两批片段直接外推整个 Epoch。如净收益不足或无法安全在边界交接，继续当前 Seed 0。
   本任务不发送停止信号、不自动启动正式训练；没有通过全部门槛则不恢复旧正式 checkpoint。

真实续算的复现命令模板（本次使用 GPU **1**、受保护的 Epoch **2** 文件与新输出目录执行；`$PROTECTED` 必须指向受保护的完整文件）：

```bash
export CUDA_VISIBLE_DEVICES=0 GPU_EXECUTION_AUTHORIZATION=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
MSTC_RCD_SAMPLER_BACKEND=python "$PY" scripts/verify_e3b_sampler_resume.py \
  --repo /home/yby/mstc/code/orthrus-ab-fast --checkpoint "$PROTECTED" \
  --expected-epoch "$EPOCH" --physical-gpu-id 0 --batches 16 --output artifacts/resume_old
MSTC_RCD_SAMPLER_BACKEND=native "$PY" scripts/verify_e3b_sampler_resume.py \
  --repo /home/yby/mstc/code/orthrus-e3b-sampler-fast --checkpoint "$PROTECTED" \
  --expected-epoch "$EPOCH" --physical-gpu-id 0 --batches 16 --output artifacts/resume_new
CUDA_VISIBLE_DEVICES='' "$PY" scripts/verify_e3b_sampler_resume.py \
  --compare artifacts/resume_old/trace.pt artifacts/resume_new/trace.pt --output artifacts/resume_compare
```

GPU 真实片段匹配与吞吐复用同一入口；分进程复现时可先各跑 `--trace` 并用原有
`compare_ab_fast_traces.py` 比较，再在无 trace/profiler 情况下三轮交错计时。
`probe_e3b_sampler_batches.py` 的 GPU guard 和正式启动器锁会拒绝繁忙设备。

```bash
SNAPS=/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517/snapshots_fast_E3
MSTC_RCD_SAMPLER_BACKEND=python "$PY" scripts/probe_e3b_sampler_batches.py \
  --repo /home/yby/mstc/code/orthrus-ab-fast --dataset THEIA_E3 --snapshots "$SNAPS" \
  --device cuda --physical-gpu-id 0 --models B --stages Early Middle Late \
  --batches 2 --warmup 1 --repeats 1 --trace --output artifacts/gpu_old_trace
MSTC_RCD_SAMPLER_BACKEND=native "$PY" scripts/probe_e3b_sampler_batches.py \
  --repo /home/yby/mstc/code/orthrus-e3b-sampler-fast --dataset THEIA_E3 --snapshots "$SNAPS" \
  --device cuda --physical-gpu-id 0 --models B --stages Early Middle Late \
  --batches 2 --warmup 1 --repeats 1 --trace --output artifacts/gpu_new_trace
CUDA_VISIBLE_DEVICES='' "$PY" scripts/compare_ab_fast_traces.py \
  artifacts/gpu_old_trace artifacts/gpu_new_trace --output artifacts/gpu_comparison.json
```

以上是等价复现模板，本次实际使用单进程 `--compare-reference --reference-commit 2195f9e`
交错旧、新 sampler，以避免重复扫描节点全集。模型、编码器、factory、checkpoint 源码
逐字节与冻结版本一致，唯一数学路径变更是 sampler。实际命令参数与输出见证据 JSON。
真实续算 probe 单独运行后仅产生 `PROBE_COMPLETE_REQUIRES_COMPARISON`，本次已完成
独立比较并得到 PASS；没有自动迁移或自动续训功能。

验证入口使用的未用标签路径补丁仅用于隔离验证，不是正式部署配置。后续正式环境必须
通过既有目录存在性检查，并把原生源码、二进制 SHA 和后端环境变量纳入迁移来源收据；
不得把未初始化的标签子模块问题通过读取 TEST 标签解决。
