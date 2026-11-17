# E5 全量运行耗时审计（V2）

基线：`e998634f32d910e29965e3b75ab9be945600d41e`。原正式结果仅只读访问，未覆盖。

证据目录：`/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1`。
机器复核：`scripts/audit_e5_runtime_v2.py` → `/mnt/datadisk/yby/mstc/artifacts/test_performance_v2_20261117/runtime_audit.json`。
以下时间全部为北京时间，阶段差值使用日志内带 UTC offset 的时间计算。

## 核心结论

“4 小时 26 分”是 worker 的时间；包括 wrapper 最终 SHA256、审计和状态持久化的真实耗时为 **16160.397 秒，约 4 小时 29 分 20 秒**。原 `launcher/runtime.json` 明确标记 `TARGET_NOT_MET`。完成时间不能只取 status 的 `updated_at`，因为 wrapper 写 COMPLETED 时沿用了 worker 时间戳。

| 区间 | 秒 | 解释 |
|---|---:|---|
| 13:13:44.947 → 13:13:59.989 | 15.043 | 环境、冻结代码/输入元数据等检查及节点准备 |
| 13:13:59.989 → 13:14:15.045 | 15.056 | 校准器加载、模型准备和 checkpoint 加载等；旧日志无法再拆分 |
| 13:14:15.047 → 13:18:02.347 | 227.300 | 完整 TRAIN+VAL replay、类别 tracker replay、静态历史准备等 |
| 13:18:02.347 → 17:05:26.013 | 13643.666 | 全 TEST 模型评分、分数收集、关系校准、诊断/Top-5 及同步事件 CSV 导出 |
| 17:05:26.013 → 17:06:32.411 | 66.397 | 节点输出、节点指标和诊断摘要等 |
| 17:06:32.411 → 17:39:44.787 | 1992.376 | 独立事件 CSV 重读、proxy 输出、Top-5 重算、正式指标复核和完整输入 SHA256 等 |
| worker 状态时间线之外的启动/退出及 wrapper 审计 | 约 200.557 | wrapper 冻结工件/代码复核、输出 SHA256、fsync 和最终状态持久化；包含进程收尾等 |

200.557 秒为 `16160.39719354 - 15959.840536` 的剩余量，含 Popen 到首条 worker 状态的启动、worker 退出收尾以及 wrapper 审计，不能全部归到哈希。旧 wrapper 的秒级计时比 worker 状态时间线更完整。各子阶段缺失时间戳的区间不再强拆成假精确数值。

## 最后不足 8% 的实际分解

16:37:07.332：batch 26400，事件 13,478,693。17:05:26.013：全部 14,605,144 条事件和 batch 28609 已完成。

- 剩余 1,126,451 条事件（7.71%）以及它们的同步校准/CSV：**1698.682 秒（28 分 18.682 秒）**。
- 评分完成到 worker 完成：**2058.774 秒（34 分 18.774 秒）**。
- 合计 3757.455 秒（62 分 37.455 秒），另有 wrapper 约 200.557 秒。

`finished_scoring_at` 原先在 `run_test()` 的最后、`verify_inputs(full_hash=True)` 之后才赋值，实际表示 worker 评估收尾时间。真实评分结束标记应取 `instrument.score()` 在完整耗尽迭代器并复核参数后写入的 `TEST_SCORING_DONE`。该迭代器在逐 chunk 返回后，由调用者完成校准和 CSV 写入，所以这个阶段包含上述 CPU 工作。

## 六窗口为什么失真

六窗口只含 317,963 条事件（全量 2.18%），其中所谓后段为窗口 113–115，并非真实尾段；最大窗口 67（388,358 条事件）一个窗口就比六窗口事件总数更多。旧短测已经有正确 prefix replay，问题不是“从空历史开始”，而是缺乏足够的窗口规模、持续诊断/节点状态以及正式独立审计的成本。旧短测的聚合器/diagnostics 从选中窗口才开始积累，和全量后段的对象规模不同。

正式评分/同步导出的总体吞吐仅 **1070.472 events/s**，而短测热态 2855.609 events/s；另外完整后处理和 wrapper 还需约 2259 秒，不能沿用旧估算中假设的 900 秒。

| 正式阶段（按 batch 位置） | 事件数 | wall 秒 | events/s | 每 batch 平均秒 |
|---|---:|---:|---:|---:|
| 0–9000 | 4596234 | 3017.402 | 1523.242 | 0.335267 |
| 9000–19000 | 5103280 | 4020.584 | 1269.288 | 0.402058 |
| 19000–28000 | 4595243 | 6288.009 | 730.795 | 0.698668 |

后段平均 batch 时间约为早段 2.08 倍，存在明确的进度相关下降；并非严格单调，不能仅据此证明历史查询复杂度变坏。最差千 batch 区间为 26000–27000：944.589 秒，539.514 events/s。旧日志只能给千/百 batch 区间平均值，不能提供单 batch P50/P95/P99。

## 代码与 I/O 审计

1. `HistoryStore` 预分配，candidate_capacity=64；不是每个节点无限积累全部邻居。native 活动桶查询仍需枚举本层 eligible 节点并计算事件相关 Blake2b 排序，桶成员随历史变化，复杂度不能视为常数。
2. 原事件输出逐事件 `DictWriter.writerow`，未显式逐行 flush；Python 默认缓冲较小。不能把每行 flush 当成已证实原因。
3. 主评分中 diagnostics 与正式 Top-5 重复维护 type 节点堆；最终审计又独立重读 event CSV 和重算 Top-5。这一独立复核有正确性价值，V2 保留。
4. 原最终审计用 `csv.DictReader` 为 1460 万行创建字典，并持有 truth/prediction/scores 三个 Python 列表；指标函数再将输入转 list/ndarray。V2 有明确的对象和内存压缩空间。
5. `verify_inputs(full_hash=True)` 读取 TRAIN/VAL/TEST 全量文件约 **34,424,980,016 字节**；wrapper 还需对事件 CSV 约 4.33 GB、proxy CSV 约 416.8 MB、冻结校准器等做 SHA256。完整输入只在最终核验读一次，不删除该核验。
6. 原冻结校准器含全部正常 VAL reference、LOO 事件对象和分组索引，正式 TEST 持有这些对象但并不需要逐条 LOO 身份；V2 可仅保留相同的已拟合分布与 reference count。
7. 原 `PairedWindowSource` 持有约 34,454,324,058 字节的 parsed static history，评分结束后直至最终输入审计仍然存活；V2 在评分/输出完成后释放，避免占用后处理和文件缓存预算。
8. 正式环境虽设置了 `MSTC_CANDIDATE_CACHE_DIR`，但该挂接仅位于 `train_model()`，TEST 的 `build/evaluate_profile` 路径不挂接；原产物也没有 `runtime_candidate_cache` 目录。因此没有证据支持将评分退化归因于该持久缓存的4 GiB容量失效。
9. 当前数据盘 `/dev/sda` 是机械盘（ROTA=1），挂载类型 `fuseblk`。此次冷缓存准备中观察到 worker `D` 状态、`folio_wait_bit_common`；仅作为本轮实测，不倒推旧运行当时发生同样现象。

## 旧证据不能回答的部分

没有历史 RSS、CPU/GPU 利用率、swap、GC callback、逐窗口和每项最终审计时间。无法据旧日志确定：是否换页、GC 占比、CUDA 同步占比、CSV 阻塞占比以及每个哈希步骤的秒数。CSV/proxy/metrics 的 mtime 只能辅助确认顺序，不能替代阶段计时。

事件 CSV 的 mtime 在约 17:05:26，proxy 在约 17:17:25，节点/事件指标在约 17:17；这与评分及后处理时间线相容，但不据此给缺失阶段编造精确耗时。

## 本轮代表负载的实际定位（不回填旧运行的未知阶段）

新增原版有界实测在完整正确历史和增长的聚合状态上评分 504699 条事件，合计 526.320 秒。候选 prepare/query 356.686 秒（67.77%），encoder 其他 CPU/CUDA launch 76.751 秒，feature assembly 46.085 秒；HistoryStore.query 仅2.334秒（0.44%），关系校准3.752秒（0.71%），CSV 写入16.033秒（3.05%）。嵌套作用域为 exclusive wall，避免重复相加。

候选查询在窗口0/67/154各占59.421/193.809/103.456秒；HistoryStore.query各占0.472/1.125/0.737秒。当前没有邻居查询随历史长度失控的证据。早、中、晚吞吐并不单调，候选池/有效负例分布和窗口几何必须纳入分析。

此轮 worker 自身 VmSwap 峰值0；不能把同时观察到的系统 swap I/O 归到该进程。GC 各代合计约50.97秒（包括初始化和前缀准备），测量批次包围区间记录约15.66秒；它不是本轮67.77%主热点的替代解释。旧进程是否换页/GC退化仍然未知。

## 环境记录的来源

`environment.json` 是从旧 preflight 复制的冻结记录，其中 Git 为 `44cea4c`、sampler threads 为8，不能当成本次 worker 的真实启动环境。`startup_identity.json` 与 `launcher/environment.json` 确认实际 worker 是 `e998634`、sampler threads=16、fixed-team=1、physical GPU 1、float32 matmul highest、TF32 matmul=false。本文按后两者及启动命令判断实际路径。

## 冻结身份

checkpoint：`c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8`。

校准器：`7f0447ae117acc620cbf5f487ba587f6bd347a569b0486d1c0437a392dee6595`。附件给出的字符串少了 `ba587`；本轮始终使用冻结 JSON 与原文件的完整 64 位 SHA256，不重新拟合。

节点阈值保持 `7.4787770767369395`。模型、精度、512 微批、TRAIN+VAL replay、Top-5 mean、VAL LOO、阈值和标签使用边界保持冻结。

## 交付闭环

最终实现分支：`perf/e5-test-v2-20261117`；运行实现提交：`2e3c989`（此前 SIMD 实现提交 `ce08c6e`）；最终报告提交由同目录其余交付和本轮 `delivery_git.json` 给出。

最终回归195项通过，2条既有依赖warning，真实退出码0。新版本实际评分823186条、全量已保存14605144条校准及完整节点/proxy/diagnostics一致性验证、522个输入SHA256核验全部通过。完整正式TEST没有自动启动；最终所有本轮长作业已结束，不留持续监控。
