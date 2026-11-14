# MSTC-RCD A/B 高性能改造：验证、恢复与最终收口

验证日期：2026-11-14（Asia/Shanghai）。最终生产源码提交：`d8d3553712474d55ba30983db29d91a83ae1494e`。
工作树：`/home/yby/mstc/code/orthrus-ab-fast`；分支：`perf/mstc-rcd-ab-fast-v1`。
冻结生产基线：`346118bdbf13d5fb80e44703802be1f91d2ce1ff`；旧 E5-A 正式产物来源：P5-20 `ff1181a`。
证据根目录：`/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114`；本轮补验证据：`/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1`。
原草稿已保存为补验证据下的 `draft_before_codex.md`。本文中的结论以原始文件复核结果为准。

## 1. 最终决定

- **采用当前版本，结束本轮性能工程。** 正式单进程 CUDA 一阶训练路径的严格等价为 **PASS**：修复后重新执行 E3/E5 × A/B × Early/Middle/Late，12/12 与冻结基线原始 trace 零误差。
- **E5-A 可以复用旧 Epoch 3 checkpoint。** 真实 Epoch 边界必须先 reset 历史；连续参考、同版本保存恢复、新版本保存恢复的后续 16 批逐项一致。已生成带双来源 SHA 的专用迁移目录，未删除或绕过正式合同检查。
- E3-A 直接复用已完成六轮、最佳 Epoch 6 的旧资产；E5-A 后续只训练 Epoch 4–6；E3-B、E5-B 独立初始化，各训练六轮；C/D 复用 B 的 checkpoint。
- E3-B Middle/Late 的三轮片段收益仍只有约 1.71×/1.62×。候选采样的原生摘要优化适合作为独立后续工作，**不再阻止本轮收口**。
- 本轮没有启动正式 Epoch 4–6 或新的六轮实验，没有读取 TEST 标签，没有覆盖任何旧 checkpoint，没有 push。

以上是受测试环境、正式执行路径和有限片段约束的工程验收，不是整个未来训练轨迹或任意硬件的形式证明。

## 2. 接管任务与原始证据核查

接管时实际核查了 `/proc` cmdline、用户、父 PID、启动时间、stdout/stderr 日志及 GPU 计算进程：
历史 PID 2352559 是 yby 的交互 shell；2352563 是 16:09:53 启动的原 wrapper；当时真实 Python 子进程为 2361940，16:13:18 启动，正在执行 fast 完整 replay 恢复探针，使用物理 GPU0。
没有停止、重复启动或覆盖该链。最终观察到原日志 `DONE`，且六项预期 JSON 全部存在，字段和数值已核验。

**原 wrapper 的真实退出码无法追溯**：它没有落盘退出回执，而且 `set -u` 并不会在子命令失败时自动终止。不能用 `DONE` 冒充退出码 0。
本轮通过独立检查六项产物和数值比较确认其结果；新增后台链均保存 PID、日志、逐项真实退出码及总退出码。
一次新增 launcher 未脱离执行器进程组而未启动，保留 `launch0.*`，确认进程不存在后改为独立 session；没有重复 GPU 任务。

`historical_audit.json` 重新读取了 24 个原始 trace 文件（基线/fast 各 12），并检查 12 个三轮性能进程的原始 report、JSON 退出码、数据身份、配置、每批延迟和 GPU CSV。
原始 trace 的两步更新、事件/历史/候选离散摘要、全部张量和 normal VAL 探针确实一致。

核查同时修正了三项原草稿的过度表述：

1. 原 harness 的 `base_commit=ff1181a` 表示快照/P5-20 来源，不能据此说性能基线就是 P5-20。已逐文件用 `git show 346118b` 核对三个生产核心源码 SHA，实际性能基线为冻结 P5-21。
2. 原始数值 trace 只有两次更新和 checkpoint 状态 roundtrip，**没有恢复后的下一步更新**。真实后续更新由本轮 Epoch 边界 16 批补验单独证明；没有把旧字段扩张解释为该项已验证。
3. 原 report 没有保存 `exact_row_linear.py` 的 SHA，历史 E5 VAL 差异又曾混用 harness。此次使用统一冻结 harness 重跑 final trace，并用 Epoch receipt 的完整 mstc 源码 SHA 和 `source_manifest.json` 绑定最终代码。

## 3. 生产实现、反向审查与最小修复

保留交接中的优化：逐行 cuBLAS 数学操作、历史节点最后写入、每次编码共享投影、多尺度反向逐行累加、减少 CopySlices，以及记录 CPU Tensor 复用。没有改采样集合、digest、K、历史长度、GNN 调用顺序或 RNG 消耗协议；P5-21 增量候选索引原样保留。

`FusedSheetProjection.backward` **直接写入 leaf 的 `.grad`**。它依照冻结图的顺序累加：scale 2→1→0、每 scale 行号降序、当前投影最后；同一损失中 positive/candidate 编码按引擎顺序共享累加。这是正式零容差成立的关键，也是其适用边界。

新增差分测试确实发现了原实现在 CPU 随机输入、跨 Batch 保留旧梯度和重复 backward 时的非零差异，不能把原先 12 个短片段推导为通用 Autograd 安全。
最小修复为 `sheet_projection` 分派：

- CUDA、固定输入、leaf 参数且 forward 前梯度为 None，走既有高性能路径；正式入口每批 `optimizer.zero_grad(set_to_none=True)`，计算顺序保持不变。
- CPU、已有梯度（含 `set_to_none=False`）或需要输入/历史特征梯度时，走原生逐行 Linear/Autograd，保留引擎累积语义。常见的逐 microbatch forward/backward 梯度累积已逐位测试。
- CUDA eval/no_grad 即使残留上一批梯度仍可用高性能 forward，且不改梯度缓冲。
- 同一个 fused 图第二次 backward、以及高阶反向明确报错，避免继续悄悄写错 fused 参数梯度。该拒绝不等于整个上游图具有异常事务回滚能力。

已覆盖两次共享编码、三尺度（含空尺度）、三个 Batch、两种 zero_grad、梯度累积、Adam、有限梯度、eval 保留梯度、可训练历史特征回退、重复 backward 拒绝、嵌套作用域与注入 Linear 异常后的全局恢复。
`_plain_blas_scope` 在 finally 中恢复环境变量、确定性开关和 warn_only；作用域内仍使用当前 PyTorch CUDA stream，未加入新的常态同步。

**支持范围**：本轮只验收单进程、单 stream、float32、一阶 `loss.backward()` 的既定训练器。直接写 leaf grad 不具备通用 hook/`autograd.grad`/DDP/AMP 合同；多个图先构建再分开 backward 的累积方式也未验收。不要将 fused 类作为通用 `nn.Linear` 替代品。
全局环境/确定性开关的临时修改没有线程隔离保证；没有声称支持并发编码、多 stream 或异常后保留部分计算图继续训练。
`ExactRowLinear` 和早期消融模式是保留的实验候选，不是正式 encoder 的切换合同；最终生产入口是 `sheet_projection`。

## 4. 严格数值等价

本轮 final trace 使用冻结 `346118b` 版本的 `benchmark_p5_21_long_history.py`，通过 `--repo` 切换生产源码；基线原始 trace 在 GPU0，补验在同机另一张 RTX 4090（GPU1）。PyTorch 均为 2.4.1+cu124，单 CPU 计算线程，正式确定性设置。

| 数据 | A Early/Middle/Late | B Early/Middle/Late |
|---|---|---|
| E3 | 0 / 0 / 0 | 0 / 0 / 0 |
| E5 | 0 / 0 / 0 | 0 / 0 / 0 |

每 case 两步均比较 loss、所有存在/缺失梯度、参数、Adam、Python/NumPy/Torch CPU/CUDA RNG、checkpoint roundtrip 与 normal VAL 探针；浮点最大绝对/相对误差均为 0。
事件 hash、邻居、多尺度有序记录、图输入输出、历史及 B 的候选 ID/mask/reason 完全一致。扫描提前准备造成的取证标签交错按原 harness 约定分标签保序比较，未放宽同类记录顺序或数值合同。
原始证据：`final_trace_E3/`、`final_trace_E5/`；独立复核：`final_audit.json`、`final_audit.exit_code=0`。

## 5. GPU 无剖析性能

三轮可信历史对照：物理 GPU0 RTX 4090（UUID cb940093…），同一真实快照、初始化、配置和数据窗口边界。
每 case 每轮独立热身 1 批，恢复模型/Adam/RNG/历史/候选目录，再测 6 批，共 18 个延迟样本；轮次顺序 baseline→fast、fast→baseline、baseline→fast。
不开 trace/cProfile，仅批边界同步；吞吐含加载、H2D、采样、forward、backward、Adam 和历史更新。不是完整 Epoch 或完整训练加速。
CPU 阶段拆分是异步 CUDA 口径，不能误作各算子的纯 GPU 执行时间。

| 数据/模型 | 阶段 | baseline ev/s | fast ev/s | 加速 | p50 base→fast (s) | p95 base→fast (s) |
|---|---|---:|---:|---:|---:|---:|
| E3-A | Early | 2332.1 | 19146.1 | 8.21× | 0.204→0.027 | 0.473→0.035 |
| E3-A | Middle | 1725.7 | 9813.1 | 5.69× | 0.216→0.039 | 0.580→0.111 |
| E3-A | Late | 1179.9 | 4903.7 | 4.16× | 0.476→0.099 | 0.587→0.185 |
| E3-B | Early | 467.6 | 3226.5 | 6.90× | 1.042→0.158 | 1.958→0.231 |
| E3-B | Middle | 123.2 | 210.4 | 1.71× | 3.736→2.520 | 5.168→4.073 |
| E3-B | Late | 87.3 | 141.0 | 1.62× | 6.145→3.701 | 8.195→5.983 |
| E5-A | Early | 1461.7 | 19891.5 | 13.61× | 0.333→0.025 | 0.411→0.031 |
| E5-A | Middle | 579.3 | 12157.0 | 20.98× | 0.869→0.038 | 1.423→0.056 |
| E5-A | Late | 1093.2 | 14383.1 | 13.16× | 0.368→0.032 | 0.755→0.035 |
| E5-B | Early | 338.3 | 2954.2 | 8.73× | 1.487→0.176 | 1.988→0.224 |
| E5-B | Middle | 116.6 | 1323.3 | 11.35× | 4.689→0.343 | 5.156→0.452 |
| E5-B | Late | 294.9 | 1711.9 | 5.80× | 1.444→0.268 | 2.750→0.382 |

修复后另在空闲物理 GPU1（UUID 78802eaf…）完成一轮完全相同的无剖析匹配补测（每 case 六批），没有与三轮历史样本混算：

| 数据/模型 | Early | Middle | Late |
|---|---:|---:|---:|
| E3-A | 7.68× | 5.48× | 4.44× |
| E3-B | 6.70× | 1.70× | 1.60× |
| E5-A | 12.73× | 18.89× | 13.06× |
| E5-B | 8.36× | 11.01× | 5.65× |

补测只用于确认安全分派后收益仍存在；一轮六样本不能替代原三轮统计。两组原始输入身份和初始状态已核对，均非 profiler/trace 延迟。硬件 UUID 不是完全相同，单轮差异也不作硬件无关保证。


快照输入目录为 `/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517/snapshots_fast_E3` 与 `snapshots_fast_E5`；每个阶段使用同名 `.pt`。原始性能报告中的起始 TRAIN batch index（从 0 开始）与每轮实测事件数如下，Middle/Late 包含窗口尾部的不足 512 批，吞吐按实际事件计数：

| 数据/阶段 | 起始 batch | 每轮六批事件 |
|---|---:|---:|
| E3/Early | 32 | 3072 |
| E3/Middle | 4038 | 2848 |
| E3/Late | 7225 | 3061 |
| E5/Early | 32 | 3072 |
| E5/Middle | 12077 | 2756 |
| E5/Late | 21880 | 2587 |

### 内存与初始化

原汇总把当前 RSS 写成 peak RSS，已修正为读取 `ru_maxrss`，同时保留当前 RSS。GPU allocated/reserved 和 CPU peak 都是进程累计高水位，后面的 case 可能继承先前 case 峰值，应看作对应位置的上界。

| 数据/模型/阶段 | CPU peak MiB base→fast | CPU current MiB base→fast | GPU allocated MiB base→fast | GPU reserved MiB base→fast |
|---|---:|---:|---:|---:|
| E3-A/Early | 2772→2768 | 2131→2107 | 253→253 | 300→300 |
| E3-A/Middle | 3431→3428 | 2389→2387 | 289→289 | 396→396 |
| E3-A/Late | 3917→3913 | 2492→2534 | 289→289 | 396→396 |
| E3-B/Early | 3917→3913 | 3193→3234 | 645→646 | 930→930 |
| E3-B/Middle | 4721→4732 | 4097→4108 | 860→863 | 1200→1208 |
| E3-B/Late | 5593→5538 | 4963→4909 | 1008→1010 | 1550→1552 |
| E5-A/Early | 4268→4258 | 2885→2869 | 242→242 | 372→372 |
| E5-A/Middle | 5192→5186 | 3264→3268 | 396→396 | 480→482 |
| E5-A/Late | 5821→5823 | 3421→3425 | 396→396 | 480→482 |
| E5-B/Early | 6186→6187 | 4782→4783 | 709→708 | 948→946 |
| E5-B/Middle | 7453→7404 | 6047→5987 | 1051→1051 | 1712→1712 |
| E5-B/Late | 8547→8512 | 7054→7020 | 1051→1051 | 1712→1712 |

B 的额外候选索引与冻结 P5-21 相同，E3 Early/Middle/Late 约 1.7/99.8/179.0 MiB，E5 约 1.0/170.9/290.5 MiB；不属于本轮新增索引。快照目录索引恢复最大约 1.23 s，不在每批路径。

旧 E5-A checkpoint 的专项初始化/恢复测量（GPU0，三次 load，包含模型、Adam、配置校验和 RNG 恢复；不含数据源发现/节点扫描，不做训练更新）：

| 实现 | build s | 三次 load s | epoch reset s |
|---|---:|---|---:|
| base | 0.5615 | 0.0110, 0.0078, 0.0066 | 0.0846 |
| fast | 0.5480 | 0.0103, 0.0076, 0.0059 | 0.0832 |

没有新增持久化特征缓存；多尺度 prepare 的临时张量反映在上述内存里。既有 MappedHistory 数据缓存保留。微基准/剖析中的同步开销没有用于正常吞吐表。
本轮短微基准在 GPU0 测得，正式工作区/确定性配置下单行 Linear 为 44.6 µs，私有作用域对应配置为 7.1 µs（分别保存于 `microbench_workspace.log`、`microbench_plain.log`）；批量项输出精度不足，不将其显示的 0.0 当作零成本。根因证据支持逐历史边单行 Linear 和 CopySlices 是原热点，环境变量作用域可显著降低逐行调用开销；“每次 cuBLAS 的 regex/workspace 解析”是交接中的机制解释，不能单凭 Python cProfile 当作已采到 C++ 调用栈。

## 6. replay 与 normal VAL

完整 TRAIN replay 事件数：E3 为 4,063,357，E5 为 12,385,364。replay 仅重建历史/候选目录，不计算 GNN，本轮没有修改其实现。

| 路径 | baseline 完整 replay s | fast 完整 replay s | 解释 |
|---|---:|---:|---|
| E3-A | 15.42 | 15.58 | 另次 baseline 与 fast 接近 |
| E5-A | 54.46 | 56.44 | 未观察到 replay 加速 |
| E5-B | 114.62 | 107.69 | 不同进程单次观察，不能归因为编码器优化 |

baseline 来自本轮 VAL 配对探针，fast 来自原 residue 链；不是三轮交错 replay 实验，也未控制 OS 缓存。原链另有 E3-A baseline 117.73 s，以及 E5-A 恢复探针 baseline/fast 194.20/226.53 s。
这些波动说明缓存、I/O、系统状态没有完全控制，不能挑选其中的比值宣传 replay 优化。

旧 `measure_residue_costs.py` 的 bounded generator 会多算一批但不计入事件数；其 JSON 中的全量外推字段也不是实测。本轮保留旧文件，新增 `measure_ab_fast_val.py` 使用 islice 精确取 64 批。
基线 encoder 直接从 `git show 346118b` 加载；其余未变生产代码相同。每个数据/模型只做一次完整 baseline replay，再把权威历史/候选目录精确复制到 fast，两个模型以相同初始参数和 RNG 开始评分。哈希在计时结束后计算，没有 profiler 或 trace 模块同步。

| normal VAL 64 批 | 实际事件 | baseline ev/s | fast ev/s | 倍数 | baseline→fast s | 逐事件分数/RNG |
|---|---:|---:|---:|---:|---:|---|
| E3-A | 31,570 | 3917.2 | 13453.5 | 3.43× | 8.059→2.347 | 完全一致 |
| E5-A | 32,672 | 2029.8 | 14498.4 | 7.14× | 16.096→2.253 | 完全一致 |
| E5-B | 32,672 | 284.0 | 713.7 | 2.51× | 115.044→45.781 | 完全一致 |

VAL 指标原值（这些是固定初始化探针，不是重新选择正式 checkpoint）：

- E3-A：Type CE=2.2818527022607347，joint=2.2818527022607347，RCD=None；逐事件 hash=`1d604f141b9bab3011b9ed62af88cd5604aa0e6c7428c45f4631b486d5f96e77`。
- E5-A：Type CE=2.2975533772533603，joint=2.2975533772533603，RCD=None；逐事件 hash=`3b2b606aa72725d3e2c91335cd0b9b6af43ea2529f43efe76b277e9f474f8b73`。
- E5-B：Type CE=2.2975533772533603，joint=2.4610145338286356，RCD=1.6346115657527538；逐事件 hash=`1c7256c7ef9ea371b007ef1abac28bfba12c10ef89a6c143bb1d607d4fb9f93e`。

VAL 配对所需的权威状态 clone/校验开销 E3-A/E5-A/E5-B 为 1.89/3.78/23.77 s，单独记录、未混入吞吐；这只属于验收 harness，正式训练不做双模型 clone。
**完整 normal VAL 未重测**：E3 全部 516 批、E5 全部 7,788 批，本轮均只测 64 批，不外推完整耗时。
E5-B 的 fast VAL 单批成本仍较高，normal VAL 是重要的剩余实验成本；目前不能证明新版完整实验仍由 VAL 主导。不能用有限前缀或 TRAIN 加速倍数给出完整实验耗时结论，更不能减少正常 VAL 来绕过既定选择协议。

## 7. 真实 E5-A Epoch 3→4 与兼容迁移

旧完整 checkpoint：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5/seed_0/A/epoch_003/checkpoint.pt`。
SHA256：`b4e024fff2000b28d16357f1e6aed7337bd1d4270e94320ba640a5e2b08e1b3f`。

先核对旧 manifest 的完整 Epoch 1/2/3、checkpoint 字节 SHA、全部模型参数、Adam 状态、Python/NumPy/Torch CPU/CUDA RNG 和 config hash。原 replay 探针的 loaded/updated 参数、梯度、Adam、RNG、历史摘要相同，但它不是正式 TRAIN 的 Epoch 边界。
补验采用真实 `train_model` 合同：Epoch 4 开始先 `model.reset_state(); model.train()`，从 TRAIN 第一批按原窗口和事件顺序开始，**不把完整 TRAIN replay 灌入新 Epoch 的训练历史**。

三条路径为：旧 checkpoint 加载后的基线内存连续参考；在同一边界保存、重建和恢复的基线；同一边界由新代码重建和恢复。保存得到的 boundary checkpoint 与旧文件的字节 SHA 恰好相同。
对前 16 批比较全部参数/Adam/RNG 起点、reset 历史、多尺度邻居、有序记录、图、loss、所有梯度（含 None）、step 后参数/Adam/随机状态。每条恢复路径比较 3,329 个张量，最大绝对/相对误差均为 0；后续梯度均检查有限。
没有重新执行前三个 Epoch，也没有宣称已实测整个 Epoch 4。

可直接供后续 `--resume-run` 使用的全新目录：

`/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1/migration_E5_A_v2/seed_0`

该目录包含当前真实 `experiment_contract.json`、旧来源合同、三份逐字节相同的 checkpoint、保留旧指标与选择引用的 A manifest，以及 `compatibility_migration.json`。
迁移器验证非代码合同完全相同，变化严格限于 encoder、P5-21 sampler 和新增 exact 模块；旧源码 SHA 逐文件对照 `ff1181a`，新源码 SHA 必须与本轮零误差证据一致。记录旧/新两套代码 SHA、来源合同 SHA、证据 SHA 和每个 checkpoint 来源。
没有给旧 Epoch 冒记新代码来源，旧行带原合同溯源；没有复制 B checkpoint；未来 E5-A 仍严格采用原六轮总预算、从 Epoch 4 开始。
正式 CLI 的完整 `contract == previous` 和 checkpoint config/hash/identity 校验均未修改。第一次迁移只因产物盘不允许保留时间戳而失败，失败目录和日志保留；改用字节复制加 SHA 校验后在 v2 新目录成功，旧资产未变。

## 8. E3-B 剩余瓶颈与取舍

本轮重新 profile 最终代码的 Middle/Late，各两批，仅用于定位热点，不用于正常吞吐：

- Middle：总 13.019 s，候选 prepare 12.486 s（95.9%）；_rank 9,727,917 次、累计 6.833 s；Top-K `nsmallest` 累计 0.286 s。
- Late：总 20.237 s，候选 prepare 19.384 s（95.8%）；_rank 14,886,483 次、累计 10.345 s；Top-K 累计 0.397 s。

主要问题是精确候选枚举中的 Python 循环/对象分配、ASCII payload 编码、BLAKE2b copy/update/digest。Top-K 是次要成本，继续压缩 GNN 不会消除主要耗时。
本轮不改候选逻辑。后续如单独立项，应优先评估保持 digest 完全相同的原生批量实现，并覆盖 Seed/version、64 位事件 ID、同时间可见性、排除集合、距离层、tie-break、K 和 RNG；只有实测收益才值得合并。不以达到 2× 为由继续无限迭代。

## 9. 回归与已知证明边界

- 相关 CPU 回归：**258 passed / 50 skipped**，覆盖 encoder、pipeline、current assign、scan scale、RCD、P5-19/20/21、checkpoint；跳过项是该 CPU 进程故意隐藏 CUDA 的 GPU 参数化用例。另有两项现有 PyG 弃用提示。
- 新增 CPU 针对性回归：**24 passed / 12 skipped**，跳过包括 11 个 CUDA 参数实例和一个仅针对 fused CUDA 的重复 backward 限制测试。
- 新增 CUDA 针对性回归：**35 passed / 1 skipped**，唯一跳过是 CPU 原生路径不适用 CUDA retained-graph 限制。
- 最终 CUDA 严格对照 12/12 PASS；真实 Epoch 边界两条恢复对照均 PASS；三项 normal VAL 配对 PASS；最终成功验证链的真实退出码全部 0。测试按各次调用分别报告，重复用例不虚构为独立覆盖数。
- 新增 Python 文件 AST 与 shell `bash -n` 检查通过，补丁 `git diff --check` 通过。

不能证明的事项包括：完整新六轮实测耗时、完整新 VAL 分数、任意硬件/软件版本全长逐位确定性、多 stream/多线程、高阶/通用 Autograd 接口，以及 E3-B 原生摘要优化的收益。
历史三轮证据缺少独立 exact 模块 SHA 与完整环境快照，已以最终重跑、源码清单和一轮无剖析补测补强，但没有伪造其原始缺失字段。

## 10. 后续 Seed 0 最小成本正式方案

保持 Batch Size 512、邻居预算 [8,8,8]、RCD K=4、Seed 0、六轮总预算，以及完整 normal VAL 的既定 checkpoint 选择协议。

| 数据/模型 | 已完成资产 | 后续正式训练 |
|---|---|---|
| E3-A | 六轮已完成、最佳 Epoch 6 | 直接复用；不重训 |
| E5-A | 完整 Epoch 1–3 | 从上述迁移目录恢复 Epoch 4–6 |
| E3-B | 无有效完整 Epoch 1 checkpoint | 新代码独立初始化，Epoch 1–6 |
| E5-B | 尚未正式训练 | 新代码独立初始化，Epoch 1–6 |
| C/D | 同数据集 B 的选择 checkpoint | 不独立训练 |

E5-A 的旧中断 Epoch 4 Batch 不作为续训状态。后续全部输出使用新目录，按现有 launcher 的 PID/日志/退出码/GPU 锁机制执行。
例如后续获准恢复正式训练时，可在本工作树使用以下现有入口；**本轮没有执行**：

```bash
GPU_EXECUTION_AUTHORIZATION=1 bash scripts/launch_p5_19_paired_training.sh \
  --dataset THEIA_E5 --physical-gpu-id 0 --seed 0 --epochs 6 --mode A \
  --resume-run /mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1/migration_E5_A_v2/seed_0 \
  --output-root /mnt/datadisk/yby/mstc/artifacts/seed0_fast_e5_a_resume_NEW
```

A/B 分开训练的回执后续按原冻结流程汇合，C/D 引用 B；不在本轮触发 TEST 或修改选择规则。新版值得采用，但采用收益受阶段分布、replay 和完整 VAL 影响，不能把表中的最大 20.98× 当作完整实验倍数。

## 11. 文件与证据索引

源码提交包含下列实际新增/修改文件；本报告在其后的文档提交交付：

```text
scripts/audit_ab_fast_evidence.py
scripts/check_batched_linear_exact.py
scripts/check_blas_mode_numerics.py
scripts/compare_ab_fast_traces.py
scripts/diagnose_val_forward.py
scripts/isolate_scope_effect.py
scripts/measure_ab_fast_val.py
scripts/measure_residue_costs.py
scripts/microbench_3scale_grad.py
scripts/microbench_blas_overhead.py
scripts/microbench_block_compare.py
scripts/microbench_edge_projection.py
scripts/microbench_edge_projection2.py
scripts/microbench_edge_projection3.py
scripts/microbench_engine_order.py
scripts/microbench_env_pop.py
scripts/microbench_exact_breakdown.py
scripts/microbench_grad_interleave.py
scripts/microbench_log_fast_order.py
scripts/microbench_manual_grad_accum.py
scripts/microbench_manual_order.py
scripts/microbench_manual_order2.py
scripts/microbench_rank.py
scripts/migrate_verified_e5_a.py
scripts/prototype_exact_row_linear.py
scripts/run_ab_fast_benchmarks.py
scripts/run_ab_fast_closeout.sh
scripts/run_ab_fast_final_checks.sh
scripts/run_ab_fast_val_closeout.sh
scripts/run_residue_and_resume_chain.sh
scripts/summarize_ab_fast_benchmarks.py
scripts/verify_ab_fast_epoch_boundary.py
scripts/verify_checkpoint_resume.py
src/mstc/exact_row_linear.py
src/mstc/multiscale_encoder.py
tests/test_ab_fast_autograd.py
tests/test_ab_fast_migration.py
tests/test_mstc_rcd.py
docs/MSTC_RCD_AB_HIGH_PERFORMANCE_OPTIMIZATION_ZH.md
```

交接已有微基准、原型和诊断脚本均保留，没有批量覆盖或删掉失败候选。实际生产代码只涉及 `src/mstc/exact_row_linear.py` 和 `src/mstc/multiscale_encoder.py`。
所有旧工作树均未修改；最终检查 `/orthrus`、`/orthrus-p5-21`、`/orthrus-p5-22` 均为干净状态，其分支 HEAD 分别为 99a5443、dcbafb1、0f73edf。

关键证据（均在补验证据目录，除特别注明）：

- `historical_audit.json`、`final_audit.json`：重新读取原始 trace 与吞吐文件，零容差检查及来源哈希。
- `source_manifest.json`、`takeover_receipt.json`：源码清单、接管事实及原 wrapper 退出码限制。
- `epoch_continuous/`、`epoch_restored_ref/`、`epoch_restored_fast/`、`epoch_boundary_comparison.json`、`boundary_checkpoint/`：真实 Epoch 边界验证。
- `performance_audited.json`：纠正 RSS 后的三轮汇总；三轮原始数据在上级 `interleaved_v1/`。
- `final_performance/`、`final_performance_comparison.json`：修复后一轮无剖析匹配补测。
- `val_E3_A/`、`val_E5_A/`、`val_E5_B/`：full TRAIN replay + 64 批 normal VAL，逐事件哈希在计时外。
- `restore_cost_base/`、`restore_cost_fast/`：初始化与恢复实测；`e3b_profile/`：最终候选采样剖析。
- `migration_E5_A_v2/seed_0/compatibility_migration.json`：双来源 SHA、三份 checkpoint 拷贝与恢复合同。
- `tests_targeted_cpu.log`、`tests_targeted_cuda.log`、各项 `.exit_code`、三条后台链日志与 PID：实际测试/任务回执。

需要监控残留验证任务时，读取这些精确 PID 文件对应的 `/proc/<pid>/cmdline`，以及 `chain.exit_code`、`val_chain.exit_code`、`final_checks.exit_code`；不使用宽泛 pgrep 推断状态。交付前验证进程均已结束。
