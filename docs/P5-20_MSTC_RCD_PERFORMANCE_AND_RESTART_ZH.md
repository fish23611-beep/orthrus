# P5-20：MSTC-RCD 性能优化、等价验收与双 GPU 重启

全部时间按北京时间（UTC+8）。这是有界性能验收及正式训练启动报告，不是训练完成或 TEST 结果。

证据目录：`/mnt/datadisk/yby/mstc/artifacts/p5_20_validation_20261113_141354`。正式运行目录：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944`。

## A. 旧训练停止记录

任务开始时两项旧训练已经退出；未再向任何进程发送信号。PID 文件、完整命令行回执、dataset、output_root、wrapper 父子 PID 与实时 `/proc`/进程列表联合核验：指定 Python/wrapper PID 均不存在，无该目录残留子进程，GPU 无计算进程。

| 数据集 | 原 Python PID / wrapper PID | 停止前最后记录 | 退出码 | 停止时间 |
|---|---|---|---|---|
| E3 | 1981382 / 1981376 | A，Epoch 1，Batch 1600，815372 events | 143 | 2026-11-13 13:41:27 |
| E5 | 1981401 / 1981399 | A，Epoch 1，Batch 1200，613208 events | 143 | 2026-11-13 13:41:27 |

旧产物保留于 `/mnt/datadisk/yby/mstc/artifacts/p5_19_retry_20261113_133119`。保存原 status 快照于各 `launcher/p5_20_abort_record.json`；旧 status 修正为 `ABORTED_FOR_OPTIMIZATION`，原因为 `P5-20 performance optimization restart`。未完成 Epoch 不计入有效正式结果。未删除日志、checkpoint 或旧目录，未恢复中断状态。

## B. 实测瓶颈与测量方法

环境：u4090；Python 3.10.19，PyTorch 2.4.1+cu124，PyG 2.8.0.post1，RTX 4090 ×2。每张卡只运行对应数据集，内部均为 cuda:0；CPU 线程数为 1。

基线来自不可变 `ac6c1c98e9f6a22e05afcbf690031a4221f54316` 的独立源码快照；基准入口显式执行 CUDA set_device、首次 allocation 和 reset_peak_memory_stats，与正式修复一致。开始时旧训练状态残留 RUNNING，但 GPU 已空闲，因此以 PID/退出码/设备事实判定。

每个实现、每个 A/B 各独立重建相同 Seed 0 模型与 Adam：回放前 32 个真实 TRAIN Batch 预热历史，不执行无用 GNN；再训练 4 Batch 预热，采样随后 12 Batch（每轮 6144 events），重复 3 次。源窗口边界、Batch Size 512、事件范围、历史预热和随机状态完全相同，正常数据身份逐项一致。A/B 都保留真实全部工作量。早期另做一组相同范围对照，方向一致；本报告数值以连续遥测覆盖的第二组为准。

批计时明确 synchronize 起止；另计数据加载、当前 Batch H2D、Forward、Backward、Adam。剖析独立重建模型、重复相同预热后采 4 Batch；需要 GPU 时间的模块边界同步。cProfile 与额外同步仅用于诊断，不混入三轮吞吐。200 ms 连续记录利用率、显存、计算 PID；只汇总正式采样区间。四次受控进程的 GPU 计算 PID 集合都只有本次对应 PID，未与其他计算任务争用。

基线 E3-A 4 Batch：约 7600 次线性层调用，历史逐边投影和反向图为主要开销；实际 GNN 图卷积只占很小部分。E3-B 原候选路径 4 Batch 约 387 万次 BLAKE2b 排序键计算，外加每事件重扫完整池与排序；最终同范围约 87 万次，候选采样诊断耗时约从 7.9s 降至 1.3s。E5 同样受逐边投影、反向图与候选扫描限制。GPU 利用率作为辅助信息，不设固定百分比门槛。

### 分项耗时

下表为独立 cProfile/同步诊断的 ms/Batch，前→后。包含项不能相加；不是无剖析正式吞吐。子图组织包括历史检查、去重、特征读取和逐边投影；unique/Tensor 行为 cProfile 底层调用 CPU 墙钟成本，覆盖全路径，Tensor 行含发起 CUDA tensor 创建的成本，不冒充独占 CPU 内存分配时间。当前 Batch H2D 不含历史特征传输，后者包含在 Forward 中。

| 测量项 | E3-A | E3-B | E5-A | E5-B |
|---|---:|---:|---:|---:|
| 数据加载 | 1.230→1.150 | 1.909→2.803 | 1.314→1.347 | 2.682→2.954 |
| HistoryStore 查询 | 0.258→0.239 | 0.987→1.077 | 0.194→0.194 | 0.600→0.631 |
| 三尺度采样（含查询） | 1.579→1.487 | 5.900→6.505 | 1.418→1.416 | 4.185→4.230 |
| 子图组织/历史投影（含其他CPU分项） | 148.976→111.809 | 781.953→642.100 | 140.511→111.044 | 528.667→382.236 |
| 去重 unique 底层调用 | 1.172→0.651 | 5.221→4.416 | 0.939→0.522 | 4.528→3.495 |
| Tensor 构建调用 CPU 成本 | 0.556→0.217 | 7.168→4.373 | 0.584→0.257 | 7.306→4.310 |
| 当前 Batch CPU→GPU | 0.346→0.327 | 0.350→0.370 | 1.072→1.064 | 1.091→1.093 |
| GNN 图编码 | 5.011→4.586 | 11.228→11.430 | 3.806→3.614 | 8.450→8.263 |
| Type Head（含 A 的两次 logits 调用） | 0.582→0.518 | 0.267→0.268 | 0.535→0.517 | 0.288→0.309 |
| RCD Candidate Sampling | 不适用 | 1964.364→311.757 | 不适用 | 1279.680→170.535 |
| RCD 正例只读编码 | 不适用 | 155.244→127.518 | 不适用 | 153.166→121.700 |
| RCD Candidate Encoding | 不适用 | 645.538→534.297 | 不适用 | 389.980→274.812 |
| RCD Head | 不适用 | 0.471→0.477 | 不适用 | 0.489→0.470 |
| CE + RCD Loss | 0.045→0.042 | 0.244→0.249 | 0.043→0.042 | 0.256→0.245 |
| Forward 总计 | 160.834→122.773 | 2785.002→994.964 | 151.547→121.741 | 1846.597→590.084 |
| Backward | 159.467→153.921 | 897.708→906.960 | 151.576→150.868 | 525.396→528.746 |
| Adam Optimizer | 1.601→1.390 | 4.354→4.118 | 1.261→1.285 | 2.183→2.150 |
| 日志/状态保存（ms/次） | 0.165→0.137 | 0.139→0.137 | 0.141→0.137 | 0.181→0.215 |
| checkpoint 保存（ms/次） | 9.631→8.613 | 8.649→8.406 | 14.564→14.482 | 15.404→15.949 |

## C. 已完成优化及等价理由

- `src/mstc/multiscale_encoder.py`：用 CPU 整数成员判断替代逐历史边 CUDA 比较；用排序后的原始节点 ID 与 searchsorted 构建局部映射，避免逐 CUDA 标量读取和 Python 字典索引。排序、记录顺序、最后写入语义与每一次浮点线性投影及其顺序保持不变。保留包括 A 重复 logits 调用在内的既有随机数消费，未合并投影 GEMM。开销由逐边发射和标量同步转为整数批处理及少量传输。
- `src/mstc/paired_data.py`：MappedHistory 将相同事件 ID 请求的只读原始选行/适配结果缓存，多个字段共用；最多 4 个请求，缓存 Tensor 计费上限 32 MiB，键/位置和对象另有少量开销。不缓存历史可见性、采样结果、可训练表示；返回字段仍独立构造，调用者改动不会污染缓存。原始 mmap、dtype/one-hot/有限值验证保留。
- `src/mstc/rcd_sampler.py`：每 Batch 按类型/关系/端点角色惰性建立活动桶，按真实事件观察同步维护已建桶；依次处理最近距离，只有可能进入原 Top-K 的桶计算相同摘要，以 nsmallest 保持 `(distance,digest,node)` 精确排序。冲突计数从同时间已知真实正例集合计算，覆盖全池排除语义，冷启动、first_t、mask/reason 均保持不变。桶为调用局部派生数据，不扩充 checkpoint 或污染外层 prepare/commit 事务。最坏仍需扫描整个近桶，构建成本随可见角色池增长；没有改变采样分布。活动桶整数函数有有界 LRU。
- `scripts/run_p5_19_paired.py` 保留已验证 CUDA 初始化修复；状态增量写 progress.jsonl，支持最近两个进度点吞吐。`paired_experiment.py` 新 Epoch 的展示计数归零，避免监控误用上个 Epoch 的 Batch/events。训练计算和选择逻辑不变。
- 新增有界基准、逐批精确比较及只读监控脚本；新增直接装载固定基线源码的回归。相关 CUDA 测试统一使用唯一 `GPU_EXECUTION_AUTHORIZATION` 授权变量，无额外授权开关。launcher 最小追加 setsid 隔离进程组，保留 nohup 和 GPU 锁 FD 9；结束时间先写、最后原子发布真实 exit_code，消除完成回执竞态。

## D. 真实 GPU 加速结果

events/s 为三轮各自端到端 events/秒的中位数；Batch 为 36 个采样 Batch 的中位数。因此加速比不按两个 Batch 中位数倒数计算。CPU RSS 为进程峰值；显存为 PyTorch 分配/保留峰值 MiB，包含初始化等生命周期峰值。

| 实验 | events/s 前→后 | 加速 | Batch ms 前→后 | CPU RSS MiB 前→后 | GPU allocated/reserved MiB 前→后 |
|---|---:|---:|---:|---:|---:|
| E3-A | 1882.20→2093.43 | 1.112× | 218.18→183.06 | 2143.4→2131.6 | 256.1/380.0→256.0/378.0 |
| E3-B | 201.14→352.84 | 1.754× | 2423.54→1650.99 | 2974.0→2972.2 | 730.4/1448.0→730.4/1448.0 |
| E5-A | 1613.47→1768.57 | 1.096× | 362.51→335.99 | 2933.4→2886.1 | 292.5/552.0→292.4/550.0 |
| E5-B | 233.63→339.08 | 1.451× | 2201.08→1485.92 | 4505.4→4470.1 | 878.7/1280.0→878.6/1284.0 |

| 实验 | 采样区间 GPU 平均利用率 前→后 | 区间物理显存峰值 MiB 前→后 | 三轮 events/s（前 / 后） |
|---|---:|---:|---|
| E3-A | 17.1%→17.1% | 945→943 | 1884.8, 1862.7, 1882.2 / 2093.4, 2061.1, 2103.3 |
| E3-B | 9.2%→15.1% | 2013→2013 | 201.2, 199.8, 201.1 / 352.8, 353.8, 350.9 |
| E5-A | 24.2%→20.6% | 1091→1089 | 1546.5, 1613.5, 1615.3 / 1742.9, 1784.9, 1768.6 |
| E5-B | 13.9%→18.3% | 1819→1823 | 233.2, 234.3, 233.6 / 339.1, 336.8, 340.1 |

两组测量方向一致，选用最终桶索引版本：第一版共享路径与仅 Top-K 改造约提升 10%～12%；最终版本在此基础上显著改善 B。未保留已知降低真实吞吐的方案。上述仅覆盖正常 TRAIN 前缀的固定 6144-event 片段，不能据此宣称完整 Epoch 有同倍数加速。

## E. 正确性与非回归

CPU 发布回归：313 passed、51 skipped；51 个跳过项均为明确隐藏 GPU 后的 CUDA 参数/采样用例，随后在空闲 GPU0 独立全部通过（51 passed），详见 `p520_cpu_release.log`、`p520_cuda_release.log`；另两个独立 CUDA 采样/scan 测试亦通过。CPU 与 CUDA 分离避免争用性能测量。之前完整可见设备的回归为 351 passed、1 skipped。未增加 NaN/Inf；训练 loss 有限检查保留；未启用 AMP、FP16/BF16、TF32、torch.compile、CUDA Graph 或非确定性采样。实测 matmul.allow_tf32=False。

| 核验 | 结果 |
|---|---|
| A/B 同 Seed 初始化 | 两个数据集 39 个共享张量一致；固定基线与优化版完整初始化参数摘要一致 |
| TRAIN/VAL 顺序与数量 | PairedWindowSource 未改；A/B 每轮测量均 6144 events；真实全量预算为 E3 4063357 events/8045 Batch、E5 12385364 events/24303 Batch |
| 历史查询、各尺度邻居与节点 ID | CUDA 中每模型 8 个连续真实 Batch 的所有采样输出精确摘要一致，历史每步完整状态精确一致 |
| 候选顺序、ID、mask、特征和缺失原因 | 同一 GPU 事件与快照逐步精确一致；CPU 额外 2048-event 流覆盖 K=1/4/32、相同摘要并列、自环、同时间正例、角色变化、跨活动桶与事务未提交 |
| Type CE / RCD Loss | 两个数据集、A/B 逐批最大绝对误差=0，最大相对误差=0，零容差 |
| 共享 GNN / RCD Head 梯度 | 所有有梯度参数逐批比较，最大绝对误差=0，最大相对误差=0 |
| Adam 后参数 | 全 state_dict 逐批比较，最大绝对误差=0，最大相对误差=0 |
| checkpoint 保存与恢复 | 两个数据集 A/B 均通过真实 GPU 参数恢复；CPU 继续检查 optimizer/RNG 与完成 Epoch 恢复流程 |
| A/B 预算、C/D 共享、VAL 选择 | 既有 CPU 合同通过；C/D 不独立训练；A 选 VAL Type CE，B 选 VAL joint，保留 B Type CE 敏感性选择及同分选最早 Epoch |
| TEST 隔离/三模式评分/校准 | 正常数据入口无 TEST discovery；既有评分/校准/冻结与合成 TEST 导出隔离测试通过；没有读取真实 TEST 或真实攻击标签 |

精确验收的详细最大误差与离散结果见 `equivalence_e3.json`、`equivalence_e5.json`；原始梯度/参数/损失证据位于 `trace_*`。验收覆盖上述有界片段和边界用例，不声称未来所有完整 Epoch 已经执行。

## F. 新正式实验启动

首次启动目录 `/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141354` 完整保留，未产生 TRAIN/status，不能算正式启动成功。仅 nohup 的 wrapper/Python 随执行器进程组结束而消失，无 exit_code，因此退出码未知；根目录 startup_failure.json 和验证目录 first_startup_failure.json 保存证据。8 秒对照探针证实仅 nohup 的子进程无法存活，nohup+setsid 可跨命令独立完成。修复托管及退出回执竞态后重新执行 45 项成对/launcher 回归，再固定提交并从下述新目录重新启动，不复用首次目录。

原分支 `feat/p5-17-mstc-rcd-v1` 仍指向 ac6c1c98e9f6a22e05afcbf690031a4221f54316；优化分支为 `perf/p5-20-rcd-fast-training`。CUDA 初始化未提交修复已安全纳入。未 reset/clean/改写历史，未 push。

正式训练源码 Commit：`ff1181ad9b51b55fb329d75edf80225f4c9d00bb`。每个运行的 status、launcher/preflight.log、experiment_contract.json 记录相同身份/源码及配置 SHA。报告补录仅修改文档，训练源码 SHA 继续核验一致。

正式参数：Seed 0；每个数据集 A 6 Epoch 后 B 6 Epoch；Adam lr=1e-5、weight_decay=1e-5；Batch=512；GNN=64、hidden=128、temporal=100、dropout=.5；三尺度 [8,8,8]、gated fusion、scale embedding；K_train=K_eval=4、beta=.1、temperature=.2。B/C/D 共用 B checkpoint，完成训练和正常 VAL 冻结后停在 FROZEN_WAITING_EVALUATION，不运行 TEST、Seed 1/2。

| 数据集 / 物理 GPU | Python PID / wrapper PID | 启动后实查状态 | 输出 |
|---|---|---|---|
| THEIA_E3 / GPU0 | 2149724 / 2149722 | RUNNING/TRAIN，gpu_executed=True，model=A，Epoch=1，Batch=600，events=305446，test_read=False | `/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E3` |
| THEIA_E5 / GPU1 | 2150006 / 2150004 | RUNNING/TRAIN，gpu_executed=True，model=A，Epoch=1，Batch=600，events=306296，test_read=False | `/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5` |

E3 状态观测时间：`2026-11-13T14:25:46.755046+08:00`。真实退出码文件：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E3/launcher/exit_code`，当前值：`尚未产生（运行中）`；运行中尚无退出码。日志：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E3/launcher/training.log`。实际缓存根：`/mnt/datadisk/yby/mstc/artifacts/u4090_e3/edge_featurization/THEIA_E3/embed_edges/e8f6c7b5c0048fde86b7f306f025a5f1d9711f03e51a5755f5c92667f0820bd3/edge_embeds`；源文件逐一记录于 `seed_0/source_identity.json`，与基准正常来源一致。

E5 状态观测时间：`2026-11-13T14:25:53.382208+08:00`。真实退出码文件：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5/launcher/exit_code`，当前值：`尚未产生（运行中）`；运行中尚无退出码。日志：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5/launcher/training.log`。实际缓存根：`/mnt/datadisk/yby/mstc/artifacts/u4090_e5/edge_featurization/THEIA_E5/embed_edges/e8f6c7b5c0048fde86b7f306f025a5f1d9711f03e51a5755f5c92667f0820bd3/edge_embeds`；源文件逐一记录于 `seed_0/source_identity.json`，与基准正常来源一致。

启动前检查工作区干净、已验证源文件 SHA 未变、GPU 无其他计算 PID、输出目录为新目录、数据来源不变；数据盘空闲约 2.6 TiB，内存可用超过 100 GiB（以 launcher/preflight.log 实际值为准）。沿用已有 launcher 的 nohup 与后台 wrapper，SSH/VS Code 窗口无需保持。Python 自身异常由 wrapper 记录真实退出码；launcher 返回 0 不视为已进入训练。

只读监控命令：

```bash
bash scripts/monitor_p5_20_training.sh /mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944
```

监控显示 A/B、Epoch、Batch、TRAIN/VAL、PID、实际运行时间、CPU RSS、最后日志、两卡显存/利用率、checkpoint 数量与真实退出码；有两个同 Epoch TRAIN 进度点时计算该最近区间 events/s，并注明区间和末点年龄。没有完整 Epoch 前不输出剩余时间估计。

## G. 未解决风险与研究限制

1. 未完成完整 Epoch，真实全量吞吐、VAL/replay/freeze 总耗时、长期内存增长尚待观察。不能以有界测量直接外推完成时间。
2. 候选目录和近活动桶会随历史增长，批内惰性重建和近桶摘要仍有成本，后期 B 速度可能下降；不缓存可训练表示，也不改变候选分布来换速度。
3. 保留逐边 GEMV/反向图以维持逐位浮点合同，因此 A 的收益较温和；未采用可能改变梯度归约/随机流的批量 GEMM 或精度改造。
4. Relation-only 继续按冻结校准规则对关系缺失补值，D 使用已有融合回退；仍须后续独立评估缺失比例及影响。
5. A 主 checkpoint 与 B 主 checkpoint 使用既定不同 VAL 目标；B Type CE 敏感性 checkpoint 保留，不能混称相同选择策略。
6. 仅 Seed 0，不开展多 Seed 结论；没有正式 TEST 指标，测试状态仍为 EXPLORATORY_CONDITIONAL。
7. 正式任务仍在运行，后续若退出应以 wrapper/exit_code 和日志诊断，不能仅凭最后 RUNNING 快照认定存活。

## 复现与证据索引

基准入口 `scripts/benchmark_p5_20.py`，精确比较 `scripts/compare_p5_20_traces.py`。基线快照在 `/mnt/datadisk/yby/mstc/artifacts/p5_20_validation_20261113_141354/baseline_source`；性能、完整 cProfile、连续遥测、测试日志、逐步张量证据和旧任务终止回执均位于本报告开头的证据目录。

```bash
GPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yby/mstc/envs/mstc-pids/bin/python scripts/benchmark_p5_20.py \
  --repo /已固定的源码路径 --dataset THEIA_E3 --gpu 0 --output /全新基准目录
# E5 使用 CUDA_VISIBLE_DEVICES=1、--dataset THEIA_E5 --gpu 1。
# --trace --repeats 1 --batches 4 生成精确对照取证；不计作吞吐样本。
```
