# P5-19：MSTC-RCD 成对实验准备与 CPU 验收

日期：2026-11-13（Asia/Shanghai）。服务器：u4090。

P5-19.1–P5-19.8 的训练准备已完成。正式 GPU 训练、真实 TEST 评价均 **NOT_RUN**；未重跑 P5-18 GPU Smoke，未推送 GitHub。CPU 验收 **170 PASS、0 FAIL、0 SKIP**，另有两条既有 PyG 依赖弃用警告。本报告不提供 RCD 优于 A 或旧 no_time 的结论。

开始时分支为 `feat/p5-17-mstc-rcd-v1`，HEAD 为 `8a8c82e33c854489ccb9c15f590600b1ad335e12`，工作区干净；没有后续提交需要协调。继续使用该分支，没有覆盖旧权重或删除历史产物。最终本地提交号由交付回复及下述 `release_metadata.json` 记录。

## A. 实验设计与公平合同

| 组别 | 训练 | 评分 | 主 checkpoint |
| --- | --- | --- | --- |
| A | Type CE | Type-only | A 的最低 VAL Type CE |
| B | Type CE + 0.1 RCD | Type-only | B 的最低 VAL Joint Loss |
| C | 不训练 | Relation-only | 与 B 完全相同的文件及 SHA-256 |
| D | 不训练 | Fusion | 与 B 完全相同的文件及 SHA-256 |
| B_type_selected | 不另训练 | Type-only | B 的最低 VAL Type CE，补充敏感性分析 |

仅 THEIA_E3、THEIA_E5，第一轮仅 Seed 0。入口拒绝 Seed 1/2 与 C/D 独立训练。默认正式预算为每个 A/B 各 6 epochs；`--epochs` 可在启动前统一指定，并进入冻结合同，禁止续训时更换预算。

| 数据集 | TRAIN | VAL | TEST（本轮未读取正文/标签） |
| --- | --- | --- | --- |
| E3 | graph_2, graph_3, graph_4, graph_5 | graph_9 | graph_10, graph_12, graph_13 |
| E5 | graph_8, graph_9, graph_10 | graph_11 | graph_14, graph_15 |

划分由实际 manifest 验证；graph_2 是否为空不改变划分，不造数据。现有 TRAIN 缓存中统计到的窗口均非空，不据此断言每个原始 graph 均有事件。

A/B 复用现有配置和工厂，GraphTransformer、Type Head、64 维输出、128 维隐藏层、100 维 temporal projection、dropout=0.5、三尺度共享 GNN、gated fusion、scale embedding 一致。批大小 512，候选历史容量 64，历史邻居预算 `[8,8,8]`，尺度使用 TRAIN 的 Q50/Q90/Q99 定义；Q99 按原实现记录，不新增长尺度硬截断。固定 Adam，学习率 `1e-5`、weight decay `1e-5`，无 scheduler，无加权事件目标。固定 beta=0.1、temperature=0.2、K_train=K_eval=4、fusion alpha=0.5，未修改四份既有 YAML。

每次构建先重置相同 seed；RCD Head 沿用独立 RNG 初始化。正式合同逐项保存 **39 个共享参数/状态张量**的 SHA-256，实际构建 A/B 时核对；CPU 测试另逐张量执行 `torch.equal`。A/B 训练配置的全部公开字段逐项相等；私有输出目录分别隔离。训练源文件、窗口原始偏移和行顺序相同，无 shuffle，逐窗口划分批次，最后不足 512 的批次保留。TRAIN/VAL 源文件大小、mtime、manifest/统计文件摘要及源码摘要进入合同。

“相同训练预算”指相同目标事件、批次、epochs 和优化器设置；B 额外候选前向的计算成本不同。相同 seed 也不表示所有训练 dropout 掩码逐次相同：B 负例前向会额外消耗 RNG。此次保留 P5-17 模型随机语义，没有为了对齐掩码修改模型。

### checkpoint 选择与阶段隔离

保留 P5-17 原规则，未悄悄将 B 主选择改成 Type CE：

- A 主结果：最小全 VAL Type CE。
- B/C/D 主结果：同一个最小全 VAL Joint Loss 的 B checkpoint。
- B 补充结果：B 的最小 VAL Type CE checkpoint，与 A 采用相同选择准则。
- Joint Loss 为 `mean_all(Type CE) + 0.1 * mean_valid(RCD)`，没有将无关系证据事件当作零 RCD 混入有效均值；全无有效 RCD 时辅助项为零。
- 每 epoch 保存 Type CE、Joint Loss、有效 RCD 数量及有效均值；A 的 Joint 数值等于 Type CE，并以 `val_joint_applicable=false` 标明不适用。
- 并列取最早 epoch。每个 epoch 仅存一份结构化 `checkpoint.pt`，含模型、Adam、epoch、配置身份与 RNG；两种选择保存引用，不复制权重。同一 B epoch 被两准则选中时，连校准/replay 也共用。

旧正式训练函数调用 `load_all_datasets`，不能作为严格 TRAIN-only 数据访问入口。新入口不调用它，也不调用旧自动测试流水线：

```text
TRAIN → 每 epoch 正常 VAL → SELECT_CHECKPOINT
      → 选定权重正常 VAL 校准/独立阈值 → FROZEN_EVALUATION
      → 可选单独 TEST → 固定预测后附加标签和指标
```

每个 epoch 从空历史开始，所有 TRAIN 事件均参与优化；没有跳过初始目标事件。VAL 前 reset 并完整 replay TRAIN，随后顺序消费 VAL。TEST 前 reset 并 replay TRAIN+VAL。replay 只提交真实图历史，B 同步登记真实候选目录，不执行无用 GNN。两组窗口/微批边界相同，保持原有微批快照因果语义。稀疏历史存储只压缩存储行，不改原始节点/事件 ID；提前分配正常 VAL 节点的空历史槽不会将节点加入候选目录。

所有 profile 的 checkpoint、校准器及每种阈值先写盘冻结；TEST 目录发现之前校验数据身份、合同、配置与文件 SHA-256。阈值文件与 manifest 中阈值也必须一致。默认不执行 TEST。`--include-test` 仅允许完整 paired 流程或独立 evaluate 阶段；CPU dry-run 禁止真实 TEST。没有根据 TEST 选 epoch、调 alpha、调 quantile 或候选规则。

## B. 真实规模、资源与成本

只读路径：

- E3：`/mnt/datadisk/yby/mstc/artifacts/u4090_e3`
- E5：`/mnt/datadisk/yby/mstc/artifacts/u4090_e5`
- 事件缓存：各根目录 `edge_featurization/<dataset>/embed_edges/*/edge_embeds/{train,val}`，要求唯一缓存。
- manifest：`graph_construction/<dataset>/build_graphs/*/metadata/dataset_manifest.json`。
- 时间统计：`<dataset>/runs/orthrus/seed_0/metadata/time_statistics.json`。

实际头部统计如下，批数是逐源窗口 `ceil(N_window/512)` 的和，不是拼接后简单整除：

| 数据集/划分 | 事件 | 实际窗口 | batches/epoch | 缓存字节 |
| --- | ---: | ---: | ---: | ---: |
| E3 TRAIN | 4,063,357 | 194 | 8,045 | 4,519,058,720 |
| E3 VAL | 257,199 | 33 | 516 | 286,109,328 |
| E5 TRAIN | 12,385,364 | 249 | 24,303 | 13,773,305,104 |
| E5 VAL | 3,965,758 | 91 | 7,788 | 4,410,208,112 |

E3 每个模型 6 epochs 为 48,270 次更新；A/B 共 96,540 次。E5 每个模型为 145,818 次，A/B 共 291,636 次。C/D 更新次数为零。每 epoch 额外完整 replay TRAIN 并评分 VAL；选择结束再对选定的 2 个或 3 个不同 profile 校准 VAL。冻结 TEST 阶段各 profile 还需 TRAIN+VAL replay 和类别诊断历史重建，不能只按反向传播批数估算总成本。

既有时间尺度（秒）：E3 `[0.000060973, 30.957468703, 13382.713230962856]`；E5 `[0.000242689, 761.4655883218006, 10605.574073852]`。直接复用且记录该 TRAIN 统计文件摘要，不重新拟合或使用 TEST。

只读资源检查：两卡均 RTX 4090、24,564 MiB，GPU0 使用 40 MiB、GPU1 使用 15 MiB，利用率均 0%；系统 RAM 125 GiB、MemAvailable 约 111 GiB，swap 已用约 7.1 GiB。根盘仅约 59 GiB 可用；数据盘约 2.6 TiB 可用。该占用是准备时快照，正式启动脚本会重新检查，不终止其他任务。

A/B 单 checkpoint 的 CPU 实测体积分别为 4,266,466 / 4,484,150 字节。按两数据集各 12 个 epoch 文件计算，权重及优化器约 100 MiB；校准 pickle、节点文件和事件 CSV 额外占用。TEST 事件数本轮未探查，不能给出精确导出总大小。五种结果的事件 CSV 会占主要空间，校准器还保存完整正常参考；建议直接将正式输出放在数据盘，至少保留每任务 32 GiB 可用空间并持续监控。脚本的 32 GiB 磁盘、24 GiB MemAvailable 与 20,000 MiB 显存检查是启动时的最低资源检查，不是全量使用量保证，也不是磁盘预留机制。根盘 59 GiB 不宜作为两任务同时长期导出的容量保证；最小调整是只更换全新输出路径到数据盘，不删除旧数据。

历史查询使用最多 4 个 mmap 源窗口，只物化请求行；节点聚合每节点每模式仅保留 top-5，TEST 校准/事件导出逐批执行，避免同时复制全部 TEST 三模式记录。但正常 VAL 拟合仍保存完整参考字典，E5 的 Python 对象、候选目录、完整已见关系集合、稀疏历史表仍可能占较大 RAM；全量吞吐和 RSS 未测。

已有 P5-18 双 GPU Smoke：E3 整体 4.429 秒、8 批训练计时合计 3.007 秒、峰值 allocated 171,704,832 字节；E5 整体 3.855 秒、8 批合计 2.299 秒、峰值 allocated 135,467,520 字节。每项只更新 512 个事件、batch=64。**不将这些数乘比例预测正式耗时或保证 batch=512 的显存。** 首个正式 epoch 的 `train_seconds`、`replay.seconds`、`epoch_seconds` 和实际 GPU 峰值才是成本依据。全池候选排序、随机历史查询和长历史登记可能成为主要瓶颈。

## C. 评分、导出与诊断

Type、有效 Relation 原始分数分开保留；正常 VAL 上按原有效 K 分组及层级关系经验分布校准，VAL 逐事件留一。节点按 topk_mean(k=5)、include_dst=true 聚合；自环保留既有双端重复贡献语义。每模式分别从正常 VAL 节点分数计算 q=0.999 阈值，使用严格 `score > threshold` 判为异常。即使两个阈值数值相等，也分别计算并保存。

Relation-only 缺失仍使用 `log(N_normal_reference+1)` 保守上界；缺失原分数保持 None/valid=false，不解释为有效关系异常证据。Fusion 缺失时逐事件精确回退 Type，alpha=0.5 固定。新增流式校准与原三模式 API 有逐事件数值和 fallback 等价测试；旧 API 保留。

正式 `<output_root>/<dataset>/seed_0/evaluation/{A,B,C,D,B_type_selected}/` 各有：

```text
metrics.json
node_predictions.csv
event_predictions.csv
node_threshold.json
config_resolved.json
checkpoint_manifest.json
```

`metrics.json` 包含 TP/FP/TN/FN、Precision、Recall、FPR、MCC、AP/AUPRC、AUROC、Balanced Accuracy、Recall@100/500/1000/5000，准确正负节点数，以及原始攻击标签中不在当前 TEST 事件节点全集的数量。Recall@K 按分数降序、原始数值 node_id 升序稳定破 ties，K 超过节点总数时使用全部节点；分母为该固定 TEST 节点全集中的正例数。未定义指标用 JSON null 表示，沿用既有指标的数学定义，不用虚构零值替代。

所有模式保留相同 TEST 事件 src/dst 的完整节点集合。`node_predictions.csv` 保留原始 node_id、标签、预测、分数、缺失证据参与标记、冷启动标记，以及有效关系事件单独聚合的 `relation_valid_only_score`；完全无证据时后者为空，不填正常零分。`event_predictions.csv` 是事件评分与诊断记录，包含 Type/Relation 原分数、校准分数、K、mask、补值/fallback、首次/重复关系等信息，不重新定义或修改事件攻击标签。

`diagnostics_B_C_D*.json` 包含：

- 原始及校准后关系覆盖、缺失比例、Relation-only 补值事件数、Fusion fallback 数、有效证据节点覆盖。
- 各实际关系类型的有效覆盖；Top-K 与 Top10% 节点中至少一个相关事件缺证据的比例。
- C 全节点排名与仅有有效关系证据的诊断排名的 Top-K 交集及各自可用预算。诊断排名不替换全量节点指标。
- 冷启动节点的 Recall、FP 及其它指标；冷启动节点指完整 TRAIN+VAL replay 后在 TEST 首次出现的端点本身，不把其已见邻居也算成新节点。
- 完整有向 `(src, relation, dst)` 首次/重复事件的 Type/有效 Relation 原分数分布：精确 count/mean/min/max，以及预定义 [0,20)、宽 0.2 的直方图，含显式上下溢出桶；不是伪造的分位数。
- Type 与有效 Relation 节点排名的 Spearman 相关性、参与节点数。A 的关系诊断标记 `rcd_applicable=false`。

`fusion_complementarity.json` 保存 D 相对 B 新增/丢失 TP、FP，新增/丢失/共同 TP 节点，AP 差值、两种 Recall@K、排名相关性、预测改变节点距各自阈值的 margin。正式解释需同时检查 MCC、AP、Recall、FP 与固定告警预算，不能只看 Recall 上升。当前没有真实攻击检测结果可供判定。

旧 no_time 原始结果保留在 `/mnt/datadisk/yby/mstc/artifacts/p5_4_3_no_time_20261109_114842`；各 run 的 `historical_reference.json` 仅记录其位置和“配置不匹配”的历史参考身份。本轮不在冻结前读取历史 TEST 指标，也不将旧 no_time 当作 A。

## D. CPU 验收和实际执行

最终回归命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/yby/mstc/envs/mstc-pids/bin/python -m pytest -q \
  tests/test_p5_19_paired.py tests/test_p5_18_rcd_realdata.py \
  tests/test_mstc_rcd.py tests/test_checkpoint_resume.py \
  tests/test_calibration.py tests/test_mstc_node_evaluation.py
```

结果 **170 passed，14.51 秒，0 failed，0 skipped**；没有重跑无关的 413 项完整旧测试。新增测试覆盖任务指定的 15 类要求，包括逐张量初始化、事件顺序、C/D 拒绝训练、B/C/D 同权重、双 VAL 选择、不参考 TEST 字段选权重、冻结前 TEST 发现陷阱、标签/节点全集、独立阈值、fallback、补值诊断、目录拒绝覆盖、0/1 两种物理 GPU 映射、后台真实退出码 0/1/7，以及安全 CPU 入口。

额外验证了跨划分时间逆序拒绝、冻结参数/阈值/权重篡改拒绝、从完整 epoch 恢复后下一 epoch 模型和 Adam 状态逐张量等于连续训练。合成 TEST fixture 验证全部导出文件；**没有用合成 TEST 结果冒充真实 E3/E5 检测结果**。

可保留复查的产物位于：`analysis/p5_19_preparation_20261113/final/`。

| 子目录 | 内容/实际结果 |
| --- | --- |
| `formal/<dataset>/seed_0/` | 两套正式 6-epoch 合同、A/B/C/D resolved 配置、真实正常数据规模；均 PASS / PREPARED_NOT_EXECUTED |
| `cpu/THEIA_E3/seed_0/` | 256 TRAIN + 256 VAL，A/B 各 1 批、1 个受限 epoch；PASS / FROZEN_WAITING_EVALUATION |
| `cpu/THEIA_E5/seed_0/` | 同样 256+256、各 1 批；PASS / FROZEN_WAITING_EVALUATION |
| `cpu/<dataset>/launcher/` | 实际 nohup 后台 PID、Python PID、完整日志、起止时间、实际 exit_code；两项均为 0 |
| `cpu_acceptance.log` | 170 项最终 CPU 回归结果 |
| `release_metadata.json` | 最终本地 commit、验收日志摘要、实际代码与冻结摘要的对应核验 |

实际 CPU 后台 E3 PID 1960170 / Python PID 1960174，E5 PID 1960185 / Python PID 1960187；两项约于北京时间 13:23:09–13:23:13 完成，均 `gpu_executed=false`、`test_read=false`。这些是受限 CPU 验证权重，不可作为正式 6-epoch 实验权重。正式配置仅初始化核验共享参数、读取正常数据元信息，没有训练。

准备时 HEAD 仍为基线 8a8c82e；产物同时记录本次全部实际源码的 SHA-256，避免将待提交实现错误归为旧代码。最终本地 commit 后只补充发布元信息核对，不重跑 GPU。

已修复的真实实现问题：任意顺序/重复历史事件查询在进入要求时序的解析器前先按唯一事件序号排序，解析后恢复请求顺序；流式聚合恢复原实现的自环双端计数；后台包装以函数返回真实子进程退出码；加入跨 TRAIN/VAL/TEST 时间边界与冻结文件一致性校验。开发时 fixture 曾错误地比较两个应独立的私有输出目录，另一个 fixture 原本所有实体都已见，后补真实新端点以确实覆盖缺证据场景；没有删除验收约束。

尚未验证：正式完整 GPU epoch、full-stream 候选规模的耗时/RSS/显存、真实 TEST 指标、不同 seeds 的稳定性及检测收益。

## E. 普通 SSH 启动、监控与安全恢复

以下是**用户明确给予 P5-19 GPU 执行授权后**的命令；本轮没有执行。唯一授权标记是 `GPU_EXECUTION_AUTHORIZATION`，P5-18 授权不继承。没有额外人工审批门禁。

推荐正式输出使用数据盘全新目录。普通 SSH：

```bash
cd /home/yby/mstc/code/orthrus
p519_prod="/mnt/datadisk/yby/mstc/artifacts/p5_19_paired_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir -p "$p519_prod"

GPU_EXECUTION_AUTHORIZATION=1 nohup bash scripts/launch_p5_19_paired_training.sh \
  --dataset THEIA_E3 --physical-gpu-id 0 --seed 0 --epochs 6 --mode paired \
  --output-root "$p519_prod" --include-test \
  > "$p519_prod/e3_launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$p519_prod/e3_launcher.pid"

GPU_EXECUTION_AUTHORIZATION=1 nohup bash scripts/launch_p5_19_paired_training.sh \
  --dataset THEIA_E5 --physical-gpu-id 1 --seed 0 --epochs 6 --mode paired \
  --output-root "$p519_prod" --include-test \
  > "$p519_prod/e5_launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$p519_prod/e5_launcher.pid"
```

两数据集并行，同一进程/GPU 内顺序 A→B→正常 VAL 冻结→A 与 B/C/D TEST 及 B Type 选择补充分析。若授权仅涵盖训练准备后的正式 A/B 训练，省略 `--include-test`，完成后停在 FROZEN_WAITING_EVALUATION。上述 TEST 开关只在所有权重、规则、阈值先冻结后生效。

外层 nohup 只启动 launcher；长期任务由脚本内部再次 nohup 后台托管。**长期任务 PID 是 `<dataset>/launcher/pid`，不是很快结束的 `e*_launcher.pid`。** 脚本自动记录命令、源码 commit、资源快照、包装器和 Python PID、日志、UTC 起止时间、真实退出码；Python 状态记录当前阶段/epoch/每 100 批进度、所处 checkpoint。设置 `CUDA_VISIBLE_DEVICES=1` 后进程内实际设备为 `cuda:0`；物理 GPU0 同样映射为进程 cuda:0，不会第二次使用 cuda:1。

脚本启动前重新检查 GPU compute PIDs、空闲显存、RAM、磁盘、输出冲突，并通过继承的 flock 文件描述符防止本脚本在同一卡上重入。不终止其他任务。flock 不能阻止其他程序在检查后抢占 GPU；启动检查不构成资源预留。

监控示例（E5 将 dataset 替换即可）：

```bash
p519_watch="$p519_prod/THEIA_E3"
cat "$p519_watch/launcher/pid" "$p519_watch/launcher/python_pid"
ps -p "$(cat "$p519_watch/launcher/python_pid")" -o pid,etime,%cpu,%mem,args
tail -n 40 "$p519_watch/launcher/training.log"
cat "$p519_watch/seed_0/status.json"
cat "$p519_watch/seed_0/A/training_manifest.json"
cat "$p519_watch/seed_0/B/training_manifest.json"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi -i 0 -l 5
df -h "$p519_prod"
free -h
```

持续显存监控用 Ctrl-C 停止监控本身。checkpoint 位于 `seed_0/{A,B}/epoch_NNN/checkpoint.pt`；最佳引用位于各 `training_manifest.json`，冻结主 B 文件见 `frozen_evaluation.json` 的 `primary_bcd_checkpoint`。进程消失不能代表成功；必须同时查看：

```bash
cat "$p519_watch/launcher/exit_code"
cat "$p519_watch/seed_0/status.json"
```

只有实际 exit_code=0 且 Python status=PASS、阶段达到期望的 COMPLETE 或 FROZEN_WAITING_EVALUATION 才算成功。无退出码、非零码、FAIL、停留中间阶段都不冒充完成。

失败后保留原目录，检查日志。恢复使用同一代码、数据、Seed 和原始 epochs 预算，`--resume-run` 指向旧 `dataset/seed_0`，输出指向全新根目录。完整 epoch checkpoint 的模型、Adam 和 RNG 恢复；从该 epoch 之后重新 reset/replay；中断在 epoch 内则重做该 epoch，不声称精确从中途批次续跑。未完成第一 epoch 的模型没有可用 checkpoint 时，从新目录重训该模型。若 A 已完成而 B 未开始或尚无完整 epoch receipt，使用同一个 `--resume-run`：A 仅引用旧权重，B 在新目录从头运行，绝不使用未登记的孤立/不完整 checkpoint。示例：

```bash
p519_recovery="/mnt/datadisk/yby/mstc/artifacts/p5_19_recovery_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
GPU_EXECUTION_AUTHORIZATION=1 bash scripts/launch_p5_19_paired_training.sh \
  --dataset THEIA_E3 --physical-gpu-id 0 --seed 0 --epochs 6 --mode paired \
  --resume-run "$p519_prod/THEIA_E3/seed_0" --output-root "$p519_recovery"
```

已经冻结但只需评价时，在新目录运行独立阶段，不再训练：

```bash
p519_eval="/mnt/datadisk/yby/mstc/artifacts/p5_19_eval_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
GPU_EXECUTION_AUTHORIZATION=1 bash scripts/launch_p5_19_paired_training.sh \
  --dataset THEIA_E3 --physical-gpu-id 0 --seed 0 --epochs 6 --mode evaluate \
  --frozen-run "$p519_prod/THEIA_E3/seed_0" --include-test --output-root "$p519_eval"
```

上述启动/监控命令不使用 exit、logout 或 exec 替换/终止用户 SSH 会话；脚本内部 `exec 9>` 仅打开 flock 描述符，不替换 shell。

## F. 科研风险与结论边界

1. RCD 的 InfoNCE 是正常流上的关系条件判别，不是攻击监督分类。它可能主要学习常见关系、节点身份或历史频率捷径；训练损失下降不是检测提升证据。
2. RCD 未必优于结构匹配 A。必须报告 MCC、AP、Recall、FP 和固定告警预算结果，再讨论 D 的互补性，不能只据 Recall 提高宣称有效。
3. P5-18 正常查询 Relation-only 补值比例 E3 22.84%、E5 6.45%，Top10% 节点涉及补值比例 100% / 93.10%。这些是旧有限片段风险证据，不是本轮正式指标。保守补值可能制造误报和 ties；Fusion 回退也不能消除所有排名偏差。
4. A/B 主 checkpoint 选择准则不同，仍有训练目标与选择准则的混杂；B_type_selected 是预定义补充分析，不能事后按 TEST 挑最优版本。
5. TEST 曾被多次参考与分析，所有后续结果继续标记 **EXPLORATORY_CONDITIONAL**，不能宣称独立测试确认。
6. manifest 声明语义特征 train_only；离线全 TRAIN Word2Vec 不证明 TRAIN 内严格逐事件在线语义。复用 TRAIN 时间统计及微批历史也保留各自历史语义限制。记录 manifest、word2vec/preprocess hash 和统计文件摘要，但没有为所有大型缓存重新计算完整文件内容哈希；版本身份还依赖文件大小/mtime 的稳定性。
7. 仅 Seed 0 没有多 seed 方差或显著性依据。Seed 1/2 不自动启动。完整 GPU 内存、正常 VAL 校准内存和全流目录性能尚未证实。

准备验收通过，下一步仅在用户明确授权后启动所列 Seed 0 正式实验。当前没有真实 GPU 训练或真实 TEST 检测结果。
