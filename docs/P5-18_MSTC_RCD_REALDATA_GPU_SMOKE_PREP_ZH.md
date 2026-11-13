# P5-18：MSTC-RCD 真实数据接入、候选诊断与 GPU Smoke 准备

日期：2026-11-13（Asia/Shanghai）；环境：u4090，普通 SSH / VS Code Remote-SSH。

真实 THEIA_E3/E5 正常 TRAIN/VAL 接入成功。两套数据都完成有限 CPU 训练、checkpoint/优化器恢复及三模式正常评分；相关测试 **199 PASS、0 FAIL**，其中新增 23 项含 2 项本机真实缓存集成检查。GPU 专用入口、后台包装和监控命令已经准备，**尚未执行 CUDA**。

按本阶段用户指令，唯一人工执行授权为 **GPU_EXECUTION_AUTHORIZATION**。历史 P5-16/P5-17 报告与状态原样保留，不作为本轮数据读取、CPU 开发或 GPU 准备的阻碍；没有增加其它审批要求。GPU smoke 授权不包含六组完整 A/B 正式训练。

## A. 代码、分支与提交

| 项目 | 记录 |
| --- | --- |
| 仓库 | `/home/yby/mstc/code/orthrus` |
| 分支 | `feat/p5-17-mstc-rcd-v1`，没有新建分支 |
| 起点 Commit | `ce4574f5239a2c8e33cb96c0b722858102b84038` |
| P5-18 代码 Commit | `90b8819ba39499883c24607cfe197219de9917db` |
| 真实验收源码身份 | 上述已提交代码；smoke_result 中 worktree_dirty=false，并记录逐文件 SHA256 |
| 最终报告 Commit | 本报告与默认仅TRAIN分支的补充测试一同本地提交；下方命令取得其最终 SHA，交付回复同时给出完整最终 SHA |
| 工作区 | 起点干净；代码提交后干净；报告提交后再核验 |
| 原基线分支 | `fix/u4090-linux-test-contracts` 仍为 `1aea60061500157a1ddfce0540366c18e7755d61` |
| 远程 | 未执行 git push，没有改写旧分支或删除产物 |

```bash
git rev-parse HEAD
git log -1 --format=%H -- docs/P5-18_MSTC_RCD_REALDATA_GPU_SMOKE_PREP_ZH.md
git status --porcelain=v1
```

变更共 10 个文件：

- 新增 `src/mstc/rcd_realdata.py`：只读 mmap、有限前缀、原字段适配、稀疏事件查表和原始节点 ID 历史存储。
- 新增 `src/mstc/rcd_diagnostics.py`：按关系/事件类别/历史长度/候选数统计，及缺失证据的独立不判定诊断。
- 新增 `scripts/diagnose_mstc_rcd_realdata.py`：纯 CPU 候选诊断入口。
- 新增 `scripts/smoke_mstc_rcd_gpu.py`：仅正常 TRAIN、可选有界正常 VAL 的专用 CPU/CUDA smoke。
- 新增 `scripts/launch_mstc_rcd_gpu_smoke.sh`：nohup、PID、日志、子进程实际退出码保存。
- 新增 `tests/test_p5_18_rcd_realdata.py` 和本中文报告。
- 修改 `src/factory.py`：增加可选 history_node_ids，默认构建路径保留。
- 修改 `src/model.py`：只增加正例编码、候选编码、Head 和 InfoNCE 分项耗时。
- 修改 `src/mstc/rcd_sampler.py`：复用相同真实事件登记逻辑，增加只预热接口与可选观察回调；不改变候选排序、K、mask 或采样版本。

没有改动旧实验报告、正式配置、数据划分、原 checkpoint、analysis 旧结果或 .env.local；没有提交日志、模型权重或大型数据文件。对全部差异进行 diff/语法/保护目录和新增凭证特征检查。

## B. E3/E5 真实数据接入

### 实际数据路径和范围

缓存根目录如下；后续表中窗口名均相对于对应根目录，组合即实际文件全路径。

THEIA_E3：

```text
/mnt/datadisk/yby/mstc/artifacts/u4090_e3/edge_featurization/THEIA_E3/embed_edges/e8f6c7b5c0048fde86b7f306f025a5f1d9711f03e51a5755f5c92667f0820bd3/edge_embeds
```

THEIA_E5：

```text
/mnt/datadisk/yby/mstc/artifacts/u4090_e5/edge_featurization/THEIA_E5/embed_edges/e8f6c7b5c0048fde86b7f306f025a5f1d9711f03e51a5755f5c92667f0820bd3/edge_embeds
```

保持 TRAIN/VAL 定义：E3 TRAIN=graph_2/3/4/5，VAL=graph_9；E5 TRAIN=graph_8/9/10，VAL=graph_11。没有读取 TEST 正文、攻击标签、Ground_Truth 或数据库。

| 数据集/阶段 | 源窗口（相对缓存根） | 读取事件/源窗口事件 |
| --- | --- | --- |
| E3 分布 | `train/2018-04-03 10:02:14.348882872~2018-04-03 10:17:18.001238907.TemporalData.simple` | 9,051/9,051 |
| E3 分布 | `train/2018-04-03 10:17:18.001238907~2018-04-03 10:32:32.001241777.TemporalData.simple` | 3,237/24,508 |
| E3 CPU评分 | `train/2018-04-03 10:02:14.348882872~2018-04-03 10:17:18.001238907.TemporalData.simple` | 4,608/9,051 |
| E3 CPU评分 | `val/2018-04-09 08:46:55.004734360~2018-04-09 09:03:27.001261034.TemporalData.simple` | 176/176 |
| E3 CPU评分 | `val/2018-04-09 09:03:27.001261034~2018-04-09 09:20:17.001345817.TemporalData.simple` | 217/217 |
| E5 分布 | `train/2019-05-08 00:00:01.330026026~2019-05-08 00:15:29.480128372.TemporalData.simple` | 12,288/31,785 |
| E5 CPU评分 | `train/2019-05-08 00:00:01.330026026~2019-05-08 00:15:29.480128372.TemporalData.simple` | 4,608/31,785 |
| E5 CPU评分 | `val/2019-05-11 00:00:00.500131269~2019-05-11 00:15:10.327983579.TemporalData.simple` | 1,024/32,672 |

每个数据集的分布诊断选正常 TRAIN 前 12,288 个连续事件，其中 4,096 个合法预热、8,192 个查询。两种历史条件实际各执行8,192次采样，因此每数据集共16,384次候选查询、8,192个唯一查询事件；预热只登记真实事件，不生成候选。无预热实验在**完全相同的查询事件 ID 4096..12287** 上重置目录。E3 实际涉及两个窗口，E5 在第一个窗口已达到事件预算；未为凑窗口数读取多余正文。

CPU 模型检查各读取 4,608 个 TRAIN 事件，前 4,096 个只预热真实历史，后 512 个进行 8 次、每次 64 事件的受控优化。E3 正常 VAL 共 393 个事件，前 196 个拟合参考/留一，后 197 个仅查询；E5 VAL 取 1,024 个事件，前后各 512。它们是两个互不重叠的正常片段，均不是 TEST。

只扫描正常 TRAIN/VAL 序列化**头部的事件数**以恢复生产 global_event_index：E3 为 194+33=227 个头部，E5 为 249+91=340 个头部。正文只 mmap 并拷贝上述有限行；不调用会扫描全量正文的通用 load_all_datasets。E3 首个 VAL 原始全局偏移为 4,063,357，E5 为 12,385,364，并非用已选 4,608 个 TRAIN 事件伪造偏移。该头部计数不提供未来实体、属性、活跃度或候选合法性信息。

### 字段映射与兼容性

原缓存为可信 PyG TemporalData，只有 src/dst/t/msg：src/dst/t 为 int64，msg 为 float32 的 272 维。复用原 extract_msg_from_data 与 _inject_event_indices：

```text
原 msg = src_type[3] | src_embedding[128] | relation[10] | dst_type[3] | dst_embedding[128]
x_src/x_dst = embedding[128] + node_type[3]，共131维
当前编码 msg = x_src | x_dst，不含当前关系
src_type/dst_type = 原 one-hot 的 argmax，0=subject,1=file,2=netflow
edge_type_index = 原 relation one-hot 的 argmax，零基0..9
源 global_event_index = 所有前置正常窗口事件数 + 原窗口行号
```

检查非负 int64 节点 ID、合法 one-hot、时间非降序、事件索引严格递增、固定属性有限值，并对所选 TRAIN/VAL 中每个节点每个角色的属性逐次精确核对；真实片段均通过，无需重写预处理。

真实节点 ID 可超过 120 万/220 万。直接按最大 ID 构建 dense HistoryStore 会为极小片段分配数 GiB。IndexedHistoryStore 只压缩存储行，查询结果仍恢复原始节点 ID；候选摘要排序仍使用原 ID。事件查表也保留稀疏原始 event ID，不重排为截取片段的新身份。索引仅用于分配/寻址，不把未来节点登记进候选目录或写入图。密集/压缩存储的历史查询、完整模型输出和候选已做精确等价测试。

### 固定语义来源与限制

metadata 来自各根下 `graph_construction/THEIA_Ex/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/dataset_manifest.json`。两者声明 corpus_scope=train_only、word2vec_dim=128；TRAIN/VAL 文件定义符合要求，记录了 Word2Vec 模型哈希。时间尺度统计只读复用各根的 `THEIA_Ex/runs/orthrus/seed_0/metadata/time_statistics.json`。

候选仅在节点首次合法出现后登记相应角色的固定属性。manifest 声明的向量来自**离线完整正常 TRAIN 语料**，这不等于证明 TRAIN 内每个事件时刻已有严格在线词向量。本轮没有回查原始语料或用未来 VAL/TEST 更新向量，也不把此来源限制静默解释为严格逐事件语义因果性。严格在线语义解释如有需要，应作为独立研究条件处理，不能与当前 A/B 混用。

每个选定正文片段记录路径、字节数、mtime、原偏移和所选 src/dst/t/msg 的 SHA256；运行还记录源码 SHA256、Git Commit、脱敏配置和主机版本。没有加载数百 MB 的完整 node_metadata.pkl 或读取标签以完成小诊断。

## C. 真实负候选分布

配置固定：K_train=K_eval=4、temperature=0.2、beta=0.1、seed=0、sampler_version=rcd_sampler_v1。没有根据旧 TEST 调参。以下比例只代表本次有限早期正常前缀，不能外推整个 E3/E5。

### 总体分布

| 数据集/历史 | 查询事件 | 至少1个候选 | K=0/1/2/3/4 | 冷目标 | 新节点参与 | 活跃度桶匹配 | 生成秒/每事件微秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E3 无预热 | 8192 | 78.06% | 1797/49/4/18/6324 | 21.84% | 22.09% | 50.93% | 2.8479s / 347.6μs |
| E3 预热4096 | 8192 | 81.67% | 1502/37/0/0/6653 | 18.33% | 18.38% | 58.82% | 7.8273s / 955.5μs |
| E5 无预热 | 8192 | 78.04% | 1799/16/6/2/6369 | 21.91% | 21.96% | 64.97% | 5.1424s / 627.7μs |
| E5 预热4096 | 8192 | 91.67% | 682/7/6/2/7495 | 8.25% | 8.30% | 81.77% | 8.3541s / 1019.8μs |

所有有效候选的节点类型匹配率、关系/端点角色匹配率均为100%，实际输出正例碰撞数和重复率均为0。没有有效候选的关系匹配率记为“—”，不伪造为100%。耗时包含观察记录开销；逐关系耗时只统计该行候选工作，不含后续真实登记及观察回调。

冷目标指被替换端点在当时前缀出现次数为0；新节点参与指任一端点首次出现，二者不是同一个比例。历史长度在这里为查询前两端的真实前缀出现次数，**不是模型保留的64条历史槽数或24个采样邻居数**。

| 数据集/历史 | 历史出现次数 min/p50/p90/p99/max | 目录节点 起→终 | 目录估算 MiB 起→终 |
| --- | --- | --- | --- |
| E3 无预热 | 0.00/21.00/892.00/1889.17/2053.00 | 0→1830 | 0.0003→2.6158 |
| E3 预热 | 0.00/27.50/895.00/1889.17/2053.00 | 1326→2837 | 1.6498→3.9383 |
| E5 无预热 | 0.00/12.00/767.00/2009.17/2173.00 | 0→1807 | 0.0003→2.2830 |
| E5 预热 | 0.00/17.00/777.00/2009.17/2173.00 | 1296→1978 | 1.5667→2.5067 |

目录占用为 Python 容器和角色固定属性 Tensor 的近似估算，不等于进程 RSS；全程每128个事件记录增长曲线。

### E3 按实际存在的关系统计

| 关系 | N | 无预热覆盖 | 预热覆盖 | 预热K=0/1/2/3/4 | 预热冷目标 | 活跃度匹配 | 候选工作μs/事件 | 预热缺失/不足原因 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CONNECT | 360 | 10.00% | 10.28% | 323/0/0/0/37 | 89.72% | 10.81% | 36.9 | cold_start_target:323 |
| EXECUTE | 21 | 38.10% | 38.10% | 13/0/0/0/8 | 61.90% | 59.38% | 35.3 | cold_start_target:13 |
| OPEN | 3511 | 65.45% | 73.40% | 934/0/0/0/2577 | 26.60% | 72.94% | 1091.5 | cold_start_target:934 |
| READ | 2966 | 99.97% | 100.00% | 0/0/0/0/2966 | 0.00% | 55.82% | 1204.5 | 无 |
| RECVFROM | 361 | 98.89% | 99.17% | 3/0/0/0/358 | 0.83% | 89.87% | 255.6 | cold_start_target:3 |
| RECVMSG | 55 | 89.09% | 98.18% | 1/0/0/0/54 | 1.82% | 6.02% | 60.7 | cold_start_target:1 |
| SENDMSG | 37 | 97.30% | 100.00% | 0/37/0/0/0 | 0.00% | 0.00% | 22.3 | insufficient_type_role_history:37 |
| SENDTO | 413 | 98.31% | 99.76% | 1/0/0/0/412 | 0.24% | 5.16% | 253.9 | cold_start_target:1 |
| WRITE | 241 | 99.59% | 100.00% | 0/0/0/0/241 | 0.00% | 11.83% | 185.6 | 无 |
| CLONE | 227 | 0.00% | 0.00% | 227/0/0/0/0 | 100.00% | — | 6.8 | cold_start_target:227 |

### E5 按实际存在的关系统计

| 关系 | N | 无预热覆盖 | 预热覆盖 | 预热K=0/1/2/3/4 | 预热冷目标 | 活跃度匹配 | 候选工作μs/事件 | 预热缺失/不足原因 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CONNECT | 2 | 0.00% | 0.00% | 2/0/0/0/0 | 100.00% | — | 10.1 | cold_start_target:2 |
| EXECUTE | 272 | 84.56% | 94.49% | 15/0/0/0/257 | 5.51% | 43.68% | 84.6 | cold_start_target:15 |
| OPEN | 3960 | 65.78% | 93.23% | 268/0/0/0/3692 | 6.77% | 87.17% | 1164.3 | cold_start_target:268 |
| READ | 3520 | 99.91% | 99.94% | 2/3/2/0/3513 | 0.03% | 79.39% | 1031.3 | no_visible_type_role_candidate:1, insufficient_type_role_history:5, cold_start_target:1 |
| RECVFROM | 2 | 0.00% | 0.00% | 2/0/0/0/0 | 0.00% | — | 2.6 | no_visible_type_role_candidate:2 |
| RECVMSG | 2 | 0.00% | 0.00% | 2/0/0/0/0 | 0.00% | — | 2.6 | no_visible_type_role_candidate:2 |
| SENDTO | 4 | 75.00% | 100.00% | 0/1/2/1/0 | 0.00% | 0.00% | 35.0 | insufficient_type_role_history:4 |
| WRITE | 42 | 90.48% | 92.86% | 3/3/2/1/33 | 4.76% | 36.62% | 58.3 | insufficient_type_role_history:6, no_visible_type_role_candidate:1, cold_start_target:2 |
| CLONE | 388 | 0.00% | 0.00% | 388/0/0/0/0 | 100.00% | — | 7.0 | cold_start_target:388 |

E5 所选查询片段没有 SENDMSG，不为凑齐类型生成数据。CONNECT 在该 E5 片段仅2次，不能据此估计网络关系整体覆盖率。OPEN/READ 占多数；READ 高覆盖不代表异常排序能力强。CLONE 的目标通常是新生 subject，按现有冷启动规则两套片段均无关系候选；CONNECT/EXECUTE 的冷目标也明显影响覆盖，均保留 mask，未解释为正常低异常。

### 事件类别（合法预热后）

“重复关系/首次关系”按完整有向 `(src,relation,dst)` 是否在此前出现判定；历史短为任一端点此前出现次数<5，属于与三种类别重叠的附加组。

| 数据集 | 类别 | N | 候选覆盖 | 无关系候选比例 |
| --- | --- | --- | --- | --- |
| E3 | 已见两端/重复交互 | 2719 | 100.00% | 0.00% |
| E3 | 已见两端/首次交互 | 3967 | 100.00% | 0.00% |
| E3 | 新节点参与 | 1506 | 0.27% | 99.73% |
| E3 | 短历史（重叠组） | 4553 | 67.01% | 32.99% |
| E5 | 已见两端/重复交互 | 1334 | 100.00% | 0.00% |
| E5 | 已见两端/首次交互 | 6178 | 99.90% | 0.10% |
| E5 | 新节点参与 | 680 | 0.59% | 99.41% |
| E5 | 短历史（重叠组） | 4804 | 85.87% | 14.13% |

缺关系证据主要集中在新节点组；预热改善覆盖，但不能消除新实体带来的缺失。无预热的低覆盖不能直接归因于全流模型能力。预热严格消费同一真实前缀，通过相同事件登记函数及同一微批边界更新图，不构造负例或执行无用 GNN；与真实 forward replay 的状态/输出等价性已测试。

## D. 三模式正常评分与补值风险

### 原始分数与参考

| 指标 | E3 | E5 |
| --- | --- | --- |
| 正常参考/独立正常查询事件 | 196/197 | 512/512 |
| Type原分数范围 | 2.143706..2.382341 | 2.138218..2.364386 |
| 有效Relation原分数范围 | 1.156601..1.944873 | 1.503625..1.873831 |
| 查询Relation原始有效覆盖 | 77.16% | 93.55% |
| 参考各K的样本数 | {'4': 161} | {'4': 423, '3': 3, '1': 5, '2': 1} |
| 参考LOO有效关系比例 | 82.14% | 84.18% |
| 参考LOO fallback | 17.86% | 15.82% |
| 查询Type分层计数/比例 | triplet:89(45.18%), global:108(54.82%) | triplet:467(91.21%), global:27(5.27%), type_pair:18(3.52%) |
| 查询Relation分层计数/比例 | missing_reference_or_candidate:45(22.84%), global:152(77.16%) | missing_reference_or_candidate:33(6.45%), triplet:455(88.87%), global:8(1.56%), type_pair:16(3.12%) |
| 查询Fusion fallback/Relation补值 | 22.84% | 6.45% |
| 补值事件/涉及节点 | 45/52 | 33/37 |
| 保留全部查询节点 | 65 | 288 |

E5 参考 K=2 只有1个样本，不能提供关系校准；K=1/3/4 分组按既有最少参考/LOO规则处理。缺失关系原分数为 None/valid=false，只有有效关系分数接受有限数值检查和校准。正常参考和查询段分离，参考段仍逐事件留一；不允许查询段或标签参与 fit。

### 校准分数与独立节点阈值

| 数据集/模式 | 校准事件 min..max | 正常VAL节点q=.999阈值 | 查询节点数 |
| --- | --- | --- | --- |
| E3 Type | 0.000000..4.184591 | 4.584967 | 65 |
| E3 Relation | 0.000000..5.283204 | 5.283204 | 65 |
| E3 Fusion | 0.000000..3.271079 | 2.740900 | 65 |
| E5 Type | 0.055689..5.433722 | 6.119796 | 288 |
| E5 Relation | 0.000000..6.240276 | 6.240276 | 288 |
| E5 Fusion | 0.055689..4.094345 | 6.119796 | 288 |

每模式分别执行 topk_mean(K=5,include_dst=true)，再由各自正常参考节点分数计算阈值。E5 Type 与 Fusion 数值恰好相等，但代码独立计算，并未复用阈值。小片段 q=.999 仅验证计算链，不代表部署阈值稳定性。权重只经历8个正常小批更新，不能把这些分数当成成熟模型或正式检测指标。

### 补值占据正常高分尾部

保留 P5-17 的 Relation-only 保守补值 `log(N_reference+1)`，没有降阈值、删节点或压低 OPEN/READ。该上界产生的正常高分尾部非常突出：

| 数据集 | 查询补值比例 | 涉及节点 | Top10%节点数 | Type尾部涉及缺证据 | Relation尾部涉及缺证据 | Fusion尾部涉及缺证据 |
| --- | --- | --- | --- | --- | --- | --- |
| E3 | 22.84% | 52/65 | 7 | 71.43% | 100.00% | 85.71% |
| E5 | 6.45% | 37/288 | 29 | 55.17% | 93.10% | 65.52% |

因此 C 的全量高分排名容易由“缺证据”而非关系不兼容主导，尤其不能将该排名作为独立关系检测能力。相同上界会造成大量 ties；本次 Relation 节点超过自身小样本阈值的数量为0，也不能用这个0声称误报问题解决。

Fusion 对每个缺失事件都精确回退 Type，已逐事件断言与 Type 校准分数相同，因而不注入 Relation 的固定异常上界；但其高分尾部仍可能包含缺证据节点，**不能宣称所有正常高分问题已经消除**。本次 E3 Fusion 有2个节点超过其小样本阈值，仅作工程诊断，不报告正式 FP/FPR 或攻击指标。

增加独立 `relation_abstention_diagnostic.json`：保留全部节点行，只用有效关系事件聚合，有关系证据的节点给分，无证据节点 score/prediction=None，显式标记“不判定”，绝不补正常零值。原始保守补值三模式输出全部保留，替代方案没有成为默认，也没有生成覆盖子集上的攻击指标。其节点证据覆盖分别为 E3 86.15%、E5 96.53%；无证据节点仍在输出中。这是供后续比较的缺失处理诊断，不能据此声称全节点独立关系排序完成。

## E. 计算成本、最小适配与 CUDA 风险

两套真实 CPU 模型使用默认64维节点输出、现有共享 GraphTransformer、多尺度[8,8,8]、gated fusion 和 scale embedding。单元测试另含最小构造与合成用例，未用这些替代真实默认维度验证。以下为各8批、512个实际优化事件的单线程 CPU 分项；两个数据集独立进程运行，机器负载和小批计时有噪声，不外推完整训练。

| 成本 | E3 秒 | E5 秒 |
| --- | --- | --- |
| 负候选生成（含目录事务） | 0.359119 | 0.466671 |
| 正例历史编码 | 0.084193 | 0.088679 |
| 去重候选历史编码 | 0.270146 | 0.146393 |
| 关系兼容性Head | 0.002589 | 0.002391 |
| InfoNCE | 0.000826 | 0.000748 |
| 整个forward | 0.741696 | 0.722456 |
| backward | 0.433419 | 0.262410 |
| 批次训练总计 | 1.200902 | 1.008261 |
| CPU路径batch.to开销（非PCIe测量） | 0.000274 | 0.000227 |
| 4096事件目录预热 | 0.019802 | 0.019156 |
| 4096事件真实图提交 | 0.021551 | 0.020362 |
| 正常评分 | 0.522565 | 1.615124 |
| 校准+节点聚合+必要导出 | 0.030281 | 0.079119 |
| 整个受控CPU运行 | 2.706306 | 3.610688 |

进程峰值 RSS：E3 726.84 MiB，E5 716.78 MiB；正文所选唯一节点分别 1500、1491。不把前向分项相加冒充整批成本，也不将 CPU 的 batch.to 耗时称为 GPU 传输性能。

已消除的明显冗余：只预热真实目录/图，不为4,096个预热事件生成负例或重跑完整 GNN；只为选中节点分配历史表；只复制所需正文行；所有评分模式复用同套权重和事件分数。验证证明这些改动不改变候选排序、有效K、真实历史因果性或默认训练目标。sample_batch 的候选规则与P5-17一致，原版本号保留。

主要规模风险仍是按事件遍历类型/角色池并完整排序，池扩大后候选 CPU 成本增加。真实有预热的8,192次查询约需8秒，明显高于冷小片段；当前仅作定位，没有通过减少K、删除输出或更改采样语义伪装加速。

CUDA 实际峰值和吞吐仍未测。潜在问题包括候选属性CPU→GPU搬运、CPU目录瓶颈、额外GNN激活、float64稳定InfoNCE、严格确定性下scatter/索引算子支持，以及恢复模型时同时保留两套参数的峰值。入口对整体 transfer/forward/backward 做显式 CUDA 同步计时，逐模块现有 perf_counter 在 CUDA 下仅为主机提交时间，已在结果中明确标记，不能当作内核耗时。

## F. CPU 测试与真实执行记录

最终命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/yby/mstc/envs/mstc-pids/bin/python -m pytest -q   tests/test_p5_18_rcd_realdata.py tests/test_mstc_rcd.py   tests/test_multiscale_pipeline_integration.py tests/test_history_state.py   tests/test_multiscale_encoder.py tests/test_calibration.py   tests/test_calibration_runner.py tests/test_mstc_evaluation_calibration_adapter.py   tests/test_checkpoint_resume.py
```

结果：**199 PASS、0 FAIL、0 SKIP，5.69秒**；2条为既有PyG依赖弃用警告。新增23项中2项明确运行本机真实E3/E5正常缓存，未用合成替身冒充真实接入。其它新增用例通过小型真实序列化格式fixture精确检查边界和异常情况；P5-17已有55项也全部通过。

| 验证 | 结果/说明 |
| --- | --- |
| E3/E5实际格式、映射、顺序和global ID | PASS，mmap有限前缀，TEST陷阱文件从未打开 |
| 实际THEIA方向 | PASS，保留P5-17十类关系方向测试，真实类型从one-hot解析 |
| 类型、角色、mask、冷启动与固定seed | PASS，观察回调与原规则输出一致 |
| 无未来事件/乱序拒绝 | PASS；未来片段修改不改变过去候选，乱序预热拒绝 |
| 合法预热与无预热比较 | PASS，相同查询event ID，无未来预热 |
| 只预热与完整forward replay等价 | PASS，候选和模型输出精确一致 |
| 稀疏存储不改变原始node ID及模型输出 | PASS，密集/索引历史逐字段及完整输出精确一致 |
| 固定属性来源、非法node ID/one-hot、属性漂移 | PASS，未知语料来源和错误字段不会静默使用 |
| Type/有效Relation有限值、缺失标记 | PASS，真实两套数据CPU smoke均通过 |
| Fusion fallback/校准回退/独立阈值/全节点 | PASS，原模式保留，替代诊断不删未知节点 |
| A/B结构、共享参数初始化、RNG和数据预算接口 | PASS，沿用旧55项并补同一真实格式字段和预算检查 |
| C/D共享B且禁止重复训练 | PASS，P5-17测试保持 |
| GPU入口CPU模式 | PASS，E3/E5 fixture分别运行默认仅TRAIN和可选正常VAL分支；实际两套数据完成TRAIN/VAL；未调用正式流水线 |
| 后台PID、日志、实际失败码 | PASS，使用/bin/false替换解释器验证exit_code=1，绝未启动CUDA |
| 模型及已训练优化器恢复 | PASS，真实两套CPU均逐张量核对 |
| 完整epoch/TEST/CUDA | 均NOT_RUN；checkpoint epoch=0并显式标记is_smoke=true |
| Bash语法与git diff --check | PASS |

修复与适配：源缓存缺少派生类型/关系/global ID，已复用原解析补齐；稀疏大node ID会造成不必要dense历史分配，已用输出精确等价的索引存储解决；首轮 torch.searchsorted 对非连续查询的性能警告通过显式 contiguous 消除。未发现未修复的CPU测试失败。开发时有一次字段探查把PyG迭代误当作键值对，改为显式keys取值后完成定位；未修改数据或降低测试约束。

实际真实运行的最终目录是 `/tmp/p5-18-acceptance`，包含 e3/e5-distribution 的 candidate_summary.json、逐事件CSV，以及 e3/e5-cpu 的 smoke_result.json、脱敏配置、正常参考/查询原分数、三模式校准/节点产物与独立不判定诊断。模型权重和日志只在这些独立临时目录，不提交Git。真实验收记录代码Commit为90b8819且worktree_dirty=false，未覆盖任何正式产物。

可复跑命令（输出目录必须全新）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/yby/mstc/envs/mstc-pids/bin/python scripts/diagnose_mstc_rcd_realdata.py   --dataset THEIA_E3 --query-events 8192 --warmup-events 4096 --max-windows 2   --seed 0 --output /tmp/p5-18-repeat/e3-distribution

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/yby/mstc/envs/mstc-pids/bin/python scripts/smoke_mstc_rcd_gpu.py   --dataset THEIA_E3 --device cpu --score-val --max-windows 2 --max-batches 8   --batch-size 64 --warmup-events 4096 --seed 0 --output /tmp/p5-18-repeat/e3-cpu
```

E5 使用相同命令把 dataset 改为 THEIA_E5、输出改为 e5-*；本轮两套命令均已实际运行。

## G. 授权后的 GPU Smoke 启动与监控

### 已准备的明确范围

当前未获GPU执行授权，代码和命令仅准备，**没有执行下列GPU启动命令**。本机两张RTX4090各24,564MiB，最近只读查询GPU0占40MiB、GPU1占15MiB、利用率均0%。建议先在物理GPU0依次执行E3、E5，各使用CUDA_VISIBLE_DEVICES=0映射为进程cuda:0，避免两项同时争用。

每项默认：seed0、正常TRAIN、最多2个源窗口正文、4096个真实前缀事件只预热、8批×64=最多512个优化事件；只读TRAIN统计与元数据，不完成epoch，不读取TEST，不读取攻击标签。默认不评分VAL；若需GPU正常VAL链，可在独立入口加--score-val，仍只读有限正常VAL，但不在本轮默认启动范围内。

脚本支持 --dataset、--max-windows、--max-batches、--seed、--output、--device cuda，另可设置--batch-size/--warmup-events。记录参数、源码、输入摘要、梯度、mask、更新历史、数值有限性、每批耗时、候选CPU成本、CPU→GPU传输、CUDA峰值和checkpoint恢复。实际CUDA兼容性必须由授权后的运行确认。

### 普通 SSH / VS Code Remote-SSH 命令

下列路径针对当前u4090普通SSH环境；Dev Container/DSW需要匹配其挂载路径和Python环境后再使用，不能照搬不存在的主机路径。

获得用户明确授权后，先启动E3：

```bash
cd /home/yby/mstc/code/orthrus
p518_run_root="/home/yby/mstc/code/orthrus/analysis/p5_18_gpu_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir -p "$p518_run_root"
bash scripts/launch_mstc_rcd_gpu_smoke.sh THEIA_E3 0 "$p518_run_root/e3"
```

包装脚本实际以 `nohup bash -c` 后台运行子任务，重定向到该项的 smoke.log，保存 `$!` 到 pid；子进程包装捕获Python实际退出码并原子写入exit_code，最终返回相同的成功/失败状态。

完整可执行包装已经在 `scripts/launch_mstc_rcd_gpu_smoke.sh` 中，没有占位启动命令。它自动保存外层后台PID和真实子任务退出码，Python执行参数为：

```text
/home/yby/mstc/envs/mstc-pids/bin/python scripts/smoke_mstc_rcd_gpu.py
--dataset THEIA_E3 --device cuda --max-windows 2 --max-batches 8
--batch-size 64 --warmup-events 4096 --seed 0 --output <该运行目录>/results
```

监控：

```bash
cat "$p518_run_root/e3/pid"
ps -p "$(cat "$p518_run_root/e3/pid")" -o pid,etime,%cpu,%mem,args
pgrep -a -P "$(cat "$p518_run_root/e3/pid")"
tail -n 30 "$p518_run_root/e3/smoke.log"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
nvidia-smi -i 0 -l 5
```

最后一条为持续监控，Ctrl-C停止监控，不影响后台任务。PID消失不代表成功；等任务结束，必须同时检查退出码和JSON状态：

```bash
cat "$p518_run_root/e3/exit_code"
/home/yby/mstc/envs/mstc-pids/bin/python -c  'import json,sys; d=json.load(open(sys.argv[1])); print(d["status"], d.get("error"), d.get("peak_gpu_allocated_bytes"))'  "$p518_run_root/e3/results/smoke_result.json"
```

只有exit_code=0且status=PASS才通过；CUDA错误会写FAIL并保留真实非零退出码，不会静默改成CPU或正式训练。

同一次授权若包含两套数据，在E3成功结束后执行E5，无需逐步骤重复询问：

```bash
if [ -f "$p518_run_root/e3/exit_code" ] && [ "$(cat "$p518_run_root/e3/exit_code")" = 0 ]; then
  bash scripts/launch_mstc_rcd_gpu_smoke.sh THEIA_E5 0 "$p518_run_root/e5"
else
  printf '%s
' 'E3尚未成功结束，暂不启动E5；先检查日志和真实退出码。'
fi
```

E5将监控路径替换为e5。所有产物在全新P5-18目录，现有输出一律拒绝覆盖。脚本不通过exit/logout/exec终止用户SSH会话；仅后台子进程正常结束。

### 后续A/B正式实验的技术问题

A/B现有配置的共享编码器、Type Head、TRAIN/VAL、预算和随机初始化保持可比；C/D继续共享B，不重复训练，旧no_time仍不得误作匹配控制。没有发现阻止本轮小规模CPU链运行的字段兼容问题。

仍需关注：真实CUDA算子/显存尚未验；新实体和CLONE关系缺失严重，CONNECT/EXECUTE覆盖依赖事件分布；Relation-only保守上界存在尾部偏差；目录全池排序可能随规模显著增长；语义特征的离线TRAIN来源限制严格在线解释；早期有限片段不代表完整正常流；短VAL阈值不稳定，且尚无攻击排序效果证据。这些是实验解释与工程问题，不另设审批状态。

下一步为用户授权范围内的两套8批GPU smoke。六组正式A/B GPU训练不在本次准备或smoke授权范围内；需要明确扩大GPU执行授权后才运行。没有重新引入历史DATA_GATE/NEXT_TRAINING_GATE作为本阶段阻碍。
