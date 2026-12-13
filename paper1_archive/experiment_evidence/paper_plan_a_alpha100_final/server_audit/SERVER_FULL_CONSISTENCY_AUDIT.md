# MSTC-PIDS 方案 A（`α = 1.00 × val_max`）服务器端全量只读一致性审核报告

- **审计时间（本地）**：2026-12-01
- **审计范围**：
  - 定稿源码仓库：`/tmp/orthrus-mstc-phase2-20261122`（分支 `paper/mstc-plan-a-alpha100-final`，HEAD `d9d3479ecb02144b5f7647e817f6913b694f6241`）
  - 终稿交付目录：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/`
  - 机读源数据目录：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/` 与 `/mnt/datadisk/yby/mstc/main_comparison/`
- **只读与零根盘写入声明**：全程 `CUDA_VISIBLE_DEVICES=""`、`PYTHONDONTWRITEBYTECODE=1`、`TMPDIR=/mnt/datadisk/yby/tmp`，未修改任何源码/配置/表格/图表/Git 状态，未启动任何 GPU 训练或重推理；全部审计脚本与报告仅写入 `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/server_audit/`。
- **配套程序化校验脚本与机读输出**：
  - 校验脚本：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/server_audit/run_full_audit_checks.py`
  - 校验结果 JSON：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/server_audit/audit_checks_output.json`

---

## 0. 总审判定级与需修复项清单

### 总审判定级：**`NEED_MINOR_FIX`**（**0 BLOCKER / 6 MINOR / 8 INFO**）

> **结论解读**：核心科学链路（零泄漏划分隔离、三大创新点源码实现、Tables 1–5 数值与倍率、Figs. 1–5 成品质量及全链零 `Accuracy`）**无任何 `BLOCKER` 级缺陷，论文正文写作可直接启动**；但存在 **6 项 `MINOR` 级工程/元数据/排版小问题**（如 CLI 白名单漏加 `mstc_plan_a_alpha100_final`、`audit_bundle` 注释误写 `LayerNorm`、上游中间 JSON 残留旧版 Sec'25 PIDSMaker 文献行、Fig. 2 VELOX 宿主内存单位 `GB` vs `GiB`、LaTeX `-0.0000` 与宽表 `Overfull \hbox`、分支未提交定稿配置文件），建议在开源发布与投稿定稿前按清单逐项补修。

### 需修复项清单（按 `BLOCKER / MINOR / INFO` 分级）

#### BLOCKER（0 项）
- 无。

#### MINOR（6 项）
| 编号 | 级别 | 位置（`file:line`） | 问题描述与证据 | 修复建议（本轮不执行） |
|---|---|---|---|---|
| **M-1** | `MINOR` | `scripts/run_mstc_phase2_semantic.py:L0072-L0085`, `L0204-L0210`, `L0915`, `L0156-L0212` | `SUPPORTED_OVERLAY_VERSIONS`（`L0072-L0078`）与 `ARTIFACT_ROOT_BY_VERSION`（`L0079-L0085`）缺少 `mstc_plan_a_alpha100_final`。实测调用 `_overlay_version("config/experiments/mstc_plan_a_alpha100_final.yml")` 直接抛出 `ValueError: Unexpected overlay version: mstc_plan_a_alpha100_final`。此外 `L0915` 缓存路由未列入该版本，`L0204` 防泄漏/零标签平滑断言仅针对 `mstc_paper_final_v1`，且 `load_phase2_cfg()` 未解析 YAML 中的 `co_anomaly_head` 配置块。 | 在 `SUPPORTED_OVERLAY_VERSIONS`、`ARTIFACT_ROOT_BY_VERSION`、`L0204` 断言及 `L0915` 缓存路由中添加 `mstc_plan_a_alpha100_final`，并在 `load_phase2_cfg` 或独立评估入口中透传 `co_anomaly_head` 块。 |
| **M-2** | `MINOR` | `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/build_audit_bundle.py:L0045,L0063,L0093,L0158`；`audit_bundle_manifest.json:L0066,L0102,L0162,L0253` | 源码全仓扫描确认 **0 处** `LayerNorm`/`BatchNorm`/`GroupNorm`/`InstanceNorm`/`RMSNorm`；但打包脚本与清单在 `multiscale_encoder.py`、`backbones.py`、`factory.py` 的说明字段中误写 `LayerNorm`（共 6 处命中）。另 `audit_bundle_manifest.json:L0253` 将 `src/factory.py:L0292`（实际为 `FastRecentCausalEncoder`）误标为 `MultiScaleOrthrusEncoder`（实际位于 `L0348`）。*注：终稿 Tables 1–5 与 Figs. 1–5 均无此误写。* | 删除 `build_audit_bundle.py` 中的 `LayerNorm` 字样并将 `src/factory.py:L0292` 更正为 `L0348`，重新生成 `audit_bundle.txt` 与 `audit_bundle_manifest.json`。 |
| **M-3** | `MINOR` | `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/recompute_plan_a_alpha100.py:L0107-L0182`；`plan_a_alpha100_all_tables.json` (`table1_main_comparison.*.group_a_literature_pidsmaker`) | 中间源 JSON 的 `group_a_literature_pidsmaker` 仍保留旧版 USENIX Sec'25 PIDSMaker Tables 4 & 5 数值（如 E3 `NODLINK 24/199k`、`FLASH 3/8.2k`、`KAIROS 2/0`；E5 `NODLINK 36/38k`、`KAIROS 2/23`），而终稿生成器 `build_final_tables.py:L0023-L0038` 已将其覆写为 KDD'26 Table 1 正文数值。因此终稿 `.md/.tex` 完全正确，但机读 JSON 与终稿表存在外部引用源不同步。 | 如计划将 `plan_a_alpha100_all_tables.json` 随开源包一同发布，同步更新 `recompute_plan_a_alpha100.py` 中的 `PIDSMAKER_GROUP_A_REFS` 为 KDD'26 Table 1 值。 |
| **M-4** | `MINOR` | `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/generate_plan_a_figures.py:L0414-L0468`（重点 `L0450`） | Fig. 2 绘图坐标来自 `plan_a_alpha100_all_tables.json`，但文字标注为硬编码字面量；虽全部数值均与表一致，但 `L0450` 将 VELOX E5 宿主内存标为 `43.8 GB RAM`，而 Table 2（`.md:L0062`、`.tex:L0079`）按 `kb/1024^2` 口径记录为 `43.77 GiB`，存在 `GB`/`GiB` 单位标签混用。 | 将 `build_fig2` 标注改为基于 `pts` 动态格式化，并将 `43.8 GB RAM` 统一改为 `43.8 GiB RAM`（或与 Table 2 统一说明换算）。 |
| **M-5** | `MINOR` | `FINAL_TABLES_PLAN_A.md:L0084,101,113-114,117-119,142-143,187-188`；`FINAL_TABLES_PLAN_A.tex:L0012-196`（含 `L114,122,144-145,149-151,173,213`） | ① 本地微负 MCC（`-1e-5` 量级）在四位小数下格式化为 `-0.0000`（`.md` 11 处、`.tex` 9 处，含 `-0.0000 ± 0.0000`）；② `pdflatex` 实编退出码 `0`（零语法错误），但在标准双栏 `article` 页宽下 Tables 1–5 均触发 `Overfull \hbox`（T1 `+202.98pt`、T2 `+13.38pt`、T3 `+16.13pt`、T4 `+3.91pt`、T5 `+91.44pt`）。 | 格式化函数增加 `if abs(f) < 0.5 * 10**(-d): f = 0.0` 消除 `-0.0000`；在正文投稿模板中用 `\resizebox{\textwidth}{!}{...}` 包裹 `tabular`。 |
| **M-6** | `MINOR` | `/tmp/orthrus-mstc-phase2-20261122` (`git status`) | 定稿分支 `paper/mstc-plan-a-alpha100-final`（HEAD `d9d3479`）下，新建的 `config/experiments/mstc_plan_a_alpha100_final.yml`、`analyses/paper_plan_a_final/` 与 `analyses/paper_figures/.qa/` 尚处于未跟踪状态（`??`）。 | 在后续单独提交阶段将其纳入版本控制并打标签（本轮严格只读不操作 Git）。 |

#### INFO（8 项，写作与开源文档须知）
| 编号 | 位置（`file:line`） | 说明 |
|---|---|---|
| **I-1** | `/mnt/datadisk/yby/mstc/main_comparison/local_seeds/evaluate_local_3seed.py:L0133,L0478`；`generate_final_comparison.py:L0128,L0140` | `MSTC-PIDS`、`VELOX`、`ProvFusion` 的 ADP 均严格采用 `node_uuid` 升序打破平局且零 `y_true` 窥探；`Native_ORTHRUS (VMO)` 的存储 ADP 源自 `evaluate_local_3seed.py` 的确定性 `node_id` 升序（同样零 `y_true` 窥探）。经全量 6 个 `test_events_raw.npy` 实算复核：`max \|ADP(node_id) - ADP(node_uuid_asc)\| = 5.11e-9`，`max \|ADP(uuid_asc) - ADP(uuid_desc)\| = 2.80e-9`，**在所有 4 位展示小数上完全一致（差值 0.0000）**。 |
| **I-2** | `src/mstc/metrics.py:L0036-L0039` | 当 `TP=0, FP>0`（`P=0, R=0`）时，`_safe_divide(2*P*R, P+R)` 返回 `NaN`（而非 `0.0`），单种子表渲染为 `—`/`--`；但下游 `agg_ddof1`（`recompute_plan_a_alpha100.py:L0205-L0229`）将非有限值显式转为 `0.0` 并以 `allow_nan=False` 写盘，确保零 `NaN` 污染 3-Seed 均值。 |
| **I-3** | `scripts/run_mstc_phase2_semantic.py:L0519-L0533,L0559,L0597,L0644`；`FROZEN_FRAMEWORK_SPEC_PLAN_A.json` | 源码使用 `AdamW`、`CosineAnnealingLR(T_max=12, eta_min=1e-5)`（每 epoch 末 step）、梯度裁剪 `clip_grad_norm_(max_norm=5.0)`，且 Best-epoch 选点指标为 **VAL `score_phase2` 均值**（`loss_type + 0.25 * loss_fwd`），而非纯 `loss_type`。`FROZEN_FRAMEWORK_SPEC_PLAN_A.json` 未显式记录 `optimizer`、`grad_clip_norm` 与 `best_epoch_metric` 字段，论文实现细节节应据实写明。 |
| **I-4** | `src/mstc/multiscale_encoder.py:L0216-L0224` | 互斥 Cold-Drop 先采样 `hist_drop ~ Bernoulli(0.15)`，再以 `~hist_drop` 屏蔽 `feat_drop ~ Bernoulli(0.25)`，故精确边际概率为 `P(hist_drop)=0.15`、`P(feat_drop)=0.85×0.25=0.2125`、`P(both)=0`。论文公式须与此实现一致。 |
| **I-5** | `src/model.py:L0476-L0496`；`table2_standardized_benchmark.json:L0129,L0146,L0165,L0182` | 论文方法在推理期仅取 `loss_type`（与 `semantic_head` 完全解耦，部署时移除语义头为 0% 推理开销）；但科研评估代码 `MSTCPhase2SemanticOrthrus.forward` 仍执行 `semantic_head` 以记录诊断字段（`loss_fwd`/`fwd_rank`），使标准基准中 `mstc_ours` 推理耗时较 `ablation_wo_semhead` 多约 `3.4%`（E3 `22.544s` vs `21.769s`；E5 `90.417s` vs `87.484s`）。训练期语义头开销实测为 `+5.88%` (E3) / `+4.74%` (E5)，与 Fig. 1 `~5% train` 吻合。 |
| **I-6** | `src/mstc/co_anomaly_head.py:L0451-L0483,L0714`；`config/experiments/mstc_plan_a_alpha100_final.yml:L0055-L0085` | `CoAnomalyDetector.__init__` 共有 **6 项**类默认值与方案 A 冻结 YAML 不同（详见模块 2.6），且 `k_min = 30` 在 `co_anomaly_head.py:L0714` 为硬编码常量，开源 README 须显式提示。 |
| **I-7** | `figures/generate_plan_a_figures.py:L0788-L0805`；`analyses/freeze_v2_2_sensitivity/sensitivity_curves.json` | Fig. 5a 展示的是 E3 Seed 0 能量排名第 1 的 `gtcache` 告警簇（`12 GT / 2 benign`，峰值 `14.8004 = 1.0835× VAL_max` → `1.083×`），而 Table 4 / Fig. 3a 报告的是 E3 全部 3 个含 GT 候选子图的最大峰比（由能量排名第 2 的 `clean` 告警簇达到：`6 GT / 1 benign`，峰值 `14.8236 = 1.0852× VAL_max` → `1.085×`）。两者均 100% 精确，建议在 Fig. 5 图注中加注说明避免审稿人误解。 |
| **I-8** | `FINAL_TABLES_PLAN_A.md:L0061`；`figures/generate_plan_a_figures.py:L0712-L0753` | ① Table 2 中 ORTHRUS E5 `infer_sec = 1261.40 s` 与 `infer_ev_s = 14,161 ev/s` 均为 3-Seed 算术均值（各 Seed：`1996.91s/7314`、`656.19s/22258`、`1131.09s/12912`），因 Jensen 不等式满足 `mean(N/t) > N/mean(t)`；② Fig. 4d 横轴对 8 个 `α` 采样点采用等距索引排布（非严格线性比例）。 |

---

## 1. 四大审核模块逐项核验汇总表

| 模块 | 核验子项 | 判决 | 核心实证（`file:line` / 程序化复核数值） |
|---|---|---|---|
| **模块 1** | 1.1a 零泄漏与 TRAIN/VAL/TEST 隔离 | **PASS** | `phase2_semantic.py:L0451-L0455,L0477-L0500`；`run_mstc_phase2_semantic.py:L0247-L0281,L0369-L0370,L0552,L0588,L0651,L0702,L0710-L0722,L0743-L0754`：`test_opened` 在训练/选点/VAL 冻结与重放期间全程 `False`，仅在 `L0750` 一次性评测打开 TEST 且前置 6 文件 SHA-256 校验。 |
| **模块 1** | 1.1b Best-epoch 选点、LR 调度与梯度裁剪 | **WARN** | `run_mstc_phase2_semantic.py:L0519-L0533,L0559,L0579-L0580,L0597,L0644-L0648`：`AdamW`、`CosineAnnealingLR(T_max=12, eta_min=1e-5)`、`clip_grad_norm_(5.0)`、选点指标为 VAL `score_phase2`（`loss_type + 0.25*loss_fwd`）。超参数与 Spec 一致，但 Spec JSON 漏记 `optimizer/grad_clip/best_epoch_metric`（见 **I-3**）。 |
| **模块 1** | 1.1c 历史状态重置与因果提交边界 | **PASS** | 每 epoch 起始 `model.reset_state()`（`L0546`）；TRAIN→VAL 顺序因果延续（`L0588`）；评测前 `reset_state()` + `_replay_commit_only(("train","val"))`（`L0739-L0745`）；批内先查询 `reference_time_ns=amin` 且严格 `delta>0`（`multiscale_sampler.py:L0256,L0399-L0401`），编码结束后才 `commit_history`（`multiscale_encoder.py:L0239,L0320-L0321`），零批内未来事件泄漏。 |
| **模块 1** | 1.1d 可复现性白名单隐患 | **WARN** | `run_mstc_phase2_semantic.py:L0072-L0085,L0204-L0210,L0915` 漏掉 `mstc_plan_a_alpha100_final`，实测触发 `ValueError`（见 **M-1**）。 |
| **模块 1** | 1.2 `src/mstc/metrics.py` 边界与禁报词 | **PASS** *(带 I-2 说明)* | `metrics.py:L0001-L0109` 零 `Accuracy`；`TP+FP==0` 时 `Prec/F1/MCC` 为 `NaN`，`TP==0,FP>0` 时 `F1` 为 `NaN`（`L0038`）；下游 `agg_ddof1` 用 `finite_or_zero` 兜底且 `allow_nan=False` 写盘，主表零 `NaN` 污染。 |
| **模块 1** | 1.3 `rcd_native.cpp` `history_insert` 等价性 | **PASS** | `rcd_native.cpp:L0728-L0802` vs `history_store.py:L0197-L0360`：时间戳降序、事件 ID 降序、相等键旧记录优先、`side=0/1` 双向方向 `0/1` 与 `candidate_capacity` 截断数学完全等价；40/40 随机压力测试（含并发平局/自环/越界/容量溢出）与 Python `_insert_vectorized` 逐比特一致。 |
| **模块 1** | 1.4 4 系统 ADP 无标签窥探核查 | **PASS** *(带 I-1 说明)* | 4 系统均绝未将 `y_true` 传入排序键。MSTC-PIDS（`recompute_plan_a_alpha100.py:L0296,L0400`）、VELOX（`evaluate_baselines_unified.py:L0210`）、ProvFusion（`L0269`）均严格 `node_uuid` 升序；Native_ORTHRUS（`evaluate_local_3seed.py:L0133`）用 `node_id` 升序，实算与 `node_uuid` 升序最大差仅 `5.11e-9`（4 位小数完全一致）。 |
| **模块 2** | 2.1 静态特征规范化 vs 神经网络归一化 | **WARN** | 源码全仓 `src/ scripts/ config/` 零 `LayerNorm/BatchNorm/GroupNorm/InstanceNorm/RMSNorm`；`Norm` 严格对应 `semantic_normalization.py:L0109-L0250` 正则模板规范化 + `L0374-L0378` L2 单位化 `train_only` W2V。但 `build_audit_bundle.py`/`audit_bundle_manifest.json` 6 处注释误写 `LayerNorm`（见 **M-2**）。 |
| **模块 2** | 2.2 多尺度编码、互斥 Cold-Drop 与端点独立门控 | **PASS** | `multiscale_sampler.py:L0253-L0260,L0451-L0455` + `mstc_rcd_aux.yml:L0025-L0032`（`0<Δt≤Q50`, `Q50<Δt≤Q90`, `Δt>Q90` 无上界，`[8,8,8]`）；`multiscale_encoder.py:L0155` 纯入向聚合；`L0214-L0228` 互斥掩码（`0.15` 与 `0.25` 互斥，仅训练期）；`L0082-L0093,L0280-L0291` `endpoint_independent_gate=True`。 |
| **模块 2** | 2.3 前向条件语义正则与推理零调用 | **PASS** *(带 I-5 说明)* | `mstc_plan_a_alpha100_final.yml:L0023,L0032-L0038`、`phase2_semantic.py:L0224-L0239,L0292-L0355`、`model.py:L0476-L0505`：`bidirectional=False`、`triplet_weight_on_type=False`、`semantic_weight=0.25`、`label_smoothing=0.05`（仅训练期且仅有效类型槽位）、`type_label_smoothing=0.0`、`score_channel="loss_type"` 完全不调用语义头打分。 |
| **模块 2** | 2.4 非对称归因、几何边衰减与 `hourly_rate` | **PASS** | `co_anomaly_head.py:L0079-L0093,L0656-L0663,L0684-L0716,L1334-L1336`：`gamma(v)` 仅作用于 `c_train>0` 的 `file(1)/netflow(2)`（`β=1.0`），`decay_positive_only=True`，$s_{\text{edge}}=\sqrt{\gamma(u)\gamma(v)}s(e)$，`hourly_rate`（`1.0 ev/h`, `k_min=30`）严格在 $s_{\text{edge}}^{\text{val}}$ 上冻结 $\tau_{\text{ev}}$。 |
| **模块 2** | 2.5 Hub 隔离、900s 紧桥接与方案 A 峰值门控 | **PASS** | `co_anomaly_head.py:L1006-L1014,L1080-L1084,L1156-L1235,L1350,L1607,L1635`：`unique_deg > 200` 或客体 `c_train > 1000`；`bridge_max_deg=5`；`bridge_subject_or_unseen_only=True`；UF 900s 非传递跨度硬上限；桥节点永不进入 `V_k^active`；峰值门控为严格大于 `sg_peak > 1.00 * val_max_node_asym_`（非 `>=`）。 |
| **模块 2** | 2.6 类默认值 vs 方案 A YAML 差异盘点 | **PASS** | 完整识别 `CoAnomalyDetector.__init__` 全部 6 项差异参数与 4 项 YAML 扩展键（详见第 3.6 节），可供开源 README 直接引用。 |
| **模块 3** | 3.1 Table 1 逐格核验（`.md`/`.tex`/KDD'26/3-Seed） | **PASS** *(带 M-3 说明)* | 终稿 `.md` 与 `.tex` 数值 100% 一致；10/10 条 KDD'26 PIDSMaker 外部行及换算 `F1` 逐位匹配且无 Sec'25 残留；8/8 组本地 3-Seed Mean±Std 与 Best Seed 逐位匹配 JSON（仅上游中间 JSON 仍存旧 Sec'25 文献行，见 **M-3**）。 |
| **模块 3** | 3.2 Table 2 单卡独享基准与 19 项倍率复算 | **PASS** | `MSTC-PIDS` 严格匹配 `table2_standardized_benchmark.json` 独立子进程独享基准；全部 19 项加速与显存压缩倍率程序化复算最大误差仅 `0.049×`（远低于 `±0.1×` 红线）。 |
| **模块 3** | 3.3 Tables 3–5 & Route 2 附表核验 | **PASS** | Table 3 E3 `w/o SemHead`（`24/19, MCC 0.3369`）、Table 4 6/6 单尺度骨干全 `TP=0` 且 `α=1.00/1.05` 逐比特一致、Table 5 `Protocol 2`（E3 `19/3`, E5 `0/0`）与 `val_top2`、Route 2（`E5_gamma025=0/3`, `E5_gamma050=0/21`）全部深层单元格零偏差、无旧版 `α=1.05` 串行污染。 |
| **模块 3** | 3.4 LaTeX 语法、列数、`booktabs` 与禁报词扫描 | **WARN** | 零 `Accuracy`、零未转义 `_`/`%`、6/6 `tabular` 列数与 `\multicolumn` 100% 匹配、`booktabs` 规范、`pdflatex` 退出码 `0`；存在 `-0.0000` 排版瑕疵及 Tables 1–5 宽表 `Overfull \hbox`（见 **M-5**）。 |
| **模块 4** | 4.1 Figs. 1–5 数据同源性与防污染核查 | **WARN** | Figs. 3/4 严格读取 `fig3_backbone_alpha100.csv`/`fig4_sensitivity_alpha100.csv`；Fig. 2/5 读取定稿 JSON 且无把 `α=1.05` 标为主默认或把 E3 Seed 0 `18/2` 误标为主口径。但 Fig. 2 标注文本为硬编码字面量且 E5 VELOX 误标 `43.8 GB RAM`（Table 2 为 `43.77 GiB`，见 **M-4**）。 |
| **模块 4** | 4.2 Figs. 1–5 视觉要素、SVG 文本扫描与 DPI QA | **PASS** | 5/5 PNG 均为 `300.0 DPI`、`qa_pass=True`、0 越界、0 文字重叠、0 乱码（`\ufffd`）、0 `Accuracy`、0 `LayerNorm/BatchNorm`；Fig. 1 明确 `1.00·max_VAL` 与 Stage-6 纯节点边界；Fig. 2 含 4 系统 + KAIROS 29 GB 越界；Fig. 3 主实线 `1.00×`；Fig. 4d 落实 MCC/Precision 双纵轴 + `1.00/1.05/val_top2`；Fig. 5a `1.083×` 与表 4 `1.085×` 差异已证实为 Rank-1 vs Rank-2 告警簇（见 **I-7**）。 |

---

## 2. 审核模块 1 详查：源码尾部、指标、C++ 原生历史与 ADP

### 2.1 `scripts/run_mstc_phase2_semantic.py`（重点 `L0257–L1040`）
1. **零泄漏与划分隔离**：
   - `Phase2FastHistory.__init__`（`src/mstc/phase2_semantic.py:L0451-L0455`）初始化 `self.test_opened = False`，仅加载 `train` 与 `val`；`split_arrays`（`L0489-L0492`）与 `batches`（`L0497-L0500`）在 `split == "test"` 且 `allow_test=False` 时强制抛出 `PermissionError`；`_load_split("test")` 将 `test_opened` 置为 `True`（`L0477-L0478`）。
   - 训练管线 `_fit_train_clusterer_and_weights`（`scripts/run_mstc_phase2_semantic.py:L0247-L0281`）仅读取 `compact_train.npz`，在 `train_unique_nodes` 上拟合 `SemanticPrototypeClusterer` 与三元组权重。
   - 训练与验证循环（`L0552, L0588`）全程传入 `allow_test=False`；训练结束后断言 `assert not history.test_opened`（`L0651`）；`_freeze_from_val_arrays`（`L0369-L0370`）再次强制拦截 `if history.test_opened: raise RuntimeError(...)`，写入 `"test_read": False`（`L0438`）及 6 份冻结工件 SHA-256（`L0451-L0458`）。
   - 最终评测 `run_frozen_evaluation`（`L0688-L0830`）先校验 `manifest["test_read"] is False`（`L0702`）与全部 6 份文件 SHA-256（`L0710-L0722`），经 `_replay_commit_only(model, history, ("train", "val"), batch_size=8192)`（`L0743`，内部 `allow_test=False`）后断言 `assert not history.test_opened`（`L0745`），最终仅在 `L0750` 一次性以 `allow_test=True` 执行 TEST 推理并断言 `assert history.test_opened`（`L0754`）。**判决：PASS**。
2. **Best-epoch 选点、学习率调度与梯度裁剪**：
   - 优化器：`torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)`（`L0519-L0523`）。
   - 调度器：`CosineAnnealingLR(optimizer, T_max=max(1, eff_epochs), eta_min=1e-5)`（`L0524-L0533`），于每个 epoch 训练结束后执行 `scheduler.step()`（`L0579-L0580`），符合 `FROZEN_FRAMEWORK_SPEC_PLAN_A.json:L0060-L0064`（`num_epochs=12, lr=1e-4, lr_min=1e-5, lr_scheduler="cosine", weight_decay=1e-5`）。
   - 梯度裁剪：`torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)`（`L0559`）。
   - Best-epoch 选点：`L0538, L0597, L0644-L0648` 严格取 VAL 平均 `score_phase2` 最小（`val_p2 < best_val_score`）的 epoch，其中 `score_phase2 = loss_type + 0.25 * loss_fwd`（`src/model.py:L0496`；消融 `use_semantic_head=False` 时退化为 `loss_type`，`L0510`）。
   - 差异记录：`FROZEN_FRAMEWORK_SPEC_PLAN_A.json` 未显式记载 `AdamW`、`grad_clip_norm=5.0` 和 `best_epoch_metric="val_score_phase2"`（见 **I-3**）。**判决：WARN（Spec 细节补充建议）**。
3. **历史状态重置与因果提交边界**：
   - 每 epoch 起始调用 `model.reset_state()`（`L0546` → `self.encoder.reset_state()`，`src/model.py:L0436`）；训练后不重置，直接在同一因果历史状态上运行 VAL（`L0588`）；冻结评测前调用 `model.reset_state()`（`L0739`）再顺序执行 `_replay_commit_only(("train", "val"))`（`L0743`）。
   - 批内因果性：`MultiScaleOrthrusEncoder._forward_phase2` 先执行 `self.neighbor_loader(src, dst, timestamp_ns=t.cpu())`（`src/mstc/multiscale_encoder.py:L0239`），再于全部编码结束后才执行 `self.commit_history(...)`（`L0320-L0321`）；且 `MultiScaleNeighborLoader.__call__` 对每个唯一查询节点取批内最小时间戳 `reduce="amin"`（`src/mstc/multiscale_sampler.py:L0399-L0401`）并过滤 `delta > 0`（`L0256`），严格杜绝任何批内未来或同刻事件泄漏。**判决：PASS**。
4. **可复现性白名单隐患**：
   - `SUPPORTED_OVERLAY_VERSIONS`（`L0072-L0078`）与 `ARTIFACT_ROOT_BY_VERSION`（`L0079-L0085`）仅含 `mstc_phase2_semantic_v1`、`mstc_phase2_1_v1`、`mstc_phase2_2_v1`、`mstc_phase2_2_paper_w2v`、`mstc_paper_final_v1`，漏掉 `mstc_plan_a_alpha100_final`（`config/experiments/mstc_plan_a_alpha100_final.yml:L0001`）。
   - 程序化验证实测：`runner._overlay_version(plan_a_yml)` 抛出 `ValueError: Unexpected overlay version: mstc_plan_a_alpha100_final`。
   - 同步联动点：`L0204-L0210` 的 `type_label_smoothing == 0.0` / `w2v_corpus_scope == 'train_only'` 防呆检查、`L0915` 的 `DEFAULT_PHASE2_1_CACHE_ROOT` 路由、以及 `L0156-L0212` `load_phase2_cfg()` 未解析 `co_anomaly_head` 块（见 **M-1**）。**判决：WARN（MINOR）**。

### 2.2 `src/mstc/metrics.py`（全文件 `L0001–L0109`）
- 数学实现与边界检查：
  - `_safe_divide`（`L0013-L0014`）：分母为 0 返回 `NaN`。
  - `Precision`（`L0036`）、`Recall`（`L0037`）、`F1`（`L0038`）、`MCC`（`L0039`）、`AUROC`（`L0044-L0045`）、`AUPRC`（`L0046-L0047`）公式准确。
  - 程序化边界实测：
    - 全负预测（`TP=0, FP=0, TN=2, FN=2`）：`precision=NaN, recall=0.0, f1=NaN, mcc=NaN, auroc=0.75, auprc=0.8333`。
    - 零命中但有误报（`TP=0, FP=1, TN=1, FN=2`）：`precision=0.0, recall=0.0, f1=NaN, mcc=-0.5774`（因 `L0038` 使用 `2*P*R/(P+R)` 而非 `2*TP/(2*TP+FP+FN)`，导致此时 `F1=NaN` 而非 `0.0`，见 **I-2**）。
  - 主表均值防 `NaN` 污染验证：`recompute_plan_a_alpha100.py:L0205-L0229` 的 `agg_ddof1` 全部经 `finite_or_zero` 转为 `0.0`，`L1600` 以 `allow_nan=False` 写盘；`evaluate_local_3seed.py:L0102-L0111` 与 `evaluate_baselines_unified.py:L0162-L0181` 亦全部转 `0.0`。全文件与主表流零 `Accuracy` 键或字段（`has_accuracy_key=False`）。**判决：PASS**。

### 2.3 `src/mstc/native/rcd_native.cpp`（全文件 `L0001–L0841`，重点 `L0705–L0802`）
- `history_insert_impl`（`L0728-L0802`）逐行核对 `src/mstc/history_store.py:L0197-L0360`：
  - 外层 `for (int side = 0; side < 2; ++side)`（`L0763`）：先插出边（`src`, 邻居 `dst`, 方向 `direction` 默认 `0`），再插入边（`dst`, 邻居 `src`, 方向 `1 - direction` 默认 `1`，`L0795-L0796`），与 `history_store.py:L0216-L0222` 严格一致。
  - 越界/负节点过滤：`static_cast<size_t>(nodes[i]) >= rows`（`L0767-L0768`）等价于 `0 <= node < num_nodes`（`history_store.py:L0265`）。
  - 排序与平局语义：`while (position < count && (time_row[position] > times[i] || (time_row[position] == times[i] && event_row[position] >= ids[i]))) ++position;`（`L0779-L0782`）确保按 `(timestamp desc, event_id desc)` 有序，且相等键时旧记录优先、新记录按 `[side=0, side=1]` 稳定保持原序，与 `history_store.py:L0313-L0317` 稳定基数排序完全等价。
  - 容量截断：`position == capacity` 跳过、`kept = min(count, capacity - 1)` 右移并置 `counts[node] = kept + 1`（`L0783-L0798`），与 `rank_within_node < cap`（`history_store.py:L0327, L0351`）完全等价。
- **程序化等价性压力测试**：启用 `MSTC_RCD_SAMPLER_BACKEND=native` 加载 `_rcd_native.cpython-310-x86_64-linux-gnu.so`，在 `store_direction ∈ {True, False}` × `capacity ∈ {1, 4, 16, 64}` × 5 连续批次（共 **40 组**含大量时间戳/事件 ID 平局、自环、负数/越界节点 ID、显式与默认方向的用例）下，5 个状态张量（`_neighbor_id, _event_id, _timestamp_ns, _count, _direction`）**40/40 逐比特完全一致（0 mismatches）**。**判决：PASS**。

### 2.4 ADP 无标签窥探代码核查（4 系统全覆盖）
- **MSTC-PIDS**：`recompute_plan_a_alpha100.py:L0280-L0344, L0399-L0402, L0553-L0564`：`np.lexsort((tie_rank, -scores, -tier))`，`tie_rank` 为 `node_uuid` 升序排名，`y_true` 绝未进入排序键；全量审计 `max |ADP(uuid)-ADP(node_id)|` 与 `max |ADP(uuid)-ADP(rev_uuid)|` 均在 `plan_a_alpha100_all_tables.json` 留档。
- **VELOX**：`generate_final_comparison.py:L0171` → `evaluate_baselines_unified.py:L0070-L0075, L0209-L0213`：`ref_uuids` 预先按 `node_uuid` 升序排列，`order_asc = np.lexsort((canon_idx, -scores))`，零 `y_true` 传入。
- **ProvFusion**：`generate_final_comparison.py:L0240` → `evaluate_baselines_unified.py:L0268-L0272`：`order_asc = np.lexsort((canon_idx, -mv_score, -vote))`（严格 §5.1.3：`vote_count` 降序 → `max_view_norm_score` 降序 → `node_uuid` 升序），零 `y_true` 传入。
- **ORTHRUS (`Native_ORTHRUS (VMO)`)**：`recompute_plan_a_alpha100.py:L0912` ← `generate_final_comparison.py:L0140` ← `local_3seed_metrics.json` ← `evaluate_local_3seed.py:L0114-L0134, L0478`：`order = np.lexsort((node_ids, -scores))`（确定性 `node_id` 升序，同样**绝未传入 `y_true`**）。
  - 为核实 `node_id` 升序与 `node_uuid` 升序在 ORTHRUS 上是否存在数值差异，本轮只读加载全部 6 个 `test_events_raw.npy` 复算：

| 数据集 | Seed | 存档 ADP (`node_id` 升序) | 复算 ADP (`node_uuid` 升序) | 复算 ADP (`node_uuid` 降序) | `\|nid - uuid_asc\|` | `\|uuid_asc - uuid_desc\|` |
|---|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | 0 | `0.280837728704` | `0.280837723596` | `0.280837720798` | `5.11e-09` | `2.80e-09` |
| THEIA_E3 | 1 | `0.634233940673` | `0.634233940673` | `0.634233940673` | `0.00e+00` | `0.00e+00` |
| THEIA_E3 | 2 | `0.776106105503` | `0.776106105503` | `0.776106105503` | `2.22e-16` | `2.22e-16` |
| THEIA_E5 | 0 | `0.222176065412` | `0.222176065412` | `0.222176065412` | `5.55e-17` | `2.78e-17` |
| THEIA_E5 | 1 | `0.222176065412` | `0.222176065412` | `0.222176065412` | `0.00e+00` | `0.00e+00` |
| THEIA_E5 | 2 | `0.095191938428` | `0.095191938428` | `0.095191938428` | `2.78e-17` | `0.00e+00` |

  - 结论：所有 4 个系统 100% 无标签窥探，且 ORTHRUS `node_id` vs `node_uuid` 平局打破在全部 4 位报告小数上零影响（最大差 `5.11e-9`）。**判决：PASS**（口径溯源见 **I-1**）。

---

## 3. 审核模块 2 详查：三大创新点源码 ↔ 规格 / YAML 一致性

1. **静态特征规范化 vs 神经网络归一化**：
   - `ablation_wo_norm_colddrop.yml` + `--no-normalization`（`run_mstc_phase2_semantic.py:L0845, L0931` → `semantic_normalization.py:L0416, L0439-L0441`）证实 `Norm` 严格对应正则实体模板规范化（`L0109-L0250`）与 L2 单位化 `train_only` Word2Vec（`L0374-L0378`, `L0532-L0581`, 拼接 3 维类型 one-hot 成 67 维 `L0604-L0606`）。
   - 全仓扫描 `src/`、`scripts/`、`config/`：`LayerNorm | BatchNorm | GroupNorm | InstanceNorm | RMSNorm` 命中 **0 处**。
   - **发现缺陷（M-2）**：`build_audit_bundle.py:L0045, L0063, L0093` 与 `audit_bundle_manifest.json:L0066, L0102, L0162` 误写 `LayerNorm`；终稿 Tables 1–5 与 Figs. 1–5 均无此误写。
2. **多尺度编码与互斥 Cold-Drop**：
   - 三尺度边界由 `mstc_rcd_aux.yml:L0025-L0032`（`scale_quantiles=[0.5, 0.9, 0.99]`, `neighbor_budgets=[8, 8, 8]`, `candidate_capacity=64`, `fusion=gated`, `use_scale_embedding=true`, `gate_hidden_dim=64`）经 `src/factory.py:L0310-L0332` 传入 `MultiScaleNeighborLoader`：`short` 为 `0 < Δt <= Q50`、`medium` 为 `Q50 < Δt <= Q90`、`long` 为 `Δt > Q90` 无上界（`multiscale_sampler.py:L0255-L0260, L0451-L0455`）。
   - 互斥 Cold-Drop：`multiscale_encoder.py:L0214-L0228, L0275-L0278` 仅在 `self.training` 下生效，`history_drop_prob=0.15` 与 `node_dropout=0.25` 严格互斥（`feat_drop = feat_drop & (~hist_drop)`，见 **I-4**）。
   - 纯入向聚合：`hist_edge_index = torch.stack((local_nbr, local_q_edge), dim=0)`（`multiscale_encoder.py:L0155`）。
   - 端点独立门控：`endpoint_independent_gate=True`（`mstc_plan_a_alpha100_final.yml:L0045`、`FROZEN_FRAMEWORK_SPEC_PLAN_A.json:L0081`）构建独立的 `src_gate_mlp` / `dst_gate_mlp`（`multiscale_encoder.py:L0082-L0093, L0280-L0291`），空历史回退至 `current_src_out` / `current_dst_out`（`L0316-L0317`）。
3. **前向条件语义正则**：
   - `bidirectional=False`（`yml:L0032`、`spec:L0076`、`phase2_semantic.py:L0292-L0307, L0352-L0355`）、`triplet_weight_on_type=False`（`yml:L0038`、`spec:L0080`、`model.py:L0500-L0505`）、`semantic_weight=0.25`（`yml:L0034`、`spec:L0077`）、`label_smoothing=0.05`（`yml:L0033`、`spec:L0078`、`_masked_cross_entropy` `phase2_semantic.py:L0224-L0239, L0342` 仅训练期且仅对 `valid_mask` 有效类型槽位平滑）、`type_label_smoothing=0.0`（`yml:L0023`、`spec:L0028,L0079`、`model.py:L0478-L0481`）。
   - 推理期 `score_channel="loss_type"`（`yml:L0056`、`spec:L0029,L0090`、`recompute_plan_a_alpha100.py:L0454,L0458`）完全不调用语义头打分（科研评测日志开销见 **I-5**）。
4. **非对称归因（AsymAttr）与双端点几何边衰减**：
   - `gamma(v)`（`co_anomaly_head.py:L0656-L0663`）：仅当 `((nts == 1) | (nts == 2)) & (train_counts > 0)` 时计算 `1 / (1 + beta * log1p(c_train))`（`β=1.0`），`subject(0)` 与未见客体（`c_train == 0`）恒为 `1.0`。
   - `decay_positive_only=True`（`L0079-L0093`）：仅衰减 `s > 0`。
   - 双端点几何边衰减（`L0684-L0695`）：`w_edge = np.sqrt(g_src * g_dst)` 作用于正向边分。
   - 验证集 `hourly_rate`（`1.0 ev/h`, `k_min=30`）冻结 $\tau_{\text{ev}}$：`fit_val` 在 `val_edge_sc = _compute_edge_scores(sc, g_src, g_dst)` 上调用 `_compute_val_threshold`（`L0707-L0716, L1334-L1336`），`k_val = max(1, min(n-1, max(30, round(1.0 * val_hours))))`。
5. **Hub 隔离、900s 紧桥接与方案 A 峰值门控**：
   - 无监督全划分无向唯一邻居度（不含自环，`compute_unique_neighbor_degrees` `L0127-L0176`）：`is_deg_hub = full_deg > 200`（`L1007`）；被动客体 `is_train_pub_hub = ((nts==1)|(nts==2)) & (node_train_counts > 1000)`（`L1006`）。
   - 紧桥接准入：`~node_is_hub & (full_deg <= 5) & ((nts == 0) | (node_train_counts == 0))`（`L1010-L1014`）。
   - Union-Find 900s 非传递跨度硬上限：`if (new_max - new_min) > max_span_ticks: return False`（`L1080-L1084`，`window_seconds=900.0`, `max_component_span_sec=900.0`）。
   - 桥节点绝不进入 `V_k^active`：`comp_edges` 仅汇总种子边索引（`L1158-L1164`），`active_nodes` 仅取种子边端点中 `max_attr > tau_ev` 者（`L1188-L1235`）。
   - 方案 A 峰值门控不等式：`val_peak_anchor_threshold_asym_ = 1.00 * val_max_node_asym_`（`L1350`），判定式 `alert_pa = 1 if sg_peak > tau_high_pa else 0`（`L1635`，严格 **`>`**，非 `>=`；与 `recompute_plan_a_alpha100.py:L0673` 完全一致）。
6. **`CoAnomalyDetector.__init__` 类默认值 vs 方案 A 冻结 YAML 差异全盘点**：

| 参数名 | `CoAnomalyDetector.__init__` 默认值（`co_anomaly_head.py`） | 方案 A 冻结 YAML（`mstc_plan_a_alpha100_final.yml`） | 差异性质 |
|---|---|---|---|
| `bridge_max_deg` | `50`（`L0464`） | **`5`**（`L0067`） | 必须覆写 |
| `threshold_mode` | `"quantile"`（`L0469`） | **`"hourly_rate"`**（`L0073`） | 必须覆写 |
| `val_events_per_hour` | `15.0`（`L0470`） | **`1.0`**（`L0074`） | 必须覆写 |
| `hub_degree_threshold` | `500`（`L0474`） | **`200`**（`L0078`） | 必须覆写 |
| `subgraph_gating_mode` | `"kmeans"`（`L0480`） | **`"peak_anchor_asym"`**（`L0081`） | 必须覆写 |
| `peak_anchor_alpha` | `1.05`（`L0481`） | **`1.00`**（`L0082`） | 必须覆写 |
| *(非构造参数 YAML 键)* `score_channel`, `k_min`, `sensitivity_alpha_ref`, `robust_anchor_ref` | 不在 `__init__` 签名中（`k_min=30` 硬编码于 `L0714`） | `loss_type`, `30`, `1.05`, `val_top2`（`L0056,L0075,L0083-L0084`） | 调用层 / 常量 / 文档元数据 |
| *(未在 `co_anomaly_head` 块显式列出的默认一致项)* `topk`, `kmeans_top_K`, `kmeans_energy_transform` | `5`, `20`, `"raw"`（`L0477-L0479`） | `topk`/`kmeans_top_K` 在 `orthrus_head` 块（`L0048-L0049`），`raw` 在 Spec JSON（`L0123`） | 与默认值一致 |

---

## 4. 审核模块 3 详查：终稿 Tables 1–5（`.md` & `.tex`）程序化交叉校验

由只读校验脚本 `run_full_audit_checks.py` 对 `FINAL_TABLES_PLAN_A.md`、`FINAL_TABLES_PLAN_A.tex` 与 `plan_a_alpha100_all_tables.json`、`table2_standardized_benchmark.json`、`local_3seed_metrics.json` 执行全量逐格比对：

1. **Table 1 逐格核验**：
   - `.md` 与 `.tex` 全部重叠单元格逐位一致（`issues = []`，`deep_cell_mismatches = []`）。
   - Group A 5 个外部基线严格匹配 **PIDSMaker (KDD'26) Table 1** 原文值与 `2*TP/(2*TP+FP+FN)` 换算 `F1`，无旧版 USENIX Sec'25 残留：
     - E3（118 GT）：`THREATRACE 118/701k (0.0003*)`、`NODLINK 94/445k (0.0004*)`、`MAGIC 74/196k (0.0008*)`、`FLASH 3/8k (0.0007*)`、`KAIROS 2/337 (0.0088*)` — 5/5 `ok_f1=ok_md=ok_tex=True`。
     - E5（69 GT）：`THREATRACE 64/722k (0.0002*)`、`NODLINK 57/273k (0.0004*)`、`MAGIC 68/445k (0.0003*)`、`FLASH 31/311k (0.0002*)`、`KAIROS 2/15 (0.0465*)` — 5/5 `ok_f1=ok_md=ok_tex=True`。
     - *上游提醒*：`plan_a_alpha100_all_tables.json` 中 `group_a_literature_pidsmaker` 仍保留旧版 USENIX Sec'25 行（见 **M-3**），终稿表通过 `build_final_tables.py` 覆写为 KDD'26。
   - 本地 4 系统（ORTHRUS、VELOX、MSTC-PIDS `α=1.00`、ProvFusion）在 E3/E5 上的 3-Seed Mean±Std 与 Best Seed 全部 **8/8 逐位一致**（E3 MSTC-PIDS：`11.67±10.12 / 3.00±3.61, MCC 0.2301±0.1998`, Best Seed 2 `17/2, MCC 0.3590`；E5 MSTC-PIDS：`1.33±2.31 / 8.67±15.01, MCC 0.0802±0.1390`, Best Seed 0 `4/0, MCC 0.2408`）。
2. **Table 2 单卡独享基准与 19 项倍率程序化复算**：
   - `MSTC-PIDS` 逐字段精准匹配 `table2_standardized_benchmark.json`（`gpu_id=0` 独享、`core_mask=0-7,16-23`、`bs=2048`）：E3 `22.544 s / 220,773.28 ev/s / Train Alloc 901.44 / Eval Alloc 866.55 / Resv 960/902 MiB`；E5 `90.417 s / 161,530.65 ev/s / Train Alloc 1623.85 / Eval Alloc 1166.60 / Resv 1720/1182 MiB`。
   - 全部 19 项加速与显存压缩倍率精确复算（阈值 `±0.1×`，实测最大差 `0.0491×`，**19/19 PASS**）：

| 比较项 | 终稿标称 | 程序化精确复算 | 偏差 | 判决 |
|---|---:|---:|---:|---|
| E5 MSTC vs ProvFusion — Train Alloc | `8.0×` | `8.0376×` | `0.0376×` | PASS |
| E5 MSTC vs ProvFusion — Eval Alloc | `11.2×` | `11.1879×` | `0.0121×` | PASS |
| E5 MSTC vs ProvFusion — Train Resv | `11.8×` | `11.8465×` | `0.0465×` | PASS |
| E5 MSTC vs ProvFusion — Eval Resv | `17.2×` | `17.2386×` | `0.0386×` | PASS |
| E5 MSTC vs ProvFusion — 推理吞吐 | `1.3×` | `1.2841×` | `0.0159×` | PASS |
| E3 MSTC vs ProvFusion — Train Alloc / Eval Alloc | `4.6× / 4.8×` | `4.5796× / 4.7639×` | `≤0.0361×` | PASS |
| E3 MSTC vs ProvFusion — Train Resv / Eval Resv | `6.6× / 7.0×` | `6.5563× / 6.9778×` | `≤0.0437×` | PASS |
| E3 MSTC vs ProvFusion — 推理吞吐 | `2.0×` | `1.9918×` | `0.0082×` | PASS |
| MSTC vs ORTHRUS — E3 / E5 推理吞吐（E5 墙钟比） | `6.8× / 11.4× (14.0×)` | `6.8413× / 11.4065× (13.9509×)` | `≤0.0491×` | PASS |
| MSTC vs ORTHRUS — E3 / E5 Eval Alloc | `3.1× / 3.5×` | `3.0863× / 3.4573×` | `≤0.0427×` | PASS |
| MSTC vs VELOX — E3 / E5 Eval Alloc | `5.9× / 2.4×` | `5.8607× / 2.4331×` | `≤0.0393×` | PASS |
| MSTC vs VELOX — E3 / E5 含落盘墙钟吞吐 | `1.5× / 1.4×` | `1.5362× / 1.4457×` | `≤0.0457×` | PASS |

3. **Tables 3–5 & Route 2 附表全量深层核验**：
   - Table 3：E3 留一法 `w/o SemHead` = `24/19, Prec 0.5581, MCC 0.3369, AUROC 0.7323, AUPRC 0.1649`（相对 Full `18/7, Prec 0.7200, MCC 0.3314` 误报 `2.71×`、Prec `-16.19 pp`、AUROC `-0.1271`、AUPRC 展示值差 `-0.0225` / 未舍入差 `-0.0224`），E5 `w/o SemHead` = `0/0`，逐格匹配。
   - Table 4：6/6 单尺度骨干（GraphSAGE/GATv2/GraphTransformer × E3/E5）在 `α=1.00` 下全为 `TP=0`，且与 `α=1.05` 逐比特完全相同（E3: `0/0, 0/3, 0/8`；E5: `0/44, 0/0, 0/7`）。
   - Table 5：`Protocol 2`（E3 `19/3, Prec 0.8636, MCC 0.3729`；E5 `0/0`）、`val_top2`（E3 3-Seed `21.33±3.79 / 7.67±1.15, MCC 0.3635±0.0398`；E5 `1.33±2.31 / 17.00±17.52, MCC 0.0359±0.0622`）及全部 hub/bridge 扫描行在 `.md` 与 `.tex`（精简行子集）中均逐位匹配，无旧版 `α=1.05` 串行污染。
   - Route 2 附表：`E3_gamma025 = 24/9`、`E3_gamma050 = 24/25`、`E5_gamma025 = 0/3`、`E5_gamma050 = 0/21`（全 4 项 `FAIL`），逐位一致。
4. **LaTeX 语法、列数与禁报词扫描**：
   - `.md` 与 `.tex` 全文扫描 `accuracy`（不区分大小写）：**0 命中**。
   - 6 张 `tabular`（列数分别为 `11, 9, 12, 12, 9, 10`）全部行及 `\multicolumn` 列数匹配：**0 错误**；非数学环境未转义 `_`/`%`：**0 错误**；`booktabs`（`6 \toprule / 13 \midrule / 6 \bottomrule`）配对完整；`pdflatex` 实编退出码 **`0`**。
   - 排版提示：Tables 1–5 在默认 `article` 页宽存在 `Overfull \hbox`（需 `\resizebox`），且局部微负 MCC 存在 `-0.0000` 字样（见 **M-5**）。

---

## 5. 审核模块 4 详查：终稿 Figs. 1–5 源码与成品一致性审核

1. **数据同源性与旧口径防污染校验**：
   - Fig. 1：架构示意图，顶部校准框与 Stage 3 门控均已更新为 `Plan A`（`τ_high = 1.00 · max_VAL s_asym`、`peak > 1.00 · max_VAL s_asym`），右侧独立绿框显式标注 `Stage-6 Output / Pure Node-Level Detection Boundary / (No Stage-7 attack-chain tracing)`。
   - Fig. 2：坐标直接读取 `plan_a_alpha100_all_tables.json`，包含全部 4 个同硬件 RTX 4090 实测系统（MSTC-PIDS `α=1.00`、ORTHRUS、VELOX、ProvFusion Group B FP32）及 `RTX 4090 24 GB` 红虚线与 `KAIROS† 29 GB (OOM)` 越界参考点。所有标注数值与 Table 1/2 逐位核对一致，仅 E5 VELOX 标注 `43.8 GB RAM` 存在 `GB/GiB` 单位标签偏差（见 **M-4**）。
   - Fig. 3：直接读取 `fig3_backbone_alpha100.csv`；Panel (a) 主实线为橙红色 `Plan A Gate (1.00×)`，灰色虚线为 `Margin Ref (1.05×)`；Panel (b) 高亮 `PA 1.00 (Plan A)` 且全 3 单尺度 GNN 均为 `0`。
   - Fig. 4：直接读取 `fig4_sensitivity_alpha100.csv`；Panel (a)/(b) 展示 E3/E5 `α=1.00` 消融柱状图（含 E3 `w/o SemHead` `0.34 / 0.56`）；Panel (c1)/(c2) 展示 `τ_deg` 与 `d_br` 稳态平台；Panel (d) 落实左轴 `3-Seed Mean MCC` + 右轴 `3-Seed Mean Precision` 双纵轴，清晰标出 `Plan A (1.00*)`、`Ref 1.05` 与菱形 `top2 (val_top2)`。
   - Fig. 5：从 `plan_a_alpha100_all_tables.json` 注入 Plan A `α=1.00` 指标（E3 Seed 0 `72.0% · 18 TP / 7 FP`、E5 Seed 0 `100.0% · 4 TP / 0 FP`），底注写明 `Plan A gating (α = 1.00 × VAL_max, ...; E3 Best Seed 2 reaches 89.5% precision, 17 TP / 2 FP)`，零 `18/2` 误标为主口径。Panel (a) 所示 `1.083×`（Rank-1 `gtcache` 簇峰值 `14.8004`）与 Table 4/Fig. 3a `1.085×`（Rank-2 `clean` 簇峰值 `14.8236`）均经程序核实精确无误（见 **I-7**）。
2. **全图 PNG / SVG / PDF 元数据与 SVG 全文本扫描汇总**（经 `run_full_audit_checks.py` 与人工阅图双重核查）：

| 图号 | 文件名（stem） | PNG 分辨率 (px) | DPI | PNG / SVG / PDF 大小 | SVG 文本节点 | `Accuracy` / `LayerNorm` / 乱码 / 旧 `18/2` | `figures_qa_report.json` 状态 |
|---|---|---:|---:|---|---:|---|---|
| **Fig. 1** | `fig1_framework_architecture` | `2333 × 1900` | `300.0` | `495.4 KB / 30.1 KB / 43.0 KB` | 71 | `0 / 0 / 0 / 0` | **PASS**（min `6.9 pt`, 0 越界, 0 重叠） |
| **Fig. 2** | `fig2_pareto_efficiency` | `2220 × 1155` | `300.0` | `355.9 KB / 45.5 KB / 34.6 KB` | 64 | `0 / 0 / 0 / 0` | **PASS**（min `6.3 pt`, 0 越界, 0 重叠） |
| **Fig. 3** | `fig3_tail_forensics` | `2160 × 1860` | `300.0` | `295.9 KB / 36.3 KB / 35.3 KB` | 91 | `0 / 0 / 0 / 0` | **PASS**（min `5.9 pt`, 0 越界, 0 重叠） |
| **Fig. 4** | `fig4_ablation_and_sensitivity` | `2220 × 1800` | `300.0` | `307.2 KB / 66.7 KB / 34.6 KB` | 104 | `0 / 0 / 0 / 0` | **PASS**（min `5.9 pt`, 0 越界, 0 重叠） |
| **Fig. 5** | `fig5_case_study_subgraphs` | `3570 × 1590` | `300.0` | `507.7 KB / 31.3 KB / 38.7 KB` | 59 | `0 / 0 / 0 / 0` | **PASS**（min `7.1 pt`, 0 越界, 0 重叠） |

---

## 6. 只读完整性与磁盘终检

- **`audit_bundle.txt` 与 17 份源码 SHA-256 核验**：`bundle_sha_match = True`，17/17 源文件 SHA-256 零变动。
- **`readonly_audit.py verify`（6 个保护区全量核验）**：
  - `/tmp/orthrus-nta-p0-20261120`：`726 files intact, manifests identical`
  - `/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_p0_seed0`：`277 files intact, manifests identical`
  - `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_v1`：`80 files intact, manifests identical`
  - `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1`：`82 files intact, manifests identical`
  - `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_2_v1`：`58 files intact, manifests identical`
  - `/mnt/datadisk/yby/mstc/artifacts/mstc_paper_dual_protocol_v1`：`78 files intact, manifests identical`
- **Git 状态与磁盘校验**：详见本轮终检命令输出（冻结分支与根盘零污染，仅在 `/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/server_audit/` 产生本审计报告与只读校验脚本/输出）。
