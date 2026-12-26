# CausaLite 双栏论文插图自主规划、CCF-A 规范对标与全量验收报告（共 8 张）

- **生成时间**：`2026-12-25 12:10:58`
- **独立输出目录**：`analyses/paper_figures_causalite/`（零覆盖旧目录，严格只读访问原始数据）
- **运行耗时**：`2.24 s`（纯 CPU `Agg` 后端，`pdf.fonttype = 42`）

## 1. 顶会参考文献库（`references/`）原图实读与视觉参数提炼

本轮在编写任何绘图代码前，实读并渲染分析了 8 篇 CCF-A PIDS 顶会原论文的 27 张真实插图，提炼出 5 条核心规律并固化为全局样式：

| 参考论文（会议） | 实际研读原图 | 提炼并落地的 CCF-A 视觉规范 |
| --- | --- | --- |
| **ORTHRUS** (USENIX Sec'25) | Fig. 1, 4, 5, 6, 7 | 架构图采用纯白底虚线框 + 深炭灰编号标题栏 + 居中白色衬线标题 + 图标下方斜体衬线小注 + 仅对异常分与恶意节点使用正红点睛；单栏柱图 `86 mm` 严格留白、零图内废话。 |
| **KAIROS** (IEEE S&P'24) | Fig. 2 | 架构图三阶段纯白底虚线分块、规范实体图元（圆=Process、方=File、菱形=Netflow）及分段灰度特征条。 |
| **ProvFusion** (IEEE S&P'26) | Fig. 2, 4, 5 | 柔和低饱和科研配色仅施加于小算子模块（不涂满整个阶段大框）；双 y 轴采用颜色绑定的右侧坐标轴标签。 |
| **VELOX** (USENIX Sec'25) | Fig. 4, 5, 11 | 单栏配对柱图采用“深实色 vs 浅色斜线 `///`”；跨全篇锁定同一系统配色；图内仅留图例与精简柱顶数值。 |
| **PIDSMaker** (KDD'26) | Fig. 4, 5, 6 | 帕累托散点图采用跨双栏 1×2/2×3 布局，点旁仅标 1 词同色系统名（无图例、无引线）；分数分布采用对数纵轴阶梯直方图配黑色竖直阈值线；FP 归因采用堆叠柱图。 |
| **MAGIC** (USENIX Sec'24) | Fig. 2, 7 | 消融图采用双 y 轴在紧凑宽度内同步展示准确性与开销/精度权衡，并保证灰度打印可读性。 |
| **FLASH** (IEEE S&P'24) | Fig. 2, 5, 6, 7, 8 | 验证了“单栏塞入 5 模块架构图会导致文字不可读”与“图例贴近柱顶易碰触”的反例，故架构图严格跨双栏，图例全部外置顶栏。 |
| **Theseus** (NDSS'27) | Fig. 1, 2, 4, 5 | 分数分布采用无上右边框的 2-sided L-frame 叠加半透明阶梯直方图（良性绿 vs 恶意红）+ 顶部无框共享单行图例 + 虚线阈值切分。 |

### 固化的全局配色锁定表（全套图统一，色盲与灰度打印安全）
- `CausaLite`：`#1F5A8A`（深钢蓝，全套最深亮度锚点）
- `VELOX`：`#D55E00` · `ORTHRUS`：`#009E73` · `MAGIC`：`#CC79A7` · `NODLINK`：`#E69F00` · `KAIROS`：`#7F7F7F` · `FLASH`：`#56B4E9` · `ThreaTrace`：`#8C564B`

## 2. 前置硬数值断言验收（全部 PASS）

| 断言编号 | 状态 | 实测核验结果 |
| --- | --- | --- |
| `A1_CausaLite_30cells_complete` | PASS | `MCC=0.278558±0.017050, Prec=48.62%, Rec=23.08%, F1=0.3130, TP/FP=547/578 (avg 109.4/115.6), ADP=0.5836±0.0295` |
| `A2_tuned_210_and_baselines` | PASS | `rows=210, non_null=True, T-VELOX=0.097421, D-ORTHRUS=0.051738` |
| `A3_cosource_orthogonality_zero` | PASS | `Direct×Prop 2×2 interaction == 0.000000±0.000000 across all 6 datasets and macro6` |
| `A4_efficiency_s0_exact` | PASS | `events=239492976, wall=253.6874s, agg_tp=944047.5 ev/s, gpu_sum=4.56s, params=63094 (246.5 KiB)` |
| `A5_leakage_macro6_and_cse3` | PASS | `macro6 Val=0.278558 (Prec 48.62%) -> Oracle=0.344217 (Prec 19.18%); CS-E3=-0.000266 -> 0.146328` |
| `A6_final_prop_damping_628_exact` | PASS | `total_added_FP=628 (E3-CLRSCP=596, E3-THEIA=32, other4=0); bins={'1': 0, '2–4': 23, '5–15': 13, '16–50': 0, '>50': 592}; mega_cluster_gt50=592/628 (94.3%)` |

## 3. 自动化三项门控总表（纯净度白名单 + 精确 OBB 零碰撞 + 物理尺寸）

| 图表 | 栏宽与规划尺寸 (mm) | PDF 实测 (mm) | PNG (300 DPI) | 文本数 | 最小字号 | 碰撞 | 截断 | 违禁/长句 | SVG | 结论 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `fig1_arch_orthrus` | `182 × 72` | `182.00 × 72.00` | `2149×850` | 31 | 6.20 pt | 0 | 0 | 0/0 | Yes | **PASS** |
| `fig1_arch_provfusion` | `182 × 72` | `182.00 × 72.00` | `2149×850` | 29 | 6.20 pt | 0 | 0 | 0/0 | Yes | **PASS** |
| `fig2_main_effectiveness` | `86 × 68` | `86.00 × 68.00` | `1015×803` | 51 | 5.80 pt | 0 | 0 | 0/0 | — | **PASS** |
| `fig3_threshold_leakage` | `86 × 74` | `86.00 × 74.00` | `1015×874` | 54 | 5.80 pt | 0 | 0 | 0/0 | — | **PASS** |
| `fig4_ablation_and_cosource` | `182 × 56` | `182.00 × 56.00` | `2149×661` | 52 | 5.85 pt | 0 | 0 | 0/0 | — | **PASS** |
| `fig5_pareto_efficiency` | `182 × 54` | `182.00 × 54.00` | `2149×637` | 37 | 6.15 pt | 0 | 0 | 0/0 | — | **PASS** |
| `fig6_throughput_breakdown` | `86 × 60` | `86.00 × 60.00` | `1015×708` | 25 | 5.85 pt | 0 | 0 | 0/0 | — | **PASS** |
| `fig7_score_distributions` | `86 × 78` | `86.00 × 78.00` | `1015×921` | 35 | 6.20 pt | 0 | 0 | 0/0 | — | **PASS** |

## 4. 自主规划 rationale 与英文 LaTeX `\caption{...}` 建议稿

### Fig. 1 · `fig1_arch_orthrus` & `fig1_arch_provfusion`（跨双栏 `182 × 72 mm`，PDF/PNG/SVG）
- **选型依据**：三阶段 GNN-Free 流水线包含实体语义、多尺度历史、63K MLP 去偏、熟悉度加权、3-hop 佐证、正交双路共源抑制及昼夜两折尺度锚定校准，必须采用跨双栏横向 2.5:1 画幅（对标 ORTHRUS Fig. 1 / ProvFusion Fig. 2）。同时提供高对比黑白正红（ORTHRUS/KAIROS 风格）与纯白底柔和科研配色（ProvFusion 风格）两套可编辑 SVG/PDF 方案。
- **LaTeX Caption 建议**：
```latex
\caption{Overview of the \textsc{CausaLite} three-stage graph-free streaming detection pipeline. Stage~1 extracts static template semantics and multi-scale node histories over 900\,s causal windows for a 63K-parameter multi-relation MLP with prior debiasing. Stage~2 applies edge/node familiarity weighting, 3-hop causal corroboration, and orthogonal direct versus propagated co-source damping. Stage~3 performs diurnal 2-fold tail calibration anchored by the full-validation deployment scale with cold-start fallback emission.}
```

### Fig. 2 · `fig2_main_effectiveness`（单栏 `86 × 68 mm`，2 行共享横轴堆叠）
- **选型依据**：`CausaLite` 同时在严格校准的 `Macro MCC`（`0.279` vs `≤ 0.097`）与无阈值排序指标 `Macro ADP`（`0.584` vs `≤ 0.448`）上全面领先 7 大已发表基线的 Default 与 Tuned 双配置；采用紧凑单栏上下双面板共享系统横轴，用最少版面同时封堵“仅赢在阈值”或“仅赢在排序”的审稿质疑。
- **LaTeX Caption 建议**：
```latex
\caption{Six-dataset, five-seed macro detection effectiveness of \textsc{CausaLite} against seven published PIDS baselines under both tuned (solid) and default (hatched) protocols: (top)~validation-calibrated Macro MCC and (bottom)~threshold-free Macro ADP. \textsc{CausaLite} achieves 0.279 Macro MCC and 0.584 Macro ADP, outperforming all baselines on both metrics.}
```

### Fig. 3 · `fig3_threshold_leakage`（单栏 `86 × 74 mm`，2 行堆叠）
- **选型依据**：上板分 6 集展示 `CausaLite` 严格验证校准 vs 测试集回顾性 Oracle 阈值的差异（直击 `E3-CLRSCP` 由 `0.00` 虚高至 `0.15`）；下板横向展示全部 8 系统在两种口径下的宏均 MCC，并以水平虚线直证 `CausaLite` 严格验证校准（`0.279`）仍显著超越全部外部基线的测试集 Oracle 上界（`≤ 0.165`）。
- **LaTeX Caption 建议**：
```latex
\caption{Impact of test-set threshold leakage comparing strict validation-calibrated thresholds (solid) against retrospective test-oracle thresholds (hatched): (top)~per-dataset MCC of \textsc{CausaLite} (highlighting inflation on E3-CLRSCP from 0.00 to 0.15, while overall micro Precision drops from 48.62\% to 19.18\%) and (bottom)~six-dataset Macro MCC across \textsc{CausaLite} and all seven published baselines under their \emph{tuned} configurations. The dashed line shows that validation-calibrated \textsc{CausaLite} exceeds every tuned baseline's test-oracle MCC.}
```

### Fig. 4 · `fig4_ablation_and_cosource`（跨双栏 `182 × 56 mm`，1×3 面板）
- **选型依据**：横向 3 面板兼顾后端 8 变体、前端 7 变体与终版系统传播共源簇分布；(a)(b) 采用“左轴 `Macro MCC ± std` 柱 + 右轴严格柱心对齐的独立 `Precision (%)` 菱形散点”（仅 Panel (b) 显示共享红色右轴 `[0, 70]`，补齐浅灰虚线横网格）；(c) 直接由终版后端只读 CPU 重放并逐位校验全 30 格告警哈希，按实时簇大小 `m` 精确分箱全部 **`628`** 个去除传播共源抑制后的新增误报（`1: 0`、`2–4: 23`、`5–15: 13`、`16–50: 0`、`>50: 592`，其中 `E3-CLRSCP` Seeds 1–4 占 `596` 个且 `592/596 = 99.3%` 落于 `m > 50`，`E3-THEIA` 占 `32` 个，其余 4 集为 `0`，与 Table IV 终版 `+628 FP` 逐整数严丝合缝）。
- **LaTeX Caption 建议**：
```latex
\caption{Component ablations and co-source mechanism analysis across five seeds: (a)~backend ablation and (b)~frontend ablation reporting six-dataset Macro MCC ($\pm$std, bars) and micro Precision (independent diamonds on the shared right axis); (c)~exact cluster-size $m$ distribution of all 628 passive-file false positives added when removing propagated co-source damping in the final system across all six datasets and five seeds (bins: 0, 23, 13, 0, and 592; comprising 596 on E3-CLRSCP Seeds~1--4 and 32 on E3-THEIA, with 0 on the remaining four datasets), showing that 592/628 (94.3\%, and 592/596 = 99.3\% on E3-CLRSCP) concentrate in mega-clusters ($m > 50$) while singletons ($m = 1$) incur zero damping. Direct and propagated damping act on disjoint candidate sets with exact zero 2$\times$2 interaction ($I = 0.0000$).}
```

### Fig. 5 · `fig5_pareto_efficiency`（跨双栏 `182 × 54 mm`，1×2 帕累托散点）
- **选型依据**：对标 PIDSMaker Fig. 6 跨双栏双面板帕累托图，将 `Runtime (s)` 与 `Memory (GB)` 严格统一为端到端墙钟与宿主峰值 RSS GB 同口径（`CausaLite` `98.8 s` / `5.48 GB` vs 基线 `373–2,220 s` / `9.19–13.52 GB`），消除显存测量口径差异，点旁仅标 1 词同色系统名，干净利落。
- **LaTeX Caption 建议**：
```latex
\caption{Accuracy--efficiency Pareto trade-offs across all eight systems (tuned baselines vs.\ end-to-end \textsc{CausaLite}, top-left is better): (a)~Macro MCC versus mean end-to-end cell runtime (log scale) and (b)~Macro MCC versus mean host peak RSS memory in GB (log scale). \textsc{CausaLite} achieves 0.279 MCC in 98.8\,s and 5.48\,GB RSS, outperforming all graph-based baselines.}
```

### Fig. 6 · `fig6_throughput_breakdown`（单栏 `86 × 60 mm`，2 行共享横轴堆叠）
- **选型依据**：在单栏空间内清晰展现 `CausaLite` 六集在线吞吐（`0.23M–2.33M events/s`，综合 `944k events/s`）与三阶段墙钟占比（`Read & Agg` 斜线填充、`GPU Forward` 仅 `1.2%–6.1%` / 累计 `4.56 s`、`Stream Backend`），直接支撑“计算瓶颈已从神经网络转移出 GPU，图无关前端几乎零开销”的核心论点。
- **LaTeX Caption 建议**：
```latex
\caption{Per-dataset streaming throughput and wall-time stage breakdown of \textsc{CausaLite} (seed~0, 239.5M total events across six datasets): (top)~online throughput in million events/s with the six-dataset aggregate rate (0.94M events/s, dashed) and (bottom)~percentage share of log reading/aggregation, synchronous GPU forward inference (4.56\,s total, 1.2\%--6.1\%), and CPU streaming backend execution.}
```

### Fig. 7 · `fig7_score_distributions`（单栏 `86 × 78 mm`，3 行对数密度阶梯直方图）
- **选型依据**：结合实读 PIDSMaker Fig. 4 与 Theseus Fig. 4–5 的经验规律，相较 1D 点图（高密度良性点严重遮挡），对数纵轴半透明阶梯直方图 + 2-sided L-frame 能最清晰地展现 70 万良性节点与恶意节点的尾部分离，并一针见血地呈现 `E5-THEIA` 去除部署尺度锚定后阈值右漂至 `10.66` 越过全部恶意节点（`0/0` 漏报）的物理机理（来源：`verified_local_qa_cache`，三集告警哈希逐位核验 `EXACT MATCH`）。

| 数据集 (Seed 0) | `CausaLite` 阈值 | `CausaLite` TP/FP | 无锚定阈值 | 无锚定 TP/FP | `alerts_sha256` |
| --- | ---: | --- | ---: | --- | --- |
| `E3-THEIA` | `4.7426` | `48/24` | `4.9522` | `47/22` | EXACT MATCH |
| `E3-CADETS` | `4.2533` | `29/6` | `4.2533` | `29/6` | EXACT MATCH |
| `E5-THEIA` | `5.3025` | `10/4` | `10.6593` | `0/0` | EXACT MATCH |

- **LaTeX Caption 建议**：
```latex
\caption{Log-density anomaly score distributions of benign (green) and malicious (red) evaluation nodes on E3-THEIA, E3-CADETS, and E5-THEIA (seed~0), comparing the deployment-scale-anchored \textsc{CausaLite} threshold (solid) against calibration without the scale anchor (dashed). On E3-CADETS, both threshold lines coincide identically at 4.25 (anchor inactive). On E5-THEIA, removing the scale anchor causes the threshold to drift from 5.30 to 10.66 past all malicious scores, resulting in zero alerts.}
```

## 5. 复现与溯源清单
- 单入口绘图脚本：`analyses/paper_figures_causalite/generate_causalite_figures.py`
- 逐点源数据长表：`analyses/paper_figures_causalite/figure_source_data.csv`
- 输入哈希与 QA 审计 JSON：`analyses/paper_figures_causalite/figure_input_audit.json`
- 本规划与验收报告：`analyses/paper_figures_causalite/FIGURE_PLAN_AND_QA_ZH.md`
