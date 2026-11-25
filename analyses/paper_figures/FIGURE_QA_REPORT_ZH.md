# MSTC-PIDS 论文图表验收报告

三张论文图及增强版 Table 4 已导出。生成与验收使用现有 Python 环境，计算限于读取档案、汇总指标和排版，绘图进程使用 CPU 与 Agg 后端。

输出目录为 /tmp/orthrus-mstc-phase2-20261122/analyses/paper_figures。

## 交付文件

| 文件 | 字节 | 实际规格 |
| --- | ---: | --- |
| fig2_pareto_efficiency.pdf | 34,203 | 182 × 105 mm，单页矢量 PDF |
| fig2_pareto_efficiency.png | 234,048 | 2,149 × 1,240 px，PNG 元数据 299.999 DPI |
| fig3_tail_forensics.pdf | 30,235 | 182 × 155 mm，单页矢量 PDF |
| fig3_tail_forensics.png | 232,466 | 2,149 × 1,830 px，PNG 元数据 299.999 DPI |
| fig4_ablation_and_sensitivity.pdf | 31,186 | 182 × 144 mm，单页矢量 PDF |
| fig4_ablation_and_sensitivity.png | 245,096 | 2,149 × 1,700 px，PNG 元数据 299.999 DPI |
| table4_enhanced.tex | 5,011 | 13 列、24 条数据行，可替换原 Table 4 |
| generate_paper_figures.py | 49,143 | 独立 Matplotlib 生成脚本 |
| figure_source_data.csv | 107,418 | 195 条图表及补充记录 |
| figure_input_audit.json | 59,448 | 字段、匹配键、数据口径、SHA-256 与验收记录 |
| FIGURE_QA_REPORT_ZH.md | 11,406 | 本报告 |

## Figure 2 · 检测质量、吞吐与峰值推理显存

检测结果使用 Protocol 1（train_only，seed=0）。Native 在 E3 展示 VMaxOnly 和 VMax+KM，两点共享同次运行的吞吐和显存。E5 展示 VMaxOnly。Vanilla MSTC 沿用 VMax+KM。两种基线的实测效率来自归档运行，Native 为六轮训练后的历史 RTX 4090 推理记录。四个 + Ours 骨干的效率来自标准化一轮 benchmark。图脚注明两种计时来源，计时 JSON 的 CPU affinity 与批大小适用于标准化运行。

主图的对数横轴覆盖 500–500,000 events/s。圆面积按 0.035 pt²/MiB 映射峰值推理显存。E3 GraphSAGE、E5 GATv2 的 MCC 未定义，均为 TP=0、FP=0，图中在零线上用浅灰空心标记表示，CSV 的实际 MCC 继续留空。近零点插图使用线性横轴，已定义的小负 MCC 保留原坐标。

| Panel | 标准化记录中的正检出非支配点 | MSTC + Ours MCC / 吞吐 / 显存 |
| --- | --- | --- |
| (a) THEIA_E3 | MSTC + Ours | 0.3705 / 220,773.28 events/s / 866.55 MiB |
| (b) THEIA_E5 | MSTC + Ours | 0.2408 / 161,530.65 events/s / 1,166.60 MiB |

图中仅高亮 MCC 最高的 MSTC + Ours。按吞吐、MCC 最大化与显存最小化，只有标准化计时且 TP 和 MCC 均为正的点参与非支配判断。历史基线用于展示论文的运行时间比较。

### 论文 Table 2 的历史加速比复算

| 数据集 | MSTC 标准化 events/s | Native 历史 events/s | 原始除值 | 一位小数 | 原表 |
| --- | ---: | ---: | ---: | ---: | ---: |
| THEIA_E3 | 220,773.28 | 1,058.40 | 208.591534× | 208.6× | 208.6× |
| THEIA_E5 | 161,530.65 | 942.14 | 171.450793× | 171.5× | 171.4× |

E5 的原始除值为 171.450793×，直接保留一位小数得 171.5×。汇总 JSON 的中间值为 171.45×，再次格式化可复现原表的 171.4×。这两个除值均横跨标准化 MSTC 和 nta_runtime_v3_2_p0_seed0 的历史 Native 计时。若改用检测 CSV 的归档吞吐，E3/E5 分别为 20.01× 和 51.32×，体现的是另外一组计时记录。图中的速度标注采用 Table 2 的出版口径。相对 Native ORTHRUS，MSTC + Ours 的峰值推理显存减少 48.3%（E3）和 30.3%（E5）。

## Figure 3 · 尾峰诊断与反事实

### (a) GT 候选子图峰值

| 数据集 | 骨干 | VAL p99.9 原分 | VAL max 原分 | GT 候选子图数 | 候选最高活跃节点分 / VAL max | 全 TEST 最高 GT 节点分 / VAL max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| THEIA_E3 | GraphSAGE | 5.228 | 11.517 | 1 | 0.847 | 0.884 |
| THEIA_E3 | GATv2 | 8.757 | 12.691 | 1 | 0.826 | 0.826 |
| THEIA_E3 | GraphTransformer | 2.466 | 11.010 | 3 | 0.931 | 1.272 |
| THEIA_E3 | MSTC | 2.800 | 13.660 | 3 | 1.085 | 1.085 |
| THEIA_E5 | GraphSAGE | 7.773 | 17.598 | 0 | N/A | 1.150 |
| THEIA_E5 | GATv2 | 39.871 | 73.254 | 0 | N/A | 0.189 |
| THEIA_E5 | GraphTransformer | 2.482 | 11.267 | 0 | N/A | 1.169 |
| THEIA_E5 | MSTC | 2.008 | 13.757 | 1 | 1.075 | 1.075 |

比值的分子和分母使用同一 loss_type 来源的 AsymAttr 节点分数，VAL p99.9 为原始节点分数。候选子图计数要求至少一个 GT 节点，统计发生在最终告警过滤前。E3/E5 的 MSTC 峰值比 1.085/1.075 均越过 1.05。E3 三个其他骨干各有含 GT 候选，但峰值比均低于 1.05。E5 三个其他骨干的含 GT 候选计数为实测 0，候选峰值比为 N/A。GraphSAGE 与 GraphTransformer 的最高 GT 节点分超过 1.05 倍 VAL max，但这些节点未形成含 GT 的候选子图。

### (b) E5 门控反事实

| 门控 | MSTC TP/FP | MSTC Precision | MSTC MCC | 其他三骨干 TP | VAL 50/50 FP（每骨干） |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA 0.90 | 4/13 | 0.2353 | 0.1168 | 0/0/0 | 0 |
| PA 0.95 | 4/13 | 0.2353 | 0.1168 | 0/0/0 | 0 |
| PA 1.00 | 4/0 | 1.0000 | 0.2408 | 0/0/0 | 0 |
| PA 1.05 | 4/0 | 1.0000 | 0.2408 | 0/0/0 | 0 |
| RobustPA Top2 | 4/13 | 0.2353 | 0.1168 | 0/0/0 | 0 |
| RobustPA Top3 | 4/13 | 0.2353 | 0.1168 | 0/0/0 | 0 |

PA 0.90、0.95 与两种 RobustPA 将 MSTC 的 E5 TEST FP 从 0 增至 13，TP 保持 4，Precision 降至 0.2353，MCC 降至 0.1168。PA 1.00 与冻结的 PA 1.05 在 E5 的记录相同。六种规则在 E5 都未恢复三个其他骨干的 TP，四个骨干每种规则的 VAL 50/50 FP 均为 0。E3 有不同响应，部分已归档反事实恢复了 GraphSAGE 或 GraphTransformer 的 TP，具体记录随 CSV 提供。反事实结果属于 exploratory post-test analysis，结论限于既有测试集。

## Figure 4 · 消融与 P2.1 参数敏感度

### (a–b) 正式消融

| 变体 | E3 MCC | E3 AUPRC | E5 MCC | E5 AUPRC |
| --- | ---: | ---: | ---: | ---: |
| Full Framework | 0.3705 | 0.187357 | 0.2408 | 0.021660 |
| w/o Norm & Drop | 0.3131 | 0.202061 | -1.925e-05 | 0.000625 |
| w/o SemHead | 0.1532 | 0.164947 | N/A | 0.001640 |
| w/o AsymAttr | 0.1739 | 0.042394 | 0.2408 | 0.026263 |
| w/o CoSubgraph | 0.04748 | 0.015066 | 0.1204 | 0.017391 |

E3 全框架 MCC 最高，去除 Norm 与 Cold-Drop 后的 AUPRC 最高。E5 去除 AsymAttr 与全框架的 MCC 相同，AUPRC 由 0.021660 提升至 0.026263。E5 去除 SemHead 的 TP/FP 为 0/0，MCC 维持档案中的 N/A。E5 去除 Norm 与 Cold-Drop 的 MCC 柱顶按四位小数显示 0.0000，柱高和 CSV 仍使用原始负值。w/o AsymAttr 与 w/o CoSubgraph 保留各自预定消融规则，后者使用 VMaxOnly_AsymAttr。

### (c–d) 采样平台及冻结值

- **(c) Hub 阈值。** E3 在 100、120、150 的 TP/FP 为 17/2、MCC 为 0.3590，在 180、200、220 为 18/2、MCC 为 0.3705。E5 在 80 至 300 的全部已采样点为 4/0、MCC 为 0.2408。阴影标出两个数据集同时与冻结点一致的采样范围 180–220，实际采样点为 180、200、220。E3 在 250、300 FP 增至 9，500 时 FP 为 22。E5 在 500 时 FP 为 11。
- **(d) 峰值裕度。** 冻结值为 α=1.05。E3 在 1.00 和 1.02 为 18/7、MCC 0.3314，在 1.05 和 1.08 为 18/2、MCC 0.3705。E5 在 1.00、1.02、1.05 为 4/0、MCC 0.2408，1.08 起 TP/FP=0/0，MCC 为 N/A。E3 在 1.10 与 1.15 也为 N/A。线条只连接有定义的观测。
- **VAL 50/50。** 92 条 dataset 级记录的节点 FP 与子图 FP 均为 0。46 个配对点按「模型版本 × 扫描参数 × 参数取值」计数，P2.1 与 P2.2 各 23 个，每点含 E3/E5。三条扫描各自导出一次同一冻结中心。按实际参数组合去重后有 42 个版本级配置、84 条 dataset 级记录。P2.2 是 label smoothing=0.01 的对照，P2.1 主图使用 0.0。P2.2 中心 E5 为 0/0，MCC 为 N/A。

### 正式锁版回归核对

| 数据集 | TP | FP | Precision | MCC | VAL 50/50 FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| THEIA_E3 | 18 | 2 | 0.9000 | 0.370491 | 0.0 |
| THEIA_E5 | 4 | 0 | 1.0000 | 0.240761 | 0.0 |

以上核心值在正式规格、Full Framework、MSTC + Ours、P2.1 三条扫描的中心点及冻结法医门控中一致。AUROC、AUPRC、Recall 和 F1 在提供这些字段的正式锁版与主图检测源内一致。实验为单 seed，图中仅报告点估计。

## 增强版 Table 4 · 数据适用范围

保留四骨干的 VMax+KM、VMaxOnly 和 + Ours 三行、原表核心指标及 ΔMCC/ΔPrecision，并保留汇总报告中的 ΔAUROC/ΔAUPRC。增量以同骨干同数据集的 Vanilla VMax+KM 为基准。旧表 24 行核心指标与档案值的一致性已按原表精度核查。旧表中有 6 个无定义的 ΔMCC 或 ΔPrecision 显示为数字，新表在 E3 GraphSAGE、E5 GATv2、E5 GraphTransformer 各将这两项记为缺失。VAL p99.9、GT 候选数及峰值比仅有 + Ours 诊断记录。三行 E5 的 GT 候选数为 0，峰值比为缺失。

粗体比较在相同数据集、相同规则内进行，仅用于有定义的 Precision、MCC、AUROC 和 AUPRC。采用 booktabs 和 table*。IEEEtran journal 与 elsarticle 5p 双栏最小稿均用 pdflatex 成功编译，编译日志无版芯溢出或字体警告。核对了 LaTeX 转义、13 列、跨列标题、公式及脚注。

## 输入完整性与出版验收

- 主检测 CSV 有 40 行，敏感度 CSV 有 92 行，两者完整行和记录键均无重复。缺失字段计数、JSON 嵌套字段、实验键和来源路径见审计 JSON。检测 CSV 的 4 条 Native 验证折 FP 和 2 条 Protocol 2 复用效率为空。各项重复的敏感度中心配置按上述计数口径解释。
- 本次重绘使用的 10 个输入文件 SHA-256 与初始清单一致。输出目录之外的 Git 状态与重绘前一致，Table 4 的 LaTeX 哈希也与重绘前一致。完整记录存于 .qa/。
- 源数据共 195 行。检测 CSV 和敏感度 CSV 行号、计时及法医 JSON 指针可回指原值。出图及未出图的效率记录、各面板、Table 4 和对照扫描均可追溯。
- 三份 PDF 为 182 mm 宽单页，嵌入带 Unicode 映射的 DejaVu Serif TrueType 字体，可提取英文文本，PDF 图像对象计数均为 0。三份 PNG 均通过解码并已逐张查看。按 182 mm 宽另渲染了 PDF 预览，逐图复看文字、图例、边界和坐标。
- **Figure 2 视觉 QA 通过。** 两图均使用 500–500,000 events/s 对数横轴。两种基线与四个骨干可辨认。虚线箭头和数值标签相互独立，插图分开展示近零点，空心浅灰标记说明未定义 MCC。 Renderer 检查 47 个文本对象，最小 5.6 pt，无明显文字包围盒碰撞或出界。
- **Figure 3 视觉 QA 通过。** 纵轴上限为 1.42。带 p99.9 前缀的标注高于柱顶并避开 1.05 虚线。E5 三项 N/A 无柱。横排行名含 TEST TP 或 VAL 50/50 FP，数值与规则对齐。 Renderer 检查 73 个文本对象，最小 6 pt，无明显文字包围盒碰撞或出界。
- **Figure 4 视觉 QA 通过。** 易碰撞的柱顶文字分层排放，E5 的 0.0000、N/A 及邻近 AUPRC 可分别读出。轴名使用学术名称及数学符号，180–220 峰值平台与 100–220 采样表现分别标注。 Renderer 检查 77 个文本对象，最小 5.7 pt，无明显文字包围盒碰撞或出界。

生成脚本最近一次执行用时 1.16 秒。从保存本次重绘快照到最终数据核对及视觉复核用时 205.4 秒。
