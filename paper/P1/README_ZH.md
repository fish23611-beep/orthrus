# CausaLite

[English](README.md) · [中文](README_ZH.md) · [Release](https://github.com/fish23611-beep/orthrus/releases/tag/causalite-v2.3)

CausaLite 从大规模主机审计事件中定位异常进程、文件和网络端点。一次罕见交互可能牵连多个正常邻居。系统把直接证据与传播证据归因到具体节点，并核查上下文候选主体是否仍有活动，减少连带误报。研究重点是用有限的核查预算发现更多攻击场景。较小的模型也降低了推理显存需求。
![检测架构](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.png)

检测架构 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch_path.svg)
关系 MLP 在 900 秒窗口内融合静态 Word2Vec 与多尺度节点历史。训练使用多热 BCE 和关系加权，推理时校正先验。Base-C 结合熟悉度加权、POT 边校准、直接与传播证据、三跳跨阶段印证、区域合并和同源抑制。

CausaLite 在五个时间验证块中估计上下文残差，按有效性掩码和分层参考组选择证据。参考样本为 1,000 时收缩权重为一半。残差分支重新拟合 POT，并用昼夜两折校准节点阈值。每窗最多提名八个主体，第二个合格窗口还须有原生事件活动。合并时保留首次告警，每个节点只入队一次。

## 检测结果

DARPA TC E3/E5 六个数据集，种子 0–4。计数为 30 次运行的累计值，宏平均对每次运行等权。场景命中统计 12 个场景与五个种子的组合。

|Model|TP|FP|Precision|Recall|F1|MCC|Macro F1|Macro MCC|Hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Base-C|547|578|48.62%|23.08%|31.30%|0.3350|25.23%|0.2786|48/60|
|CausaLite|634|693|47.78%|26.75%|34.30%|0.3575|28.06%|0.3028|54/60|

|Dataset|TP|FP|F1|MCC|Hits|
|---|---:|---:|---:|---:|---:|
|THEIA_E3|383|163|0.6742|0.6758|10/10|
|CADETS_E3|123|19|0.4859|0.5418|15/15|
|CLEARSCOPE_E3|4|135|0.0247|0.0258|4/5|
|THEIA_E5|54|53|0.2419|0.3013|5/5|
|CADETS_E5|30|182|0.0726|0.0833|10/10|
|CLEARSCOPE_E5|40|141|0.1846|0.1886|10/15|

CausaLite 增加了 87 个真阳性和 115 个假阳性。召回率上升，汇总精确率下降 0.85 个百分点。分数据集 F1 和 MCC 为五种子均值。

## 核查成本

K 是每个数据集、每个种子的队列上限。期望覆盖率对同分排序取期望。80% 覆盖时 CausaLite 为 K=32、每种子核查 166.0 个节点，Base-C 为 K=40、172.8 个。90% 时 CausaLite 为 K=40、191.8 个，Base-C 未达到。K=50 时累计核查 1,031 个节点，其中 TP 455、FP 576。队列 ADP 为 0.4477，联合排序 ADP 为 0.6513。配对成本仅比较双方共同命中的场景。

![核查成本 · 默认配置](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.png)

核查成本 · 默认配置 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned_path.svg)


![核查成本 · 调优配置](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.png)

核查成本 · 调优配置 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned_path.svg)


![数据集比较 · 默认配置](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.png)

数据集比较 · 默认配置 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned_path.svg)


![数据集比较 · 调优配置](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.png)

数据集比较 · 调优配置 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned_path.svg)


![相对 Base-C 的变化](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.png)

相对 Base-C 的变化 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta_path.svg)


![完整排序](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.png)

完整排序 · [PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.pdf) · [SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.svg) · [Path SVG](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking_path.svg)

## 消融与效率

仅加入收缩残差时宏 MCC 为 0.2930，仅加入主动确认时为 0.2886，完整系统为 0.3028。六集种子 0 共处理 239,492,976 个测试事件，参数量 120,250–312,627。总耗时 2,111.711 秒，含加载吞吐率为每秒 113,412 个事件，流式阶段为 115,612 个。峰值已分配显存为 407.65 MiB。外部基线使用不同计时协议。

[PDF](../../experiments/paper2_recon/causalite_p1_final/publication_r5/tables/CausaLite_Tables_Final.pdf) · [LaTeX](../../experiments/paper2_recon/causalite_p1_final/publication_r5/tables/tab_CausaLite_final.tex) · [CSV](../../experiments/paper2_recon/causalite_p1_final/tables) · [450 dpi](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs)

[table2](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table2_overall.png) · [table3a](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table3a_per_dataset_e3.png) · [table3b](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table3b_per_dataset_e5.png) · [table4](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table4_review_cost.png) · [table5a](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table5a_eff_breakdown.png) · [table5b](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table5b_eff_cross.png) · [table6](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table6_ablation.png) · [tableA1](../../experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/tableA1_pair_full.png)

## 复现

训练环境为 Linux、Python 3.10、PyTorch 2.4.1、CUDA 12.4 和 RTX 4090。第一级只需 CPU、TeX Live、Poppler 和 Liberation Sans。从仓库根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/P1/requirements.txt
python paper/P1/scripts/check_models.py
bash paper/P1/scripts/reproduce_all.sh 1
```

第一级重建冻结告警和 R5 图表。第二、三级需先准备 PIDSMaker 数据分区和真值，在独立可写克隆中选择最后两条命令之一。第二级加载预训练权重，第三级训练两个组件。两者都使用验证集校准并评测测试告警。本次没有重跑这两条 GPU 路径。研究代码依赖历史一致性参考，数据版本变化可能导致结果不一致。

```bash
git submodule update --init Ground_Truth/darpa
export TC_DATASETS=/absolute/path/to/pidsmaker/datasets
bash paper/P1/scripts/reproduce_all.sh 2
bash paper/P1/scripts/reproduce_all.sh 3
```

各步骤入口为 [prepare](scripts/prepare_data.sh) · [train](scripts/train.sh) · [inference](scripts/inference.sh) · [calibration](scripts/calibrate.sh) · [evaluation](scripts/evaluate.py).

[Models](models/shared) · [Configs](configs) · [Results](results) · [Baselines](../../experiments/p1/phase2b_tc6_stage9b_all8) · [Code](../../experiments/paper2_recon) · [Implementation](docs/methodology.md) · [Protocol](REPRODUCIBILITY.md) · [Data](DATA_AVAILABILITY.md) · [Manifest](manifests/asset_manifest.csv)

感谢 DARPA TC、PIDSMaker 和 THREATRACE、NODLINK、MAGIC、FLASH、KAIROS、ORTHRUS、VELOX 的作者。调优组包含 170 次调优重跑、25 次默认回退和 15 次相同配置复用。 [DARPA](https://github.com/darpa-i2o/Transparent-Computing) · [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker/tree/6.0.0)
