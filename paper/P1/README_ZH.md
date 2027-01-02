# CausaLite V2

[English](README.md) · [中文](README_ZH.md) · [Historical release](https://github.com/fish23611-beep/orthrus/releases/tag/causalite-v2.3)

CausaLite 从溯源事件流中检测可疑实体，融合关系分数与上下文残差，并跨窗确认存在新增活动的主体。V2 使用修正后的 CLEARSCOPE E3、E5 远端地址与端口。

![Architecture](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.png)

## DARPA TC 六集检测结果

每行取五个种子的均值。TP、FP 与场景命中按单种子六集合计，MCC、ADP 与 F1 为宏平均。七个外部系统采用调优协议。

|System|TP|FP|Hits / 12|MCC|ADP|F1|
|---|---:|---:|---:|---:|---:|---:|
|CausaLite|127.0|157.2|11.0|0.3009|0.7427|27.92%|
|T-VELOX|34.2|2,048.4|7.6|0.1042|0.4493|7.05%|
|T-ORTHRUS|6.6|59.4|3.4|0.0393|0.2990|2.53%|
|T-MAGIC|328.8|756,792.6|12.0|0.0199|0.3200|0.18%|
|T-KAIROS|5.8|5,256.2|2.8|0.0168|0.2146|1.20%|
|T-NODLINK|201.4|1,103,752.6|10.2|0.0160|0.1319|0.29%|
|T-FLASH|0.0|0.0|0.0|0.0000|0.0748|0.00%|
|T-THREATRACE|3.6|941.8|2.0|0.0063|0.0724|0.58%|

CausaLite 的 30 组共计 TP 635、FP 786、FN 1,735，累计精确率 44.69%，累计 F1 33.50%。在各组相同误报上限下，CausaLite 与外部逐组事后择优的 TP 为 127.0 对 37.4，22 胜 7 平 1 负。去掉 E3-THEIA 后为 50.4 对 23.6。事后择优使用 TEST 标签，不计入 240 组。

种子 0 六集总耗时 1,212.2 秒，流式推理约 129 万原始事件/秒。内存峰值 14.04 GiB，nvidia-smi 峰值 904 MiB，框架分配峰值 407.4 MiB。

[240 cells + 30 retrospective rows](../../experiments/v2_netflow_ab/v18_posthoc/per_cell_v2.tsv) · [Main table](../../experiments/v2_netflow_ab/final_v2_tables/table2_main_tuned_v2.csv) · [Ablations](../../experiments/v2_netflow_ab/batch1_causalite_full/tables/) · [PDF / PNG](../../experiments/v2_netflow_ab/v18_posthoc/figures/)

## 从仓库根目录运行 CPU 复现

```bash
# Linux, Python 3.10, Poppler (pdfimages, pdftotext)
python -m pip install numpy pandas matplotlib pillow
sha256sum --quiet -c paper/P1/manifests/SHA256SUMS
bash paper/P1/scripts/reproduce_all.sh 1
```

Level 1 从冻结单元复算汇总并检查告警队列。独立重算全量排序 ADP 和外部基线预算点需要重新生成节点分数。

[Run guide](REPRODUCIBILITY.md) · [Method](docs/methodology.md) · [Data and models](DATA_AVAILABILITY.md)

[DARPA TC](https://github.com/darpa-i2o/Transparent-Computing) · [PIDSMaker 6.0.0](https://github.com/ubc-provenance/PIDSMaker/tree/6.0.0) · [V2 data](https://huggingface.co/datasets/pidsmaker/datasets/tree/v2) · [Ground truth](https://github.com/ProvenanceAnalytics/ground-truth)

![fig3_macro_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig3_macro_v2.png)

![fig4_heatmap_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig4_heatmap_v2.png)

![fig5_pr_tradeoff_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig5_pr_tradeoff_v2.png)

![fig6_overhead_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig6_overhead_v2.png)

![fig7_ablation_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig7_ablation_v2.png)

![fig8a_oracle_and_budget_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig8a_oracle_and_budget_v2.png)

![fig8b_score_distributions](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig8b_score_distributions.png)
