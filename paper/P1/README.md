# CausaLite V2

[English](README.md) · [中文](README_ZH.md) · [Historical release](https://github.com/fish23611-beep/orthrus/releases/tag/causalite-v2.3)

CausaLite detects suspicious entities in provenance streams. It combines relation scores with context residuals and confirms newly active subjects across closed windows. V2 uses the corrected remote address and port for CLEARSCOPE E3 and E5.

![Architecture](../../experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.png)

## Detection on six DARPA TC datasets

Each row averages five seeds. TP, FP and scenario hits are six-dataset totals per seed. MCC, ADP and F1 are macro averages. The seven external methods use the tuned protocol.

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

Across 30 CausaLite runs, 635 TP, 786 FP and 1,735 FN give pooled precision 44.69% and pooled F1 33.50%. At each run’s FP cap the retrospective best external method obtains 37.4 TP against 127.0 for CausaLite (22 wins, 7 ties, 1 loss). Excluding THEIA E3 gives 23.6 vs 50.4. Oracle selection uses TEST labels and is excluded from the 240 runs.

Seed 0 took 1,212.2 s across six datasets. Streaming inference processed 1.29 million raw events/s. Peak RSS was 14.04 GiB, GPU usage 904 MiB in nvidia-smi and peak framework allocation 407.4 MiB.

[240 cells + 30 retrospective rows](../../experiments/v2_netflow_ab/v18_posthoc/per_cell_v2.tsv) · [Main table](../../experiments/v2_netflow_ab/final_v2_tables/table2_main_tuned_v2.csv) · [Ablations](../../experiments/v2_netflow_ab/batch1_causalite_full/tables/) · [PDF / PNG](../../experiments/v2_netflow_ab/v18_posthoc/figures/)

## CPU reproduction from the repository root

```bash
# Linux, Python 3.10, Poppler (pdfimages, pdftotext)
python -m pip install numpy pandas matplotlib pillow
sha256sum --quiet -c paper/P1/manifests/SHA256SUMS
bash paper/P1/scripts/reproduce_all.sh 1
```

Level 1 recomputes summaries from frozen cells and checks emitted queues. Full-score ADP and baseline operating points require regenerated node scores for independent recomputation.

[Run guide](REPRODUCIBILITY.md) · [Method](docs/methodology.md) · [Data and models](DATA_AVAILABILITY.md)

[DARPA TC](https://github.com/darpa-i2o/Transparent-Computing) · [PIDSMaker 6.0.0](https://github.com/ubc-provenance/PIDSMaker/tree/6.0.0) · [V2 data](https://huggingface.co/datasets/pidsmaker/datasets/tree/v2) · [Ground truth](https://github.com/ProvenanceAnalytics/ground-truth)

![fig3_macro_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig3_macro_v2.png)

![fig4_heatmap_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig4_heatmap_v2.png)

![fig5_pr_tradeoff_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig5_pr_tradeoff_v2.png)

![fig6_overhead_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig6_overhead_v2.png)

![fig7_ablation_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig7_ablation_v2.png)

![fig8a_oracle_and_budget_v2](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig8a_oracle_and_budget_v2.png)

![fig8b_score_distributions](../../experiments/v2_netflow_ab/v18_posthoc/figures/fig8b_score_distributions.png)
