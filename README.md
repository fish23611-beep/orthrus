# CausaLite

[English](paper/P1/README.md) · [中文](paper/P1/README_ZH.md) · [Release](https://github.com/fish23611-beep/orthrus/releases/tag/causalite-v2.3)

CausaLite locates anomalous processes, files and network endpoints in large host audit streams. A rare event can implicate many benign neighbors. The detector assigns evidence to individual nodes and checks whether context-supported subjects remain active before adding alerts. The aim is to discover more attack scenarios with a small review budget. A compact model also reduces inference memory.
![Detection architecture](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.png)

Detection architecture · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_arch_path.svg)
The relation MLP combines static Word2Vec features with multiscale node history in 900-second windows. Multi-hot BCE and relation weighting handle concurrent relations. Inference removes the learned prior. Base-C combines familiarity weighting, POT edge calibration, direct and propagated evidence, three-hop corroboration, region merging and co-source damping.

CausaLite fits context residuals in five temporal validation blocks. Validity masks and hierarchical references control which observations contribute. Shrinkage gives a reference of 1,000 observations half weight. The residual branch recalibrates POT and node thresholds with two diurnal folds. Each window nominates up to eight subjects. A second qualifying window needs native activity. The union preserves the first emission and ranks each node once.

## Detection results

DARPA TC E3/E5, six datasets, seeds 0–4. Counts are pooled over 30 runs. Macro scores weight cells equally. Hits count 12 scenarios across five seeds.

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

CausaLite adds 87 true positives and 115 false positives. Recall improves while pooled precision falls by 0.85 percentage points. Dataset F1 and MCC are means across seeds.

## Review cost

K caps each dataset–seed queue. Expected coverage averages over tied scores. At 80%, CausaLite needs K=32 and 166.0 reviews per seed, versus K=40 and 172.8 for Base-C. At 90%, CausaLite needs K=40 and 191.8 reviews. Base-C never reaches 90%. At K=50 reviewers inspect 1,031 nodes across all runs, including 455 TP and 576 FP. Queue ADP is 0.4477 and combined ranking ADP is 0.6513. Paired costs restrict the comparison to scenarios both systems hit.

![Review cost · untuned](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.png)

Review cost · untuned · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_untuned_path.svg)


![Review cost · tuned](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.png)

Review cost · tuned · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_review_cost_tuned_path.svg)


![Dataset comparison · untuned](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.png)

Dataset comparison · untuned · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_untuned_path.svg)


![Dataset comparison · tuned](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.png)

Dataset comparison · tuned · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_datasets_tuned_path.svg)


![Changes from Base-C](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.png)

Changes from Base-C · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_basec_delta_path.svg)


![Full ranking](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.png)

Full ranking · [PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.pdf) · [SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking.svg) · [Path SVG](experiments/paper2_recon/causalite_p1_final/publication_r5/figs/fig_p1_full_ranking_path.svg)

## Ablations and efficiency

Macro MCC reaches 0.2930 with the shrunk residual branch alone and 0.2886 with active confirmation alone. The combined system reaches 0.3028. The six seed-0 tests cover 239,492,976 events with 120,250–312,627 parameters. Total time is 2,111.711 s. Throughput is 113,412 events/s including loading and 115,612 in the streaming interval. Peak allocated VRAM is 407.65 MiB. Baseline wall times use separate protocols.

[PDF](experiments/paper2_recon/causalite_p1_final/publication_r5/tables/CausaLite_Tables_Final.pdf) · [LaTeX](experiments/paper2_recon/causalite_p1_final/publication_r5/tables/tab_CausaLite_final.tex) · [CSV](experiments/paper2_recon/causalite_p1_final/tables) · [450 dpi](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs)

[table2](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table2_overall.png) · [table3a](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table3a_per_dataset_e3.png) · [table3b](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table3b_per_dataset_e5.png) · [table4](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table4_review_cost.png) · [table5a](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table5a_eff_breakdown.png) · [table5b](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table5b_eff_cross.png) · [table6](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/table6_ablation.png) · [tableA1](experiments/paper2_recon/causalite_p1_final/publication_r5/table_pngs/tableA1_pair_full.png)

## Replication

Linux, Python 3.10, PyTorch 2.4.1, CUDA 12.4 and RTX 4090 for training. Level 1 uses CPU, TeX Live, Poppler and Liberation Sans. Start at repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/P1/requirements.txt
python paper/P1/scripts/check_models.py
bash paper/P1/scripts/reproduce_all.sh 1
```

Level 1 rebuilds frozen alert queues and R5 exhibits. For Levels 2 and 3 prepare the external PIDSMaker partitions and ground truth first. Choose one of the last two commands in a fresh writable clone. Level 2 loads checkpoints. Level 3 trains both components. Both fit thresholds on validation and evaluate test alerts. These GPU paths have not been rerun for the release. The research code depends on historical parity references and is sensitive to data drift.

```bash
git submodule update --init Ground_Truth/darpa
export TC_DATASETS=/absolute/path/to/pidsmaker/datasets
bash paper/P1/scripts/reproduce_all.sh 2
bash paper/P1/scripts/reproduce_all.sh 3
```

The individual steps are [prepare](paper/P1/scripts/prepare_data.sh) · [train](paper/P1/scripts/train.sh) · [inference](paper/P1/scripts/inference.sh) · [calibration](paper/P1/scripts/calibrate.sh) · [evaluation](paper/P1/scripts/evaluate.py).

[Models](paper/P1/models/shared) · [Configs](paper/P1/configs) · [Results](paper/P1/results) · [Baselines](experiments/p1/phase2b_tc6_stage9b_all8) · [Code](experiments/paper2_recon) · [Implementation](paper/P1/docs/methodology.md) · [Protocol](paper/P1/REPRODUCIBILITY.md) · [Data](paper/P1/DATA_AVAILABILITY.md) · [Manifest](paper/P1/manifests/asset_manifest.csv)

We thank DARPA TC, PIDSMaker, and the authors of THREATRACE, NODLINK, MAGIC, FLASH, KAIROS, ORTHRUS and VELOX. The tuned set includes 170 tuned reruns, 25 default fallbacks and 15 identical configurations reused. [DARPA](https://github.com/darpa-i2o/Transparent-Computing) · [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker/tree/6.0.0)

[Earlier branch overview](https://github.com/fish23611-beep/orthrus/blob/9a603fda03de2f2f9fc4b220dcceaa3fc15915d1/README.md)
