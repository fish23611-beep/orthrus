# Reproducibility

Run from the repository root in a fresh writable clone. Run one experiment at a time per clone because paper outputs and feature paths are shared. Python 3.10, PyTorch 2.4.1, CUDA 12.4, Linux, GCC/G++, TeX Live with pdflatex, Poppler and Liberation Sans match the intended setup. The audit used DuckDB 1.5.6. Training-time database versions may differ. Use separate environments for PIDSMaker and CausaLite.

## Level 1 · Published evidence

```bash
sha256sum --quiet -c paper/P1/manifests/SHA256SUMS
python paper/P1/scripts/check_models.py
bash paper/P1/scripts/reproduce_all.sh 1
```

Install Python dependencies with `python -m pip install -r paper/P1/requirements.txt` for model checks and event processing. For Level 1 alone use the [minimal setup](README.md). Poppler tools are required for plot validation.

The evaluator rebuilds confusion-derived metrics, means, ablation counts, resource totals and constrained comparisons. check_ranks.py checks UUIDs, labels, tie blocks and queue budgets against truth. ADP, scenario hits and baseline budget points come from recorded cells. Figures use the published tables, queue curves and propagation bins. Generated tables and plots go under .causalite/v2_replay or P1_OUT. Rendering can vary with fonts and library versions.

## Levels 2 and 3 · Event processing

```bash
git submodule update --init Ground_Truth/darpa
export TC_DATASETS=/absolute/path/to/pidsmaker/datasets
export CUDA_VISIBLE_DEVICES=0
bash paper/P1/scripts/reproduce_all.sh 2
# For a separate experiment in a new clone with the same environment
bash paper/P1/scripts/reproduce_all.sh 3
```

Use the [V2 data layout](DATA_AVAILABILITY.md) before either run. Level 2 reconstructs features and runs the shipped checkpoints. Level 3 trains both components. CLEARSCOPE evaluation uses batch1_causalite_full/scripts/eval_v2_ch3_all_variants.py and writes results_ch3. Other families use the shared context and confirmation scripts. The final Level 1 step always checks the published evidence. Inspect new event outputs separately. Seed 0 parity checks require matching preprocessing and numerical settings.

## Full-score analysis

Use a disposable clone for raw replay. Set CAUSALITE_DATA to the absolute batch1_causalite_full/data_v2 directory before event processing. Set GPY and AUDIT_PY to Python interpreters with the training and DuckDB dependencies. Set MSTC_ROOT to the absolute external experiment root. The scripts under [V2](../../experiments/v2_netflow_ab/) preserve the original run layout.

* The five changed baseline families use batch2_baselines_tuned/scripts and 50 saved cell configurations. Run PIDSMaker in a separate environment under MSTC_ROOT/pidsmaker_5baselines_repro with src/PIDSMaker-6.0.0 and envs/pidsmaker6. Expand MSTC_ROOT in saved YAML snapshots. Generate cells/<id>/node_preds.npz using the scheduler and evaluator. Hardware scheduling and local paths require adaptation.
* For the 160 reused baseline runs, regenerate source_artifact files from [tuned cells](../../experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C/final_paper_tables/tuned_cells_210.csv) using the [baseline scripts](../../experiments/p1/phase2b_tc6_stage9b_all8/) and [config index](configs/index.json). Resolve experiments/p1 and experiments/stage9g prefixes under MSTC_ROOT. Rebuild the four unaffected detector families’ score caches and review/cells/queue_offline under MSTC_ROOT/causalite_p1_final with the historical review code.
* Run v18_posthoc/run_v18_posthoc.py with those inputs to recompute full ranking and oracle comparisons. For propagation analysis rebuild the r3_v2 backend caches and kernels and run extract_v2_prop_d1_clusters.py. Raw scores, caches and external environments are absent from this checkout.
* For historical V1 delta columns only, set P1_HISTORY to a separate checkout at f86907c6d551d0985baef87677055b3a1ac9ed69. Both batch compile scripts read the original tables there. External timing, training and ablation inputs still require the matching experiment tree. The historical review manifest, R5 generators, Round 3 scripts and older stage summaries document the original pipeline. Only the [V2 cells](../../experiments/v2_netflow_ab/v18_posthoc/per_cell_v2.tsv) define the current comparison.

## Comparators

Use [PIDSMaker 6.0.0](https://github.com/ubc-provenance/PIDSMaker/tree/e5a6f0cb0b3e835f0dfc01fcc80662067c7730d9) in Python 3.11–3.13. The tag identifies the upstream reference. The local source was an unpacked tree without Git metadata. The [historical patch](../../paper1_archive/baseline_reproduction/pidsmaker_5baselines_repro/src/patches) and [run scripts](../../experiments/p1/phase2b_tc6_stage9b_all8) accompany the release. PM6_SRC locates the source and BASELINE_ROOT locates the historical work layout. Configure each cell using [index.json](configs/index.json) and [earlier_index.json](configs/earlier_index.json). These map 1,873 logical records including 365 run configurations to hash-deduplicated files. Resolve $CAUSALITE_DATA in historical metadata to your own artifact root. Hardware-specific queue runners and external artifacts require local adaptation. Some original cell configurations and training logs were unavailable. Use the cell CSV source field to distinguish reruns, default fallback, earlier runs and identical configurations.
