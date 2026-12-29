# Reproducibility

Run from the repository root in a fresh writable clone. Run one experiment at a time per clone because paper outputs and feature paths are shared. Python 3.10, PyTorch 2.4.1, CUDA 12.4, Linux, GCC/G++, TeX Live with pdflatex, Poppler and Liberation Sans match the intended setup. The audit used DuckDB 1.5.6. Training-time database versions may differ. Use separate environments for PIDSMaker and CausaLite.

## Level 1 · Published evidence

```bash
sha256sum --quiet -c paper/P1/manifests/SHA256SUMS
python paper/P1/scripts/check_models.py
bash paper/P1/scripts/reproduce_all.sh 1
```

Check hashes before regeneration. PDF dates, fonts, SVG IDs and rasterizer versions may change file bytes. The evaluator reconstructs first-emission unions from saved decisions and matches confusion counts and scenario masks across 60 model cells. It recomputes queue ADP. Full-ranking ADP is averaged from recorded cell scores. The R5 scripts consume frozen tables, curves and ablation records. The original orchestration script also covers historical internal comparisons and requires unpublished inputs. Use the release wrappers for this paper.

## Levels 2 and 3 · Event processing

```bash
git submodule update --init Ground_Truth/darpa
export TC_DATASETS=/absolute/path/to/pidsmaker/datasets
export CUDA_VISIBLE_DEVICES=0
bash paper/P1/scripts/reproduce_all.sh 2
# For a separate experiment in a new clone with the same environment
bash paper/P1/scripts/reproduce_all.sh 3
```

Level 2 runs conversion, feature generation, inference from shipped weights, validation fitting and test replay. Level 3 runs the relation and four-head training stages first. Individual commands are prepare_data.sh, train.sh, inference.sh pretrained (or trained), and calibrate.sh. Inference calls calibration. The latter runs Base-C parity, native-window confirmation, residual fitting, detection and evaluation. The calibration entry consumes the exported VAL/TEST streams. The default working data root is .causalite. The first-stage cache and models live under experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g. The deployment directory receives empirical calibration and continuous score vectors. For the archived Base-C CPU experiments and front-end ablations see [P1_REPRODUCE](P1_REPRODUCE.md).

This is a frozen-reference research pipeline. It uses the original C decisions and previous ablation cells for parity and comparison. Seed, hardware or preprocessing drift can break historical equality checks. The compact evaluation masks cover the published candidate set. For a different detector or changed predictions, use the complete TC6 universe from the regenerated test split. New runs do not automatically replace the published R5 input CSVs. Level 3 finishes with a redraw of the published evidence. The complete raw-data and GPU paths have not been validated end to end in this release.

## Comparators

Use [PIDSMaker 6.0.0](https://github.com/ubc-provenance/PIDSMaker/tree/e5a6f0cb0b3e835f0dfc01fcc80662067c7730d9) in Python 3.11–3.13. The tag identifies the upstream reference. The local source was an unpacked tree without Git metadata. The [historical patch](../../paper1_archive/baseline_reproduction/pidsmaker_5baselines_repro/src/patches) and [run scripts](../../experiments/p1/phase2b_tc6_stage9b_all8) accompany the release. PM6_SRC locates the source and BASELINE_ROOT locates the historical work layout. Configure each cell using [index.json](configs/index.json) and [earlier_index.json](configs/earlier_index.json). These map 1,873 logical records including 365 run configurations to hash-deduplicated files. Resolve $CAUSALITE_DATA in historical metadata to your own artifact root. Hardware-specific queue runners and external artifacts require local adaptation. Some original cell configurations and training logs were unavailable. Use the cell CSV source field to distinguish reruns, default fallback, earlier runs and identical configurations. The two suites include seven external methods each. Ignore historical internal rows in the source CSVs. Untuned VELOX has the key VELOX_UNIFIED. Oracle fields are retrospective. Neither test labels nor oracle thresholds are deployment inputs.
