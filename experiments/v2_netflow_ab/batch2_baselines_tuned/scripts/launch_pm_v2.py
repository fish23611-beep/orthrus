#!/usr/bin/env python3
"""Strictly isolated V2 launcher for PIDSMaker 6.0.0 Tuned baselines (Batch 2).

Runs under ${MSTC_ROOT}/pidsmaker_5baselines_repro/envs/pidsmaker6/bin/python.
Applies in-memory monkey patches ONLY (zero edits to upstream PIDSMaker-6.0.0 source tree):
  1. Hard-asserts `datasets_dir` == verified V2 `datasets_v2`, `artifact_dir` inside
     `batch2_baselines_tuned/work_art/`, and `PIDSMAKER_AUTO_DOWNLOAD == "0"`.
  2. Overrides DATASET_DEFAULT_CONFIG[dataset] train/val/test/unused dates strictly from
     `benchmark_manifest.json` (and pins them after `overwrite_cfg_with_args`).
  3. Includes train/val/test dates + `v2_netflow_batch2` tag in construction hash so no
     stale cache can ever collide.
  4. Adds `E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv` to CLEARSCOPE_E5 GT list
     for clean internal logging (matching V1 `launch_pm.py`).
"""
from __future__ import annotations

import os, sys
import argparse
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys

PM6_SRC = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0")
EXPECTED_DATASETS_V2 = Path(__file__).resolve().parents[4] / "experiments/v2_netflow_ab/datasets_v2"
EXPECTED_WORK_ART = Path(__file__).resolve().parents[4] / "experiments/v2_netflow_ab/batch2_baselines_tuned/work_art"

if str(PM6_SRC) not in sys.path:
    sys.path.insert(0, str(PM6_SRC))


def _all_dates_inclusive(start_s: str, end_s: str) -> list[str]:
    d0 = date.fromisoformat(start_s)
    d1 = date.fromisoformat(end_s)
    return [str(d0 + timedelta(days=i)) for i in range((d1 - d0).days + 1)]


def apply_runtime_patches(manifest_path: Path, dataset: str) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_mf = manifest["datasets"][dataset]
    splits = ds_mf["splits"]

    import pidsmaker.config.config as pm_cfg

    if dataset not in pm_cfg.DATASET_DEFAULT_CONFIG:
        raise KeyError(f"Unknown dataset in PIDSMaker: {dataset}")
    dc = pm_cfg.DATASET_DEFAULT_CONFIG[dataset]
    tr_d = list(splits["train_dates"])
    va_d = list(splits["val_dates"])
    te_d = list(splits["test_dates"])
    used_set = set(tr_d) | set(va_d) | set(te_d)
    all_d = _all_dates_inclusive(dc["start_date"], dc["end_date"])
    unused_d = [d for d in all_d if d not in used_set]

    dc["train_dates"] = tr_d
    dc["val_dates"] = va_d
    dc["test_dates"] = te_d
    dc["unused_dates"] = unused_d

    if dataset == "CLEARSCOPE_E5":
        lw = "E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv"
        if lw not in dc["ground_truth_relative_path"]:
            dc["ground_truth_relative_path"] = list(dc["ground_truth_relative_path"]) + [lw]

    import pidsmaker.config.pipeline as pm_pipe

    _orig_get_hashed = pm_pipe.get_hashed_construction_cfg

    def _patched_get_hashed(cfg):
        h = _orig_get_hashed(cfg)
        h["_stage8_splits_sig"] = {
            "train": list(cfg.dataset.train_dates),
            "val": list(cfg.dataset.val_dates),
            "test": list(cfg.dataset.test_dates),
            "v2_tag": "batch2_datasets_v2",
        }
        return h

    pm_pipe.get_hashed_construction_cfg = _patched_get_hashed

    return {
        "dataset": dataset,
        "train_dates": tr_d,
        "val_dates": va_d,
        "test_dates": te_d,
        "unused_dates": unused_d,
        "manifest_path": str(manifest_path),
        "datasets_dir_v2": str(EXPECTED_DATASETS_V2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split-record-json", default="")
    args, pm_argv = ap.parse_known_args()

    if pm_argv and pm_argv[0] == "--":
        pm_argv = pm_argv[1:]

    # HARD ISOLATION GUARDRAILS BEFORE TOUCHING PIDSMAKER!
    assert os.environ.get("PIDSMAKER_AUTO_DOWNLOAD") == "0", "PIDSMAKER_AUTO_DOWNLOAD must be '0'"
    env_ds = Path(os.environ.get("PIDSMAKER_DATASETS_DIR", "")).resolve()
    env_art = Path(os.environ.get("PIDSMAKER_ARTIFACT_DIR", "")).resolve()
    assert env_ds == EXPECTED_DATASETS_V2, f"ISOLATION ABORT: PIDSMAKER_DATASETS_DIR={env_ds} != {EXPECTED_DATASETS_V2}"
    assert str(env_art).startswith(str(EXPECTED_WORK_ART) + os.sep), f"ISOLATION ABORT: artifact_dir={env_art}"

    applied = apply_runtime_patches(Path(args.manifest), args.dataset)
    print(f"[Batch2 V2 PM6 Launcher] Applied manifest splits: {json.dumps(applied)}", flush=True)
    if args.split_record_json:
        p = Path(args.split_record_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(applied, indent=2) + "\n", encoding="utf-8")

    import pidsmaker.main as pm_main
    import pidsmaker.config.pipeline as pipeline

    original = pipeline.overwrite_cfg_with_args

    def final_override(cfg, cli_args):
        result = original(cfg, cli_args)
        for k in ("train_dates", "val_dates", "test_dates", "unused_dates"):
            setattr(cfg.dataset, k, applied[k])
        if args.dataset == "CLEARSCOPE_E5":
            cfg.dataset.ground_truth_relative_path = list(
                dict.fromkeys(
                    list(cfg.dataset.ground_truth_relative_path)
                    + ["E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv"]
                )
            )
        # Re-assert resolved database & artifact paths inside PIDSMaker config!
        ds_resolved = Path(getattr(cfg.database, "datasets_dir", "") or "").resolve()
        art_resolved = Path(getattr(cfg._artifact_dir, "path", getattr(cfg, "artifact_dir", str(env_art)))).resolve() if hasattr(cfg, "_artifact_dir") else env_art
        assert ds_resolved == EXPECTED_DATASETS_V2, f"ISOLATION ABORT in cfg: datasets_dir={ds_resolved}"
        assert str(art_resolved).startswith(str(EXPECTED_WORK_ART) + os.sep), f"ISOLATION ABORT in cfg: {art_resolved}"
        return result

    pipeline.overwrite_cfg_with_args = final_override
    pm_main.cli(pm_argv)


if __name__ == "__main__":
    main()
