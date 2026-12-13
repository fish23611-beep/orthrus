#!/usr/bin/env python3
"""Isolated Seed 1/2 runner for frozen MSTC-PIDS (`mstc_phase2_1_v1`).

Read-only invokes `/tmp/orthrus-mstc-phase2-20261122/scripts/run_mstc_phase2_semantic.py`
and reads cached features from `/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache`
without writing anything to the frozen repo or protected directories.
All outputs are isolated under `/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids/`.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
RUNNER_PATH = REPO_ROOT / "scripts" / "run_mstc_phase2_semantic.py"
OVERLAY_PATH = REPO_ROOT / "config" / "experiments" / "mstc_phase2_1_v1.yml"
CACHE_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache")
OUT_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids")


def _load_runner_module():
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location("mstc_phase2_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_train_done(run_dir: Path) -> bool:
    mf = run_dir / "frozen_val_manifest.json"
    if not mf.exists() or not (run_dir / "best_checkpoint.pt").exists():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data.get("test_read") is False
    except Exception:
        return False


def _is_eval_done(run_dir: Path) -> bool:
    ed = run_dir / "test_eval"
    return (ed / "dual_track_metrics.json").exists() and (ed / "test_event_scores.npz").exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eval-batch-size", type=int, default=2048)
    args = ap.parse_args()

    out_dir = OUT_ROOT / args.dataset / f"seed{args.seed}-12epoch"
    eval_dir = out_dir / "test_eval"
    cache_dir = CACHE_ROOT / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = _load_runner_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"

    t0 = perf_counter()
    if not _is_train_done(out_dir):
        print(
            f"[MSTC-PIDS] Starting TRAIN dataset={args.dataset} seed={args.seed} "
            f"device={torch.cuda.get_device_name(device)} out={out_dir}",
            flush=True,
        )
        manifest = runner.run_training_pipeline(
            dataset=args.dataset,
            out_dir=out_dir,
            cache_dir=cache_dir,
            device=device,
            overlay_path=OVERLAY_PATH,
            seed=args.seed,
        )
        assert manifest["test_read"] is False, "test_read violation!"
    else:
        print(f"[MSTC-PIDS] Reusing completed TRAIN at {out_dir}", flush=True)
        manifest = json.loads((out_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))

    if not _is_eval_done(out_dir):
        print(
            f"[MSTC-PIDS] Starting EVALUATE dataset={args.dataset} seed={args.seed} "
            f"batch_size={args.eval_batch_size}",
            flush=True,
        )
        dual = runner.run_frozen_evaluation(
            dataset=args.dataset,
            frozen_run=out_dir,
            eval_out=eval_dir,
            device=device,
            overlay_path=OVERLAY_PATH,
            batch_size=args.eval_batch_size,
        )
    else:
        print(f"[MSTC-PIDS] Reusing completed EVALUATE at {eval_dir}", flush=True)
        dual = json.loads((eval_dir / "dual_track_metrics.json").read_text(encoding="utf-8"))

    # NaN / finite audit
    with np.load(out_dir / "frozen" / "normal_val_raw.npz") as vnpz:
        val_nan = int(np.isnan(vnpz["loss_type"]).sum())
        val_inf = int(np.isinf(vnpz["loss_type"]).sum())
    with np.load(eval_dir / "test_event_scores.npz") as tnpz:
        test_nan = int(np.isnan(tnpz["loss_type"]).sum())
        test_inf = int(np.isinf(tnpz["loss_type"]).sum())
    assert val_nan == 0 and val_inf == 0 and test_nan == 0 and test_inf == 0, (
        f"Non-finite loss_type detected: val=({val_nan},{val_inf}), test=({test_nan},{test_inf})"
    )

    meta = {
        "dataset": args.dataset,
        "seed": args.seed,
        "overlay_path": str(OVERLAY_PATH),
        "cache_dir": str(cache_dir),
        "out_dir": str(out_dir),
        "test_read_during_train": manifest["test_read"],
        "best_epoch": manifest["best_epoch"],
        "train_wall_seconds": manifest["total_wall_seconds"],
        "infer_seconds": dual["runtime"]["test_seconds"],
        "infer_events_per_sec": dual["runtime"]["test_events_per_sec"],
        "peak_vram_train_allocated_mib": manifest["memory_stats"]["peak_cuda_allocated_mib"],
        "peak_vram_infer_allocated_mib": dual["runtime"]["peak_cuda_allocated_mib"],
        "val_nan": val_nan,
        "test_nan": test_nan,
        "total_driver_wall_seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "seed_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[MSTC-PIDS DONE] {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
