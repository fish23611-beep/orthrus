#!/usr/bin/env python3
"""Standardized Single-Slot (GPU 0, Symmetric Cores 0-7,16-23) Table 2 Speed & VRAM Benchmark.

Runs 1-epoch train+val + frozen test inference for all Table 2 / Table 3 models
on identical hardware allocation (NVIDIA GeForce RTX 4090 GPU 0, taskset -c 0-7,16-23,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True) without modifying or overwriting any
frozen model checkpoint or evaluation output under mstc_paper_final_v1/<exp_id> or
read-only artifact directories.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
PYTHON_BIN = "/home/yby/mstc/envs/mstc-pids/bin/python"
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "run_mstc_phase2_semantic.py"
OVERLAY_DIR = REPO_ROOT / "config" / "experiments" / "paper_final"
NORM_CACHE_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache")
BENCH_ARTIFACT_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/_bench_table2_gpu0_sym")
EXP_OUT_ROOT = REPO_ROOT / "analyses" / "paper_final_experiments"
LOG_DIR = EXP_OUT_ROOT / "logs"
OUT_JSON = EXP_OUT_ROOT / "table2_standardized_benchmark.json"

SYM_GPU0_CORES = "0-7,16-23"

BENCH_MODELS: list[tuple[str, str]] = [
    ("backbone_graphsage_ours", "backbone_graphsage_ours.yml"),
    ("backbone_gatv2_ours", "backbone_gatv2_ours.yml"),
    ("backbone_graphtransformer_ours", "backbone_graphtransformer_ours.yml"),
    ("mstc_ours", "bench_mstc_ours.yml"),
    ("ablation_wo_semhead", "ablation_wo_semhead.yml"),
]
DATASETS = ("THEIA_E3", "THEIA_E5")


def _bench_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _is_done(run_dir: Path) -> bool:
    mf = run_dir / "frozen_val_manifest.json"
    dt = run_dir / "eval_bench" / "dual_track_metrics.json"
    if not (mf.exists() and dt.exists()):
        return False
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
        return m.get("test_read") is False
    except Exception:
        return False


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    env = _bench_env()
    results: dict[str, dict[str, Any]] = {}

    for model_key, overlay_name in BENCH_MODELS:
        results[model_key] = {}
        overlay_path = OVERLAY_DIR / overlay_name
        for ds in DATASETS:
            run_dir = BENCH_ARTIFACT_ROOT / model_key / ds
            eval_dir = run_dir / "eval_bench"
            log_path = LOG_DIR / f"bench_gpu0__{model_key}__{ds}.log"

            if not _is_done(run_dir):
                print(f"[BENCH] GPU0 ({SYM_GPU0_CORES}) -> {model_key}__{ds} (1ep train + infer)", flush=True)
                cmd = (
                    f"taskset -c {SYM_GPU0_CORES} {PYTHON_BIN} {RUNNER_SCRIPT} train "
                    f"--dataset {ds} --output {run_dir} --cache-root {NORM_CACHE_ROOT} "
                    f"--overlay {overlay_path} --device cuda --seed 0 --epochs 1 && "
                    f"taskset -c {SYM_GPU0_CORES} {PYTHON_BIN} {RUNNER_SCRIPT} evaluate "
                    f"--dataset {ds} --frozen-run {run_dir} --output {eval_dir} "
                    f"--overlay {overlay_path} --device cuda --batch-size 2048"
                )
                with log_path.open("w", encoding="utf-8") as fh:
                    proc = subprocess.run(
                        ["bash", "-lc", cmd],
                        env=env,
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                if proc.returncode != 0 or not _is_done(run_dir):
                    raise RuntimeError(f"Benchmark failed for {model_key}__{ds} (rc={proc.returncode}); see {log_path}")
            else:
                print(f"[BENCH] Reusing completed {model_key}__{ds}", flush=True)

            mf = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            dt = json.loads((eval_dir / "dual_track_metrics.json").read_text(encoding="utf-8"))
            assert mf["test_read"] is False
            ep0 = mf["epochs_history"][0]
            rt = dt["runtime"]
            results[model_key][ds] = {
                "gpu_id": 0,
                "core_mask": SYM_GPU0_CORES,
                "pytorch_cuda_alloc_conf": "expandable_segments:True",
                "train_events": int(ep0["train_events"]),
                "train_ev_s": float(ep0["train_events_per_sec"]),
                "train_sec_per_epoch": float(ep0["train_seconds"]),
                "val_sec_per_epoch": float(ep0["val_seconds"]),
                "infer_events": int(rt["test_events"]),
                "infer_sec": float(rt["test_seconds"]),
                "infer_ev_s": float(rt["test_events_per_sec"]),
                "peak_vram_train_allocated_mib": float(ep0["peak_cuda_allocated_mib"]),
                "peak_vram_train_reserved_mib": float(ep0["peak_cuda_reserved_mib"]),
                "peak_vram_infer_allocated_mib": float(rt["peak_cuda_allocated_mib"]),
                "peak_vram_infer_reserved_mib": float(rt["peak_cuda_reserved_mib"]),
                "device_name": rt.get("cuda_device", "NVIDIA GeForce RTX 4090"),
            }
            r = results[model_key][ds]
            print(
                f"  [DONE] {model_key}__{ds}: train={r['train_ev_s']:,.1f} ev/s ({r['train_sec_per_epoch']:.1f}s), "
                f"infer={r['infer_ev_s']:,.1f} ev/s ({r['infer_sec']:.1f}s), "
                f"vram_alloc={r['peak_vram_train_allocated_mib']:.1f} MiB, "
                f"vram_resv={r['peak_vram_train_reserved_mib']:.1f} MiB",
                flush=True,
            )

    payload = {
        "benchmark_spec": {
            "gpu_slot": "cuda:0 (single GPU isolated)",
            "core_mask": SYM_GPU0_CORES,
            "core_composition": "4 P-cores (threads 0-7) + 8 E-cores (threads 16-23) = 16 logical CPUs",
            "pytorch_cuda_alloc_conf": "expandable_segments:True",
            "epochs": 1,
            "eval_batch_size": 2048,
        },
        "models": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[BENCH COMPLETE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
