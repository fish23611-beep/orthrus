#!/usr/bin/env python3
"""Train V2 F2 Relation MLP + 4-Head Trans Context Model + Recover Per-Head Agg Scores
for a single (dataset, seed) strictly isolated inside batch1_causalite_full/data_v2/.

Supports clean resume: skips any completed & integrity-verified stage.
Never overwrites Seed 0 (only verifies Seed 0 files exist).
"""
from __future__ import annotations

import os, sys
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
REPO_V2 = Path(__file__).resolve().parents[4]
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
DATA_V2 = BATCH_ROOT / "data_v2"
GPY = os.environ.get("GPY", sys.executable)
PY = os.environ.get("AUDIT_PY", sys.executable)


def _build_env(gpu_id: str) -> dict[str, str]:
    env = dict(os.environ)
    env["CAUSALITE_DATA"] = str(DATA_V2)
    env["P1_DUCKDB_PYTHON"] = PY
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TC_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["TMPDIR"] = str(DATA_V2 / "tmp")
    env["TEMP"] = str(DATA_V2 / "tmp")
    env["TMP"] = str(DATA_V2 / "tmp")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    py_paths = [
        str(REPO_V2),
        str(REPO_V2 / "src"),
        str(REPO_V2 / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
        str(REPO_V2 / "experiments/stage9g"),
        str(REPO_V2 / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_inv_v2"),
        str(REPO_V2 / "experiments/paper2_recon/stage3c_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/stage4_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_clear_trans_run"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_21"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22b"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_23"),
    ]
    env["PYTHONPATH"] = ":".join(py_paths)
    return env


def _f2_done(ds: str, seed: int) -> bool:
    sdir = DATA_V2 / f"phase2b_tc6_p1/20261222_p1_vs_9g/models/{ds}/s{seed}"
    return all(
        (sdir / f).exists()
        for f in ("train_summary.json", "best_checkpoint.pt", "val_S2_mean.npy", "test_S2_mean.npy")
    )


def _trans_done(ds: str, seed: int) -> bool:
    sdir = DATA_V2 / f"thesis_clear_trans_run/models/{ds}/s{seed}"
    return all(
        (sdir / f).exists()
        for f in ("trans_train_summary.json", "best_trans_ckpt.pt", "val_S_trans_agg.npy", "test_S_trans_agg.npy")
    )


def _heads_done(ds: str, seed: int) -> bool:
    sdir = DATA_V2 / f"thesis_trans_21/agg_heads/{ds}/s{seed}"
    return all(
        (sdir / f).exists()
        for f in ("fwd_manifest.json", "val_ctx_agg.npy", "test_ctx_agg.npy", "val_ctx_mask_agg.npy", "test_ctx_mask_agg.npy")
    )


def run_f2_isolated(ds: str, seed: int, gpu_id: str) -> float:
    if _f2_done(ds, seed):
        print(f"[TRAIN {ds} S{seed}] F2 already complete, skipping.", flush=True)
        return 0.0
    assert seed != 0, "Refusing to retrain verified Seed 0!"
    t0 = perf_counter()
    sdir = DATA_V2 / f"phase2b_tc6_p1/20261222_p1_vs_9g/models/{ds}/s{seed}"
    snippet = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_V2 / 'experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts')!r})
import common_p1_tc6 as cp1
p1_v2 = Path({str(DATA_V2 / 'phase2b_tc6_p1/20261222_p1_vs_9g')!r})
cp1.OUT_ROOT = p1_v2
cp1.CACHE_ROOT = p1_v2 / "cache"
cp1.KERNELS_DIR = p1_v2 / "kernels"
cp1.MODELS_ROOT = p1_v2 / "models"
cp1.EVAL_ROOT = p1_v2 / "eval"
cp1.LOGS_DIR = p1_v2 / "logs"
cp1.TMP_ROOT = p1_v2 / "tmp"
import train_f2_cell as tf2
tf2.CACHE_ROOT = cp1.CACHE_ROOT
tf2.MODELS_ROOT = cp1.MODELS_ROOT
tf2.train_and_export_cell({ds!r}, {seed}, force=True, out_dir_override=Path({str(sdir)!r}))
"""
    subprocess.run([GPY, "-u", "-c", snippet], cwd=str(REPO_V2), env=_build_env(gpu_id), check=True)
    assert _f2_done(ds, seed), f"F2 outputs missing after run for {ds} S{seed}"
    return round(perf_counter() - t0, 3)


def run_trans_isolated(ds: str, seed: int, gpu_id: str) -> float:
    if _trans_done(ds, seed):
        print(f"[TRAIN {ds} S{seed}] Trans 4-head already complete, skipping.", flush=True)
        return 0.0
    assert seed != 0, "Refusing to retrain verified Seed 0!"
    t0 = perf_counter()
    cmd = [
        GPY, "-u",
        str(REPO_V2 / "experiments/paper2_recon/thesis_clear_trans_run/causalite_trans_model.py"),
        "--dataset", ds,
        "--seed", str(seed),
        "--force",
    ]
    subprocess.run(cmd, cwd=str(REPO_V2), env=_build_env(gpu_id), check=True)
    assert _trans_done(ds, seed), f"Trans outputs missing after run for {ds} S{seed}"
    return round(perf_counter() - t0, 3)


def run_recover_heads_isolated(ds: str, seed: int, gpu_id: str) -> float:
    if _heads_done(ds, seed):
        print(f"[TRAIN {ds} S{seed}] Recover heads already complete, skipping.", flush=True)
        return 0.0
    assert seed != 0, "Refusing to overwrite verified Seed 0!"
    t0 = perf_counter()
    cmd = [
        GPY, "-u",
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_21/recover_frozen_scores.py"),
        "--mode", "fwd",
        "--dataset", ds,
        "--seeds", str(seed),
        "--force",
    ]
    subprocess.run(cmd, cwd=str(REPO_V2), env=_build_env(gpu_id), check=True)
    assert _heads_done(ds, seed), f"Agg heads outputs missing after run for {ds} S{seed}"
    return round(perf_counter() - t0, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("CLEARSCOPE_E3", "CLEARSCOPE_E5"))
    ap.add_argument("--seeds", required=True, help="Comma-separated seeds, e.g. 1,2,3,4")
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()

    ds = args.dataset.upper()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    timings = {}
    t_all0 = perf_counter()
    for sd in seeds:
        print(f"\n=== [V2 TRAIN {ds} S{sd} on GPU {args.gpu}] ===", flush=True)
        t_f2 = run_f2_isolated(ds, sd, args.gpu)
        t_tr = run_trans_isolated(ds, sd, args.gpu)
        t_hd = run_recover_heads_isolated(ds, sd, args.gpu)
        timings[f"s{sd}"] = {
            "f2_train_sec": t_f2,
            "trans_train_sec": t_tr,
            "recover_heads_sec": t_hd,
            "total_sec": round(t_f2 + t_tr + t_hd, 3),
        }
        print(f"=== [V2 TRAIN DONE {ds} S{sd}] f2={t_f2}s trans={t_tr}s heads={t_hd}s ===", flush=True)

    out_t = BATCH_ROOT / "logs" / f"train_timings_{ds}.json"
    out_t.write_text(json.dumps({
        "dataset": ds, "gpu": args.gpu, "seeds": seeds,
        "total_wall_sec": round(perf_counter() - t_all0, 3),
        "per_seed": timings,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
