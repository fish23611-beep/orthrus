#!/usr/bin/env python3
"""Dual-RTX-4090 Physical-Core-Pinned Queue Scheduler with Epoch 1-2 Watchdog Gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
PYTHON_BIN = "/home/yby/mstc/envs/mstc-pids/bin/python"
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "run_mstc_phase2_semantic.py"
OVERLAY_DIR = REPO_ROOT / "config" / "experiments" / "paper_final"

NORM_CACHE_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache")
RAW_CACHE_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1/features_cache_raw_train_only")
ARTIFACT_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_paper_final_v1")
EXP_OUT_ROOT = REPO_ROOT / "analyses" / "paper_final_experiments"
LOG_DIR = EXP_OUT_ROOT / "logs"

# Ordered longest-first: E5 multiscale -> E5 single-scale -> E3 multiscale -> E3 single-scale
EXPERIMENT_SPECS: list[tuple[str, Path]] = [
    ("ablation_wo_norm_colddrop", RAW_CACHE_ROOT),
    ("ablation_wo_semhead", NORM_CACHE_ROOT),
    ("backbone_mstc_vanilla", RAW_CACHE_ROOT),
    ("backbone_gatv2_ours", NORM_CACHE_ROOT),
    ("backbone_graphtransformer_ours", NORM_CACHE_ROOT),
    ("backbone_graphsage_ours", NORM_CACHE_ROOT),
    ("backbone_graphtransformer_vanilla", RAW_CACHE_ROOT),
    ("backbone_gatv2_vanilla", RAW_CACHE_ROOT),
    ("backbone_graphsage_vanilla", RAW_CACHE_ROOT),
]

DATASETS = ("THEIA_E5", "THEIA_E3")

EV_RATE_RE = re.compile(r"ev/s=([0-9]+(?:\.[0-9]+)?)")
EPOCH_DONE_RE = re.compile(r"\[Epoch\s+(\d+)/(\d+).*?\]\s+train_ev/s=([0-9]+(?:\.[0-9]+)?)")


def build_job_queue() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for ds in DATASETS:
        for exp_id, cache_root in EXPERIMENT_SPECS:
            run_dir = ARTIFACT_ROOT / exp_id / ds / "seed0-12epoch"
            overlay = OVERLAY_DIR / f"{exp_id}.yml"
            jobs.append(
                {
                    "job_id": f"{exp_id}__{ds}",
                    "exp_id": exp_id,
                    "dataset": ds,
                    "overlay": overlay,
                    "cache_root": cache_root,
                    "run_dir": run_dir,
                    "log_path": LOG_DIR / f"{exp_id}__{ds}.log",
                }
            )
    return jobs


def is_train_done(job: dict[str, Any]) -> bool:
    mf = job["run_dir"] / "frozen_val_manifest.json"
    if not mf.exists():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data.get("test_read") is False and (job["run_dir"] / "best_checkpoint.pt").exists()
    except Exception:
        return False


def is_eval_done(job: dict[str, Any]) -> bool:
    eval_dir = job["run_dir"] / "test_eval"
    return (eval_dir / "test_event_scores.npz").exists() and (eval_dir / "dual_track_metrics.json").exists()


def query_gpu_stats() -> dict[int, dict[str, float]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    stats: dict[int, dict[str, float]] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            stats[int(parts[0])] = {
                "gpu_util": float(parts[1]),
                "mem_used_mib": float(parts[2]),
            }
    return stats


def make_slot_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["NUMEXPR_NUM_THREADS"] = "4"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_job(job: dict[str, Any], gpu_id: int, slot_cores: str) -> subprocess.Popen[str]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    need_train = not is_train_done(job)
    need_eval = not is_eval_done(job)
    parts: list[str] = []
    if need_train:
        parts.append(
            f"taskset -c {slot_cores} {PYTHON_BIN} {RUNNER_SCRIPT} train "
            f"--dataset {job['dataset']} --output {job['run_dir']} "
            f"--cache-root {job['cache_root']} --overlay {job['overlay']} "
            f"--device cuda --seed 0"
        )
    if need_eval:
        parts.append(
            f"taskset -c {slot_cores} {PYTHON_BIN} {RUNNER_SCRIPT} evaluate "
            f"--dataset {job['dataset']} --frozen-run {job['run_dir']} "
            f"--output {job['run_dir'] / 'test_eval'} --overlay {job['overlay']} "
            f"--device cuda --batch-size 2048"
        )
    cmd_str = " && ".join(parts)
    fh = job["log_path"].open("a", encoding="utf-8")
    fh.write(f"\n=== LAUNCH gpu={gpu_id} cores={slot_cores} ts={time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    fh.write(f"CMD: {cmd_str}\n")
    fh.flush()
    proc = subprocess.Popen(
        ["bash", "-lc", cmd_str],
        stdout=fh,
        stderr=subprocess.STDOUT,
        env=make_slot_env(gpu_id),
        text=True,
    )
    job["_log_fh"] = fh
    job["gpu_id"] = gpu_id
    job["start_ts"] = time.time()
    return proc


def parse_latest_throughput(log_path: Path) -> tuple[float | None, int]:
    if not log_path.exists():
        return None, 0
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    ep_matches = EPOCH_DONE_RE.findall(txt)
    if ep_matches:
        ep_num = int(ep_matches[-1][0])
        rate = float(ep_matches[-1][2])
        return rate, ep_num
    step_matches = EV_RATE_RE.findall(txt)
    if step_matches:
        return float(step_matches[-1]), 1
    return None, 0


def run_watchdog_check(active: dict[int, tuple[dict[str, Any], subprocess.Popen[str]]]) -> dict[str, Any]:
    """Monitor batch 1 until both jobs report throughput in Epoch 1-2 and verify system health."""
    print("[WATCHDOG] Monitoring first 2 GPU slots for Epoch 1-2 throughput, GPU util, and loadavg...", flush=True)
    deadline = time.time() + 600.0
    samples: list[dict[str, Any]] = []
    while time.time() < deadline:
        time.sleep(25.0)
        load1, load5, load15 = os.getloadavg()
        gpu_stats = query_gpu_stats()
        rates: dict[int, float | None] = {}
        epochs_seen: dict[int, int] = {}
        all_alive = True
        for gid, (job, proc) in active.items():
            if proc.poll() is not None and proc.returncode != 0:
                raise RuntimeError(f"Watchdog: job {job['job_id']} exited early with code {proc.returncode}")
            if proc.poll() is not None:
                all_alive = False
            rate, ep = parse_latest_throughput(job["log_path"])
            rates[gid] = rate
            epochs_seen[gid] = ep

        sample = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
            "gpu_stats": gpu_stats,
            "rates_ev_s": rates,
            "epochs_seen": epochs_seen,
        }
        samples.append(sample)
        print(
            f"  [WATCHDOG] load1={load1:.2f} | "
            f"GPU0 util={gpu_stats[0]['gpu_util']:.0f}% rate={rates.get(0)} | "
            f"GPU1 util={gpu_stats[1]['gpu_util']:.0f}% rate={rates.get(1)}",
            flush=True,
        )

        # Fail fast on CPU spin deadlock
        max_gpu_util = max(gpu_stats[0]["gpu_util"], gpu_stats[1]["gpu_util"])
        if load1 > 24.0 and max_gpu_util < 10.0:
            for _, (_, proc) in active.items():
                proc.terminate()
            raise RuntimeError(
                f"WATCHDOG ABORT: CPU thread spin suspected (load1={load1:.2f} > 24, max_gpu_util={max_gpu_util:.1f}% < 10%)"
            )

        if all(r is not None for r in rates.values()):
            assert all(r is not None for r in rates.values())
            if all((r or 0.0) >= 15000.0 for r in rates.values()) and load1 <= 24.0:
                report = {
                    "passed": True,
                    "samples": samples,
                }
                (EXP_OUT_ROOT / "watchdog_health.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print("[WATCHDOG PASSED] Throughput and GPU health confirmed; releasing full 18-job queue.", flush=True)
                return report
        if not all_alive:
            break

    raise RuntimeError("Watchdog timed out without healthy throughput samples from both GPUs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-jobs", type=int, default=0, help="0 = run full queue")
    parser.add_argument("--skip-watchdog", action="store_true")
    args = parser.parse_args()

    nproc = os.cpu_count() or 32
    if nproc == 32:
        # Hybrid i9-13900K (0-15 = 8 P-cores w/ HT, 16-31 = 16 E-cores):
        # split P-cores and E-cores symmetrically across both GPU slots (4 P + 8 E each).
        slot_cores = {0: "0-7,16-23", 1: "8-15,24-31"}
    else:
        half = nproc // 2
        slot_cores = {0: f"0-{half - 1}", 1: f"{half}-{nproc - 1}"}
    print(f"[SCHEDULER] nproc={nproc}, GPU0 cores={slot_cores[0]}, GPU1 cores={slot_cores[1]}", flush=True)

    all_jobs = build_job_queue()
    pending = [j for j in all_jobs if not (is_train_done(j) and is_eval_done(j))]
    if args.max_jobs > 0:
        pending = pending[: args.max_jobs]

    print(f"[SCHEDULER] Total jobs={len(all_jobs)}, pending={len(pending)}", flush=True)
    if not pending:
        print("[SCHEDULER] All jobs already completed!", flush=True)
        return

    active: dict[int, tuple[dict[str, Any], subprocess.Popen[str]]] = {}
    idx = 0

    # Launch initial batch (up to 2 slots)
    for gid in (0, 1):
        if idx < len(pending):
            job = pending[idx]
            idx += 1
            proc = launch_job(job, gid, slot_cores[gid])
            active[gid] = (job, proc)
            print(f"[DISPATCH] GPU{gid} ({slot_cores[gid]}) -> {job['job_id']}", flush=True)

    if len(active) == 2 and not args.skip_watchdog:
        run_watchdog_check(active)

    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    while active or idx < len(pending):
        time.sleep(15.0)
        for gid in list(active.keys()):
            job, proc = active[gid]
            rc = proc.poll()
            if rc is not None:
                job["_log_fh"].close()
                elapsed = round(time.time() - job["start_ts"], 2)
                del active[gid]
                if rc == 0 and is_train_done(job) and is_eval_done(job):
                    print(f"[DONE] GPU{gid} {job['job_id']} in {elapsed:.1f}s", flush=True)
                    completed.append({"job_id": job["job_id"], "gpu_id": gid, "elapsed_sec": elapsed})
                else:
                    print(f"[FAILED] GPU{gid} {job['job_id']} rc={rc} after {elapsed:.1f}s", flush=True)
                    failed.append({"job_id": job["job_id"], "gpu_id": gid, "rc": rc, "elapsed_sec": elapsed})

                if idx < len(pending) and not failed:
                    nxt = pending[idx]
                    idx += 1
                    nxt_proc = launch_job(nxt, gid, slot_cores[gid])
                    active[gid] = (nxt, nxt_proc)
                    print(f"[DISPATCH] GPU{gid} ({slot_cores[gid]}) -> {nxt['job_id']}", flush=True)

        if failed and not active:
            break

    status = {
        "completed": completed,
        "failed": failed,
        "total_jobs_in_matrix": len(all_jobs),
        "remaining_incomplete": [j["job_id"] for j in all_jobs if not (is_train_done(j) and is_eval_done(j))],
    }
    (EXP_OUT_ROOT / "queue_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if failed or status["remaining_incomplete"]:
        raise SystemExit(1)
    print("[SCHEDULER] Full 18-job queue completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
