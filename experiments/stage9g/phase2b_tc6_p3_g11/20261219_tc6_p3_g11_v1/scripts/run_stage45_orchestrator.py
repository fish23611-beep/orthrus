#!/usr/bin/env python3
"""Resumable Dual-GPU Stage 4 -> Stage 5 Orchestrator for 30 formal cells (6 datasets x 5 seeds).

Queues:
  - GPU 0 (serial, NEVER concurrent): CADETS_E5
  - GPU 1 (serial): CLEARSCOPE_E3 -> CADETS_E3 -> THEIA_E3 -> THEIA_E5 -> CLEARSCOPE_E5

Execution flow:
  1. Stage 4 (Seed 0 on both queues concurrently, each dataset waiting for cache/<DS>/.p3_ready).
  2. Automatic Stage 4 engineering self-check & 6-dataset Seed 0 real-data prefix consistency audit.
  3. Immediately continues WITHOUT human pause into Stage 5 (Seeds 1..4 on the same dual-GPU queues).
  4. Never kills or alters other users' GPU processes; checks GPU free VRAM before each cell and
     staggers cleanly with full contention logging if VRAM is temporarily tight.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
RUN_DIR = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
PY_MSTC = Path("python")
RUNNER = WT / "scripts/run_phase2b_tc6_p3_g11.py"
OVERLAY = WT / "config/experiments/mstc_phase2b_tc6_p3_g11_v1.yml"
SELFCHECK = RUN_DIR / "scripts/stage4_selfcheck_and_prefix.py"

GPU0_DATASETS = ("CADETS_E5",)
GPU1_DATASETS = ("CLEARSCOPE_E3", "CADETS_E3", "THEIA_E3", "THEIA_E5", "CLEARSCOPE_E5")

MIN_FREE_VRAM_MIB = {
    0: 9000,  # CADETS_E5 needs ~5.5-6.5 GiB VRAM
    1: 3500,  # Other 5 datasets need ~1.5-2.5 GiB VRAM
}

_STATE_LOCK = threading.Lock()
_CELL_STATES: dict[str, dict[str, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _query_gpu_status(gpu_id: int) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [int(x.strip()) for x in out.split(",")]
        return {
            "gpu_id": gpu_id,
            "mem_used_mib": parts[0],
            "mem_free_mib": parts[1],
            "mem_total_mib": parts[2],
            "util_pct": parts[3],
            "temp_c": parts[4],
        }
    except Exception as exc:
        return {"gpu_id": gpu_id, "error": str(exc)}


def _append_event(rec: dict[str, Any]) -> None:
    path = RUN_DIR / "logs/cell_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _STATE_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_scheduler_state(phase: str) -> None:
    state_path = RUN_DIR / "logs/scheduler_state.json"
    matrix_path = RUN_DIR / "run_matrix.csv"
    with _STATE_LOCK:
        payload = {
            "orchestrator_pid": os.getpid(),
            "phase": phase,
            "heartbeat_utc": _utc_now(),
            "gpu0_status": _query_gpu_status(0),
            "gpu1_status": _query_gpu_status(1),
            "cells": dict(_CELL_STATES),
        }
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)

        # Update run_matrix.csv statuses cleanly
        if matrix_path.exists():
            with matrix_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            for r in rows:
                cid = r["cell_id"]
                if cid in _CELL_STATES:
                    r["status"] = str(_CELL_STATES[cid].get("status", r["status"]))
            tmp_m = matrix_path.with_suffix(".csv.tmp")
            with tmp_m.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp_m, matrix_path)


def _wait_for_cache(dataset: str, gpu_id: int) -> None:
    ready_file = RUN_DIR / "cache" / dataset / ".p3_ready"
    waited = 0
    while not ready_file.exists():
        if waited % 60 == 0:
            print(f"[GPU{gpu_id}] Waiting for P3 cache {dataset} ({ready_file}) ... ({waited}s)", flush=True)
        time.sleep(10)
        waited += 10


def _wait_for_vram(gpu_id: int, dataset: str, seed: int) -> dict[str, Any]:
    req = MIN_FREE_VRAM_MIB[gpu_id]
    staggered = 0
    while True:
        st = _query_gpu_status(gpu_id)
        free_mib = int(st.get("mem_free_mib", 0))
        if free_mib >= req:
            if staggered > 0:
                print(
                    f"[GPU{gpu_id}] VRAM headroom restored ({free_mib} MiB >= {req} MiB) after {staggered}s stagger for {dataset} S{seed}",
                    flush=True,
                )
            return st
        if staggered % 60 == 0:
            print(
                f"[GPU{gpu_id}] Contention stagger for {dataset} S{seed}: free={free_mib} MiB < {req} MiB "
                f"(used={st.get('mem_used_mib')} MiB, util={st.get('util_pct')}%); waiting 30s without touching other users' processes...",
                flush=True,
            )
            _append_event({
                "event": "vram_contention_stagger",
                "gpu_id": gpu_id,
                "dataset": dataset,
                "seed": seed,
                "gpu_status": st,
                "waited_sec": staggered,
                "ts_utc": _utc_now(),
            })
        time.sleep(30)
        staggered += 30


def _run_one_cell(gpu_id: int, dataset: str, seed: int, phase: str) -> None:
    cid = f"{dataset}__seed_{seed}"
    cell_dir = RUN_DIR / "runs" / dataset / f"seed_{seed}"
    eval_metrics = cell_dir / "eval" / "eval_metrics.json"
    log_path = RUN_DIR / "logs" / f"cell_{dataset}_seed{seed}.log"

    if eval_metrics.exists():
        with _STATE_LOCK:
            _CELL_STATES[cid] = {
                "dataset": dataset,
                "seed": seed,
                "gpu_id": gpu_id,
                "status": "done_reused",
                "log": str(log_path),
                "updated_utc": _utc_now(),
            }
        _write_scheduler_state(phase)
        print(f"[GPU{gpu_id}] {cid} already complete ({eval_metrics}); reusing verified result.", flush=True)
        return

    _wait_for_cache(dataset, gpu_id)
    gpu_before = _wait_for_vram(gpu_id, dataset, seed)

    cmd = [
        str(PY_MSTC),
        str(RUNNER),
        "run_all",
        "--dataset", dataset,
        "--seed", str(seed),
        "--output", str(cell_dir),
        "--cache-root", str(RUN_DIR / "cache"),
        "--overlay", str(OVERLAY),
        "--device", "cuda:0",
        "--resume",
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {cid} gpu={gpu_id} utc={_utc_now()} cmd={' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(WT), env=env, stdout=lf, stderr=subprocess.STDOUT)

        with _STATE_LOCK:
            _CELL_STATES[cid] = {
                "dataset": dataset,
                "seed": seed,
                "gpu_id": gpu_id,
                "status": "running",
                "pid": proc.pid,
                "cwd": str(WT),
                "cmd": " ".join(cmd),
                "log": str(log_path),
                "gpu_before": gpu_before,
                "started_utc": _utc_now(),
                "updated_utc": _utc_now(),
            }
        _write_scheduler_state(phase)
        _append_event({
            "event": "cell_started",
            "cell_id": cid,
            "gpu_id": gpu_id,
            "pid": proc.pid,
            "cwd": str(WT),
            "cmd": " ".join(cmd),
            "log": str(log_path),
            "gpu_before": gpu_before,
            "ts_utc": _utc_now(),
        })
        print(
            f"[GPU{gpu_id}] START {cid} pid={proc.pid} gpu_used={gpu_before.get('mem_used_mib')}MiB "
            f"util={gpu_before.get('util_pct')}% log={log_path.name}",
            flush=True,
        )

        # Heartbeat loop until subprocess finishes
        while proc.poll() is None:
            time.sleep(30)
            with _STATE_LOCK:
                _CELL_STATES[cid]["updated_utc"] = _utc_now()
            _write_scheduler_state(phase)

        rc = proc.returncode
        elapsed = round(time.time() - t0, 2)
        gpu_after = _query_gpu_status(gpu_id)
        lf.write(f"=== END {cid} rc={rc} elapsed={elapsed}s utc={_utc_now()} ===\n")

    status_str = "done" if (rc == 0 and eval_metrics.exists()) else f"failed_rc_{rc}"
    with _STATE_LOCK:
        _CELL_STATES[cid].update({
            "status": status_str,
            "exit_code": int(rc),
            "elapsed_sec": elapsed,
            "gpu_after": gpu_after,
            "finished_utc": _utc_now(),
            "updated_utc": _utc_now(),
        })
    _write_scheduler_state(phase)
    _append_event({
        "event": "cell_finished",
        "cell_id": cid,
        "gpu_id": gpu_id,
        "pid": proc.pid,
        "exit_code": int(rc),
        "elapsed_sec": elapsed,
        "status": status_str,
        "gpu_after": gpu_after,
        "ts_utc": _utc_now(),
    })
    print(f"[GPU{gpu_id}] END {cid} status={status_str} rc={rc} elapsed={elapsed:.1f}s", flush=True)
    if status_str != "done":
        raise RuntimeError(f"Cell {cid} failed with rc={rc}; inspect {log_path}")


def _run_queue(gpu_id: int, tasks: list[tuple[str, int]], phase: str, errors: list[str]) -> None:
    try:
        for ds, seed in tasks:
            _run_one_cell(gpu_id, ds, seed, phase)
    except Exception as exc:
        msg = f"[GPU{gpu_id}] Queue aborted in {phase}: {exc}"
        print(msg, flush=True)
        errors.append(msg)


def main() -> None:
    print(f"[ORCHESTRATOR] START pid={os.getpid()} utc={_utc_now()}", flush=True)

    # ---- STAGE 4: Six Seed 0 cells on GPU 0 (CADETS_E5) and GPU 1 (5 datasets) ----
    s4_errors: list[str] = []
    t0_s4 = threading.Thread(target=_run_queue, args=(0, [(d, 0) for d in GPU0_DATASETS], "stage4_seed0", s4_errors))
    t1_s4 = threading.Thread(target=_run_queue, args=(1, [(d, 0) for d in GPU1_DATASETS], "stage4_seed0", s4_errors))
    t0_s4.start()
    t1_s4.start()
    t0_s4.join()
    t1_s4.join()
    if s4_errors:
        _write_scheduler_state("stage4_failed")
        raise SystemExit(1)

    # ---- STAGE 4 SELF-CHECK & PREFIX CONSISTENCY AUDIT ----
    print(f"[ORCHESTRATOR] All 6 Seed 0 cells finished! Running Stage 4 self-check & prefix audit...", flush=True)
    _write_scheduler_state("stage4_selfcheck")
    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""
    env_cpu["PYTHONDONTWRITEBYTECODE"] = "1"
    sc_log = RUN_DIR / "logs/stage4_selfcheck.log"
    with sc_log.open("w", encoding="utf-8") as sf:
        p_sc = subprocess.run([str(PY_MSTC), str(SELFCHECK)], cwd=str(WT), env=env_cpu, stdout=sf, stderr=subprocess.STDOUT)
    if p_sc.returncode != 0:
        _write_scheduler_state("stage4_selfcheck_failed")
        print(f"[ORCHESTRATOR] Stage 4 self-check FAILED (rc={p_sc.returncode}); see {sc_log}", flush=True)
        raise SystemExit(p_sc.returncode)
    print(f"[ORCHESTRATOR] Stage 4 self-check PASSED! Automatically continuing into Stage 5 (Seeds 1-4)...", flush=True)

    # ---- STAGE 5: Remaining 24 cells (Seeds 1..4) on identical dual-GPU queues ----
    gpu0_s5 = [(d, s) for s in (1, 2, 3, 4) for d in GPU0_DATASETS]
    gpu1_s5 = [(d, s) for s in (1, 2, 3, 4) for d in GPU1_DATASETS]
    s5_errors: list[str] = []
    t0_s5 = threading.Thread(target=_run_queue, args=(0, gpu0_s5, "stage5_seeds1_4", s5_errors))
    t1_s5 = threading.Thread(target=_run_queue, args=(1, gpu1_s5, "stage5_seeds1_4", s5_errors))
    t0_s5.start()
    t1_s5.start()
    t0_s5.join()
    t1_s5.join()
    if s5_errors:
        _write_scheduler_state("stage5_failed")
        raise SystemExit(1)

    _write_scheduler_state("all_30_cells_complete")
    print(f"[ORCHESTRATOR] ALL 30/30 CELLS COMPLETE! utc={_utc_now()}", flush=True)


if __name__ == "__main__":
    main()
