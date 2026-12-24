#!/usr/bin/env python3
"""Resumable (dataset, seed, stage) Orchestrator for TC6 F2/P1 vs MSTC 9G.

Runs inside independent tmux session `p1_tc6`:
  - Smart CPU/GPU overlap: when both GPUs are occupied by existing `tuned_gpu{0,1}` queues,
    builds aligned TC6 caches + W2V + View B/C on CPU (nice -n 15 ionice -c 3) first, checking
    after each dataset if an unclaimed free GPU has opened up.
  - S0 priority order: THEIA_E3 -> CLEARSCOPE_E5 -> CLEARSCOPE_E3 -> CADETS_E3 -> THEIA_E5 -> CADETS_E5.
    Updates `pilot_s0.md` immediately after each S0 dataset; runs future-truncation prefix causality
    audit on THEIA_E3 S0; auto-continues S1..S4 without manual confirmation.
  - Strict subprocess isolation: GPU training (`train_f2_cell.py`) and CPU streaming evaluation
    (`eval_stream_cell.py`) ALWAYS run in separate fresh subprocesses (1 seed at a time).
  - Hard disk circuit-breaker: checks `. >= 15 GiB` and `/ >= 3 GiB` before every write;
    cleans OUT_ROOT/tmp first and safely pauses with saved `state.json` if still below redline.
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_p1_tc6 import (
    CACHE_ROOT,
    EVAL_ROOT,
    LOGS_DIR,
    MODELS_ROOT,
    MSTC_PYTHON,
    OUT_ROOT,
    S0_DATASET_ORDER,
    SCRIPTS_DIR,
    SEEDS_5,
    DiskRedlineError,
    check_disk_or_pause,
    cleanup_out_tmp,
    disk_free_gib,
    ensure_dirs,
    find_free_unclaimed_gpu,
    log,
    read_json,
    set_isolated_tmp_env,
    write_json,
)

STATE_PATH = OUT_ROOT / "state.json"


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _is_cache_done(ds: str) -> bool:
    cdir = CACHE_ROOT / ds
    req = (
        "events_train.npz", "events_val.npz", "events_test.npz",
        "node_meta.npz", "active_vt_uuids.npz", "vocab.json",
        "tpl_w2v.npy", "tv_cat_seen.npy", "vb_scores.npz",
        "viewc_models.pkl", "cache_manifest.json",
    )
    return all((cdir / fn).exists() for fn in req)


def _is_train_done(ds: str, sd: int) -> bool:
    mdir = MODELS_ROOT / ds / f"s{sd}"
    return all((mdir / fn).exists() for fn in ("best_checkpoint.pt", "val_S2_mean.npy", "test_S2_mean.npy", "train_summary.json"))


def _is_eval_done(ds: str, sd: int) -> bool:
    edir = EVAL_ROOT / ds / f"s{sd}"
    return (edir / "eval_result.json").exists() and (edir / "predictions.json").exists()


def _save_state(
    status: str,
    phase: str,
    current_task: str,
    waiting_for_gpu: bool,
    gpu_info: list[dict[str, Any]] | None = None,
    last_error: str | None = None,
) -> None:
    caches_done = [d for d in S0_DATASET_ORDER if _is_cache_done(d)]
    s0_done = [d for d in S0_DATASET_ORDER if _is_eval_done(d, 0)]
    all_train_done = sum(1 for d in S0_DATASET_ORDER for s in SEEDS_5 if _is_train_done(d, s))
    all_eval_done = sum(1 for d in S0_DATASET_ORDER for s in SEEDS_5 if _is_eval_done(d, s))
    write_json(STATE_PATH, {
        "updated_at": _now_iso(),
        "pid": os.getpid(),
        "status": status,
        "phase": phase,
        "current_task": current_task,
        "waiting_for_gpu": bool(waiting_for_gpu),
        "disk_free_gib": disk_free_gib(),
        "progress": {
            "caches_done": f"{len(caches_done)}/6",
            "caches_done_list": caches_done,
            "s0_eval_done": f"{len(s0_done)}/6",
            "s0_eval_done_list": s0_done,
            "train_cells_done": f"{all_train_done}/30",
            "eval_cells_done": f"{all_eval_done}/30",
        },
        "gpu_snapshot": gpu_info or [],
        "last_error": last_error,
    })


def _run_subproc(
    cmd: list[str],
    log_path: Path,
    *,
    env_override: dict[str, str] | None = None,
    low_prio: bool = False,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = set_isolated_tmp_env(dict(os.environ))
    if env_override:
        env.update(env_override)
    full_cmd = (["nice", "-n", "15", "ionice", "-c", "3"] + cmd) if low_prio else cmd
    log(f"[EXEC] {' '.join(full_cmd)} (log={log_path.name})")
    with log_path.open("a", encoding="utf-8") as lfh:
        lfh.write(f"\n=== [{_now_iso()}] CMD: {' '.join(full_cmd)} ===\n")
        lfh.flush()
        proc = subprocess.Popen(
            full_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lfh.write(line)
            lfh.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Subprocess failed (rc={rc}): {' '.join(cmd)} (see {log_path})")


def _run_cache_dataset(ds: str) -> None:
    if _is_cache_done(ds):
        return
    check_disk_or_pause(f"queue_cache_{ds}")
    _save_state("RUNNING", "cache_build_cpu", f"cache:{ds}", waiting_for_gpu=False)
    _run_subproc(
        [MSTC_PYTHON, "-u", str(SCRIPTS_DIR / "build_tc6_p1_cache.py"), "--datasets", ds],
        LOGS_DIR / f"cache_{ds}.log",
        env_override={"CUDA_VISIBLE_DEVICES": ""},
        low_prio=True,
    )
    cleanup_out_tmp()


def _run_report(pilot_only: bool = False) -> None:
    cmd = [MSTC_PYTHON, "-u", str(SCRIPTS_DIR / "compile_reports.py")]
    if pilot_only:
        cmd.append("--pilot-only")
    _run_subproc(
        cmd,
        LOGS_DIR / "compile_reports.log",
        env_override={"CUDA_VISIBLE_DEVICES": ""},
        low_prio=True,
    )


def _run_eval_cell(ds: str, sd: int) -> None:
    if _is_eval_done(ds, sd):
        return
    check_disk_or_pause(f"queue_eval_{ds}_S{sd}")
    _save_state("RUNNING", "streaming_eval_cpu", f"eval:{ds}:S{sd}", waiting_for_gpu=False)
    cmd = [MSTC_PYTHON, "-u", str(SCRIPTS_DIR / "eval_stream_cell.py"), "--dataset", ds, "--seed", str(sd)]
    if ds == "THEIA_E3" and sd == 0:
        cmd.append("--verify-prefix")
    _run_subproc(
        cmd,
        LOGS_DIR / f"eval_{ds}_S{sd}.log",
        env_override={"CUDA_VISIBLE_DEVICES": ""},
        low_prio=True,
    )
    cleanup_out_tmp()


def _wait_for_free_gpu_or_do_cpu_work(target_label: str) -> int:
    """Before sleeping for a GPU, build any remaining pending CPU caches!
    Once all 6 caches exist, wait cleanly in-process (polling every 60s) until an unclaimed GPU frees up."""
    while True:
        check_disk_or_pause(f"wait_gpu_{target_label}")
        gpu_id, infos = find_free_unclaimed_gpu()
        if gpu_id is not None:
            log(f"[GPU_READY] Selected free unclaimed GPU {gpu_id} for {target_label}")
            return gpu_id

        # While both GPUs are busy, build the next pending CPU cache so ZERO wall-clock time is wasted!
        next_cache = next((d for d in S0_DATASET_ORDER if not _is_cache_done(d)), None)
        if next_cache is not None:
            log(
                f"[CPU_OVERLAP] Both GPUs busy ({[(i.get('gpu_id'), i.get('queue_reason'), i.get('mem_used_mib')) for i in infos]}); "
                f"building aligned CPU cache for {next_cache} first..."
            )
            _run_cache_dataset(next_cache)
            continue

        # Also run any pending CPU evals for cells whose training is already done!
        pending_eval = next(
            ((d, s) for s in SEEDS_5 for d in S0_DATASET_ORDER if _is_train_done(d, s) and not _is_eval_done(d, s)),
            None,
        )
        if pending_eval is not None:
            d_ev, s_ev = pending_eval
            log(f"[CPU_OVERLAP] Both GPUs busy; running ready CPU eval for {d_ev} S{s_ev}...")
            _run_eval_cell(d_ev, s_ev)
            _run_report(pilot_only=False)
            continue

        summary_g = ", ".join(
            f"gpu{i.get('gpu_id')}:claimed={i.get('queue_claimed')}({i.get('queue_reason')}),mem={i.get('mem_used_mib')}MiB,cprocs={len(i.get('compute_procs', []))}"
            for i in infos
        )
        log(f"[WAIT_GPU] All 6 CPU caches ready; waiting 60s for unclaimed free GPU before {target_label} | {summary_g}")
        _save_state("WAITING_FOR_GPU", "waiting_for_gpu", target_label, waiting_for_gpu=True, gpu_info=infos)
        time.sleep(60)


def _run_train_cell(ds: str, sd: int) -> None:
    if _is_train_done(ds, sd):
        return
    if not _is_cache_done(ds):
        _run_cache_dataset(ds)
    gpu_id = _wait_for_free_gpu_or_do_cpu_work(f"train:{ds}:S{sd}")
    check_disk_or_pause(f"queue_train_{ds}_S{sd}")
    _, infos = find_free_unclaimed_gpu()
    _save_state("RUNNING", "f2_train_gpu", f"train:{ds}:S{sd}:gpu{gpu_id}", waiting_for_gpu=False, gpu_info=infos)
    _run_subproc(
        [MSTC_PYTHON, "-u", str(SCRIPTS_DIR / "train_f2_cell.py"), "--dataset", ds, "--seed", str(sd)],
        LOGS_DIR / f"train_{ds}_S{sd}.log",
        env_override={"CUDA_VISIBLE_DEVICES": str(gpu_id)},
        low_prio=False,
    )
    cleanup_out_tmp()


def main() -> None:
    ensure_dirs()
    set_isolated_tmp_env()
    log(f"=== p1_tc6 Orchestrator START (PID={os.getpid()}) ===")
    df = disk_free_gib()
    log(f"[INIT] Disk free: /={df['/']:.2f}GiB, .={df['.']:.2f}GiB")

    try:
        # Phase 1: S0 Pilot (exact priority order) -> updates pilot_s0.md after EVERY dataset!
        for ds in S0_DATASET_ORDER:
            if not _is_cache_done(ds):
                _run_cache_dataset(ds)
            if not _is_train_done(ds, 0):
                _run_train_cell(ds, 0)
            if not _is_eval_done(ds, 0):
                _run_eval_cell(ds, 0)
            _run_report(pilot_only=False)

        log("=== S0 Pilot (6/6) COMPLETE — Auto-continuing S1..S4 without changing method ===")

        # Phase 2: S1..S4 (all 6 datasets x seeds 1..4; 1 seed at a time, CADETS_E5 isolated)
        for sd in (1, 2, 3, 4):
            for ds in S0_DATASET_ORDER:
                if not _is_train_done(ds, sd):
                    _run_train_cell(ds, sd)
                if not _is_eval_done(ds, sd):
                    _run_eval_cell(ds, sd)
                _run_report(pilot_only=False)

        # Finalize reports & cleanup
        cleanup_out_tmp()
        _run_report(pilot_only=False)
        _, infos = find_free_unclaimed_gpu()
        _save_state("COMPLETED", "done", "all_30_cells_complete", waiting_for_gpu=False, gpu_info=infos)
        log("=== ALL 30 CELLS & 4 DELIVERABLES COMPLETED SUCCESSFULLY ===")

    except DiskRedlineError as derr:
        log(f"[PAUSED_DISK_LOW] {derr}")
        _save_state("PAUSED_DISK_LOW", "disk_redline_pause", "paused", waiting_for_gpu=False, last_error=str(derr))
        sys.exit(2)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        log(f"[FATAL_ERROR] {exc}\n{tb}")
        _save_state("FAILED", "error", "halted_on_error", waiting_for_gpu=False, last_error=tb[-4000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
