#!/usr/bin/env python3
"""All-8 Methods x 6 Datasets x 5 Seeds Completion Queue (5 PM6 Baselines S1..S4 = 120 cells).

Strictly read-only on all historical directories (Stage 7, 8B, 9B, 9G, 9G_freeze, PM6 Repro, P3).
Reuses Stage 8B's non-invasive `stage8b_pm6_launcher.py`, Stage 9B's `stage9b_eval_and_adp.py --eval-cell`,
and Stage 7's `benchmark_manifest.json` verbatim.

Anti-OOM Dual-GPU Partition (125 GiB host RAM safety line — NEVER two CADETS_E5 jobs concurrently):
  - GPU 0 (`--gpu 0`, `taskset -c 0-7,16-23`, 20 cells):
      Strictly `CADETS_E5` S1..S4 ordered by: MAGIC -> THREATRACE -> FLASH -> NODLINK -> KAIROS.
  - GPU 1 (`--gpu 1`, `taskset -c 8-15,24-31`, 100 cells):
      Strictly `CLEARSCOPE_E3, CADETS_E3, THEIA_E3, THEIA_E5, CLEARSCOPE_E5` S1..S4 ordered by:
      MAGIC -> THREATRACE -> FLASH -> NODLINK -> KAIROS.

Features:
  - Read-only S0 config preflight check asserting zero CLI deviation from completed S0 cells.
  - Per-cell checkpointing & strict completeness verification (resumable; skips verified DONE cells).
  - Strict single-cell failure isolation: logs exceptions to `logs/failures.jsonl` (flock-protected)
    and continues to remaining cells so an overnight 120-cell run never aborts.
  - Immediate post-cell cleanup of heavy `work_art/` & `/dev/shm` DuckDB temps in `finally:` to
    keep `/mnt/datadisk` usage minimal while preserving `node_preds.npz`, eval JSONs, configs, and logs.
  - Automatically triggers mutex-locked `summarize_all8_5seed.py` whenever any baseline hits 30/30
    or when a GPU queue finishes.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CELLS_DIR = OUT_DIR / "cells"
WORK_ART_DIR = OUT_DIR / "work_art"
TMP_DIR = OUT_DIR / "tmp"
LOGS_DIR = OUT_DIR / "logs"
FAILURES_JSONL = LOGS_DIR / "failures.jsonl"
DUCKDB_SHM_BASE = Path("/dev/shm/yby_all8_duckdb")

# Strictly read-only historical references
MSTC_ROOT = Path(__import__("os").environ.get("BASELINE_ROOT", Path(__file__).resolve().parents[2]))
STAGE7_DIR = MSTC_ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
STAGE8_DIR = MSTC_ROOT / "phase2b_tc6_stage8/20261220_stage8_v1"
STAGE9_DIR = MSTC_ROOT / "phase2b_tc6_stage9/20261221_stage9_v1"
MANIFEST_PATH = STAGE7_DIR / "benchmark_manifest.json"
S8_PM6_LAUNCHER = STAGE8_DIR / "scripts/stage8b_pm6_launcher.py"
S9_EVAL_SCRIPT = Path(__file__).resolve().parents[3] / "stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts/stage9b_eval_and_adp.py"

PM6_ROOT = MSTC_ROOT / "pidsmaker_5baselines_repro"
PM6_PY = PM6_ROOT / "envs/pidsmaker6/bin/python"
MSTC_PY = Path(__import__("sys").executable)
DATASETS_DIR = Path(__import__("os").environ.get("TC_DATASETS","experiments/stage9g/pidsmaker/datasets"))
XDG_RUNTIME = Path("/dev/shm/yby_pm6_xdg")
NLTK_TAR = PM6_ROOT / "cache/nltk_punkt_tab.tar.gz"

BASELINES_5 = ("MAGIC", "THREATRACE", "FLASH", "NODLINK", "KAIROS")
GPU0_DATASETS = ("CADETS_E5",)
GPU1_DATASETS = ("CLEARSCOPE_E3", "CADETS_E3", "THEIA_E3", "THEIA_E5", "CLEARSCOPE_E5")
SEEDS_1_4 = (1, 2, 3, 4)

# Exact S0 best_model_selection mapping (100% identical to Stage 8B & PM6 Repro S0!)
PM6_BMS = {
    "MAGIC": "last_epoch",
    "THREATRACE": "last_epoch",
    "FLASH": "last_epoch",
    "NODLINK": "min_val_loss",
    "KAIROS": "min_val_loss",
}

MIN_VRAM_MIB = {
    ("THREATRACE", "CLEARSCOPE_E3"): 1200,
    ("THREATRACE", "CADETS_E3"): 1200,
    ("THREATRACE", "THEIA_E3"): 1500,
    ("THREATRACE", "THEIA_E5"): 2000,
    ("THREATRACE", "CLEARSCOPE_E5"): 1500,
    ("THREATRACE", "CADETS_E5"): 2500,
    ("MAGIC", "CLEARSCOPE_E3"): 2000,
    ("MAGIC", "CADETS_E3"): 2500,
    ("MAGIC", "THEIA_E3"): 4500,
    ("MAGIC", "THEIA_E5"): 13500,
    ("MAGIC", "CLEARSCOPE_E5"): 3500,
    ("MAGIC", "CADETS_E5"): 6000,
    ("FLASH", "CLEARSCOPE_E3"): 1500,
    ("FLASH", "CADETS_E3"): 1500,
    ("FLASH", "THEIA_E3"): 1500,
    ("FLASH", "THEIA_E5"): 2000,
    ("FLASH", "CLEARSCOPE_E5"): 2000,
    ("FLASH", "CADETS_E5"): 3000,
    ("NODLINK", "CLEARSCOPE_E3"): 2500,
    ("NODLINK", "CADETS_E3"): 3000,
    ("NODLINK", "THEIA_E3"): 6000,
    ("NODLINK", "THEIA_E5"): 11000,
    ("NODLINK", "CLEARSCOPE_E5"): 5500,
    ("NODLINK", "CADETS_E5"): 19000,
    ("KAIROS", "CLEARSCOPE_E3"): 3500,
    ("KAIROS", "CADETS_E3"): 4200,
    ("KAIROS", "THEIA_E3"): 5200,
    ("KAIROS", "THEIA_E5"): 9500,
    ("KAIROS", "CLEARSCOPE_E5"): 7200,
    ("KAIROS", "CADETS_E5"): 15000,
}

# Per-cell generous timeout (CADETS_E5 KAIROS took ~2.9h at S0 -> allow 10h)
CELL_TIMEOUT_SEC = {
    "CADETS_E5": 36000,
    "THEIA_E5": 18000,
    "CLEARSCOPE_E5": 18000,
    "THEIA_E3": 10800,
    "CADETS_E3": 10800,
    "CLEARSCOPE_E3": 7200,
}


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_gpu_queue(gpu_idx: int) -> list[dict[str, Any]]:
    datasets = GPU0_DATASETS if gpu_idx == 0 else GPU1_DATASETS
    items: list[dict[str, Any]] = []
    for bl in BASELINES_5:
        for ds in datasets:
            for s in SEEDS_1_4:
                items.append({"baseline": bl, "dataset": ds, "seed": s, "gpu_idx": gpu_idx})
    return items


def audit_s0_configs_readonly() -> dict[str, Any]:
    """Read-only preflight audit verifying our CLI flags & BMS match Stage 8B + PM6 Repro S0 100%."""
    s8_cells = STAGE8_DIR / "baselines_8b/cells"
    pm6_logs = PM6_ROOT / "logs"
    checked = 0
    for bl in BASELINES_5:
        expected_bms = PM6_BMS[bl]
        # Verify Stage 8B CADETS_E3 & CADETS_E5 S0 commands
        for ds in ("CADETS_E3", "CADETS_E5"):
            p = s8_cells / f"{bl}_{ds}_S0/config_and_threshold.json"
            assert p.exists(), f"Missing Stage 8B S0 reference: {p}"
            cmd_str = str(json.loads(p.read_text(encoding="utf-8")).get("cmd", ""))
            assert f"--evaluation.best_model_selection={expected_bms}" in cmd_str, (
                f"BMS mismatch on Stage 8B {bl} {ds}: expected {expected_bms}, cmd={cmd_str}"
            )
            assert "--training.deterministic=True" in cmd_str
            assert "--tuned" not in cmd_str
            checked += 1
        # Verify PM6 Repro THEIA_E3 & THEIA_E5 S0 resources
        for ds in ("THEIA_E3", "THEIA_E5"):
            stem = "THEIA_E3_threatrace_phase1_accept_seed0" if (bl == "THREATRACE" and ds == "THEIA_E3") else f"{ds}_{bl.lower()}_seed0_b1"
            rp = pm6_logs / f"{stem}_resources.json"
            assert rp.exists(), f"Missing PM6 Repro S0 reference: {rp}"
            rd = json.loads(rp.read_text(encoding="utf-8"))
            assert str(rd.get("best_model_selection")) == expected_bms, (
                f"BMS mismatch on PM6 Repro {bl} {ds}: expected {expected_bms}, got {rd.get('best_model_selection')}"
            )
            checked += 1
    return {"checked_s0_refs": checked, "bms_map": dict(PM6_BMS), "ok": True}


def ensure_nltk_runtime() -> None:
    nltk_dir = XDG_RUNTIME / "pidsmaker" / "nltk_data"
    punkt_dir = nltk_dir / "tokenizers" / "punkt_tab"
    if punkt_dir.exists():
        return
    lock_p = OUT_DIR / "nltk_init.lock"
    with lock_p.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not punkt_dir.exists():
                (XDG_RUNTIME / "pidsmaker").mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(XDG_RUNTIME, 0o755)
                    os.chmod(XDG_RUNTIME / "pidsmaker", 0o755)
                except OSError:
                    pass
                with tarfile.open(NLTK_TAR, "r:gz") as tf:
                    tf.extractall(XDG_RUNTIME / "pidsmaker")
                try:
                    os.chmod(nltk_dir, 0o755)
                except OSError:
                    pass
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def gpu_free_mib(gpu_idx: int) -> int:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(raw.splitlines()[0].strip())
    except Exception:
        return 0


def datadisk_free_gib() -> float:
    st = os.statvfs(".")
    return round((st.f_bavail * st.f_frsize) / (1024**3), 2)


def is_cell_verified_done(bl: str, ds: str, seed: int, manifest: dict[str, Any]) -> bool:
    """Strict completeness validation so resumable runs only skip verified intact cells."""
    cdir = CELLS_DIR / f"{bl}_{ds}_S{seed}"
    st_p = cdir / "STATUS.json"
    ev_p = cdir / "unified_eval.json"
    npz_p = cdir / "node_preds.npz"
    res_p = cdir / "resources.json"
    cfg_p = cdir / "config_and_threshold.json"
    if not (st_p.exists() and ev_p.exists() and npz_p.exists() and res_p.exists() and cfg_p.exists()):
        return False
    try:
        st = json.loads(st_p.read_text(encoding="utf-8"))
        if st.get("status") != "DONE":
            return False
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
        ds_mf = manifest["datasets"][ds]
        if int(ev["eval_universe"]) != int(ds_mf["eval_universe"]):
            return False
        if int(ev["n_gt_active"]) != int(ds_mf["n_gt_active"]):
            return False
        if int(ev["TP"]) + int(ev["FP"]) + int(ev["FN"]) + int(ev["TN"]) != int(ev["eval_universe"]):
            return False
        for k in ("MCC", "adp_pidsmaker", "adp_tie_safe", "ap_full"):
            v = float(ev[k])
            if not math.isfinite(v):
                return False
        if npz_p.stat().st_size < 128:
            return False
        return True
    except Exception:
        return False


def append_failure_jsonl(rec: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    lock_p = LOGS_DIR / "failures.lock"
    with lock_p.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with FAILURES_JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _descendant_pids(root_pid: int) -> set[int]:
    pids = {root_pid}
    try:
        children: dict[int, list[int]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                st = Path(f"/proc/{pid}/stat").read_text()
                ppid = int(st[st.rfind(")") + 2 :].split()[1])
                children.setdefault(ppid, []).append(pid)
            except OSError:
                continue
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, []):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
    except Exception:
        pass
    return pids


def _proc_tree_rss_kib(pids: set[int]) -> int:
    tot = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/status") as fh:
                for ln in fh:
                    if ln.startswith("VmRSS:"):
                        tot += int(ln.split()[1])
                        break
        except OSError:
            continue
    return tot


def _proc_tree_vram_mib(pids: set[int]) -> int:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        tot = 0
        for ln in raw.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
                tot += int(parts[1])
        return tot
    except Exception:
        return 0


def run_monitored_subprocess(
    cmd: list[str],
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_sec: int,
) -> tuple[int, dict[str, Any]]:
    stats = {"peak_rss_kib": 0, "peak_vram_mib": 0, "samples": 0}
    stop_evt = threading.Event()
    t0 = time.perf_counter()

    with stdout_path.open("w", encoding="utf-8") as fout, stderr_path.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr)

        def _sampler() -> None:
            while not stop_evt.is_set():
                pids = _descendant_pids(proc.pid)
                rss = _proc_tree_rss_kib(pids)
                if rss > stats["peak_rss_kib"]:
                    stats["peak_rss_kib"] = rss
                vram = _proc_tree_vram_mib(pids)
                if vram > stats["peak_vram_mib"]:
                    stats["peak_vram_mib"] = vram
                stats["samples"] += 1
                stop_evt.wait(1.0)

        th = threading.Thread(target=_sampler, daemon=True)
        th.start()
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
            rc = -9
        finally:
            stop_evt.set()
            th.join(timeout=3.0)

    wall_s = round(time.perf_counter() - t0, 2)
    return rc, {
        "exit_code": rc,
        "wall_sec": wall_s,
        "peak_rss_gib": round(stats["peak_rss_kib"] / 1048576.0, 4),
        "peak_rss_mib": round(stats["peak_rss_kib"] / 1024.0, 1),
        "peak_vram_mib": int(stats["peak_vram_mib"]),
        "datadisk_free_gib_after": datadisk_free_gib(),
    }


def wait_for_vram(gpu_idx: int, min_mib: int, max_wait_sec: int = 180) -> int:
    waited = 0
    free = gpu_free_mib(gpu_idx)
    while free < min_mib and waited < max_wait_sec:
        print(f"[{now_iso()}][GPU {gpu_idx} VRAM WAIT] free={free}MiB < need={min_mib}MiB ({waited}s)", flush=True)
        time.sleep(15)
        waited += 15
        free = gpu_free_mib(gpu_idx)
    return free


def count_baseline_done_s1_s4(bl: str, manifest: dict[str, Any]) -> int:
    n = 0
    for ds in GPU0_DATASETS + GPU1_DATASETS:
        for s in SEEDS_1_4:
            if is_cell_verified_done(bl, ds, s, manifest):
                n += 1
    return n


def trigger_summary_safe(reason: str) -> None:
    sum_script = OUT_DIR / "summarize_all8_5seed.py"
    if not sum_script.exists():
        return
    print(f"[{now_iso()}][SUMMARY TRIGGER] reason={reason}", flush=True)
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    res = subprocess.run(
        [str(MSTC_PY), "-u", str(sum_script)],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print(f"[{now_iso()}][SUMMARY WARN] rc={res.returncode} stderr={res.stderr[-600:]}", flush=True)
    else:
        for ln in res.stdout.strip().splitlines()[-4:]:
            print(f"  [SUMMARY] {ln}", flush=True)


def run_one_cell(item: dict[str, Any], gpu_idx: int, cpu_mask: str, manifest: dict[str, Any]) -> bool:
    bl = item["baseline"]
    ds = item["dataset"]
    seed = int(item["seed"])
    cell_id = f"{bl}_{ds}_S{seed}"
    cell_dir = CELLS_DIR / cell_id
    cell_dir.mkdir(parents=True, exist_ok=True)

    need_vram = MIN_VRAM_MIB.get((bl, ds), 3000)
    free_before = wait_for_vram(gpu_idx, need_vram, max_wait_sec=120)
    disk_before = datadisk_free_gib()
    print(
        f"[{now_iso()}][START] GPU={gpu_idx} cell={cell_id} "
        f"(free_vram={free_before}MiB, need={need_vram}MiB, disk_free={disk_before:.1f}GiB)",
        flush=True,
    )

    export_npz = cell_dir / "node_preds.npz"
    timing_json = cell_dir / "phase_telemetry.json"
    metrics_json = cell_dir / "pidsmaker_metrics.json"
    split_rec_json = cell_dir / "applied_splits.json"
    cfg_thr_json = cell_dir / "config_and_threshold.json"
    res_json = cell_dir / "resources.json"
    eval_json = cell_dir / "unified_eval.json"
    stdout_log = cell_dir / "run.stdout.log"
    stderr_log = cell_dir / "run.stderr.log"
    status_json = cell_dir / "STATUS.json"

    for p in (export_npz, timing_json, metrics_json, eval_json, status_json):
        if p.exists():
            p.unlink()

    ensure_nltk_runtime()
    art_dir = WORK_ART_DIR / cell_id
    duck_dir = DUCKDB_SHM_BASE / cell_id
    cell_tmp = TMP_DIR / cell_id
    for d in (art_dir, duck_dir, cell_tmp):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    bms = PM6_BMS[bl]
    method_low = bl.lower()
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu_idx),
            "PIDSMAKER_DATASETS_DIR": str(DATASETS_DIR),
            "PIDSMAKER_AUTO_DOWNLOAD": "0",
            "PIDSMAKER_ARTIFACT_DIR": str(art_dir),
            "PIDSMAKER_TIMING_JSON": str(timing_json),
            "PIDSMAKER_EXPORT_NPZ": str(export_npz),
            "TMPDIR": str(cell_tmp),
            "TEMP": str(cell_tmp),
            "TMP": str(cell_tmp),
            "DUCKDB_TEMP_DIRECTORY": str(duck_dir),
            "XDG_CACHE_HOME": str(XDG_RUNTIME),
            "WANDB_MODE": "disabled",
            "PYTHONHASHSEED": str(seed),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
        }
    )

    pm_args = [
        method_low,
        ds,
        f"--datasets_dir={DATASETS_DIR}",
        f"--artifact_dir={art_dir}/",
        "--num_workers=4",
        f"--training.seed={seed}",
        f"--featurization.seed={seed}",
        "--training.deterministic=True",
        f"--evaluation.best_model_selection={bms}",
        "--evaluation.evaluate_selected_epoch_only=True",
        "--evaluation.save_figures=False",
        "--save_weights",
        "--keep_best_epoch_only",
        f"--metrics_file={metrics_json}",
    ]
    r10_note = "; native DARPA R10 drops EVENT_FORK (4 GT uncovered)" if ds == "CADETS_E3" else ""
    protocol_note = (
        f"All8-5Seed PIDSMaker 6.0.0 no-leak B1 (no --tuned, bms={bms}, strict-forward manifest splits{r10_note})"
    )

    cmd = [
        "taskset", "-c", cpu_mask,
        str(PM6_PY), "-u", str(S8_PM6_LAUNCHER),
        "--manifest", str(MANIFEST_PATH),
        "--dataset", ds,
        "--split-record-json", str(split_rec_json),
        "--",
        *pm_args,
    ]
    timeout_sec = CELL_TIMEOUT_SEC.get(ds, 18000)

    try:
        rc, res_d = run_monitored_subprocess(cmd, env, stdout_log, stderr_log, timeout_sec=timeout_sec)
        for cfg_yml in art_dir.rglob("run_config.yml"):
            try:
                shutil.copyfile(cfg_yml, cell_dir / "run_config.yml")
            except OSError:
                pass
            break
    finally:
        # IMMEDIATELY clean large temporary weights/features/DuckDB caches to protect 50 GiB disk!
        shutil.rmtree(art_dir, ignore_errors=True)
        shutil.rmtree(duck_dir, ignore_errors=True)
        shutil.rmtree(cell_tmp, ignore_errors=True)

    res_d.update({
        "cell_id": cell_id,
        "baseline": bl,
        "dataset": ds,
        "seed": seed,
        "gpu_idx": gpu_idx,
        "cpu_mask": cpu_mask,
        "best_model_selection": bms,
        "cmd": " ".join(cmd),
        "free_vram_before_mib": free_before,
        "datadisk_free_gib_before": disk_before,
        "datadisk_free_gib_after": datadisk_free_gib(),
        "finished_at": now_iso(),
    })
    res_json.write_text(json.dumps(res_d, indent=2) + "\n", encoding="utf-8")

    if rc != 0 or not export_npz.exists():
        err_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-1500:] if stderr_log.exists() else ""
        err_rec = {
            "ts": now_iso(),
            "status": "FAILED",
            "stage": "train_eval_export",
            "cell_id": cell_id,
            "baseline": bl,
            "dataset": ds,
            "seed": seed,
            "gpu_idx": gpu_idx,
            "exit_code": rc,
            "export_exists": export_npz.exists(),
            "wall_sec": res_d["wall_sec"],
            "peak_rss_gib": res_d["peak_rss_gib"],
            "peak_vram_mib": res_d["peak_vram_mib"],
            "error": err_tail.strip()[-600:],
        }
        status_json.write_text(json.dumps(err_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        append_failure_jsonl(err_rec)
        print(
            f"[{now_iso()}][FAILED] {cell_id:26s} (GPU {gpu_idx}) rc={rc} export={export_npz.exists()} "
            f"wall={res_d['wall_sec']}s disk_free={datadisk_free_gib():.1f}GiB",
            flush=True,
        )
        return False

    # Unified evaluation on exact canonical eval_universe + exact PIDSMaker 6.0.0 ADP / TieSafe / AP
    eval_env = os.environ.copy()
    eval_env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    eval_cmd = [
        str(MSTC_PY), "-u", str(S9_EVAL_SCRIPT),
        "--eval-cell",
        "--dataset", ds,
        "--baseline", bl,
        "--seed", str(seed),
        "--export-npz", str(export_npz),
        "--protocol-note", protocol_note,
        "--out-json", str(eval_json),
    ]
    ev_proc = subprocess.run(eval_cmd, env=eval_env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if ev_proc.returncode != 0 or not eval_json.exists():
        err_rec = {
            "ts": now_iso(),
            "status": "FAILED",
            "stage": "unified_eval",
            "cell_id": cell_id,
            "baseline": bl,
            "dataset": ds,
            "seed": seed,
            "gpu_idx": gpu_idx,
            "exit_code": ev_proc.returncode,
            "error": (ev_proc.stderr or ev_proc.stdout)[-600:],
        }
        status_json.write_text(json.dumps(err_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        append_failure_jsonl(err_rec)
        print(f"[{now_iso()}][EVAL FAILED] {cell_id} rc={ev_proc.returncode}", flush=True)
        return False

    ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
    cfg_thr = {
        "cell_id": cell_id,
        "baseline": bl,
        "dataset": ds,
        "seed": seed,
        "gpu_idx": gpu_idx,
        "best_model_selection": bms,
        "selected_epoch": ev_data.get("selected_epoch"),
        "threshold_method": ev_data.get("threshold_method"),
        "threshold_native": ev_data.get("threshold_native"),
        "protocol_status": ev_data.get("protocol_status"),
        "protocol_note": protocol_note,
        "applied_splits": json.loads(split_rec_json.read_text(encoding="utf-8")) if split_rec_json.exists() else None,
        "cmd": " ".join(cmd),
    }
    cfg_thr_json.write_text(json.dumps(cfg_thr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    status_json.write_text(
        json.dumps(
            {
                "status": "DONE",
                "cell_id": cell_id,
                "baseline": bl,
                "dataset": ds,
                "seed": seed,
                "gpu_idx": gpu_idx,
                "TP": ev_data["TP"],
                "FP": ev_data["FP"],
                "FN": ev_data["FN"],
                "TN": ev_data["TN"],
                "Precision": ev_data["Precision"],
                "Recall": ev_data["Recall"],
                "F1": ev_data["F1"],
                "MCC": ev_data["MCC"],
                "n_scenarios_detected": ev_data["n_scenarios_detected"],
                "n_scenarios_total": ev_data["n_scenarios_total"],
                "adp_pidsmaker": ev_data.get("adp_pidsmaker"),
                "adp_tie_safe": ev_data.get("adp_tie_safe"),
                "ap_full": ev_data.get("ap_full"),
                "wall_sec": res_d["wall_sec"],
                "peak_rss_gib": res_d["peak_rss_gib"],
                "peak_vram_mib": res_d["peak_vram_mib"],
                "finished_at": now_iso(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert is_cell_verified_done(bl, ds, seed, manifest), f"Post-write integrity check failed for {cell_id}"
    print(
        f"[{now_iso()}][DONE] {cell_id:26s} (GPU {gpu_idx}) | TP/FP={ev_data['TP']}/{ev_data['FP']} "
        f"MCC={ev_data['MCC']:.6f} Sc={ev_data['n_scenarios_detected']}/{ev_data['n_scenarios_total']} "
        f"ADP={ev_data.get('adp_pidsmaker', 'NA')} AP={ev_data.get('ap_full', 'NA')} | "
        f"wall={res_d['wall_sec']}s rss={res_d['peak_rss_gib']:.2f}GiB vram={res_d['peak_vram_mib']}MiB "
        f"disk_free={datadisk_free_gib():.1f}GiB",
        flush=True,
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="All-8 5-Seed Dual-GPU Completion Queue (5 PM6 Baselines S1..S4)")
    ap.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    ap.add_argument("--cpu-mask", default="")
    ap.add_argument("--single-cell", nargs=3, metavar=("BASELINE", "DATASET", "SEED"), default=None,
                    help="Run a single specified cell (e.g., smoke test: MAGIC CLEARSCOPE_E3 1)")
    ap.add_argument("--retry-failed", action="store_true", help="Retry cells previously marked FAILED")
    args = ap.parse_args()

    cpu_mask = args.cpu_mask or ("0-7,16-23" if args.gpu == 0 else "8-15,24-31")
    CELLS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_ART_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    s0_audit = audit_s0_configs_readonly()
    print(
        f"[{now_iso()}][QUEUE START] gpu={args.gpu} pid={os.getpid()} ppid={os.getppid()} sid={os.getsid(0)} "
        f"cpu_mask={cpu_mask} disk_free={datadisk_free_gib():.1f}GiB s0_audit_refs={s0_audit['checked_s0_refs']}/20 OK",
        flush=True,
    )

    if args.single_cell is not None:
        bl_s, ds_s, sd_s = args.single_cell[0].upper(), args.single_cell[1].upper(), int(args.single_cell[2])
        queue = [{"baseline": bl_s, "dataset": ds_s, "seed": sd_s, "gpu_idx": args.gpu}]
    else:
        queue = build_gpu_queue(args.gpu)

    # Track which baselines already triggered 30/30 summary
    bl_summarized: set[str] = {bl for bl in BASELINES_5 if count_baseline_done_s1_s4(bl, manifest) == 24}

    ran_cnt = 0
    ok_cnt = 0
    fail_cnt = 0
    skip_cnt = 0

    for item in queue:
        bl, ds, seed = item["baseline"], item["dataset"], int(item["seed"])
        cell_id = f"{bl}_{ds}_S{seed}"
        cell_dir = CELLS_DIR / cell_id

        if is_cell_verified_done(bl, ds, seed, manifest):
            skip_cnt += 1
            print(f"[{now_iso()}][SKIP DONE] {cell_id} (already verified)", flush=True)
            continue

        st_p = cell_dir / "STATUS.json"
        if (not args.retry_failed) and args.single_cell is None and st_p.exists():
            try:
                if json.loads(st_p.read_text(encoding="utf-8")).get("status") == "FAILED":
                    print(f"[{now_iso()}][SKIP PREV FAILED] {cell_id} (pass --retry-failed to rerun)", flush=True)
                    continue
            except Exception:
                pass

        # Per-cell claim lock guard against accidental duplicate launcher
        cell_dir.mkdir(parents=True, exist_ok=True)
        claim_p = cell_dir / "CLAIM.lock"
        if claim_p.exists():
            try:
                cpid = int(json.loads(claim_p.read_text(encoding="utf-8")).get("pid", -1))
                if cpid > 0 and cpid != os.getpid() and Path(f"/proc/{cpid}").exists():
                    print(f"[{now_iso()}][SKIP ACTIVE CLAIM] {cell_id} held by pid={cpid}", flush=True)
                    continue
            except Exception:
                pass
        claim_p.write_text(json.dumps({"pid": os.getpid(), "gpu_idx": args.gpu, "ts": now_iso()}, indent=2) + "\n", encoding="utf-8")

        ran_cnt += 1
        try:
            ok = run_one_cell(item, args.gpu, cpu_mask, manifest)
            if ok:
                ok_cnt += 1
            else:
                fail_cnt += 1
        except Exception:
            fail_cnt += 1
            tb = traceback.format_exc()
            print(f"[{now_iso()}][UNHANDLED EXC] {cell_id}:\n{tb}", flush=True)
            err_rec = {
                "ts": now_iso(),
                "status": "FAILED",
                "stage": "unhandled_exception",
                "cell_id": cell_id,
                "baseline": bl,
                "dataset": ds,
                "seed": seed,
                "gpu_idx": args.gpu,
                "error": tb[-1200:],
            }
            (cell_dir / "STATUS.json").write_text(json.dumps(err_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            append_failure_jsonl(err_rec)
        finally:
            claim_p.unlink(missing_ok=True)
            # Clean any leftover temp dir for this cell
            shutil.rmtree(WORK_ART_DIR / cell_id, ignore_errors=True)
            shutil.rmtree(DUCKDB_SHM_BASE / cell_id, ignore_errors=True)
            shutil.rmtree(TMP_DIR / cell_id, ignore_errors=True)

        # Auto-trigger summary if this baseline just reached 30/30 (all 24 S1..S4 + 6 S0)!
        if bl not in bl_summarized and count_baseline_done_s1_s4(bl, manifest) == 24:
            bl_summarized.add(bl)
            trigger_summary_safe(f"{bl}_completed_30of30")

    # Always trigger final mutex-locked summary when this queue finishes!
    trigger_summary_safe(f"gpu{args.gpu}_queue_finished(ran={ran_cnt},ok={ok_cnt},fail={fail_cnt})")
    print(
        f"[{now_iso()}][QUEUE EXIT] gpu={args.gpu} ran={ran_cnt} ok={ok_cnt} fail={fail_cnt} skip={skip_cnt} "
        f"disk_free={datadisk_free_gib():.1f}GiB",
        flush=True,
    )
    if args.single_cell is not None and fail_cnt > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
