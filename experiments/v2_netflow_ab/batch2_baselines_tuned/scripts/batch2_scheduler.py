#!/usr/bin/env python3
"""Batch 2 (Tuned Only) Dual-GPU Multi-Slot Resumable Scheduler for 5 V2 External Baselines.

Scope (exact 50 runs):
  - Baselines (5): VELOX, FLASH, ORTHRUS, KAIROS, NODLINK (strictly `--tuned` via PIDSMaker 6.0.0)
  - Datasets  (2): CLEARSCOPE_E3, CLEARSCOPE_E5 (strictly from verified `datasets_v2`)
  - Seeds     (5): 0..4
  - Phase 2A (10 runs): Seed 0 across all 5 baselines x 2 datasets (smoke gate: must pass 10/10!)
  - Phase 2B (40 runs): Seeds 1..4 prioritized as VELOX -> FLASH -> ORTHRUS -> KAIROS -> NODLINK

Features:
  - Strictly isolated inside `batch2_baselines_tuned/` (zero writes outside; immediate cleanup of
    transient `work_art/{cell_id}`, `tmp/{cell_id}`, and `/dev/shm/yby_b2v2_duckdb/{cell_id}`).
  - Checks `nvidia-smi` for OTHER USERS' active GPU processes and dynamic free VRAM before claiming.
  - Maintains live `batch2_baselines_tuned/run_registry.csv` (`baseline,dataset,seed,status,elapsed_s,gpu_id,log_path`).
  - Full checkpoint resume: skips cells whose `STATUS.json` + all file SHA256 hashes pass verification.
  - Single-cell failure is logged to `logs/failures.jsonl` and registry without aborting sibling tasks.
"""
from __future__ import annotations

import os, sys
import argparse
from collections import deque
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
BATCH2_ROOT = AB_ROOT / "batch2_baselines_tuned"
DATASETS_V2 = AB_ROOT / "datasets_v2"
SCRIPTS_DIR = BATCH2_ROOT / "scripts"
CELLS_DIR = BATCH2_ROOT / "cells"
WORK_ART_DIR = BATCH2_ROOT / "work_art"
TMP_DIR = BATCH2_ROOT / "tmp"
LOGS_DIR = BATCH2_ROOT / "logs"
XDG_RUNTIME = BATCH2_ROOT / "runtime_xdg"
DUCKDB_SHM_BASE = Path("/dev/shm/yby_b2v2_duckdb")
REGISTRY_CSV = BATCH2_ROOT / "run_registry.csv"
FAILURES_JSONL = LOGS_DIR / "failures.jsonl"

MANIFEST_PATH = Path(__file__).resolve().parents[4] / "experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json"
V1_DISPATCH_JSON = Path(__file__).resolve().parents[4] / "experiments/p1/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/dispatch.json"
PM6_ROOT = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("pidsmaker_5baselines_repro")
PM6_PY = PM6_ROOT / "envs/pidsmaker6/bin/python"
MSTC_PY = Path(os.environ.get("GPY", sys.executable))
NLTK_TAR = PM6_ROOT / "cache/nltk_punkt_tab.tar.gz"

BASELINES_ORDER = ("VELOX", "FLASH", "ORTHRUS", "KAIROS", "NODLINK")
DATASETS_ORDER = ("CLEARSCOPE_E3", "CLEARSCOPE_E5")
SEEDS_ALL = (0, 1, 2, 3, 4)

# Conservative VRAM reservation per (baseline, dataset) in MiB (actual V1 peak + headroom)
NEED_VRAM_MIB = {
    ("VELOX", "CLEARSCOPE_E3"): 1500,
    ("VELOX", "CLEARSCOPE_E5"): 2000,
    ("FLASH", "CLEARSCOPE_E3"): 1500,
    ("FLASH", "CLEARSCOPE_E5"): 2000,
    ("ORTHRUS", "CLEARSCOPE_E3"): 2000,
    ("ORTHRUS", "CLEARSCOPE_E5"): 4000,
    ("NODLINK", "CLEARSCOPE_E3"): 2000,
    ("NODLINK", "CLEARSCOPE_E5"): 5000,
    ("KAIROS", "CLEARSCOPE_E3"): 4500,
    ("KAIROS", "CLEARSCOPE_E5"): 7000,
}

# Expected duration weight (seconds) for smart LPT/priority scheduling
EST_SEC = {
    ("VELOX", "CLEARSCOPE_E3"): 80,
    ("FLASH", "CLEARSCOPE_E3"): 80,
    ("NODLINK", "CLEARSCOPE_E3"): 100,
    ("KAIROS", "CLEARSCOPE_E3"): 120,
    ("ORTHRUS", "CLEARSCOPE_E3"): 250,
    ("FLASH", "CLEARSCOPE_E5"): 600,
    ("NODLINK", "CLEARSCOPE_E5"): 680,
    ("VELOX", "CLEARSCOPE_E5"): 880,
    ("ORTHRUS", "CLEARSCOPE_E5"): 1450,
    ("KAIROS", "CLEARSCOPE_E5"): 1550,
}

CELL_TIMEOUT_SEC = {
    "CLEARSCOPE_E3": 5400,
    "CLEARSCOPE_E5": 10800,
}

_REG_LOCK = threading.Lock()
_MY_UID = os.getuid()


def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_nltk_runtime() -> None:
    nltk_dir = XDG_RUNTIME / "pidsmaker/nltk_data"
    if (nltk_dir / "tokenizers/punkt_tab").exists():
        return
    XDG_RUNTIME.mkdir(parents=True, exist_ok=True)
    (XDG_RUNTIME / "pidsmaker").mkdir(parents=True, exist_ok=True)
    with tarfile.open(NLTK_TAR, "r:gz") as tf:
        tf.extractall(XDG_RUNTIME / "pidsmaker")


def _gpu_uuid_to_index() -> dict[str, int]:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=5,
    ).strip()
    out = {}
    for ln in raw.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            out[parts[1]] = int(parts[0])
    return out


def gpu_status_check(gpu_idx: int) -> tuple[int, bool, list[str]]:
    """Returns (free_vram_mib, other_user_busy, other_user_notes)."""
    try:
        raw_mem = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        free_mib = int(raw_mem.splitlines()[0].strip())
    except Exception:
        return 0, True, ["nvidia-smi query failed"]

    other_notes: list[str] = []
    try:
        uuid_map = _gpu_uuid_to_index()
        raw_apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for ln in raw_apps.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3 and parts[1].isdigit():
                gi = uuid_map.get(parts[0], -1)
                if gi != gpu_idx:
                    continue
                pid = int(parts[1])
                try:
                    uid = os.stat(f"/proc/{pid}").st_uid
                except OSError:
                    continue
                if uid != _MY_UID:
                    other_notes.append(f"pid={pid}(uid={uid},{parts[2]}MiB)")
    except Exception:
        pass
    return free_mib, bool(other_notes), other_notes


def root_free_gib() -> float:
    st = os.statvfs(str(BATCH2_ROOT))
    return round((st.f_bavail * st.f_frsize) / (1024**3), 2)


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
        "root_free_gib_after": root_free_gib(),
    }


def load_v2_task_specs() -> list[dict[str, Any]]:
    v1_tasks = json.loads(V1_DISPATCH_JSON.read_text(encoding="utf-8"))
    by_key = {(t["method"], t["dataset"], int(t["seed"])): t for t in v1_tasks}
    specs: list[dict[str, Any]] = []
    for bl in BASELINES_ORDER:
        for ds in DATASETS_ORDER:
            for sd in SEEDS_ALL:
                src = by_key[(bl, ds, sd)]
                assert src["use_tuned"] is True
                specs.append({
                    "cell_id": f"{bl}_{ds}_S{sd}",
                    "baseline": bl,
                    "dataset": ds,
                    "seed": sd,
                    "use_tuned": True,
                    "overrides": dict(src["overrides"]),
                    "threshold_policy": str(src["threshold_policy"]),
                    "num_epochs": int(src["num_epochs"]),
                    "need_vram_mib": NEED_VRAM_MIB[(bl, ds)],
                    "est_sec": EST_SEC[(bl, ds)],
                })
    assert len(specs) == 50
    return specs


def is_cell_verified_done(spec: dict[str, Any], manifest: dict[str, Any]) -> bool:
    cdir = CELLS_DIR / spec["cell_id"]
    st_p = cdir / "STATUS.json"
    if not st_p.exists():
        return False
    try:
        st = json.loads(st_p.read_text(encoding="utf-8"))
        if st.get("status") != "DONE":
            return False
        hashes = st.get("hashes", {})
        req = ["run_config.yml", "phase_telemetry.json", "node_preds.npz", "unified_eval.json", "resources.json", "applied_splits.json", "config_and_threshold.json"]
        for fn in req:
            fp = cdir / fn
            if not fp.is_file():
                return False
            if fn in hashes and sha256_file(fp) != hashes[fn]:
                return False
        ev = json.loads((cdir / "unified_eval.json").read_text(encoding="utf-8"))
        ds_mf = manifest["datasets"][spec["dataset"]]
        if int(ev["eval_universe"]) != int(ds_mf["eval_universe"]):
            return False
        if int(ev["n_gt_active"]) != int(ds_mf["n_gt_active"]):
            return False
        if int(ev["TP"]) + int(ev["FP"]) + int(ev["FN"]) + int(ev["TN"]) != int(ev["eval_universe"]):
            return False
        return all(math.isfinite(float(ev[k])) for k in ("MCC", "adp_pidsmaker", "adp_tie_safe", "ap_full"))
    except Exception:
        return False


def init_or_sync_registry(specs: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    reg: dict[str, dict[str, Any]] = {}
    if REGISTRY_CSV.exists():
        with REGISTRY_CSV.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                reg[f"{r['baseline']}_{r['dataset']}_S{r['seed']}"] = dict(r)
    for sp in specs:
        cid = sp["cell_id"]
        cdir = CELLS_DIR / cid
        log_p = str(cdir / "run.stdout.log")
        if is_cell_verified_done(sp, manifest):
            res_p = cdir / "resources.json"
            el = ""
            gid = ""
            if res_p.exists():
                rd = json.loads(res_p.read_text(encoding="utf-8"))
                el = str(rd.get("wall_sec", ""))
                gid = str(rd.get("gpu_idx", ""))
            reg[cid] = {
                "baseline": sp["baseline"],
                "dataset": sp["dataset"],
                "seed": sp["seed"],
                "status": "DONE",
                "elapsed_s": el,
                "gpu_id": gid,
                "log_path": log_p,
            }
        else:
            prev = reg.get(cid)
            st_val = "PENDING"
            if prev and prev.get("status") == "FAILED":
                st_val = "PENDING"  # Allow resume retry unless explicitly skipped
            reg[cid] = {
                "baseline": sp["baseline"],
                "dataset": sp["dataset"],
                "seed": sp["seed"],
                "status": st_val,
                "elapsed_s": prev.get("elapsed_s", "") if prev else "",
                "gpu_id": prev.get("gpu_id", "") if prev else "",
                "log_path": log_p,
            }
    flush_registry(specs, reg)
    return reg


def flush_registry(specs: list[dict[str, Any]], reg: dict[str, dict[str, Any]]) -> None:
    cols = ["baseline", "dataset", "seed", "status", "elapsed_s", "gpu_id", "log_path"]
    with _REG_LOCK:
        tmp = REGISTRY_CSV.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for sp in specs:
                w.writerow(reg[sp["cell_id"]])
        os.replace(tmp, REGISTRY_CSV)


def append_failure(rec: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with _REG_LOCK:
        with FAILURES_JSONL.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def run_one_cell(spec: dict[str, Any], gpu_idx: int, cpu_mask: str, manifest: dict[str, Any]) -> tuple[bool, float]:
    bl = spec["baseline"]
    ds = spec["dataset"]
    seed = int(spec["seed"])
    cid = spec["cell_id"]
    cdir = CELLS_DIR / cid
    cdir.mkdir(parents=True, exist_ok=True)

    export_npz = cdir / "node_preds.npz"
    timing_json = cdir / "phase_telemetry.json"
    metrics_json = cdir / "pidsmaker_metrics.json"
    split_rec_json = cdir / "applied_splits.json"
    cfg_thr_json = cdir / "config_and_threshold.json"
    res_json = cdir / "resources.json"
    eval_json = cdir / "unified_eval.json"
    verify_json = cdir / "verify_out.json"
    stdout_log = cdir / "run.stdout.log"
    stderr_log = cdir / "run.stderr.log"
    status_json = cdir / "STATUS.json"

    for p in (export_npz, timing_json, metrics_json, eval_json, verify_json, status_json):
        if p.exists():
            p.unlink()

    art_dir = WORK_ART_DIR / cid
    duck_dir = DUCKDB_SHM_BASE / cid
    cell_tmp = TMP_DIR / cid
    for d in (art_dir, duck_dir, cell_tmp):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu_idx),
        "PIDSMAKER_DATASETS_DIR": str(DATASETS_V2),
        "PIDSMAKER_AUTO_DOWNLOAD": "0",
        "PIDSMAKER_ARTIFACT_DIR": str(art_dir),
        "PIDSMAKER_TIMING_JSON": str(timing_json),
        "PIDSMAKER_EXPORT_NPZ": str(export_npz),
        "PIDSMAKER_DUCKDB_THREADS": "4",
        "TMPDIR": str(cell_tmp),
        "TEMP": str(cell_tmp),
        "TMP": str(cell_tmp),
        "TORCH_HOME": str(cell_tmp / "torch"),
        "TRITON_CACHE_DIR": str(cell_tmp / "triton"),
        "CUDA_CACHE_PATH": str(cell_tmp / "cuda"),
        "MPLCONFIGDIR": str(cell_tmp / "mpl"),
        "NUMBA_CACHE_DIR": str(cell_tmp / "numba"),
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
    })

    pm_args = [
        bl.lower(),
        ds,
        f"--datasets_dir={DATASETS_V2}",
        f"--artifact_dir={art_dir}/",
        "--num_workers=4",
        "--tuned",
        *[f"--{k}={v}" for k, v in spec["overrides"].items()],
        "--save_weights",
        "--keep_best_epoch_only",
        f"--metrics_file={metrics_json}",
    ]
    cmd = [
        "taskset", "-c", cpu_mask,
        str(PM6_PY), "-u", str(SCRIPTS_DIR / "launch_pm_v2.py"),
        "--manifest", str(MANIFEST_PATH),
        "--dataset", ds,
        "--split-record-json", str(split_rec_json),
        "--",
        *pm_args,
    ]

    free_before, _, _ = gpu_status_check(gpu_idx)
    disk_before = root_free_gib()
    print(
        f"[{now_iso()}][START] GPU={gpu_idx} cpu={cpu_mask} cell={cid:25s} "
        f"(free_vram={free_before}MiB, need={spec['need_vram_mib']}MiB, disk_free={disk_before:.1f}GiB)",
        flush=True,
    )

    try:
        rc, res_d = run_monitored_subprocess(cmd, env, stdout_log, stderr_log, timeout_sec=CELL_TIMEOUT_SEC[ds])
        for cfg_yml in art_dir.rglob("run_config.yml"):
            try:
                shutil.copyfile(cfg_yml, cdir / "run_config.yml")
            except OSError:
                pass
            break
    finally:
        shutil.rmtree(art_dir, ignore_errors=True)
        shutil.rmtree(duck_dir, ignore_errors=True)
        shutil.rmtree(cell_tmp, ignore_errors=True)

    res_d.update({
        "cell_id": cid,
        "baseline": bl,
        "dataset": ds,
        "seed": seed,
        "gpu_idx": gpu_idx,
        "cpu_mask": cpu_mask,
        "cmd": " ".join(cmd),
        "free_vram_before_mib": free_before,
        "root_free_gib_before": disk_before,
        "root_free_gib_after": root_free_gib(),
        "finished_at": now_iso(),
    })
    res_json.write_text(json.dumps(res_d, indent=2) + "\n", encoding="utf-8")

    if rc != 0 or not export_npz.exists():
        err_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-1500:] if stderr_log.exists() else ""
        err_rec = {
            "ts": now_iso(), "status": "FAILED", "stage": "train_eval_export",
            "cell_id": cid, "baseline": bl, "dataset": ds, "seed": seed,
            "gpu_idx": gpu_idx, "exit_code": rc, "export_exists": export_npz.exists(),
            "wall_sec": res_d["wall_sec"], "peak_rss_gib": res_d["peak_rss_gib"],
            "peak_vram_mib": res_d["peak_vram_mib"], "error": err_tail.strip()[-700:],
        }
        status_json.write_text(json.dumps(err_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        append_failure(err_rec)
        print(f"[{now_iso()}][FAILED] {cid:25s} (GPU {gpu_idx}) rc={rc} wall={res_d['wall_sec']}s", flush=True)
        return False, float(res_d["wall_sec"])

    # Write config_and_threshold.json BEFORE verify so hash includes it
    cfg_thr = {
        "cell_id": cid, "baseline": bl, "dataset": ds, "seed": seed, "gpu_idx": gpu_idx,
        "use_tuned": True, "overrides": spec["overrides"], "threshold_policy": spec["threshold_policy"],
        "datasets_dir_v2": str(DATASETS_V2),
        "applied_splits": json.loads(split_rec_json.read_text(encoding="utf-8")) if split_rec_json.exists() else None,
        "cmd": " ".join(cmd),
    }
    cfg_thr_json.write_text(json.dumps(cfg_thr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    eval_env = os.environ.copy()
    eval_env.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    eval_cmd = [
        str(MSTC_PY), "-u", str(SCRIPTS_DIR / "eval_cell_v2.py"),
        "--cell-dir", str(cdir),
        "--baseline", bl,
        "--dataset", ds,
        "--seed", str(seed),
        "--overrides-json", json.dumps(spec["overrides"]),
        "--threshold-policy", spec["threshold_policy"],
        "--verify-out", str(verify_json),
    ]
    ev_proc = subprocess.run(eval_cmd, env=eval_env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if ev_proc.returncode != 0 or not verify_json.exists():
        err_rec = {
            "ts": now_iso(), "status": "FAILED", "stage": "eval_and_verify",
            "cell_id": cid, "baseline": bl, "dataset": ds, "seed": seed,
            "gpu_idx": gpu_idx, "exit_code": ev_proc.returncode,
            "error": (ev_proc.stderr or ev_proc.stdout)[-800:],
        }
        status_json.write_text(json.dumps(err_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        append_failure(err_rec)
        print(f"[{now_iso()}][EVAL FAILED] {cid:25s} rc={ev_proc.returncode} err={(ev_proc.stderr or '')[-250:]}", flush=True)
        return False, float(res_d["wall_sec"])

    v_out = json.loads(verify_json.read_text(encoding="utf-8"))
    ev_data = v_out["ev"]
    # Refresh config_and_threshold with exact threshold/epoch info, then rehash it!
    cfg_thr.update({
        "selected_epoch": ev_data.get("selected_epoch"),
        "threshold_method": ev_data.get("threshold_method"),
        "threshold_native": ev_data.get("threshold_native"),
        "protocol_status": ev_data.get("protocol_status"),
    })
    cfg_thr_json.write_text(json.dumps(cfg_thr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hashes = dict(v_out["hashes"])
    hashes["config_and_threshold.json"] = sha256_file(cfg_thr_json)

    status_payload = {
        "status": "DONE",
        "cell_id": cid,
        "baseline": bl,
        "dataset": ds,
        "seed": seed,
        "gpu_idx": gpu_idx,
        "selected_epoch": v_out["selected_epoch"],
        "total_epochs": v_out["total_epochs"],
        "selection_mode": v_out["selection_mode"],
        "TP": ev_data["TP"], "FP": ev_data["FP"], "FN": ev_data["FN"], "TN": ev_data["TN"],
        "Precision": ev_data["Precision"], "Recall": ev_data["Recall"],
        "F1": ev_data["F1"], "MCC": ev_data["MCC"],
        "n_scenarios_detected": ev_data["n_scenarios_detected"],
        "n_scenarios_total": ev_data["n_scenarios_total"],
        "adp_pidsmaker": ev_data.get("adp_pidsmaker"),
        "adp_tie_safe": ev_data.get("adp_tie_safe"),
        "ap_full": ev_data.get("ap_full"),
        "wall_sec": res_d["wall_sec"],
        "peak_rss_gib": res_d["peak_rss_gib"],
        "peak_vram_mib": res_d["peak_vram_mib"],
        "hashes": hashes,
        "finished_at": now_iso(),
    }
    tmp_st = status_json.with_suffix(".json.tmp")
    tmp_st.write_text(json.dumps(status_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_st, status_json)

    print(
        f"[{now_iso()}][DONE] {cid:25s} (GPU {gpu_idx}) | TP/FP={ev_data['TP']}/{ev_data['FP']} "
        f"MCC={ev_data['MCC']:.6f} ADP={ev_data['adp_pidsmaker']:.6f} "
        f"Hits={ev_data['n_scenarios_detected']}/{ev_data['n_scenarios_total']} | "
        f"wall={res_d['wall_sec']:.1f}s rss={res_d['peak_rss_gib']:.2f}GiB vram={res_d['peak_vram_mib']}MiB",
        flush=True,
    )
    return True, float(res_d["wall_sec"])


def run_phase(
    phase_name: str,
    phase_specs: list[dict[str, Any]],
    all_specs: list[dict[str, Any]],
    reg: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    *,
    gpus: list[int],
    workers_per_gpu: int,
    max_retries: int = 1,
) -> tuple[int, int]:
    todo = [sp for sp in phase_specs if reg[sp["cell_id"]]["status"] != "DONE"]
    n_skip = len(phase_specs) - len(todo)
    print(
        f"\n==================== [{phase_name}] total={len(phase_specs)} already_done={n_skip} todo={len(todo)} "
        f"gpus={gpus} workers_per_gpu={workers_per_gpu} ====================",
        flush=True,
    )
    if not todo:
        return len(phase_specs), 0

    q_lock = threading.Lock()
    queue = deque(todo)
    gpu_inflight_vram: dict[int, int] = {g: 0 for g in gpus}
    results = {"done": n_skip, "failed": 0}
    retries_left = {sp["cell_id"]: max_retries for sp in todo}

    # Build interleaved worker slots across GPUs with non-overlapping CPU slices across 32 cores
    slots: list[tuple[int, int, str]] = []
    n_slots = len(gpus) * workers_per_gpu
    cores_per = max(4, 32 // max(1, n_slots))
    s_idx = 0
    for w in range(workers_per_gpu):
        for g in gpus:
            c0 = (s_idx * cores_per) % 32
            c1 = min(31, c0 + cores_per - 1)
            slots.append((g, w, f"{c0}-{c1}"))
            s_idx += 1

    def _worker(gpu_idx: int, slot_w: int, cpu_mask: str) -> None:
        while True:
            spec = None
            with q_lock:
                if not queue:
                    return
                free_mib, other_busy, other_notes = gpu_status_check(gpu_idx)
                if other_busy:
                    print(f"[{now_iso()}][GPU {gpu_idx} YIELD] Other user active: {other_notes}, sleeping 30s", flush=True)
                    spec = "WAIT_OTHER"
                else:
                    # Pick first queued task fitting inside BOTH live free VRAM and reserved budget
                    avail = min(free_mib, 24000 - gpu_inflight_vram[gpu_idx]) - 2500
                    for i, cand in enumerate(queue):
                        if cand["need_vram_mib"] <= avail:
                            spec = cand
                            del queue[i]
                            gpu_inflight_vram[gpu_idx] += cand["need_vram_mib"]
                            break
                    if spec is None:
                        spec = "WAIT_VRAM"

            if spec == "WAIT_OTHER":
                time.sleep(30)
                continue
            if spec == "WAIT_VRAM":
                time.sleep(10)
                continue

            cid = spec["cell_id"]
            if is_cell_verified_done(spec, manifest):
                with q_lock:
                    gpu_inflight_vram[gpu_idx] = max(0, gpu_inflight_vram[gpu_idx] - spec["need_vram_mib"])
                    results["done"] += 1
                    reg[cid]["status"] = "DONE"
                flush_registry(all_specs, reg)
                continue
            with _REG_LOCK:
                reg[cid]["status"] = "RUNNING"
                reg[cid]["gpu_id"] = str(gpu_idx)
            flush_registry(all_specs, reg)

            try:
                ok, wall_s = run_one_cell(spec, gpu_idx, cpu_mask, manifest)
            except Exception:
                traceback.print_exc()
                ok, wall_s = False, 0.0

            with q_lock:
                gpu_inflight_vram[gpu_idx] = max(0, gpu_inflight_vram[gpu_idx] - spec["need_vram_mib"])
                if ok:
                    results["done"] += 1
                    reg[cid]["status"] = "DONE"
                    reg[cid]["elapsed_s"] = str(wall_s)
                    reg[cid]["gpu_id"] = str(gpu_idx)
                else:
                    if retries_left[cid] > 0:
                        retries_left[cid] -= 1
                        print(f"[{now_iso()}][RETRY QUEUED] {cid} (retries_left={retries_left[cid]})", flush=True)
                        reg[cid]["status"] = "RETRYING"
                        reg[cid]["elapsed_s"] = str(wall_s)
                        queue.append(spec)
                    else:
                        results["failed"] += 1
                        reg[cid]["status"] = "FAILED"
                        reg[cid]["elapsed_s"] = str(wall_s)
                        reg[cid]["gpu_id"] = str(gpu_idx)
            flush_registry(all_specs, reg)

    threads = [
        threading.Thread(target=_worker, args=(g, w, m), name=f"gpu{g}_w{w}", daemon=False)
        for g, w, m in slots
    ]
    for th in threads:
        th.start()
        time.sleep(2.0)  # Stagger startup by 2s so VRAM/DuckDB init spikes don't overlap
    for th in threads:
        th.join()

    print(
        f"==================== [{phase_name} FINISHED] done={results['done']}/{len(phase_specs)} failed={results['failed']} ====================",
        flush=True,
    )
    return results["done"], results["failed"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("init", "2a", "2b", "all"), default="all")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--max-retries", type=int, default=1)
    args = ap.parse_args()

    t0 = time.perf_counter()
    for d in (BATCH2_ROOT, CELLS_DIR, WORK_ART_DIR, TMP_DIR, LOGS_DIR, XDG_RUNTIME):
        d.mkdir(parents=True, exist_ok=True)
    ensure_nltk_runtime()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_specs = load_v2_task_specs()
    reg = init_or_sync_registry(all_specs, manifest)
    print(f"[{now_iso()}] Registry initialized at {REGISTRY_CSV} ({len(all_specs)} cells)", flush=True)

    if args.phase == "init":
        return

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    # Pre-check GPUs
    avail_gpus = []
    for g in gpus:
        free_m, busy, notes = gpu_status_check(g)
        print(f"[PRECHECK GPU {g}] free={free_m}MiB other_user_busy={busy} {notes}", flush=True)
        if not busy:
            avail_gpus.append(g)
    if not avail_gpus:
        raise RuntimeError(f"All requested GPUs {gpus} are currently occupied by other users!")

    # Phase 2A: Seed 0 across all 5 baselines x 2 datasets (10 cells)
    # Schedule heavy E5 cells early alongside fast E3 cells so all 4 slots finish nearly together!
    specs_2a = [sp for sp in all_specs if sp["seed"] == 0]
    specs_2a.sort(key=lambda sp: -sp["est_sec"])

    # Phase 2B: Seeds 1..4 in user priority order: VELOX -> FLASH -> ORTHRUS -> KAIROS -> NODLINK
    specs_2b = [sp for sp in all_specs if sp["seed"] in (1, 2, 3, 4)]
    # Within each baseline, start E5 before E3 for load balancing across 4 slots while preserving baseline order!
    specs_2b.sort(key=lambda sp: (BASELINES_ORDER.index(sp["baseline"]), 0 if sp["dataset"] == "CLEARSCOPE_E5" else 1, sp["seed"]))

    if args.phase in ("2a", "all"):
        d2a, f2a = run_phase(
            "PHASE 2A (Seed 0 Smoke, 10 cells)", specs_2a, all_specs, reg, manifest,
            gpus=avail_gpus, workers_per_gpu=args.workers_per_gpu, max_retries=args.max_retries,
        )
        if f2a > 0 or d2a < len(specs_2a):
            print(f"[GATE 2A HALT] Smoke test incomplete: done={d2a}/{len(specs_2a)} failed={f2a}. Stopping before Phase 2B!", flush=True)
            sys.exit(2)
        print("[GATE 2A PASS] All 10/10 Seed 0 smoke cells PASSED! Proceeding automatically to Phase 2B...", flush=True)

    if args.phase in ("2b", "all"):
        d2b, f2b = run_phase(
            "PHASE 2B (Seeds 1-4 Full Sweep, 40 cells)", specs_2b, all_specs, reg, manifest,
            gpus=avail_gpus, workers_per_gpu=args.workers_per_gpu, max_retries=args.max_retries,
        )
        print(f"[BATCH 2 COMPLETE] elapsed={time.perf_counter()-t0:.1f}s | 2B done={d2b}/40 failed={f2b}", flush=True)
        if f2b > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
