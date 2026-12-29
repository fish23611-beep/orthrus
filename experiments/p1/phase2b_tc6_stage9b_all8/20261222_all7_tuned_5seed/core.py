"""Adapted from the closed Table A worker. Only writes to this run."""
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
DUCKDB_SHM_BASE = Path("/dev/shm/yby_tuned_20261222_duckdb")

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
XDG_RUNTIME = Path("/dev/shm/yby_tuned_20261222_xdg")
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
        time.sleep(3)
        waited += 3
        free = gpu_free_mib(gpu_idx)
    return free


def run_one_cell(
    item: dict[str, Any],
    gpu_idx: int,
    cpu_mask: str,
    manifest: dict[str, Any],
    on_artifacts_cleaned: Any | None = None,
) -> bool:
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
    cell_tmp = TMP_DIR / f"gpu{gpu_idx}"
    for d in (art_dir, duck_dir, cell_tmp):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    bms = "min_val_loss"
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
            "TMPDIR": str(cell_tmp), "TORCH_HOME":str(cell_tmp/"torch"), "TRITON_CACHE_DIR":str(cell_tmp/"triton"), "CUDA_CACHE_PATH":str(cell_tmp/"cuda"), "MPLCONFIGDIR":str(cell_tmp/"mpl"), "NUMBA_CACHE_DIR":str(cell_tmp/"numba"),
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
        *(["--tuned"] if item["use_tuned"] else []),
        *[f"--{k}={v}" for k,v in item["overrides"].items()],
        "--save_weights",
        "--keep_best_epoch_only",
        f"--metrics_file={metrics_json}",
    ]
    r10_note = "; native DARPA R10 drops EVENT_FORK (4 GT uncovered)" if ds == "CADETS_E3" else ""
    protocol_note = (
        f"Table B {item['source']} PM6 ( bms={bms}, strict-forward manifest splits{r10_note})"
    )

    cmd = [
        "taskset", "-c", cpu_mask,
        str(PM6_PY), "-u", str(OUT_DIR/"launch_pm.py"),
        "--manifest", str(MANIFEST_PATH),
        "--dataset", ds,
        "--split-record-json", str(split_rec_json),
        "--",
        *pm_args,
    ]
    timeout_sec = None

    try:
        rc, res_d = run_monitored_subprocess(cmd, env, stdout_log, stderr_log, timeout_sec=timeout_sec)
        for cfg_yml in art_dir.rglob("run_config.yml"):
            try:
                shutil.copyfile(cfg_yml, cell_dir / "run_config.yml")
            except OSError:
                pass
            break
    finally:
        # IMMEDIATELY clean large temporary weights/features/DuckDB caches to protect disk!
        shutil.rmtree(art_dir, ignore_errors=True)
        shutil.rmtree(duck_dir, ignore_errors=True)
        shutil.rmtree(cell_tmp, ignore_errors=True)
        if on_artifacts_cleaned is not None:
            try:
                on_artifacts_cleaned()
            except Exception:
                pass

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
        str(MSTC_PY), "-u", str(OUT_DIR/"evaluate.py"),
        "--eval-cell",
        "--dataset", ds,
        "--baseline", bl,
        "--seed", str(seed),
        "--export-npz", str(export_npz),
        "--protocol-note", protocol_note,
        "--out-json", str(eval_json),
    ]
    cell_tmp.mkdir(exist_ok=True,parents=True)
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
    (cell_dir/"worker_metrics.json").write_text(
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

    print(
        f"[{now_iso()}][DONE] {cell_id:26s} (GPU {gpu_idx}) | TP/FP={ev_data['TP']}/{ev_data['FP']} "
        f"MCC={ev_data['MCC']:.6f} Sc={ev_data['n_scenarios_detected']}/{ev_data['n_scenarios_total']} "
        f"ADP={ev_data.get('adp_pidsmaker', 'NA')} AP={ev_data.get('ap_full', 'NA')} | "
        f"wall={res_d['wall_sec']}s rss={res_d['peak_rss_gib']:.2f}GiB vram={res_d['peak_vram_mib']}MiB "
        f"disk_free={datadisk_free_gib():.1f}GiB",
        flush=True,
    )
    return True


