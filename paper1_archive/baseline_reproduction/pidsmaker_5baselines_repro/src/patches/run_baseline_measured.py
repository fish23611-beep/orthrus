#!/usr/bin/env python3
"""Standardized measured runner for PIDSMaker 6.0.0 external baselines.

Enforces:
- 100% data-disk isolation (ZERO root-disk '/' writes);
- POSIX NLTK 3.10.4 runtime dir in /dev/shm/yby_pm6_xdg (0755, ~35 MB RAM);
- Default paper configs (NO --tuned), Seed 0 determinism, Scheme B1 strict no-leakage selection;
- Single-GPU slot + symmetric CPU affinity (taskset -c 0-7,16-23);
- Dual Host RAM monitoring: /usr/bin/time -v (ru_maxrss) + systemd-run cgroup v2 memory.peak/anon
  + 200ms process-tree PSS/RSS sampler;
- 3-metric GPU memory: PyTorch allocated + PyTorch reserved + 200ms NVML/nvidia-smi process peak;
- Immediate unified strictly label-free evaluation + optional heavy-cache pruning after archiving.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path("/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro")
PYTHON = ROOT / "envs" / "pidsmaker6" / "bin" / "python"
MAIN_PY = ROOT / "src" / "PIDSMaker-6.0.0" / "pidsmaker" / "main.py"
EVAL_PY = ROOT / "src" / "patches" / "evaluate_pidsmaker_unified.py"
DATASETS_DIR = Path("/mnt/datadisk/yby/pidsmaker/datasets")
XDG_RUNTIME = Path("/dev/shm/yby_pm6_xdg")
NLTK_TAR = ROOT / "cache" / "nltk_punkt_tab.tar.gz"

SCHEME_B1_SELECTION = {
    "threatrace": "last_epoch",
    "magic": "last_epoch",
    "flash": "last_epoch",
    "nodlink": "min_val_loss",
    "kairos": "min_val_loss",
}


def ensure_nltk_runtime() -> None:
    nltk_dir = XDG_RUNTIME / "pidsmaker" / "nltk_data"
    punkt_dir = nltk_dir / "tokenizers" / "punkt_tab"
    if not punkt_dir.exists():
        (XDG_RUNTIME / "pidsmaker").mkdir(parents=True, exist_ok=True)
        os.chmod(XDG_RUNTIME, 0o755)
        os.chmod(XDG_RUNTIME / "pidsmaker", 0o755)
        if not NLTK_TAR.exists():
            raise FileNotFoundError(f"Missing NLTK backup tarball: {NLTK_TAR}")
        with tarfile.open(NLTK_TAR, "r:gz") as tf:
            tf.extractall(XDG_RUNTIME / "pidsmaker")
        os.chmod(nltk_dir, 0o755)


def get_disk_bytes() -> dict[str, dict[str, int]]:
    out = {}
    for mount in ("/", "/mnt/datadisk"):
        st = os.statvfs(mount)
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        used = (st.f_blocks - st.f_bfree) * st.f_frsize
        out[mount] = {"total_bytes": int(total), "used_bytes": int(used), "avail_bytes": int(free)}
    return out


def check_gpu_state(gpu_idx: int) -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_idx}",
            "--query-gpu=uuid,name,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in raw.split(",")]
    uuid = parts[0]
    apps_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    compute_apps = []
    for ln in apps_raw.splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4 and p[0] == uuid:
            compute_apps.append({"pid": int(p[1]), "name": p[2], "used_mib": int(p[3])})
    return {
        "gpu_idx": gpu_idx,
        "uuid": uuid,
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_free_mib": int(parts[3]),
        "memory_total_mib": int(parts[4]),
        "external_compute_apps": compute_apps,
        "is_exclusive_idle": len(compute_apps) == 0,
    }


def _descendant_pids(root_pid: int) -> set[int]:
    pids = {root_pid}
    try:
        # Walk /proc for parent->child links
        children_map: dict[int, list[int]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
                rparen = stat.rfind(")")
                ppid = int(stat[rparen + 2 :].split()[1])
                children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children_map.get(cur, []):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
    except Exception:
        pass
    return pids


def _read_smaps_kib(pid: int) -> tuple[int, int]:
    pss = rss = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for ln in f:
                if ln.startswith("Pss:"):
                    pss = int(ln.split()[1])
                elif ln.startswith("Rss:"):
                    rss = int(ln.split()[1])
    except OSError:
        pass
    return pss, rss


def _find_cgroup_dir(pid: int) -> Path | None:
    try:
        for ln in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if ln.startswith("0::"):
                rel = ln[3:].strip().lstrip("/")
                cg = Path("/sys/fs/cgroup") / rel
                if cg.is_dir():
                    return cg
    except OSError:
        pass
    return None


def _parse_gnu_time(path: Path) -> dict:
    if not path.exists():
        return {}
    txt = path.read_text(errors="replace")
    out: dict[str, object] = {}
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    if m_rss:
        kib = int(m_rss.group(1))
        out["ru_maxrss_kib"] = kib
        out["ru_maxrss_gib"] = round(kib / 1048576.0, 4)
    m_usr = re.search(r"User time \(seconds\):\s*([0-9.]+)", txt)
    if m_usr:
        out["user_time_s"] = float(m_usr.group(1))
    m_sys = re.search(r"System time \(seconds\):\s*([0-9.]+)", txt)
    if m_sys:
        out["sys_time_s"] = float(m_sys.group(1))
    m_el = re.search(r"Elapsed \(wall clock\) time .*?:\s*([0-9:.]+)", txt)
    if m_el:
        out["elapsed_str"] = m_el.group(1)
    return out


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                p = os.path.join(dp, fn)
                if not os.path.islink(p):
                    total += os.lstat(p).st_size
            except OSError:
                pass
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=list(SCHEME_B1_SELECTION.keys()))
    parser.add_argument("--dataset", required=True, choices=["THEIA_E3", "THEIA_E5"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--cpu-mask", default="0-7,16-23")
    parser.add_argument("--tag", default="seed0_b1")
    parser.add_argument("--require-exclusive-gpu", action="store_true")
    parser.add_argument("--min-free-gpu-mib", type=int, default=0)
    parser.add_argument("--clean-artifact-first", action="store_true")
    parser.add_argument("--prune-heavy-cache", action="store_true")
    args = parser.parse_args()

    ensure_nltk_runtime()

    gpu_before = check_gpu_state(args.gpu)
    if args.require_exclusive_gpu and not gpu_before["is_exclusive_idle"]:
        raise RuntimeError(
            f"GPU {args.gpu} is NOT exclusive idle! External apps: {gpu_before['external_compute_apps']}"
        )
    if args.min_free_gpu_mib > 0 and gpu_before["memory_free_mib"] < args.min_free_gpu_mib:
        raise RuntimeError(
            f"VRAM GATE ABORT: GPU {args.gpu} free {gpu_before['memory_free_mib']} MiB "
            f"< required {args.min_free_gpu_mib} MiB! External apps: {gpu_before['external_compute_apps']}"
        )
    print(
        f"[START] {args.dataset} {args.method} (seed={args.seed}, bms={SCHEME_B1_SELECTION[args.method]}) "
        f"| GPU {args.gpu}: free={gpu_before['memory_free_mib']} MiB, exclusive={gpu_before['is_exclusive_idle']}",
        flush=True,
    )

    run_id = f"{args.dataset}_{args.method}_{args.tag}"
    art_dir = ROOT / "artifacts" / args.dataset / args.method
    if args.clean_artifact_first and art_dir.exists():
        shutil.rmtree(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    export_npz = ROOT / "exports" / args.dataset / f"{run_id}_node_preds.npz"
    timing_json = ROOT / "logs" / f"{run_id}_phase_telemetry.json"
    resource_json = ROOT / "logs" / f"{run_id}_resources.json"
    time_log = ROOT / "logs" / f"{run_id}_gnu_time.txt"
    stdout_log = ROOT / "logs" / f"{run_id}.stdout.log"
    stderr_log = ROOT / "logs" / f"{run_id}.stderr.log"
    eval_json = ROOT / "metrics" / f"{run_id}_unified_eval.json"
    metrics_json = ROOT / "logs" / f"{run_id}_pidsmaker_metrics.json"

    for p in (timing_json, export_npz, metrics_json):
        if p.exists():
            p.unlink()

    disk_before = get_disk_bytes()
    bms = SCHEME_B1_SELECTION[args.method]

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "PIDSMAKER_DATASETS_DIR": str(DATASETS_DIR),
            "PIDSMAKER_AUTO_DOWNLOAD": "0",
            "PIDSMAKER_ARTIFACT_DIR": str(art_dir),
            "PIDSMAKER_TIMING_JSON": str(timing_json),
            "PIDSMAKER_EXPORT_NPZ": str(export_npz),
            "TMPDIR": str(ROOT / "tmp"),
            "TEMP": str(ROOT / "tmp"),
            "TMP": str(ROOT / "tmp"),
            "DUCKDB_TEMP_DIRECTORY": str(ROOT / "tmp" / "duckdb"),
            "PIP_CACHE_DIR": str(ROOT / "cache" / "pip"),
            "CONDA_PKGS_DIRS": str(ROOT / "cache" / "conda_pkgs"),
            "TORCH_HOME": str(ROOT / "cache" / "torch"),
            "HF_HOME": str(ROOT / "cache" / "hf"),
            "XDG_CACHE_HOME": str(XDG_RUNTIME),
            "WANDB_MODE": "disabled",
            "PYTHONHASHSEED": str(args.seed),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "16",
            "MKL_NUM_THREADS": "16",
        }
    )
    (ROOT / "tmp" / "duckdb").mkdir(parents=True, exist_ok=True)

    pm_cmd = [
        str(PYTHON),
        "-u",
        str(MAIN_PY),
        args.method,
        args.dataset,
        f"--datasets_dir={DATASETS_DIR}",
        f"--artifact_dir={art_dir}/",
        f"--num_workers={args.num_workers}",
        f"--training.seed={args.seed}",
        f"--featurization.seed={args.seed}",
        "--training.deterministic=True",
        f"--evaluation.best_model_selection={bms}",
        "--evaluation.evaluate_selected_epoch_only=True",
        "--evaluation.save_figures=False",
        "--save_weights",
        "--keep_best_epoch_only",
        f"--metrics_file={metrics_json}",
    ]

    full_cmd = [
        "systemd-run",
        "--user",
        "--scope",
        "-p",
        "MemoryAccounting=yes",
        "taskset",
        "-c",
        args.cpu_mask,
        "/usr/bin/time",
        "-v",
        "-o",
        str(time_log),
        *pm_cmd,
    ]

    monitor_stats = {
        "tree_pss_peak_kib": 0,
        "tree_rss_peak_kib": 0,
        "max_proc_rss_kib": 0,
        "cgroup_peak_bytes": 0,
        "cgroup_anon_peak_bytes": 0,
        "nvml_proc_vram_peak_mib": 0,
        "samples": 0,
    }
    stop_evt = threading.Event()
    t0 = time.perf_counter()

    with open(stdout_log, "w") as fout, open(stderr_log, "w") as ferr:
        proc = subprocess.Popen(full_cmd, env=env, stdout=fout, stderr=ferr)

        def sampler() -> None:
            cg_dir = None
            while not stop_evt.is_set():
                pids = _descendant_pids(proc.pid)
                tot_pss = tot_rss = max_rss = 0
                for p in pids:
                    pss, rss = _read_smaps_kib(p)
                    tot_pss += pss
                    tot_rss += rss
                    if rss > max_rss:
                        max_rss = rss
                if tot_pss > monitor_stats["tree_pss_peak_kib"]:
                    monitor_stats["tree_pss_peak_kib"] = tot_pss
                if tot_rss > monitor_stats["tree_rss_peak_kib"]:
                    monitor_stats["tree_rss_peak_kib"] = tot_rss
                if max_rss > monitor_stats["max_proc_rss_kib"]:
                    monitor_stats["max_proc_rss_kib"] = max_rss

                if cg_dir is None:
                    for p in pids:
                        if p != proc.pid:
                            cg_dir = _find_cgroup_dir(p)
                            if cg_dir and "run-" in cg_dir.name:
                                break
                if cg_dir and cg_dir.is_dir():
                    try:
                        pk = int((cg_dir / "memory.peak").read_text().strip())
                        if pk > monitor_stats["cgroup_peak_bytes"]:
                            monitor_stats["cgroup_peak_bytes"] = pk
                    except OSError:
                        pass
                    try:
                        for ln in (cg_dir / "memory.stat").read_text().splitlines():
                            if ln.startswith("anon "):
                                anon = int(ln.split()[1])
                                if anon > monitor_stats["cgroup_anon_peak_bytes"]:
                                    monitor_stats["cgroup_anon_peak_bytes"] = anon
                                break
                    except OSError:
                        pass

                # NVML per-PID GPU memory for our process tree
                try:
                    raw = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=pid,used_gpu_memory",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=2,
                    ).strip()
                    vram_sum = 0
                    for ln in raw.splitlines():
                        if not ln.strip():
                            continue
                        parts = [x.strip() for x in ln.split(",")]
                        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
                            vram_sum += int(parts[1])
                    if vram_sum > monitor_stats["nvml_proc_vram_peak_mib"]:
                        monitor_stats["nvml_proc_vram_peak_mib"] = vram_sum
                except Exception:
                    pass

                monitor_stats["samples"] += 1
                stop_evt.wait(0.2)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        ret = proc.wait()
        stop_evt.set()
        th.join(timeout=3.0)

    e2e_wall_s = time.perf_counter() - t0
    disk_after_run = get_disk_bytes()
    art_size_before_prune = dir_size_bytes(art_dir)

    phase_tel = json.loads(timing_json.read_text()) if timing_json.exists() else {}
    gnu_time = _parse_gnu_time(time_log)

    res_summary = {
        "run_id": run_id,
        "dataset": args.dataset,
        "method": args.method,
        "seed": args.seed,
        "gpu_idx": args.gpu,
        "gpu0_free_mib": gpu_before["memory_free_mib"] if args.gpu == 0 else None,
        "gpu_exclusive": gpu_before["is_exclusive_idle"],
        "gpu_exclusive_idle_at_start": gpu_before["is_exclusive_idle"],
        "gpu_before": gpu_before,
        "cpu_mask": args.cpu_mask,
        "best_model_selection": bms,
        "exit_code": ret,
        "e2e_wall_s": round(e2e_wall_s, 4),
        "gnu_time": gnu_time,
        "host_ram": {
            "ru_maxrss_gib": gnu_time.get("ru_maxrss_gib"),
            "tree_pss_peak_gib": round(monitor_stats["tree_pss_peak_kib"] / 1048576.0, 4),
            "tree_rss_peak_gib": round(monitor_stats["tree_rss_peak_kib"] / 1048576.0, 4),
            "max_proc_rss_gib": round(monitor_stats["max_proc_rss_kib"] / 1048576.0, 4),
            "cgroup_peak_gib": round(monitor_stats["cgroup_peak_bytes"] / (1024**3), 4),
            "cgroup_anon_peak_gib": round(monitor_stats["cgroup_anon_peak_bytes"] / (1024**3), 4),
            "samples": monitor_stats["samples"],
        },
        "gpu_vram": {
            "nvml_proc_peak_mib": monitor_stats["nvml_proc_vram_peak_mib"],
            "train_alloc_peak_mib": phase_tel.get("training", {}).get("peak_train_vram_alloc_mib"),
            "train_reserved_peak_mib": phase_tel.get("training", {}).get("peak_train_vram_reserved_mib"),
            "val_alloc_peak_mib": phase_tel.get("inference", {}).get("val_last", {}).get("peak_vram_alloc_mib"),
            "val_reserved_peak_mib": phase_tel.get("inference", {}).get("val_last", {}).get("peak_vram_reserved_mib"),
            "test_alloc_peak_mib": phase_tel.get("inference", {}).get("test_selected", {}).get("peak_vram_alloc_mib"),
            "test_reserved_peak_mib": phase_tel.get("inference", {}).get("test_selected", {}).get("peak_vram_reserved_mib"),
        },
        "phase_telemetry": phase_tel,
        "disk": {
            "artifact_bytes_before_prune": art_size_before_prune,
            "artifact_gib_before_prune": round(art_size_before_prune / (1024**3), 4),
            "root_used_delta_bytes": disk_after_run["/"]["used_bytes"] - disk_before["/"]["used_bytes"],
            "datadisk_avail_gib_after": round(disk_after_run["/mnt/datadisk"]["avail_bytes"] / (1024**3), 3),
        },
    }
    resource_json.write_text(json.dumps(res_summary, indent=2) + "\n")

    if ret != 0:
        print(f"ERROR: PIDSMaker exited with code {ret}. Check {stderr_log}", file=sys.stderr)
        sys.exit(ret)

    if not export_npz.exists():
        print(f"ERROR: Expected export .npz missing: {export_npz}", file=sys.stderr)
        sys.exit(2)

    # Immediately run strictly label-free unified evaluator
    subprocess.check_call(
        [
            str(PYTHON),
            str(EVAL_PY),
            "--dataset",
            args.dataset,
            "--export-npz",
            str(export_npz),
            "--resource-json",
            str(resource_json),
            "--out-json",
            str(eval_json),
        ]
    )

    # Optional pruning of rebuildable heavy caches AFTER export + unified eval succeed
    if args.prune_heavy_cache:
        pruned_bytes = 0
        for heavy in ("construction", "transformation", "feat_inference", "batching"):
            hp = art_dir / heavy
            if hp.exists():
                pruned_bytes += dir_size_bytes(hp)
                shutil.rmtree(hp)
        disk_after_prune = get_disk_bytes()
        res_summary["disk"]["pruned_heavy_cache_gib"] = round(pruned_bytes / (1024**3), 4)
        res_summary["disk"]["datadisk_avail_gib_after_prune"] = round(
            disk_after_prune["/mnt/datadisk"]["avail_bytes"] / (1024**3), 3
        )
        resource_json.write_text(json.dumps(res_summary, indent=2) + "\n")
        print(
            f"[PRUNE] Freed {pruned_bytes / (1024**3):.2f} GiB heavy caches; "
            f"/mnt/datadisk free = {res_summary['disk']['datadisk_avail_gib_after_prune']:.2f} GiB"
        )


if __name__ == "__main__":
    main()
