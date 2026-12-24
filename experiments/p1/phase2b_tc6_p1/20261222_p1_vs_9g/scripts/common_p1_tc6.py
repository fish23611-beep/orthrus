#!/usr/bin/env python3
"""Shared isolated utilities for TC6 unified F2/P1 retraining & comparison vs MSTC 9G.

STRICT ISOLATION GUARANTEES:
  - Writes ONLY inside OUT_ROOT = experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g
  - Compiles C kernels ONLY inside OUT_ROOT/kernels/
  - Sets TMPDIR/TEMP/TMP strictly inside OUT_ROOT/tmp/
  - NEVER clears or alters CUDA_VISIBLE_DEVICES at import time
  - Enforces R10-M (10 relations 0..9, EVENT_FORK -> EVENT_CLONE=9) with zero R11 slot
"""
from __future__ import annotations

import csv
import ctypes
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

# =============================================================================
# Canonical Paths & Experiment Constants
# =============================================================================

OUT_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g")
SCRIPTS_DIR = OUT_ROOT / "scripts"
KERNELS_DIR = OUT_ROOT / "kernels"
CACHE_ROOT = OUT_ROOT / "cache"
MODELS_ROOT = OUT_ROOT / "models"
EVAL_ROOT = OUT_ROOT / "eval"
LOGS_DIR = OUT_ROOT / "logs"
TMP_ROOT = OUT_ROOT / "tmp"

ORTHRUS_NEXT_ROOT = (Path(__file__).resolve().parents[5] / ".")
MSTC_PYTHON = sys.executable
DUCKDB_PYTHON = os.environ.get("P1_DUCKDB_PYTHON", sys.executable)

STAGE7_MANIFEST = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")
RESOLVED_SPLITS_JSON = (Path(__file__).resolve().parents[5] / "experiments/stage9g/phase2b_tc6_v1/preflight/20261218_160900_tc6_preflight_v1/resolved_splits.json")
P3_CACHE_ROOT = (Path(__file__).resolve().parents[5] / "experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1/cache")
STAGE9_SCRIPTS_DIR = (Path(__file__).resolve().parents[5] / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts")
STAGE9G_FREEZE_DIR = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_stage9g/20261221_stage9g_freeze")
ALL8_UNTUNED_DIR = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_stage9b_all8/20261221_5baselines_s1_s4")
ALL8_TUNED_DIR = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed")

# Execution order specified by protocol (S0 pilot order, also reused for S1..S4)
S0_DATASET_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CLEARSCOPE_E5",
    "CLEARSCOPE_E3",
    "CADETS_E3",
    "THEIA_E5",
    "CADETS_E5",
)
CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

# Exact R10-M relation mapping (10 relations 0..9; EVENT_FORK -> EVENT_CLONE=9)
REL10_ORDER: tuple[str, ...] = (
    "EVENT_CONNECT",   # 0
    "EVENT_EXECUTE",   # 1
    "EVENT_OPEN",      # 2
    "EVENT_READ",      # 3
    "EVENT_RECVFROM",  # 4
    "EVENT_RECVMSG",   # 5
    "EVENT_SENDMSG",   # 6
    "EVENT_SENDTO",    # 7
    "EVENT_WRITE",     # 8
    "EVENT_CLONE",     # 9  (includes FreeBSD EVENT_FORK under R10-M)
)
NUM_RELS_R10M: int = 10
VIEWC_DIM_R10M: int = 3 * (6 * NUM_RELS_R10M + 7) + 2  # 3 * 67 + 2 = 203
WINDOW_NS_15M: int = 900 * 1_000_000_000
HIST_CONT_TOTAL: int = 64
HIST_EMA_TOTAL: int = 128

# The 6 required shared-score configurations
CONFIGS_6: tuple[str, ...] = (
    "P1/H-no-floor",
    "P0/H-no-floor",
    "P1/H",
    "P0/H",
    "P1/S4_robust",
    "P1/H-no-floor(frozen-P0-thr)",
)

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0


class DiskRedlineError(RuntimeError):
    """Raised when disk free space remains below redline even after cleaning OUT_ROOT/tmp."""


def ensure_dirs() -> None:
    for d in (OUT_ROOT, SCRIPTS_DIR, KERNELS_DIR, CACHE_ROOT, MODELS_ROOT, EVAL_ROOT, LOGS_DIR, TMP_ROOT):
        d.mkdir(parents=True, exist_ok=True)


def set_isolated_tmp_env(env: dict[str, str] | None = None) -> dict[str, str]:
    ensure_dirs()
    target = os.environ if env is None else env
    target["TMPDIR"] = str(TMP_ROOT)
    target["TEMP"] = str(TMP_ROOT)
    target["TMP"] = str(TMP_ROOT)
    target["PYTHONDONTWRITEBYTECODE"] = "1"
    return target


def add_readonly_paper2_paths() -> None:
    """Add release src and stage7b5_core directory read-only to sys.path (NO CUDA side effects)."""
    for p in (
        str(ORTHRUS_NEXT_ROOT / "src"),
        str(ORTHRUS_NEXT_ROOT / "analyses" / "paper2_stage7b5_debias_and_subj_veto"),
        str(ORTHRUS_NEXT_ROOT / "analyses" / "paper2_stage6_e5_closed_book"),
        str(STAGE9_SCRIPTS_DIR),
        str(ORTHRUS_NEXT_ROOT / "experiments/stage9g"),
    ):
        if p not in sys.path:
            sys.path.append(p)


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def disk_free_gib() -> dict[str, float]:
    out = {}
    for mp in ("/", "."):
        du = shutil.disk_usage(mp)
        out[mp] = round(du.free / float(1024**3), 3)
    return out


def cleanup_out_tmp() -> int:
    """Remove all files/dirs inside OUT_ROOT/tmp without touching anything outside OUT_ROOT."""
    removed = 0
    if not TMP_ROOT.exists():
        return 0
    for child in list(TMP_ROOT.iterdir()):
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def check_disk_or_pause(
    context: str = "",
    min_data_gib: float = DISK_REDLINE_DATA_GIB,
    min_root_gib: float = DISK_REDLINE_ROOT_GIB,
) -> dict[str, float]:
    """Enforce hard disk redline before every dataset/seed write."""
    df = disk_free_gib()
    if df["."] < min_data_gib or df["/"] < min_root_gib:
        log(f"[DISK_WARN] {context}: free /={df['/']:.2f}GiB, .={df['.']:.2f}GiB -> cleaning {TMP_ROOT}")
        cleanup_out_tmp()
        df = disk_free_gib()
        if df["."] < min_data_gib or df["/"] < min_root_gib:
            raise DiskRedlineError(
                f"HARD DISK REDLINE ({context}): /={df['/']:.2f}GiB (min {min_root_gib}), "
                f".={df['.']:.2f}GiB (min {min_data_gib}). Safe pause triggered."
            )
    return df


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    txt = json.dumps(obj, indent=2, ensure_ascii=False)
    tmp.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
    else:
        cols = list(fieldnames)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in cols:
                v = r.get(k)
                if isinstance(v, float) and (not math.isfinite(v)):
                    clean[k] = ""
                elif v is None:
                    clean[k] = ""
                else:
                    clean[k] = v
            w.writerow(clean)
    os.replace(tmp, p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================
# Free & Unclaimed GPU Detection (Respects Existing tuned_gpu{0,1} Queues)
# =============================================================================

def _is_tuned_queue_holding_gpu(gpu_id: int) -> tuple[bool, str]:
    """Check if existing tuned queue owns GPU `gpu_id` via lockfile, tmux session, or worker process."""
    lock_p = ALL8_TUNED_DIR / "locks" / f"gpu{gpu_id}.lock"
    if lock_p.exists():
        try:
            fh = lock_p.open("r+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh, fcntl.LOCK_UN)
            except BlockingIOError:
                return True, f"flock:{lock_p.name}"
            finally:
                fh.close()
        except OSError:
            pass

    try:
        r = subprocess.run(
            ["tmux", "has-session", "-t", f"tuned_gpu{gpu_id}"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if r.returncode == 0:
            return True, f"tmux:tuned_gpu{gpu_id}"
    except Exception:
        pass

    try:
        r = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=False, timeout=5)
        for line in r.stdout.splitlines():
            if "20261222_all7_tuned_5seed/worker.py" in line and line.strip().endswith(f" {gpu_id}"):
                return True, f"proc:worker.py {gpu_id}"
    except Exception:
        pass

    return False, "free"


def inspect_gpus() -> list[dict[str, Any]]:
    """Return status of all GPUs including nvidia-smi compute procs, memory, and tuned-queue ownership."""
    out: list[dict[str, Any]] = []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        gpu_rows = [line.strip() for line in r.stdout.splitlines() if line.strip()]
    except Exception as exc:
        return [{"error": str(exc)}]

    compute_by_uuid: dict[str, list[dict[str, Any]]] = {}
    try:
        rc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        for line in rc.stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            parts = [x.strip() for x in s.split(",", 3)]
            if len(parts) >= 3:
                compute_by_uuid.setdefault(parts[0], []).append({
                    "pid": int(parts[1]),
                    "mem_mib": int(parts[2]) if parts[2].isdigit() else 0,
                    "proc": parts[3] if len(parts) > 3 else "",
                })
    except Exception:
        pass

    for row in gpu_rows:
        parts = [x.strip() for x in row.split(",")]
        idx = int(parts[0])
        guuid = parts[1]
        mem_used = int(parts[2])
        mem_free = int(parts[3])
        util = int(parts[4])
        cprocs = compute_by_uuid.get(guuid, [])
        q_busy, q_reason = _is_tuned_queue_holding_gpu(idx)
        is_free = (not q_busy) and (len(cprocs) == 0) and (mem_used < 500) and (mem_free >= 18000)
        out.append({
            "gpu_id": idx,
            "uuid": guuid,
            "mem_used_mib": mem_used,
            "mem_free_mib": mem_free,
            "util_pct": util,
            "compute_procs": cprocs,
            "queue_claimed": q_busy,
            "queue_reason": q_reason,
            "available": is_free,
        })
    return out


def find_free_unclaimed_gpu() -> tuple[int | None, list[dict[str, Any]]]:
    infos = inspect_gpus()
    for info in infos:
        if info.get("available"):
            return int(info["gpu_id"]), infos
    return None, infos


# =============================================================================
# Isolated C Kernels Compiled Strictly Inside OUT_ROOT/kernels/
# =============================================================================

_WP_LIB = None
_VC_LIB = None


def configure_isolated_s7b5() -> Any:
    """Import stage7b5_core read-only and redirect its C kernel cache strictly to OUT_ROOT/kernels/."""
    add_readonly_paper2_paths()
    ensure_dirs()
    import stage7b5_core as s7b5
    s7b5.CKERNEL_DIR = KERNELS_DIR
    s7b5._WIN_LIB = None
    s7b5._FAST_LIB = None
    return s7b5


def get_win_pair_lib_isolated() -> ctypes.CDLL:
    """Compile _WIN_PAIR_HIST_C strictly inside OUT_ROOT/kernels/win_pair_p1.so."""
    global _WP_LIB
    if _WP_LIB is not None:
        return _WP_LIB
    s7b5 = configure_isolated_s7b5()
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    c_path = KERNELS_DIR / "win_pair_p1.c"
    so_path = KERNELS_DIR / "win_pair_p1.so"
    src_c = s7b5._WIN_PAIR_HIST_C
    if (not c_path.exists()) or c_path.read_text(encoding="utf-8") != src_c or (not so_path.exists()):
        c_path.write_text(src_c, encoding="utf-8")
        tmp_so = KERNELS_DIR / f"win_pair_p1.{os.getpid()}.so"
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.alloc_states.argtypes = [ctypes.c_int64]
    lib.alloc_states.restype = ctypes.c_void_p
    lib.free_states.argtypes = [ctypes.c_void_p]
    lib.free_states.restype = None
    lib.scan_split_win_pairs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.scan_split_win_pairs.restype = None
    _WP_LIB = lib
    return lib


def get_causal_viewc_lib_isolated() -> ctypes.CDLL:
    """Load the audited combined C source from this release."""
    global _VC_LIB
    if _VC_LIB is not None:
        return _VC_LIB
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    c_path = Path(__file__).resolve().parents[1] / "kernels/causal_viewc_p1.c"
    so_path = KERNELS_DIR / ("causal_viewc_" + sha256_bytes(c_path.read_bytes())[:16] + ".so")
    if not so_path.exists():
        tmp_so = KERNELS_DIR / f"causal_viewc_p1.{os.getpid()}.so"
        subprocess.run(
            ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.extract_causal_prefix_viewc_c.argtypes = [
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.POINTER(ctypes.c_float),
    ]
    lib.extract_causal_prefix_viewc_c.restype = None
    lib.vc_stream_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.vc_stream_create.restype = ctypes.c_void_p
    lib.vc_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.vc_stream_destroy.restype = None
    lib.vc_stream_ingest_window.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vc_stream_ingest_window.restype = None
    lib.vc_stream_materialize.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.POINTER(ctypes.c_float),
    ]
    lib.vc_stream_materialize.restype = None
    _VC_LIB = lib
    return lib


class CausalViewCStreamerR10M:
    """Strictly causal O(window) incremental View C + undirected causal-degree engine for R10-M (num_rels=10)."""

    def __init__(
        self,
        num_nodes: int,
        node_types: np.ndarray,
        num_rels: int = NUM_RELS_R10M,
        zstd: Any | None = None,
    ) -> None:
        self.lib = get_causal_viewc_lib_isolated()
        self.num_nodes = int(num_nodes)
        self.num_rels = int(num_rels)
        assert self.num_rels == NUM_RELS_R10M, f"Expected R10-M num_rels=10, got {self.num_rels}"
        self.d_tot = 3 * (6 * self.num_rels + 7) + 2
        self.nt_all = np.ascontiguousarray(node_types, dtype=np.int8)
        self.ptr = self.lib.vc_stream_create(self.num_nodes, self.num_rels)
        if zstd is not None:
            self.apply_z = 1
            self._mu = np.ascontiguousarray(zstd.means_, dtype=np.float32)
            self._isd = np.ascontiguousarray(zstd.inv_stds_, dtype=np.float32)
            assert self._mu.shape == (3, self.d_tot), f"zstd shape mismatch: {self._mu.shape} vs (3, {self.d_tot})"
            self._clip = float(zstd.clip_val)
        else:
            self.apply_z = 0
            self._mu = None
            self._isd = None
            self._clip = 10.0

    def ingest_window(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        count: np.ndarray,
        rel: np.ndarray,
        deg_causal_out: np.ndarray | None = None,
    ) -> None:
        s = np.ascontiguousarray(src, dtype=np.int32)
        d = np.ascontiguousarray(dst, dtype=np.int32)
        c = np.ascontiguousarray(count, dtype=np.int32)
        r = np.ascontiguousarray(rel, dtype=np.int8)
        deg_ptr = (
            deg_causal_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if deg_causal_out is not None
            else ctypes.POINTER(ctypes.c_int32)()
        )
        self.lib.vc_stream_ingest_window(
            self.ptr, int(s.size),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.nt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            deg_ptr,
        )

    def materialize(self, query_nids: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(query_nids, dtype=np.int32)
        out = np.zeros((q.size, self.d_tot), dtype=np.float32)
        if q.size == 0:
            return out
        mu_p = self._mu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if self._mu is not None else ctypes.POINTER(ctypes.c_float)()
        isd_p = self._isd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if self._isd is not None else ctypes.POINTER(ctypes.c_float)()
        self.lib.vc_stream_materialize(
            self.ptr, int(q.size),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.nt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.apply_z, mu_p, isd_p, ctypes.c_float(self._clip),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def close(self) -> None:
        if getattr(self, "ptr", None):
            self.lib.vc_stream_destroy(self.ptr)
            self.ptr = None

    def __del__(self) -> None:
        self.close()


def extract_causal_prefix_viewc_r10m(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    rel: np.ndarray,
    count: np.ndarray,
    node_types: np.ndarray,
    active_nodes: np.ndarray,
    eval_win_per_active: np.ndarray,
    *,
    num_rels: int = NUM_RELS_R10M,
    tick_ns: int = WINDOW_NS_15M,
    zstd: Any | None = None,
) -> np.ndarray:
    assert int(num_rels) == NUM_RELS_R10M
    lib = get_causal_viewc_lib_isolated()
    num_nodes = int(node_types.size)
    active = np.ascontiguousarray(active_nodes, dtype=np.int32)
    num_active = int(active.size)
    eval_w = np.ascontiguousarray(eval_win_per_active, dtype=np.int64)
    assert eval_w.size == num_active

    tf = np.ascontiguousarray(t_first, dtype=np.int64)
    if tf.size > 1 and np.any(tf[1:] < tf[:-1]):
        ord_e = np.argsort(tf, kind="mergesort")
        src_a = np.ascontiguousarray(src[ord_e], dtype=np.int32)
        dst_a = np.ascontiguousarray(dst[ord_e], dtype=np.int32)
        tf = np.ascontiguousarray(tf[ord_e], dtype=np.int64)
        rel_a = np.ascontiguousarray(rel[ord_e], dtype=np.int8)
        cnt_a = np.ascontiguousarray(count[ord_e], dtype=np.int32)
    else:
        src_a = np.ascontiguousarray(src, dtype=np.int32)
        dst_a = np.ascontiguousarray(dst, dtype=np.int32)
        rel_a = np.ascontiguousarray(rel, dtype=np.int8)
        cnt_a = np.ascontiguousarray(count, dtype=np.int32)

    nt_all = np.ascontiguousarray(node_types, dtype=np.int8)
    nt_act = np.ascontiguousarray(nt_all[active], dtype=np.int8)
    n2l = np.full(num_nodes, -1, dtype=np.int32)
    n2l[active] = np.arange(num_active, dtype=np.int32)
    due_order = np.ascontiguousarray(np.argsort(eval_w, kind="mergesort"), dtype=np.int32)

    d_tot = 3 * (6 * int(num_rels) + 7) + 2
    out_z = np.zeros((num_active, d_tot), dtype=np.float32)

    apply_z = 0
    mu_ptr = ctypes.POINTER(ctypes.c_float)()
    isd_ptr = ctypes.POINTER(ctypes.c_float)()
    clip_val = 10.0
    if zstd is not None:
        apply_z = 1
        mu_arr = np.ascontiguousarray(zstd.means_, dtype=np.float32)
        isd_arr = np.ascontiguousarray(zstd.inv_stds_, dtype=np.float32)
        assert mu_arr.shape == (3, d_tot)
        mu_ptr = mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        isd_ptr = isd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        clip_val = float(zstd.clip_val)

    lib.extract_causal_prefix_viewc_c(
        int(src_a.size), num_active, int(num_rels), int(tick_ns),
        src_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        cnt_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rel_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        nt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        n2l.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nt_act.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        eval_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        due_order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        apply_z, mu_ptr, isd_ptr, ctypes.c_float(clip_val),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_z


def build_window_pairs_safe_r10m(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    rel: np.ndarray,
    num_relations: int = NUM_RELS_R10M,
    tick_ns: int = WINDOW_NS_15M,
) -> dict[str, Any]:
    """Deduplicate (tick, src, dst) multi-hot pairs under R10-M (num_relations=10)."""
    assert int(num_relations) == NUM_RELS_R10M
    n_ev = int(src.size)
    if n_ev == 0:
        return {
            "n_events": 0,
            "n_pairs": 0,
            "pair_tick": np.empty(0, dtype=np.int64),
            "pair_src": np.empty(0, dtype=np.int32),
            "pair_dst": np.empty(0, dtype=np.int32),
            "ev_to_pair": np.empty(0, dtype=np.int32),
            "y_mh": np.empty((0, num_relations), dtype=np.uint8),
        }

    assert int(rel.min()) >= 0 and int(rel.max()) < num_relations, (
        f"Relation ID out of R10-M bounds [0, {num_relations}): [{rel.min()}, {rel.max()}]"
    )
    assert not np.any(src == dst), "Internal self-loop detected in build_window_pairs_safe_r10m!"

    import torch

    ticks = (t_first // tick_ns).astype(np.int64)
    tick0 = int(ticks[0])
    tick_rel = ticks - tick0
    max_node = max(int(src.max()), int(dst.max()))
    max_trel = int(tick_rel.max())

    if max_node < (1 << 24) and max_trel < (1 << 15) and int(tick_rel.min()) >= 0:
        keys = (
            (tick_rel.astype(np.uint64) << np.uint64(48))
            | (src.astype(np.uint64) << np.uint64(24))
            | dst.astype(np.uint64)
        )
        sorted_k, order = torch.sort(torch.from_numpy(keys.view(np.int64)))
        sk_np = sorted_k.numpy().view(np.uint64)
        ord_np = order.numpy()

        is_new = np.empty(n_ev, dtype=np.bool_)
        is_new[0] = True
        is_new[1:] = sk_np[1:] != sk_np[:-1]
        pair_idx_sorted = np.cumsum(is_new, dtype=np.int64) - 1
        n_pairs = int(pair_idx_sorted[-1]) + 1

        uniq_k = sk_np[is_new]
        pair_tick = (uniq_k >> np.uint64(48)).astype(np.int64) + tick0
        pair_src = ((uniq_k >> np.uint64(24)) & np.uint64(0xFFFFFF)).astype(np.int32)
        pair_dst = (uniq_k & np.uint64(0xFFFFFF)).astype(np.int32)
    else:
        ord_np = np.lexsort((dst, src, ticks))
        ts = ticks[ord_np]
        ss = src[ord_np]
        ds = dst[ord_np]
        is_new = np.empty(n_ev, dtype=np.bool_)
        is_new[0] = True
        is_new[1:] = (ts[1:] != ts[:-1]) | (ss[1:] != ss[:-1]) | (ds[1:] != ds[:-1])
        pair_idx_sorted = np.cumsum(is_new, dtype=np.int64) - 1
        n_pairs = int(pair_idx_sorted[-1]) + 1
        pair_tick = ts[is_new].astype(np.int64)
        pair_src = ss[is_new].astype(np.int32)
        pair_dst = ds[is_new].astype(np.int32)

    ev_to_pair = np.empty(n_ev, dtype=np.int32)
    ev_to_pair[ord_np] = pair_idx_sorted.astype(np.int32)

    y_mh = np.zeros((n_pairs, num_relations), dtype=np.uint8)
    y_mh[ev_to_pair, rel] = 1

    return {
        "n_events": n_ev,
        "n_pairs": n_pairs,
        "pair_tick": np.ascontiguousarray(pair_tick, dtype=np.int64),
        "pair_src": np.ascontiguousarray(pair_src, dtype=np.int32),
        "pair_dst": np.ascontiguousarray(pair_dst, dtype=np.int32),
        "ev_to_pair": ev_to_pair,
        "y_mh": y_mh,
    }


def compute_eweight_train_only(
    counts: np.ndarray,
    total_samples: int,
    *,
    w_max: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    cnt = np.asarray(counts, dtype=np.int64)
    tot = max(int(total_samples), 1)
    active_mask = cnt > 0
    raw = np.sqrt(np.maximum(tot - cnt, 0).astype(np.float64) / np.maximum(cnt, 1).astype(np.float64))
    w = np.clip(raw, 1.0, float(w_max)).astype(np.float32)
    return w, active_mask


def compute_node_first_peak_eval_windows(
    ev_split: dict[str, np.ndarray],
    active_nodes: np.ndarray,
    node_types: np.ndarray,
    edge_score: np.ndarray | None = None,
    tick_ns: int = WINDOW_NS_15M,
) -> np.ndarray:
    """Assign each active node its strictly causal first-peak window (no future events)."""
    num_nodes = int(node_types.size)
    active = np.asarray(active_nodes, dtype=np.int32)
    src = ev_split["src"]
    dst = ev_split["dst"]
    wins = (ev_split["t_first"] // tick_ns).astype(np.int64)

    if edge_score is None:
        best_w = np.full(num_nodes, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(best_w, src, wins)
        np.minimum.at(best_w, dst, wins)
        return best_w[active]

    sc = np.asarray(edge_score, dtype=np.float64)
    best_s = np.full(num_nodes, -1e30, dtype=np.float64)
    np.maximum.at(best_s, src, sc)
    np.maximum.at(best_s, dst, sc)
    best_w = np.full(num_nodes, np.iinfo(np.int64).max, dtype=np.int64)
    m_s = sc >= best_s[src] - 1e-12
    m_d = sc >= best_s[dst] - 1e-12
    np.minimum.at(best_w, src[m_s], wins[m_s])
    np.minimum.at(best_w, dst[m_d], wins[m_d])
    return best_w[active]


def compute_template_history_stats(
    splits: list[dict[str, np.ndarray]],
    key_arr: np.ndarray,
    vocab_size: int,
    window_ns: int = WINDOW_NS_15M,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (distinct_15m_windows, distinct_node_ids) per semantic key on benign splits."""
    non_empty = [sp for sp in splits if sp["src"].size > 0]
    if not non_empty:
        return np.zeros(vocab_size, dtype=np.int32), np.zeros(vocab_size, dtype=np.int32)
    global_bkt_min = min(int((sp["t_first"] // int(window_ns)).min()) for sp in non_empty)
    win_keys_list = []
    node_keys_list = []
    for sp in non_empty:
        src = sp["src"]
        dst = sp["dst"]
        bkt_rel = (sp["t_first"] // int(window_ns)).astype(np.int64) - global_bkt_min
        assert int(bkt_rel.max()) + 1 < (1 << 24), f"unexpected bucket span {int(bkt_rel.max())}"
        ep = np.concatenate([src, dst]).astype(np.int64)
        ep_bkt = np.concatenate([bkt_rel, bkt_rel])
        k = key_arr[ep].astype(np.int64)
        win_keys_list.append((k << 24) | ep_bkt)
        node_keys_list.append((k << 32) | ep)
    all_wk = np.unique(np.concatenate(win_keys_list))
    win_cnt = np.bincount((all_wk >> 24).astype(np.int64), minlength=vocab_size).astype(np.int32)
    all_nk = np.unique(np.concatenate(node_keys_list))
    node_cnt = np.bincount((all_nk >> 32).astype(np.int64), minlength=vocab_size).astype(np.int32)
    return win_cnt, node_cnt
