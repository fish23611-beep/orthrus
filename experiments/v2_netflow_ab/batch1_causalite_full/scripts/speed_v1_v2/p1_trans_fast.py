"""Python wrapper for `p1_trans_fast.cpp`: C++17 OpenMP Trans batch assembler & fast tail combiner."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_efficiency/speed_v1_cache")
CPP_PATH = CODE_DIR / "p1_trans_fast.cpp"

_LIB: ctypes.CDLL | None = None


def get_trans_fast_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = CACHE_DIR / f"libp1_trans_fast_{h}.so"
    if not so_path.exists():
        tmp = CACHE_DIR / f"libp1_trans_fast_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-std=c++17", "-shared", "-fPIC", str(CPP_PATH), "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.test_f16_table.argtypes = [ctypes.c_void_p]
    lib.test_f16_table.restype = None

    lib.fast_assemble_trans_batch.argtypes = [
        ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.fast_assemble_trans_batch.restype = None

    lib.fast_ref_build_coarse_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.fast_ref_build_coarse_f32.restype = None

    lib.fast_combine_tail_scores.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.fast_combine_tail_scores.restype = None
    _LIB = lib
    return lib


class FastTransTailCombiner:
    """2-level L2-cache coarse-pivot empirical tail combiner matching `recover_frozen_scores._combine_all_outputs` (oof_blocks=0)."""

    def __init__(self, refs: dict[str, np.ndarray], *, num_threads: int = 4) -> None:
        self.lib = get_trans_fast_lib()
        self.num_threads = int(num_threads)
        self.refs: dict[str, np.ndarray] = {}
        self.coarse: dict[str, tuple[np.ndarray, int, int]] = {}
        for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
            arr = refs.get(k)
            if arr is None or arr.size == 0:
                arr = np.empty(0, dtype=np.float32)
                self.refs[k] = arr
                self.coarse[k] = (np.empty(0, dtype=np.float32), 0, 1)
                continue
            arr_c = np.ascontiguousarray(arr, dtype=np.float32)
            n = int(arr_c.size)
            n_c = min(65536, max(1, n // 64))
            step = max(1, (n + n_c - 1) // n_c)
            n_coarse = (n + step - 1) // step
            cvals = np.empty(n_coarse, dtype=np.float32)
            self.lib.fast_ref_build_coarse_f32(arr_c.ctypes.data, n, n_coarse, step, cvals.ctypes.data)
            self.refs[k] = arr_c
            self.coarse[k] = (cvals, n_coarse, step)

    def combine(
        self,
        surp: dict[str, np.ndarray],
        *,
        u_fb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1 = np.ascontiguousarray(surp["x1"], dtype=np.float32)
        n = int(x1.size)
        if n == 0:
            return np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.uint8)
        x2 = np.ascontiguousarray(surp["x2"], dtype=np.float32)
        x3 = np.ascontiguousarray(surp["x3"], dtype=np.float32)
        x4a = np.ascontiguousarray(surp["x4a"], dtype=np.float32)
        x4b = np.ascontiguousarray(surp["x4b"], dtype=np.float32)
        ufb = np.ascontiguousarray(u_fb, dtype=np.float32) if u_fb is not None else None

        out_str = np.empty(n, dtype=np.float32)
        out_ctx = np.empty(n, dtype=np.float32)
        out_cm = np.empty(n, dtype=np.uint8)

        def _arg(k: str):
            r = self.refs[k]
            c, nc, st = self.coarse[k]
            return (r.ctypes.data if r.size else 0), int(r.size), (c.ctypes.data if c.size else 0), nc, st

        self.lib.fast_combine_tail_scores(
            n,
            x1.ctypes.data, x2.ctypes.data, x3.ctypes.data, x4a.ctypes.data, x4b.ctypes.data,
            (ufb.ctypes.data if ufb is not None and ufb.size else 0),
            *_arg("x1"), *_arg("x2"), *_arg("x3"), *_arg("x4a"), *_arg("x4b"), *_arg("u_fb"),
            out_str.ctypes.data, out_ctx.ctypes.data, out_cm.ctypes.data,
            self.num_threads,
        )
        return out_str, out_ctx, out_cm
