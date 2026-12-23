"""ctypes wrapper for `src/mstc/stage35_native.c` (`_stage35_native.so`)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

_SO_PATH = Path(__file__).with_name("_stage35_native.so")
_LIB: ctypes.CDLL | None = None


def load_native() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _SO_PATH.exists():
        raise FileNotFoundError(f"Compiled native library not found: {_SO_PATH}")
    lib = ctypes.CDLL(str(_SO_PATH))

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.compute_train_gaps_exact_ns.argtypes = [
        ctypes.c_int32, ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p
    ]
    lib.compute_train_gaps_exact_ns.restype = ctypes.c_int64

    lib.simulate_multiscale_c64_exact.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p, c_i64_p,
        c_i64_p, c_i64_p, c_i32_p, c_i32_p,
        c_i64_p, ctypes.c_int32, ctypes.c_char_p,
    ]
    lib.simulate_multiscale_c64_exact.restype = ctypes.c_int

    lib.d1_exact_first_appear_c.argtypes = [
        ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_i64_p, c_i32_p, c_i32_p, c_i32_p, c_u8_p, c_u64_p,
    ]
    lib.d1_exact_first_appear_c.restype = ctypes.c_int

    lib.d1_capped_stream_c.argtypes = [
        ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_i64_p, c_i32_p, c_i32_p, c_u8_p, c_u64_p,
    ]
    lib.d1_capped_stream_c.restype = ctypes.c_int

    lib.d1_stream_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.d1_stream_create.restype = ctypes.c_void_p

    lib.d1_stream_update_batch.argtypes = [ctypes.c_void_p, ctypes.c_int64, c_i64_p, c_i64_p]
    lib.d1_stream_update_batch.restype = ctypes.c_int32

    lib.d1_stream_query_batch_flags.argtypes = [ctypes.c_void_p, ctypes.c_int64, c_i64_p, c_i64_p, c_u8_p]
    lib.d1_stream_query_batch_flags.restype = ctypes.c_int

    lib.d1_stream_capped_degree.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.d1_stream_capped_degree.restype = ctypes.c_int32

    lib.d1_stream_counts.argtypes = [ctypes.c_void_p, c_u64_p]
    lib.d1_stream_counts.restype = None

    lib.d1_stream_free.argtypes = [ctypes.c_void_p]
    lib.d1_stream_free.restype = None

    _LIB = lib
    return lib


def _ptr64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int64):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptru64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint64):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _ptru8(arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_uint8):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def native_compute_train_gaps_ns(
    num_nodes: int, src: np.ndarray, dst: np.ndarray, t_ns: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    lib = load_native()
    s = np.ascontiguousarray(src, dtype=np.int64)
    d = np.ascontiguousarray(dst, dtype=np.int64)
    t = np.ascontiguousarray(t_ns, dtype=np.int64)
    n_ev = int(s.size)
    out = np.empty(2 * n_ev, dtype=np.int64)
    diag = np.zeros(8, dtype=np.int64)
    w = lib.compute_train_gaps_exact_ns(
        int(num_nodes), n_ev, _ptr64(s), _ptr64(d), _ptr64(t), _ptr64(out), _ptr64(diag)
    )
    if w < 0:
        raise RuntimeError(f"compute_train_gaps_exact_ns failed with code {w}")
    return out[: int(w)], {
        "n_total_gaps": int(diag[0]),
        "n_zero_gaps": int(diag[1]),
        "n_pos_gaps": int(diag[2]),
        "zero_from_dup_ts_non_selfloop": int(diag[3]),
        "zero_from_selfloop_dual_read": int(diag[4]),
        "selfloop_events": int(diag[5]),
        "selfloop_pos_dual_reads": int(diag[6]),
        "ms_quantized_ts_events": int(diag[7]),
    }


def native_d1_exact(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    batch_size: int = 2048,
    bridge_max_deg: int = 5,
    hub_deg: int = 200,
    return_flags: bool = False,
) -> dict[str, Any]:
    lib = load_native()
    s = np.ascontiguousarray(src, dtype=np.int64)
    d = np.ascontiguousarray(dst, dtype=np.int64)
    n_ev = int(s.size)
    br_batch = np.full(int(num_nodes), -1, dtype=np.int32)
    hb_batch = np.full(int(num_nodes), -1, dtype=np.int32)
    final_deg = np.zeros(int(num_nodes), dtype=np.int32)
    flags = np.empty(n_ev, dtype=np.uint8) if return_flags else None
    summary = np.zeros(10, dtype=np.uint64)
    rc = lib.d1_exact_first_appear_c(
        int(num_nodes), n_ev, int(batch_size), int(bridge_max_deg), int(hub_deg),
        _ptr64(s), _ptr64(d), _ptr32(br_batch), _ptr32(hb_batch), _ptr32(final_deg),
        _ptru8(flags), _ptru64(summary),
    )
    if rc != 0:
        raise RuntimeError(f"d1_exact_first_appear_c failed with rc={rc}")
    return {
        "bridge_loss_batch": br_batch,
        "hub_cross_batch": hb_batch,
        "final_deg": final_deg,
        "flags": flags,
        "unique_undirected_pairs": int(summary[0]),
        "n_bridge_crossed_nodes": int(summary[1]),
        "n_hub_crossed_nodes": int(summary[2]),
        "cnt_src_hub": int(summary[3]),
        "cnt_dst_hub": int(summary[4]),
        "cnt_src_br_ok": int(summary[5]),
        "cnt_dst_br_ok": int(summary[6]),
        "flags_ordered_hash": f"{int(summary[7]):016x}",
    }


def native_d1_capped(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    batch_size: int = 2048,
    bridge_max_deg: int = 5,
    hub_deg: int = 200,
    return_flags: bool = False,
) -> dict[str, Any]:
    lib = load_native()
    s = np.ascontiguousarray(src, dtype=np.int64)
    d = np.ascontiguousarray(dst, dtype=np.int64)
    n_ev = int(s.size)
    br_batch = np.full(int(num_nodes), -1, dtype=np.int32)
    hb_batch = np.full(int(num_nodes), -1, dtype=np.int32)
    flags = np.empty(n_ev, dtype=np.uint8) if return_flags else None
    summary = np.zeros(10, dtype=np.uint64)
    rc = lib.d1_capped_stream_c(
        int(num_nodes), n_ev, int(batch_size), int(bridge_max_deg), int(hub_deg),
        _ptr64(s), _ptr64(d), _ptr32(br_batch), _ptr32(hb_batch),
        _ptru8(flags), _ptru64(summary),
    )
    if rc != 0:
        raise RuntimeError(f"d1_capped_stream_c failed with rc={rc}")
    return {
        "bridge_loss_batch": br_batch,
        "hub_cross_batch": hb_batch,
        "flags": flags,
        "peak_active_lists": int(summary[0]),
        "n_bridge_crossed_nodes": int(summary[1]),
        "n_hub_crossed_nodes": int(summary[2]),
        "cnt_src_hub": int(summary[3]),
        "cnt_dst_hub": int(summary[4]),
        "cnt_src_br_ok": int(summary[5]),
        "cnt_dst_br_ok": int(summary[6]),
        "flags_ordered_hash": f"{int(summary[7]):016x}",
        "peak_nbr_alloc_bytes": int(summary[8]),
        "end_active_lists": int(summary[9]),
    }


class NativeCappedCausalDegreeTracker:
    """Bit-identical C-backed streaming D1_capped tracker for large splits (e.g., 45M-edge CADETS_E5)."""

    def __init__(self, num_nodes: int, bridge_max_deg: int = 5, hub_deg: int = 200) -> None:
        self._lib = load_native()
        self.num_nodes = int(num_nodes)
        self.bridge_max_deg = int(bridge_max_deg)
        self.hub_deg = int(hub_deg)
        self.cap = max(self.bridge_max_deg, self.hub_deg) + 1
        self._handle = self._lib.d1_stream_create(self.num_nodes, self.bridge_max_deg, self.hub_deg)
        if not self._handle:
            raise MemoryError(f"d1_stream_create failed for num_nodes={self.num_nodes}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.d1_stream_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def update_batch(self, src: np.ndarray, dst: np.ndarray, t_ns: np.ndarray | None = None) -> int:
        s = np.ascontiguousarray(src, dtype=np.int64)
        d = np.ascontiguousarray(dst, dtype=np.int64)
        rc = int(self._lib.d1_stream_update_batch(self._handle, int(s.size), _ptr64(s), _ptr64(d)))
        if rc < 0:
            raise RuntimeError(f"d1_stream_update_batch failed with rc={rc}")
        return rc

    def query_batch_flags(self, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        s = np.ascontiguousarray(src, dtype=np.int64)
        d = np.ascontiguousarray(dst, dtype=np.int64)
        flags = np.empty(int(s.size), dtype=np.uint8)
        rc = int(self._lib.d1_stream_query_batch_flags(self._handle, int(s.size), _ptr64(s), _ptr64(d), _ptru8(flags)))
        if rc != 0:
            raise RuntimeError(f"d1_stream_query_batch_flags failed with rc={rc}")
        return flags

    def capped_degree(self, node: int) -> int:
        return int(self._lib.d1_stream_capped_degree(self._handle, int(node)))

    def is_deg_hub(self, node: int) -> bool:
        return self.capped_degree(node) > self.hub_deg

    def is_bridge_deg_ok(self, node: int) -> bool:
        return self.capped_degree(node) <= self.bridge_max_deg

    def is_saturated(self, node: int) -> bool:
        return self.capped_degree(node) >= self.cap

    def _counts(self) -> np.ndarray:
        out = np.zeros(4, dtype=np.uint64)
        self._lib.d1_stream_counts(self._handle, _ptru64(out))
        return out

    def active_set_count(self) -> int:
        return int(self._counts()[0])

    def saturated_count(self) -> int:
        return int(self._counts()[1])

    def peak_active_set_count(self) -> int:
        return int(self._counts()[2])

    def peak_alloc_bytes(self) -> int:
        return int(self._counts()[3])
