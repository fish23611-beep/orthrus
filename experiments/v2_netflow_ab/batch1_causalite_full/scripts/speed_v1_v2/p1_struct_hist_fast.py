"""Python wrapper for `p1_win_pair_fast.c` and `p1_struct_hist_fast.cpp` + fast PyArrow RG Parquet streamer."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Iterator

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_efficiency/speed_v1_cache")
WIN_C_PATH = CODE_DIR / "p1_win_pair_fast.c"
SHE_CPP_PATH = CODE_DIR / "p1_struct_hist_fast.cpp"

TICK_NS = 900 * 1_000_000_000

EVENT_HIST_DTYPE = np.dtype([
    ("src_subj_last_in_dir", np.int32),
    ("src_obj_writer_role", np.int32),
    ("src_obj_writer_in_dir", np.int32),
    ("dst_subj_last_in_dir", np.int32),
    ("dst_obj_writer_role", np.int32),
    ("src_to_dst_dir_c", np.uint16),
    ("src_dt_in_log16", np.uint16),
    ("src_n_in_log16", np.uint16),
    ("src_n_out_log16", np.uint16),
    ("src_obj_age_log16", np.uint16),
    ("dst_obj_age_log16", np.uint16),
    ("dst_obj_consumers", np.uint16),
    ("flags", np.uint16),
    ("src_subj_last_in_rel", np.int8),
    ("src_subj_last_in_ptype", np.int8),
    ("dst_subj_last_in_rel", np.int8),
    ("dst_subj_last_in_ptype", np.int8),
    ("src_obj_writer_in_rel", np.int8),
    ("src_obj_writer_in_ptype", np.int8),
    ("src_obj_write_dir_class", np.int8),
    ("dst_obj_write_dir_class", np.int8),
    ("y_head2_trans", np.int8),
    ("y_head3_dir_class", np.int8),
    ("y_head4_consume_rel", np.int8),
    ("src_n_dirs_read_q16", np.uint8),
], align=False)
assert EVENT_HIST_DTYPE.itemsize == 48

_WIN_LIB: ctypes.CDLL | None = None
_SHE_LIB: ctypes.CDLL | None = None


def get_win_pair_fast_lib() -> ctypes.CDLL:
    global _WIN_LIB
    if _WIN_LIB is not None:
        return _WIN_LIB
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(WIN_C_PATH.read_bytes() + b"|march=native").hexdigest()[:12]
    so_path = CACHE_DIR / f"libp1_win_pair_fast_{h}.so"
    if not so_path.exists():
        tmp = CACHE_DIR / f"libp1_win_pair_fast_{h}.{os.getpid()}.so"
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(WIN_C_PATH), "-lm", "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.alloc_states.argtypes = [ctypes.c_int64]
    lib.alloc_states.restype = ctypes.c_void_p
    lib.free_states.argtypes = [ctypes.c_void_p]
    lib.free_states.restype = None
    lib.scan_split_win_pairs.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.scan_split_win_pairs.restype = None
    lib.warmup_split_states_only.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.warmup_split_states_only.restype = None
    lib.save_states_sparse.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p]
    lib.save_states_sparse.restype = ctypes.c_int64
    lib.load_states_sparse.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p]
    lib.load_states_sparse.restype = ctypes.c_int64
    _WIN_LIB = lib
    return lib


def get_she_fast_lib() -> ctypes.CDLL:
    global _SHE_LIB
    if _SHE_LIB is not None:
        return _SHE_LIB
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(SHE_CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = CACHE_DIR / f"libp1_struct_hist_fast_{h}.so"
    if not so_path.exists():
        tmp = CACHE_DIR / f"libp1_struct_hist_fast_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(SHE_CPP_PATH), "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.she_create.argtypes = [
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
    ]
    lib.she_create.restype = ctypes.c_void_p
    lib.she_destroy.argtypes = [ctypes.c_void_p]
    lib.she_destroy.restype = None
    lib.she_begin_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
    ]
    lib.she_begin_stream.restype = None
    lib.she_feed_stream_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.she_feed_stream_chunk.restype = ctypes.c_int64
    lib.she_end_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.she_end_stream.restype = ctypes.c_int64
    lib.she_copy_stream_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.she_copy_stream_chunk.restype = None
    lib.she_get_f3_size.argtypes = [ctypes.c_void_p]
    lib.she_get_f3_size.restype = ctypes.c_int64
    lib.she_copy_f3.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.she_copy_f3.restype = None
    lib.she_get_active_size.argtypes = [ctypes.c_void_p]
    lib.she_get_active_size.restype = ctypes.c_int64
    lib.she_copy_active.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.she_copy_active.restype = None
    lib.she_save_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.she_save_state.restype = ctypes.c_int64
    lib.she_load_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.she_load_state.restype = ctypes.c_int64
    _SHE_LIB = lib
    return lib


# Exact operation string -> rel id mapping matching REL10_ORDER + EVENT_FORK -> 9
REL_OP_MAP: dict[str, int] = {
    "EVENT_CONNECT": 0,
    "EVENT_EXECUTE": 1,
    "EVENT_OPEN": 2,
    "EVENT_READ": 3,
    "EVENT_RECVFROM": 4,
    "EVENT_RECVMSG": 5,
    "EVENT_SENDMSG": 6,
    "EVENT_SENDTO": 7,
    "EVENT_WRITE": 8,
    "EVENT_CLONE": 9,
    "EVENT_FORK": 9,
}


def iter_parquet_raw_chunks(
    pdir: Path,
    ev_files: list[str],
    day_bounds: list[dict[str, Any]],
    *,
    use_native_id: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fast zero-spill PyArrow row-group streaming reader for raw DARPA TC event_table Parquet.

    Prunes files & row groups via Parquet footer min/max statistics, filters strictly by
    `(src != dst) & (operation in R10M_OPS) & (start_ns < timestamp_rec < end_ns)`,
    and guarantees non-decreasing `t_ns` within and across chunks (sorting individual row
    groups only if out-of-order; equal-`t_ns` tie order by `raw_id` is finalized in C++).
    """
    import pyarrow as pa
    import pyarrow.compute as pac
    import pyarrow.parquet as pq

    bounds_sorted = sorted(day_bounds, key=lambda d: int(d["start_ns"]))
    if not bounds_sorted:
        return
    op_keys = pa.array(list(REL_OP_MAP.keys()), type=pa.string())
    op_vals = np.array(list(REL_OP_MAP.values()), dtype=np.int8)

    # Pre-scan file/row-group min/max metadata (instant, zero row reads!)
    rg_plan: list[tuple[int, Path, int, int, int, int]] = []  # (fidx, fpath, rg_idx, rmin, rmax, row_offset)
    for fidx, fn in enumerate(ev_files):
        fp = pdir / "event_table" / fn
        pf = pq.ParquetFile(fp)
        md = pf.metadata
        ts_col = md.schema.names.index("timestamp_rec")
        row_off = 0
        for rg in range(md.num_row_groups):
            rg_md = md.row_group(rg)
            st = rg_md.column(ts_col).statistics
            rmin, rmax = int(st.min), int(st.max)
            nrows = int(rg_md.num_rows)
            if any(rmin < int(b["end_ns"]) and rmax > int(b["start_ns"]) for b in bounds_sorted):
                rg_plan.append((fidx, fp, rg, rmin, rmax, row_off))
            row_off += nrows

    # Verify global non-overlapping row-group plan (sort by rmin just in case)
    rg_plan.sort(key=lambda x: (x[3], x[0], x[2]))
    for i in range(1, len(rg_plan)):
        if rg_plan[i][3] < rg_plan[i - 1][4]:
            raise RuntimeError(
                f"Overlapping row groups detected ({rg_plan[i-1][1].name} rg {rg_plan[i-1][2]} max={rg_plan[i-1][4]} "
                f"> {rg_plan[i][1].name} rg {rg_plan[i][2]} min={rg_plan[i][3]}): fallback to day sort required!"
            )

    cols = ["timestamp_rec", "_id", "src_index_id", "dst_index_id", "operation"] if use_native_id else [
        "timestamp_rec", "src_index_id", "dst_index_id", "operation"
    ]
    from concurrent.futures import ThreadPoolExecutor

    def _load_one_rg(item: tuple[int, Path, int, int, int, int]):
        fidx, fp, rg, rmin, rmax, row_off = item
        pf_local = pq.ParquetFile(fp, memory_map=True)
        tbl = pf_local.read_row_group(rg, columns=cols, use_threads=True)
        if tbl.num_rows == 0:
            return None

        t_col = tbl.column("timestamp_rec")
        m_day = None
        all_in_day = False
        for b in bounds_sorted:
            bs, be = int(b["start_ns"]), int(b["end_ns"])
            if rmax <= bs or rmin >= be:
                continue
            if rmin > bs and rmax < be:
                m_day = None
                all_in_day = True
                break
            c_b = pac.and_(pac.greater(t_col, bs), pac.less(t_col, be))
            m_day = c_b if m_day is None else pac.or_(m_day, c_b)

        op_col = tbl.column("operation")
        op_idx_all = pac.index_in(op_col, value_set=op_keys)
        m_op = pac.is_valid(op_idx_all)
        m_nself = pac.not_equal(tbl.column("src_index_id"), tbl.column("dst_index_id"))
        mask = pac.and_(m_op, m_nself)
        if (not all_in_day) and (m_day is not None):
            mask = pac.and_(mask, m_day)

        tbl_f = tbl.filter(mask)
        if tbl_f.num_rows == 0:
            return None

        c_t = np.ascontiguousarray(tbl_f.column("timestamp_rec").to_numpy(zero_copy_only=False), dtype=np.int64)
        if use_native_id:
            c_r = np.ascontiguousarray(tbl_f.column("_id").to_numpy(zero_copy_only=False), dtype=np.int64)
        else:
            m_np = mask.to_numpy(zero_copy_only=False)
            local_rows = np.flatnonzero(m_np).astype(np.int64) + int(row_off)
            c_r = np.ascontiguousarray((np.int64(fidx) << np.int64(40)) | local_rows, dtype=np.int64)

        c_s = np.ascontiguousarray(pac.cast(tbl_f.column("src_index_id"), pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int32)
        c_d = np.ascontiguousarray(pac.cast(tbl_f.column("dst_index_id"), pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int32)
        op_f = op_idx_all.filter(mask).to_numpy(zero_copy_only=False)
        c_rel = np.ascontiguousarray(op_vals[op_f], dtype=np.int8)

        if c_t.size > 1 and np.any(c_t[1:] < c_t[:-1]):
            ord_t = np.lexsort((c_r, c_t))
            c_t = np.ascontiguousarray(c_t[ord_t], dtype=np.int64)
            c_r = np.ascontiguousarray(c_r[ord_t], dtype=np.int64)
            c_s = np.ascontiguousarray(c_s[ord_t], dtype=np.int32)
            c_d = np.ascontiguousarray(c_d[ord_t], dtype=np.int32)
            c_rel = np.ascontiguousarray(c_rel[ord_t], dtype=np.int8)

        return c_t, c_r, c_s, c_d, c_rel

    # Prefetch up to 2 row groups ahead in background threads (strictly yielded in order!)
    if len(rg_plan) <= 1:
        for item in rg_plan:
            res = _load_one_rg(item)
            if res is not None:
                yield res
        return

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending_futs = [pool.submit(_load_one_rg, rg_plan[0])]
        if len(rg_plan) > 1:
            pending_futs.append(pool.submit(_load_one_rg, rg_plan[1]))
        next_idx = 2
        while pending_futs:
            fut = pending_futs.pop(0)
            if next_idx < len(rg_plan):
                pending_futs.append(pool.submit(_load_one_rg, rg_plan[next_idx]))
                next_idx += 1
            res = fut.result()
            if res is not None:
                yield res
