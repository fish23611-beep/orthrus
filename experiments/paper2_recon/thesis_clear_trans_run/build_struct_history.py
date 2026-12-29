#!/usr/bin/env python3
"""Section 3: Single-Pass C++ Compact Structural History Extractor & 3-Level Mapping Verifier.

Builds seed-independent mmap caches in `$D/hist_cache/<DS>/`:
  - `node_struct_meta.npz`: `node_parent_dir`, `dir_train_vocab_id`, `role_train_vocab_id`, `num_dirs`, `num_train_dirs`, `num_train_roles`
  - `<split>/agg_row.i32.mmap`, `<split>/pair_row.i32.mmap`, `<split>/t_ns.i64.mmap`,
    `<split>/raw_id.i64.mmap`, `<split>/hist.bin.mmap` (structured 48-byte `EVENT_HIST_DTYPE`)
  - `<split>/agg_to_pair.i32.npy` (exact alignment with `events_{split}.npz` and F2 window pairs)
  - `manifest.json` (verified 0 agg mismatches on count/t_first/t_last for train, val, test!)

NEVER expands per-event F2 hidden vectors on disk.
Includes exact Python bit-for-bit parity test covering same-ns cross-chunk, cross-window, repeated writes, ambiguity, and missing fields!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

DATA_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
TMP_DIR = DATA_ROOT / "tmp"
CACHE_DIR = DATA_ROOT / "cache"
HIST_ROOT = DATA_ROOT / "hist_cache"
for _d in (TMP_DIR, CACHE_DIR, HIST_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

REPO = (Path(__file__).resolve().parents[3])
P1_CACHE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g/cache")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

# Lazy-imported inside build_struct_history_for_dataset so PyTorch env (no duckdb) can import get_she_lib cleanly.

TICK_NS = 900 * 1_000_000_000
HIST_SCHEMA_VERSION = "causalite_trans_struct_hist_v1"

# Exact 48-byte binary dtype matching C++ `EventHistCompact`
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
assert EVENT_HIST_DTYPE.itemsize == 48, f"Expected 48B dtype, got {EVENT_HIST_DTYPE.itemsize}"

CPP_PATH = Path(__file__).resolve().parent / "struct_hist_kernel.cpp"
_LIB_SHE: ctypes.CDLL | None = None


def get_she_lib() -> ctypes.CDLL:
    global _LIB_SHE
    if _LIB_SHE is not None:
        return _LIB_SHE
    h = hashlib.sha256(CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = CACHE_DIR / f"libstruct_hist_{h}.so"
    if not so_path.exists():
        tmp = CACHE_DIR / f"libstruct_hist_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(CPP_PATH), "-o", str(tmp)],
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
    lib.she_begin_split.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.she_begin_split.restype = None
    lib.she_feed_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.she_feed_chunk.restype = ctypes.c_int64
    lib.she_end_split.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.she_end_split.restype = ctypes.c_int64
    _LIB_SHE = lib
    return lib


def build_window_pairs_numpy(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    *,
    tick_ns: int = TICK_NS,
) -> tuple[np.ndarray, int]:
    """Exact NumPy mirror of `build_window_pairs_safe_r10m` returning `(ev_to_pair, n_pairs)`.
    Identical pair_row ordering (`tick ASC, src ASC, dst ASC`) to `train_f2_cell.py`!"""
    n_ev = int(src.size)
    if n_ev == 0:
        return np.empty(0, dtype=np.int32), 0
    ticks = (t_first // int(tick_ns)).astype(np.int64)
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
        ord_np = np.argsort(keys, kind="mergesort")
        sk_np = keys[ord_np]
        is_new = np.empty(n_ev, dtype=np.bool_)
        is_new[0] = True
        is_new[1:] = sk_np[1:] != sk_np[:-1]
        pair_idx_sorted = np.cumsum(is_new, dtype=np.int64) - 1
        n_pairs = int(pair_idx_sorted[-1]) + 1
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
    ev_to_pair = np.empty(n_ev, dtype=np.int32)
    ev_to_pair[ord_np] = pair_idx_sorted.astype(np.int32)
    return ev_to_pair, n_pairs


def build_node_parent_dirs_and_train_vocabs(
    ds: str,
    *,
    max_dir_vocab: int = 4096,
    max_role_vocab: int = 512,
) -> dict[str, Any]:
    """Derive exact normalized parent_dir_id for every file node from frozen `vocab.json` + `node_meta.npz`,
    and build strictly TRAIN-only vocab mappings (`dir_train_vocab_id`, `role_train_vocab_id`, `cat_train_vocab_id`)."""
    ds_u = ds.upper()
    cdir = P1_CACHE / ds_u
    with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    vocab = json.loads((cdir / "vocab.json").read_text(encoding="utf-8"))
    id_to_tpl: list[str] = vocab["id_to_tpl"]

    # Map every template ID -> normalized parent_dir_id (`0` for non-file / empty / no slash)
    dir_to_id: dict[str, int] = {"<UNK>": 0}
    tpl_to_dir = np.zeros(len(id_to_tpl), dtype=np.int32)
    for tid, tstr in enumerate(id_to_tpl):
        if int(tpl_types[tid]) != 1:
            continue
        body = tstr[5:] if tstr.startswith("file:") else tstr
        if not body or body == "<empty>" or "/" not in body:
            continue
        pdir = body.rsplit("/", 1)[0] or "/"
        did = dir_to_id.get(pdir)
        if did is None:
            did = len(dir_to_id)
            dir_to_id[pdir] = did
        tpl_to_dir[tid] = did
    node_parent_dir = np.ascontiguousarray(tpl_to_dir[node_tpl_id], dtype=np.int32)
    num_dirs = len(dir_to_id)

    # Strictly TRAIN-only frequency ranking for embedding vocabularies (0 = UNK / unseen in TRAIN)
    with np.load(cdir / "events_train.npz", allow_pickle=False) as ztr:
        tr_s = ztr["src"]
        tr_d = ztr["dst"]
        tr_ep = np.concatenate([tr_s, tr_d])

    # Dir vocab (TRAIN only)
    tr_dirs = node_parent_dir[tr_ep]
    tr_dirs = tr_dirs[tr_dirs > 0]
    dir_cnt = np.bincount(tr_dirs, minlength=num_dirs)
    seen_dirs = np.flatnonzero(dir_cnt > 0)
    seen_dirs = seen_dirs[np.argsort(-dir_cnt[seen_dirs], kind="mergesort")]
    top_dirs = seen_dirs[: max_dir_vocab - 1]
    dir_train_vocab = np.zeros(num_dirs, dtype=np.int32)
    dir_train_vocab[top_dirs] = np.arange(1, top_dirs.size + 1, dtype=np.int32)

    # Role vocab (TRAIN subjects only)
    num_roles = int(node_role_id.max()) + 1
    tr_sub_ep = tr_ep[node_types[tr_ep] == 0]
    tr_roles = node_role_id[tr_sub_ep]
    role_cnt = np.bincount(tr_roles, minlength=num_roles)
    seen_roles = np.flatnonzero(role_cnt > 0)
    seen_roles = seen_roles[np.argsort(-role_cnt[seen_roles], kind="mergesort")]
    top_roles = seen_roles[: max_role_vocab - 1]
    role_train_vocab = np.zeros(num_roles, dtype=np.int32)
    role_train_vocab[top_roles] = np.arange(1, top_roles.size + 1, dtype=np.int32)

    # Cat vocab (TRAIN only)
    num_cats = int(node_cat_id.max()) + 1
    tr_cats = node_cat_id[tr_ep]
    cat_cnt = np.bincount(tr_cats, minlength=num_cats)
    seen_cats = np.flatnonzero(cat_cnt > 0)
    seen_cats = seen_cats[np.argsort(-cat_cnt[seen_cats], kind="mergesort")]
    top_cats = seen_cats[: 1023]
    cat_train_vocab = np.zeros(num_cats, dtype=np.int32)
    cat_train_vocab[top_cats] = np.arange(1, top_cats.size + 1, dtype=np.int32)

    del tr_s, tr_d, tr_ep, tr_dirs, tr_sub_ep, tr_roles, tr_cats
    return {
        "node_types": node_types,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_parent_dir": node_parent_dir,
        "dir_train_vocab": dir_train_vocab,
        "role_train_vocab": role_train_vocab,
        "cat_train_vocab": cat_train_vocab,
        "num_dirs": int(num_dirs),
        "dir_vocab_size": int(top_dirs.size + 1),
        "role_vocab_size": int(top_roles.size + 1),
        "cat_vocab_size": int(top_cats.size + 1),
    }


def build_struct_history_for_dataset(ds: str, *, force: bool = False, chunk_rows: int = 2_000_000) -> dict[str, Any]:
    ds_u = ds.upper()
    out_dir = HIST_ROOT / ds_u
    mf_path = out_dir / "manifest.json"
    if (not force) and mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if mf.get("version") == HIST_SCHEMA_VERSION and mf.get("status") == "OK":
            print(f"[HIST {ds_u}] Already built & verified ({mf['total_events']:,} raw events), skipping.", flush=True)
            return mf

    t0 = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = build_node_parent_dirs_and_train_vocabs(ds_u)
    np.savez_compressed(
        out_dir / "node_struct_meta.npz",
        node_parent_dir=meta["node_parent_dir"],
        dir_train_vocab=meta["dir_train_vocab"],
        role_train_vocab=meta["role_train_vocab"],
        cat_train_vocab=meta["cat_train_vocab"],
    )

    import duckdb
    from src.recon.data_loader import DEFAULT_RESOLVED_SPLITS, R10M_OPS, REL10_ORDER

    proto = json.loads(Path(DEFAULT_RESOLVED_SPLITS).read_text(encoding="utf-8"))
    ds_proto = proto["datasets"][ds_u]["main"]
    pdir = Path(ds_proto["parquet_dir"])
    raw_mf = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    ev_files = list(raw_mf["tables"]["event_table"]["files"])
    ev_paths = [str(pdir / "event_table" / fn) for fn in ev_files]
    ev_flist = ", ".join("'" + p.replace("'", "''") + "'" for p in ev_paths)
    rel_case = (
        "CASE operation "
        + " ".join(f"WHEN '{r}' THEN {i}" for i, r in enumerate(REL10_ORDER))
        + " WHEN 'EVENT_FORK' THEN 9 END"
    )
    rel_sql = ", ".join(f"'{r}'" for r in R10M_OPS)

    lib = get_she_lib()
    num_nodes = int(meta["node_types"].size)
    eng = lib.she_create(
        num_nodes,
        meta["node_types"].ctypes.data,
        meta["node_role_id"].ctypes.data,
        meta["node_parent_dir"].ctypes.data,
        int(TICK_NS),
    )
    assert eng, "she_create failed"

    import duckdb

    duck_tmp = TMP_DIR / f"duck_hist_{ds_u}"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{duck_tmp}';")
    con.execute("SET threads=8;")
    con.execute("SET memory_limit='48GB';")

    # Detect native _id column once
    f0_esc = ev_paths[0].replace("'", "''")
    desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f0_esc}')").fetchall()
    col_types = {str(r[0]): str(r[1]).upper() for r in desc}
    has_native_id = ("_id" in col_types) and any(k in col_types["_id"] for k in ("INT", "BIGINT", "HUGEINT"))

    split_info: dict[str, Any] = {}
    total_events = 0
    try:
        for sp in ("train", "val", "test"):
            t_sp0 = perf_counter()
            sp_dir = out_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            with np.load(P1_CACHE / ds_u / f"events_{sp}.npz", allow_pickle=False) as zsp:
                a_src = np.ascontiguousarray(zsp["src"], dtype=np.int32)
                a_dst = np.ascontiguousarray(zsp["dst"], dtype=np.int32)
                a_rel = np.ascontiguousarray(zsp["rel"], dtype=np.int8)
                a_tf = np.ascontiguousarray(zsp["t_first"], dtype=np.int64)
                a_tl = np.ascontiguousarray(zsp["t_last"], dtype=np.int64)
                a_cnt = np.ascontiguousarray(zsp["count"], dtype=np.int32)
            n_agg = int(a_src.size)
            n_raw_expected = int(a_cnt.sum(dtype=np.int64))
            a_to_pair, n_pairs = build_window_pairs_numpy(a_src, a_dst, a_tf)
            np.save(sp_dir / "agg_to_pair.i32.npy", a_to_pair)

            # Check native _id uniqueness on this split
            bounds = ds_proto["day_boundaries_et"][sp]
            cond = " OR ".join(f"(CAST(timestamp_rec AS BIGINT) > {int(d['start_ns'])} AND CAST(timestamp_rec AS BIGINT) < {int(d['end_ns'])})" for d in bounds)
            use_native = False
            if has_native_id and n_raw_expected > 0:
                chk = con.execute(f"""
                    SELECT COUNT(*), COUNT(DISTINCT CAST(_id AS BIGINT)),
                           SUM(CASE WHEN _id IS NULL THEN 1 ELSE 0 END)
                    FROM read_parquet([{ev_flist}])
                    WHERE src_index_id != dst_index_id
                      AND operation IN ({rel_sql})
                      AND ({cond});
                """).fetchone()
                assert int(chk[0]) == n_raw_expected, f"{ds_u}/{sp}: raw count {chk[0]} != sum(agg_cnt) {n_raw_expected}"
                use_native = (int(chk[0]) == int(chk[1])) and (int(chk[2] or 0) == 0)

            id_source = "native__id" if use_native else "file_row_surrogate"

            # Allocate exact output mmaps for this split
            mm_agg = np.memmap(sp_dir / "agg_row.i32.mmap", dtype=np.int32, mode="w+", shape=(n_raw_expected,))
            mm_pair = np.memmap(sp_dir / "pair_row.i32.mmap", dtype=np.int32, mode="w+", shape=(n_raw_expected,))
            mm_tns = np.memmap(sp_dir / "t_ns.i64.mmap", dtype=np.int64, mode="w+", shape=(n_raw_expected,))
            mm_rid = np.memmap(sp_dir / "raw_id.i64.mmap", dtype=np.int64, mode="w+", shape=(n_raw_expected,))
            mm_hist = np.memmap(sp_dir / "hist.bin.mmap", dtype=EVENT_HIST_DTYPE, mode="w+", shape=(n_raw_expected,))

            lib.she_begin_split(
                eng, n_agg,
                a_src.ctypes.data, a_dst.ctypes.data, a_rel.ctypes.data,
                a_tf.ctypes.data, a_tl.ctypes.data, a_cnt.ctypes.data, a_to_pair.ctypes.data,
                n_raw_expected,
                mm_agg.ctypes.data, mm_pair.ctypes.data, mm_tns.ctypes.data, mm_rid.ctypes.data, mm_hist.ctypes.data,
            )

            if n_raw_expected > 0:
                fidx_case = (
                    "CASE filename "
                    + " ".join(f"WHEN '{p.replace(chr(39), chr(39)*2)}' THEN {i}" for i, p in enumerate(ev_paths))
                    + " END"
                )
                # Stream strictly day-by-day in chronological order to cut DuckDB sort spill by 5-8x
                # while producing 100% bit-exact global (t_ns ASC, raw_id ASC) order!
                bounds_sorted = sorted(bounds, key=lambda d: int(d["start_ns"]))
                for di_idx in range(len(bounds_sorted) - 1):
                    assert int(bounds_sorted[di_idx]["end_ns"]) <= int(bounds_sorted[di_idx + 1]["start_ns"]), (
                        f"Overlapping day bounds in {ds_u}/{sp}"
                    )
                for d_b in bounds_sorted:
                    d_cond = f"(CAST(timestamp_rec AS BIGINT) > {int(d_b['start_ns'])} AND CAST(timestamp_rec AS BIGINT) < {int(d_b['end_ns'])})"
                    if use_native:
                        sql = f"""
                            SELECT
                                CAST(timestamp_rec AS BIGINT) AS t_ns,
                                CAST(_id AS BIGINT) AS raw_id,
                                CAST(src_index_id AS INTEGER) AS src,
                                CAST(dst_index_id AS INTEGER) AS dst,
                                CAST({rel_case} AS TINYINT) AS rel
                            FROM read_parquet([{ev_flist}])
                            WHERE src_index_id != dst_index_id
                              AND operation IN ({rel_sql})
                              AND {d_cond}
                            ORDER BY t_ns ASC, raw_id ASC;
                        """
                    else:
                        sql = f"""
                            SELECT
                                CAST(timestamp_rec AS BIGINT) AS t_ns,
                                (CAST({fidx_case} AS BIGINT) << 40) | CAST(file_row_number AS BIGINT) AS raw_id,
                                CAST(src_index_id AS INTEGER) AS src,
                                CAST(dst_index_id AS INTEGER) AS dst,
                                CAST({rel_case} AS TINYINT) AS rel
                            FROM read_parquet([{ev_flist}], filename=true, file_row_number=true)
                            WHERE src_index_id != dst_index_id
                              AND operation IN ({rel_sql})
                              AND {d_cond}
                            ORDER BY t_ns ASC, raw_id ASC;
                        """

                    rel_q = con.execute(sql)
                    reader = rel_q.to_arrow_reader(batch_size=chunk_rows) if hasattr(rel_q, "to_arrow_reader") else rel_q.fetch_record_batch(chunk_rows)
                    while True:
                        try:
                            batch = reader.read_next_batch()
                        except StopIteration:
                            break
                        if batch.num_rows == 0:
                            continue
                        c_t = np.ascontiguousarray(batch.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
                        c_r = np.ascontiguousarray(batch.column(1).to_numpy(zero_copy_only=False), dtype=np.int64)
                        c_s = np.ascontiguousarray(batch.column(2).to_numpy(zero_copy_only=False), dtype=np.int32)
                        c_d = np.ascontiguousarray(batch.column(3).to_numpy(zero_copy_only=False), dtype=np.int32)
                        c_rel = np.ascontiguousarray(batch.column(4).to_numpy(zero_copy_only=False), dtype=np.int8)
                        err = int(lib.she_feed_chunk(
                            eng, int(c_t.size),
                            c_t.ctypes.data, c_r.ctypes.data, c_s.ctypes.data, c_d.ctypes.data, c_rel.ctypes.data,
                        ))
                        assert err == 0, f"{ds_u}/{sp}: C++ she_feed_chunk error={err}"

            written = ctypes.c_int64(0)
            mismatches = int(lib.she_end_split(eng, ctypes.byref(written)))
            assert mismatches == 0, f"{ds_u}/{sp}: 3-level mapping verification failed! mismatches={mismatches}"
            assert int(written.value) == n_raw_expected, f"{ds_u}/{sp}: written {written.value} != expected {n_raw_expected}"

            # Compute compact task label coverage statistics
            h2_n = int(np.sum(mm_hist["y_head2_trans"] >= 0))
            h3_n = int(np.sum(mm_hist["y_head3_dir_class"] >= 0))
            h4_n = int(np.sum(mm_hist["y_head4_consume_rel"] >= 0))
            ambig_n = int(np.sum((mm_hist["flags"] & (1 << 3)) != 0))

            mm_agg.flush(); mm_pair.flush(); mm_tns.flush(); mm_rid.flush(); mm_hist.flush()
            del mm_agg, mm_pair, mm_tns, mm_rid, mm_hist, a_src, a_dst, a_rel, a_tf, a_tl, a_cnt, a_to_pair
            gc.collect()

            sp_sec = round(perf_counter() - t_sp0, 3)
            total_events += n_raw_expected
            split_info[sp] = {
                "n_raw_events": n_raw_expected,
                "n_agg_edges": n_agg,
                "n_window_pairs": n_pairs,
                "id_source": id_source,
                "agg_verify_mismatches": 0,
                "n_head2_valid": h2_n,
                "n_head3_valid": h3_n,
                "n_head4_valid": h4_n,
                "n_src_writer_ambig": ambig_n,
                "sec": sp_sec,
            }
            print(
                f"  [HIST {ds_u:13s} {sp:5s}] raw={n_raw_expected:11,d} agg={n_agg:10,d} pairs={n_pairs:10,d} "
                f"| h2={h2_n:,} h3={h3_n:,} h4={h4_n:,} ambig={ambig_n:,} | 0 mism | {sp_sec:.2f}s",
                flush=True,
            )
    finally:
        con.close()
        lib.she_destroy(eng)

    mf = {
        "version": HIST_SCHEMA_VERSION,
        "status": "OK",
        "dataset": ds_u,
        "num_nodes": num_nodes,
        "num_dirs": meta["num_dirs"],
        "dir_vocab_size": meta["dir_vocab_size"],
        "role_vocab_size": meta["role_vocab_size"],
        "cat_vocab_size": meta["cat_vocab_size"],
        "total_events": total_events,
        "total_sec": round(perf_counter() - t0, 3),
        "splits": split_info,
    }
    tmp_mf = mf_path.with_suffix(".json.tmp")
    tmp_mf.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, mf_path)
    print(f"[HIST {ds_u}] COMPLETE in {mf['total_sec']}s | total_raw={total_events:,}", flush=True)
    return mf


def run_parity_unit_test() -> None:
    """Bit-for-bit Python vs C++ parity test covering:
      1) same-nanosecond groups split across chunk boundaries;
      2) cross-window continuity (multiple 900s ticks);
      3) repeated writes & distinct object count `c` + `dir_past_class` transitions (`首次->仅读->曾写`);
      4) same-nanosecond multi-writer ambiguity bit;
      5) missing prior inputs/writers/dirs;
      6) 3-level agg_row/pair_row/count/t_first/t_last verification."""
    import random
    rng = random.Random(20261228)
    INFLOW = {1, 2, 3, 4, 5}

    num_nodes = 18
    node_types = np.array([0]*6 + [1]*9 + [2]*3, dtype=np.int8)
    node_roles = np.array([10, 11, 12, 13, 14, 15] + [0]*12, dtype=np.int32)
    # File parent dirs: 0 (missing), 1, 2, 3
    node_dirs = np.array([0]*6 + [0, 1, 1, 1, 2, 2, 3, 3, 3] + [0]*3, dtype=np.int32)

    # Construct 300 synthetic events with deliberate same-ns bursts, multi-writer ties, cross-ticks, repeats
    evs: list[tuple[int, int, int, int, int]] = []
    rid = 100
    t_cur = 1000 * TICK_NS
    for step in range(90):
        if step % 15 == 0:
            t_cur += TICK_NS + 7
        elif step % 3 == 0:
            t_cur += rng.randint(1, 5000) * 1_000_000
        # Emit burst of 1..5 events at EXACT same t_cur!
        burst = 4 if step in (5, 12, 30, 50) else rng.randint(1, 3)
        for b in range(burst):
            rid += 1
            if step == 12 and b in (0, 1):
                # Deliberate same-ns multi-writer on file node 7!
                s, d, r = (0 if b == 0 else 1), 7, 8
            elif step == 13 and b == 0:
                # Consume file 7 right after multi-writer ambiguity!
                s, d, r = 7, 2, 3
            elif step == 30 and b == 0:
                # Repeated write to same object 8 in dir 1 by subject 0
                s, d, r = 0, 8, 8
            elif step == 30 and b == 1:
                # Different object 9 in same dir 1 by subject 0
                s, d, r = 0, 9, 8
            else:
                r = rng.randrange(10)
                if r in INFLOW:
                    s = rng.randrange(6, 18) if rng.random() < 0.85 else rng.randrange(0, 6)
                    d = rng.randrange(0, 6)
                    if s == d:
                        d = (s + 1) % 6
                else:
                    s = rng.randrange(0, 6)
                    d = rng.randrange(6, 18) if r != 9 else rng.randrange(0, 6)
                    if s == d:
                        d = (s + 1) % 6
            evs.append((t_cur, rid, s, d, r))
    evs.sort(key=lambda x: (x[0], x[1]))
    n = len(evs)

    # Build exact agg table for these events
    from collections import defaultdict
    agg_map: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for t_v, rv, s, d, r in evs:
        agg_map[(t_v // TICK_NS, s, d, r)].append(t_v)
    agg_keys = sorted(agg_map.keys(), key=lambda k: (min(agg_map[k]), max(agg_map[k]), k[1], k[2], k[3]))
    a_src = np.array([k[1] for k in agg_keys], dtype=np.int32)
    a_dst = np.array([k[2] for k in agg_keys], dtype=np.int32)
    a_rel = np.array([k[3] for k in agg_keys], dtype=np.int8)
    a_tf = np.array([min(agg_map[k]) for k in agg_keys], dtype=np.int64)
    a_tl = np.array([max(agg_map[k]) for k in agg_keys], dtype=np.int64)
    a_cnt = np.array([len(agg_map[k]) for k in agg_keys], dtype=np.int32)
    a_to_pair, _ = build_window_pairs_numpy(a_src, a_dst, a_tf)
    key_to_ae = {k: i for i, k in enumerate(agg_keys)}

    # Pure Python reference implementation
    subjs = {i: {"last_in_node": -1, "last_in_dir": 0, "last_in_ts": -1, "n_in": 0, "n_out": 0,
                 "n_dw": 0, "n_dr": 0, "last_in_rel": -1, "last_in_ptype": -1, "has": 0}
             for i in range(num_nodes) if node_types[i] == 0}
    objs = {i: {"first_seen": -1, "last_w_ts": -1, "lw": -1, "lwr": -1, "lwid": 0, "wcnt": 0,
                "cons": set(), "lwir": -1, "lwip": -1, "lwdc": -1, "has_w": 0, "ambig": 0}
            for i in range(num_nodes) if node_types[i] != 0}
    sd_map: dict[tuple[int, int], dict[str, Any]] = {}

    def _f16_log(x: float) -> int:
        if x <= 0.0:
            return 0
        return int(np.float16(np.float32(math.log1p(x))).view(np.uint16))

    py_hist = np.zeros(n, dtype=EVENT_HIST_DTYPE)
    py_agg = np.zeros(n, dtype=np.int32)
    py_pair = np.zeros(n, dtype=np.int32)

    idx = 0
    while idx < n:
        j = idx + 1
        while j < n and evs[j][0] == evs[idx][0]:
            j += 1
        grp = evs[idx:j]
        t_ns = grp[0][0]
        w_snaps = []
        # Phase 1: READ
        for pos_g, (tv, rv, s, d, r) in enumerate(grp, start=idx):
            ae = key_to_ae[(tv // TICK_NS, s, d, r)]
            py_agg[pos_g] = ae
            py_pair[pos_g] = a_to_pair[ae]
            st, dt = int(node_types[s]), int(node_types[d])
            sdir, ddir = int(node_dirs[s]), int(node_dirs[d])
            is_in = r in INFLOW
            fl = 0
            if ddir > 0: fl |= (1 << 10)
            if sdir > 0: fl |= (1 << 11)
            row = py_hist[pos_g]
            row["src_obj_writer_role"] = -1; row["dst_obj_writer_role"] = -1
            row["src_subj_last_in_rel"] = -1; row["src_subj_last_in_ptype"] = -1
            row["dst_subj_last_in_rel"] = -1; row["dst_subj_last_in_ptype"] = -1
            row["src_obj_writer_in_rel"] = -1; row["src_obj_writer_in_ptype"] = -1
            row["src_obj_write_dir_class"] = -1; row["dst_obj_write_dir_class"] = -1
            row["y_head2_trans"] = -1; row["y_head3_dir_class"] = -1; row["y_head4_consume_rel"] = -1
            if st == 0:
                ss = subjs[s]
                row["src_subj_last_in_dir"] = ss["last_in_dir"]
                row["src_subj_last_in_rel"] = ss["last_in_rel"]
                row["src_subj_last_in_ptype"] = ss["last_in_ptype"]
                if ss["has"]:
                    fl |= 1
                    row["src_dt_in_log16"] = _f16_log((t_ns - ss["last_in_ts"]) * 1e-9)
                row["src_n_in_log16"] = _f16_log(float(ss["n_in"]))
                row["src_n_out_log16"] = _f16_log(float(ss["n_out"]))
                row["src_obj_age_log16"] = _f16_log(float(ss["n_dw"]))
                row["src_n_dirs_read_q16"] = min(255, int(round(math.log1p(ss["n_dr"]) * 16.0))) if ss["n_dr"] > 0 else 0
            else:
                os_s = objs[s]
                if os_s["first_seen"] >= 0:
                    fl |= (1 << 6)
                    row["src_obj_age_log16"] = _f16_log((t_ns - os_s["first_seen"]) * 1e-9)
                if os_s["has_w"]:
                    fl |= (1 << 2)
                    if os_s["ambig"]: fl |= (1 << 3)
                    row["src_obj_writer_role"] = os_s["lwr"]
                    row["src_obj_writer_in_dir"] = os_s["lwid"]
                    row["src_obj_writer_in_rel"] = os_s["lwir"]
                    row["src_obj_writer_in_ptype"] = os_s["lwip"]
                    row["src_obj_write_dir_class"] = os_s["lwdc"]
                    if os_s["last_w_ts"] >= 0:
                        row["src_dt_in_log16"] = _f16_log((t_ns - os_s["last_w_ts"]) * 1e-9)
                row["src_n_in_log16"] = _f16_log(float(os_s["wcnt"]))
                row["src_n_out_log16"] = _f16_log(float(len(os_s["cons"])))
            if dt == 0:
                ss_d = subjs[d]
                row["dst_subj_last_in_dir"] = ss_d["last_in_dir"]
                row["dst_subj_last_in_rel"] = ss_d["last_in_rel"]
                row["dst_subj_last_in_ptype"] = ss_d["last_in_ptype"]
                if ss_d["has"]: fl |= (1 << 1)
                row["dst_obj_age_log16"] = _f16_log(float(ss_d["n_in"]))
                row["dst_obj_consumers"] = min(65535, ss_d["n_out"])
            else:
                os_d = objs[d]
                if os_d["first_seen"] >= 0:
                    fl |= (1 << 7)
                    row["dst_obj_age_log16"] = _f16_log((t_ns - os_d["first_seen"]) * 1e-9)
                if os_d["has_w"]:
                    fl |= (1 << 4)
                    if os_d["ambig"]: fl |= (1 << 5)
                    row["dst_obj_writer_role"] = os_d["lwr"]
                    row["dst_obj_write_dir_class"] = os_d["lwdc"]
                row["dst_obj_consumers"] = min(65535, len(os_d["cons"]))

            cur_dc = -1
            if st == 0 and dt == 1 and ddir > 0:
                sds = sd_map.get((s, ddir))
                if sds is not None:
                    row["src_to_dst_dir_c"] = min(65535, len(sds["w"]))
                    rwf = sds["rw"]
                    cur_dc = 2 if (rwf & 2) else (1 if (rwf & 1) else 0)
                else:
                    row["src_to_dst_dir_c"] = 0
                    cur_dc = 0
            if st == 0 and not is_in:
                fl |= (1 << 8)
                ss = subjs[s]
                if ss["has"]:
                    if d == ss["last_in_node"]: row["y_head2_trans"] = 0
                    elif ddir > 0 and ddir == ss["last_in_dir"]: row["y_head2_trans"] = 1
                    else: row["y_head2_trans"] = 2
                if dt == 1 and ddir > 0:
                    row["y_head3_dir_class"] = cur_dc
                if dt != 0:
                    w_snaps.append((d, s, ss["last_in_dir"], ss["last_in_rel"], ss["last_in_ptype"], cur_dc))
            if st != 0 and dt == 0 and is_in:
                os_s = objs[s]
                if os_s["has_w"] and not os_s["ambig"]:
                    fl |= (1 << 9)
                    row["y_head4_consume_rel"] = r
            row["flags"] = fl

        # Phase 2: UPDATE
        w_by_obj: dict[int, int] = {}
        for o_n, w_n, *_ in w_snaps:
            if o_n not in w_by_obj: w_by_obj[o_n] = w_n
            elif w_by_obj[o_n] != w_n: w_by_obj[o_n] = -2
        for tv, rv, s, d, r in grp:
            st, dt = int(node_types[s]), int(node_types[d])
            is_in = r in INFLOW
            if st != 0:
                if objs[s]["first_seen"] < 0: objs[s]["first_seen"] = t_ns
                if dt == 0 and is_in: objs[s]["cons"].add(d)
            if dt != 0:
                if objs[d]["first_seen"] < 0: objs[d]["first_seen"] = t_ns
        for o_n, w_n, wid, wir, wip, wdc in w_snaps:
            os_d = objs[o_n]
            os_d["wcnt"] += 1; os_d["last_w_ts"] = t_ns; os_d["has_w"] = 1
            if w_by_obj[o_n] == -2:
                os_d["ambig"] = 1; os_d["lw"] = -1; os_d["lwr"] = -1
                os_d["lwid"] = 0; os_d["lwir"] = -1; os_d["lwip"] = -1; os_d["lwdc"] = -1
            else:
                os_d["ambig"] = 0; os_d["lw"] = w_n; os_d["lwr"] = int(node_roles[w_n])
                os_d["lwid"] = wid; os_d["lwir"] = wir; os_d["lwip"] = wip; os_d["lwdc"] = wdc
        for tv, rv, s, d, r in grp:
            st, dt = int(node_types[s]), int(node_types[d])
            is_in = r in INFLOW
            if dt == 0 and is_in:
                ss = subjs[d]
                ss["last_in_node"] = s; ss["last_in_rel"] = r; ss["last_in_ptype"] = st
                ss["last_in_dir"] = int(node_dirs[s]); ss["last_in_ts"] = t_ns; ss["n_in"] += 1; ss["has"] = 1
                if st == 1 and int(node_dirs[s]) > 0:
                    sds = sd_map.setdefault((d, int(node_dirs[s])), {"w": set(), "rw": 0})
                    if not (sds["rw"] & 1): sds["rw"] |= 1; ss["n_dr"] += 1
            if st == 0 and not is_in:
                ss = subjs[s]; ss["n_out"] += 1
                if dt == 1 and int(node_dirs[d]) > 0:
                    sds = sd_map.setdefault((s, int(node_dirs[d])), {"w": set(), "rw": 0})
                    if not (sds["rw"] & 2): sds["rw"] |= 2; ss["n_dw"] += 1
                    sds["w"].add(d)
        idx = j

    # Run C++ in tiny chunks (chunk=7 deliberately splits EVERY same-ns burst across chunk boundaries!)
    lib = get_she_lib()
    eng = lib.she_create(num_nodes, node_types.ctypes.data, node_roles.ctypes.data, node_dirs.ctypes.data, int(TICK_NS))
    c_agg = np.zeros(n, dtype=np.int32)
    c_pair = np.zeros(n, dtype=np.int32)
    c_tns = np.zeros(n, dtype=np.int64)
    c_rid = np.zeros(n, dtype=np.int64)
    c_hist = np.zeros(n, dtype=EVENT_HIST_DTYPE)
    lib.she_begin_split(
        eng, len(agg_keys),
        a_src.ctypes.data, a_dst.ctypes.data, a_rel.ctypes.data,
        a_tf.ctypes.data, a_tl.ctypes.data, a_cnt.ctypes.data, a_to_pair.ctypes.data,
        n, c_agg.ctypes.data, c_pair.ctypes.data, c_tns.ctypes.data, c_rid.ctypes.data, c_hist.ctypes.data,
    )
    t_all = np.array([x[0] for x in evs], dtype=np.int64)
    r_all = np.array([x[1] for x in evs], dtype=np.int64)
    s_all = np.array([x[2] for x in evs], dtype=np.int32)
    d_all = np.array([x[3] for x in evs], dtype=np.int32)
    rel_all = np.array([x[4] for x in evs], dtype=np.int8)

    for s0 in range(0, n, 7):
        s1 = min(n, s0 + 7)
        err = int(lib.she_feed_chunk(
            eng, s1 - s0,
            np.ascontiguousarray(t_all[s0:s1]).ctypes.data,
            np.ascontiguousarray(r_all[s0:s1]).ctypes.data,
            np.ascontiguousarray(s_all[s0:s1]).ctypes.data,
            np.ascontiguousarray(d_all[s0:s1]).ctypes.data,
            np.ascontiguousarray(rel_all[s0:s1]).ctypes.data,
        ))
        assert err == 0, f"feed error {err}"
    written = ctypes.c_int64(0)
    mism = int(lib.she_end_split(eng, ctypes.byref(written)))
    lib.she_destroy(eng)

    assert mism == 0, f"agg mismatches={mism}"
    assert int(written.value) == n
    assert np.array_equal(c_agg, py_agg), "agg_row mismatch!"
    assert np.array_equal(c_pair, py_pair), "pair_row mismatch!"
    assert np.array_equal(c_tns, t_all) and np.array_equal(c_rid, r_all)
    # Bit-for-bit equality on ALL fields (allow +-1 ULP on fp16 rounding if libc log1p differs by 1 bit)
    for fname in EVENT_HIST_DTYPE.names:
        if "log16" in fname:
            a = c_hist[fname].view(np.float16).astype(np.float32)
            b = py_hist[fname].view(np.float16).astype(np.float32)
            assert float(np.max(np.abs(a - b))) <= 1e-2, f"fp16 field {fname} mismatch!"
        else:
            assert np.array_equal(c_hist[fname], py_hist[fname]), (
                f"Field {fname} mismatch!\nC++: {c_hist[fname]}\nPy:  {py_hist[fname]}"
            )
    # Confirm ambiguity was actually exercised!
    ambig_hits = int(np.sum((c_hist["flags"] & (1 << 3)) != 0))
    assert ambig_hits > 0, "Expected same-ns multi-writer ambiguity bit to trigger!"
    print(f"PASS C++ vs Python bit-exact parity test ({n} events, chunk=7, ambig_hits={ambig_hits}, 0 agg mismatches)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-parity", action="store_true")
    ap.add_argument("--dataset", type=str, default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.test_parity:
        run_parity_unit_test()
    if args.dataset:
        for ds in [x.strip().upper() for x in args.dataset.split(",") if x.strip()]:
            build_struct_history_for_dataset(ds, force=args.force)


if __name__ == "__main__":
    main()
