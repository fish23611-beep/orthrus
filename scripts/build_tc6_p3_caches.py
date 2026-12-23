#!/usr/bin/env python3
"""Six-dataset DARPA TC P3 cache builder (strict zero-pickle neutral exchange).

Two strictly separated phases:
  --phase convert   (runs in `pidsmaker6` with PyArrow):
      Reads Parquet event & node tables across ALL overlapping UTC partitions per US/Eastern
      local day under `mstc_phase2b_tc6_forward_v1` main protocol.
      Enables R10-M (`EVENT_FORK -> EVENT_CLONE`) BEFORE relation filtering & 15-min RLE fusion,
      preserving `orig_rel_code`. Records pre-filter, post-filter (R10 vs R10-M), post-fusion
      per-class counts, GT mapping/conflict/missing disposition audit (including CADETS_E3
      4 recovered reachable GT nodes), and THEIA P0 regression check.
      Writes `compact_{train,val,test}.npz`, `nodes_meta.tsv.gz`, `gt_neutral.json`,
      `conversion_manifest.json`, `relation_audit.json`.

  --phase features  (runs in `mstc-pids` with gensim/sklearn/torch/native C):
      Rebuilds fresh P3 TRAIN-only features for ALL 6 datasets (including THEIA_E3/E5):
        - P3 normalizer (`// -> /`, valid `::ffff:a.b.c.d -> IPv4`, `<UNNAMED fd:...> -> ip_unnamed_fd`)
          wired into tokens, 64-dim Word2Vec, 67-dim `node_features.npy`, `node_template_ids.npy`,
          `templates_vocab.json`, `train_template_counts.json`.
        - Individual & combined P0 vs P3 normalization impact audit (`p3_ablation_audit.json`).
        - TRAIN-only Qpos `time_statistics.json` (exact ns quantiles, Qorig vs Qpos comparison)
          + exact C=64 multi-scale sampling coverage under train_bs=1024 and eval_bs=2048.
        - TRAIN-only `SemanticPrototypeClusterer` (64/128/64, random_state=0, n_init=10) and
          `triplet_weights.npy` frozen once per dataset and shared across all 5 model seeds.
        - Full SHA-256 manifest in `cache_manifest.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mstc.tc6_protocol import (
    DEFAULT_GT_ROOT,
    DEFAULT_PREFLIGHT_SPLITS,
    ID_TO_REL10,
    NODE_TYPE_NAME_TO_ID,
    ORIG_REL_CODE,
    R10M_EXTRA_MAP,
    REL10_ORDER,
    REL10_TO_ID,
    escape_tsv_field,
    load_gt_uuids,
    load_protocol,
    sha256_file,
    unescape_tsv_field,
)

ALL_DATASETS: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)

THEIA_P0_REF_CACHE = {
    "THEIA_E3": Path("experiments/stage9g/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E3").resolve(),
    "THEIA_E5": Path("experiments/stage9g/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E5").resolve(),
}

WIN_NS = 15 * 60 * 1_000_000_000  # 900s in ns


def _s(v: Any) -> str:
    return "None" if v is None else str(v)


def _mem_stats() -> dict[str, float]:
    out: dict[str, float] = {
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    }
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                k, val = line.split(":", 1)
                info[k.strip()] = int(val.strip().split()[0])
        out["host_mem_avail_mib"] = round(info.get("MemAvailable", 0) / 1024.0, 1)
        out["host_mem_used_mib"] = round((info.get("MemTotal", 0) - info.get("MemAvailable", 0)) / 1024.0, 1)
    except Exception:
        pass
    return out


def ordered_split_hash(arrs: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in ("src", "dst", "t", "src_type", "dst_type", "edge_type_index", "orig_rel_code", "event_index"):
        if k not in arrs:
            continue
        a = np.ascontiguousarray(arrs[k])
        h.update(k.encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(memoryview(a))
    return h.hexdigest()


def ordered_split_hash_7col(arrs: dict[str, np.ndarray]) -> str:
    """7-column hash matching legacy P0 compact_*.npz (without orig_rel_code)."""
    h = hashlib.sha256()
    for k in ("src", "dst", "t", "src_type", "dst_type", "edge_type_index", "event_index"):
        a = np.ascontiguousarray(arrs[k])
        h.update(k.encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(memoryview(a))
    return h.hexdigest()


def _build_node_tables_and_export_neutral(
    dataset: str,
    parquet_dir: Path,
    out_meta_tsv_gz: Path,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    t0 = perf_counter()
    tables_spec = [
        ("netflow", NODE_TYPE_NAME_TO_ID["netflow"], parquet_dir / "netflow_node_table/part-00000.parquet"),
        ("subject", NODE_TYPE_NAME_TO_ID["subject"], parquet_dir / "subject_node_table/part-00000.parquet"),
        ("file", NODE_TYPE_NAME_TO_ID["file"], parquet_dir / "file_node_table/part-00000.parquet"),
    ]

    total_rows = 0
    max_index_id = -1
    ranges: dict[str, tuple[int, int, int]] = {}
    for tname, tid, fp in tables_spec:
        pf = pq.ParquetFile(fp)
        nrows = pf.metadata.num_rows
        total_rows += nrows
        mn, mx = (1 << 62), -1
        for batch in pf.iter_batches(batch_size=500_000, columns=["index_id"]):
            arr = batch.column(0).to_numpy(zero_copy_only=False)
            if arr.size:
                bmin = int(arr.min())
                bmax = int(arr.max())
                if bmin < mn:
                    mn = bmin
                if bmax > mx:
                    mx = bmax
        if mx > max_index_id:
            max_index_id = mx
        ranges[tname] = (mn, mx, nrows)

    num_nodes = max_index_id + 1
    assert num_nodes == total_rows, f"{dataset}: index_id not dense 0..N-1 ({num_nodes} != {total_rows})"
    node_types = np.full(num_nodes, -1, dtype=np.int8)
    n_net, n_subj, n_file = ranges["netflow"][2], ranges["subject"][2], ranges["file"][2]
    contiguous_ok = (
        ranges["netflow"] == (0, n_net - 1, n_net)
        and ranges["subject"] == (n_net, n_net + n_subj - 1, n_subj)
        and ranges["file"] == (n_net + n_subj, num_nodes - 1, n_file)
    )

    seen_uuid_per_type: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}
    within_type_dups = 0

    with gzip.open(out_meta_tsv_gz, "wt", encoding="utf-8", compresslevel=3) as fh_out:
        fh_out.write("index_id\tnode_type\tcanonical_uuid\traw_msg\n")
        for tname, tid, fp in tables_spec:
            pf = pq.ParquetFile(fp)
            if tname == "netflow":
                cols = ["index_id", "node_uuid", "src_addr", "src_port", "dst_addr", "dst_port"]
            elif tname == "subject":
                cols = ["index_id", "node_uuid", "path", "cmd"]
            else:
                cols = ["index_id", "node_uuid", "path"]
            t_seen: set[str] = set()
            for batch in pf.iter_batches(batch_size=250_000, columns=cols):
                idx_col = batch.column(0).to_pylist()
                uuid_col = batch.column(1).to_pylist()
                if tname == "netflow":
                    sa_c, sp_c, da_c, dp_c = (batch.column(i).to_pylist() for i in (2, 3, 4, 5))
                    for nid, u, sa, sp, da, dp in zip(idx_col, uuid_col, sa_c, sp_c, da_c, dp_c):
                        ni = int(nid)
                        node_types[ni] = tid
                        us = str(u)
                        if us in t_seen:
                            within_type_dups += 1
                        else:
                            t_seen.add(us)
                        msg = f"netflow:{_s(sa)}:{_s(sp)}->{_s(da)}:{_s(dp)}"
                        fh_out.write(f"{ni}\t{tid}\t{us}\t{escape_tsv_field(msg)}\n")
                elif tname == "subject":
                    p_c, cmd_c = batch.column(2).to_pylist(), batch.column(3).to_pylist()
                    for nid, u, pa, cm in zip(idx_col, uuid_col, p_c, cmd_c):
                        ni = int(nid)
                        node_types[ni] = tid
                        us = str(u)
                        if us in t_seen:
                            within_type_dups += 1
                        else:
                            t_seen.add(us)
                        msg = f"subject:{_s(pa)} {_s(cm)}"
                        fh_out.write(f"{ni}\t{tid}\t{us}\t{escape_tsv_field(msg)}\n")
                else:
                    p_c = batch.column(2).to_pylist()
                    for nid, u, pa in zip(idx_col, uuid_col, p_c):
                        ni = int(nid)
                        node_types[ni] = tid
                        us = str(u)
                        if us in t_seen:
                            within_type_dups += 1
                        else:
                            t_seen.add(us)
                        msg = f"file:{_s(pa)}"
                        fh_out.write(f"{ni}\t{tid}\t{us}\t{escape_tsv_field(msg)}\n")
            seen_uuid_per_type[tid] = t_seen

    s0, s1, s2 = seen_uuid_per_type[0], seen_uuid_per_type[1], seen_uuid_per_type[2]
    cross_type_collisions = len((s0 & s1) | (s0 & s2) | (s1 & s2))
    del s0, s1, s2, seen_uuid_per_type
    gc.collect()

    assert not np.any(node_types < 0), f"{dataset}: unassigned node_types!"
    return {
        "num_nodes": int(num_nodes),
        "n_netflow": int(n_net),
        "n_subject": int(n_subj),
        "n_file": int(n_file),
        "contiguous_net_subj_file": bool(contiguous_ok),
        "within_type_dup_uuids": int(within_type_dups),
        "cross_type_uuid_collisions": int(cross_type_collisions),
        "node_types": node_types,
        "elapsed_sec": round(perf_counter() - t0, 3),
    }


def _index_parquet_partitions(event_dir: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    parts = []
    for fp in sorted(event_dir.glob("part-*.parquet")):
        pf = pq.ParquetFile(fp)
        ts_idx = pf.schema_arrow.get_field_index("timestamp_rec")
        mn, mx = (1 << 62), -(1 << 62)
        for rg in range(pf.num_row_groups):
            st = pf.metadata.row_group(rg).column(ts_idx).statistics
            if st is not None and st.has_min_max:
                if st.min < mn:
                    mn = int(st.min)
                if st.max > mx:
                    mx = int(st.max)
        parts.append({
            "path": fp,
            "name": fp.name,
            "num_rows": int(pf.metadata.num_rows),
            "min_ts": mn,
            "max_ts": mx,
        })
    return parts


def _stream_fuse_one_day(
    part_infos: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    node_types: np.ndarray,
    *,
    rel_mode: str = "R10M",
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    assert rel_mode in ("R10", "R10M")
    rel_map = dict(REL10_TO_ID)
    if rel_mode == "R10M":
        for k, target in R10M_EXTRA_MAP.items():
            rel_map[k] = REL10_TO_ID[target]

    BATCH_SIZE = 1024
    overlapping = [p for p in part_infos if p["max_ts"] >= start_ns and p["min_ts"] <= end_ns]
    overlapping.sort(key=lambda x: (x["min_ts"], x["name"]))

    eq_start = eq_end = strict_raw = rel_kept = fork_raw = 0
    raw_self_loops = rel_self_loops = 0
    prev_last_t = -1
    mono_ok = True
    min_ts_seen = (1 << 62)
    max_ts_seen = -1

    raw_op_counts: Counter[str] = Counter()
    post_filter_rel_counts = np.zeros(len(REL10_ORDER), dtype=np.int64)
    post_filter_orig_counts = np.zeros(len(REL10_ORDER) + 1, dtype=np.int64)

    start_time: int | None = None
    win_idx = 0
    win_count = 0
    win_src_chunks: list[np.ndarray] = []
    win_dst_chunks: list[np.ndarray] = []
    win_t_chunks: list[np.ndarray] = []
    win_rel_chunks: list[np.ndarray] = []
    win_orig_rel_chunks: list[np.ndarray] = []

    rem_src = np.empty(0, dtype=np.int64)
    rem_dst = np.empty(0, dtype=np.int64)
    rem_t = np.empty(0, dtype=np.int64)
    rem_rel = np.empty(0, dtype=np.int8)
    rem_orig_rel = np.empty(0, dtype=np.int8)

    out_chunks_src: list[np.ndarray] = []
    out_chunks_dst: list[np.ndarray] = []
    out_chunks_t: list[np.ndarray] = []
    out_chunks_rel: list[np.ndarray] = []
    out_chunks_orig_rel: list[np.ndarray] = []

    num_nodes = int(node_types.size)
    raw_active_bm = np.zeros(num_nodes, dtype=np.bool_)
    rel_active_bm = np.zeros(num_nodes, dtype=np.bool_)

    def _flush_window(end_bt: int) -> None:
        nonlocal win_idx, win_count, win_src_chunks, win_dst_chunks, win_t_chunks
        nonlocal win_rel_chunks, win_orig_rel_chunks
        if win_count == 0:
            return
        w_src = np.concatenate(win_src_chunks)
        w_dst = np.concatenate(win_dst_chunks)
        w_t = np.concatenate(win_t_chunks)
        w_rel = np.concatenate(win_rel_chunks)
        w_orel = np.concatenate(win_orig_rel_chunks)

        pair = (w_src.astype(np.uint64) << np.uint64(32)) | w_dst.astype(np.uint64)
        order = np.argsort(pair, kind="mergesort")
        p_s = pair[order]
        r_s = w_rel[order]
        keep = np.empty(order.size, dtype=np.bool_)
        keep[0] = True
        if order.size > 1:
            keep[1:] = (p_s[1:] != p_s[:-1]) | (r_s[1:] != r_s[:-1])
        kept_idx = order[keep]
        t_ord = np.argsort(w_t[kept_idx], kind="mergesort")
        final_idx = kept_idx[t_ord]

        out_chunks_src.append(w_src[final_idx])
        out_chunks_dst.append(w_dst[final_idx])
        out_chunks_t.append(w_t[final_idx])
        out_chunks_rel.append(w_rel[final_idx])
        out_chunks_orig_rel.append(w_orel[final_idx])

        win_idx += 1
        win_src_chunks = []
        win_dst_chunks = []
        win_t_chunks = []
        win_rel_chunks = []
        win_orig_rel_chunks = []
        win_count = 0

    cols_to_read = ["src_index_id", "dst_index_id", "operation", "timestamp_rec"]
    for pinfo in overlapping:
        pf = pq.ParquetFile(pinfo["path"])
        ts_col_idx = pf.schema_arrow.get_field_index("timestamp_rec")
        rgs = []
        for rg in range(pf.num_row_groups):
            st = pf.metadata.row_group(rg).column(ts_col_idx).statistics
            if st is not None and st.has_min_max:
                if st.max < start_ns or st.min > end_ns:
                    continue
            rgs.append(rg)
        if not rgs:
            continue

        for rb in pf.iter_batches(batch_size=1_000_000, row_groups=rgs, columns=cols_to_read):
            t_arr = rb.column("timestamp_rec").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if t_arr.size == 0:
                continue
            if int(t_arr[-1]) < start_ns or int(t_arr[0]) > end_ns:
                continue
            if prev_last_t > int(t_arr[0]) or (t_arr.size > 1 and bool(np.any(t_arr[1:] < t_arr[:-1]))):
                mono_ok = False
            prev_last_t = int(t_arr[-1])

            eq_start += int(np.count_nonzero(t_arr == start_ns))
            eq_end += int(np.count_nonzero(t_arr == end_ns))
            in_strict = (t_arr > start_ns) & (t_arr < end_ns)
            n_in = int(np.count_nonzero(in_strict))
            if n_in == 0:
                continue
            strict_raw += n_in

            t_in = t_arr[in_strict]
            if int(t_in[0]) < min_ts_seen:
                min_ts_seen = int(t_in[0])
            if int(t_in[-1]) > max_ts_seen:
                max_ts_seen = int(t_in[-1])

            in_pa = pa.array(in_strict)
            s_raw = pc.cast(rb.column("src_index_id").filter(in_pa), pa.int64()).to_numpy(zero_copy_only=False)
            d_raw = pc.cast(rb.column("dst_index_id").filter(in_pa), pa.int64()).to_numpy(zero_copy_only=False)
            raw_self_loops += int(np.count_nonzero(s_raw == d_raw))
            raw_active_bm[s_raw] = True
            raw_active_bm[d_raw] = True

            op_col = rb.column("operation").filter(in_pa)
            op_dict = op_col.dictionary_encode()
            dict_vals = op_dict.dictionary.to_pylist()
            idx_np = op_dict.indices.to_numpy(zero_copy_only=False)
            bc = np.bincount(idx_np, minlength=len(dict_vals))
            for dv, cnt_v in zip(dict_vals, bc.tolist()):
                if cnt_v > 0:
                    raw_op_counts[str(dv)] += int(cnt_v)

            lut_rel = np.array([rel_map.get(v, -1) for v in dict_vals], dtype=np.int8)
            lut_orig = np.array([ORIG_REL_CODE.get(v, -1) for v in dict_vals], dtype=np.int8)
            lut_fork = np.array([1 if v == "EVENT_FORK" else 0 for v in dict_vals], dtype=np.int8)

            fork_raw += int(np.count_nonzero(lut_fork[idx_np]))
            op_codes = lut_rel[idx_np]
            keep_rel = op_codes >= 0
            n_keep = int(np.count_nonzero(keep_rel))
            if n_keep == 0:
                continue
            rel_kept += n_keep

            b_src = s_raw[keep_rel]
            b_dst = d_raw[keep_rel]
            b_t = t_in[keep_rel]
            b_rel = op_codes[keep_rel]
            b_orel = lut_orig[idx_np][keep_rel]
            rel_self_loops += int(np.count_nonzero(b_src == b_dst))
            rel_active_bm[b_src] = True
            rel_active_bm[b_dst] = True
            post_filter_rel_counts += np.bincount(b_rel, minlength=len(REL10_ORDER))
            post_filter_orig_counts += np.bincount(b_orel, minlength=len(REL10_ORDER) + 1)

            if rem_t.size > 0:
                b_src = np.concatenate([rem_src, b_src])
                b_dst = np.concatenate([rem_dst, b_dst])
                b_t = np.concatenate([rem_t, b_t])
                b_rel = np.concatenate([rem_rel, b_rel])
                b_orel = np.concatenate([rem_orig_rel, b_orel])
                rem_src = np.empty(0, dtype=np.int64)
                rem_dst = np.empty(0, dtype=np.int64)
                rem_t = np.empty(0, dtype=np.int64)
                rem_rel = np.empty(0, dtype=np.int8)
                rem_orig_rel = np.empty(0, dtype=np.int8)

            n_full = (b_t.size // BATCH_SIZE) * BATCH_SIZE
            if n_full < b_t.size:
                rem_src = b_src[n_full:]
                rem_dst = b_dst[n_full:]
                rem_t = b_t[n_full:]
                rem_rel = b_rel[n_full:]
                rem_orig_rel = b_orel[n_full:]
            if n_full == 0:
                continue

            n_batches = n_full // BATCH_SIZE
            batch_end_ts = b_t[BATCH_SIZE - 1 : n_full : BATCH_SIZE]
            batch_start_ts = b_t[0 : n_full : BATCH_SIZE]

            pos_batch = 0
            while pos_batch < n_batches:
                if start_time is None:
                    start_time = int(batch_start_ts[pos_batch])
                threshold = start_time + WIN_NS
                if mono_ok:
                    rel_hit = int(np.searchsorted(batch_end_ts[pos_batch:], threshold, side="right"))
                    hit_batch = pos_batch + rel_hit
                else:
                    hits = np.flatnonzero(batch_end_ts[pos_batch:] > threshold)
                    hit_batch = pos_batch + int(hits[0]) if hits.size else n_batches

                if hit_batch >= n_batches:
                    s0 = pos_batch * BATCH_SIZE
                    win_src_chunks.append(b_src[s0:n_full])
                    win_dst_chunks.append(b_dst[s0:n_full])
                    win_t_chunks.append(b_t[s0:n_full])
                    win_rel_chunks.append(b_rel[s0:n_full])
                    win_orig_rel_chunks.append(b_orel[s0:n_full])
                    win_count += n_full - s0
                    break
                else:
                    s0 = pos_batch * BATCH_SIZE
                    s1 = (hit_batch + 1) * BATCH_SIZE
                    win_src_chunks.append(b_src[s0:s1])
                    win_dst_chunks.append(b_dst[s0:s1])
                    win_t_chunks.append(b_t[s0:s1])
                    win_rel_chunks.append(b_rel[s0:s1])
                    win_orig_rel_chunks.append(b_orel[s0:s1])
                    win_count += s1 - s0
                    end_bt = int(batch_end_ts[hit_batch])
                    _flush_window(end_bt)
                    start_time = end_bt
                    pos_batch = hit_batch + 1

    if rem_t.size > 0:
        if start_time is None:
            start_time = int(rem_t[0])
        win_src_chunks.append(rem_src)
        win_dst_chunks.append(rem_dst)
        win_t_chunks.append(rem_t)
        win_rel_chunks.append(rem_rel)
        win_orig_rel_chunks.append(rem_orig_rel)
        win_count += int(rem_t.size)
        if int(rem_t[-1]) > start_time + WIN_NS:
            _flush_window(int(rem_t[-1]))
            start_time = int(rem_t[-1])

    tail_raw = int(win_count)
    tail_fused = 0
    if tail_raw > 0:
        w_src = np.concatenate(win_src_chunks)
        w_dst = np.concatenate(win_dst_chunks)
        w_rel = np.concatenate(win_rel_chunks)
        pair = (w_src.astype(np.uint64) << np.uint64(32)) | w_dst.astype(np.uint64)
        order = np.argsort(pair, kind="mergesort")
        p_s = pair[order]
        r_s = w_rel[order]
        keep = np.empty(order.size, dtype=np.bool_)
        keep[0] = True
        if order.size > 1:
            keep[1:] = (p_s[1:] != p_s[:-1]) | (r_s[1:] != r_s[:-1])
        tail_fused = int(np.count_nonzero(keep))

    if out_chunks_src:
        f_src = np.concatenate(out_chunks_src)
        f_dst = np.concatenate(out_chunks_dst)
        f_t = np.concatenate(out_chunks_t)
        f_rel = np.concatenate(out_chunks_rel)
        f_orig_rel = np.concatenate(out_chunks_orig_rel)
        f_st = node_types[f_src]
        f_dt = node_types[f_dst]
        f_sl = int(np.count_nonzero(f_src == f_dst))
        post_fusion_rel_counts = np.bincount(f_rel, minlength=len(REL10_ORDER))
        post_fusion_orig_counts = np.bincount(f_orig_rel, minlength=len(REL10_ORDER) + 1)
    else:
        f_src = np.empty(0, dtype=np.int64)
        f_dst = np.empty(0, dtype=np.int64)
        f_t = np.empty(0, dtype=np.int64)
        f_rel = np.empty(0, dtype=np.int8)
        f_orig_rel = np.empty(0, dtype=np.int8)
        f_st = np.empty(0, dtype=np.int8)
        f_dt = np.empty(0, dtype=np.int8)
        f_sl = 0
        post_fusion_rel_counts = np.zeros(len(REL10_ORDER), dtype=np.int64)
        post_fusion_orig_counts = np.zeros(len(REL10_ORDER) + 1, dtype=np.int64)

    return {
        "overlapping_partitions": [p["name"] for p in overlapping],
        "strict_raw_events": int(strict_raw),
        "eq_start_midnight_dropped": int(eq_start),
        "eq_end_midnight_dropped": int(eq_end),
        "rel_kept_events": int(rel_kept),
        "fork_raw_events": int(fork_raw),
        "raw_self_loops": int(raw_self_loops),
        "rel_self_loops": int(rel_self_loops),
        "fused_windows": int(win_idx),
        "fused_edges": int(f_src.size),
        "fused_self_loops": int(f_sl),
        "tail_dropped_raw_events": int(tail_raw),
        "tail_dropped_fused_edges": int(tail_fused),
        "min_ts_ns": int(min_ts_seen) if strict_raw > 0 else None,
        "max_ts_ns": int(max_ts_seen) if strict_raw > 0 else None,
        "monotonic_ok": bool(mono_ok),
        "raw_op_counts": dict(raw_op_counts),
        "post_filter_rel_counts": post_filter_rel_counts,
        "post_filter_orig_counts": post_filter_orig_counts,
        "post_fusion_rel_counts": post_fusion_rel_counts,
        "post_fusion_orig_counts": post_fusion_orig_counts,
        "raw_active_nodes": np.flatnonzero(raw_active_bm).astype(np.int64),
        "rel_active_nodes": np.flatnonzero(rel_active_bm).astype(np.int64),
        "src": f_src,
        "dst": f_dst,
        "t": f_t,
        "src_type": f_st,
        "dst_type": f_dt,
        "edge_type_index": f_rel,
        "orig_rel_code": f_orig_rel,
    }


def _map_gt_with_full_audit(
    dataset: str,
    parquet_dir: Path,
    gt_files_rel: list[str],
    test_fused_active: np.ndarray,
    test_rel_active: np.ndarray,
    test_raw_active: np.ndarray,
    test_r10_fused_active: np.ndarray | None = None,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    gt_by_scen = load_gt_uuids(gt_files_rel, gt_root=DEFAULT_GT_ROOT)
    raw_rows_per_scen: dict[str, int] = {}
    all_gt_uuids: set[str] = set()
    for rel, ulist in gt_by_scen.items():
        raw_rows_per_scen[rel] = len(ulist)
        all_gt_uuids.update(ulist)

    uuid_to_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tname, tid, fn in [
        ("netflow", 2, "netflow_node_table/part-00000.parquet"),
        ("subject", 0, "subject_node_table/part-00000.parquet"),
        ("file", 1, "file_node_table/part-00000.parquet"),
    ]:
        pf = pq.ParquetFile(parquet_dir / fn)
        for batch in pf.iter_batches(batch_size=500_000, columns=["index_id", "node_uuid"]):
            for nid, u in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                us = str(u)
                if us in all_gt_uuids:
                    uuid_to_records[us].append({"index_id": int(nid), "node_type": tid, "type_name": tname})

    fused_set = set(test_fused_active.tolist())
    rel_set = set(test_rel_active.tolist())
    raw_set = set(test_raw_active.tolist())
    r10_set = set(test_r10_fused_active.tolist()) if test_r10_fused_active is not None else None

    one_to_many_conflicts: list[dict[str, Any]] = []
    disposition_counts: Counter[str] = Counter()
    missing_reasons: list[dict[str, Any]] = []
    mapped_by_type: Counter[str] = Counter()
    fused_active_by_type: Counter[str] = Counter()
    nid_to_uuid: dict[str, str] = {}
    nid_to_type: dict[str, str] = {}

    union_nids: set[int] = set()
    for u in sorted(all_gt_uuids):
        recs = uuid_to_records.get(u, [])
        if not recs:
            disposition_counts["unmapped_not_in_node_tables"] += 1
            missing_reasons.append({"uuid": u, "reason": "not_in_parquet_node_tables"})
            continue
        if len(recs) > 1:
            one_to_many_conflicts.append({"uuid": u, "records": recs})
        # Strictly do NOT replicate 1-to-many silently; check if conflicts exist
        for r in recs:
            nid = int(r["index_id"])
            tname = str(r["type_name"])
            union_nids.add(nid)
            mapped_by_type[tname] += 1
            nid_to_uuid[str(nid)] = u
            nid_to_type[str(nid)] = tname
            if nid in fused_set:
                disposition_counts["active_in_fused_test"] += 1
                fused_active_by_type[tname] += 1
            elif nid in rel_set:
                disposition_counts["dropped_by_day_tail_after_rel_filter"] += 1
                missing_reasons.append({"uuid": u, "index_id": nid, "node_type": tname, "reason": "dropped_by_day_tail"})
            elif nid in raw_set:
                disposition_counts["dropped_by_relation_filter"] += 1
                missing_reasons.append({"uuid": u, "index_id": nid, "node_type": tname, "reason": "dropped_by_relation_filter"})
            else:
                disposition_counts["mapped_but_inactive_in_raw_test_days"] += 1
                missing_reasons.append({"uuid": u, "index_id": nid, "node_type": tname, "reason": "inactive_in_test_days"})

    if one_to_many_conflicts:
        raise RuntimeError(
            f"{dataset}: Detected {len(one_to_many_conflicts)} one-to-many GT UUID conflicts; "
            f"refusing silent replication: {one_to_many_conflicts[:5]}"
        )

    scen_details: dict[str, Any] = {}
    for scen, ulist in gt_by_scen.items():
        mapped_nids = []
        unmapped = []
        for u in ulist:
            recs = uuid_to_records.get(u, [])
            if not recs:
                unmapped.append(u)
            else:
                mapped_nids.append(int(recs[0]["index_id"]))
        m_uniq = sorted(set(mapped_nids))
        scen_details[scen] = {
            "gt_uuids_count": len(ulist),
            "mapped_nids": m_uniq,
            "unmapped_uuids": unmapped,
            "in_raw_test_nids": [n for n in m_uniq if n in raw_set],
            "in_rel_test_nids": [n for n in m_uniq if n in rel_set],
            "in_fused_test_nids": [n for n in m_uniq if n in fused_set],
            "in_raw_test_count": sum(1 for n in m_uniq if n in raw_set),
            "in_fused_test_count": sum(1 for n in m_uniq if n in fused_set),
        }

    r10m_recovered_gt: list[dict[str, Any]] = []
    if r10_set is not None:
        for nid in sorted(n for n in union_nids if (n in fused_set) and (n not in r10_set)):
            r10m_recovered_gt.append({
                "index_id": int(nid),
                "uuid": nid_to_uuid[str(nid)],
                "node_type": nid_to_type[str(nid)],
                "note": "reachable_only_under_R10M_EVENT_FORK_to_EVENT_CLONE_not_counted_as_TP",
            })

    return {
        "dataset": dataset,
        "gt_files_rel": gt_files_rel,
        "gt_unique_uuids": len(all_gt_uuids),
        "one_to_many_conflicts": one_to_many_conflicts,
        "disposition_counts": dict(disposition_counts),
        "mapped_by_type": dict(mapped_by_type),
        "fused_active_by_type": dict(fused_active_by_type),
        "gt_mapped_nids": sorted(union_nids),
        "gt_in_raw_test_nids": sorted(n for n in union_nids if n in raw_set),
        "gt_in_rel_test_nids": sorted(n for n in union_nids if n in rel_set),
        "gt_in_fused_test_nids": sorted(n for n in union_nids if n in fused_set),
        "gt_in_raw_test_count": sum(1 for n in union_nids if n in raw_set),
        "gt_in_fused_test_count": sum(1 for n in union_nids if n in fused_set),
        "raw_test_active_universe_size": int(test_raw_active.size),
        "fused_test_active_universe_size": int(test_fused_active.size),
        "r10_vs_r10m_recovered_gt_nodes": r10m_recovered_gt,
        "nid_to_uuid": nid_to_uuid,
        "nid_to_type": nid_to_type,
        "missing_reasons": missing_reasons,
        "scenarios": scen_details,
    }


def _convert_one_dataset_p3(dataset: str, ds_proto: dict[str, Any], out_root: Path) -> dict[str, Any]:
    t0 = perf_counter()
    print(f"\n[P3 CONVERT R10-M] Starting {dataset} ...", flush=True)
    main_p = ds_proto["main"]
    parquet_dir = Path(main_p["parquet_dir"])
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_tsv_gz = out_dir / "nodes_meta.tsv.gz"
    node_info = _build_node_tables_and_export_neutral(dataset, parquet_dir, meta_tsv_gz)
    node_types = node_info.pop("node_types")
    print(
        f"  [{dataset}] nodes={node_info['num_nodes']:,} contiguous={node_info['contiguous_net_subj_file']} "
        f"within_dups={node_info['within_type_dup_uuids']} cross_coll={node_info['cross_type_uuid_collisions']} "
        f"({node_info['elapsed_sec']}s)",
        flush=True,
    )

    part_infos = _index_parquet_partitions(parquet_dir / "event_table")

    split_summaries: dict[str, Any] = {}
    daily_rows: list[dict[str, Any]] = []
    relation_audit: dict[str, Any] = {"dataset": dataset, "splits": {}}
    global_eid = 0
    test_raw_active_parts: list[np.ndarray] = []
    test_rel_active_parts: list[np.ndarray] = []
    test_fused_active_uniq = np.empty(0, dtype=np.int64)
    test_r10_fused_active_uniq: np.ndarray | None = None

    for split_name in ("train", "val", "test"):
        sp_t0 = perf_counter()
        days = main_p["day_boundaries_et"][split_name]
        sp_src, sp_dst, sp_t, sp_st, sp_dt, sp_rel, sp_orel = [], [], [], [], [], [], []
        tot_raw = tot_rel = tot_fork = tot_win = tot_tail_raw = tot_tail_fused = 0
        tot_eq_s = tot_eq_e = tot_raw_sl = tot_fused_sl = 0
        sp_raw_ops: Counter[str] = Counter()
        sp_pf_rel = np.zeros(len(REL10_ORDER), dtype=np.int64)
        sp_pf_orig = np.zeros(len(REL10_ORDER) + 1, dtype=np.int64)
        sp_fu_rel = np.zeros(len(REL10_ORDER), dtype=np.int64)
        sp_fu_orig = np.zeros(len(REL10_ORDER) + 1, dtype=np.int64)

        for dspec in days:
            dres = _stream_fuse_one_day(
                part_infos,
                int(dspec["start_ns"]),
                int(dspec["end_ns"]),
                node_types,
                rel_mode="R10M",
            )
            sp_src.append(dres["src"])
            sp_dst.append(dres["dst"])
            sp_t.append(dres["t"])
            sp_st.append(dres["src_type"])
            sp_dt.append(dres["dst_type"])
            sp_rel.append(dres["edge_type_index"])
            sp_orel.append(dres["orig_rel_code"])
            if split_name == "test":
                if dres["raw_active_nodes"].size > 0:
                    test_raw_active_parts.append(dres["raw_active_nodes"])
                if dres["rel_active_nodes"].size > 0:
                    test_rel_active_parts.append(dres["rel_active_nodes"])

            tot_raw += dres["strict_raw_events"]
            tot_rel += dres["rel_kept_events"]
            tot_fork += dres["fork_raw_events"]
            tot_win += dres["fused_windows"]
            tot_tail_raw += dres["tail_dropped_raw_events"]
            tot_tail_fused += dres["tail_dropped_fused_edges"]
            tot_eq_s += dres["eq_start_midnight_dropped"]
            tot_eq_e += dres["eq_end_midnight_dropped"]
            tot_raw_sl += dres["raw_self_loops"]
            tot_fused_sl += dres["fused_self_loops"]
            sp_raw_ops.update(dres["raw_op_counts"])
            sp_pf_rel += dres["post_filter_rel_counts"]
            sp_pf_orig += dres["post_filter_orig_counts"]
            sp_fu_rel += dres["post_fusion_rel_counts"]
            sp_fu_orig += dres["post_fusion_orig_counts"]

            daily_rows.append({
                "date": dspec["date"],
                "split": split_name,
                "overlapping_partitions": dres["overlapping_partitions"],
                "strict_raw_events": dres["strict_raw_events"],
                "eq_start_midnight_dropped": dres["eq_start_midnight_dropped"],
                "eq_end_midnight_dropped": dres["eq_end_midnight_dropped"],
                "r10m_kept_events": dres["rel_kept_events"],
                "fork_raw_events": dres["fork_raw_events"],
                "fused_windows": dres["fused_windows"],
                "fused_edges": dres["fused_edges"],
                "fused_self_loops": dres["fused_self_loops"],
                "tail_dropped_raw_events": dres["tail_dropped_raw_events"],
                "tail_dropped_fused_edges": dres["tail_dropped_fused_edges"],
                "min_ts_ns": dres["min_ts_ns"],
                "max_ts_ns": dres["max_ts_ns"],
                "monotonic_ok": dres["monotonic_ok"],
            })
            print(
                f"    [{dataset} {split_name} {dspec['date']}] raw={dres['strict_raw_events']:,} "
                f"fork={dres['fork_raw_events']:,} r10m={dres['rel_kept_events']:,} "
                f"fused={dres['fused_edges']:,} win={dres['fused_windows']}",
                flush=True,
            )

        arr_src = np.concatenate(sp_src) if sp_src else np.empty(0, dtype=np.int64)
        arr_dst = np.concatenate(sp_dst) if sp_dst else np.empty(0, dtype=np.int64)
        arr_t = np.concatenate(sp_t) if sp_t else np.empty(0, dtype=np.int64)
        arr_st = np.concatenate(sp_st) if sp_st else np.empty(0, dtype=np.int8)
        arr_dt = np.concatenate(sp_dt) if sp_dt else np.empty(0, dtype=np.int8)
        arr_rel = np.concatenate(sp_rel) if sp_rel else np.empty(0, dtype=np.int8)
        arr_orel = np.concatenate(sp_orel) if sp_orel else np.empty(0, dtype=np.int8)
        n_ev = int(arr_src.size)
        arr_eid = np.arange(global_eid, global_eid + n_ev, dtype=np.int64)
        global_eid += n_ev

        mono_split = bool(np.all(arr_t[:-1] <= arr_t[1:])) if n_ev > 1 else True
        assert mono_split, f"{dataset} {split_name} timestamps not monotonic!"

        payload = {
            "src": arr_src,
            "dst": arr_dst,
            "t": arr_t,
            "src_type": arr_st,
            "dst_type": arr_dt,
            "edge_type_index": arr_rel,
            "orig_rel_code": arr_orel,
            "event_index": arr_eid,
        }
        ord_hash = ordered_split_hash(payload)
        ord_hash_7 = ordered_split_hash_7col(payload)
        uniq_active = np.unique(np.concatenate([arr_src, arr_dst])) if n_ev > 0 else np.empty(0, dtype=np.int64)
        if split_name == "test":
            test_fused_active_uniq = uniq_active

        npz_path = out_dir / f"compact_{split_name}.npz"
        np.savez(npz_path, **payload)
        npz_sha = sha256_file(npz_path)

        # P0 regression reference check for THEIA_E3/E5
        p0_ref_match = None
        if dataset in THEIA_P0_REF_CACHE:
            p0_npz = THEIA_P0_REF_CACHE[dataset] / f"compact_{split_name}.npz"
            if p0_npz.exists():
                with np.load(p0_npz) as ref_d:
                    ref_arrs = {k: ref_d[k] for k in ("src", "dst", "t", "src_type", "dst_type", "edge_type_index", "event_index")}
                    p0_ref_match = {
                        "p0_ref_path": str(p0_npz),
                        "p0_events": int(ref_arrs["src"].size),
                        "p3_events": int(n_ev),
                        "exact_7col_hash_match": (ordered_split_hash_7col(ref_arrs) == ord_hash_7),
                    }

        split_summaries[split_name] = {
            "strict_raw_events": int(tot_raw),
            "eq_start_midnight_dropped": int(tot_eq_s),
            "eq_end_midnight_dropped": int(tot_eq_e),
            "r10_kept_events": int(tot_rel - tot_fork),
            "r10m_kept_events": int(tot_rel),
            "fork_raw_events": int(tot_fork),
            "fused_windows": int(tot_win),
            "fused_edges": int(n_ev),
            "fused_fork_origin_edges": int(sp_fu_orig[10]),
            "fused_self_loops": int(tot_fused_sl),
            "raw_self_loops": int(tot_raw_sl),
            "tail_dropped_raw_events": int(tot_tail_raw),
            "tail_dropped_fused_edges": int(tot_tail_fused),
            "active_nodes": int(uniq_active.size),
            "min_ts_ns": int(arr_t[0]) if n_ev else None,
            "max_ts_ns": int(arr_t[-1]) if n_ev else None,
            "event_index_start": int(arr_eid[0]) if n_ev else None,
            "event_index_end": int(arr_eid[-1]) if n_ev else None,
            "monotonic_ok": mono_split,
            "ordered_fields_sha256": ord_hash,
            "ordered_7col_sha256": ord_hash_7,
            "npz_bytes": int(npz_path.stat().st_size),
            "npz_sha256": npz_sha,
            "p0_regression_check": p0_ref_match,
            "elapsed_sec": round(perf_counter() - sp_t0, 3),
        }
        relation_audit["splits"][split_name] = {
            "raw_total_events": int(tot_raw),
            "raw_fork_events": int(tot_fork),
            "raw_op_counts": dict(sorted(sp_raw_ops.items())),
            "post_filter_r10_total": int(tot_rel - tot_fork),
            "post_filter_r10m_total": int(tot_rel),
            "post_filter_per_class_r10m": {ID_TO_REL10[i]: int(sp_pf_rel[i]) for i in range(len(REL10_ORDER))},
            "post_filter_fork_mapped_to_clone": int(sp_pf_orig[10]),
            "post_fusion_r10m_total": int(n_ev),
            "post_fusion_per_class_r10m": {ID_TO_REL10[i]: int(sp_fu_rel[i]) for i in range(len(REL10_ORDER))},
            "post_fusion_fork_origin_in_clone": int(sp_fu_orig[10]),
        }
        del sp_src, sp_dst, sp_t, sp_st, sp_dt, sp_rel, sp_orel, arr_src, arr_dst, arr_t, arr_st, arr_dt, arr_rel, arr_orel, arr_eid, payload
        gc.collect()

    # For CADETS_E3, also compute pure R10 TEST fused active set (read-only in-memory) to audit the 4 recovered reachable GT nodes
    if dataset == "CADETS_E3":
        r10_parts = []
        for dspec in main_p["day_boundaries_et"]["test"]:
            dr_r10 = _stream_fuse_one_day(
                part_infos, int(dspec["start_ns"]), int(dspec["end_ns"]), node_types, rel_mode="R10"
            )
            if dr_r10["src"].size > 0:
                r10_parts.append(np.unique(np.concatenate([dr_r10["src"], dr_r10["dst"]])))
        test_r10_fused_active_uniq = np.unique(np.concatenate(r10_parts)) if r10_parts else np.empty(0, dtype=np.int64)

    test_raw_active_uniq = np.unique(np.concatenate(test_raw_active_parts)) if test_raw_active_parts else np.empty(0, dtype=np.int64)
    test_rel_active_uniq = np.unique(np.concatenate(test_rel_active_parts)) if test_rel_active_parts else np.empty(0, dtype=np.int64)
    gt_info = _map_gt_with_full_audit(
        dataset,
        parquet_dir,
        main_p["gt_files_rel"],
        test_fused_active_uniq,
        test_rel_active_uniq,
        test_raw_active_uniq,
        test_r10_fused_active=test_r10_fused_active_uniq,
    )
    (out_dir / "gt_neutral.json").write_text(json.dumps(gt_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "relation_audit.json").write_text(json.dumps(relation_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    assert split_summaries["train"]["max_ts_ns"] < split_summaries["val"]["min_ts_ns"]
    assert split_summaries["val"]["max_ts_ns"] < split_summaries["test"]["min_ts_ns"]

    manifest = {
        "dataset": dataset,
        "protocol_name": "mstc_phase2b_tc6_forward_v1",
        "relation_version": "R10-M",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_dir": str(parquet_dir),
        "node_info": node_info,
        "num_nodes": node_info["num_nodes"],
        "nodes_meta_tsv_gz": str(meta_tsv_gz),
        "nodes_meta_bytes": int(meta_tsv_gz.stat().st_size),
        "nodes_meta_sha256": sha256_file(meta_tsv_gz),
        "gt_neutral_sha256": sha256_file(out_dir / "gt_neutral.json"),
        "relation_audit_sha256": sha256_file(out_dir / "relation_audit.json"),
        "splits": split_summaries,
        "daily": daily_rows,
        "gt_summary": {
            "gt_unique_uuids": gt_info["gt_unique_uuids"],
            "gt_mapped": len(gt_info["gt_mapped_nids"]),
            "one_to_many_conflicts": len(gt_info["one_to_many_conflicts"]),
            "gt_in_raw_test": gt_info["gt_in_raw_test_count"],
            "gt_in_fused_test": gt_info["gt_in_fused_test_count"],
            "raw_test_active_universe": gt_info["raw_test_active_universe_size"],
            "fused_test_active_universe": gt_info["fused_test_active_universe_size"],
            "r10m_recovered_reachable_gt_count": len(gt_info["r10_vs_r10m_recovered_gt_nodes"]),
            "disposition_counts": gt_info["disposition_counts"],
        },
        "elapsed_sec": round(perf_counter() - t0, 3),
        "mem_end": _mem_stats(),
    }
    (out_dir / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"  [{dataset}] CONVERT DONE ({manifest['elapsed_sec']}s) | "
        f"GT fused={gt_info['gt_in_fused_test_count']}/{gt_info['gt_unique_uuids']} "
        f"universe={gt_info['fused_test_active_universe_size']:,} "
        f"recovered_r10m={len(gt_info['r10_vs_r10m_recovered_gt_nodes'])}",
        flush=True,
    )
    return manifest


def _audit_normalization_effects(dataset: str, cache_dir: Path, num_nodes: int) -> dict[str, Any]:
    """Quantify individual & combined impact of the 3 P3 normalizations vs P0 legacy across all entities & TRAIN."""
    import re
    import ipaddress
    from mstc.norm_trial import (
        _IPV4_MAPPED_V6_RE,
        _MULTI_SLASH_RE,
        _UNNAMED_FD_ENDPOINT_RE,
        _UNNAMED_FD_RE,
        trial_normalize_entity_text,
    )
    from mstc.semantic_normalization import (
        _normalize_file as orig_file,
        _normalize_netflow as orig_net,
        _normalize_subject as orig_subj,
        _strip_type_prefix,
        normalize_entity_text as orig_norm,
        tokenize_normalized_entity,
    )

    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
    tr_uniq, tr_cnts = np.unique(np.concatenate([tr_src, tr_dst]), return_counts=True)
    tr_node_cnt = np.zeros(num_nodes, dtype=np.int64)
    tr_node_cnt[tr_uniq] = tr_cnts

    n_changed_slash = 0
    n_changed_v4m = 0
    n_changed_ufd = 0
    n_changed_combined = 0
    n_tokens_changed = 0
    n_train_nodes_changed = 0
    tr_tpl_p0: Counter[tuple[int, str]] = Counter()
    tr_tpl_p3: Counter[tuple[int, str]] = Counter()
    all_tpl_p0: set[tuple[int, str]] = set()
    all_tpl_p3: set[tuple[int, str]] = set()

    with gzip.open(cache_dir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            nt = int(parts[1])
            raw_msg = unescape_tsv_field(parts[3])
            p0 = orig_norm(nt, raw_msg)
            p3 = trial_normalize_entity_text(nt, raw_msg)
            all_tpl_p0.add((nt, p0))
            all_tpl_p3.add((nt, p3))
            c_n = int(tr_node_cnt[nid])
            if c_n > 0:
                tr_tpl_p0[(nt, p0)] += c_n
                tr_tpl_p3[(nt, p3)] += c_n
            if p0 != p3:
                n_changed_combined += 1
                if c_n > 0:
                    n_train_nodes_changed += 1
                if tokenize_normalized_entity(nt, p0) != tokenize_normalized_entity(nt, p3):
                    n_tokens_changed += 1
                if nt in (0, 1):
                    n_changed_slash += 1
                else:
                    body = _strip_type_prefix(raw_msg, "netflow")
                    if "::ffff:" in body.lower():
                        n_changed_v4m += 1
                    if "<unnamed" in body.lower():
                        n_changed_ufd += 1

    hub_p0 = sum(1 for (nt, _), c in tr_tpl_p0.items() if nt in (1, 2) and c > 1000)
    hub_p3 = sum(1 for (nt, _), c in tr_tpl_p3.items() if nt in (1, 2) and c > 1000)
    return {
        "dataset": dataset,
        "num_nodes": int(num_nodes),
        "changed_nodes_slash_rule": int(n_changed_slash),
        "changed_nodes_ipv4_mapped_v6_rule": int(n_changed_v4m),
        "changed_nodes_unnamed_fd_rule": int(n_changed_ufd),
        "changed_nodes_combined_p3": int(n_changed_combined),
        "changed_train_nodes_combined_p3": int(n_train_nodes_changed),
        "changed_tokens_nodes_combined_p3": int(n_tokens_changed),
        "all_unique_templates_p0": len(all_tpl_p0),
        "all_unique_templates_p3": len(all_tpl_p3),
        "train_unique_templates_p0": len(tr_tpl_p0),
        "train_unique_templates_p3": len(tr_tpl_p3),
        "train_passive_freq_hub_templates_p0": int(hub_p0),
        "train_passive_freq_hub_templates_p3": int(hub_p3),
    }


def _run_c64_sampling_coverage(
    cache_dir: Path,
    num_nodes: int,
    tau_short_ns: int,
    tau_medium_ns: int,
) -> dict[str, Any]:
    """Measure true C=64 visible history, 3-scale non-empty rates, and no-history rates at bs=1024 & bs=2048."""
    from mstc.stage35_native_loader import load_native

    lib = load_native()
    cap = 64
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    def _run_splits(splits: tuple[str, ...], bs: int) -> dict[str, Any]:
        ts_ring = np.zeros(num_nodes * cap, dtype=np.int64)
        eid_ring = np.zeros(num_nodes * cap, dtype=np.int64)
        ring_head = np.zeros(num_nodes, dtype=np.int32)
        ring_cnt = np.zeros(num_nodes, dtype=np.int32)
        per_split: dict[str, Any] = {}
        for sp in splits:
            with np.load(cache_dir / f"compact_{sp}.npz") as d:
                src = np.ascontiguousarray(d["src"], dtype=np.int64)
                dst = np.ascontiguousarray(d["dst"], dtype=np.int64)
                t_ns = np.ascontiguousarray(d["t"], dtype=np.int64)
                eid = np.ascontiguousarray(d["event_index"], dtype=np.int64)
            stats = np.zeros(48, dtype=np.int64)
            rc = lib.simulate_multiscale_c64_exact(
                int(num_nodes), cap, int(bs),
                int(tau_short_ns), int(tau_medium_ns),
                8, 8, 8,
                int(src.size),
                src.ctypes.data_as(c_i64_p),
                dst.ctypes.data_as(c_i64_p),
                t_ns.ctypes.data_as(c_i64_p),
                eid.ctypes.data_as(c_i64_p),
                ts_ring.ctypes.data_as(c_i64_p),
                eid_ring.ctypes.data_as(c_i64_p),
                ring_head.ctypes.data_as(c_i32_p),
                ring_cnt.ctypes.data_as(c_i32_p),
                stats.ctypes.data_as(c_i64_p),
                0,
                None,
            )
            if rc != 0:
                raise RuntimeError(f"simulate_multiscale_c64_exact failed with rc={rc}")
            st_s = stats[:24]
            st_d = stats[24:]
            tot_q = int(st_s[0] + st_d[0])
            vis_q = int(st_s[1] + st_d[1])
            no_hist_q = int(st_s[2] + st_d[2])
            per_split[sp] = {
                "batch_size": int(bs),
                "events": int(src.size),
                "endpoint_queries": tot_q,
                "no_history_rate": round(no_hist_q / max(tot_q, 1), 6),
                "visible_history_rate": round(vis_q / max(tot_q, 1), 6),
                "short_non_empty_rate_all": round(int(st_s[4] + st_d[4]) / max(tot_q, 1), 6),
                "medium_non_empty_rate_all": round(int(st_s[5] + st_d[5]) / max(tot_q, 1), 6),
                "long_non_empty_rate_all": round(int(st_s[6] + st_d[6]) / max(tot_q, 1), 6),
                "short_non_empty_rate_vis": round(int(st_s[4] + st_d[4]) / max(vis_q, 1), 6),
                "medium_non_empty_rate_vis": round(int(st_s[5] + st_d[5]) / max(vis_q, 1), 6),
                "long_non_empty_rate_vis": round(int(st_s[6] + st_d[6]) / max(vis_q, 1), 6),
                "ev_both_cold_rate": round(int(st_s[20]) / max(int(src.size), 1), 6),
                "ev_asym_1warm_rate": round(int(st_s[21]) / max(int(src.size), 1), 6),
                "ev_both_warm_rate": round(int(st_s[22]) / max(int(src.size), 1), 6),
            }
        del ts_ring, eid_ring, ring_head, ring_cnt
        gc.collect()
        return per_split

    return {
        "train_bs_1024": _run_splits(("train",), 1024)["train"],
        "eval_continuous_bs_2048": _run_splits(("train", "val", "test"), 2048),
    }


def _build_features_one_dataset_p3(dataset: str, out_root: Path) -> dict[str, Any]:
    from mstc.phase2_semantic import SemanticPrototypeClusterer, compute_smoothed_triplet_weights
    from mstc.stage35_native_loader import native_compute_train_gaps_ns
    from mstc.tc6_protocol import build_phase2_features_from_neutral
    from mstc.time_gap import TimeGapStatistics
    from mstc.time_gap_stage35 import fit_qorig_and_qpos_from_gaps

    t0 = perf_counter()
    cdir = out_root / dataset
    print(f"\n[P3 FEATURES] Building {dataset} in {cdir} ...", flush=True)

    # 1. Build P3 normalized 67-dim features, templates, vocab, TRAIN template counts
    feat_mf = build_phase2_features_from_neutral(
        dataset,
        cdir,
        emb_dim=64,
        seed=0,
        w2v_epochs=20,
        w2v_window=5,
        w2v_workers=1,
        save_redundant_node_w2v=False,
        normalization_mode="p3_v1",
    )
    num_nodes = int(feat_mf["num_nodes"])

    # 2. Audit individual & combined normalization effects (P0 vs P3)
    norm_audit = _audit_normalization_effects(dataset, cdir, num_nodes)
    (cdir / "p3_ablation_audit.json").write_text(
        json.dumps(norm_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3. Compute TRAIN-only Qpos from P3 fused TRAIN consecutive strictly positive gaps
    with np.load(cdir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
        tr_t = tr["t"].astype(np.int64, copy=False)
        tr_st = tr["src_type"].astype(np.int8, copy=False)
        tr_dt = tr["dst_type"].astype(np.int8, copy=False)
        tr_rel = tr["edge_type_index"].astype(np.int8, copy=False)

    gaps_ns, gap_diag = native_compute_train_gaps_ns(num_nodes, tr_src, tr_dst, tr_t)
    specs = fit_qorig_and_qpos_from_gaps(gaps_ns, quantiles=(0.5, 0.9, 0.99))
    qpos = specs["Qpos"]
    qorig = specs["Qorig"]

    # Also compute log1p time-bucket boundaries on all TRAIN gaps for TimeGapStatistics schema compat
    all_log1p = np.log1p(gaps_ns.astype(np.float64) / 1e9)
    all_log1p.sort()
    tb_q = [0.2, 0.4, 0.6, 0.8]
    from mstc.time_gap_stage35 import linear_quantile_from_sorted
    tb_bounds = [linear_quantile_from_sorted(all_log1p, q) for q in tb_q] if all_log1p.size > 0 else [0.0, 0.0, 0.0, 0.0]

    assert qpos.tau_short_ns is not None and qpos.tau_medium_ns is not None and qpos.tau_extreme_ns is not None, (
        f"{dataset}: Qpos degenerate empty positive gaps: {qpos}"
    )
    ts_payload = {
        "dataset": dataset,
        "protocol_mode": "Qpos_P3_R10M",
        "raw_unit": "seconds",
        "time_bucket_space": "log1p_seconds",
        "scale_quantiles": [0.5, 0.9, 0.99],
        "scale_boundaries_ns": [int(qpos.tau_short_ns), int(qpos.tau_medium_ns), int(qpos.tau_extreme_ns)],
        "scale_boundaries_seconds": [
            float(qpos.tau_short_ns) / 1e9,
            float(qpos.tau_medium_ns) / 1e9,
            float(qpos.tau_extreme_ns) / 1e9,
        ],
        "time_bucket_quantiles": tb_q,
        "time_bucket_boundaries_log1p": tb_bounds,
        "qpos_spec": qpos.to_dict(),
        "qorig_spec": qorig.to_dict(),
        "qpos_next_distinct_spec": specs["Qpos_next_distinct"].to_dict() if "Qpos_next_distinct" in specs else None,
        "gap_diagnostics": {
            **gap_diag,
            "zero_gap_rate": round(gap_diag["n_zero_gaps"] / max(gap_diag["n_total_gaps"], 1), 6),
        },
        "usage_note": {
            "Q50_tau_short_ns": "upper bound of short scale (0 < delta <= tau_short_ns)",
            "Q90_tau_medium_ns": "upper bound of medium scale (tau_short_ns < delta <= tau_medium_ns); long scale is delta > tau_medium_ns",
            "Q99_tau_extreme_ns": "diagnostics-only (NOT used as hard upper cutoff in MultiScaleNeighborLoader)",
        },
    }
    ts_path = cdir / "time_statistics.json"
    ts_path.write_text(json.dumps(ts_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Verify TimeGapStatistics.load roundtrip exactness
    tgs_rt = TimeGapStatistics.load(str(ts_path))
    assert tgs_rt.scale_boundaries_ns == [int(qpos.tau_short_ns), int(qpos.tau_medium_ns), int(qpos.tau_extreme_ns)]
    del gaps_ns, all_log1p
    gc.collect()

    # 4. Exact C=64 multi-scale sampling coverage at bs=1024 & bs=2048
    cov = _run_c64_sampling_coverage(cdir, num_nodes, int(qpos.tau_short_ns), int(qpos.tau_medium_ns))
    cov_path = cdir / "sampling_coverage.json"
    cov_path.write_text(json.dumps(cov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. TRAIN-only SemanticPrototypeClusterer (64/128/64, random_state=0, n_init=10) + triplet_weights
    triplet_weights, triplet_counts = compute_smoothed_triplet_weights(
        tr_st, tr_rel, tr_dt, power=0.5, clip_min=0.25, clip_max=5.0, smoothing=100.0
    )
    node_features = np.load(cdir / "node_features.npy")
    node_types = np.load(cdir / "node_types.npy")
    train_unique_nodes = np.unique(np.concatenate([tr_src, tr_dst]))
    clusterer = SemanticPrototypeClusterer(
        clusters_per_type={0: 64, 1: 128, 2: 64},
        batch_size=4096,
        random_state=0,
        n_init=10,
        use_w2v_slice_only=True,
    ).fit(train_unique_nodes, node_features, node_types)
    clusters = clusterer.assign(node_features, node_types)
    del node_features
    gc.collect()

    clusterer_path = cdir / "clusterer.json"
    clusterer_path.write_text(json.dumps(clusterer.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    clusters_path = cdir / "node_clusters.npy"
    np.save(clusters_path, clusters.astype(np.int64))
    tw_path = cdir / "triplet_weights.npy"
    tc_path = cdir / "triplet_counts.npy"
    np.save(tw_path, triplet_weights)
    np.save(tc_path, triplet_counts)

    # 6. Update cache_manifest.json with ALL hashes and P3 metadata
    mf_path = cdir / "cache_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["p3_version"] = "mstc_phase2b_tc6_p3_g11_v1"
    mf["relation_version"] = "R10-M"
    mf["normalization_mode"] = "p3_v1"
    mf["time_gap_mode"] = "Qpos"
    mf["qpos_boundaries_ns"] = {
        "tau_short_ns": int(qpos.tau_short_ns),
        "tau_medium_ns": int(qpos.tau_medium_ns),
        "tau_extreme_ns": int(qpos.tau_extreme_ns),
        "status": qpos.status,
        "effective_scales": qpos.effective_scales,
        "zero_gap_rate": ts_payload["gap_diagnostics"]["zero_gap_rate"],
    }
    mf["clusterer_actual_counts"] = {
        "requested": {"subject": 64, "file": 128, "netflow": 64},
        "actual": {
            "subject": int(clusterer.type_counts[0]),
            "file": int(clusterer.type_counts[1]),
            "netflow": int(clusterer.type_counts[2]),
        },
        "fit_node_counts": {
            "subject": int(clusterer.fit_counts[0]),
            "file": int(clusterer.fit_counts[1]),
            "netflow": int(clusterer.fit_counts[2]),
        },
        "total_clusters": int(clusterer.total_clusters),
        "random_state": 0,
        "n_init": 10,
    }
    mf["sha256"].update({
        "time_statistics.json": sha256_file(ts_path),
        "sampling_coverage.json": sha256_file(cov_path),
        "clusterer.json": sha256_file(clusterer_path),
        "node_clusters.npy": sha256_file(clusters_path),
        "triplet_weights.npy": sha256_file(tw_path),
        "triplet_counts.npy": sha256_file(tc_path),
        "p3_ablation_audit.json": sha256_file(cdir / "p3_ablation_audit.json"),
        "gt_neutral.json": sha256_file(cdir / "gt_neutral.json"),
        "conversion_manifest.json": sha256_file(cdir / "conversion_manifest.json"),
    })
    mf["features_total_seconds"] = round(perf_counter() - t0, 3)
    mf["mem_end"] = _mem_stats()
    mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"  [{dataset}] FEATURES DONE ({mf['features_total_seconds']}s) | "
        f"Qpos=({qpos.tau_short_ns/1e9:.3f}s, {qpos.tau_medium_ns/1e9:.3f}s, {qpos.tau_extreme_ns/1e9:.3f}s) "
        f"zero_gap={100*ts_payload['gap_diagnostics']['zero_gap_rate']:.2f}% | "
        f"clusters={clusterer.type_counts} | norm_changed={norm_audit['changed_nodes_combined_p3']:,}",
        flush=True,
    )
    return mf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 6-dataset DARPA TC P3 caches.")
    parser.add_argument("--phase", required=True, choices=["convert", "features"])
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--splits-json", type=Path, default=DEFAULT_PREFLIGHT_SPLITS)
    parser.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS))
    args = parser.parse_args()

    args.cache_root.mkdir(parents=True, exist_ok=True)
    proto = load_protocol(args.splits_json)

    summaries: dict[str, Any] = {}
    for ds in args.datasets:
        if ds not in proto["datasets"]:
            raise ValueError(f"Unknown dataset {ds!r}")
        if args.phase == "convert":
            summaries[ds] = _convert_one_dataset_p3(ds, proto["datasets"][ds], args.cache_root)
        else:
            summaries[ds] = _build_features_one_dataset_p3(ds, args.cache_root)

    out_summary = args.cache_root / f"phase_{args.phase}_summary.json"
    out_summary.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[build_tc6_p3_caches --phase {args.phase}] ALL DONE -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
