"""Native event windows and context needed by the detection branch."""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

DATA_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_inv_v2")
TMP_DIR = DATA_ROOT / "tmp"
CACHE_DIR = DATA_ROOT / "cache"
LOGS_DIR = DATA_ROOT / "logs"
for _d in (DATA_ROOT, TMP_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
from types import SimpleNamespace
import duckdb
from s2_score_provider import verify_and_build_s2_alignment
import numpy as np

REPO = (Path(__file__).resolve().parents[3])
P1_VS_9G_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
from src.recon.contracts import WINDOW_NS_DEFAULT, Anchor, Budget, TemporalGraph, TrainBgStats  # noqa: E402
from src.recon.data_loader import (  # noqa: E402
    DEFAULT_RESOLVED_SPLITS,
    R10M_OPS,
    REL10_ORDER,
    build_or_load_dataset_bundle,
)
TICK_NS = WINDOW_NS_DEFAULT  # 900_000_000_000 ns = 15 min

@dataclass
class ValRawEvents:
    """Native unique-timestamp VAL events strictly aligned to `events_val.npz` row indices `val_eid`."""

    dataset: str
    src: np.ndarray       # int32[M]
    dst: np.ndarray       # int32[M]
    rel: np.ndarray       # int8[M]
    ts: np.ndarray        # int64[M]
    val_eid: np.ndarray   # int32[M], exact index into events_val.npz & val_S2_mean.npy!
    rid: np.ndarray       # int64[M], unique monotonically assigned ID 0..M-1


def _build_or_load_val_raw_events(
    ds: str,
    val_ev: dict[str, np.ndarray],
    *,
    force_rebuild: bool = False,
) -> ValRawEvents:
    """Build or load native unique-timestamp VAL events 1-to-1 aligned to `events_val.npz` row indices."""
    ds_u = ds.upper()
    cdir = CACHE_DIR / ds_u
    cdir.mkdir(parents=True, exist_ok=True)
    npz_p = cdir / "val_raw_aligned_v1.npz"
    meta_p = cdir / "val_raw_aligned_v1.json"

    if (not force_rebuild) and npz_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("version") == "thesis_inv_v2_val_raw_v1" and int(meta.get("n_val_agg", -1)) == int(val_ev["src"].size):
            with np.load(npz_p, allow_pickle=False) as z:
                src = np.ascontiguousarray(z["src"], dtype=np.int32)
                dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
                rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
                ts = np.ascontiguousarray(z["ts"], dtype=np.int64)
                val_eid = np.ascontiguousarray(z["val_eid"], dtype=np.int32)
            return ValRawEvents(
                dataset=ds_u, src=src, dst=dst, rel=rel, ts=ts,
                val_eid=val_eid, rid=np.arange(src.size, dtype=np.int64),
            )

    t0 = perf_counter()
    proto = json.loads(Path(DEFAULT_RESOLVED_SPLITS).read_text(encoding="utf-8"))
    ds_proto = proto["datasets"][ds_u]["main"]
    pdir = Path(ds_proto["parquet_dir"])
    raw_mf = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    va_bounds = ds_proto["day_boundaries_et"]["val"]
    va_cond = " OR ".join(f"(ts > {int(d['start_ns'])} AND ts < {int(d['end_ns'])})" for d in va_bounds)

    rel_case = (
        "CASE operation "
        + " ".join(f"WHEN '{r}' THEN {i}" for i, r in enumerate(REL10_ORDER))
        + " WHEN 'EVENT_FORK' THEN 9 END"
    )
    rel_sql = ", ".join(f"'{r}'" for r in R10M_OPS)
    ev_paths = [str(pdir / "event_table" / fn) for fn in raw_mf["tables"]["event_table"]["files"]]
    ev_flist = ", ".join("'" + p.replace("'", "''") + "'" for p in ev_paths)

    duck_tmp = TMP_DIR / f"duck_va_{ds_u}"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{str(duck_tmp)}';")
    con.execute("SET threads=8;")
    con.execute("SET memory_limit='48GB';")

    try:
        tbl = con.execute(f"""
            WITH raw AS (
                SELECT
                    CAST(src_index_id AS INTEGER) AS src,
                    CAST(dst_index_id AS INTEGER) AS dst,
                    CAST({rel_case} AS TINYINT) AS rel,
                    CAST(timestamp_rec AS BIGINT) AS ts
                FROM read_parquet([{ev_flist}])
                WHERE src_index_id != dst_index_id
                  AND operation IN ({rel_sql})
                  AND ({va_cond})
            )
            SELECT DISTINCT
                ts // {int(TICK_NS)} AS bkt,
                src, dst, rel, ts
            FROM raw
            ORDER BY bkt, src, dst, rel, ts;
        """).to_arrow_table()
        bkt_a = tbl["bkt"].to_numpy(zero_copy_only=False).astype(np.int64)
        s_a = tbl["src"].to_numpy(zero_copy_only=False).astype(np.int32)
        d_a = tbl["dst"].to_numpy(zero_copy_only=False).astype(np.int32)
        r_a = tbl["rel"].to_numpy(zero_copy_only=False).astype(np.int8)
        t_a = tbl["ts"].to_numpy(zero_copy_only=False).astype(np.int64)
        del tbl
    finally:
        con.close()

    # Exact alignment to events_val.npz rows via canonical lexsort on (t_first, t_last, src, dst, rel)!
    n_raw = int(bkt_a.size)
    if n_raw == 0:
        val_eid = np.empty(0, dtype=np.int32)
    else:
        chg = np.empty(n_raw, dtype=bool)
        chg[0] = True
        chg[1:] = (
            (bkt_a[1:] != bkt_a[:-1])
            | (s_a[1:] != s_a[:-1])
            | (d_a[1:] != d_a[:-1])
            | (r_a[1:] != r_a[:-1])
        )
        starts = np.flatnonzero(chg).astype(np.int64)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n_raw
        lens = ends - starts

        g_src = s_a[starts]
        g_dst = d_a[starts]
        g_rel = r_a[starts]
        g_tf = t_a[starts]
        g_tl = t_a[ends - 1]
        assert g_src.size == val_ev["src"].size, f"{ds_u}: VAL agg mismatch {g_src.size} vs {val_ev['src'].size}"

        ord_g = np.lexsort((g_rel, g_dst, g_src, g_tl, g_tf))
        ord_v = np.lexsort((val_ev["rel"], val_ev["dst"], val_ev["src"], val_ev["t_last"], val_ev["t_first"]))
        assert np.array_equal(g_src[ord_g], val_ev["src"][ord_v]), f"{ds_u}: VAL src mismatch!"
        assert np.array_equal(g_dst[ord_g], val_ev["dst"][ord_v]), f"{ds_u}: VAL dst mismatch!"
        assert np.array_equal(g_rel[ord_g], val_ev["rel"][ord_v]), f"{ds_u}: VAL rel mismatch!"
        assert np.array_equal(g_tf[ord_g], val_ev["t_first"][ord_v]), f"{ds_u}: VAL tf mismatch!"
        assert np.array_equal(g_tl[ord_g], val_ev["t_last"][ord_v]), f"{ds_u}: VAL tl mismatch!"

        # grp_to_veid[grp_idx] = exact row index in events_val.npz
        grp_to_veid = np.empty(g_src.size, dtype=np.int32)
        grp_to_veid[ord_g] = ord_v.astype(np.int32)
        val_eid = np.ascontiguousarray(np.repeat(grp_to_veid, lens), dtype=np.int32)
        del bkt_a, chg, starts, ends, lens, g_src, g_dst, g_rel, g_tf, g_tl, ord_g, ord_v, grp_to_veid

    np.savez_compressed(npz_p, src=s_a, dst=d_a, rel=r_a, ts=t_a, val_eid=val_eid)
    build_sec = round(perf_counter() - t0, 3)
    meta = {
        "version": "thesis_inv_v2_val_raw_v1",
        "dataset": ds_u,
        "n_val_agg": int(val_ev["src"].size),
        "n_val_raw_uniq": int(s_a.size),
        "build_sec": build_sec,
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[VAL-RAW {ds_u:13s}] built in {build_sec}s | agg={val_ev['src'].size:,} raw_uniq={s_a.size:,}", flush=True)
    return ValRawEvents(
        dataset=ds_u, src=s_a, dst=d_a, rel=r_a, ts=t_a,
        val_eid=val_eid, rid=np.arange(s_a.size, dtype=np.int64),
    )


def _compute_subject_f3_map_from_raw(
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    ts: np.ndarray,
    node_types: np.ndarray,
    *,
    span_ns: int = WINDOW_NS_DEFAULT,
) -> dict[tuple[int, int], int]:
    """Compute exact f3 map `(subject_nid, win_tick) -> distinct (in_rel, in_pt, out_rel, out_pt)` count
    over native unique-timestamp events (identical algorithm for VAL and TEST!)."""
    from inv_kernels import compute_f3_fast

    if src.size == 0:
        return {}
    # Only keep events where dst is a subject (incoming to subject) or src is a subject (outgoing from subject)
    m_in = (node_types[dst] == 0)
    m_out = (node_types[src] == 0)

    c_in = dst[m_in]
    p_in = src[m_in]
    t_in = ts[m_in]
    k_in = (rel[m_in].astype(np.int8) * 3 + node_types[p_in].astype(np.int8)).astype(np.int8)
    w_in = (t_in // int(TICK_NS)).astype(np.int64)

    c_out = src[m_out]
    p_out = dst[m_out]
    t_out = ts[m_out]
    k_out = (rel[m_out].astype(np.int8) * 3 + node_types[p_out].astype(np.int8)).astype(np.int8)
    w_out = (t_out // int(TICK_NS)).astype(np.int64)

    # Filter to subjects that have BOTH incoming and outgoing events (otherwise f3 == 0!)
    if c_in.size == 0 or c_out.size == 0:
        return {}
    # Fast bitmask over num_nodes
    n_nodes = int(node_types.size)
    has_i = np.zeros(n_nodes, dtype=bool)
    has_o = np.zeros(n_nodes, dtype=bool)
    has_i[c_in] = True
    has_o[c_out] = True
    both = has_i & has_o
    del has_i, has_o
    if not np.any(both):
        return {}

    fi = both[c_in]
    fo = both[c_out]
    centers = np.concatenate([c_in[fi], c_out[fo]])
    ts_all = np.concatenate([t_in[fi], t_out[fo]])
    peers = np.concatenate([p_in[fi], p_out[fo]])
    k30 = np.concatenate([k_in[fi], k_out[fo]])
    wins = np.concatenate([w_in[fi], w_out[fo]])
    inc = np.concatenate([
        np.ones(int(np.sum(fi)), dtype=np.int8),
        np.zeros(int(np.sum(fo)), dtype=np.int8),
    ])
    del c_in, p_in, t_in, k_in, w_in, c_out, p_out, t_out, k_out, w_out, fi, fo, both

    # Sort by (center, ts) — incoming/outgoing order within same ts doesn't matter because kernel queries out before ingesting in!
    ord_i = np.lexsort((ts_all, centers))
    oc, ow, of = compute_f3_fast(
        centers[ord_i], ts_all[ord_i], peers[ord_i], inc[ord_i], k30[ord_i], wins[ord_i], span_ns=span_ns
    )
    del centers, ts_all, peers, k30, wins, inc, ord_i
    return {(int(c), int(w)): int(v) for c, w, v in zip(oc.tolist(), ow.tolist(), of.tolist())}


def _build_or_load_f3_maps(
    ds: str,
    graph: TemporalGraph,
    val_raw: ValRawEvents,
    *,
    force_rebuild: bool = False,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    ds_u = ds.upper()
    cdir = CACHE_DIR / ds_u
    cdir.mkdir(parents=True, exist_ok=True)
    npz_p = cdir / "f3_maps_v1.npz"
    if (not force_rebuild) and npz_p.exists():
        with np.load(npz_p, allow_pickle=False) as z:
            val_m = {(int(c), int(w)): int(v) for c, w, v in zip(z["vc"].tolist(), z["vw"].tolist(), z["vf"].tolist())}
            test_m = {(int(c), int(w)): int(v) for c, w, v in zip(z["tc"].tolist(), z["tw"].tolist(), z["tf"].tolist())}
        return val_m, test_m

    t0 = perf_counter()
    val_m = _compute_subject_f3_map_from_raw(
        val_raw.src, val_raw.dst, val_raw.rel, val_raw.ts, graph.node_types
    )
    # Build TEST raw arrays directly from TemporalGraph CSR (zero DuckDB needed!)
    lens = np.diff(graph.raw_ts_ptr)
    te_src = np.repeat(graph.src, lens)
    te_dst = np.repeat(graph.dst, lens)
    te_rel = np.repeat(graph.rel, lens)
    test_m = _compute_subject_f3_map_from_raw(
        te_src, te_dst, te_rel, graph.raw_ts_vals, graph.node_types
    )
    del lens, te_src, te_dst, te_rel
    gc.collect()

    vc = np.array([k[0] for k in val_m.keys()], dtype=np.int32)
    vw = np.array([k[1] for k in val_m.keys()], dtype=np.int64)
    vf = np.array(list(val_m.values()), dtype=np.int32)
    tc = np.array([k[0] for k in test_m.keys()], dtype=np.int32)
    tw = np.array([k[1] for k in test_m.keys()], dtype=np.int64)
    tf_a = np.array(list(test_m.values()), dtype=np.int32)
    np.savez_compressed(npz_p, vc=vc, vw=vw, vf=vf, tc=tc, tw=tw, tf=tf_a)
    print(f"[F3-MAPS {ds_u:13s}] built in {perf_counter()-t0:.2f}s | val_nz={len(val_m):,} test_nz={len(test_m):,}", flush=True)
    return val_m, test_m


def _build_train_subj_seen_fams(
    ds: str,
    node_types: np.ndarray,
    node_cat_id: np.ndarray,
    val_ev: dict[str, np.ndarray],
    test_ev: dict[str, np.ndarray],
) -> tuple[dict[int, set[int]], np.ndarray]:
    """From strictly-TRAIN events:
      1) compute `train_cat_seen[cat_id]` boolean mask,
      2) for subjects active in BOTH TRAIN and (VAL or TEST), record their TRAIN-seen peer `node_cat_id`s."""
    vt_nodes = np.unique(np.concatenate([val_ev["src"], val_ev["dst"], test_ev["src"], test_ev["dst"]]))
    vt_sub_mask = np.zeros(node_types.size, dtype=bool)
    vt_sub_mask[vt_nodes[node_types[vt_nodes] == 0]] = True

    num_cats = int(node_cat_id.max()) + 1
    train_cat_seen = np.zeros(num_cats, dtype=bool)

    tr_p = P1_VS_9G_ROOT / "cache" / ds.upper() / "events_train.npz"
    with np.load(tr_p, allow_pickle=False) as z:
        tr_s = z["src"]
        tr_d = z["dst"]
        train_cat_seen[node_cat_id[tr_s]] = True
        train_cat_seen[node_cat_id[tr_d]] = True
        ms = vt_sub_mask[tr_s]
        md = vt_sub_mask[tr_d]
        out: dict[int, set[int]] = defaultdict(set)
        if np.any(ms):
            for s_n, p_c in zip(tr_s[ms].tolist(), node_cat_id[tr_d[ms]].tolist()):
                out[s_n].add(p_c)
        if np.any(md):
            for s_n, p_c in zip(tr_d[md].tolist(), node_cat_id[tr_s[md]].tolist()):
                out[s_n].add(p_c)
    return dict(out), train_cat_seen


def load_dataset_context(ds: str):
    """Load ALL strictly label-free dataset structures ONCE per dataset."""
    t0 = perf_counter()
    ds_u = ds.upper()
    duck_tmp = TMP_DIR / f"duck_{ds_u}"
    duck_tmp.mkdir(parents=True, exist_ok=True)

    graph, base_bg = build_or_load_dataset_bundle(
        ds_u, cache_dir=CACHE_DIR, duckdb_tmp_dir=duck_tmp
    )
    s2_align = verify_and_build_s2_alignment(ds_u, graph)
    p1_cdir = P1_VS_9G_ROOT / "cache" / ds_u
    with np.load(p1_cdir / "node_meta.npz", allow_pickle=False) as nm:
        node_gamma = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
        p1_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        assert np.array_equal(nm["node_types"], graph.node_types), f"{ds_u}: node_types mismatch!"
        assert np.array_equal(nm["node_tpl_id"], graph.node_tpl_id), f"{ds_u}: node_tpl_id mismatch!"

    with np.load(p1_cdir / "events_val.npz", allow_pickle=False) as z:
        val_ev = {k: np.ascontiguousarray(z[k]) for k in ("src", "dst", "rel", "t_first", "t_last", "count")}
    with np.load(p1_cdir / "events_test.npz", allow_pickle=False) as z:
        test_ev = {k: np.ascontiguousarray(z[k]) for k in ("src", "dst", "rel", "t_first", "t_last", "count")}

    train_subj_seen_fams, train_cat_seen = _build_train_subj_seen_fams(
        ds_u, graph.node_types, graph.node_cat_id, val_ev, test_ev
    )
    node_fam_id = np.where(train_cat_seen[graph.node_cat_id], graph.node_cat_id, -1).astype(np.int32)

    val_raw = _build_or_load_val_raw_events(ds_u, val_ev)
    val_f3_map, test_f3_map = _build_or_load_f3_maps(ds_u, graph, val_raw)
    return SimpleNamespace(graph=graph, s2_align=s2_align, node_gamma=node_gamma,
        p1_node_role_id=p1_role_id, val_ev=val_ev, test_ev=test_ev,
        train_subj_seen_fams=train_subj_seen_fams, val_f3_map=val_f3_map, test_f3_map=test_f3_map)
