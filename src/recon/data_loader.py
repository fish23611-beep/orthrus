"""Label-free DuckDB loader building TemporalGraph + TrainBgStats directly from raw Parquet.

STRICT PROTOCOL & ZERO-LEAKAGE GUARANTEES:
  - Uses TC6 R10-M protocol (resolved_splits.json exact EDT strict day boundaries,
    src != dst, EVENT_FORK -> EVENT_CLONE=9).
  - Reuses src/paper2/schema.py cross-OS static normalization directly (NO custom dataset hacks).
  - TrainBgStats is computed STRICTLY on TRAIN split only (ZERO VAL/TEST/GT access).
  - TemporalGraph retains exact sorted unique raw nanosecond timestamps for every interval edge.
  - Strictly read-only on frozen Parquet and resolved_splits.json.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import duckdb
import numpy as np

from .contracts import WINDOW_NS_DEFAULT, TemporalGraph, TrainBgStats

REPO_ROOT = (Path(__file__).resolve().parents[2])
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from paper2.schema import (  # noqa: E402
    clean_raw_attr,
    extract_actor_role,
    extract_peer_category_cross_os,
    format_subject_raw,
    normalize_entity_text_cross_os,
)

REL10_ORDER: tuple[str, ...] = (
    "EVENT_CONNECT",    # 0
    "EVENT_EXECUTE",    # 1
    "EVENT_OPEN",       # 2
    "EVENT_READ",       # 3
    "EVENT_RECVFROM",   # 4
    "EVENT_RECVMSG",    # 5
    "EVENT_SENDMSG",    # 6
    "EVENT_SENDTO",     # 7
    "EVENT_WRITE",      # 8
    "EVENT_CLONE",      # 9
)
R10M_OPS: tuple[str, ...] = REL10_ORDER + ("EVENT_FORK",)

DEFAULT_RESOLVED_SPLITS = REPO_ROOT / "experiments/stage9g/phase2b_tc6_v1/preflight/20261218_160900_tc6_preflight_v1/resolved_splits.json"


def _compute_unique_neighbor_degrees(src: np.ndarray, dst: np.ndarray, num_nodes: int) -> np.ndarray:
    if src.size == 0:
        return np.zeros(num_nodes, dtype=np.int32)
    u = np.minimum(src, dst).astype(np.int64)
    v = np.maximum(src, dst).astype(np.int64)
    pairs = np.unique((u << 32) | v)
    a = (pairs >> 32).astype(np.int32)
    b = (pairs & 0xFFFFFFFF).astype(np.int32)
    deg = np.bincount(a, minlength=num_nodes) + np.bincount(b, minlength=num_nodes)
    return deg.astype(np.int32, copy=False)


def build_or_load_dataset_bundle(
    dataset: str,
    *,
    cache_dir: str | Path,
    duckdb_tmp_dir: str | Path,
    resolved_splits_path: str | Path = DEFAULT_RESOLVED_SPLITS,
    window_ns: int = WINDOW_NS_DEFAULT,
    threads: int = 4,
    memory_gb: int = 12,
    force_rebuild: bool = False,
) -> tuple[TemporalGraph, TrainBgStats]:
    """Build or load cached label-free (TemporalGraph, TrainBgStats) for dataset (e.g. CLEARSCOPE_E3)."""
    ds_u = dataset.upper()
    cdir = Path(cache_dir) / ds_u
    cdir.mkdir(parents=True, exist_ok=True)
    tg_path = cdir / "temporal_graph.npz"
    bg_path = cdir / "train_bg_stats.npz"
    meta_path = cdir / "bundle_meta.json"

    if not force_rebuild and tg_path.exists() and bg_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == "recon_label_free_bundle_v1" and int(meta.get("window_ns", -1)) == int(window_ns):
            return _load_cached_bundle(ds_u, tg_path, bg_path, meta)

    t0 = perf_counter()
    proto = json.loads(Path(resolved_splits_path).read_text(encoding="utf-8"))
    if ds_u not in proto["datasets"]:
        raise ValueError(f"Unknown dataset {ds_u!r}; expected one of {sorted(proto['datasets'])}")
    ds_proto = proto["datasets"][ds_u]["main"]
    pdir = Path(ds_proto["parquet_dir"])
    raw_mf = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))

    duck_tmp = Path(duckdb_tmp_dir)
    duck_tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{str(duck_tmp)}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute(f"SET memory_limit='{int(memory_gb)}GB';")

    try:
        # Register read-only Parquet views
        for tbl in ("subject_node_table", "file_node_table", "netflow_node_table"):
            t_paths = [str(pdir / tbl / fn) for fn in raw_mf["tables"][tbl]["files"]]
            flist = ", ".join("'" + p.replace("'", "''") + "'" for p in t_paths)
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet([{flist}]);")

        ev_paths = [str(pdir / "event_table" / fn) for fn in raw_mf["tables"]["event_table"]["files"]]
        ev_flist = ", ".join("'" + p.replace("'", "''") + "'" for p in ev_paths)
        con.execute(f"""
            CREATE OR REPLACE VIEW raw_events AS
            SELECT
                CAST(src_index_id AS INTEGER) AS src,
                CAST(dst_index_id AS INTEGER) AS dst,
                operation,
                CAST(timestamp_rec AS BIGINT) AS ts
            FROM read_parquet([{ev_flist}]);
        """)

        # 1. Load nodes & apply src/paper2/schema.py normalization
        num_nodes = int(con.execute("""
            SELECT MAX(mx) FROM (
                SELECT MAX(index_id) AS mx FROM subject_node_table
                UNION ALL SELECT MAX(index_id) AS mx FROM file_node_table
                UNION ALL SELECT MAX(index_id) AS mx FROM netflow_node_table
            );
        """).fetchone()[0]) + 1

        node_types = np.full(num_nodes, -1, dtype=np.int8)
        node_tpl_id = np.full(num_nodes, -1, dtype=np.int32)
        node_role_id = np.full(num_nodes, -1, dtype=np.int32)
        node_cat_id = np.full(num_nodes, -1, dtype=np.int32)
        node_uuids = np.full(num_nodes, b"", dtype="S36")

        tpl_to_id: dict[str, int] = {}
        role_to_id: dict[str, int] = {}
        cat_to_id: dict[str, int] = {}
        norm_cache: dict[tuple[int, str], tuple[int, int, int]] = {}

        def _intern(nt: int, raw_body: str) -> tuple[int, int, int]:
            ck = (nt, raw_body)
            hit = norm_cache.get(ck)
            if hit is not None:
                return hit
            norm = normalize_entity_text_cross_os(nt, raw_body)
            tid = tpl_to_id.get(norm)
            if tid is None:
                tid = len(tpl_to_id)
                tpl_to_id[norm] = tid
            cstr = extract_peer_category_cross_os(nt, norm)
            cid = cat_to_id.get(cstr)
            if cid is None:
                cid = len(cat_to_id)
                cat_to_id[cstr] = cid
            # Role: actor role for subjects; coarse peer category for files/netflows
            # (so every information-flow source entity has a well-defined src_role!)
            rstr = extract_actor_role(norm) if nt == 0 else cstr
            rid = role_to_id.get(rstr)
            if rid is None:
                rid = len(role_to_id)
                role_to_id[rstr] = rid
            res = (tid, rid, cid)
            norm_cache[ck] = res
            return res

        cur = con.execute("SELECT CAST(index_id AS INTEGER), node_uuid, path, cmd FROM subject_node_table;")
        while True:
            batch = cur.fetchmany(400_000)
            if not batch:
                break
            for nid, uuid_s, pv, cv in batch:
                node_types[nid] = 0
                node_uuids[nid] = str(uuid_s).strip().encode("ascii")
                tid, rid, cid = _intern(0, format_subject_raw(pv, cv))
                node_tpl_id[nid] = tid
                node_role_id[nid] = rid
                node_cat_id[nid] = cid

        cur = con.execute("SELECT CAST(index_id AS INTEGER), node_uuid, path FROM file_node_table;")
        while True:
            batch = cur.fetchmany(400_000)
            if not batch:
                break
            for nid, uuid_s, pv in batch:
                node_types[nid] = 1
                node_uuids[nid] = str(uuid_s).strip().encode("ascii")
                tid, rid, cid = _intern(1, clean_raw_attr(pv))
                node_tpl_id[nid] = tid
                node_role_id[nid] = rid
                node_cat_id[nid] = cid

        cur = con.execute(
            "SELECT CAST(index_id AS INTEGER), node_uuid, src_addr, src_port, dst_addr, dst_port FROM netflow_node_table;"
        )
        while True:
            batch = cur.fetchmany(400_000)
            if not batch:
                break
            for nid, uuid_s, sa, sp, da, dp in batch:
                node_types[nid] = 2
                node_uuids[nid] = str(uuid_s).strip().encode("ascii")
                tid, rid, cid = _intern(2, f"{sa or ''}:{sp or ''}->{da or ''}:{dp or ''}")
                node_tpl_id[nid] = tid
                node_role_id[nid] = rid
                node_cat_id[nid] = cid

        norm_cache.clear()
        gc.collect()
        assert int((node_types < 0).sum()) == 0, f"Unpopulated node_types in {ds_u}"

        num_tpls = len(tpl_to_id)
        num_roles = len(role_to_id)
        assert num_tpls < (1 << 32), f"num_tpls overflow: {num_tpls}"

        rel_case = (
            "CASE operation "
            + " ".join(f"WHEN '{r}' THEN {i}" for i, r in enumerate(REL10_ORDER))
            + " WHEN 'EVENT_FORK' THEN 9 END"
        )
        rel_sql = ", ".join(f"'{r}'" for r in R10M_OPS)

        # 2. Strictly TRAIN-only background stats (n(src_role, r, dst_tpl), n(src_role), |V|, train_hub_mask)
        tr_bounds = ds_proto["day_boundaries_et"]["train"]
        tr_cond = " OR ".join(f"(ts > {int(d['start_ns'])} AND ts < {int(d['end_ns'])})" for d in tr_bounds)

        tr_tbl = con.execute(f"""
            SELECT
                src,
                dst,
                CAST({rel_case} AS TINYINT) AS rel,
                CAST(COUNT(*) AS BIGINT) AS cnt
            FROM raw_events
            WHERE ({tr_cond})
              AND src != dst
              AND operation IN ({rel_sql})
            GROUP BY src, dst, rel;
        """).to_arrow_table()
        tr_s = tr_tbl["src"].to_numpy(zero_copy_only=False).astype(np.int32)
        tr_d = tr_tbl["dst"].to_numpy(zero_copy_only=False).astype(np.int32)
        tr_r = tr_tbl["rel"].to_numpy(zero_copy_only=False).astype(np.int8)
        tr_c = tr_tbl["cnt"].to_numpy(zero_copy_only=False).astype(np.int64)
        del tr_tbl

        train_total_events = int(tr_c.sum())
        train_unique_deg = _compute_unique_neighbor_degrees(tr_s, tr_d, num_nodes)
        active_tr_degs = train_unique_deg[train_unique_deg > 0]
        train_active_nodes = int(active_tr_degs.size)
        train_top1pct_thr = int(np.ceil(float(np.quantile(active_tr_degs, 0.99)))) if train_active_nodes > 0 else 1
        train_hub_mask = (train_unique_deg >= train_top1pct_thr)

        # Aggregate (src_role, rel, dst_tpl) frequencies using packed uint64 keys
        s_roles = node_role_id[tr_s]
        d_tpls = node_tpl_id[tr_d]
        src_role_counts = np.bincount(s_roles, weights=tr_c, minlength=num_roles).astype(np.int64)

        # |V| = number of distinct (rel, dst_tpl) outcome pairs observed in TRAIN
        out_pairs = (tr_r.astype(np.uint64) << np.uint64(32)) | d_tpls.astype(np.uint64)
        vocab_size = int(np.unique(out_pairs).size)
        del out_pairs

        packed_keys = TrainBgStats.pack_triple_key(s_roles, tr_r, d_tpls)
        ord_k = np.argsort(packed_keys)
        pk_s = packed_keys[ord_k]
        tc_s = tr_c[ord_k]
        if pk_s.size > 0:
            chg = np.empty(pk_s.size, dtype=bool)
            chg[0] = True
            chg[1:] = pk_s[1:] != pk_s[:-1]
            starts = np.flatnonzero(chg)
            triple_keys = pk_s[starts]
            triple_counts = np.add.reduceat(tc_s, starts).astype(np.int64)
        else:
            triple_keys = np.empty(0, dtype=np.uint64)
            triple_counts = np.empty(0, dtype=np.int64)
        del tr_s, tr_d, tr_r, tr_c, s_roles, d_tpls, packed_keys, ord_k, pk_s, tc_s
        gc.collect()

        # 3. TEST interval edges + exact sorted unique raw discrete nanosecond timestamps CSR
        te_bounds = ds_proto["day_boundaries_et"]["test"]
        te_cond = " OR ".join(f"(ts > {int(d['start_ns'])} AND ts < {int(d['end_ns'])})" for d in te_bounds)

        # Fetch deduplicated (bucket_15m, src, dst, rel, ts) plus raw count per timestamp!
        # Grouping by (bucket_15m, src, dst, rel, ts) guarantees exact unique sorted timestamps
        # AND exact total raw event count per interval edge!
        te_raw = con.execute(f"""
            SELECT
                ts // {int(window_ns)} AS bkt,
                src,
                dst,
                CAST({rel_case} AS TINYINT) AS rel,
                ts,
                CAST(COUNT(*) AS INTEGER) AS c_ts
            FROM raw_events
            WHERE ({te_cond})
              AND src != dst
              AND operation IN ({rel_sql})
            GROUP BY bkt, src, dst, rel, ts
            ORDER BY bkt, src, dst, rel, ts;
        """).to_arrow_table()
        bkt_a = te_raw["bkt"].to_numpy(zero_copy_only=False).astype(np.int64)
        s_a = te_raw["src"].to_numpy(zero_copy_only=False).astype(np.int32)
        d_a = te_raw["dst"].to_numpy(zero_copy_only=False).astype(np.int32)
        r_a = te_raw["rel"].to_numpy(zero_copy_only=False).astype(np.int8)
        t_a = te_raw["ts"].to_numpy(zero_copy_only=False).astype(np.int64)
        c_a = te_raw["c_ts"].to_numpy(zero_copy_only=False).astype(np.int32)
        del te_raw

        # Segment into interval edges (bkt, src, dst, rel)
        chg_e = np.empty(bkt_a.size, dtype=bool)
        chg_e[0] = True
        chg_e[1:] = (
            (bkt_a[1:] != bkt_a[:-1])
            | (s_a[1:] != s_a[:-1])
            | (d_a[1:] != d_a[:-1])
            | (r_a[1:] != r_a[:-1])
        )
        e_starts = np.flatnonzero(chg_e).astype(np.int64)
        e_ends = np.empty_like(e_starts)
        e_ends[:-1] = e_starts[1:]
        e_ends[-1] = bkt_a.size

        e_src = s_a[e_starts]
        e_dst = d_a[e_starts]
        e_rel = r_a[e_starts]
        e_tf = t_a[e_starts]
        e_tl = t_a[e_ends - 1]
        e_cnt = np.add.reduceat(c_a.astype(np.int64), e_starts).astype(np.int32)
        e_lens = (e_ends - e_starts).astype(np.int64)

        # Canonical edge ordering: (t_first, t_last, src, dst, rel) matching paper2 cache_builder
        ord_e = np.lexsort((e_rel, e_dst, e_src, e_tl, e_tf))
        e_src = np.ascontiguousarray(e_src[ord_e], dtype=np.int32)
        e_dst = np.ascontiguousarray(e_dst[ord_e], dtype=np.int32)
        e_rel = np.ascontiguousarray(e_rel[ord_e], dtype=np.int8)
        e_tf = np.ascontiguousarray(e_tf[ord_e], dtype=np.int64)
        e_tl = np.ascontiguousarray(e_tl[ord_e], dtype=np.int64)
        e_cnt = np.ascontiguousarray(e_cnt[ord_e], dtype=np.int32)

        # Rebuild flat CSR raw_ts_ptr / raw_ts_vals in canonical edge order!
        ord_starts = e_starts[ord_e]
        ord_lens = e_lens[ord_e]
        raw_ts_ptr = np.zeros(ord_e.size + 1, dtype=np.int64)
        np.cumsum(ord_lens, out=raw_ts_ptr[1:])
        # Fast vectorized gather of slices
        raw_ts_vals = np.empty(int(raw_ts_ptr[-1]), dtype=np.int64)
        # Vectorized index expansion:
        # idx = repeat(ord_starts, ord_lens) + arange(total) - repeat(raw_ts_ptr[:-1], ord_lens)
        rep_starts = np.repeat(ord_starts, ord_lens)
        rep_bases = np.repeat(raw_ts_ptr[:-1], ord_lens)
        gather_idx = rep_starts + (np.arange(raw_ts_vals.size, dtype=np.int64) - rep_bases)
        raw_ts_vals[:] = t_a[gather_idx]
        del bkt_a, s_a, d_a, r_a, t_a, c_a, chg_e, e_starts, e_ends, ord_e, ord_starts, ord_lens, rep_starts, rep_bases, gather_idx
        gc.collect()

        # Verify extrema parity on sample
        assert e_src.size == 0 or (
            np.all(raw_ts_vals[raw_ts_ptr[:-1]] == e_tf) and np.all(raw_ts_vals[raw_ts_ptr[1:] - 1] == e_tl)
        ), "Raw timestamp CSR extrema mismatch!"

        node_deg = _compute_unique_neighbor_degrees(e_src, e_dst, num_nodes)

        # Save compact label-free cache inside experiments/paper2_recon/stage1_decouple/cache/<DS>/
        np.savez(
            tg_path,
            src=e_src,
            dst=e_dst,
            rel=e_rel,
            t_first=e_tf,
            t_last=e_tl,
            count=e_cnt,
            raw_ts_ptr=raw_ts_ptr,
            raw_ts_vals=raw_ts_vals,
            node_types=node_types,
            node_tpl_id=node_tpl_id,
            node_role_id=node_role_id,
            node_cat_id=node_cat_id,
            node_deg=node_deg,
            node_uuids=node_uuids,
        )
        np.savez(
            bg_path,
            src_role_counts=src_role_counts,
            triple_keys=triple_keys,
            triple_counts=triple_counts,
            train_unique_deg=train_unique_deg,
            train_hub_mask=train_hub_mask,
        )
        meta = {
            "version": "recon_label_free_bundle_v1",
            "dataset": ds_u,
            "window_ns": int(window_ns),
            "num_nodes": int(num_nodes),
            "num_edges": int(e_src.size),
            "num_raw_uniq_ts": int(raw_ts_vals.size),
            "num_roles": int(num_roles),
            "num_tpls": int(num_tpls),
            "vocab_size": int(vocab_size),
            "train_top1pct_thr": int(train_top1pct_thr),
            "train_active_nodes": int(train_active_nodes),
            "train_total_events": int(train_total_events),
            "train_hubs_count": int(train_hub_mask.sum()),
            "normalization_source": "src/paper2/schema.py",
            "build_sec": round(perf_counter() - t0, 3),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DATA {ds_u}] built label-free bundle in {meta['build_sec']}s | "
            f"N={num_nodes:,} E_iv={e_src.size:,} raw_ts={raw_ts_vals.size:,} | "
            f"TRAIN roles={num_roles:,} tpls={num_tpls:,} |V|={vocab_size:,} hub_thr>={train_top1pct_thr} (hubs={meta['train_hubs_count']:,})",
            flush=True,
        )
    finally:
        con.close()

    return _load_cached_bundle(ds_u, tg_path, bg_path, meta)


def _load_cached_bundle(
    ds_u: str,
    tg_path: Path,
    bg_path: Path,
    meta: dict[str, Any],
) -> tuple[TemporalGraph, TrainBgStats]:
    with np.load(tg_path, allow_pickle=False) as z:
        src = np.ascontiguousarray(z["src"], dtype=np.int32)
        dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        t_first = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        t_last = np.ascontiguousarray(z["t_last"], dtype=np.int64)
        count = np.ascontiguousarray(z["count"], dtype=np.int32)
        raw_ts_ptr = np.ascontiguousarray(z["raw_ts_ptr"], dtype=np.int64)
        raw_ts_vals = np.ascontiguousarray(z["raw_ts_vals"], dtype=np.int64)
        node_types = np.ascontiguousarray(z["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(z["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(z["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(z["node_cat_id"], dtype=np.int32)
        node_deg = np.ascontiguousarray(z["node_deg"], dtype=np.int32)
        node_uuids = np.ascontiguousarray(z["node_uuids"])

    num_nodes = int(meta["num_nodes"])
    num_edges = int(src.size)
    # Build CSR sorted by (src, t_first) and (dst, t_first)
    # Note: edges are already globally sorted by t_first, so stable mergesort by src/dst preserves t_first order!
    out_ord = np.argsort(src, kind="mergesort").astype(np.int32)
    out_ptr = np.searchsorted(src[out_ord], np.arange(num_nodes + 1, dtype=np.int32)).astype(np.int32)
    out_dst = np.ascontiguousarray(dst[out_ord], dtype=np.int32)
    out_tf = np.ascontiguousarray(t_first[out_ord], dtype=np.int64)
    out_tl = np.ascontiguousarray(t_last[out_ord], dtype=np.int64)

    in_ord = np.argsort(dst, kind="mergesort").astype(np.int32)
    in_ptr = np.searchsorted(dst[in_ord], np.arange(num_nodes + 1, dtype=np.int32)).astype(np.int32)
    in_src = np.ascontiguousarray(src[in_ord], dtype=np.int32)
    in_tf = np.ascontiguousarray(t_first[in_ord], dtype=np.int64)
    in_tl = np.ascontiguousarray(t_last[in_ord], dtype=np.int64)

    uuid_to_nid = {u.decode("ascii"): i for i, u in enumerate(node_uuids.tolist()) if u}

    tg = TemporalGraph(
        dataset=ds_u,
        num_nodes=num_nodes,
        num_edges=num_edges,
        src=src,
        dst=dst,
        rel=rel,
        t_first=t_first,
        t_last=t_last,
        count=count,
        raw_ts_ptr=raw_ts_ptr,
        raw_ts_vals=raw_ts_vals,
        node_types=node_types,
        node_tpl_id=node_tpl_id,
        node_role_id=node_role_id,
        node_cat_id=node_cat_id,
        node_deg=node_deg,
        node_uuids=node_uuids,
        uuid_to_nid=uuid_to_nid,
        out_ptr=out_ptr,
        out_eid=out_ord,
        out_dst=out_dst,
        out_t_first=out_tf,
        out_t_last=out_tl,
        in_ptr=in_ptr,
        in_eid=in_ord,
        in_src=in_src,
        in_t_first=in_tf,
        in_t_last=in_tl,
        interval_max_span_ns=int(meta["window_ns"]),
    )

    with np.load(bg_path, allow_pickle=False) as z:
        bg = TrainBgStats(
            dataset=ds_u,
            num_nodes=num_nodes,
            num_roles=int(meta["num_roles"]),
            num_tpls=int(meta["num_tpls"]),
            vocab_size=int(meta["vocab_size"]),
            src_role_counts=np.ascontiguousarray(z["src_role_counts"], dtype=np.int64),
            triple_keys=np.ascontiguousarray(z["triple_keys"], dtype=np.uint64),
            triple_counts=np.ascontiguousarray(z["triple_counts"], dtype=np.int64),
            train_unique_deg=np.ascontiguousarray(z["train_unique_deg"], dtype=np.int32),
            train_top1pct_thr=int(meta["train_top1pct_thr"]),
            train_hub_mask=np.ascontiguousarray(z["train_hub_mask"], dtype=bool),
            train_active_nodes=int(meta["train_active_nodes"]),
            train_total_events=int(meta["train_total_events"]),
            normalization_source=str(meta.get("normalization_source", "src/paper2/schema.py")),
        )
    return tg, bg
