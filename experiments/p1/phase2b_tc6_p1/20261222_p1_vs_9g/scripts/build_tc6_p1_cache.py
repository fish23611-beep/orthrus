#!/usr/bin/env python3
"""Build strictly isolated TC6-aligned interval caches + TRAIN-only W2V + View B/C models for F2/P1.

100% ZERO reuse of old experiments/p1/artifacts/paper2_cache/!
100% ZERO GT reading during cache building (self-loop-only TEST nids saved for post-freeze audit)!

Alignment with MSTC 9G (TC6 protocol `mstc_phase2b_tc6_forward_v1`):
  1. Exact US/Eastern split dates and (start_ns, end_ns) boundaries from `resolved_splits.json`
     (`timestamp_rec > start_ns AND timestamp_rec < end_ns`), using `src/paper2/cache_builder.py`'s
     900s raw-event interval aggregation (`[t_first, t_last, count]`) without reverse-engineering RLE tails.
  2. Exact R10-M relation mapping (`EVENT_FORK -> EVENT_CLONE=9`; 10 classes 0..9, zero R11 slot).
  3. Explicit internal self-loop filtering (`src != dst`) in TRAIN/VAL/TEST with full audit stats.
  4. Compact storage: stores `tpl_w2v.npy` ([T, 64]) instead of bloated 4GB `node_w2v.npy`/`node_features.npy`
     (100% bit-identical via `tpl_w2v[node_tpl_id]`, keeping total disk usage ~4-5 GiB across all 6 datasets).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_p1_tc6 import (
    CACHE_ROOT,
    DUCKDB_PYTHON,
    NUM_RELS_R10M,
    ORTHRUS_NEXT_ROOT,
    P3_CACHE_ROOT,
    REL10_ORDER,
    RESOLVED_SPLITS_JSON,
    S0_DATASET_ORDER,
    TMP_ROOT,
    VIEWC_DIM_R10M,
    WINDOW_NS_15M,
    add_readonly_paper2_paths,
    check_disk_or_pause,
    compute_template_history_stats,
    configure_isolated_s7b5,
    log,
    peak_rss_mib,
    read_json,
    set_isolated_tmp_env,
    sha256_file,
    write_json,
)

set_isolated_tmp_env()
add_readonly_paper2_paths()

from gensim.models import Word2Vec  # noqa: E402
from paper2.schema import (  # noqa: E402
    NODE_TYPE_ID_TO_NAME,
    tokenize_normalized_entity_cross_os,
)


def _stable_hash(value: str) -> int:
    digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


_DUCKDB_CACHE_WORKER = r'''
import datetime, gc, json, os, sys
from pathlib import Path
from time import perf_counter
import duckdb
import numpy as np

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, req["orthrus_next_src"])

from paper2.schema import (
    clean_raw_attr,
    compute_stages_cross_os,
    extract_actor_role,
    extract_peer_category_cross_os,
    format_subject_raw,
    normalize_entity_text_cross_os,
)

ds_name = req["dataset"]
parquet_dir = Path(req["parquet_dir"])
out_dir = Path(req["out_dir"])
duck_tmp = Path(req["duckdb_temp_dir"])
duck_tmp.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)

t_start = perf_counter()
con = duckdb.connect(database=":memory:")
con.execute(f"SET temp_directory='{str(duck_tmp)}';")
con.execute(f"SET threads={int(req['threads'])};")
con.execute(f"SET memory_limit='{int(req['memory_gb'])}GB';")

raw_mf = json.loads((parquet_dir / "manifest.json").read_text(encoding="utf-8"))
day_files = list(raw_mf["tables"]["event_table"]["files"])
day_paths = [str(parquet_dir / "event_table" / fn) for fn in day_files]

for tbl in ("subject_node_table", "file_node_table", "netflow_node_table"):
    t_paths = [str(parquet_dir / tbl / fn) for fn in raw_mf["tables"][tbl]["files"]]
    flist = ", ".join("'" + p.replace("'", "''") + "'" for p in t_paths)
    con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet([{flist}]);")

ev_flist = ", ".join("'" + p.replace("'", "''") + "'" for p in day_paths)
con.execute(f"""
    CREATE OR REPLACE VIEW raw_events AS
    SELECT
        CAST(src_index_id AS INTEGER) AS src,
        CAST(dst_index_id AS INTEGER) AS dst,
        operation,
        CAST(timestamp_rec AS BIGINT) AS timestamp_rec
    FROM read_parquet([{ev_flist}]);
""")

# 1. Node metadata (streaming fetchmany to keep RAM low even on 15.2M CADETS_E5)
t_nodes0 = perf_counter()
num_nodes = int(con.execute("""
    SELECT MAX(mx) FROM (
        SELECT MAX(index_id) AS mx FROM subject_node_table
        UNION ALL SELECT MAX(index_id) AS mx FROM file_node_table
        UNION ALL SELECT MAX(index_id) AS mx FROM netflow_node_table
    );
""").fetchone()[0]) + 1

node_types = np.full(num_nodes, -1, dtype=np.int8)
node_tpl_id = np.full(num_nodes, -1, dtype=np.int32)
node_role_id = np.zeros(num_nodes, dtype=np.int32)
node_cat_id = np.zeros(num_nodes, dtype=np.int32)

tpl_to_id = {}
tpl_types_list = []
role_to_id = {"": 0}
cat_to_id = {"": 0}
norm_cache = {}

def _intern(ntype: int, raw_body: str):
    ck = (ntype, raw_body)
    hit = norm_cache.get(ck)
    if hit is not None:
        return hit
    norm = normalize_entity_text_cross_os(ntype, raw_body)
    tid = tpl_to_id.get(norm)
    if tid is None:
        tid = len(tpl_to_id)
        tpl_to_id[norm] = tid
        tpl_types_list.append(ntype)
    rstr = extract_actor_role(norm) if ntype == 0 else ""
    rid = role_to_id.get(rstr)
    if rid is None:
        rid = len(role_to_id)
        role_to_id[rstr] = rid
    cstr = extract_peer_category_cross_os(ntype, norm)
    cid = cat_to_id.get(cstr)
    if cid is None:
        cid = len(cat_to_id)
        cat_to_id[cstr] = cid
    res = (tid, rid, cid)
    norm_cache[ck] = res
    return res

node_type_counts = {"subject": 0, "file": 0, "netflow": 0}

cur = con.execute("SELECT CAST(index_id AS INTEGER), path, cmd FROM subject_node_table;")
while True:
    batch = cur.fetchmany(500_000)
    if not batch:
        break
    node_type_counts["subject"] += len(batch)
    for nid, pv, cv in batch:
        node_types[nid] = 0
        tid, rid, cid = _intern(0, format_subject_raw(pv, cv))
        node_tpl_id[nid] = tid
        node_role_id[nid] = rid
        node_cat_id[nid] = cid

cur = con.execute("SELECT CAST(index_id AS INTEGER), path FROM file_node_table;")
while True:
    batch = cur.fetchmany(500_000)
    if not batch:
        break
    node_type_counts["file"] += len(batch)
    for nid, pv in batch:
        node_types[nid] = 1
        tid, rid, cid = _intern(1, clean_raw_attr(pv))
        node_tpl_id[nid] = tid
        node_role_id[nid] = rid
        node_cat_id[nid] = cid

cur = con.execute("SELECT CAST(index_id AS INTEGER), src_addr, src_port, dst_addr, dst_port FROM netflow_node_table;")
while True:
    batch = cur.fetchmany(500_000)
    if not batch:
        break
    node_type_counts["netflow"] += len(batch)
    for nid, sa, sp, da, dp in batch:
        node_types[nid] = 2
        tid, rid, cid = _intern(2, f"{sa or ''}:{sp or ''}->{da or ''}:{dp or ''}")
        node_tpl_id[nid] = tid
        node_role_id[nid] = rid
        node_cat_id[nid] = cid

del norm_cache
gc.collect()
assert int((node_types < 0).sum()) == 0, f"Unpopulated node_types in {ds_name}"
tpl_types = np.asarray(tpl_types_list, dtype=np.int8)
assert np.array_equal(tpl_types[node_tpl_id], node_types), "tpl_types mismatch with node_types!"
node_build_sec = round(perf_counter() - t_nodes0, 3)

# 2. Exact R10-M relation map: 0..9 + EVENT_FORK -> 9 (EVENT_CLONE)
rel10 = req["rel10_order"]
rel_rows = [(r, i) for i, r in enumerate(rel10)]
rel_rows.append(("EVENT_FORK", 9))
con.execute("CREATE TEMP TABLE rel_map (operation VARCHAR, rel_id TINYINT);")
con.executemany("INSERT INTO rel_map VALUES (?, ?);", rel_rows)

window_ns = int(req["window_ns"])
split_stats = {}
train_src_fam = None
train_dst_fam = None
val_test_active_parts = []
test_self_loop_only_nids = np.empty(0, dtype=np.int32)
use_compressed = bool(req["compressed_npz"])

for sp_name in ("train", "val", "test"):
    t_sp0 = perf_counter()
    day_bounds = req["day_boundaries_et"][sp_name]
    # Exact strict bounds matching TC6 build_tc6_p3_caches.py: timestamp_rec > start_ns AND timestamp_rec < end_ns
    cond = "(" + " OR ".join(f"(e.timestamp_rec > {int(d['start_ns'])} AND e.timestamp_rec < {int(d['end_ns'])})" for d in day_bounds) + ")"

    cnt_row = con.execute(f"""
        SELECT
            COUNT(*) AS raw_all_ops,
            SUM(CASE WHEN r.rel_id IS NOT NULL THEN 1 ELSE 0 END) AS raw_r10m_ops,
            SUM(CASE WHEN e.operation = 'EVENT_FORK' THEN 1 ELSE 0 END) AS raw_fork_ops,
            SUM(CASE WHEN r.rel_id IS NOT NULL AND e.src = e.dst THEN 1 ELSE 0 END) AS dropped_self_loops,
            SUM(CASE WHEN r.rel_id IS NOT NULL AND e.src != e.dst THEN 1 ELSE 0 END) AS kept_nonloop_events
        FROM raw_events e
        LEFT JOIN rel_map r ON e.operation = r.operation
        WHERE {cond};
    """).fetchone()
    raw_all_ops, raw_r10m_ops, raw_fork_ops, dropped_sl, kept_nonloop = [int(x or 0) for x in cnt_row]

    # Audit self-loop-only nodes in this split (nodes that appear ONLY in src==dst R10-M events!)
    if dropped_sl > 0:
        sl_only_rows = con.execute(f"""
            WITH r_ev AS (
                SELECT e.src, e.dst
                FROM raw_events e
                JOIN rel_map r ON e.operation = r.operation
                WHERE {cond}
            ),
            sl_nodes AS (SELECT DISTINCT src AS nid FROM r_ev WHERE src = dst),
            nl_nodes AS (
                SELECT src AS nid FROM r_ev WHERE src != dst
                UNION
                SELECT dst AS nid FROM r_ev WHERE src != dst
            )
            SELECT s.nid FROM sl_nodes s LEFT JOIN nl_nodes n ON s.nid = n.nid WHERE n.nid IS NULL ORDER BY 1;
        """).fetchall()
        sl_only_arr = np.array([int(x[0]) for x in sl_only_rows], dtype=np.int32)
    else:
        sl_only_arr = np.empty(0, dtype=np.int32)
    if sp_name == "test":
        test_self_loop_only_nids = sl_only_arr

    # 900s interval aggregation (exact src/paper2/cache_builder.py logic, R10-M, src != dst)
    q_res = con.execute(f"""
        WITH filt AS (
            SELECT
                e.src,
                e.dst,
                r.rel_id,
                e.timestamp_rec,
                e.timestamp_rec // {window_ns} AS bucket_15m
            FROM raw_events e
            JOIN rel_map r ON e.operation = r.operation
            WHERE {cond}
              AND e.src != e.dst
        )
        SELECT
            src,
            dst,
            rel_id,
            MIN(timestamp_rec) AS t_first,
            MAX(timestamp_rec) AS t_last,
            CAST(COUNT(*) AS INTEGER) AS count
        FROM filt
        GROUP BY bucket_15m, src, dst, rel_id
        ORDER BY t_first, t_last, src, dst, rel_id;
    """)
    arrow_tbl = q_res.to_arrow_table() if hasattr(q_res, "to_arrow_table") else q_res.fetch_arrow_table()

    src_arr = arrow_tbl["src"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    dst_arr = arrow_tbl["dst"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    rel_arr = arrow_tbl["rel_id"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
    tf_arr = arrow_tbl["t_first"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    tl_arr = arrow_tbl["t_last"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    cnt_arr = arrow_tbl["count"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    del arrow_tbl

    assert int(cnt_arr.sum()) == kept_nonloop, f"{ds_name}/{sp_name}: sum(count) != kept_nonloop"
    if src_arr.size > 0:
        assert int(rel_arr.min()) >= 0 and int(rel_arr.max()) <= 9, f"R10-M rel out of range: {rel_arr.min()}..{rel_arr.max()}"
        assert not bool(np.any(src_arr == dst_arr)), f"Self-loop leaked into {ds_name}/{sp_name}"
        assert bool(np.all(tf_arr <= tl_arr)), f"t_first > t_last in {ds_name}/{sp_name}"

    st_arr = node_types[src_arr]
    dt_arr = node_types[dst_arr]
    rg_arr, stage_arr = compute_stages_cross_os(rel_arr, st_arr, dt_arr)

    ev_dict = {
        "src": src_arr,
        "dst": dst_arr,
        "t_first": tf_arr,
        "t_last": tl_arr,
        "count": cnt_arr,
        "src_type": st_arr,
        "dst_type": dt_arr,
        "rel": rel_arr,
        "rel_group": rg_arr,
        "stage": stage_arr,
    }
    saver = np.savez_compressed if use_compressed else np.savez
    saver(out_dir / f"events_{sp_name}.npz", **ev_dict)

    uniq_n = np.unique(np.concatenate([src_arr, dst_arr])).astype(np.int32) if src_arr.size else np.empty(0, dtype=np.int32)
    if sp_name == "train":
        train_src_fam = src_arr.copy()
        train_dst_fam = dst_arr.copy()
    else:
        if uniq_n.size > 0:
            val_test_active_parts.append(uniq_n)

    rel_dist = {rel10[int(r)]: int((rel_arr == r).sum()) for r in np.unique(rel_arr).tolist()}
    split_stats[sp_name] = {
        "dates_et": [d["date"] for d in day_bounds],
        "raw_all_ops_events": raw_all_ops,
        "raw_r10m_events": raw_r10m_ops,
        "raw_fork_events_mapped_to_clone": raw_fork_ops,
        "dropped_self_loops": dropped_sl,
        "self_loop_only_nodes": int(sl_only_arr.size),
        "kept_r10m_nonloop_events": kept_nonloop,
        "interval_edges": int(src_arr.size),
        "unique_active_nodes": int(uniq_n.size),
        "t_first_min": int(tf_arr.min()) if src_arr.size else None,
        "t_last_max": int(tl_arr.max()) if src_arr.size else None,
        "span_hours": round(float(int(tl_arr.max()) - int(tf_arr.min())) / 3.6e12, 4) if src_arr.size else 0.0,
        "rel_distribution": rel_dist,
        "build_sec": round(perf_counter() - t_sp0, 3),
    }
    del ev_dict, src_arr, dst_arr, rel_arr, tf_arr, tl_arr, cnt_arr, st_arr, dt_arr, rg_arr, stage_arr
    gc.collect()

# 3. Strictly TRAIN-only template familiarity & node_gamma (ZERO VAL/TEST!)
tr_endpoints = np.concatenate([train_src_fam, train_dst_fam])
tr_tpl_counts = np.bincount(node_tpl_id[tr_endpoints], minlength=len(tpl_to_id)).astype(np.int64)
node_train_tpl_count = tr_tpl_counts[node_tpl_id]
node_gamma = np.ones(num_nodes, dtype=np.float32)
passive_seen = ((node_types == 1) | (node_types == 2)) & (node_train_tpl_count > 0)
node_gamma[passive_seen] = (1.0 / (1.0 + np.log1p(node_train_tpl_count[passive_seen].astype(np.float64)))).astype(np.float32)
del train_src_fam, train_dst_fam, tr_endpoints
gc.collect()

np.savez_compressed(
    out_dir / "node_meta.npz",
    node_types=node_types,
    node_tpl_id=node_tpl_id,
    node_role_id=node_role_id,
    node_cat_id=node_cat_id,
    node_train_tpl_count=node_train_tpl_count,
    node_gamma=node_gamma,
    tpl_types=tpl_types,
)

# Export compact UUID map ONLY for active VAL U TEST nodes (self-contained, small on disk!)
active_vt = np.unique(np.concatenate(val_test_active_parts)) if val_test_active_parts else np.empty(0, dtype=np.int32)
con.execute("CREATE TEMP TABLE vt_nids (nid INTEGER);")
chunk = 500_000
for s0 in range(0, active_vt.size, chunk):
    arr_c = active_vt[s0 : s0 + chunk].tolist()
    con.executemany("INSERT INTO vt_nids VALUES (?);", [(x,) for x in arr_c])

uuid_rows = con.execute("""
    SELECT CAST(n.index_id AS INTEGER) AS nid, n.node_uuid
    FROM vt_nids v
    JOIN (
        SELECT index_id, node_uuid FROM subject_node_table
        UNION ALL SELECT index_id, node_uuid FROM file_node_table
        UNION ALL SELECT index_id, node_uuid FROM netflow_node_table
    ) n ON v.nid = n.index_id
    ORDER BY 1;
""").fetchall()
vt_nids_out = np.array([int(r[0]) for r in uuid_rows], dtype=np.int32)
vt_uuids_out = np.array([str(r[1]).encode("ascii") for r in uuid_rows], dtype="S36")
assert vt_nids_out.size == active_vt.size, f"UUID lookup size mismatch: {vt_nids_out.size} != {active_vt.size}"
np.savez_compressed(
    out_dir / "active_vt_uuids.npz",
    nids=vt_nids_out,
    uuids=vt_uuids_out,
    test_self_loop_only_nids=test_self_loop_only_nids,
)

id_to_tpl = [""] * len(tpl_to_id)
for s, idx in tpl_to_id.items():
    id_to_tpl[idx] = s
id_to_role = [""] * len(role_to_id)
for s, idx in role_to_id.items():
    id_to_role[idx] = s
id_to_cat = [""] * len(cat_to_id)
for s, idx in cat_to_id.items():
    id_to_cat[idx] = s

vocab = {
    "relation_version": "R10-M",
    "active_rel_names": list(rel10),
    "fork_mapped_to": "EVENT_CLONE",
    "rel_id_to_name": {str(i): r for i, r in enumerate(rel10)},
    "id_to_tpl": id_to_tpl,
    "id_to_role": id_to_role,
    "id_to_cat": id_to_cat,
}
(out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

con.close()

summary = {
    "version": "p1_tc6_r10m_interval_cache_v1",
    "dataset": ds_name,
    "relation_version": "R10-M",
    "num_relations": len(rel10),
    "source_parquet_dir": str(parquet_dir),
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "num_nodes": int(num_nodes),
    "node_type_counts": node_type_counts,
    "vocab_sizes": {
        "unique_templates": len(id_to_tpl),
        "unique_roles": len(id_to_role),
        "unique_peer_categories": len(id_to_cat),
        "train_seen_templates": int((tr_tpl_counts > 0).sum()),
    },
    "splits": split_stats,
    "node_build_sec": node_build_sec,
    "duckdb_total_sec": round(perf_counter() - t_start, 3),
}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
'''


def _run_duckdb_interval_build(ds: str, ds_proto: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    run_tmp = TMP_ROOT / f"duckdb_build_{ds}_{os.getpid()}"
    run_tmp.mkdir(parents=True, exist_ok=True)
    req_p = run_tmp / "req.json"
    res_p = run_tmp / "res.json"
    py_p = run_tmp / "worker.py"
    req = {
        "dataset": ds,
        "parquet_dir": ds_proto["main"]["parquet_dir"],
        "out_dir": str(out_dir),
        "duckdb_temp_dir": str(run_tmp / "spill"),
        "orthrus_next_src": str(ORTHRUS_NEXT_ROOT / "src"),
        "rel10_order": list(REL10_ORDER),
        "day_boundaries_et": ds_proto["main"]["day_boundaries_et"],
        "window_ns": WINDOW_NS_15M,
        "threads": 4,
        "memory_gb": 16 if ds == "CADETS_E5" else 12,
        "compressed_npz": True,
    }
    req_p.write_text(json.dumps(req), encoding="utf-8")
    py_p.write_text(_DUCKDB_CACHE_WORKER, encoding="utf-8")
    env = set_isolated_tmp_env(dict(os.environ))
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        r = subprocess.run(
            [DUCKDB_PYTHON, str(py_p), str(req_p), str(res_p)],
            capture_output=True, text=True, env=env, check=False,
        )
        if r.returncode != 0:
            raise RuntimeError(
                f"DuckDB interval build failed for {ds} (rc={r.returncode}):\n"
                f"STDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-3000:]}"
            )
        return json.loads(res_p.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(run_tmp, ignore_errors=True)


def _build_w2v_and_view_models(ds: str, cdir: Path, *, emb_dim: int = 64, seed: int = 0) -> dict[str, Any]:
    """Build strictly TRAIN-only 64-d W2V (saved compactly as tpl_w2v.npy), TRAIN+VAL tv_cat_seen.npy,
    and TRAIN-only View B (FastViewBKNNv2) + View C (R10-M num_rels=10, D=203, FastStratifiedZScore + FastStrucKNNv2)."""
    s7b5 = configure_isolated_s7b5()
    t0 = perf_counter()

    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    vocab = read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    num_cats = len(vocab["id_to_cat"])

    with np.load(cdir / "events_train.npz") as tr:
        tr_src = np.ascontiguousarray(tr["src"], dtype=np.int32)
        tr_dst = np.ascontiguousarray(tr["dst"], dtype=np.int32)
        tr_tf = np.ascontiguousarray(tr["t_first"], dtype=np.int64)
        tr_rel = np.ascontiguousarray(tr["rel"], dtype=np.int8)
        tr_cnt = np.ascontiguousarray(tr["count"], dtype=np.int32)

    train_uniq = np.unique(np.concatenate([tr_src, tr_dst])).astype(np.int32)
    nt_tr = node_types[train_uniq]

    # 1. Strictly TRAIN-only Word2Vec (exact src/paper2/w2v_builder.py logic)
    t_w2v0 = perf_counter()
    tr_tids = node_tpl_id[train_uniq]
    tpl_freq: dict[tuple[int, int], int] = {}
    for nt, tid in zip(nt_tr.tolist(), tr_tids.tolist()):
        k = (nt, tid)
        tpl_freq[k] = tpl_freq.get(k, 0) + 1

    corpus_sentences: list[list[str]] = []
    for (nt, tid), freq in sorted(tpl_freq.items(), key=lambda kv: (kv[0][0], id_to_tpl[kv[0][1]])):
        toks = tokenize_normalized_entity_cross_os(nt, id_to_tpl[tid])
        reps = 1 + int(np.log2(max(1, freq)))
        for _ in range(reps):
            corpus_sentences.append(toks)
    if not corpus_sentences:
        corpus_sentences = [["type:subject", "<EMPTY>"]]

    w2v_model = Word2Vec(
        sentences=corpus_sentences,
        vector_size=int(emb_dim),
        window=5,
        min_count=1,
        sg=1,
        workers=1,
        epochs=20,
        negative=5,
        seed=int(seed),
        hashfxn=_stable_hash,
    )
    w2v_model.save(str(cdir / "word2vec.model"))

    wv = w2v_model.wv
    num_tpls = len(id_to_tpl)
    tpl_w2v = np.zeros((num_tpls, int(emb_dim)), dtype=np.float32)
    for tid, tstr in enumerate(id_to_tpl):
        nt = int(tpl_types[tid])
        toks = tokenize_normalized_entity_cross_os(nt, tstr)
        vecs = [wv[tok] for tok in toks if tok in wv]
        if not vecs:
            ttok = f"type:{NODE_TYPE_ID_TO_NAME[nt]}"
            if ttok in wv:
                vecs = [wv[ttok]]
        if vecs:
            vec = np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
            tpl_w2v[tid] = vec

    np.save(cdir / "tpl_w2v.npy", tpl_w2v)
    w2v_sec = round(perf_counter() - t_w2v0, 3)
    w2v_vocab_size = len(wv)
    del w2v_model, wv, corpus_sentences
    gc.collect()

    # 2. Benign TRAIN U VAL coarse category visibility (`tv_cat_seen`, zero TEST!)
    with np.load(cdir / "events_val.npz") as va:
        va_src = np.ascontiguousarray(va["src"], dtype=np.int32)
        va_dst = np.ascontiguousarray(va["dst"], dtype=np.int32)
        va_tf = np.ascontiguousarray(va["t_first"], dtype=np.int64)
    val_uniq = np.unique(np.concatenate([va_src, va_dst])).astype(np.int32)
    tv_cat_win, _ = compute_template_history_stats(
        [
            {"src": tr_src, "dst": tr_dst, "t_first": tr_tf},
            {"src": va_src, "dst": va_dst, "t_first": va_tf},
        ],
        node_cat_id,
        num_cats,
    )
    tv_cat_seen = (tv_cat_win > 0)
    np.save(cdir / "tv_cat_seen.npy", tv_cat_seen)
    del va_src, va_dst, va_tf
    gc.collect()

    # 3. View B (FastViewBKNNv2 fitted strictly on TRAIN unique nodes, static scoring on VAL & TEST unique nodes)
    t_vb0 = perf_counter()
    w2v_tr = np.ascontiguousarray(tpl_w2v[node_tpl_id[train_uniq]], dtype=np.float32)
    vb_knn = s7b5.FastViewBKNNv2(k=10, large_thr=8000, max_clusters=2048, n_probe=12, seed=0).fit(w2v_tr, nt_tr)
    vb_fit_sec = round(perf_counter() - t_vb0, 3)
    del w2v_tr
    gc.collect()

    with np.load(cdir / "events_test.npz") as te:
        test_uniq = np.unique(np.concatenate([te["src"], te["dst"]])).astype(np.int32)

    t_vbs0 = perf_counter()
    vb_s_attr_val = vb_knn.score(
        np.ascontiguousarray(tpl_w2v[node_tpl_id[val_uniq]], dtype=np.float32),
        node_types[val_uniq],
    )
    vb_s_attr_test = vb_knn.score(
        np.ascontiguousarray(tpl_w2v[node_tpl_id[test_uniq]], dtype=np.float32),
        node_types[test_uniq],
    )
    vb_score_sec = round(perf_counter() - t_vbs0, 3)
    del vb_knn
    gc.collect()

    # 4. View C (SA-Split 2-Hop under R10-M num_rels=10 -> D_TOT=203, Z-score + StrucKNNv2 fitted strictly on TRAIN)
    t_vc0 = perf_counter()
    Z_tr = s7b5.extract_sa_split_2hop_fast_v2(
        tr_src, tr_dst, tr_tf, tr_rel, tr_cnt, node_types, train_uniq, NUM_RELS_R10M, "log1p_count"
    )
    assert Z_tr.shape == (train_uniq.size, VIEWC_DIM_R10M), f"View C dim mismatch: {Z_tr.shape}"
    del tr_src, tr_dst, tr_tf, tr_rel, tr_cnt
    gc.collect()
    zstd = s7b5.FastStratifiedZScore(clip_val=10.0).fit(Z_tr, nt_tr)
    Z_tr_s = zstd.transform(Z_tr, nt_tr, inplace=True)
    sknn = s7b5.FastStrucKNNv2(
        k=10, max_exact_unique=20000, n_prototypes=2048, coarse_thr=512, p_coarse=256, n_probe=8, seed=0
    ).fit(Z_tr_s, nt_tr)
    vc_fit_sec = round(perf_counter() - t_vc0, 3)
    del Z_tr, Z_tr_s, train_uniq, nt_tr
    gc.collect()

    # Drop optional raw debug copies inside sknn.models to keep pickle super compact
    for c_k, info in sknn.models.items():
        if isinstance(info, dict) and info.get("mode") == "coarse_fine":
            info.pop("r_raw", None)
            info.pop("m_raw", None)

    np.savez_compressed(
        cdir / "vb_scores.npz",
        val_uniq=val_uniq,
        test_uniq=test_uniq,
        vb_s_attr_val=vb_s_attr_val.astype(np.float64),
        vb_s_attr_test=vb_s_attr_test.astype(np.float64),
    )
    with (cdir / "viewc_models.pkl").open("wb") as fh:
        pickle.dump(
            {
                "num_rels": NUM_RELS_R10M,
                "viewc_dim": VIEWC_DIM_R10M,
                "zstd": zstd,
                "sknn": sknn,
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    del zstd, sknn, vb_s_attr_val, vb_s_attr_test
    gc.collect()

    return {
        "emb_dim": int(emb_dim),
        "static_dim": int(3 + emb_dim),
        "num_templates": int(num_tpls),
        "train_unique_templates": len(tpl_freq),
        "w2v_vocab_size": int(w2v_vocab_size),
        "viewc_num_rels": NUM_RELS_R10M,
        "viewc_dim": VIEWC_DIM_R10M,
        "w2v_build_sec": w2v_sec,
        "vb_fit_sec": vb_fit_sec,
        "vb_score_sec": vb_score_sec,
        "vc_fit_sec": vc_fit_sec,
        "total_feat_view_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }


def _reconcile_against_p3_metadata(ds: str, cache_summary: dict[str, Any], cdir: Path) -> dict[str, Any]:
    """Compare raw event & active-node counts against read-only TC6 P3 conversion_manifest.json (NO GT read!)."""
    p3_conv = read_json(P3_CACHE_ROOT / ds / "conversion_manifest.json")
    rec: dict[str, Any] = {
        "p3_relation_version": p3_conv["relation_version"],
        "p3_num_nodes": int(p3_conv["num_nodes"]),
        "p1_num_nodes": int(cache_summary["num_nodes"]),
        "num_nodes_match": int(p3_conv["num_nodes"]) == int(cache_summary["num_nodes"]),
        "splits": {},
    }
    assert rec["num_nodes_match"], f"{ds}: num_nodes mismatch vs P3!"
    for sp in ("train", "val", "test"):
        p3_sp = p3_conv["splits"][sp]
        p1_sp = cache_summary["splits"][sp]
        rec["splits"][sp] = {
            "p3_strict_raw_events": int(p3_sp["strict_raw_events"]),
            "p1_raw_all_ops_events": int(p1_sp["raw_all_ops_events"]),
            "raw_all_ops_diff": int(p1_sp["raw_all_ops_events"]) - int(p3_sp["strict_raw_events"]),
            "p3_r10m_kept_events": int(p3_sp["r10m_kept_events"]),
            "p1_raw_r10m_events": int(p1_sp["raw_r10m_events"]),
            "r10m_raw_diff": int(p1_sp["raw_r10m_events"]) - int(p3_sp["r10m_kept_events"]),
            "p3_fork_raw_events": int(p3_sp["fork_raw_events"]),
            "p1_fork_raw_events": int(p1_sp["raw_fork_events_mapped_to_clone"]),
            "p3_tail_dropped_raw_events": int(p3_sp["tail_dropped_raw_events"]),
            "p1_dropped_self_loops": int(p1_sp["dropped_self_loops"]),
            "p1_self_loop_only_nodes": int(p1_sp["self_loop_only_nodes"]),
            "p3_fused_edges": int(p3_sp["fused_edges"]),
            "p1_interval_edges": int(p1_sp["interval_edges"]),
            "p3_active_nodes": int(p3_sp["active_nodes"]),
            "p1_active_nodes": int(p1_sp["unique_active_nodes"]),
        }

    # Check exact node set overlap on TEST vs P3 compact_test.npz active nodes (eval_universe, NO GT!)
    with np.load(P3_CACHE_ROOT / ds / "compact_test.npz") as p3_te:
        p3_te_nodes = set(np.unique(np.concatenate([p3_te["src"], p3_te["dst"]])).tolist())
    with np.load(cdir / "events_test.npz") as p1_te:
        p1_te_nodes = set(np.unique(np.concatenate([p1_te["src"], p1_te["dst"]])).tolist())
    with np.load(cdir / "active_vt_uuids.npz") as au:
        sl_only_set = set(au["test_self_loop_only_nids"].tolist())

    rec["test_node_overlap"] = {
        "p3_eval_universe_size": len(p3_te_nodes),
        "p1_test_active_nodes": len(p1_te_nodes),
        "in_both": len(p3_te_nodes & p1_te_nodes),
        "only_in_p3_eval_universe": len(p3_te_nodes - p1_te_nodes),
        "only_in_p1_t0t1_tail": len(p1_te_nodes - p3_te_nodes),
        "p1_coverage_of_eval_universe": round(len(p3_te_nodes & p1_te_nodes) / max(len(p3_te_nodes), 1), 6),
        "self_loop_only_total": len(sl_only_set),
        "self_loop_only_in_p3_eval_universe": len(sl_only_set & p3_te_nodes),
    }
    return rec


def build_one_dataset(ds: str, *, force: bool = False) -> dict[str, Any]:
    cdir = CACHE_ROOT / ds
    mf_path = cdir / "cache_manifest.json"
    req_files = (
        "events_train.npz",
        "events_val.npz",
        "events_test.npz",
        "node_meta.npz",
        "active_vt_uuids.npz",
        "vocab.json",
        "tpl_w2v.npy",
        "tv_cat_seen.npy",
        "vb_scores.npz",
        "viewc_models.pkl",
        "cache_manifest.json",
    )
    if not force and all((cdir / fn).exists() for fn in req_files):
        mf = read_json(mf_path)
        if mf.get("version") == "p1_tc6_r10m_full_cache_v1":
            log(f"[CACHE {ds}] Already complete at {cdir}, skipping.")
            return mf

    df = check_disk_or_pause(f"pre_cache_{ds}")
    log(f"[CACHE {ds}] START (disk free: /={df['/']:.2f}GiB, .={df['.']:.2f}GiB)")
    t0 = perf_counter()

    proto = read_json(RESOLVED_SPLITS_JSON)
    assert ds in proto["datasets"], f"Unknown dataset {ds}"
    cdir.mkdir(parents=True, exist_ok=True)

    duck_sum = _run_duckdb_interval_build(ds, proto["datasets"][ds], cdir)
    log(
        f"[CACHE {ds}] DuckDB interval build done in {duck_sum['duckdb_total_sec']}s | "
        f"TR={duck_sum['splits']['train']['interval_edges']:,} "
        f"VA={duck_sum['splits']['val']['interval_edges']:,} "
        f"TE={duck_sum['splits']['test']['interval_edges']:,} "
        f"(self-loops dropped TR/VA/TE="
        f"{duck_sum['splits']['train']['dropped_self_loops']:,}/"
        f"{duck_sum['splits']['val']['dropped_self_loops']:,}/"
        f"{duck_sum['splits']['test']['dropped_self_loops']:,})"
    )

    check_disk_or_pause(f"mid_cache_w2v_{ds}")
    fv_sum = _build_w2v_and_view_models(ds, cdir, emb_dim=64, seed=0)
    reconcile = _reconcile_against_p3_metadata(ds, duck_sum, cdir)

    disk_bytes = sum(p.stat().st_size for p in cdir.rglob("*") if p.is_file())
    full_mf = {
        "version": "p1_tc6_r10m_full_cache_v1",
        "dataset": ds,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cache_dir": str(cdir),
        "duckdb_interval": duck_sum,
        "features_and_views": fv_sum,
        "p3_reconciliation": reconcile,
        "cache_disk_mib": round(disk_bytes / float(1024**2), 2),
        "total_cache_sec": round(perf_counter() - t0, 3),
        "sha256": {
            fn: sha256_file(cdir / fn)
            for fn in ("events_train.npz", "events_val.npz", "events_test.npz", "node_meta.npz", "tpl_w2v.npy")
        },
    }
    write_json(mf_path, full_mf)
    log(
        f"[CACHE {ds}] DONE in {full_mf['total_cache_sec']}s | disk={full_mf['cache_disk_mib']:.1f}MiB | "
        f"W2V={fv_sum['w2v_build_sec']}s VB={fv_sum['vb_fit_sec']}s+{fv_sum['vb_score_sec']}s VC={fv_sum['vc_fit_sec']}s | "
        f"eval_cov={reconcile['test_node_overlap']['p1_coverage_of_eval_universe']:.6f} "
        f"sl_only_in_eval={reconcile['test_node_overlap']['self_loop_only_in_p3_eval_universe']}"
    )
    return full_mf


def main() -> None:
    ap = argparse.ArgumentParser(description="Build TC6-aligned R10-M F2/P1 caches.")
    ap.add_argument("--datasets", nargs="+", default=list(S0_DATASET_ORDER))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        build_one_dataset(ds, force=args.force)


if __name__ == "__main__":
    main()
