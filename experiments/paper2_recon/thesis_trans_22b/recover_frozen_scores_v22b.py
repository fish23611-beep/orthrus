#!/usr/bin/env python3
"""Zero-Retrain Frozen Forward Score Recovery for CausaLite-Trans v2.2.

Strictly read-only on `$D0` (`/mnt/datadisk/yby/mstc/thesis_clear_trans_run`), `$D1`, and `P1_*` caches.
Writes ONLY into `$D = /mnt/datadisk/yby/mstc/thesis_trans_22/fwd_cache/`.
Reuses frozen F2 + frozen v1 4-head weights (`$D0/models/<DS>/s<sd>/best_trans_ckpt.pt`) to recover
exact bit-verified `val_S_trans_raw.f32.mmap` and `test_S_trans_raw.f32.mmap` (hard-asserting
`max(|recomp_agg - D0_agg|) < 1e-4`), keeping peak disk usage safe by supporting per-dataset wave cleanup.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO = (Path(__file__).resolve().parents[3])
V1_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"
D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_22b")
FWD_ROOT = D / "cache/fwd_cache"
TMP_DIR = D / "tmp"
for _p in (FWD_ROOT, TMP_DIR):
    _p.mkdir(parents=True, exist_ok=True)

P1_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
P1_CACHE = P1_ROOT / "cache"
P1_MODELS = P1_ROOT / "models"

for _s in (str(REPO), str(REPO / "src"), str(V1_DIR)):
    if _s not in sys.path:
        sys.path.insert(0, _s)

TICK_NS = 900 * 1_000_000_000
HIST_SCHEMA_V22 = "v22_fwd_hist_v1"


def build_hist_for_fwd(ds: str, *, force: bool = False, chunk_rows: int = 2_000_000) -> dict[str, Any]:
    import duckdb
    from build_struct_history import (
        EVENT_HIST_DTYPE,
        build_node_parent_dirs_and_train_vocabs,
        build_window_pairs_numpy,
        get_she_lib,
    )
    from src.recon.data_loader import DEFAULT_RESOLVED_SPLITS, R10M_OPS, REL10_ORDER

    ds_u = ds.upper()
    out_dir = FWD_ROOT / ds_u
    mf_path = out_dir / "manifest.json"
    if (not force) and mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if mf.get("version") == HIST_SCHEMA_V22 and mf.get("status") == "OK":
            print(f"[V22-HIST {ds_u}] Already ready, skipping.", flush=True)
            return mf

    tsum0 = json.loads((D0 / f"models/{ds_u}/s0/trans_train_summary.json").read_text(encoding="utf-8"))
    keep_train = any(bool(v) for v in tsum0.get("use_tail20", {}).values())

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

    proto = json.loads(Path(DEFAULT_RESOLVED_SPLITS).read_text(encoding="utf-8"))
    ds_proto = proto["datasets"][ds_u]["main"]
    pdir = Path(ds_proto["parquet_dir"])
    raw_mf = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    ev_paths = [str(pdir / "event_table" / fn) for fn in raw_mf["tables"]["event_table"]["files"]]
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
    assert eng

    tc_threads = max(1, int(os.environ.get("TC_THREADS", "4")))
    duck_tmp = TMP_DIR / f"duck_v22_hist_{ds_u}"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{duck_tmp}';")
    con.execute(f"SET threads={tc_threads};")
    con.execute("SET memory_limit='40GB';")

    f0_esc = ev_paths[0].replace("'", "''")
    desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f0_esc}')").fetchall()
    col_types = {str(r[0]): str(r[1]).upper() for r in desc}
    has_native_id = ("_id" in col_types) and any(k in col_types["_id"] for k in ("INT", "BIGINT", "HUGEINT"))

    split_info: dict[str, Any] = {}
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

            bounds = ds_proto["day_boundaries_et"][sp]
            cond = " OR ".join(
                f"(CAST(timestamp_rec AS BIGINT) > {int(d['start_ns'])} AND CAST(timestamp_rec AS BIGINT) < {int(d['end_ns'])})"
                for d in bounds
            )
            use_native = False
            if has_native_id and n_raw_expected > 0:
                chk = con.execute(f"""
                    SELECT COUNT(*), COUNT(DISTINCT CAST(_id AS BIGINT)),
                           SUM(CASE WHEN _id IS NULL THEN 1 ELSE 0 END)
                    FROM read_parquet([{ev_flist}])
                    WHERE src_index_id != dst_index_id AND operation IN ({rel_sql}) AND ({cond});
                """).fetchone()
                assert int(chk[0]) == n_raw_expected
                use_native = (int(chk[0]) == int(chk[1])) and (int(chk[2] or 0) == 0)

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
                for d_b in sorted(bounds, key=lambda d: int(d["start_ns"])):
                    d_cond = f"(CAST(timestamp_rec AS BIGINT) > {int(d_b['start_ns'])} AND CAST(timestamp_rec AS BIGINT) < {int(d_b['end_ns'])})"
                    if use_native:
                        sql = f"""
                            SELECT CAST(timestamp_rec AS BIGINT) AS t_ns, CAST(_id AS BIGINT) AS raw_id,
                                   CAST(src_index_id AS INTEGER) AS src, CAST(dst_index_id AS INTEGER) AS dst,
                                   CAST({rel_case} AS TINYINT) AS rel
                            FROM read_parquet([{ev_flist}])
                            WHERE src_index_id != dst_index_id AND operation IN ({rel_sql}) AND {d_cond}
                            ORDER BY t_ns ASC, raw_id ASC;
                        """
                    else:
                        sql = f"""
                            SELECT CAST(timestamp_rec AS BIGINT) AS t_ns,
                                   (CAST({fidx_case} AS BIGINT) << 40) | CAST(file_row_number AS BIGINT) AS raw_id,
                                   CAST(src_index_id AS INTEGER) AS src, CAST(dst_index_id AS INTEGER) AS dst,
                                   CAST({rel_case} AS TINYINT) AS rel
                            FROM read_parquet([{ev_flist}], filename=true, file_row_number=true)
                            WHERE src_index_id != dst_index_id AND operation IN ({rel_sql}) AND {d_cond}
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
                        assert err == 0

            written = ctypes.c_int64(0)
            mism = int(lib.she_end_split(eng, ctypes.byref(written)))
            assert mism == 0 and int(written.value) == n_raw_expected
            mm_agg.flush(); mm_pair.flush(); mm_tns.flush(); mm_rid.flush(); mm_hist.flush()
            del mm_agg, mm_pair, mm_tns, mm_rid, mm_hist, a_src, a_dst, a_rel, a_tf, a_tl, a_cnt, a_to_pair
            gc.collect()

            if sp == "train" and (not keep_train):
                for fn in ("agg_row.i32.mmap", "pair_row.i32.mmap", "t_ns.i64.mmap", "raw_id.i64.mmap", "hist.bin.mmap"):
                    p_rm = sp_dir / fn
                    if p_rm.exists():
                        p_rm.unlink()

            split_info[sp] = {
                "n_raw_events": n_raw_expected, "n_agg_edges": n_agg, "n_window_pairs": n_pairs,
                "kept_mmaps": bool(sp != "train" or keep_train), "sec": round(perf_counter() - t_sp0, 3),
            }
            print(f"  [V22-HIST {ds_u:13s} {sp:5s}] raw={n_raw_expected:11,d} kept={split_info[sp]['kept_mmaps']} {split_info[sp]['sec']:.2f}s", flush=True)
    finally:
        con.close()
        lib.she_destroy(eng)
        shutil.rmtree(duck_tmp, ignore_errors=True)

    mf = {
        "version": HIST_SCHEMA_V22, "status": "OK", "dataset": ds_u,
        "keep_train": keep_train, "dir_vocab_size": meta["dir_vocab_size"],
        "role_vocab_size": meta["role_vocab_size"], "cat_vocab_size": meta["cat_vocab_size"],
        "total_sec": round(perf_counter() - t0, 3), "splits": split_info,
    }
    tmp_mf = mf_path.with_suffix(".json.tmp")
    tmp_mf.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, mf_path)
    print(f"[V22-HIST {ds_u}] DONE in {mf['total_sec']}s", flush=True)
    return mf


def _combine_s_trans(
    surp: dict[str, np.ndarray],
    refs: dict[str, np.ndarray],
    *,
    oof_blocks: int,
    use_tail20: dict[str, bool],
) -> np.ndarray:
    from causalite_trans_model import _tail_scores

    n = int(surp["x1"].size)
    if n == 0:
        return np.empty(0, np.float32)
    cal_t: dict[str, np.ndarray] = {}
    for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
        vals = surp[k]
        valid = np.isfinite(vals)
        out_k = np.full(n, np.nan, dtype=np.float32)
        if not np.any(valid):
            cal_t[k] = out_k
            continue
        if oof_blocks > 1 and (not use_tail20.get(k, False)):
            edges = np.linspace(0, n, oof_blocks + 1, dtype=np.int64)
            for bi in range(oof_blocks):
                b0, b1 = int(edges[bi]), int(edges[bi + 1])
                if b1 <= b0:
                    continue
                v_blk = valid[b0:b1]
                if not np.any(v_blk):
                    continue
                mask_ref = valid.copy()
                mask_ref[b0:b1] = False
                ref_arr = np.sort(vals[mask_ref])
                if ref_arr.size < 30:
                    ref_arr = refs[k]
                sub = np.full(b1 - b0, np.nan, dtype=np.float32)
                sub[v_blk] = _tail_scores(ref_arr, vals[b0:b1][v_blk])
                out_k[b0:b1] = sub
        else:
            out_k[valid] = _tail_scores(refs[k], vals[valid])
        cal_t[k] = out_k

    t1 = cal_t["x1"]
    t2 = cal_t["x2"]
    t3 = cal_t["x3"]
    m4 = np.isfinite(cal_t["x4a"]) & np.isfinite(cal_t["x4b"])
    t4 = np.where(m4, 0.5 * (cal_t["x4a"] + cal_t["x4b"]), np.nan).astype(np.float32)

    tot = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int32)
    for arr in (t1, t2, t3, t4):
        ok = np.isfinite(arr)
        if np.any(ok):
            tot[ok] += arr[ok]
            cnt[ok] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), cal_t["u_fb"]).astype(np.float32)


_TORCH_THREADS_SET = False


def run_frozen_forward_seed(ds: str, seed: int, *, eval_batch_size: int = 32768, force: bool = False) -> dict[str, Any]:
    global _TORCH_THREADS_SET
    import torch
    from causalite_trans_model import (
        CausaLiteTransHeads,
        EVENT_HIST_DTYPE,
        NUM_RELS,
        _eval_surprises_stream,
        _load_win_pair_lib,
        extract_f2_pair_reprs_for_split,
    )
    from paper2.streaming_model import RelationMLPFrontend

    if not _TORCH_THREADS_SET:
        tc_t = max(1, int(os.environ.get("TC_THREADS", "4")))
        torch.set_num_threads(tc_t)
        torch.set_num_interop_threads(1)
        _TORCH_THREADS_SET = True

    ds_u = ds.upper()
    hdir = FWD_ROOT / ds_u
    sdir_raw = hdir / f"s{seed}"
    done_p = sdir_raw / "fwd_manifest.json"
    if (
        (not force)
        and done_p.exists()
        and (sdir_raw / "val_S_trans_raw.f32.mmap").exists()
        and (sdir_raw / "test_S_trans_raw.f32.mmap").exists()
    ):
        print(f"[V22-FWD {ds_u} S{seed}] Already recovered, skipping.", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = perf_counter()
    sdir_raw.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()

    h_mf = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    cdir = P1_CACHE / ds_u
    mdir_f2 = P1_MODELS / ds_u / f"s{seed}"
    d0_sdir = D0 / "models" / ds_u / f"s{seed}"

    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    with np.load(hdir / "node_struct_meta.npz") as sm:
        node_parent_dir = np.ascontiguousarray(sm["node_parent_dir"], dtype=np.int32)
        dir_train_vocab = np.ascontiguousarray(sm["dir_train_vocab"], dtype=np.int32)
        role_train_vocab = np.ascontiguousarray(sm["role_train_vocab"], dtype=np.int32)
        cat_train_vocab = np.ascontiguousarray(sm["cat_train_vocab"], dtype=np.int32)

    node_role_v = np.ascontiguousarray(role_train_vocab[node_role_id], dtype=np.int32)
    node_dir_v = np.ascontiguousarray(dir_train_vocab[node_parent_dir], dtype=np.int32)
    node_cat_v = np.ascontiguousarray(cat_train_vocab[node_cat_id], dtype=np.int32)
    num_nodes = int(node_types.size)

    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    static_dim = 3 + int(tpl_w2v.shape[1])
    tpl_feats = np.zeros((int(tpl_w2v.shape[0]), static_dim), dtype=np.float32)
    tpl_feats[np.arange(tpl_w2v.shape[0]), tpl_types] = 1.0
    tpl_feats[:, 3:] = tpl_w2v
    tpl_gpu = torch.from_numpy(tpl_feats).to(device, non_blocking=True)

    f2_ckpt = torch.load(mdir_f2 / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    log_w_gpu = torch.log(torch.from_numpy(np.asarray(f2_ckpt["w_pos"], dtype=np.float32)).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=NUM_RELS, use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()

    tr_ckpt = torch.load(d0_sdir / "best_trans_ckpt.pt", map_location="cpu", weights_only=False)
    use_tail20 = dict(tr_ckpt["use_tail20"])
    any_tail20 = any(bool(v) for v in use_tail20.values())
    model = CausaLiteTransHeads(
        int(tr_ckpt["dir_vocab_size"]), int(tr_ckpt["role_vocab_size"]), int(tr_ckpt["cat_vocab_size"]),
        hidden=int(tr_ckpt["hidden"]), dropout=0.1,
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in tr_ckpt["model_state_dict"].items()})
    model.eval()

    def _open_sp(sp: str, *, need_mmaps: bool = True) -> dict[str, Any]:
        sp_dir = hdir / sp
        n_r = int(h_mf["splits"][sp]["n_raw_events"])
        with np.load(cdir / f"events_{sp}.npz") as z:
            asrc = np.ascontiguousarray(z["src"], dtype=np.int32)
            adst = np.ascontiguousarray(z["dst"], dtype=np.int32)
            arel = np.ascontiguousarray(z["rel"], dtype=np.int8)
            acnt = np.ascontiguousarray(z["count"], dtype=np.int32)
        d_out: dict[str, Any] = {
            "n_raw": n_r, "agg_src": asrc, "agg_dst": adst, "agg_rel": arel, "agg_cnt": acnt,
            "agg_to_pair": np.load(sp_dir / "agg_to_pair.i32.npy"),
        }
        if need_mmaps:
            d_out["mm_agg"] = np.memmap(sp_dir / "agg_row.i32.mmap", dtype=np.int32, mode="r", shape=(n_r,))
            d_out["mm_pair"] = np.memmap(sp_dir / "pair_row.i32.mmap", dtype=np.int32, mode="r", shape=(n_r,))
            d_out["mm_tns"] = np.memmap(sp_dir / "t_ns.i64.mmap", dtype=np.int64, mode="r", shape=(n_r,))
            d_out["mm_hist"] = np.memmap(sp_dir / "hist.bin.mmap", dtype=EVENT_HIST_DTYPE, mode="r", shape=(n_r,))
        return d_out

    lib = _load_win_pair_lib()
    st_ptr = lib.alloc_states(num_nodes)
    assert st_ptr
    try:
        tr_sp = _open_sp("train", need_mmaps=any_tail20)
        tr_h, tr_ss, tr_sd, tr_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "train",
            node_tpl_id, tpl_w2v, tr_sp["agg_to_pair"],
        )
        t20_full_s = None
        if any_tail20:
            tr_n = int(tr_sp["n_raw"])
            t20_cut = int(tr_ckpt["tail20_t_cut"])
            t20_start = int(np.searchsorted(tr_sp["mm_tns"], t20_cut, side="left"))
            t20_idx = np.arange(t20_start, tr_n, dtype=np.int64)
            t20_full_s = _eval_surprises_stream(
                model, tr_sp["mm_hist"], tr_sp["mm_agg"], tr_sp["mm_pair"],
                tr_sp["agg_src"], tr_sp["agg_dst"], tr_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, tr_h, tr_ss, tr_sd, tr_u, device,
                indices=t20_idx, batch_size=eval_batch_size,
            )
        del tr_h, tr_ss, tr_sd, tr_u, tr_sp
        gc.collect()

        va_sp = _open_sp("val", need_mmaps=True)
        va_h, va_ss, va_sd, va_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "val",
            node_tpl_id, tpl_w2v, va_sp["agg_to_pair"],
        )
        va_full_s = _eval_surprises_stream(
            model, va_sp["mm_hist"], va_sp["mm_agg"], va_sp["mm_pair"],
            va_sp["agg_src"], va_sp["agg_dst"], va_sp["agg_rel"],
            node_types, node_role_v, node_dir_v, node_cat_v,
            dir_train_vocab, role_train_vocab, va_h, va_ss, va_sd, va_u, device,
            batch_size=eval_batch_size,
        )

        refs: dict[str, np.ndarray] = {}
        for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
            src_d = t20_full_s if (use_tail20.get(k, False) and t20_full_s is not None) else va_full_s
            arr = src_d[k]
            ok = np.isfinite(arr)
            refs[k] = np.sort(arr[ok].astype(np.float32)) if np.any(ok) else np.array([0.0], dtype=np.float32)

        va_str = _combine_s_trans(va_full_s, refs, oof_blocks=5, use_tail20=use_tail20)
        mm_va = np.memmap(sdir_raw / "val_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(va_str.size,))
        mm_va[:] = va_str; mm_va.flush(); del mm_va

        n_va_agg = int(va_sp["agg_cnt"].size)
        va_cnt = np.maximum(va_sp["agg_cnt"].astype(np.float64), 1.0)
        va_agg_row = np.asarray(va_sp["mm_agg"], dtype=np.int32)
        va_str_agg = (np.bincount(va_agg_row, weights=va_str.astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)
        ref_va_agg = np.load(d0_sdir / "val_S_trans_agg.npy")
        va_max_diff = float(np.max(np.abs(va_str_agg - ref_va_agg))) if n_va_agg > 0 else 0.0
        assert va_max_diff < 1e-4, f"{ds_u} S{seed} VAL parity mismatch: max_diff={va_max_diff}"
        del va_h, va_ss, va_sd, va_u, va_full_s, t20_full_s, va_str, va_agg_row, va_sp
        gc.collect()

        te_sp = _open_sp("test", need_mmaps=True)
        te_h, te_ss, te_sd, te_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "test",
            node_tpl_id, tpl_w2v, te_sp["agg_to_pair"],
        )
        te_n = int(te_sp["n_raw"])
        n_te_agg = int(te_sp["agg_cnt"].size)
        mm_te = np.memmap(sdir_raw / "test_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(te_n,))
        te_str_sum = np.zeros(n_te_agg, dtype=np.float64)

        te_chunk = 2_000_000
        for s0 in range(0, te_n, te_chunk):
            s1 = min(te_n, s0 + te_chunk)
            idx_c = np.arange(s0, s1, dtype=np.int64)
            c_surp = _eval_surprises_stream(
                model, te_sp["mm_hist"], te_sp["mm_agg"], te_sp["mm_pair"],
                te_sp["agg_src"], te_sp["agg_dst"], te_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, te_h, te_ss, te_sd, te_u, device,
                indices=idx_c, batch_size=eval_batch_size,
            )
            c_str = _combine_s_trans(c_surp, refs, oof_blocks=0, use_tail20=use_tail20)
            mm_te[s0:s1] = c_str
            ar_c = np.asarray(te_sp["mm_agg"][s0:s1], dtype=np.int32)
            np.add.at(te_str_sum, ar_c, c_str.astype(np.float64))
            del c_surp, c_str, ar_c

        mm_te.flush(); del mm_te
        te_cnt = np.maximum(te_sp["agg_cnt"].astype(np.float64), 1.0)
        te_str_agg = (te_str_sum / te_cnt).astype(np.float32)
        ref_te_agg = np.load(d0_sdir / "test_S_trans_agg.npy")
        te_max_diff = float(np.max(np.abs(te_str_agg - ref_te_agg))) if n_te_agg > 0 else 0.0
        assert te_max_diff < 1e-4, f"{ds_u} S{seed} TEST parity mismatch: max_diff={te_max_diff}"
        del te_h, te_ss, te_sd, te_u, te_sp
        gc.collect()
    finally:
        lib.free_states(st_ptr)

    info = {
        "dataset": ds_u, "seed": int(seed), "zero_retrain": True,
        "val_max_diff_vs_d0": round(va_max_diff, 8), "test_max_diff_vs_d0": round(te_max_diff, 8),
        "fwd_sec": round(perf_counter() - t0, 3),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / float(1024**2), 1),
    }
    tmp = done_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, done_p)
    print(
        f"[V22-FWD {ds_u:13s} S{seed}] DONE in {info['fwd_sec']}s | diff(va={va_max_diff:.2e},te={te_max_diff:.2e}) VRAM={info['peak_vram_mb']}MB",
        flush=True,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hist", "fwd"), required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.mode == "hist":
        build_hist_for_fwd(args.dataset, force=args.force)
    else:
        for sd in [int(x.strip()) for x in args.seeds.split(",") if x.strip()]:
            run_frozen_forward_seed(args.dataset, sd, force=args.force)


if __name__ == "__main__":
    main()
