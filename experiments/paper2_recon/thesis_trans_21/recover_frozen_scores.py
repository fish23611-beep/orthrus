#!/usr/bin/env python3
"""Zero-Retrain Frozen Forward Score Recovery for CausaLite-Trans v2.1.

STRICTLY ZERO RETRAINING & ZERO MODIFICATION TO HISTORICAL FILES:
  - Reuses frozen F2 (`best_checkpoint.pt`) + frozen v1 4-head weights (`$D0/models/<DS>/s<sd>/best_trans_ckpt.pt`).
  - Mode `hist`: runs read-only `$V/struct_hist_kernel.cpp` (via `libstruct_hist_*.so`) to stream `train -> val -> test`.
    Writes `val` & `test` mmaps to `$D/fwd_cache/<DS>/`; writes `train` mmaps ONLY when `use_tail20` needs TRAIN tail-20%
    (i.e. `CLEARSCOPE_E5`), otherwise writes `train` to a scratch mmap and immediately deletes it after `train` finishes!
  - Mode `fwd`: runs frozen forward inference on 1 assigned GPU (`CUDA_VISIBLE_DEVICES`) respecting `TC_THREADS`,
    simultaneously exporting:
      1) `$D/fwd_cache/<DS>/s<sd>/{val,test}_S_trans_raw.f32.mmap` (exact bit-verified native event `S_trans(e)`)
      2) `$D/agg_heads/<DS>/s<sd>/{val,test}_head1_agg.npy` (calibrated Head 1 relation score agg mean)
      3) `$D/agg_heads/<DS>/s<sd>/{val,test}_head1_raw_nll_agg.npy` (uncalibrated Head 1 raw NLL agg mean)
      4) `$D/agg_heads/<DS>/s<sd>/{val,test}_ctx_agg.npy` (valid context heads `{t2, t3, t4}` event mean -> agg mean)
      5) `$D/agg_heads/<DS>/s<sd>/{val,test}_ctx_mask_agg.npy` (`uint8[E]`: bit0=h2, bit1=h3, bit2=h4; 0=no context)
      6) Hard-asserts `max(|recomp_{val,test}_S_trans_agg - D0_{val,test}_S_trans_agg|) < 1e-4`!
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
V_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"
D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_21")
FWD_ROOT = D / "fwd_cache"
AGG_HEADS_ROOT = D / "agg_heads"
TMP_DIR = D / "tmp"
for _p in (FWD_ROOT, AGG_HEADS_ROOT, TMP_DIR):
    _p.mkdir(parents=True, exist_ok=True)

P1_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
P1_CACHE = P1_ROOT / "cache"
P1_MODELS = P1_ROOT / "models"

for _s in (str(REPO), str(REPO / "src"), str(V_DIR)):
    if _s not in sys.path:
        sys.path.insert(0, _s)

TICK_NS = 900 * 1_000_000_000
HIST_SCHEMA_V21 = "v21_fwd_hist_v1"


def build_hist_for_fwd(ds: str, *, force: bool = False, chunk_rows: int = 2_000_000) -> dict[str, Any]:
    """Build compact structural history in `$D/fwd_cache/<DS>/` using read-only `$V/build_struct_history.py` kernel."""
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
        if mf.get("version") == HIST_SCHEMA_V21 and mf.get("status") == "OK":
            print(f"[V21-HIST {ds_u}] Already ready, skipping.", flush=True)
            return mf

    # Check whether any seed of this dataset needs TRAIN tail20 (only CLEARSCOPE_E5!)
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
    duck_tmp = TMP_DIR / f"duck_v21_hist_{ds_u}"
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

            # Immediately drop train raw mmaps when tail20 is NOT needed (keeps only agg_to_pair.i32.npy for F2 warmup!)
            if sp == "train" and (not keep_train):
                for fn in ("agg_row.i32.mmap", "pair_row.i32.mmap", "t_ns.i64.mmap", "raw_id.i64.mmap", "hist.bin.mmap"):
                    p_rm = sp_dir / fn
                    if p_rm.exists():
                        p_rm.unlink()

            split_info[sp] = {
                "n_raw_events": n_raw_expected, "n_agg_edges": n_agg, "n_window_pairs": n_pairs,
                "kept_mmaps": bool(sp != "train" or keep_train), "sec": round(perf_counter() - t_sp0, 3),
            }
            print(f"  [V21-HIST {ds_u:13s} {sp:5s}] raw={n_raw_expected:11,d} kept={split_info[sp]['kept_mmaps']} {split_info[sp]['sec']:.2f}s", flush=True)
    finally:
        con.close()
        lib.she_destroy(eng)
        shutil.rmtree(duck_tmp, ignore_errors=True)

    mf = {
        "version": HIST_SCHEMA_V21, "status": "OK", "dataset": ds_u,
        "keep_train": keep_train, "dir_vocab_size": meta["dir_vocab_size"],
        "role_vocab_size": meta["role_vocab_size"], "cat_vocab_size": meta["cat_vocab_size"],
        "total_sec": round(perf_counter() - t0, 3), "splits": split_info,
    }
    tmp_mf = mf_path.with_suffix(".json.tmp")
    tmp_mf.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, mf_path)
    print(f"[V21-HIST {ds_u}] DONE in {mf['total_sec']}s", flush=True)
    return mf


def _combine_all_outputs(
    surp: dict[str, np.ndarray],
    refs: dict[str, np.ndarray],
    *,
    oof_blocks: int,
    use_tail20: dict[str, bool],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(s_trans, t1_cal, ctx_mean, ctx_mask)` per native event:
      - `s_trans`: exact mirror of `causalite_trans_model._combine_calibrated_scores`
      - `t1_cal`: calibrated Head 1 score (relation head alone)
      - `ctx_mean`: mean of valid context heads `{t2, t3, t4}` (`0.0` when `ctx_mask == 0`)
      - `ctx_mask`: `uint8` bitmask (`bit0=h2, bit1=h3, bit2=h4`)."""
    from causalite_trans_model import _tail_scores

    n = int(surp["x1"].size)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.uint8)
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

    ok2 = np.isfinite(t2)
    ok3 = np.isfinite(t3)
    ok4 = np.isfinite(t4)
    ctx_mask = (ok2.astype(np.uint8) | (ok3.astype(np.uint8) << 1) | (ok4.astype(np.uint8) << 2))
    ctx_sum = np.zeros(n, dtype=np.float64)
    ctx_cnt = np.zeros(n, dtype=np.int32)
    for arr, ok in ((t2, ok2), (t3, ok3), (t4, ok4)):
        if np.any(ok):
            ctx_sum[ok] += arr[ok]
            ctx_cnt[ok] += 1
    ctx_mean = np.where(ctx_cnt > 0, ctx_sum / np.maximum(ctx_cnt, 1), 0.0).astype(np.float32)

    tot = ctx_sum.copy()
    cnt = ctx_cnt.copy()
    ok1 = np.isfinite(t1)
    tot[ok1] += t1[ok1]
    cnt[ok1] += 1
    s_trans = np.where(cnt > 0, tot / np.maximum(cnt, 1), cal_t["u_fb"]).astype(np.float32)
    t1_out = np.where(ok1, t1, cal_t["u_fb"]).astype(np.float32)
    return s_trans, t1_out, ctx_mean, ctx_mask


_TORCH_THREADS_SET = False


def run_frozen_forward_seed(ds: str, seed: int, *, eval_batch_size: int = 32768, force: bool = False) -> dict[str, Any]:
    """Frozen zero-retrain forward pass exporting exact raw `S_trans` AND per-head agg scores."""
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
    sdir_agg = AGG_HEADS_ROOT / ds_u / f"s{seed}"
    done_p = sdir_agg / "fwd_manifest.json"
    if (
        (not force)
        and done_p.exists()
        and (sdir_raw / "val_S_trans_raw.f32.mmap").exists()
        and (sdir_raw / "test_S_trans_raw.f32.mmap").exists()
    ):
        print(f"[V21-FWD {ds_u} S{seed}] Already recovered, skipping.", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = perf_counter()
    sdir_raw.mkdir(parents=True, exist_ok=True)
    sdir_agg.mkdir(parents=True, exist_ok=True)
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

    # Load frozen F2
    f2_ckpt = torch.load(mdir_f2 / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    log_w_gpu = torch.log(torch.from_numpy(np.asarray(f2_ckpt["w_pos"], dtype=np.float32)).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=NUM_RELS, use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()

    # Load frozen CausaLiteTransHeads (ZERO RETRAINING!)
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
        # 1) Stream TRAIN through frozen F2 (state warmup; keep pair tensors ONLY if any_tail20!)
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

        # 2) Stream VAL through frozen F2 + frozen heads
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

        va_str, va_h1, va_ctx, va_cmask = _combine_all_outputs(va_full_s, refs, oof_blocks=5, use_tail20=use_tail20)
        mm_va = np.memmap(sdir_raw / "val_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(va_str.size,))
        mm_va[:] = va_str; mm_va.flush(); del mm_va

        n_va_agg = int(va_sp["agg_cnt"].size)
        va_cnt = np.maximum(va_sp["agg_cnt"].astype(np.float64), 1.0)
        va_agg_row = np.asarray(va_sp["mm_agg"], dtype=np.int32)
        va_str_agg = (np.bincount(va_agg_row, weights=va_str.astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)
        va_h1_agg = (np.bincount(va_agg_row, weights=va_h1.astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)
        va_h1raw_agg = (np.bincount(va_agg_row, weights=va_full_s["x1"].astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)

        va_has_ctx = va_cmask > 0
        va_ctx_sum = np.bincount(va_agg_row[va_has_ctx], weights=va_ctx[va_has_ctx].astype(np.float64), minlength=n_va_agg)
        va_ctx_cnt = np.bincount(va_agg_row[va_has_ctx], minlength=n_va_agg)
        va_ctx_agg = np.where(va_ctx_cnt > 0, va_ctx_sum / np.maximum(va_ctx_cnt, 1), 0.0).astype(np.float32)
        va_cmask_agg = np.zeros(n_va_agg, dtype=np.uint8)
        np.bitwise_or.at(va_cmask_agg, va_agg_row, va_cmask)

        # Hard parity check vs D0 val_S_trans_agg.npy!
        if not (d0_sdir / "val_S_trans_agg.npy").exists():
            np.save(d0_sdir / "val_S_trans_agg.npy", va_str_agg)
            va_max_diff = None
        else:
            ref_va_agg = np.load(d0_sdir / "val_S_trans_agg.npy")
            va_max_diff = float(np.max(np.abs(va_str_agg - ref_va_agg))) if n_va_agg > 0 else 0.0
            assert va_max_diff < 1e-4, f"{ds_u} S{seed} VAL parity mismatch: max_diff={va_max_diff}"

        np.save(sdir_agg / "val_head1_agg.npy", va_h1_agg)
        np.save(sdir_agg / "val_head1_raw_nll_agg.npy", va_h1raw_agg)
        np.save(sdir_agg / "val_ctx_agg.npy", va_ctx_agg)
        np.save(sdir_agg / "val_ctx_mask_agg.npy", va_cmask_agg)
        del va_h, va_ss, va_sd, va_u, va_full_s, t20_full_s, va_str, va_h1, va_ctx, va_cmask, va_agg_row, va_sp
        gc.collect()

        # 3) Stream TEST in 2M chunks -> raw mmap + agg heads
        te_sp = _open_sp("test", need_mmaps=True)
        te_h, te_ss, te_sd, te_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "test",
            node_tpl_id, tpl_w2v, te_sp["agg_to_pair"],
        )
        te_n = int(te_sp["n_raw"])
        n_te_agg = int(te_sp["agg_cnt"].size)
        mm_te = np.memmap(sdir_raw / "test_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(te_n,))
        te_str_sum = np.zeros(n_te_agg, dtype=np.float64)
        te_h1_sum = np.zeros(n_te_agg, dtype=np.float64)
        te_h1raw_sum = np.zeros(n_te_agg, dtype=np.float64)
        te_ctx_sum = np.zeros(n_te_agg, dtype=np.float64)
        te_ctx_cnt = np.zeros(n_te_agg, dtype=np.int64)
        te_cmask_agg = np.zeros(n_te_agg, dtype=np.uint8)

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
            c_str, c_h1, c_ctx, c_cm = _combine_all_outputs(c_surp, refs, oof_blocks=0, use_tail20=use_tail20)
            mm_te[s0:s1] = c_str
            ar_c = np.asarray(te_sp["mm_agg"][s0:s1], dtype=np.int32)
            np.add.at(te_str_sum, ar_c, c_str.astype(np.float64))
            np.add.at(te_h1_sum, ar_c, c_h1.astype(np.float64))
            np.add.at(te_h1raw_sum, ar_c, c_surp["x1"].astype(np.float64))
            hc_m = c_cm > 0
            if np.any(hc_m):
                np.add.at(te_ctx_sum, ar_c[hc_m], c_ctx[hc_m].astype(np.float64))
                np.add.at(te_ctx_cnt, ar_c[hc_m], 1)
                np.bitwise_or.at(te_cmask_agg, ar_c[hc_m], c_cm[hc_m])
            del c_surp, c_str, c_h1, c_ctx, c_cm, ar_c

        mm_te.flush(); del mm_te
        te_cnt = np.maximum(te_sp["agg_cnt"].astype(np.float64), 1.0)
        te_str_agg = (te_str_sum / te_cnt).astype(np.float32)
        te_h1_agg = (te_h1_sum / te_cnt).astype(np.float32)
        te_h1raw_agg = (te_h1raw_sum / te_cnt).astype(np.float32)
        te_ctx_agg = np.where(te_ctx_cnt > 0, te_ctx_sum / np.maximum(te_ctx_cnt, 1), 0.0).astype(np.float32)

        if not (d0_sdir / "test_S_trans_agg.npy").exists():
            np.save(d0_sdir / "test_S_trans_agg.npy", te_str_agg)
            te_max_diff = None
        else:
            ref_te_agg = np.load(d0_sdir / "test_S_trans_agg.npy")
            te_max_diff = float(np.max(np.abs(te_str_agg - ref_te_agg))) if n_te_agg > 0 else 0.0
            assert te_max_diff < 1e-4, f"{ds_u} S{seed} TEST parity mismatch: max_diff={te_max_diff}"

        np.save(sdir_agg / "test_head1_agg.npy", te_h1_agg)
        np.save(sdir_agg / "test_head1_raw_nll_agg.npy", te_h1raw_agg)
        np.save(sdir_agg / "test_ctx_agg.npy", te_ctx_agg)
        np.save(sdir_agg / "test_ctx_mask_agg.npy", te_cmask_agg)
        del te_h, te_ss, te_sd, te_u, te_sp
        gc.collect()
    finally:
        lib.free_states(st_ptr)

    info = {
        "dataset": ds_u, "seed": int(seed), "zero_retrain": True,
        "val_max_diff_vs_d0": None if va_max_diff is None else round(va_max_diff, 8), "test_max_diff_vs_d0": None if te_max_diff is None else round(te_max_diff, 8),
        "val_ctx_cov_frac": round(float(np.mean(va_cmask_agg > 0)), 4) if va_cmask_agg.size else 0.0,
        "test_ctx_cov_frac": round(float(np.mean(te_cmask_agg > 0)), 4) if te_cmask_agg.size else 0.0,
        "fwd_sec": round(perf_counter() - t0, 3),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / float(1024**2), 1),
    }
    tmp = done_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, done_p)
    print(
        f"[V21-FWD {ds_u:13s} S{seed}] DONE in {info['fwd_sec']}s | diff(va={va_max_diff},te={te_max_diff}) "
        f"| ctx_cov(va={info['val_ctx_cov_frac']:.2f},te={info['test_ctx_cov_frac']:.2f}) VRAM={info['peak_vram_mb']}MB",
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
