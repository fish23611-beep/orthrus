#!/usr/bin/env python3
"""Offline Post-VAL Snapshot Builder for CausaLite P1 `speed_v1` (STRICTLY ZERO TEST LEAKAGE).

Builds all frozen, label-free Post-VAL deployment state into `<out_dir>/<DS>_s<seed>/`:
  - `f2_post_val.bin`:          sparse `NodeStateV2` after TRAIN -> VAL
  - `struct_hist_post_val.bin`: sparse `StructHistEngine` after TRAIN -> VAL
  - `node_struct_meta.npz`:     `node_parent_dir`, TRAIN-only vocab maps, pre-mapped node vocab IDs
  - `trans_refs.npz`:           empirical upper-tail reference arrays (`x1, x2, x3, x4a, x4b, u_fb`)
  - `res_ref_hierarchy.npz`:    full-VAL residual shrinkage reference hierarchy (`by_rm, by_rel, glob`)
  - `pot_calibrators.npz`:      frozen VAL POT calibrators (`c`, `sh`, `t`)
  - `meta.json`:                hub thresholds, `m_pot`, calibrated thresholds, `val_f1_p90`, `tw_deploy`,
                                and honest `offline_prep_sec` timing.

Never reads `events_test.npz`, TEST Parquet data, or any GT labels.
"""
from __future__ import annotations

import os, sys
import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[5]
DEFAULT_P1_DATA = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/data_v2/phase2b_tc6_p1/20261222_p1_vs_9g")
DEFAULT_PY = os.environ.get("AUDIT_PY", sys.executable)
V2_CH3_DIR = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_ch3")


def _consume_split_stream(
    pipe_fh: Any,
    expected_sp_code: int,
    f2_streamer: Any,
    tr_model: Any,
    agg_ev: dict[str, np.ndarray],
    node_types: np.ndarray,
    node_role_v: np.ndarray,
    node_dir_v: np.ndarray,
    node_cat_v: np.ndarray,
    dir_train_vocab: np.ndarray,
    role_train_vocab: np.ndarray,
    device: Any,
    *,
    eval_batch_size: int = 32768,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Consume one split's raw event chunks from PY worker and return concatenated surprises + agg_row."""
    import p1_stream_common as sc
    import p1_struct_hist_fast as shf

    agg_src = np.ascontiguousarray(agg_ev["src"], dtype=np.int32)
    agg_dst = np.ascontiguousarray(agg_ev["dst"], dtype=np.int32)
    agg_rel = np.ascontiguousarray(agg_ev["rel"], dtype=np.int8)

    # Read TAG_SPLIT_START
    hdr = sc.read_exact(pipe_fh, sc.HDR_SIZE)
    tag, aux, _n_raw_exp, _pb = struct.unpack(sc.HDR_FMT, hdr)
    assert tag == sc.TAG_SPLIT_START and aux == expected_sp_code, f"Unexpected frame tag={tag} aux={aux}"

    parts_surp: dict[str, list[np.ndarray]] = {k: [] for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb")}
    parts_agg: list[np.ndarray] = []

    while True:
        hdr = sc.read_exact(pipe_fh, sc.HDR_SIZE)
        tag, aux, n_rows, _pb = struct.unpack(sc.HDR_FMT, hdr)
        if tag == sc.TAG_SPLIT_END:
            assert aux == expected_sp_code
            break
        assert tag == sc.TAG_CHUNK and aux == expected_sp_code, f"Unexpected tag={tag} aux={aux}"
        oa = np.empty(n_rows, dtype=np.int32)
        op = np.empty(n_rows, dtype=np.int32)
        ot = np.empty(n_rows, dtype=np.int64)
        oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
        sc.read_exact_into(pipe_fh, oa)
        sc.read_exact_into(pipe_fh, op)
        sc.read_exact_into(pipe_fh, ot)
        sc.read_exact_into(pipe_fh, oh)

        p_min, p_max = int(op.min()), int(op.max())
        min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
        base_p, bhsd, bu = f2_streamer.ensure_range(p_min, p_max, min_tick=min_tk)
        pl = op - base_p
        c_surp = sc.eval_trans_chunk_surprises(
            tr_model, oh, oa, pl, agg_src, agg_dst, agg_rel,
            node_types, node_role_v, node_dir_v, node_cat_v,
            dir_train_vocab, role_train_vocab, bhsd, bu, device,
            batch_size=eval_batch_size, need_u_fb=True,
        )
        for k in parts_surp:
            parts_surp[k].append(c_surp[k])
        parts_agg.append(oa)
        del op, ot, oh, pl, c_surp

    surp_all = {
        k: (np.concatenate(v) if v else np.empty(0, dtype=np.float32))
        for k, v in parts_surp.items()
    }
    agg_all = np.concatenate(parts_agg) if parts_agg else np.empty(0, dtype=np.int32)
    return surp_all, agg_all


def build_snapshot_for_dataset(
    ds: str,
    *,
    seed: int = 0,
    repo_root: Path = DEFAULT_REPO,
    p1_data_root: Path = DEFAULT_P1_DATA,
    snap_root: Path | None = None,
    py_exe: str = DEFAULT_PY,
    force: bool = False,
) -> dict[str, Any]:
    t_total0 = perf_counter()
    ds_u = ds.upper()
    s_root = Path(__file__).resolve().parent.parent
    out_root = snap_root if snap_root is not None else (s_root / "snapshots")
    snap_dir = out_root / f"{ds_u}_s{seed}"
    meta_p = snap_dir / "meta.json"
    if (not force) and meta_p.exists() and (snap_dir / "f2_post_val.bin").exists() and (snap_dir / "struct_hist_post_val.bin").exists():
        print(f"[SNAP {ds_u} S{seed}] Already exists at {snap_dir}, skipping.", flush=True)
        return json.loads(meta_p.read_text(encoding="utf-8"))

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(repo_root)

    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()

    import ch3_trans_backend as ch3b
    import p1_common as pc
    import p1_struct_hist_fast as shf
    import paper2.backend as be
    import paper2.backend_v2 as tf
    from causalite_trans_model import CausaLiteTransHeads, NUM_RELS
    from paper2.streaming_model import RelationMLPFrontend
    from recover_frozen_scores import _combine_all_outputs
    from v23_ch3_modules import build_ref_hierarchy, compute_residual_variants

    snap_dir.mkdir(parents=True, exist_ok=True)
    cdir = p1_data_root / "cache" / ds_u
    mdir_f2 = p1_data_root / f"models/{ds_u}/s{seed}"
    d0_sdir = pc.D0 / f"models/{ds_u}/s{seed}"

    # 1. Load static node metadata & frozen F2 / Trans checkpoints
    t0 = perf_counter()
    with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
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
    use_tail20 = {k: bool(v) for k, v in tr_ckpt["use_tail20"].items()}
    any_tail20 = any(use_tail20.values())
    t20_cut = int(tr_ckpt["tail20_t_cut"]) if any_tail20 else -1

    tr_model = CausaLiteTransHeads(
        int(tr_ckpt["dir_vocab_size"]), int(tr_ckpt["role_vocab_size"]), int(tr_ckpt["cat_vocab_size"]),
        hidden=int(tr_ckpt["hidden"]), dropout=0.1,
    ).to(device)
    tr_model.load_state_dict({k: v.to(device) for k, v in tr_ckpt["model_state_dict"].items()})
    tr_model.eval()
    win_lib = shf.get_win_pair_fast_lib()
    tr_eval = sc.TransChunkEvaluator(tr_model, device, batch_size=32768)
    torch.cuda.synchronize(device)
    t_load_models = perf_counter() - t0

    # 2. Launch PY worker (`build-snap`) to stream TRAIN -> VAL in parallel while GPY warms up F2 & runs VAL GPU!
    t_stream0 = perf_counter()
    worker_py = Path(__file__).resolve().parent / "p1_hist_stream_worker.py"
    env_py = dict(os.environ)
    env_py["CUDA_VISIBLE_DEVICES"] = ""
    env_py["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        py_exe, "-u", str(worker_py),
        "--mode", "build-snap",
        "--repo-root", str(repo_root),
        "--p1-cache-root", str(p1_data_root / "cache"),
        "--dataset", ds_u,
        "--snap-dir", str(snap_dir),
        "--emit-train-tail-cut", str(t20_cut),
        "--use-native-id", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, env=env_py, bufsize=1024 * 1024)
    assert proc.stdout is not None

    with np.load(cdir / "events_train.npz", allow_pickle=False) as ztr:
        tr_ev = {k: np.ascontiguousarray(ztr[k]) for k in ztr.files}
    with np.load(cdir / "events_val.npz", allow_pickle=False) as zva:
        va_ev = {k: np.ascontiguousarray(zva[k]) for k in zva.files}

    st_ptr = win_lib.alloc_states(num_nodes)
    assert st_ptr
    worker_stats: dict[str, Any] = {}
    try:
        # Step 2a: TRAIN F2 warmup (or tail20 Trans if needed, e.g. CLEARSCOPE_E5)
        t20_full_s = None
        if any_tail20:
            # Wait for worker to finish writing node_struct_meta.npz (happens before TAG_SPLIT_START)
            f2_tr = sc.TickSyncedF2Streamer(
                win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, tr_ev, node_tpl_id, tpl_w2v
            )
            try:
                # Peek wait until node_struct_meta.npz exists (actually written before TAG_SPLIT_START,
                # so read TAG_SPLIT_START after loading meta -> wait: we read meta inside a small wait loop or right after first byte)
                hdr_tr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                tag, aux, _nr, _pb = struct.unpack(sc.HDR_FMT, hdr_tr)
                assert tag == sc.TAG_SPLIT_START and aux == 0
                with np.load(snap_dir / "node_struct_meta.npz", allow_pickle=False) as sm:
                    dir_train_vocab = np.ascontiguousarray(sm["dir_train_vocab"], dtype=np.int32)
                    role_train_vocab = np.ascontiguousarray(sm["role_train_vocab"], dtype=np.int32)
                    node_role_v = np.ascontiguousarray(sm["node_role_v"], dtype=np.int32)
                    node_dir_v = np.ascontiguousarray(sm["node_dir_v"], dtype=np.int32)
                    node_cat_v = np.ascontiguousarray(sm["node_cat_v"], dtype=np.int32)

                parts_t20: dict[str, list[np.ndarray]] = {k: [] for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb")}
                tr_src = np.ascontiguousarray(tr_ev["src"], dtype=np.int32)
                tr_dst = np.ascontiguousarray(tr_ev["dst"], dtype=np.int32)
                tr_rel = np.ascontiguousarray(tr_ev["rel"], dtype=np.int8)
                while True:
                    hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                    tag, aux, n_rows, _pb = struct.unpack(sc.HDR_FMT, hdr)
                    if tag == sc.TAG_SPLIT_END:
                        assert aux == 0
                        break
                    assert tag == sc.TAG_CHUNK and aux == 0
                    oa = np.empty(n_rows, dtype=np.int32)
                    op = np.empty(n_rows, dtype=np.int32)
                    ot = np.empty(n_rows, dtype=np.int64)
                    oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                    sc.read_exact_into(proc.stdout, oa)
                    sc.read_exact_into(proc.stdout, op)
                    sc.read_exact_into(proc.stdout, ot)
                    sc.read_exact_into(proc.stdout, oh)
                    p_min, p_max = int(op.min()), int(op.max())
                    min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                    base_p, bhsd, bu = f2_tr.ensure_range(p_min, p_max, min_tick=min_tk)
                    c_s = tr_eval.eval_chunk(
                        oh, oa, op - base_p, tr_src, tr_dst, tr_rel,
                        node_types, node_role_v, node_dir_v, node_cat_v,
                        dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=True,
                    )
                    for k in parts_t20:
                        parts_t20[k].append(c_s[k])
                    del oa, op, ot, oh, c_s
                f2_tr.finish_remaining()
                t20_full_s = {k: (np.concatenate(v) if v else np.empty(0, dtype=np.float32)) for k, v in parts_t20.items()}
            finally:
                f2_tr.close()
        else:
            # Ultra-fast C warmup ONLY on TRAIN (zero F2 GPU forward, zero pair allocations!)
            t_s = np.ascontiguousarray(tr_ev["src"], dtype=np.int32)
            t_d = np.ascontiguousarray(tr_ev["dst"], dtype=np.int32)
            t_tf = np.ascontiguousarray(tr_ev["t_first"], dtype=np.int64)
            t_cnt = np.ascontiguousarray(tr_ev["count"], dtype=np.int32)
            t_rel = np.ascontiguousarray(tr_ev["rel"], dtype=np.int8)
            t_st = np.ascontiguousarray(tr_ev["stage"], dtype=np.int8)
            win_lib.warmup_split_states_only(
                st_ptr, int(t_s.size),
                t_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                t_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                t_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                node_tpl_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tpl_w2v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            del t_s, t_d, t_tf, t_cnt, t_rel, t_st
        del tr_ev
        gc.collect()

        # Step 2b: VAL F2 + Trans streaming from PY worker
        # Read TAG_SPLIT_START for VAL first so node_struct_meta.npz is guaranteed ready on disk!
        f2_va = sc.TickSyncedF2Streamer(
            win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, va_ev, node_tpl_id, tpl_w2v
        )
        try:
            hdr_va = sc.read_exact(proc.stdout, sc.HDR_SIZE)
            tag, aux, _nr, _pb = struct.unpack(sc.HDR_FMT, hdr_va)
            assert tag == sc.TAG_SPLIT_START and aux == 1
            if not any_tail20:
                with np.load(snap_dir / "node_struct_meta.npz", allow_pickle=False) as sm:
                    dir_train_vocab = np.ascontiguousarray(sm["dir_train_vocab"], dtype=np.int32)
                    role_train_vocab = np.ascontiguousarray(sm["role_train_vocab"], dtype=np.int32)
                    node_role_v = np.ascontiguousarray(sm["node_role_v"], dtype=np.int32)
                    node_dir_v = np.ascontiguousarray(sm["node_dir_v"], dtype=np.int32)
                    node_cat_v = np.ascontiguousarray(sm["node_cat_v"], dtype=np.int32)

            va_src = np.ascontiguousarray(va_ev["src"], dtype=np.int32)
            va_dst = np.ascontiguousarray(va_ev["dst"], dtype=np.int32)
            va_rel = np.ascontiguousarray(va_ev["rel"], dtype=np.int8)
            parts_va: dict[str, list[np.ndarray]] = {k: [] for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb")}
            parts_va_agg: list[np.ndarray] = []
            while True:
                hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                tag, aux, n_rows, _pb = struct.unpack(sc.HDR_FMT, hdr)
                if tag == sc.TAG_SPLIT_END:
                    assert aux == 1
                    break
                assert tag == sc.TAG_CHUNK and aux == 1
                oa = np.empty(n_rows, dtype=np.int32)
                op = np.empty(n_rows, dtype=np.int32)
                ot = np.empty(n_rows, dtype=np.int64)
                oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                sc.read_exact_into(proc.stdout, oa)
                sc.read_exact_into(proc.stdout, op)
                sc.read_exact_into(proc.stdout, ot)
                sc.read_exact_into(proc.stdout, oh)
                p_min, p_max = int(op.min()), int(op.max())
                min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                base_p, bhsd, bu = f2_va.ensure_range(p_min, p_max, min_tick=min_tk)
                c_s = tr_eval.eval_chunk(
                    oh, oa, op - base_p, va_src, va_dst, va_rel,
                    node_types, node_role_v, node_dir_v, node_cat_v,
                    dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=True,
                )
                for k in parts_va:
                    parts_va[k].append(c_s[k])
                parts_va_agg.append(oa)
                del op, ot, oh, c_s
            va_s0 = f2_va.finish_remaining()
        finally:
            f2_va.close()

        # Save Post-VAL F2 NodeStateV2 sparse binary snapshot!
        t_f2sv = perf_counter()
        n_seen_f2 = int(win_lib.save_states_sparse(st_ptr, num_nodes, str(snap_dir / "f2_post_val.bin").encode("utf-8")))
        assert n_seen_f2 >= 0, f"save_states_sparse failed: {n_seen_f2}"
        f2_snap_save_sec = perf_counter() - t_f2sv

        # Read remaining worker stats & DONE frames
        while True:
            hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
            tag, aux, n_rows, pb = struct.unpack(sc.HDR_FMT, hdr)
            if tag == sc.TAG_WORKER_STATS:
                worker_stats = json.loads(sc.read_exact(proc.stdout, pb).decode("utf-8"))
            elif tag == sc.TAG_DONE:
                break
            else:
                raise RuntimeError(f"Unexpected trailing tag={tag}")
        rc = proc.wait()
        assert rc == 0, f"build-snap worker exited with rc={rc}"
    finally:
        win_lib.free_states(st_ptr)
        if proc.poll() is None:
            proc.kill()
    torch.cuda.synchronize(device)
    t_stream_sec = perf_counter() - t_stream0

    # 3. Build Trans empirical upper-tail refs & aggregate VAL scores
    t_cal0 = perf_counter()
    va_full_s = {k: (np.concatenate(v) if v else np.empty(0, dtype=np.float32)) for k, v in parts_va.items()}
    va_agg_row = np.concatenate(parts_va_agg) if parts_va_agg else np.empty(0, dtype=np.int32)
    del parts_va, parts_va_agg

    refs: dict[str, np.ndarray] = {}
    for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
        src_d = t20_full_s if (use_tail20.get(k, False) and t20_full_s is not None) else va_full_s
        arr = src_d[k]
        ok = np.isfinite(arr)
        refs[k] = np.sort(arr[ok].astype(np.float32)) if np.any(ok) else np.array([0.0], dtype=np.float32)
    np.savez(snap_dir / "trans_refs.npz", **refs)

    va_str, _va_h1, va_ctx, va_cmask = _combine_all_outputs(va_full_s, refs, oof_blocks=5, use_tail20=use_tail20)
    n_va_agg = int(va_ev["count"].size)
    va_cnt = np.maximum(va_ev["count"].astype(np.float64), 1.0)
    va_str_agg = (np.bincount(va_agg_row, weights=va_str.astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)
    va_has_ctx = va_cmask > 0
    va_ctx_sum = np.bincount(va_agg_row[va_has_ctx], weights=va_ctx[va_has_ctx].astype(np.float64), minlength=n_va_agg)
    va_ctx_cnt = np.bincount(va_agg_row[va_has_ctx], minlength=n_va_agg)
    va_c = np.where(va_ctx_cnt > 0, va_ctx_sum / np.maximum(va_ctx_cnt, 1), 0.0).astype(np.float32)
    va_m = np.zeros(n_va_agg, dtype=np.uint8)
    np.bitwise_or.at(va_m, va_agg_row, va_cmask)
    del va_full_s, t20_full_s, va_str, _va_h1, va_ctx, va_cmask, va_agg_row
    gc.collect()

    # 4. VAL 5-block OOF residual `sh` + Full-VAL residual ref hierarchy (ZERO TEST!)
    va_rel_i8 = np.asarray(va_ev["rel"], dtype=np.int8)
    va_dsh = np.zeros(n_va_agg, dtype=np.float64)
    if n_va_agg > 0:
        edges = np.linspace(0, n_va_agg, 6, dtype=np.int64)
        for bi in range(5):
            b0, b1 = int(edges[bi]), int(edges[bi + 1])
            if b1 <= b0:
                continue
            ref_m = np.ones(n_va_agg, dtype=bool)
            ref_m[b0:b1] = False
            by_rm_b, by_rel_b, glob_b = build_ref_hierarchy(va_s0[ref_m], va_c[ref_m], va_rel_i8[ref_m], va_m[ref_m])
            _db, dsh, _drk, _nu = compute_residual_variants(va_c[b0:b1], va_rel_i8[b0:b1], va_m[b0:b1], by_rm_b, by_rel_b, glob_b)
            va_dsh[b0:b1] = dsh
    va_res_sh = (va_s0.astype(np.float64) + 0.5 * va_dsh).astype(np.float32)
    by_rm_f, by_rel_f, glob_f = build_ref_hierarchy(va_s0, va_c, va_rel_i8, va_m)
    sc.save_ref_hierarchy_npz(snap_dir / "res_ref_hierarchy.npz", by_rm_f, by_rel_f, glob_f)
    del va_dsh, by_rm_f, by_rel_f, glob_f

    # 5. VAL adaptive Hub thresholds + VAL full graph + 3 POT calibrators & m_pot + VAL `val_f1_p90` (ZERO val f2/f3!)
    val_uniq, _, val_deg_dense = be.compute_unique_neighbor_degrees(va_ev["src"], va_ev["dst"], num_nodes)
    hub_deg_passive, hub_deg_subject = be.fit_adaptive_hub_thresholds(
        val_uniq, val_deg_dense, node_types, quantile=99.5, passive_floor=50, subject_floor=200
    )
    val_hours = (
        max(0.25, float(int(va_ev["t_last"].max()) - int(va_ev["t_first"].min())) / 3.6e12)
        if va_ev["t_first"].size
        else 0.0
    )
    g_val_full = be.IntervalTemporalGraph(
        va_ev, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
        gamma_real, node_train_tpl_count, val_deg_dense,
        use_interval=True, hub_mode="adaptive_passive",
        hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
    )

    x_va_c = tf.familiarity_edge_score(va_s0, va_ev["src"], va_ev["dst"], gamma_real)
    cal_c = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_c)
    m_c = sc.fit_pot_params_fast(cal_c, x_va_c, g_val_full, val_hours, gamma_real, tf)
    del x_va_c

    x_va_sh = tf.familiarity_edge_score(va_res_sh, va_ev["src"], va_ev["dst"], gamma_real)
    cal_sh = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_sh)
    m_sh = sc.fit_pot_params_fast(cal_sh, x_va_sh, g_val_full, val_hours, gamma_real, tf)
    del x_va_sh

    x_va_t = tf.familiarity_edge_score(va_str_agg, va_ev["src"], va_ev["dst"], gamma_real)
    cal_t = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_t)
    m_t = sc.fit_pot_params_fast(cal_t, x_va_t, g_val_full, val_hours, gamma_real, tf)

    # Optimization 3: Fast exact VAL `val_f1_p90` (ZERO val f2/f3!)
    val_f1_p90 = sc.compute_val_f1_p90_fast(va_ev, x_va_t, node_types)
    tw_deploy = float(m_t["weak"])
    del x_va_t, g_val_full, val_uniq, val_deg_dense

    sc.save_pot_calibrators_npz(snap_dir / "pot_calibrators.npz", {"c": cal_c, "sh": cal_sh, "t": cal_t})
    t_cal_sec = perf_counter() - t_cal0

    # Frozen V2 VAL-OOF calibrated decision thresholds (strictly from V2 results_ch3)
    ch3_sdir = V2_CH3_DIR / f"{ds_u}_s{seed}"
    ref_c = json.loads((ch3_sdir / f"C_s{seed}.json").read_text(encoding="utf-8"))
    ref_sh = json.loads((ch3_sdir / f"C_res_sh_T_s{seed}.json").read_text(encoding="utf-8"))
    ct_ref = json.loads((ch3_sdir / f"C_trans_s{seed}.json").read_text(encoding="utf-8"))

    offline_prep_sec = round(perf_counter() - t_total0, 3)
    meta = {
        "schema_version": "speed_v1_post_val_snap_v1",
        "zero_test_leakage": True,
        "dataset": ds_u,
        "seed": int(seed),
        "num_nodes": num_nodes,
        "val_agg_edges": n_va_agg,
        "val_hours": float(val_hours),
        "hub_deg_passive_val": int(hub_deg_passive),
        "hub_deg_subject_val": int(hub_deg_subject),
        "use_tail20": use_tail20,
        "dir_vocab_size": int(tr_ckpt["dir_vocab_size"]),
        "role_vocab_size": int(tr_ckpt["role_vocab_size"]),
        "cat_vocab_size": int(tr_ckpt["cat_vocab_size"]),
        "hidden": int(tr_ckpt["hidden"]),
        "use_native_id": True,
        "m_pot": {"c": m_c, "sh": m_sh, "t": m_t},
        "thresholds": {
            "c": [float(ref_c["thr"]), float(ref_c["tau"])],
            "sh": [float(ref_sh["thr"]), float(ref_sh["tau"])],
            "t": [float(ct_ref["thr"]), float(ct_ref["tau"])],
        },
        "j_act": {
            "tw_deploy": tw_deploy,
            "val_f1_p90": float(val_f1_p90),
            "k_h": 8,
        },
        "f2_snap_seen_nodes": n_seen_f2,
        "f2_snap_mb": round((snap_dir / "f2_post_val.bin").stat().st_size / 1e6, 2),
        "she_snap_mb": round((snap_dir / "struct_hist_post_val.bin").stat().st_size / 1e6, 2),
        "offline_prep_sec": offline_prep_sec,
        "breakdown": {
            "load_models_sec": round(t_load_models, 3),
            "train_val_stream_sec": round(t_stream_sec, 3),
            "f2_snap_save_sec": round(f2_snap_save_sec, 3),
            "val_cal_pot_sec": round(t_cal_sec, 3),
            "worker_stats": worker_stats,
        },
        "peak_rss_gpy_mb": sc.peak_rss_mb(),
    }
    tmp_m = meta_p.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, meta_p)
    print(
        f"[SNAP DONE {ds_u:13s} S{seed}] prep={offline_prep_sec:.2f}s "
        f"(stream={t_stream_sec:.2f}s cal={t_cal_sec:.2f}s) | "
        f"f2={meta['f2_snap_mb']}MB she={meta['she_snap_mb']}MB | "
        f"val_f1_p90={val_f1_p90:.6f} RSS_gpy={meta['peak_rss_gpy_mb']}MB",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Dataset name or ALL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--p1-data-root", default=str(DEFAULT_P1_DATA))
    ap.add_argument("--snap-root", default="")
    ap.add_argument("--py-exe", default=DEFAULT_PY)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root)
    p1_data_root = Path(args.p1_data_root)
    snap_root = Path(args.snap_root) if args.snap_root else None
    all_ds = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
    ds_list = list(all_ds) if args.dataset.upper() == "ALL" else [d.strip().upper() for d in args.dataset.split(",") if d.strip()]
    for ds in ds_list:
        build_snapshot_for_dataset(
            ds, seed=args.seed, repo_root=repo_root, p1_data_root=p1_data_root,
            snap_root=snap_root, py_exe=args.py_exe, force=args.force,
        )


if __name__ == "__main__":
    main()
