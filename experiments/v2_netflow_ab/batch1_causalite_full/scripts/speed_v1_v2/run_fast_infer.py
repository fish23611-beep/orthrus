#!/usr/bin/env python3
"""Full Same-Input-Origin Fast Inference Entrypoint (`Full` mode) for CausaLite P1 `speed_v1`.

Starts from the EXACT same inputs as original `p1_efficiency_s0.py` (no pre-built Post-VAL snapshot),
streaming TRAIN -> VAL -> TEST continuously with ALL pure engineering optimizations:
  1. Shared compact-CSR + C++17 accelerated backend (`p1_shared_windows` + `p1_backend_fast`)
  2. Fast PyArrow row-group streaming + C++ StructHist + fused streaming F3/active_sw (zero disk mmap)
  3. Tick-synced on-demand F2 + GPU Trans-4-Head (tiny peak RAM, zero wasted TRAIN GPU forward)
  4. Fast direct VAL `val_f1_p90` (zero VAL f2/f3) & fast low-RAM `J_act_k8`
  5. Zero `g_f2` fold graphs and zero duplicate `.npz` reads.

Used for direct apples-to-apples pure-engineering speedup & RAM comparison against `p1_efficiency.csv`.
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
import tempfile
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[5]
DEFAULT_P1_DATA = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/data_v2/phase2b_tc6_p1/20261222_p1_vs_9g")
DEFAULT_PY = os.environ.get("AUDIT_PY", sys.executable)
V2_CH3_DIR = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_ch3")


def run_full_fast_infer(
    ds: str,
    *,
    seed: int = 0,
    repo_root: Path = DEFAULT_REPO,
    p1_data_root: Path = DEFAULT_P1_DATA,
    out_dir: Path | None = None,
    py_exe: str = DEFAULT_PY,
    save_dump: bool = False,
    pot_threads: int = 4,
    profile_backend: bool = False,
) -> dict[str, Any]:
    t_proc0 = perf_counter()
    ds_u = ds.upper()
    s_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(repo_root)

    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    import ch3_trans_backend as ch3b
    import p1_backend_fast as pbf
    import p1_common as pc
    import p1_shared_windows as psw
    import p1_struct_hist_fast as shf
    import p1_trans_fast as ptf
    import paper2.backend as be
    import paper2.backend_v2 as tf
    from causalite_trans_model import CausaLiteTransHeads, NUM_RELS
    from paper2.streaming_model import RelationMLPFrontend
    from recover_frozen_scores import _combine_all_outputs
    from run_deploy_infer import _NvidiaSmiPidSampler, build_final_union_and_queue
    from v23_ch3_modules import build_ref_hierarchy, compute_residual_variants

    smi_sampler = _NvidiaSmiPidSampler(os.getpid(), interval_sec=0.20)
    smi_sampler.start()

    cdir = p1_data_root / "cache" / ds_u
    mdir_f2 = p1_data_root / f"models/{ds_u}/s{seed}"
    d0_sdir = pc.D0 / f"models/{ds_u}/s{seed}"

    # 1. Cold start
    with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    gamma_real.setflags(write=False)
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
    del f2_ckpt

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
    del tr_ckpt

    win_lib = shf.get_win_pair_fast_lib()
    ptf.get_trans_fast_lib()
    tr_eval = sc.TransChunkEvaluator(tr_model, device, batch_size=32768, num_threads=pot_threads)
    fast_eval = pbf.make_fast_eval_fn(ch3b, profile=profile_backend)
    torch.cuda.synchronize(device)
    cold_start_sec = perf_counter() - t_proc0

    # 2. Load data (ZERO g_f2 fold graphs, ZERO duplicate npz!)
    t_ld0 = perf_counter()
    with np.load(cdir / "events_train.npz", allow_pickle=False) as ztr:
        tr_ev = {k: np.ascontiguousarray(ztr[k]) for k in ztr.files}
    with np.load(cdir / "events_val.npz", allow_pickle=False) as zva:
        va_ev = {k: np.ascontiguousarray(zva[k]) for k in zva.files}
    with np.load(cdir / "events_test.npz", allow_pickle=False) as zt:
        test_ev = {k: np.ascontiguousarray(zt[k]) for k in zt.files}
    n_test_agg = int(test_ev["src"].size)
    n_test_raw = int(test_ev["count"].sum(dtype=np.int64))

    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz", allow_pickle=False) as au:
        un[au["nids"]] = au["uuids"]
    tv_cat_seen = np.load(cdir / "tv_cat_seen.npy")
    node_seen_all = tv_cat_seen[node_cat_id]
    del tv_cat_seen
    data_load_sec = perf_counter() - t_ld0

    # 3. Continuous TRAIN -> VAL -> TEST overlapped stream (zero disk mmap!)
    t_stream0 = perf_counter()
    tmp_base = (out_dir if out_dir is not None else (s_root / "cache")) / "_tmp_meta"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_meta_dir = Path(tempfile.mkdtemp(prefix=f"full_meta_{ds_u}_", dir=str(tmp_base)))
    worker_py = Path(__file__).resolve().parent / "p1_hist_stream_worker.py"
    env_py = dict(os.environ)
    env_py["CUDA_VISIBLE_DEVICES"] = ""
    env_py["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        py_exe, "-u", str(worker_py),
        "--mode", "full-all",
        "--repo-root", str(repo_root),
        "--p1-cache-root", str(p1_data_root / "cache"),
        "--dataset", ds_u,
        "--snap-dir", str(tmp_meta_dir),
        "--emit-train-tail-cut", str(t20_cut),
        "--use-native-id", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, env=env_py, bufsize=1024 * 1024)
    assert proc.stdout is not None

    st_ptr = win_lib.alloc_states(num_nodes)
    assert st_ptr
    t_pipe_wait = 0.0
    t_f2_acc = 0.0
    t_tr_acc = 0.0
    worker_stats: dict[str, Any] = {}
    f3_centers = np.empty(0, dtype=np.int32)
    f3_wins = np.empty(0, dtype=np.int64)
    f3_vals = np.empty(0, dtype=np.int32)
    act_nids = np.empty(0, dtype=np.int32)
    act_wins = np.empty(0, dtype=np.int64)

    def _load_meta_maps():
        with np.load(tmp_meta_dir / "node_struct_meta.npz", allow_pickle=False) as sm:
            npd = np.ascontiguousarray(sm["node_parent_dir"], dtype=np.int32)
            dv = np.ascontiguousarray(sm["dir_train_vocab"], dtype=np.int32)
            rv = np.ascontiguousarray(sm["role_train_vocab"], dtype=np.int32)
            cv = np.ascontiguousarray(sm["cat_train_vocab"], dtype=np.int32)
        return dv, rv, np.ascontiguousarray(rv[node_role_id], dtype=np.int32), np.ascontiguousarray(dv[npd], dtype=np.int32), np.ascontiguousarray(cv[node_cat_id], dtype=np.int32)

    try:
        # 3a. TRAIN
        t20_full_s = None
        meta_loaded = False
        dir_train_vocab = role_train_vocab = node_role_v = node_dir_v = node_cat_v = None

        if any_tail20:
            f2_tr = sc.TickSyncedF2Streamer(win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, tr_ev, node_tpl_id, tpl_w2v)
            try:
                tw0 = perf_counter()
                hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                tag, aux, _, _ = struct.unpack(sc.HDR_FMT, hdr)
                t_pipe_wait += perf_counter() - tw0
                assert tag == sc.TAG_SPLIT_START and aux == 0
                dir_train_vocab, role_train_vocab, node_role_v, node_dir_v, node_cat_v = _load_meta_maps()
                meta_loaded = True
                parts_t20: dict[str, list[np.ndarray]] = {k: [] for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb")}
                tr_src = np.ascontiguousarray(tr_ev["src"], dtype=np.int32)
                tr_dst = np.ascontiguousarray(tr_ev["dst"], dtype=np.int32)
                tr_rel = np.ascontiguousarray(tr_ev["rel"], dtype=np.int8)
                while True:
                    tw0 = perf_counter()
                    hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                    tag, aux, n_rows, _ = struct.unpack(sc.HDR_FMT, hdr)
                    if tag == sc.TAG_SPLIT_END:
                        t_pipe_wait += perf_counter() - tw0
                        break
                    oa = np.empty(n_rows, dtype=np.int32); op = np.empty(n_rows, dtype=np.int32)
                    ot = np.empty(n_rows, dtype=np.int64); oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                    sc.read_exact_into(proc.stdout, oa); sc.read_exact_into(proc.stdout, op)
                    sc.read_exact_into(proc.stdout, ot); sc.read_exact_into(proc.stdout, oh)
                    t_pipe_wait += perf_counter() - tw0
                    min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                    base_p, bhsd, bu = f2_tr.ensure_range(int(op.min()), int(op.max()), min_tick=min_tk)
                    tg0 = perf_counter()
                    c_s = tr_eval.eval_chunk(
                        oh, oa, op - base_p, tr_src, tr_dst, tr_rel,
                        node_types, node_role_v, node_dir_v, node_cat_v,
                        dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=True,
                    )
                    t_tr_acc += perf_counter() - tg0
                    for k in parts_t20:
                        parts_t20[k].append(c_s[k])
                    del oa, op, ot, oh, c_s
                f2_tr.finish_remaining()
                t_f2_acc += f2_tr.f2_sec
                t20_full_s = {k: (np.concatenate(v) if v else np.empty(0, dtype=np.float32)) for k, v in parts_t20.items()}
            finally:
                f2_tr.close()
        else:
            tf0 = perf_counter()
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
            t_f2_acc += perf_counter() - tf0
            del t_s, t_d, t_tf, t_cnt, t_rel, t_st
        del tr_ev
        gc.collect()

        # 3b. VAL
        f2_va = sc.TickSyncedF2Streamer(win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, va_ev, node_tpl_id, tpl_w2v)
        try:
            tw0 = perf_counter()
            hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
            tag, aux, _, _ = struct.unpack(sc.HDR_FMT, hdr)
            t_pipe_wait += perf_counter() - tw0
            assert tag == sc.TAG_SPLIT_START and aux == 1
            if not meta_loaded:
                dir_train_vocab, role_train_vocab, node_role_v, node_dir_v, node_cat_v = _load_meta_maps()
                meta_loaded = True
            va_src = np.ascontiguousarray(va_ev["src"], dtype=np.int32)
            va_dst = np.ascontiguousarray(va_ev["dst"], dtype=np.int32)
            va_rel = np.ascontiguousarray(va_ev["rel"], dtype=np.int8)
            parts_va: dict[str, list[np.ndarray]] = {k: [] for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb")}
            parts_va_agg: list[np.ndarray] = []
            while True:
                tw0 = perf_counter()
                hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                tag, aux, n_rows, _ = struct.unpack(sc.HDR_FMT, hdr)
                if tag == sc.TAG_SPLIT_END:
                    t_pipe_wait += perf_counter() - tw0
                    break
                oa = np.empty(n_rows, dtype=np.int32); op = np.empty(n_rows, dtype=np.int32)
                ot = np.empty(n_rows, dtype=np.int64); oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                sc.read_exact_into(proc.stdout, oa); sc.read_exact_into(proc.stdout, op)
                sc.read_exact_into(proc.stdout, ot); sc.read_exact_into(proc.stdout, oh)
                t_pipe_wait += perf_counter() - tw0
                min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                base_p, bhsd, bu = f2_va.ensure_range(int(op.min()), int(op.max()), min_tick=min_tk)
                tg0 = perf_counter()
                c_s = tr_eval.eval_chunk(
                    oh, oa, op - base_p, va_src, va_dst, va_rel,
                    node_types, node_role_v, node_dir_v, node_cat_v,
                    dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=True,
                )
                t_tr_acc += perf_counter() - tg0
                for k in parts_va:
                    parts_va[k].append(c_s[k])
                parts_va_agg.append(oa)
                del op, ot, oh, c_s
            va_s0 = f2_va.finish_remaining()
            t_f2_acc += f2_va.f2_sec
        finally:
            f2_va.close()

        # Build refs & VAL agg scores right before TEST chunks arrive!
        tg0 = perf_counter()
        va_full_s = {k: (np.concatenate(v) if v else np.empty(0, dtype=np.float32)) for k, v in parts_va.items()}
        va_agg_row = np.concatenate(parts_va_agg) if parts_va_agg else np.empty(0, dtype=np.int32)
        del parts_va, parts_va_agg
        refs: dict[str, np.ndarray] = {}
        for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
            src_d = t20_full_s if (use_tail20.get(k, False) and t20_full_s is not None) else va_full_s
            arr = src_d[k]
            ok = np.isfinite(arr)
            refs[k] = np.sort(arr[ok].astype(np.float32)) if np.any(ok) else np.array([0.0], dtype=np.float32)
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
        tail_comb = ptf.FastTransTailCombiner(
            {k: refs[k] for k in ("x1", "x2", "x3", "x4a", "x4b") if k in refs},
            num_threads=pot_threads,
        )
        t_tr_acc += perf_counter() - tg0
        del va_full_s, t20_full_s, va_str, _va_h1, va_ctx, va_cmask, va_agg_row
        gc.collect()

        # 3c. TEST
        te_src = np.ascontiguousarray(test_ev["src"], dtype=np.int32)
        te_dst = np.ascontiguousarray(test_ev["dst"], dtype=np.int32)
        te_rel = np.ascontiguousarray(test_ev["rel"], dtype=np.int8)
        te_str_sum = np.zeros(n_test_agg, dtype=np.float64)
        te_ctx_sum = np.zeros(n_test_agg, dtype=np.float64)
        te_ctx_cnt = np.zeros(n_test_agg, dtype=np.int64)
        te_m = np.zeros(n_test_agg, dtype=np.uint8)

        f2_te = sc.TickSyncedF2Streamer(win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, test_ev, node_tpl_id, tpl_w2v)
        try:
            while True:
                tw0 = perf_counter()
                hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
                tag, aux, n_rows, pb = struct.unpack(sc.HDR_FMT, hdr)
                if tag == sc.TAG_SPLIT_START:
                    t_pipe_wait += perf_counter() - tw0
                    continue
                elif tag == sc.TAG_CHUNK:
                    oa = np.empty(n_rows, dtype=np.int32); op = np.empty(n_rows, dtype=np.int32)
                    ot = np.empty(n_rows, dtype=np.int64); oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                    sc.read_exact_into(proc.stdout, oa); sc.read_exact_into(proc.stdout, op)
                    sc.read_exact_into(proc.stdout, ot); sc.read_exact_into(proc.stdout, oh)
                    t_pipe_wait += perf_counter() - tw0
                    min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                    base_p, bhsd, bu = f2_te.ensure_range(int(op.min()), int(op.max()), min_tick=min_tk)
                    tg0 = perf_counter()
                    c_surp = tr_eval.eval_chunk(
                        oh, oa, op - base_p, te_src, te_dst, te_rel,
                        node_types, node_role_v, node_dir_v, node_cat_v,
                        dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=False,
                    )
                    if "u_fb" in c_surp:
                        c_str, _c_h1, c_ctx, c_cm = _combine_all_outputs(c_surp, refs, oof_blocks=0, use_tail20=use_tail20)
                    else:
                        c_str, c_ctx, c_cm = tail_comb.combine(c_surp)
                    sc.accumulate_chunk_to_agg(oa, c_str, c_ctx, c_cm, te_str_sum, te_ctx_sum, te_ctx_cnt, te_m)
                    t_tr_acc += perf_counter() - tg0
                    del oa, op, ot, oh, bhsd, bu, c_surp, c_str, c_ctx, c_cm
                elif tag == sc.TAG_SPLIT_END:
                    t_pipe_wait += perf_counter() - tw0
                elif tag == sc.TAG_F3_DATA:
                    f3_centers = np.empty(n_rows, dtype=np.int32)
                    f3_wins = np.empty(n_rows, dtype=np.int64)
                    f3_vals = np.empty(n_rows, dtype=np.int32)
                    if n_rows > 0:
                        sc.read_exact_into(proc.stdout, f3_centers)
                        sc.read_exact_into(proc.stdout, f3_wins)
                        sc.read_exact_into(proc.stdout, f3_vals)
                    t_pipe_wait += perf_counter() - tw0
                elif tag == sc.TAG_ACT_DATA:
                    act_nids = np.empty(n_rows, dtype=np.int32)
                    act_wins = np.empty(n_rows, dtype=np.int64)
                    if n_rows > 0:
                        sc.read_exact_into(proc.stdout, act_nids)
                        sc.read_exact_into(proc.stdout, act_wins)
                    t_pipe_wait += perf_counter() - tw0
                elif tag == sc.TAG_WORKER_STATS:
                    worker_stats = json.loads(sc.read_exact(proc.stdout, pb).decode("utf-8"))
                    t_pipe_wait += perf_counter() - tw0
                elif tag == sc.TAG_DONE:
                    t_pipe_wait += perf_counter() - tw0
                    break
            te_s0 = f2_te.finish_remaining()
            t_f2_acc += f2_te.f2_sec
        finally:
            f2_te.close()
        rc = proc.wait()
        assert rc == 0, f"PY full-all worker failed rc={rc}"
    finally:
        win_lib.free_states(st_ptr)
        if proc.poll() is None:
            proc.kill()
        import shutil
        shutil.rmtree(tmp_meta_dir, ignore_errors=True)

    te_cnt = np.maximum(test_ev["count"].astype(np.float64), 1.0)
    te_str_agg = (te_str_sum / te_cnt).astype(np.float32)
    te_c = np.where(te_ctx_cnt > 0, te_ctx_sum / np.maximum(te_ctx_cnt, 1), 0.0).astype(np.float32)
    torch.cuda.synchronize(device)
    frontend_stream_wall_sec = perf_counter() - t_stream0

    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 2), 2)
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved(device) / float(1024 ** 2), 2)
    peak_vram_smi_mb = smi_sampler.stop()

    del f2_model, tr_model, tr_eval, tpl_gpu, log_w_gpu, tpl_w2v, tpl_feats
    del dir_train_vocab, role_train_vocab, node_role_v, node_dir_v, node_cat_v, refs, tail_comb
    del te_str_sum, te_ctx_sum, te_ctx_cnt, te_cnt
    torch.cuda.empty_cache()
    gc.collect()

    # 4. Residual shrinkage A_sh (5-block VAL OOF + full-VAL ref -> TEST)
    t_res0 = perf_counter()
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
    te_res_sh = sc.compute_test_residual_sh_from_ref(te_s0, te_c, te_rel, te_m, by_rm_f, by_rel_f, glob_f)
    residual_shrink_sec = perf_counter() - t_res0
    del va_dsh, va_c, va_m, te_c, te_m, by_rm_f, by_rel_f, glob_f

    # 5. VAL POT fitting (with C++ fast_find_weak_pairs!) + Shared Compact-CSR C++ Backend
    t_pot0 = perf_counter()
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
    val_f1_p90 = sc.compute_val_f1_p90_fast(va_ev, x_va_t, node_types)
    del x_va_t, g_val_full, val_uniq, val_deg_dense, va_ev, va_s0, va_res_sh, va_str_agg
    gc.collect()

    ch3_sdir = V2_CH3_DIR / f"{ds_u}_s{seed}"
    ref_c = json.loads((ch3_sdir / f"C_s{seed}.json").read_text(encoding="utf-8"))
    ref_sh = json.loads((ch3_sdir / f"C_res_sh_T_s{seed}.json").read_text(encoding="utf-8"))
    ct_ref = json.loads((ch3_sdir / f"C_trans_s{seed}.json").read_text(encoding="utf-8"))

    ctx = {
        "bundle": {
            "num_nodes": num_nodes,
            "node_types": node_types,
            "node_tpl_id": node_tpl_id,
            "node_role_id": node_role_id,
            "node_cat_id": node_cat_id,
            "node_train_tpl_count": node_train_tpl_count,
            "node_gamma": gamma_real,
            "hub_deg_passive_val": int(hub_deg_passive),
            "hub_deg_subject_val": int(hub_deg_subject),
            "test": test_ev,
        },
        "un": un,
        "node_seen_all": node_seen_all,
    }
    streams = {
        "c": (te_s0, cal_c, m_c, (float(ref_c["thr"]), float(ref_c["tau"]))),
        "sh": (te_res_sh, cal_sh, m_sh, (float(ref_sh["thr"]), float(ref_sh["tau"]))),
        "t": (te_str_agg, cal_t, m_t, (float(ct_ref["thr"]), float(ct_ref["tau"]))),
    }
    books, confs, b_times = psw.run_books(
        ch3b, ctx, streams,
        compact=True, verify=False, eval_fn=fast_eval,
        fast_pot=True, fast_csr=True, pot_threads=pot_threads,
        save_q_for="t",
    )
    q_test_t = b_times.pop("saved_q")
    pot_stream_sec = perf_counter() - t_pot0
    del te_s0, te_res_sh, cal_c, cal_sh, cal_t, streams, ctx

    # 6. Fast J_act_k8 + Union
    t_j0 = perf_counter()
    j_act_nids = sc.run_j_act_k8_fast(
        test_ev, te_str_agg, q_test_t, gamma_real, node_types, un,
        float(m_t["weak"]), float(val_f1_p90),
        f3_centers, f3_wins, f3_vals, act_nids, act_wins,
        books["c"], books["t"], k_h=8,
    )
    merged = build_final_union_and_queue(books, confs, j_act_nids, un, node_types)
    j_act_k8_sec = perf_counter() - t_j0
    del q_test_t, te_str_agg, f3_centers, f3_wins, f3_vals, act_nids, act_wins

    stream_infer_sec = frontend_stream_wall_sec + residual_shrink_sec + pot_stream_sec + j_act_k8_sec
    total_e2e_sec = cold_start_sec + data_load_sec + stream_infer_sec
    rss_gpy = sc.peak_rss_mb()
    rss_py = float(worker_stats.get("worker_peak_rss_mb", 0.0))
    rss_combined = round(rss_gpy + rss_py, 2)
    hist_wait_sec = max(0.0, t_pipe_wait)
    trans_eff_sec = max(0.0, frontend_stream_wall_sec - hist_wait_sec - t_f2_acc)

    res = {
        "mode": "Full",
        "method": "11_k8",
        "dataset": ds_u,
        "seed": int(seed),
        "test_raw_events": n_test_raw,
        "test_agg_edges": n_test_agg,
        "cold_start_sec": round(cold_start_sec, 3),
        "data_load_sec": round(data_load_sec, 3),
        "hist_scan_sec": round(hist_wait_sec, 3),
        "worker_total_sec": float(worker_stats.get("worker_wall_sec", 0.0)),
        "f2_feat_gpu_sec": round(t_f2_acc, 3),
        "trans_gpu_sec": round(trans_eff_sec, 3),
        "trans_gpu_raw_sec": round(t_tr_acc, 3),
        "frontend_stream_wall_sec": round(frontend_stream_wall_sec, 3),
        "residual_shrink_sec": round(residual_shrink_sec, 3),
        "pot_stream_agg_sec": round(pot_stream_sec, 3),
        "j_act_k8_confirm_sec": round(j_act_k8_sec, 3),
        "stream_infer_sec": round(stream_infer_sec, 3),
        "total_e2e_sec": round(total_e2e_sec, 3),
        "throughput_raw_ev_per_sec": round(n_test_raw / max(stream_infer_sec, 1e-6), 1),
        "throughput_e2e_raw_ev_per_sec": round(n_test_raw / max(total_e2e_sec, 1e-6), 1),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_res_mb": peak_vram_res_mb,
        "peak_vram_smi_mb": peak_vram_smi_mb,
        "peak_rss_gpy_mb": rss_gpy,
        "peak_rss_py_mb": rss_py,
        "peak_rss_mb": rss_combined,
        "n_alerts_total_global": len(merged["queue"]),
        "n_branch_c": len(books["c"]),
        "n_branch_sh": len(books["sh"]),
        "n_branch_t": len(books["t"]),
        "n_j_act_k8": len(j_act_nids),
        "backend_breakdown": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b_times.items()},
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bp = out_dir / f"full_{ds_u}_s{seed}.json"
        tmp_b = bp.with_suffix(".json.tmp")
        tmp_b.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_b, bp)
        if save_dump:
            dump = {
                "dataset": ds_u, "seed": int(seed), "mode": "Full",
                "c_book": {str(k): int(v) for k, v in books["c"].items()},
                "c_conf": {str(k): float(v) for k, v in confs["c"].items()},
                "sh_book": {str(k): int(v) for k, v in books["sh"].items()},
                "sh_conf": {str(k): float(v) for k, v in confs["sh"].items()},
                "t_book": {str(k): int(v) for k, v in books["t"].items()},
                "t_conf": {str(k): float(v) for k, v in confs["t"].items()},
                "j_act_k8": {str(k): int(v) for k, v in j_act_nids.items()},
                "queue": merged["queue"],
            }
            dp = out_dir / f"dump_full_{ds_u}_s{seed}.json"
            tmp_d = dp.with_suffix(".json.tmp")
            tmp_d.write_text(json.dumps(dump, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_d, dp)

    print(
        f"[FULL   {ds_u:13s}] tot={res['total_e2e_sec']:6.2f}s "
        f"(cold={res['cold_start_sec']:.2f} load={res['data_load_sec']:.2f} "
        f"fe={res['frontend_stream_wall_sec']:.2f}[histW={res['hist_scan_sec']:.2f},f2={res['f2_feat_gpu_sec']:.2f},tr={res['trans_gpu_sec']:.2f}] "
        f"res={res['residual_shrink_sec']:.2f} pot={res['pot_stream_agg_sec']:.2f} j={res['j_act_k8_confirm_sec']:.2f}) | "
        f"thr={res['throughput_raw_ev_per_sec']:,.0f} ev/s | "
        f"VRAM={peak_vram_alloc_mb:.1f}(smi:{peak_vram_smi_mb:.0f})MB | "
        f"RSS={rss_combined:.0f}(gpy:{rss_gpy:.0f}+py:{rss_py:.0f})MB",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--p1-data-root", default=str(DEFAULT_P1_DATA))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--py-exe", default=DEFAULT_PY)
    ap.add_argument("--save-dump", action="store_true")
    ap.add_argument("--pot-threads", type=int, default=4)
    ap.add_argument("--profile-backend", action="store_true")
    args = ap.parse_args()

    s_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir) if args.out_dir else (s_root / "cache/runs")
    run_full_fast_infer(
        args.dataset, seed=args.seed,
        repo_root=Path(args.repo_root), p1_data_root=Path(args.p1_data_root),
        out_dir=out_dir, py_exe=args.py_exe,
        save_dump=args.save_dump, pot_threads=args.pot_threads,
        profile_backend=args.profile_backend,
    )


if __name__ == "__main__":
    main()
