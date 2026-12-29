#!/usr/bin/env python3
"""Stage 3.1: Exact Unique Inference Parameter Audit + Clean Single-Process Isolated Seed-0 Efficiency Benchmark
for `Base-C` and `11_k8` across ALL 6 DARPA TC Datasets (including `CADETS_E5`), plus historical external baseline
efficiency compilation (`tables/p1_efficiency.{csv,tex}`).

Guarantees:
  - Runs strictly ONE isolated cold-start subprocess per `(dataset, method)` with ZERO concurrent compute.
  - Excludes training and GT scoring from timed stages.
  - Explicitly synchronizes CUDA (`torch.cuda.synchronize()`) before reading timing & peak VRAM.
  - Hard-asserts 100% `alerts_sha256` parity with frozen `Base-C` and `11_k8`.
  - Immediately deletes temporary `hist` mmap after each dataset finishes so disk remains safe.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO = (Path(__file__).resolve().parents[4])
for _p in (
    str(CODE_DIR),
    str(REPO),
    str(REPO / "src"),
    str(REPO / "experiments/paper2_recon/thesis_trans_23"),
    str(REPO / "experiments/paper2_recon/thesis_trans_22b"),
    str(REPO / "experiments/paper2_recon/thesis_trans_22"),
    str(REPO / "experiments/paper2_recon/thesis_trans_21"),
    str(REPO / "experiments/paper2_recon/thesis_clear_trans_run"),
    str(REPO / "experiments/paper2_recon/thesis_inv_v2"),
    str(REPO / "experiments/paper2_recon/thesis_inv_v3"),
    str(REPO / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
    str(REPO / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p1_common as pc  # noqa: E402

PY = sys.executable
GPY = sys.executable


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


# =============================================================================
# 1. Exact Unique Inference Parameter & Resident State Audit (All 6 Datasets S0)
# =============================================================================

def audit_params_and_state() -> list[dict[str, Any]]:
    import torch

    rows: list[dict[str, Any]] = []
    for ds in pc.ALL_DATASETS:
        cdir = pc.P1_VS_9G_DIR / "cache" / ds
        ck_f2 = torch.load(pc.P1_VS_9G_DIR / f"models/{ds}/s0/best_checkpoint.pt", map_location="cpu", weights_only=False)
        sd_f2 = ck_f2.get("model_state_dict", ck_f2)
        f2_tot = sum(int(v.numel()) for v in sd_f2.values() if torch.is_tensor(v))
        f2_bytes = sum(int(v.numel()) * v.element_size() for v in sd_f2.values() if torch.is_tensor(v))

        ck_tr = torch.load(pc.D0 / f"models/{ds}/s0/best_trans_ckpt.pt", map_location="cpu", weights_only=False)
        sd_tr = ck_tr.get("model_state_dict", ck_tr)
        h_cnt = {f"head{i}": 0 for i in (1, 2, 3, 4)}
        emb_cnt = 0
        mlp_cnt = 0
        tr_bytes = 0
        for k, v in sd_tr.items():
            if not torch.is_tensor(v):
                continue
            n = int(v.numel())
            tr_bytes += n * v.element_size()
            for i in (1, 2, 3, 4):
                if k.startswith(f"head{i}."):
                    h_cnt[f"head{i}"] += n
            if ".emb_" in k:
                emb_cnt += n
            else:
                mlp_cnt += n
        tr_tot = sum(h_cnt.values())
        assert tr_tot == emb_cnt + mlp_cnt

        # Resident node metadata + streaming state bytes
        with np.load(cdir / "node_meta.npz") as nm:
            num_nodes = int(nm["node_types"].size)
            node_meta_bytes = sum(int(nm[k].nbytes) for k in nm.files)
        tpl_w2v_bytes = int((cdir / "tpl_w2v.npy").stat().st_size)
        # Residual ref hierarchy size (VAL valid edges float64 sorted arrays <= 3x VAL agg count * 8B)
        with np.load(cdir / "events_val.npz") as zv:
            n_val_agg = int(zv["src"].size)
        with np.load(cdir / "events_test.npz") as zt:
            n_test_agg = int(zt["src"].size)
            n_test_raw = int(zt["count"].sum(dtype=np.int64))
        # Exact C streaming state estimates:
        #  - win_pair_p1.so NodeState: ~768 bytes/node allocated lazily/dense for num_nodes
        #  - struct_hist NodeState: ~64 bytes/node
        #  - ref_hierarchy: <= 3 * n_val_agg * 8 bytes (by_rm + by_rel + global)
        #  - J_act_k8 running subject dict: <= 128 bytes per active test subject
        ref_hier_bytes = 3 * n_val_agg * 8
        c_win_state_bytes = num_nodes * 512  # 64 float32 + 128 float16 ~ 512B/node
        c_struct_state_bytes = num_nodes * 64
        res_state_base_mb = round((f2_bytes + node_meta_bytes + tpl_w2v_bytes + c_win_state_bytes) / (1024 ** 2), 2)
        res_state_11k8_mb = round((f2_bytes + tr_bytes + node_meta_bytes + tpl_w2v_bytes + c_win_state_bytes + c_struct_state_bytes + ref_hier_bytes) / (1024 ** 2), 2)

        rows.append({
            "dataset": ds,
            "num_nodes": num_nodes,
            "val_agg_edges": n_val_agg,
            "test_agg_edges": n_test_agg,
            "test_raw_events": n_test_raw,
            "dir_vocab": int(ck_tr["dir_vocab_size"]),
            "role_vocab": int(ck_tr["role_vocab_size"]),
            "cat_vocab": int(ck_tr["cat_vocab_size"]),
            "F2_params": f2_tot,
            "Trans_head1_params": h_cnt["head1"],
            "Trans_head2_params": h_cnt["head2"],
            "Trans_head3_params": h_cnt["head3"],
            "Trans_head4_params": h_cnt["head4"],
            "Trans_emb_params": emb_cnt,
            "Trans_mlp_ln_params": mlp_cnt,
            "Trans_total_params": tr_tot,
            "Total_BaseC_params": f2_tot,
            "Total_11k8_params": f2_tot + tr_tot,
            "Model_weights_BaseC_KB": round(f2_bytes / 1024.0, 2),
            "Model_weights_11k8_KB": round((f2_bytes + tr_bytes) / 1024.0, 2),
            "Ref_hier_cache_MB": round(ref_hier_bytes / (1024 ** 2), 2),
            "Resident_state_BaseC_MB": res_state_base_mb,
            "Resident_state_11k8_MB": res_state_11k8_mb,
        })
    pc.atomic_write_json(pc.D_BENCH / "params_audit.json", rows, indent=2)
    return rows


# =============================================================================
# 2. Clean Isolated Worker: `Base-C` (Single Process, GPU 0, Zero Contention)
# =============================================================================

def _run_worker_basec(ds: str) -> dict[str, Any]:
    t_proc0 = perf_counter()
    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    from paper2.streaming_model import RelationMLPFrontend
    from common_p1_tc6 import NUM_RELS_R10M, WINDOW_NS_15M, get_win_pair_lib_isolated
    from train_f2_cell import _infer_s2_from_pairs, _scan_split_into_ram, _stream_infer_test_s2_chunked

    ds_u = ds.upper()

    cdir = pc.P1_VS_9G_DIR / "cache" / ds_u
    mdir = pc.P1_VS_9G_DIR / f"models/{ds_u}/s0"

    # 1. Cold start: load F2 checkpoint + C win-pair library
    with np.load(cdir / "node_meta.npz") as nm:
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    static_dim = 3 + int(tpl_w2v.shape[1])
    tpl_feats = np.zeros((int(tpl_w2v.shape[0]), static_dim), dtype=np.float32)
    tpl_feats[np.arange(tpl_w2v.shape[0]), tpl_types] = 1.0
    tpl_feats[:, 3:] = tpl_w2v
    tpl_gpu = torch.from_numpy(tpl_feats).to(device, non_blocking=True)

    f2_ckpt = torch.load(mdir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    log_w_gpu = torch.log(torch.from_numpy(np.asarray(f2_ckpt["w_pos"], dtype=np.float32)).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=NUM_RELS_R10M, use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()
    lib = get_win_pair_lib_isolated()
    torch.cuda.synchronize(device)
    cold_start_sec = perf_counter() - t_proc0

    # 2. Data load (streaming backend context)
    t_ld0 = perf_counter()
    ds_ctx = ch3b.load_backend_ds_context(ds_u)
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    n_test_agg = int(test_ev["src"].size)
    n_test_raw = int(test_ev["count"].sum(dtype=np.int64))
    t_test_start = int(test_ev["t_first"].min()) if test_ev["t_first"].size else 0
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    data_load_sec = perf_counter() - t_ld0

    # 3. Feature scan + GPU F2 forward (TRAIN warmup -> VAL -> chunked TEST!)
    t_f0 = perf_counter()
    num_nodes = int(node_tpl_id.size)
    st_ptr = lib.alloc_states(num_nodes)
    assert st_ptr
    try:
        # Warmup C streaming state through TRAIN + VAL, infer VAL & TEST S2_mean
        tr_p = _scan_split_into_ram(lib, st_ptr, cdir, "train", node_tpl_id, tpl_w2v)
        del tr_p; gc.collect()
        va_p = _scan_split_into_ram(lib, st_ptr, cdir, "val", node_tpl_id, tpl_w2v)
        va_s2 = _infer_s2_from_pairs(f2_model, tpl_gpu, log_w_gpu, device, va_p)
        del va_p; gc.collect()
        te_s2, _np, _nc, _sc_s, _inf_s, _ = _stream_infer_test_s2_chunked(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, node_tpl_id, tpl_w2v,
        )
        torch.cuda.synchronize(device)
    finally:
        lib.free_states(st_ptr)
    f2_feat_gpu_sec = perf_counter() - t_f0
    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 2), 2)
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved(device) / float(1024 ** 2), 2)

    # Verify F2 parity vs frozen disk scores (NOT included in timed section!)
    ref_te_s2 = np.load(mdir / "test_S2_mean.npy")
    f2_max_diff = float(np.max(np.abs(te_s2 - ref_te_s2))) if te_s2.size else 0.0
    assert f2_max_diff < 1e-4, f"Base-C {ds_u} F2 S2 parity fail: {f2_max_diff}"
    del ref_te_s2

    # 4. Online POT calibration + streaming aggregation & emission (`_run_stream_c`)
    t_agg0 = perf_counter()
    gamma = bundle["node_gamma"]
    ref_c = json.loads((pc.R3_C_STATE / f"C_{ds_u}_0.json").read_text(encoding="utf-8"))
    x_va = tf.familiarity_edge_score(va_s2, val_full["src"], val_full["dst"], gamma)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va)
    m_full = ch3b._fit_pot_params(cal_full, x_va, ds_ctx["g_val_full"], float(bundle["val_hours"]), node_gamma_use=gamma, lower=None)
    del x_va
    test_out = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_s2,
        ds_ctx=ds_ctx, cal_pot=cal_full, m_pot=m_full,
        collect_null_only=False, thresholds_main=(float(ref_c["thr"]), float(ref_c["tau"])),
        t_test_end_ns=t_test_end,
    )
    pot_stream_sec = perf_counter() - t_agg0

    # Post-timing parity check (ZERO GT scoring!)
    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    em_u = {pc.norm_u(un[int(nid)]): int(ts) for nid, ts in test_out["book_c"].items() if pc.norm_u(un[int(nid)]) in eval_u}
    sha_got = hashlib.sha256("\n".join(sorted(em_u.keys())).encode("utf-8")).hexdigest()
    assert sha_got == ref_c["alerts_sha256"], f"Base-C {ds_u} S0 alerts_sha256 mismatch!"
    first_emit_ns = min(em_u.values()) if em_u else None
    first_stream_lag_sec = round((first_emit_ns - t_test_start) / 1e9, 2) if first_emit_ns is not None else None
    # Wall-time proxy to first emitted window: proportional stream progress + F2 + cold start
    frac_first = ((first_emit_ns - t_test_start) / float(max(1, t_test_end - t_test_start))) if first_emit_ns is not None else 1.0
    frac_first = max(0.0, min(1.0, frac_first))

    tot_infer_sec = cold_start_sec + data_load_sec + f2_feat_gpu_sec + pot_stream_sec
    stream_only_sec = f2_feat_gpu_sec + pot_stream_sec
    res = {
        "method": "Base-C", "dataset": ds_u, "seed": 0,
        "test_raw_events": n_test_raw, "test_agg_edges": n_test_agg,
        "cold_start_sec": round(cold_start_sec, 3),
        "data_load_sec": round(data_load_sec, 3),
        "hist_scan_sec": 0.0,
        "f2_feat_gpu_sec": round(f2_feat_gpu_sec, 3),
        "trans_gpu_sec": 0.0,
        "residual_shrink_sec": 0.0,
        "pot_stream_agg_sec": round(pot_stream_sec, 3),
        "j_act_k8_confirm_sec": 0.0,
        "total_e2e_sec": round(tot_infer_sec, 3),
        "stream_infer_sec": round(stream_only_sec, 3),
        "throughput_raw_ev_per_sec": round(n_test_raw / max(stream_only_sec, 1e-6), 1),
        "throughput_agg_ev_per_sec": round(n_test_agg / max(stream_only_sec, 1e-6), 1),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_res_mb": peak_vram_res_mb,
        "peak_rss_mb": _peak_rss_mb(),
        "first_alert_stream_lag_sec": first_stream_lag_sec,
        "first_alert_wall_est_sec": round(cold_start_sec + data_load_sec + frac_first * stream_only_sec, 2),
        "n_alerts": len(em_u),
        "alerts_sha256": sha_got,
        "f2_max_diff": round(f2_max_diff, 8),
    }
    pc.atomic_write_json(pc.D_BENCH / f"s0_Base-C_{ds_u}.json", res, indent=2)
    print(f"[BENCH Base-C {ds_u:13s}] tot={res['total_e2e_sec']}s (f2={res['f2_feat_gpu_sec']}s pot={res['pot_stream_agg_sec']}s) thr={res['throughput_raw_ev_per_sec']:,.0f} ev/s VRAM={peak_vram_alloc_mb}MB RSS={res['peak_rss_mb']}MB", flush=True)
    return res


# =============================================================================
# 3. Clean Isolated Worker: `11_k8` (Single Process GPU+Stream after Isolated Hist)
# =============================================================================

def _run_worker_11k8_hist(ds: str, tmp_hist_root: Path) -> None:
    import recover_frozen_scores_v22b as rec
    t0 = perf_counter()
    rec.FWD_ROOT = tmp_hist_root
    rec.TMP_DIR = pc.D_DIR / "tmp"
    mf = rec.build_hist_for_fwd(ds.upper(), force=True)
    out = {
        "dataset": ds.upper(),
        "hist_scan_sec": round(perf_counter() - t0, 3),
        "hist_peak_rss_mb": _peak_rss_mb(),
        "test_raw_events": int(mf["splits"]["test"]["n_raw_events"]),
    }
    pc.atomic_write_json(tmp_hist_root / f"hist_bench_{ds.upper()}.json", out, indent=2)
    print(f"[BENCH 11_k8 HIST {ds.upper():13s}] sec={out['hist_scan_sec']}s RSS={out['hist_peak_rss_mb']}MB", flush=True)


def _extract_f2_reprs_and_s2_for_split(
    lib: ctypes.CDLL,
    st_ptr: ctypes.c_void_p,
    f2_model: Any,
    tpl_gpu: Any,
    log_w_gpu: Any,
    device: Any,
    cdir: Path,
    split: str,
    node_tpl_id: np.ndarray,
    tpl_w2v: np.ndarray,
    expected_agg_to_pair: np.ndarray,
    *,
    target_chunk_events: int = 1_500_000,
    eval_batch_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single F2 GPU streaming pass returning BOTH pair reprs (`h, s_src, s_dst, u_rel` for Trans 4-head)
    AND exact float32 `S2_mean` per aggregated edge (ZERO second F2 pass, ZERO disk score reload!)."""
    import torch
    import torch.nn.functional as F
    from causalite_trans_model import HIST_CONT_TOTAL, HIST_EMA_TOTAL, NUM_RELS, TICK_NS

    with np.load(cdir / f"events_{split}.npz") as z:
        src = np.ascontiguousarray(z["src"], dtype=np.int32)
        dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        t_first = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        count = np.ascontiguousarray(z["count"], dtype=np.int32)
        rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        stage = np.ascontiguousarray(z["stage"], dtype=np.int8)

    n_ev = int(src.size)
    n_pairs_tot = int(expected_agg_to_pair.max()) + 1 if n_ev > 0 else 0
    out_h = np.empty((n_pairs_tot, 64), dtype=np.float16)
    out_ss = np.empty((n_pairs_tot, 32), dtype=np.float16)
    out_sd = np.empty((n_pairs_tot, 32), dtype=np.float16)
    out_u = np.empty((n_pairs_tot, NUM_RELS), dtype=np.float16)
    out_s2 = np.empty(n_ev, dtype=np.float32)
    if n_ev == 0:
        return out_h, out_ss, out_sd, out_u, out_s2

    h_pre_buf: list[Any] = []
    sp_out_buf: list[Any] = []
    hk1 = f2_model.mlp[-1].register_forward_pre_hook(lambda m, inp: h_pre_buf.append(inp[0].detach()))
    hk2 = f2_model.state_proj.register_forward_hook(lambda m, inp, out: sp_out_buf.append(out.detach()))

    ticks = (t_first // TICK_NS).astype(np.int64)
    w_ends = np.r_[np.flatnonzero(ticks[1:] != ticks[:-1]) + 1, n_ev]
    ev_pos = 0
    pair_offset = 0
    wi = 0
    n_w = int(w_ends.size)

    try:
        while wi < n_w:
            wj = wi
            while wj + 1 < n_w and (int(w_ends[wj]) - ev_pos) < target_chunk_events:
                wj += 1
            ev_end = int(w_ends[wj])
            c_src = np.ascontiguousarray(src[ev_pos:ev_end], dtype=np.int32)
            c_dst = np.ascontiguousarray(dst[ev_pos:ev_end], dtype=np.int32)
            c_tf = np.ascontiguousarray(t_first[ev_pos:ev_end], dtype=np.int64)
            c_cnt = np.ascontiguousarray(count[ev_pos:ev_end], dtype=np.int32)
            c_rel = np.ascontiguousarray(rel[ev_pos:ev_end], dtype=np.int8)
            c_st = np.ascontiguousarray(stage[ev_pos:ev_end], dtype=np.int8)

            c_ticks = (c_tf // TICK_NS).astype(np.int64)
            t0_c = int(c_ticks[0])
            trel_c = c_ticks - t0_c
            max_n = max(int(c_src.max()), int(c_dst.max()))
            if max_n < (1 << 24) and int(trel_c.max()) < (1 << 15) and int(trel_c.min()) >= 0:
                keys = ((trel_c.astype(np.uint64) << np.uint64(48)) | (c_src.astype(np.uint64) << np.uint64(24)) | c_dst.astype(np.uint64))
                ord_c = np.argsort(keys, kind="mergesort")
                sk = keys[ord_c]
                is_new = np.empty(c_src.size, dtype=np.bool_); is_new[0] = True; is_new[1:] = sk[1:] != sk[:-1]
                pidx_s = np.cumsum(is_new, dtype=np.int64) - 1
                n_p = int(pidx_s[-1]) + 1
                uk = sk[is_new]
                p_tick = (uk >> np.uint64(48)).astype(np.int64) + t0_c
                p_src = ((uk >> np.uint64(24)) & np.uint64(0xFFFFFF)).astype(np.int32)
                p_dst = (uk & np.uint64(0xFFFFFF)).astype(np.int32)
            else:
                ord_c = np.lexsort((c_dst, c_src, c_ticks))
                ts_s, ss_s, ds_s = c_ticks[ord_c], c_src[ord_c], c_dst[ord_c]
                is_new = np.empty(c_src.size, dtype=np.bool_); is_new[0] = True
                is_new[1:] = (ts_s[1:] != ts_s[:-1]) | (ss_s[1:] != ss_s[:-1]) | (ds_s[1:] != ds_s[:-1])
                pidx_s = np.cumsum(is_new, dtype=np.int64) - 1
                n_p = int(pidx_s[-1]) + 1
                p_tick = ts_s[is_new].astype(np.int64)
                p_src = ss_s[is_new].astype(np.int32)
                p_dst = ds_s[is_new].astype(np.int32)

            e2p_c = np.empty(c_src.size, dtype=np.int32)
            e2p_c[ord_c] = pidx_s.astype(np.int32)
            assert np.array_equal(e2p_c + pair_offset, expected_agg_to_pair[ev_pos:ev_end]), (
                f"{split}: pair_row mismatch vs hist_cache at ev_pos={ev_pos}!"
            )

            # Multi-hot observed relation mask per window pair for exact S2_mean!
            yb_np = np.zeros((n_p, NUM_RELS), dtype=np.float32)
            yb_np[e2p_c, c_rel] = 1.0

            p_tick = np.ascontiguousarray(p_tick, dtype=np.int64)
            p_src = np.ascontiguousarray(p_src, dtype=np.int32)
            p_dst = np.ascontiguousarray(p_dst, dtype=np.int32)
            hc = np.empty((n_p, HIST_CONT_TOTAL), dtype=np.float16)
            hp = np.empty((n_p, 2), dtype=np.int8)
            he = np.empty((n_p, HIST_EMA_TOTAL), dtype=np.float16)
            lib.scan_split_win_pairs(
                st_ptr, int(c_src.size), n_p, int(TICK_NS),
                c_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                c_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                c_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                node_tpl_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tpl_w2v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                p_tick.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                p_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                he.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            stpl = np.ascontiguousarray(node_tpl_id[p_src], dtype=np.int32)
            dtpl = np.ascontiguousarray(node_tpl_id[p_dst], dtype=np.int32)
            p_s2 = np.empty(n_p, dtype=np.float32)

            with torch.no_grad():
                for s in range(0, n_p, eval_batch_size):
                    e = min(s + eval_batch_size, n_p)
                    h_pre_buf.clear()
                    sp_out_buf.clear()
                    xs = tpl_gpu[torch.from_numpy(stpl[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    xd = tpl_gpu[torch.from_numpy(dtpl[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    hc_t = torch.from_numpy(hc[s:e]).to(device, non_blocking=True)
                    hp_t = torch.from_numpy(hp[s:e]).to(device, non_blocking=True)
                    he_t = torch.from_numpy(he[s:e]).to(device, non_blocking=True)
                    yb_t = torch.from_numpy(yb_np[s:e]).to(device, non_blocking=True)
                    logits = f2_model(xs, xd, hc_t, hp_t, he_t)
                    seen_s = hc_t[:, 30:31].float()
                    seen_d = hc_t[:, 62:63].float()
                    s_s = sp_out_buf[0] * seen_s
                    s_d = sp_out_buf[1] * seen_d
                    u_mat = F.softplus(-(logits - log_w_gpu))
                    y_cnt = yb_t.sum(dim=-1).clamp_min(1.0)
                    p_s2[s:e] = ((u_mat * yb_t).sum(dim=-1) / y_cnt).cpu().numpy()
                    g0, g1 = pair_offset + s, pair_offset + e
                    out_h[g0:g1] = h_pre_buf[0].to(torch.float16).cpu().numpy()
                    out_ss[g0:g1] = s_s.to(torch.float16).cpu().numpy()
                    out_sd[g0:g1] = s_d.to(torch.float16).cpu().numpy()
                    out_u[g0:g1] = u_mat.to(torch.float16).cpu().numpy()

            out_s2[ev_pos:ev_end] = p_s2[e2p_c]
            pair_offset += n_p
            ev_pos = ev_end
            wi = wj + 1
            del hc, hp, he, yb_np, p_s2, e2p_c, stpl, dtpl, p_tick, p_src, p_dst, c_src, c_dst, c_tf, c_cnt, c_rel, c_st
    finally:
        hk1.remove()
        hk2.remove()

    assert pair_offset == n_pairs_tot, f"{split}: pair_offset {pair_offset} != {n_pairs_tot}"
    del src, dst, t_first, count, rel, stage, ticks, w_ends
    gc.collect()
    return out_h, out_ss, out_sd, out_u, out_s2


def _extract_sw_f123_pure(
    ev: dict[str, np.ndarray],
    x_fam: np.ndarray,
    q_pot: np.ndarray,
    tw: float,
    node_types: np.ndarray,
    f3_map: dict[tuple[int, int], int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact mirror of `inv_readout._extract_subject_window_features` for (subj, win, first_ts, f1, f2, f3) — ZERO duckdb import!"""
    src = ev["src"]; dst = ev["dst"]; tf_a = ev["t_first"]
    if src.size == 0:
        z_i32 = np.empty(0, dtype=np.int32); z_i64 = np.empty(0, dtype=np.int64); z_f64 = np.empty(0, dtype=np.float64)
        return z_i32, z_i64, z_i64, z_f64, z_f64, z_f64
    keep = (node_types[src] == 0) | (node_types[dst] == 0)
    if not np.any(keep):
        z_i32 = np.empty(0, dtype=np.int32); z_i64 = np.empty(0, dtype=np.int64); z_f64 = np.empty(0, dtype=np.float64)
        return z_i32, z_i64, z_i64, z_f64, z_f64, z_f64

    src_k = src[keep]; dst_k = dst[keep]; tf_k = tf_a[keep]
    w_k = (tf_k // int(pc.TICK_NS)).astype(np.int64)
    x_k = x_fam[keep].astype(np.float64, copy=False)
    wk_k = (q_pot[keep] >= float(tw)).astype(np.int8)

    w_min = int(w_k.min()); w_rel = w_k - w_min
    max_n = max(int(src_k.max()), int(dst_k.max()))
    if max_n < (1 << 24) and int(w_rel.max()) < (1 << 15) and int(w_rel.min()) >= 0:
        pkeys = (w_rel.astype(np.uint64) << np.uint64(48)) | (src_k.astype(np.uint64) << np.uint64(24)) | dst_k.astype(np.uint64)
        ord_p = np.argsort(pkeys, kind="mergesort")
        pk_s = pkeys[ord_p]
        is_new = np.empty(pk_s.size, dtype=bool); is_new[0] = True; is_new[1:] = pk_s[1:] != pk_s[:-1]
        starts = np.flatnonzero(is_new)
        del pkeys, pk_s, is_new
    else:
        ord_p = np.lexsort((dst_k, src_k, w_k))
        ws, ss, ds_s = w_k[ord_p], src_k[ord_p], dst_k[ord_p]
        is_new = np.empty(ws.size, dtype=bool); is_new[0] = True
        is_new[1:] = (ws[1:] != ws[:-1]) | (ss[1:] != ss[:-1]) | (ds_s[1:] != ds_s[:-1])
        starts = np.flatnonzero(is_new)
        del ws, ss, ds_s, is_new

    p_src = src_k[ord_p][starts]; p_dst = dst_k[ord_p][starts]; p_w = w_k[ord_p][starts]
    p_tf = np.minimum.reduceat(tf_k[ord_p], starts)
    p_x = np.maximum.reduceat(x_k[ord_p], starts)
    p_wk = np.maximum.reduceat(wk_k[ord_p], starts)
    del src_k, dst_k, tf_k, w_k, x_k, wk_k, ord_p, starts

    ms = (node_types[p_src] == 0); md = (node_types[p_dst] == 0)
    sub_all = np.concatenate([p_src[ms], p_dst[md]]).astype(np.int32, copy=False)
    w_all = np.concatenate([p_w[ms], p_w[md]]).astype(np.int64, copy=False)
    tf_all = np.concatenate([p_tf[ms], p_tf[md]]).astype(np.int64, copy=False)
    x_all = np.concatenate([p_x[ms], p_x[md]]).astype(np.float64, copy=False)
    wk_all = np.concatenate([p_wk[ms], p_wk[md]]).astype(np.int8, copy=False)
    del p_src, p_dst, p_w, p_tf, p_x, p_wk, ms, md

    ord_sw = np.lexsort((w_all, sub_all))
    sub_s = sub_all[ord_sw]; w_s = w_all[ord_sw]; tf_s = tf_all[ord_sw]; x_s = x_all[ord_sw]; wk_s = wk_all[ord_sw]
    del sub_all, w_all, tf_all, x_all, wk_all, ord_sw

    chg_sw = np.empty(sub_s.size, dtype=bool); chg_sw[0] = True
    chg_sw[1:] = (sub_s[1:] != sub_s[:-1]) | (w_s[1:] != w_s[:-1])
    sw_starts = np.flatnonzero(chg_sw)
    del chg_sw

    M = int(sw_starts.size)
    out_subj = sub_s[sw_starts]; out_win = w_s[sw_starts]
    out_first_ts = np.minimum.reduceat(tf_s, sw_starts)
    out_f1 = np.maximum.reduceat(x_s, sw_starts)
    out_has_weak = np.maximum.reduceat(wk_s, sw_starts).astype(np.int8)
    out_f3 = np.zeros(M, dtype=np.float64)
    if f3_map:
        f3_get = f3_map.get
        for idx, (sn, wn) in enumerate(zip(out_subj.tolist(), out_win.tolist())):
            v = f3_get((sn, wn), 0)
            if v:
                out_f3[idx] = float(v)

    out_f2 = out_has_weak.astype(np.float64)
    chg_s = np.empty(M, dtype=bool); chg_s[0] = True; chg_s[1:] = out_subj[1:] != out_subj[:-1]
    s_starts = np.flatnonzero(chg_s)
    s_ends = np.empty_like(s_starts); s_ends[:-1] = s_starts[1:]; s_ends[-1] = M
    win_list = out_win.tolist(); hw_list = out_has_weak.tolist()
    for sa, sb in zip(s_starts.tolist(), s_ends.tolist()):
        if (sb - sa) == 1:
            continue
        weak_wins: list[int] = []
        for i in range(sa, sb):
            wi = win_list[i]
            if hw_list[i]:
                weak_wins.append(wi)
            cnt_f2 = 0
            for w_prev in reversed(weak_wins):
                if (wi - w_prev) <= 2:
                    cnt_f2 += 1
                else:
                    break
            out_f2[i] = float(cnt_f2)
    return out_subj, out_win, out_first_ts, out_f1, out_f2, out_f3


def _run_j_act_k8_from_agg(
    ds_ctx: dict[str, Any],
    cdir: Path,
    va_str_agg: np.ndarray,
    te_str_agg: np.ndarray,
    val_f3_map: dict[tuple[int, int], int],
    test_f3_map: dict[tuple[int, int], int],
    active_sw: set[tuple[int, int]],
    c_emit_by_nid: dict[int, int],
    t_emit_by_nid: dict[int, int],
    *,
    k_h: int = 8,
) -> dict[int, int]:
    """Pure in-memory exact `J_act_k8` confirmation using live f3 maps & native activity map (ZERO duckdb!)."""
    import paper2.backend_v2 as tf

    if not t_emit_by_nid:
        return {}

    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_ev = bundle["val_full"]
    test_ev = bundle["test"]
    gamma = bundle["node_gamma"]
    node_types = bundle["node_types"]
    val_hours = float(bundle["val_hours"])

    x_val = tf.familiarity_edge_score(va_str_agg, val_ev["src"], val_ev["dst"], gamma)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    q_val = cal_full.transform(x_val)
    # Exact hourly threshold matching inv_readout.hourly_threshold_on_q (R_WEAK_PRIMARY=30.0)
    n_vq = int(q_val.size)
    k_q = max(10, min(n_vq - 1, int(round(30.0 * max(val_hours, 1e-6)))))
    tw_deploy = float(np.partition(q_val, n_vq - k_q)[n_vq - k_q])

    v_sub, _v_w, _v_ft, v_f1, _v_f2, _v_f3 = _extract_sw_f123_pure(
        val_ev, x_val, q_val, tw_deploy, node_types, val_f3_map
    )
    if v_sub.size > 0:
        chg_v = np.empty(v_sub.size, dtype=bool); chg_v[0] = True
        chg_v[1:] = v_sub[1:] != v_sub[:-1]
        val_f1_ent = np.maximum.reduceat(v_f1, np.flatnonzero(chg_v))
        val_f1_p90 = float(np.quantile(val_f1_ent, 0.90))
    else:
        val_f1_p90 = 0.0
    del x_val, q_val, v_sub, _v_w, _v_ft, v_f1, _v_f2, _v_f3

    x_test = tf.familiarity_edge_score(te_str_agg, test_ev["src"], test_ev["dst"], gamma)
    q_test = cal_full.transform(x_test)
    t_sub, t_win, t_ft, t_f1, t_f2, t_f3 = _extract_sw_f123_pure(
        test_ev, x_test, q_test, tw_deploy, node_types, test_f3_map
    )
    del x_test, q_test

    m = int(t_sub.size)
    if m == 0:
        return {}
    ord_w = np.argsort(t_win, kind="mergesort")
    w_s = t_win[ord_w]; s_s = t_sub[ord_w]
    f1_s = t_f1[ord_w]; f2_s = t_f2[ord_w]; f3_s = t_f3[ord_w]; ft_s = t_ft[ord_w]
    chg = np.empty(m, dtype=bool); chg[0] = True; chg[1:] = w_s[1:] != w_s[:-1]
    w_starts = np.flatnonzero(chg)
    w_ends = np.empty_like(w_starts); w_ends[:-1] = w_starts[1:]; w_ends[-1] = m
    wf_by_win = {int(w_s[a]): (int(a), int(b)) for a, b in zip(w_starts.tolist(), w_ends.tolist())}
    t_win_set = {(et // int(pc.TICK_NS)) - 1 for et in t_emit_by_nid.values()}
    all_wins = sorted(set(wf_by_win.keys()) | t_win_set)
    min_t_emit = min(t_emit_by_nid.values())

    run_f1: dict[int, float] = {}; run_f2: dict[int, float] = {}; run_f3: dict[int, float] = {}; run_ft: dict[int, int] = {}
    gated: set[int] = set()
    first_hit: dict[int, int] = {}
    j_act_out: dict[int, int] = {}

    for w in all_wins:
        win_end = (w + 1) * int(pc.TICK_NS)
        if w in wf_by_win:
            a, b = wf_by_win[w]
            for nid, v1, v2, v3, vt in zip(s_s[a:b].tolist(), f1_s[a:b].tolist(), f2_s[a:b].tolist(), f3_s[a:b].tolist(), ft_s[a:b].tolist()):
                if nid not in run_f1:
                    run_f1[nid] = v1; run_f2[nid] = v2; run_f3[nid] = v3; run_ft[nid] = vt
                else:
                    if v1 > run_f1[nid]: run_f1[nid] = v1
                    if v2 > run_f2[nid]: run_f2[nid] = v2
                    if v3 > run_f3[nid]: run_f3[nid] = v3
                    if vt < run_ft[nid]: run_ft[nid] = vt
                if run_f2[nid] >= 1.0 or run_f1[nid] >= val_f1_p90:
                    gated.add(nid)
        if win_end < min_t_emit or not gated:
            continue
        cand_t = [nid for nid, et in t_emit_by_nid.items() if et <= win_end and nid in gated and nid not in j_act_out and c_emit_by_nid.get(nid, 1 << 62) > win_end]
        if not cand_t:
            continue
        c_now = {nid for nid, et in c_emit_by_nid.items() if et <= win_end}
        elig = [nid for nid in gated if nid not in c_now]
        if len(elig) > k_h:
            elig.sort(key=lambda n: (-run_f3[n], -run_f1[n], run_ft[n], pc.norm_u(un[n])))
            h_now = set(elig[:k_h])
        else:
            h_now = set(elig)
        for nid in cand_t:
            if nid in h_now:
                if nid not in first_hit:
                    first_hit[nid] = w
                elif (nid, w) in active_sw:
                    j_act_out[nid] = int(win_end)
    return j_act_out


def _compute_subject_f3_map_from_raw(
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    ts: np.ndarray,
    node_types: np.ndarray,
    *,
    span_ns: int = int(pc.TICK_NS),
) -> dict[tuple[int, int], int]:
    """Pure C++/NumPy exact f3 map (zero duckdb import!)."""
    from inv_kernels import compute_f3_fast

    if src.size == 0:
        return {}
    m_in = (node_types[dst] == 0)
    m_out = (node_types[src] == 0)
    c_in = dst[m_in]; p_in = src[m_in]; t_in = ts[m_in]
    k_in = (rel[m_in].astype(np.int8) * 3 + node_types[p_in].astype(np.int8)).astype(np.int8)
    w_in = (t_in // int(pc.TICK_NS)).astype(np.int64)
    c_out = src[m_out]; p_out = dst[m_out]; t_out = ts[m_out]
    k_out = (rel[m_out].astype(np.int8) * 3 + node_types[p_out].astype(np.int8)).astype(np.int8)
    w_out = (t_out // int(pc.TICK_NS)).astype(np.int64)
    if c_in.size == 0 or c_out.size == 0:
        return {}
    n_nodes = int(node_types.size)
    has_i = np.zeros(n_nodes, dtype=bool); has_o = np.zeros(n_nodes, dtype=bool)
    has_i[c_in] = True; has_o[c_out] = True
    both = has_i & has_o
    del has_i, has_o
    if not np.any(both):
        return {}
    fi = both[c_in]; fo = both[c_out]
    centers = np.concatenate([c_in[fi], c_out[fo]])
    ts_all = np.concatenate([t_in[fi], t_out[fo]])
    peers = np.concatenate([p_in[fi], p_out[fo]])
    k30 = np.concatenate([k_in[fi], k_out[fo]])
    wins = np.concatenate([w_in[fi], w_out[fo]])
    inc = np.concatenate([np.ones(int(np.sum(fi)), dtype=np.int8), np.zeros(int(np.sum(fo)), dtype=np.int8)])
    del c_in, p_in, t_in, k_in, w_in, c_out, p_out, t_out, k_out, w_out, fi, fo, both
    ord_i = np.lexsort((ts_all, centers))
    oc, ow, of = compute_f3_fast(
        centers[ord_i], ts_all[ord_i], peers[ord_i], inc[ord_i], k30[ord_i], wins[ord_i], span_ns=span_ns
    )
    return {(int(c), int(w)): int(v) for c, w, v in zip(oc.tolist(), ow.tolist(), of.tolist())}


def _run_worker_11k8_gpu_stream(ds: str, tmp_hist_root: Path) -> dict[str, Any]:
    t_proc0 = perf_counter()
    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    from paper2.streaming_model import RelationMLPFrontend
    from causalite_trans_model import (
        CausaLiteTransHeads,
        EVENT_HIST_DTYPE,
        NUM_RELS,
        _eval_surprises_stream,
        _load_win_pair_lib,
    )
    from recover_frozen_scores import _combine_all_outputs
    from v23_ch3_modules import compute_val_test_residuals_and_fold_stats

    ds_u = ds.upper()

    hdir = tmp_hist_root / ds_u
    hist_b = json.loads((tmp_hist_root / f"hist_bench_{ds_u}.json").read_text(encoding="utf-8"))
    h_mf = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    cdir = pc.P1_VS_9G_DIR / "cache" / ds_u
    mdir_f2 = pc.P1_VS_9G_DIR / f"models/{ds_u}/s0"
    d0_sdir = pc.D0 / f"models/{ds_u}/s0"

    # 1. Cold start: load F2 + Trans 4-head checkpoints + C libs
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
    tr_model = CausaLiteTransHeads(
        int(tr_ckpt["dir_vocab_size"]), int(tr_ckpt["role_vocab_size"]), int(tr_ckpt["cat_vocab_size"]),
        hidden=int(tr_ckpt["hidden"]), dropout=0.1,
    ).to(device)
    tr_model.load_state_dict({k: v.to(device) for k, v in tr_ckpt["model_state_dict"].items()})
    tr_model.eval()
    lib = _load_win_pair_lib()
    torch.cuda.synchronize(device)
    cold_start_sec = perf_counter() - t_proc0

    # 2. Data load (streaming backend context)
    t_ld0 = perf_counter()
    ds_ctx = ch3b.load_backend_ds_context(ds_u)
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    n_test_agg = int(test_ev["src"].size)
    n_test_raw = int(test_ev["count"].sum(dtype=np.int64))
    t_test_start = int(test_ev["t_first"].min()) if test_ev["t_first"].size else 0
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    data_load_sec = perf_counter() - t_ld0

    # 3. F2 GPU Forward (pair reprs + live S2_mean) + Trans 4-Head GPU Forward (live S_trans_agg + live ctx_agg + live ctx_mask)
    def _open_sp(sp: str, need_mmaps: bool = True) -> dict[str, Any]:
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

    t_f2_acc = 0.0
    t_tr_acc = 0.0
    t_j_prep_acc = 0.0
    st_ptr = lib.alloc_states(num_nodes)
    assert st_ptr
    try:
        # Train warmup
        tr_sp = _open_sp("train", need_mmaps=any_tail20)
        t0 = perf_counter()
        tr_h, tr_ss, tr_sd, tr_u, _ = _extract_f2_reprs_and_s2_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "train",
            node_tpl_id, tpl_w2v, tr_sp["agg_to_pair"],
        )
        torch.cuda.synchronize(device)
        t_f2_acc += perf_counter() - t0
        t20_full_s = None
        if any_tail20:
            t0 = perf_counter()
            tr_n = int(tr_sp["n_raw"])
            t20_cut = int(tr_ckpt["tail20_t_cut"])
            t20_start = int(np.searchsorted(tr_sp["mm_tns"], t20_cut, side="left"))
            t20_idx = np.arange(t20_start, tr_n, dtype=np.int64)
            t20_full_s = _eval_surprises_stream(
                tr_model, tr_sp["mm_hist"], tr_sp["mm_agg"], tr_sp["mm_pair"],
                tr_sp["agg_src"], tr_sp["agg_dst"], tr_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, tr_h, tr_ss, tr_sd, tr_u, device,
                indices=t20_idx, batch_size=32768,
            )
            torch.cuda.synchronize(device)
            t_tr_acc += perf_counter() - t0
        del tr_h, tr_ss, tr_sd, tr_u, tr_sp; gc.collect()

        # VAL
        va_sp = _open_sp("val", need_mmaps=True)
        t0 = perf_counter()
        va_h, va_ss, va_sd, va_u, va_s0 = _extract_f2_reprs_and_s2_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "val",
            node_tpl_id, tpl_w2v, va_sp["agg_to_pair"],
        )
        torch.cuda.synchronize(device)
        t_f2_acc += perf_counter() - t0

        t0 = perf_counter()
        va_full_s = _eval_surprises_stream(
            tr_model, va_sp["mm_hist"], va_sp["mm_agg"], va_sp["mm_pair"],
            va_sp["agg_src"], va_sp["agg_dst"], va_sp["agg_rel"],
            node_types, node_role_v, node_dir_v, node_cat_v,
            dir_train_vocab, role_train_vocab, va_h, va_ss, va_sd, va_u, device,
            batch_size=32768,
        )
        refs = {}
        for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
            src_d = t20_full_s if (use_tail20.get(k, False) and t20_full_s is not None) else va_full_s
            arr = src_d[k]; ok = np.isfinite(arr)
            refs[k] = np.sort(arr[ok].astype(np.float32)) if np.any(ok) else np.array([0.0], dtype=np.float32)
        va_str, _va_h1, va_ctx, va_cmask = _combine_all_outputs(va_full_s, refs, oof_blocks=5, use_tail20=use_tail20)
        n_va_agg = int(va_sp["agg_cnt"].size)
        va_cnt = np.maximum(va_sp["agg_cnt"].astype(np.float64), 1.0)
        va_agg_row = np.asarray(va_sp["mm_agg"], dtype=np.int32)
        va_str_agg = (np.bincount(va_agg_row, weights=va_str.astype(np.float64), minlength=n_va_agg) / va_cnt).astype(np.float32)
        va_has_ctx = va_cmask > 0
        va_ctx_sum = np.bincount(va_agg_row[va_has_ctx], weights=va_ctx[va_has_ctx].astype(np.float64), minlength=n_va_agg)
        va_ctx_cnt = np.bincount(va_agg_row[va_has_ctx], minlength=n_va_agg)
        va_c = np.where(va_ctx_cnt > 0, va_ctx_sum / np.maximum(va_ctx_cnt, 1), 0.0).astype(np.float32)
        va_m = np.zeros(n_va_agg, dtype=np.uint8)
        np.bitwise_or.at(va_m, va_agg_row, va_cmask)
        torch.cuda.synchronize(device)
        t_tr_acc += perf_counter() - t0

        # Live VAL f3 map for J_act_k8 (pure C++/NumPy from raw VAL stream!)
        tj0 = perf_counter()
        val_f3_map = _compute_subject_f3_map_from_raw(
            va_sp["agg_src"][va_agg_row], va_sp["agg_dst"][va_agg_row], va_sp["agg_rel"][va_agg_row],
            np.asarray(va_sp["mm_tns"], dtype=np.int64), node_types,
        )
        t_j_prep_acc += perf_counter() - tj0
        del va_h, va_ss, va_sd, va_u, va_full_s, t20_full_s, va_str, _va_h1, va_ctx, va_cmask, va_agg_row, va_sp; gc.collect()

        # TEST
        te_sp = _open_sp("test", need_mmaps=True)
        t0 = perf_counter()
        te_h, te_ss, te_sd, te_u, te_s0 = _extract_f2_reprs_and_s2_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "test",
            node_tpl_id, tpl_w2v, te_sp["agg_to_pair"],
        )
        torch.cuda.synchronize(device)
        t_f2_acc += perf_counter() - t0

        t0 = perf_counter()
        te_n = int(te_sp["n_raw"])
        te_str_sum = np.zeros(n_test_agg, dtype=np.float64)
        te_ctx_sum = np.zeros(n_test_agg, dtype=np.float64)
        te_ctx_cnt = np.zeros(n_test_agg, dtype=np.int64)
        te_m = np.zeros(n_test_agg, dtype=np.uint8)
        for s0 in range(0, te_n, 2_000_000):
            s1 = min(te_n, s0 + 2_000_000)
            c_surp = _eval_surprises_stream(
                tr_model, te_sp["mm_hist"], te_sp["mm_agg"], te_sp["mm_pair"],
                te_sp["agg_src"], te_sp["agg_dst"], te_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, te_h, te_ss, te_sd, te_u, device,
                indices=np.arange(s0, s1, dtype=np.int64), batch_size=32768,
            )
            c_str, _c_h1, c_ctx, c_cm = _combine_all_outputs(c_surp, refs, oof_blocks=0, use_tail20=use_tail20)
            ar_c = np.asarray(te_sp["mm_agg"][s0:s1], dtype=np.int32)
            np.add.at(te_str_sum, ar_c, c_str.astype(np.float64))
            hc_m = c_cm > 0
            if np.any(hc_m):
                np.add.at(te_ctx_sum, ar_c[hc_m], c_ctx[hc_m].astype(np.float64))
                np.add.at(te_ctx_cnt, ar_c[hc_m], 1)
                np.bitwise_or.at(te_m, ar_c[hc_m], c_cm[hc_m])
            del c_surp, c_str, _c_h1, c_ctx, c_cm, ar_c
        te_cnt = np.maximum(te_sp["agg_cnt"].astype(np.float64), 1.0)
        te_str_agg = (te_str_sum / te_cnt).astype(np.float32)
        te_c = np.where(te_ctx_cnt > 0, te_ctx_sum / np.maximum(te_ctx_cnt, 1), 0.0).astype(np.float32)
        torch.cuda.synchronize(device)
        t_tr_acc += perf_counter() - t0

        # Live TEST f3 map + native (subject, win) activity set from raw TEST stream!
        tj0 = perf_counter()
        te_agg_all = np.asarray(te_sp["mm_agg"], dtype=np.int32)
        te_tns_all = np.asarray(te_sp["mm_tns"], dtype=np.int64)
        te_src_raw = te_sp["agg_src"][te_agg_all]
        te_dst_raw = te_sp["agg_dst"][te_agg_all]
        te_rel_raw = te_sp["agg_rel"][te_agg_all]
        test_f3_map = _compute_subject_f3_map_from_raw(te_src_raw, te_dst_raw, te_rel_raw, te_tns_all, node_types)
        w_raw = (te_tns_all // int(pc.TICK_NS)).astype(np.int64)
        w_min = int(w_raw.min()) if w_raw.size else 0
        w_off = (w_raw - w_min).astype(np.uint64)
        m_so = node_types[te_src_raw] == 0
        m_si = node_types[te_dst_raw] == 0
        k_act = np.unique(np.concatenate([
            (te_src_raw[m_so].astype(np.uint64) << np.uint64(24)) | w_off[m_so],
            (te_dst_raw[m_si].astype(np.uint64) << np.uint64(24)) | w_off[m_si],
        ]))
        active_sw = set(zip(
            (k_act >> np.uint64(24)).astype(np.int64).tolist(),
            (((k_act & np.uint64(0xFFFFFF)).astype(np.int64)) + w_min).tolist(),
        ))
        del te_agg_all, te_tns_all, te_src_raw, te_dst_raw, te_rel_raw, w_raw, w_off, k_act
        t_j_prep_acc += perf_counter() - tj0
        del te_h, te_ss, te_sd, te_u, te_sp; gc.collect()
    finally:
        lib.free_states(st_ptr)

    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 2), 2)
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved(device) / float(1024 ** 2), 2)

    # Post-forward untimed parity check vs frozen disk scores (ensuring ZERO drift!)
    ref_te_s0 = np.load(mdir_f2 / "test_S2_mean.npy")
    f2_max_diff = float(np.max(np.abs(te_s0 - ref_te_s0))) if te_s0.size else 0.0
    assert f2_max_diff < 1e-4, f"11_k8 {ds_u} live S2_mean parity fail: {f2_max_diff}"
    del ref_te_s0
    ref_te_str = np.load(d0_sdir / "test_S_trans_agg.npy")
    tr_max_diff = float(np.max(np.abs(te_str_agg - ref_te_str))) if te_str_agg.size else 0.0
    assert tr_max_diff < 1e-4, f"11_k8 {ds_u} live S_trans parity fail: {tr_max_diff}"
    del ref_te_str
    ref_te_ctx = np.load(pc.D1 / f"agg_heads/{ds_u}/s0/test_ctx_agg.npy")
    ctx_max_diff = float(np.max(np.abs(te_c - ref_te_ctx))) if te_c.size else 0.0
    assert ctx_max_diff < 1e-4, f"11_k8 {ds_u} live ctx_agg parity fail: {ctx_max_diff}"
    del ref_te_ctx

    # 4. Residual shrinkage A_sh (n/(n+1000)) on LIVE VAL + TEST arrays
    va_rel = np.asarray(val_full["rel"], dtype=np.int8)
    te_rel = np.asarray(test_ev["rel"], dtype=np.int8)

    t_res0 = perf_counter()
    va_res, te_res, _ = compute_val_test_residuals_and_fold_stats(
        ds_u, 0, va_s0, va_c, va_rel, va_m, te_s0, te_c, te_rel, te_m
    )
    residual_shrink_sec = perf_counter() - t_res0

    # 5. Streaming POT + region corroboration for Base-C, S_sh (calibrated T), and C_trans
    t_pot0 = perf_counter()
    gamma = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    ref_c = json.loads((pc.R3_C_STATE / f"C_{ds_u}_0.json").read_text(encoding="utf-8"))
    ref_res_rows = [r for r in pc.read_csv(pc.V23_DIR / "residual_effect.csv") if r["dataset"] == ds_u and int(r["seed"]) == 0 and r["variant"] == "sh"]
    thr_sh = float(ref_res_rows[0]["thr_new"]); tau_sh = float(ref_res_rows[0]["tau_new"])

    x_va_c = tf.familiarity_edge_score(va_s0, val_full["src"], val_full["dst"], gamma)
    cal_c = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_c)
    m_c = ch3b._fit_pot_params(cal_c, x_va_c, ds_ctx["g_val_full"], val_hours, node_gamma_use=gamma, lower=None)
    del x_va_c
    out_c = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_s0, ds_ctx=ds_ctx, cal_pot=cal_c, m_pot=m_c,
        collect_null_only=False, thresholds_main=(float(ref_c["thr"]), float(ref_c["tau"])), t_test_end_ns=t_test_end,
    )

    x_va_sh = tf.familiarity_edge_score(va_res["sh"], val_full["src"], val_full["dst"], gamma)
    cal_sh = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_sh)
    m_sh = ch3b._fit_pot_params(cal_sh, x_va_sh, ds_ctx["g_val_full"], val_hours, node_gamma_use=gamma, lower=None)
    del x_va_sh
    out_sh = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_res["sh"], ds_ctx=ds_ctx, cal_pot=cal_sh, m_pot=m_sh,
        collect_null_only=False, thresholds_main=(thr_sh, tau_sh), t_test_end_ns=t_test_end,
    )

    ct_ref = json.loads((pc.D0 / f"cells/C_trans_{ds_u}_s0.json").read_text(encoding="utf-8"))
    x_va_t = tf.familiarity_edge_score(va_str_agg, val_full["src"], val_full["dst"], gamma)
    cal_t = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_t)
    m_t = ch3b._fit_pot_params(cal_t, x_va_t, ds_ctx["g_val_full"], val_hours, node_gamma_use=gamma, lower=None)
    del x_va_t
    out_t = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_str_agg, ds_ctx=ds_ctx, cal_pot=cal_t, m_pot=m_t,
        collect_null_only=False, thresholds_main=(float(ct_ref["thr"]), float(ct_ref["tau"])), t_test_end_ns=t_test_end,
    )
    pot_stream_sec = perf_counter() - t_pot0

    # 6. Live J_act_k8 closed-window confirmation + union emission
    t_j0 = perf_counter()
    j_act_nids = _run_j_act_k8_from_agg(
        ds_ctx, cdir, va_str_agg, te_str_agg, val_f3_map, test_f3_map, active_sw,
        {int(k): int(v) for k, v in out_c["book_c"].items()},
        {int(k): int(v) for k, v in out_t["book_c"].items()},
        k_h=8,
    )
    j_act_k8_sec = t_j_prep_acc + (perf_counter() - t_j0)

    # Post-timing HARD 100% BIT-EXACT alerts_sha256 parity check on LIVE S_sh U J_act_k8!
    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    k11_a_ref, _, _ = pc.load_11k8_cell(ds_u, 0, eval_u)
    live_a: dict[str, int] = {}
    for book in (out_c["book_c"], out_sh["book_c"], j_act_nids):
        for nid, ts in book.items():
            u = pc.norm_u(un[int(nid)])
            if u in eval_u:
                if u not in live_a or int(ts) < live_a[u]:
                    live_a[u] = int(ts)
    sha_live = hashlib.sha256("\n".join(sorted(live_a.keys())).encode("utf-8")).hexdigest()
    sha_ref = hashlib.sha256("\n".join(sorted(k11_a_ref.keys())).encode("utf-8")).hexdigest()
    assert sha_live == sha_ref, (
        f"11_k8 {ds_u} S0 LIVE alerts_sha256 mismatch! live={len(live_a)} ref={len(k11_a_ref)} "
        f"extra={len(set(live_a)-set(k11_a_ref))} miss={len(set(k11_a_ref)-set(live_a))}"
    )
    first_emit_ns = min(live_a.values()) if live_a else None
    first_stream_lag_sec = round((first_emit_ns - t_test_start) / 1e9, 2) if first_emit_ns is not None else None
    frac_first = ((first_emit_ns - t_test_start) / float(max(1, t_test_end - t_test_start))) if first_emit_ns is not None else 1.0
    frac_first = max(0.0, min(1.0, frac_first))

    hist_sec = float(hist_b["hist_scan_sec"])
    peak_tree_rss = max(float(hist_b["hist_peak_rss_mb"]), _peak_rss_mb())
    stream_only_sec = hist_sec + t_f2_acc + t_tr_acc + residual_shrink_sec + pot_stream_sec + j_act_k8_sec
    tot_e2e_sec = cold_start_sec + data_load_sec + stream_only_sec

    res = {
        "method": "11_k8", "dataset": ds_u, "seed": 0,
        "test_raw_events": n_test_raw, "test_agg_edges": n_test_agg,
        "cold_start_sec": round(cold_start_sec, 3),
        "data_load_sec": round(data_load_sec, 3),
        "hist_scan_sec": round(hist_sec, 3),
        "f2_feat_gpu_sec": round(t_f2_acc, 3),
        "trans_gpu_sec": round(t_tr_acc, 3),
        "residual_shrink_sec": round(residual_shrink_sec, 3),
        "pot_stream_agg_sec": round(pot_stream_sec, 3),
        "j_act_k8_confirm_sec": round(j_act_k8_sec, 3),
        "total_e2e_sec": round(tot_e2e_sec, 3),
        "stream_infer_sec": round(stream_only_sec, 3),
        "throughput_raw_ev_per_sec": round(n_test_raw / max(stream_only_sec, 1e-6), 1),
        "throughput_agg_ev_per_sec": round(n_test_agg / max(stream_only_sec, 1e-6), 1),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_res_mb": peak_vram_res_mb,
        "peak_rss_mb": round(peak_tree_rss, 2),
        "first_alert_stream_lag_sec": first_stream_lag_sec,
        "first_alert_wall_est_sec": round(cold_start_sec + data_load_sec + frac_first * stream_only_sec, 2),
        "n_alerts": len(live_a),
        "alerts_sha256": sha_live,
        "f2_max_diff": round(f2_max_diff, 8),
        "trans_max_diff": round(tr_max_diff, 8),
        "ctx_max_diff": round(ctx_max_diff, 8),
    }
    pc.atomic_write_json(pc.D_BENCH / f"s0_11_k8_{ds_u}.json", res, indent=2)
    print(f"[BENCH 11_k8  {ds_u:13s}] tot={res['total_e2e_sec']}s (hist={res['hist_scan_sec']}s f2={res['f2_feat_gpu_sec']}s tr={res['trans_gpu_sec']}s res={res['residual_shrink_sec']}s pot={res['pot_stream_agg_sec']}s j={res['j_act_k8_confirm_sec']}s) thr={res['throughput_raw_ev_per_sec']:,.0f} ev/s VRAM={peak_vram_alloc_mb}MB RSS={res['peak_rss_mb']}MB", flush=True)
    return res


# =============================================================================
# 4. Orchestrator + Table Compiler (`tables/p1_efficiency.{csv,tex}`)
# =============================================================================

def compile_efficiency_tables() -> dict[str, Any]:
    params_p = pc.D_BENCH / "params_audit.json"
    params_rows = json.loads(params_p.read_text(encoding="utf-8"))
    p_by_ds = {r["dataset"]: r for r in params_rows}

    ours_rows: list[dict[str, Any]] = []
    for m in ("Base-C", "11_k8"):
        for ds in pc.ALL_DATASETS:
            bp = pc.D_BENCH / f"s0_{m}_{ds}.json"
            if not bp.exists():
                continue
            b = json.loads(bp.read_text(encoding="utf-8"))
            pr = p_by_ds[ds]
            ours_rows.append({
                "row_type": "ours_s0_clean",
                "method": m, "display": pc.METHOD_DISPLAY[m], "dataset": ds,
                "params_total": pr["Total_BaseC_params"] if m == "Base-C" else pr["Total_11k8_params"],
                "params_f2": pr["F2_params"],
                "params_trans": 0 if m == "Base-C" else pr["Trans_total_params"],
                "params_trans_emb": 0 if m == "Base-C" else pr["Trans_emb_params"],
                "params_trans_mlp": 0 if m == "Base-C" else pr["Trans_mlp_ln_params"],
                "resident_state_mb": pr["Resident_state_BaseC_MB"] if m == "Base-C" else pr["Resident_state_11k8_MB"],
                **{k: b[k] for k in (
                    "test_raw_events", "test_agg_edges", "cold_start_sec", "data_load_sec",
                    "hist_scan_sec", "f2_feat_gpu_sec", "trans_gpu_sec", "residual_shrink_sec",
                    "pot_stream_agg_sec", "j_act_k8_confirm_sec", "total_e2e_sec", "stream_infer_sec",
                    "throughput_raw_ev_per_sec", "throughput_agg_ev_per_sec",
                    "peak_vram_alloc_mb", "peak_vram_res_mb", "peak_rss_mb",
                    "first_alert_stream_lag_sec", "first_alert_wall_est_sec",
                )},
            })

    # Load historical external baseline efficiency (S0 + 5-seed mean from all8_5seed_cells, all8_tuned_5seed_cells,
    # and sibling resources.json for STAGE9B untuned ORTHRUS/VELOX; ZERO MSTC!)
    unt_cells = pc.read_csv(pc.STAGE9B_UNTUNED_DIR / "all8_5seed_cells.csv")
    tun_cells = pc.read_csv(pc.STAGE9B_TUNED_DIR / "all8_tuned_5seed_cells.csv")
    mf_inputs = pc.read_csv(pc.TABLES_DIR / "manifest_inputs.csv")
    mf_by_md = {(r["method"], r["dataset"]): [] for r in mf_inputs}
    for r in mf_inputs:
        mf_by_md[(r["method"], r["dataset"])].append(r)

    ext_rows: list[dict[str, Any]] = []
    for grp_lbl, src_rows, pref in (("ext_untuned_hist", unt_cells, "U_"), ("ext_tuned_hist", tun_cells, "T_")):
        for bl in pc.EXT_BASELINES_7:
            csv_m = "VELOX_UNIFIED" if (pref == "U_" and bl == "VELOX") else bl
            m_id = f"{pref}{bl}"
            for ds in pc.ALL_DATASETS:
                sub = [r for r in src_rows if r["method"] == csv_m and r["dataset"] == ds]
                ws = [float(r["wall_sec"]) for r in sub if r.get("wall_sec") not in (None, "", "NA")]
                rs = [float(r["peak_rss_mib"]) for r in sub if r.get("peak_rss_mib") not in (None, "", "NA")]
                vs = [float(r["peak_vram_mib"]) for r in sub if r.get("peak_vram_mib") not in (None, "", "NA")]
                if not ws:
                    for mr in mf_by_md.get((m_id, ds), []):
                        ap = Path(mr["artifact_path"])
                        for rp in (ap / "resources.json", ap.parent / "resources.json"):
                            if rp.exists():
                                rj = json.loads(rp.read_text(encoding="utf-8"))
                                if rj.get("wall_sec") is not None:
                                    ws.append(float(rj["wall_sec"]))
                                if rj.get("peak_rss_gib") is not None:
                                    rs.append(float(rj["peak_rss_gib"]) * 1024.0)
                                elif rj.get("peak_rss_mib") is not None:
                                    rs.append(float(rj["peak_rss_mib"]))
                                if rj.get("peak_vram_mib") is not None:
                                    vs.append(float(rj["peak_vram_mib"]))
                                break
                pr = p_by_ds[ds]
                w_m = pc.mean_val(ws) if ws else None
                ext_rows.append({
                    "row_type": grp_lbl, "method": m_id, "display": pc.METHOD_DISPLAY[m_id], "dataset": ds,
                    "params_total": "", "params_f2": "", "params_trans": "", "params_trans_emb": "", "params_trans_mlp": "",
                    "resident_state_mb": "",
                    "test_raw_events": pr["test_raw_events"], "test_agg_edges": pr["test_agg_edges"],
                    "cold_start_sec": "", "data_load_sec": "", "hist_scan_sec": "", "f2_feat_gpu_sec": "",
                    "trans_gpu_sec": "", "residual_shrink_sec": "", "pot_stream_agg_sec": "", "j_act_k8_confirm_sec": "",
                    "total_e2e_sec": round(w_m, 2) if w_m is not None else "", "stream_infer_sec": "",
                    "throughput_raw_ev_per_sec": round(pr["test_raw_events"] / max(w_m, 1e-6), 1) if (w_m is not None and w_m > 0) else "",
                    "throughput_agg_ev_per_sec": "",
                    "peak_vram_alloc_mb": round(max(vs), 1) if vs else "",
                    "peak_vram_res_mb": "",
                    "peak_rss_mb": round(max(rs), 1) if rs else "",
                    "first_alert_stream_lag_sec": "", "first_alert_wall_est_sec": "",
                })

    all_eff = ours_rows + ext_rows
    pc.write_csv(pc.TABLES_DIR / "p1_efficiency.csv", all_eff)
    pc.write_csv(pc.TABLES_DIR / "p1_params_audit.csv", params_rows)

    # Emit publication LaTeX table (`tables/p1_efficiency.tex`) — Ours S0 clean per-dataset + External 6-ds summary!
    def _te(s: str) -> str:
        return s.replace("_", "\\_")

    tex = [
        "% Table: Clean isolated Seed-0 runtime, throughput, VRAM, RSS & exact unique parameter count.",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Clean isolated Seed-0 inference efficiency and unique parameter count of \\texttt{Base-C} and \\texttt{11\\_k8} across all 6 DARPA TC datasets (single-process, zero contention, GPU synchronized).}",
        "\\label{tab:p1_efficiency}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccccc}", "\\toprule",
        "Dataset & Method & Params (F2+Trans) & State (MB) & Cold+Load (s) & Hist+F2+Trans (s) & Res+POT+J8 (s) & Total (s) & Throughput (ev/s) & Peak VRAM (MB) & Peak RSS (MB) & First-Alert Lag (s) \\\\",
        "\\midrule",
    ]
    for ds in pc.ALL_DATASETS:
        for m in ("Base-C", "11_k8"):
            r = next((x for x in ours_rows if x["dataset"] == ds and x["method"] == m), None)
            if not r:
                continue
            p_str = f"{r['params_total']:,}" if m == "Base-C" else f"{r['params_total']:,} ({r['params_f2']//1000}k+{r['params_trans']//1000}k)"
            cl = r["cold_start_sec"] + r["data_load_sec"]
            hft = r["hist_scan_sec"] + r["f2_feat_gpu_sec"] + r["trans_gpu_sec"]
            rpj = r["residual_shrink_sec"] + r["pot_stream_agg_sec"] + r["j_act_k8_confirm_sec"]
            lag = f"{r['first_alert_stream_lag_sec']:,.0f}" if r["first_alert_stream_lag_sec"] is not None else "NA"
            tex.append(
                f"{_te(pc.DS_SHORT[ds])} & {_te(r['display'])} & {p_str} & {r['resident_state_mb']:.1f} "
                f"& {cl:.2f} & {hft:.2f} & {rpj:.2f} & \\textbf{{{r['total_e2e_sec']:.2f}}} "
                f"& {r['throughput_raw_ev_per_sec']:,.0f} & {r['peak_vram_alloc_mb']:.1f} & {r['peak_rss_mb']:,.1f} & {lag} \\\\"
            )
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex.extend(["\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_efficiency.tex", "\n".join(tex))
    print(f"[EFF-COMPILE] Wrote {pc.TABLES_DIR / 'p1_efficiency.{csv,tex}'} ({len(ours_rows)} ours + {len(ext_rows)} ext rows)", flush=True)
    return {"n_ours": len(ours_rows), "n_ext": len(ext_rows), "params_rows": params_rows, "ours_rows": ours_rows}


def run_all_clean_s0(*, datasets: list[str] | None = None, force: bool = False) -> None:
    pc.ensure_dirs()
    ds_list = list(pc.ALL_DATASETS) if not datasets else [d.upper() for d in datasets]

    # 1. Exact parameter audit (fast, CPU-only, runs under GPY for torch)
    if force or not (pc.D_BENCH / "params_audit.json").exists():
        env_p = dict(os.environ)
        env_p["CUDA_VISIBLE_DEVICES"] = ""
        env_p["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [GPY, "-u", str(Path(__file__).resolve()), "--worker-params"],
            cwd=str(REPO), env=env_p, check=True,
        )

    # 2. Strictly sequential isolated subprocesses (ZERO concurrency contention!)
    env_gpu0 = dict(os.environ)
    env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"
    env_gpu0["PYTHONDONTWRITEBYTECODE"] = "1"
    env_gpu0["TMPDIR"] = str(pc.D_DIR / "tmp")
    env_cpu = dict(env_gpu0)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""

    for ds in ds_list:
        # Base-C isolated subprocess
        p_bc = pc.D_BENCH / f"s0_Base-C_{ds}.json"
        if force or not p_bc.exists():
            subprocess.run(
                [GPY, "-u", str(Path(__file__).resolve()), "--worker-basec", "--dataset", ds],
                cwd=str(REPO), env=env_gpu0, check=True,
            )
        # 11_k8 isolated hist + isolated gpu_stream + immediate cleanup!
        p_k8 = pc.D_BENCH / f"s0_11_k8_{ds}.json"
        if force or not p_k8.exists():
            tmp_h = pc.D_BENCH / f"tmp_hist_{ds}"
            if tmp_h.exists():
                shutil.rmtree(tmp_h, ignore_errors=True)
            tmp_h.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(
                    [PY, "-u", str(Path(__file__).resolve()), "--worker-11k8-hist", "--dataset", ds, "--tmp-hist", str(tmp_h)],
                    cwd=str(REPO), env=env_cpu, check=True,
                )
                subprocess.run(
                    [GPY, "-u", str(Path(__file__).resolve()), "--worker-11k8-gpu", "--dataset", ds, "--tmp-hist", str(tmp_h)],
                    cwd=str(REPO), env=env_gpu0, check=True,
                )
            finally:
                shutil.rmtree(tmp_h, ignore_errors=True)

    compile_efficiency_tables()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-params", action="store_true")
    ap.add_argument("--worker-basec", action="store_true")
    ap.add_argument("--worker-11k8-hist", action="store_true")
    ap.add_argument("--worker-11k8-gpu", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--tmp-hist", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.worker_params:
        audit_params_and_state()
    elif args.worker_basec:
        _run_worker_basec(args.dataset)
    elif args.worker_11k8_hist:
        _run_worker_11k8_hist(args.dataset, Path(args.tmp_hist))
    elif args.worker_11k8_gpu:
        _run_worker_11k8_gpu_stream(args.dataset, Path(args.tmp_hist))
    elif args.compile_only:
        compile_efficiency_tables()
    else:
        ds_arg = [x.strip() for x in args.dataset.split(",") if x.strip()] or None
        run_all_clean_s0(datasets=ds_arg, force=args.force)


if __name__ == "__main__":
    main()
