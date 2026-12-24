#!/usr/bin/env python3
"""Isolated Single-Cell GPU Trainer & S2_mean Score Exporter for F2_WinMultiHot (TC6 R10-M).

Runs in a dedicated subprocess per (dataset, seed) with explicit CUDA_VISIBLE_DEVICES.
NEVER imports any CPU backend module that clears CUDA_VISIBLE_DEVICES.
Uses streaming chunked TEST window-pair inference so ZERO disk offload is needed even on CADETS_E5!
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_p1_tc6 import (
    CACHE_ROOT,
    HIST_CONT_TOTAL,
    HIST_EMA_TOTAL,
    MODELS_ROOT,
    NUM_RELS_R10M,
    WINDOW_NS_15M,
    add_readonly_paper2_paths,
    build_window_pairs_safe_r10m,
    check_disk_or_pause,
    compute_eweight_train_only,
    get_win_pair_lib_isolated,
    log,
    peak_rss_mib,
    read_json,
    set_isolated_tmp_env,
    sha256_file,
    write_json,
)

set_isolated_tmp_env()
add_readonly_paper2_paths()

from paper2.streaming_model import RelationMLPFrontend  # noqa: E402


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scan_split_into_ram(
    lib: ctypes.CDLL,
    st_ptr: ctypes.c_void_p,
    cdir: Path,
    sp: str,
    ntpl_32: np.ndarray,
    tpl_w2v_32: np.ndarray,
    num_relations: int = NUM_RELS_R10M,
    tick_ns: int = WINDOW_NS_15M,
) -> dict[str, Any]:
    with np.load(cdir / f"events_{sp}.npz") as z:
        src = np.ascontiguousarray(z["src"], dtype=np.int32)
        dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        t_first = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        count = np.ascontiguousarray(z["count"], dtype=np.int32)
        rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        stage = np.ascontiguousarray(z["stage"], dtype=np.int8)

    pp = build_window_pairs_safe_r10m(src, dst, t_first, rel, num_relations=num_relations, tick_ns=tick_ns)
    n_pairs = int(pp["n_pairs"])
    hc = np.empty((n_pairs, HIST_CONT_TOTAL), dtype=np.float16)
    hp = np.empty((n_pairs, 2), dtype=np.int8)
    he = np.empty((n_pairs, HIST_EMA_TOTAL), dtype=np.float16)

    if n_pairs > 0:
        lib.scan_split_win_pairs(
            st_ptr,
            int(src.size),
            n_pairs,
            int(tick_ns),
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_first.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            stage.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ntpl_32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tpl_w2v_32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pp["pair_tick"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            pp["pair_src"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pp["pair_dst"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            he.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )

    pp["hist_cont"] = hc
    pp["hist_pstage"] = hp
    pp["hist_ema"] = he
    pp["src_tpl"] = np.ascontiguousarray(ntpl_32[pp["pair_src"]], dtype=np.int32)
    pp["dst_tpl"] = np.ascontiguousarray(ntpl_32[pp["pair_dst"]], dtype=np.int32)
    del pp["pair_src"], pp["pair_dst"], pp["pair_tick"]
    del src, dst, t_first, count, rel, stage
    gc.collect()
    return pp


def _infer_s2_from_pairs(
    model: torch.nn.Module,
    tpl_gpu: torch.Tensor,
    log_w_gpu: torch.Tensor,
    device: torch.device,
    sp_d: dict[str, Any],
    eval_batch_size: int = 32768,
) -> np.ndarray:
    n_p = int(sp_d["n_pairs"])
    if n_p == 0:
        return np.empty(int(sp_d["n_events"]), dtype=np.float32)
    p_s2 = np.empty(n_p, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_p, eval_batch_size):
            e = min(s + eval_batch_size, n_p)
            xs = tpl_gpu[torch.from_numpy(sp_d["src_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)]
            xd = tpl_gpu[torch.from_numpy(sp_d["dst_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)]
            yb = torch.from_numpy(sp_d["y_mh"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
            hc = torch.from_numpy(sp_d["hist_cont"][s:e]).to(device, non_blocking=True)
            hp = torch.from_numpy(sp_d["hist_pstage"][s:e]).to(device, non_blocking=True)
            he = torch.from_numpy(sp_d["hist_ema"][s:e]).to(device, non_blocking=True)
            z_tilde = model(xs, xd, hc, hp, he) - log_w_gpu
            pos_surp = F.softplus(-z_tilde)
            y_cnt = yb.sum(dim=-1).clamp_min(1.0)
            p_s2[s:e] = ((pos_surp * yb).sum(dim=-1) / y_cnt).cpu().numpy()
    return np.ascontiguousarray(p_s2[sp_d["ev_to_pair"]], dtype=np.float32)


def _stream_infer_test_s2_chunked(
    lib: ctypes.CDLL,
    st_ptr: ctypes.c_void_p,
    model: torch.nn.Module,
    tpl_gpu: torch.Tensor,
    log_w_gpu: torch.Tensor,
    device: torch.device,
    cdir: Path,
    ntpl_32: np.ndarray,
    tpl_w2v_32: np.ndarray,
    *,
    num_relations: int = NUM_RELS_R10M,
    tick_ns: int = WINDOW_NS_15M,
    target_chunk_events: int = 1_500_000,
    eval_batch_size: int = 32768,
) -> tuple[np.ndarray, int, int, float, float, float]:
    """Stream-scan TEST in whole-15m-window chunks (100% bit-identical to full-split scan, zero disk offload)."""
    with np.load(cdir / "events_test.npz") as z:
        src = np.ascontiguousarray(z["src"], dtype=np.int32)
        dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        t_first = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        count = np.ascontiguousarray(z["count"], dtype=np.int32)
        rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        stage = np.ascontiguousarray(z["stage"], dtype=np.int8)

    n_ev = int(src.size)
    if n_ev == 0:
        return np.empty(0, dtype=np.float32), 0, 0, 0.0, 0.0, 0.0

    # Ensure strictly monotonic t_first across ticks
    ticks = (t_first // tick_ns).astype(np.int64)
    assert bool(np.all(ticks[1:] >= ticks[:-1])), "TEST events not sorted by tick!"
    w_ends = np.r_[np.flatnonzero(ticks[1:] != ticks[:-1]) + 1, n_ev]

    out_s2 = np.empty(n_ev, dtype=np.float32)
    total_pairs = 0
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = perf_counter()
    ev_pos = 0
    wi = 0
    n_w = int(w_ends.size)
    while wi < n_w:
        # Advance across whole windows until chunk >= target_chunk_events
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

        pp = build_window_pairs_safe_r10m(c_src, c_dst, c_tf, c_rel, num_relations=num_relations, tick_ns=tick_ns)
        n_p = int(pp["n_pairs"])
        total_pairs += n_p
        hc = np.empty((n_p, HIST_CONT_TOTAL), dtype=np.float16)
        hp = np.empty((n_p, 2), dtype=np.int8)
        he = np.empty((n_p, HIST_EMA_TOTAL), dtype=np.float16)
        if n_p > 0:
            lib.scan_split_win_pairs(
                st_ptr,
                int(c_src.size),
                n_p,
                int(tick_ns),
                c_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                c_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                c_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ntpl_32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tpl_w2v_32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pp["pair_tick"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                pp["pair_src"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pp["pair_dst"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                he.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
        pp["hist_cont"] = hc
        pp["hist_pstage"] = hp
        pp["hist_ema"] = he
        pp["src_tpl"] = np.ascontiguousarray(ntpl_32[pp["pair_src"]], dtype=np.int32)
        pp["dst_tpl"] = np.ascontiguousarray(ntpl_32[pp["pair_dst"]], dtype=np.int32)
        out_s2[ev_pos:ev_end] = _infer_s2_from_pairs(
            model, tpl_gpu, log_w_gpu, device, pp, eval_batch_size=eval_batch_size
        )
        del pp, hc, hp, he, c_src, c_dst, c_tf, c_cnt, c_rel, c_st
        ev_pos = ev_end
        wi = wj + 1

    if is_cuda:
        torch.cuda.synchronize(device)
    dt_sec = round(perf_counter() - t0, 4)
    pa = round(torch.cuda.max_memory_allocated(device) / float(1024**2), 2) if is_cuda else 0.0
    pr = round(torch.cuda.max_memory_reserved(device) / float(1024**2), 2) if is_cuda else 0.0
    del src, dst, t_first, count, rel, stage
    gc.collect()
    return out_s2, n_ev, total_pairs, dt_sec, pa, pr


def train_and_export_cell(
    ds: str,
    seed: int,
    *,
    w_max: float = 30.0,
    epochs: int = 12,
    batch_size: int = 16384,
    eval_batch_size: int = 32768,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    logit_l2: float = 1e-3,
    allow_cpu: bool = False,
    force: bool = False,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
    sdir = out_dir_override if out_dir_override is not None else (MODELS_ROOT / ds / f"s{seed}")
    sum_path = sdir / "train_summary.json"
    if (
        not force
        and sum_path.exists()
        and (sdir / "best_checkpoint.pt").exists()
        and (sdir / "val_S2_mean.npy").exists()
        and (sdir / "test_S2_mean.npy").exists()
    ):
        log(f"[F2 {ds} S{seed}] Already trained & exported at {sdir}, skipping.")
        return read_json(sum_path)

    check_disk_or_pause(f"pre_train_{ds}_S{seed}")
    if not allow_cpu:
        assert torch.cuda.is_available(), (
            f"CUDA unavailable for F2 training on {ds} S{seed}! "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    _seed_everything(seed)
    sdir.mkdir(parents=True, exist_ok=True)

    cdir = CACHE_ROOT / ds
    cache_mf = read_json(cdir / "cache_manifest.json")
    num_nodes = int(cache_mf["duckdb_interval"]["num_nodes"])
    assert int(cache_mf["duckdb_interval"]["num_relations"]) == NUM_RELS_R10M

    with np.load(cdir / "node_meta.npz") as nm:
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    n_tpl, w2v_dim = int(tpl_w2v.shape[0]), int(tpl_w2v.shape[1])
    static_dim = 3 + w2v_dim
    tpl_feats_np = np.zeros((n_tpl, static_dim), dtype=np.float32)
    tpl_feats_np[np.arange(n_tpl), tpl_types] = 1.0
    tpl_feats_np[:, 3:] = tpl_w2v

    log(
        f"[F2 {ds} S{seed}] START device={device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}) "
        f"| nodes={num_nodes:,} tpls={n_tpl:,} static_dim={static_dim} num_rels={NUM_RELS_R10M}"
    )

    lib = get_win_pair_lib_isolated()
    st_ptr = lib.alloc_states(int(num_nodes))
    assert st_ptr, f"alloc_states({num_nodes}) failed"
    t_hist0 = perf_counter()
    try:
        tr = _scan_split_into_ram(lib, st_ptr, cdir, "train", node_tpl_id, tpl_w2v, num_relations=NUM_RELS_R10M)
        va = _scan_split_into_ram(lib, st_ptr, cdir, "val", node_tpl_id, tpl_w2v, num_relations=NUM_RELS_R10M)
        pair_hist_tr_va_sec = round(perf_counter() - t_hist0, 4)

        n_tr_pairs = int(tr["n_pairs"])
        n_va_pairs = int(va["n_pairs"])
        assert tr["y_mh"].shape == (n_tr_pairs, NUM_RELS_R10M)
        assert va["y_mh"].shape == (n_va_pairs, NUM_RELS_R10M)

        n_r_pair = tr["y_mh"].sum(axis=0).astype(np.int64)
        w_raw, active_mask = compute_eweight_train_only(n_r_pair, n_tr_pairs, w_max=w_max)
        w_eff = np.where(active_mask, w_raw, 1.0).astype(np.float32)
        assert w_eff.shape == (NUM_RELS_R10M,)

        if is_cuda:
            torch.cuda.set_device(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        tpl_gpu = torch.from_numpy(tpl_feats_np).to(device, non_blocking=True)
        w_gpu = torch.from_numpy(w_eff).to(device, non_blocking=True)
        log_w_gpu = torch.log(w_gpu.clamp_min(1e-12))

        model = RelationMLPFrontend(
            static_dim=static_dim,
            num_relations=NUM_RELS_R10M,
            use_history=True,
            use_interval_feats=False,
            state_proj_dim=32,
            hidden1=128,
            hidden2=64,
            dropout=0.15,
            hist_drop=0.35,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        mlp_in_dim = int(model.mlp[0].in_features)
        mlp_out_dim = int(model.mlp[-1].out_features)
        assert mlp_out_dim == NUM_RELS_R10M, f"Unexpected out_dim={mlp_out_dim}"

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

        rng = np.random.default_rng(seed)
        best_val_loss = float("inf")
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None

        t_tr0 = perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_tr_pairs)
            for bs in range(0, n_tr_pairs, batch_size):
                idx = perm[bs : bs + batch_size]
                xs = tpl_gpu[torch.from_numpy(tr["src_tpl"][idx]).to(device, dtype=torch.long, non_blocking=True)]
                xd = tpl_gpu[torch.from_numpy(tr["dst_tpl"][idx]).to(device, dtype=torch.long, non_blocking=True)]
                yb = torch.from_numpy(tr["y_mh"][idx]).to(device, dtype=torch.float32, non_blocking=True)
                hc = torch.from_numpy(tr["hist_cont"][idx]).to(device, non_blocking=True)
                hp = torch.from_numpy(tr["hist_pstage"][idx]).to(device, non_blocking=True)
                he = torch.from_numpy(tr["hist_ema"][idx]).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = model(xs, xd, hc, hp, he)
                bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=w_gpu, reduction="none")
                loss = bce.mean() + float(logit_l2) * (logits ** 2).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"NaN/Inf training loss on {ds} S{seed} epoch {ep}!")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            vsum = 0.0
            with torch.no_grad():
                for s in range(0, n_va_pairs, eval_batch_size):
                    e = min(s + eval_batch_size, n_va_pairs)
                    xs = tpl_gpu[torch.from_numpy(va["src_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    xd = tpl_gpu[torch.from_numpy(va["dst_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    yb = torch.from_numpy(va["y_mh"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
                    hc = torch.from_numpy(va["hist_cont"][s:e]).to(device, non_blocking=True)
                    hp = torch.from_numpy(va["hist_pstage"][s:e]).to(device, non_blocking=True)
                    he = torch.from_numpy(va["hist_ema"][s:e]).to(device, non_blocking=True)
                    logits = model(xs, xd, hc, hp, he)
                    vsum += float(
                        F.binary_cross_entropy_with_logits(logits, yb, pos_weight=w_gpu, reduction="none")
                        .mean(dim=-1)
                        .sum()
                        .item()
                    )
            vloss = vsum / max(n_va_pairs, 1)
            if not np.isfinite(vloss):
                raise RuntimeError(f"NaN/Inf val_loss on {ds} S{seed} epoch {ep}!")
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if is_cuda:
            torch.cuda.synchronize(device)
        train_wall_sec = round(perf_counter() - t_tr0, 3)
        tr_vram_alloc = round(torch.cuda.max_memory_allocated(device) / float(1024**2), 2) if is_cuda else 0.0
        tr_vram_res = round(torch.cuda.max_memory_reserved(device) / float(1024**2), 2) if is_cuda else 0.0

        assert best_state is not None
        check_disk_or_pause(f"save_ckpt_{ds}_S{seed}")
        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": int(best_epoch),
                "w_pos": w_eff.tolist(),
                "active_mask": active_mask.tolist(),
                "num_relations": NUM_RELS_R10M,
                "static_dim": static_dim,
                "mlp_in_dim": mlp_in_dim,
                "mlp_out_dim": mlp_out_dim,
                "num_params": n_params,
            },
            sdir / "best_checkpoint.pt",
        )

        # Free training tensors immediately before inference
        del tr, optimizer, scheduler
        gc.collect()

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()

        # Export VAL S2_mean
        t_vi0 = perf_counter()
        va_s2 = _infer_s2_from_pairs(model, tpl_gpu, log_w_gpu, device, va, eval_batch_size=eval_batch_size)
        if is_cuda:
            torch.cuda.synchronize(device)
        val_inf_sec = round(perf_counter() - t_vi0, 4)
        assert np.all(np.isfinite(va_s2)), f"NaN/Inf in val_S2_mean on {ds} S{seed}!"
        np.save(sdir / "val_S2_mean.npy", va_s2)
        n_va_events = int(va["n_events"])
        del va, va_s2
        gc.collect()

        # Stream-infer TEST S2_mean in whole-window chunks (zero disk offload!)
        te_s2, n_te_events, n_te_pairs, te_inf_sec, inf_vram_alloc, inf_vram_res = _stream_infer_test_s2_chunked(
            lib, st_ptr, model, tpl_gpu, log_w_gpu, device, cdir, node_tpl_id, tpl_w2v,
            num_relations=NUM_RELS_R10M,
            eval_batch_size=eval_batch_size,
        )
        assert np.all(np.isfinite(te_s2)), f"NaN/Inf in test_S2_mean on {ds} S{seed}!"
        check_disk_or_pause(f"save_test_scores_{ds}_S{seed}")
        np.save(sdir / "test_S2_mean.npy", te_s2)

        te_s2_stats = {
            "min": float(te_s2.min()) if te_s2.size else 0.0,
            "median": float(np.median(te_s2)) if te_s2.size else 0.0,
            "p99": float(np.quantile(te_s2, 0.99)) if te_s2.size else 0.0,
            "max": float(te_s2.max()) if te_s2.size else 0.0,
        }
        del te_s2, model, tpl_gpu, w_gpu, log_w_gpu
        if is_cuda:
            torch.cuda.empty_cache()
        gc.collect()
    finally:
        lib.free_states(st_ptr)

    summary = {
        "frontend": "F2_WinMultiHot_BCE_EWeight_R10M",
        "score_stream": "S2_BayesDebias_PosOnly",
        "relation_version": "R10-M",
        "dataset": ds,
        "seed": int(seed),
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "static_dim": int(static_dim),
        "hist_in_dim": 102,
        "mlp_in_dim": int(mlp_in_dim),
        "mlp_out_dim": int(mlp_out_dim),
        "num_relations": int(NUM_RELS_R10M),
        "num_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "w_pos_train_only": [round(float(x), 4) for x in w_eff.tolist()],
        "active_mask_train": [bool(x) for x in active_mask.tolist()],
        "train_rel_pair_counts": [int(x) for x in n_r_pair.tolist()],
        "pair_hist_tr_va_sec": pair_hist_tr_va_sec,
        "train_wall_sec": train_wall_sec,
        "val_infer_sec": val_inf_sec,
        "test_infer_sec": te_inf_sec,
        "n_train_pairs": int(n_tr_pairs),
        "n_val_pairs": int(n_va_pairs),
        "n_val_events": int(n_va_events),
        "n_test_pairs": int(n_te_pairs),
        "n_test_events": int(n_te_events),
        "test_s2_stats": te_s2_stats,
        "train_peak_vram_alloc_mib": tr_vram_alloc,
        "train_peak_vram_res_mib": tr_vram_res,
        "infer_peak_vram_alloc_mib": inf_vram_alloc,
        "infer_peak_vram_res_mib": inf_vram_res,
        "train_peak_rss_mib": peak_rss_mib(),
        "measurement_scope": "single_process_isolated_gpu_subproc",
        "val_scores_sha256": sha256_file(sdir / "val_S2_mean.npy"),
        "test_scores_sha256": sha256_file(sdir / "test_S2_mean.npy"),
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(sum_path, summary)
    log(
        f"[F2 {ds} S{seed}] DONE | ep={best_epoch}/{epochs} val={best_val_loss:.4f} params={n_params} "
        f"| tr={train_wall_sec:.2f}s te_inf={te_inf_sec:.3f}s | VRAM tr={tr_vram_alloc}/{tr_vram_res} "
        f"inf={inf_vram_alloc}/{inf_vram_res} MiB | RSS={summary['train_peak_rss_mib']} MiB"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train one isolated F2_WinMultiHot (R10-M) cell on GPU.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--eval-batch-size", type=int, default=32768)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    train_and_export_cell(
        args.dataset,
        args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        allow_cpu=args.allow_cpu,
        force=args.force,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()
