"""Shared zero-loss streaming, GPU forward, residual shrinkage, POT fitting, and J_act_k8 helpers
for CausaLite P1 `speed_v1`.

Explicitly parameterized by `repo_root` / `p1_data_root` / `out_root` (zero `__file__.parents[4]` hacks).
Preserves 100% frozen model weights, thresholds, float64 aggregation precision, and detection parity.
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
from time import perf_counter
from typing import Any

import numpy as np

TICK_NS = 900 * 1_000_000_000
NUM_RELS = 10
HIST_CONT_TOTAL = 64
HIST_EMA_TOTAL = 128
HALF_N_SHRINK = 1000.0
MIN_REF_N = 50

# Binary IPC tags between PY hist worker and GPY GPU consumer
TAG_SPLIT_START = 1
TAG_CHUNK = 2
TAG_SPLIT_END = 3
TAG_F3_DATA = 4
TAG_ACT_DATA = 5
TAG_WORKER_STATS = 6
TAG_DONE = 7
HDR_FMT = "<IIQQ"  # (tag: u32, aux: u32, n_rows: u64, payload_bytes: u64) = 24 bytes
HDR_SIZE = struct.calcsize(HDR_FMT)


def bootstrap_paths(repo_root: Path) -> None:
    os.chdir(repo_root)
    os.environ["CAUSALITE_DATA"] = str(Path(__file__).resolve().parents[5] / "experiments/v2_netflow_ab/batch1_causalite_full/data_v2")
    s_code = Path(__file__).resolve().parent
    paths = (
        str(s_code),
        str(repo_root / "experiments/paper2_recon/causalite_p1_final/code"),
        str(repo_root),
        str(repo_root / "src"),
        str(repo_root / "experiments/paper2_recon/thesis_trans_23"),
        str(repo_root / "experiments/paper2_recon/thesis_trans_22b"),
        str(repo_root / "experiments/paper2_recon/thesis_trans_22"),
        str(repo_root / "experiments/paper2_recon/thesis_trans_21"),
        str(repo_root / "experiments/paper2_recon/thesis_clear_trans_run"),
        str(repo_root / "experiments/paper2_recon/thesis_inv_v2"),
        str(repo_root / "experiments/paper2_recon/thesis_inv_v3"),
        str(repo_root / "experiments/paper2_recon/stage3c_tc6"),
        str(repo_root / "experiments/stage9g"),
        str(repo_root / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
        str(repo_root / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
    )
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def read_exact(fh: Any, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = fh.readinto(mv[got:])
        if not r:
            raise EOFError(f"Unexpected EOF reading {n} bytes (got {got})")
        got += r
    return bytes(buf)


def read_exact_into(fh: Any, arr: np.ndarray) -> None:
    mv = memoryview(arr).cast("B")
    n = len(mv)
    got = 0
    while got < n:
        r = fh.readinto(mv[got:])
        if not r:
            raise EOFError(f"Unexpected EOF reading {n} bytes into array (got {got})")
        got += r


def write_frame(fh: Any, tag: int, aux: int, n_rows: int, buffers: list[Any]) -> None:
    mvs = [memoryview(b).cast("B") for b in buffers]
    total_b = sum(len(m) for m in mvs)
    fh.write(struct.pack(HDR_FMT, tag, aux, int(n_rows), int(total_b)))
    for m in mvs:
        if len(m) > 0:
            fh.write(m)


# =============================================================================
# 1. Tick-Synced On-Demand F2 Pair Representation Streamer (Tiny Peak RAM!)
# =============================================================================

class TickSyncedF2Streamer:
    """Computes frozen F2 pair reprs (`h, s_src, s_dst, u_rel` in float16) AND exact `S2_mean`
    on-demand across whole-tick chunks so RAM never holds all 26M CADETS_E5 pairs at once!

    Guarantees 100% bit-exact alignment with `agg_to_pair` and `scan_split_win_pairs`.
    """

    def __init__(
        self,
        win_lib: ctypes.CDLL,
        st_ptr: ctypes.c_void_p,
        f2_model: Any,
        tpl_gpu: Any,
        log_w_gpu: Any,
        device: Any,
        agg_ev: dict[str, np.ndarray],
        node_tpl_id: np.ndarray,
        tpl_w2v: np.ndarray,
        *,
        target_chunk_events: int = 1_500_000,
        eval_batch_size: int = 32768,
    ) -> None:
        self.lib = win_lib
        self.st_ptr = st_ptr
        self.f2_model = f2_model
        self.tpl_gpu = tpl_gpu
        self.log_w_gpu = log_w_gpu
        self.device = device
        self.src = np.ascontiguousarray(agg_ev["src"], dtype=np.int32)
        self.dst = np.ascontiguousarray(agg_ev["dst"], dtype=np.int32)
        self.t_first = np.ascontiguousarray(agg_ev["t_first"], dtype=np.int64)
        self.count = np.ascontiguousarray(agg_ev["count"], dtype=np.int32)
        self.rel = np.ascontiguousarray(agg_ev["rel"], dtype=np.int8)
        self.stage = np.ascontiguousarray(agg_ev["stage"], dtype=np.int8)
        self.node_tpl_id = node_tpl_id
        self.tpl_w2v = tpl_w2v
        self.target_chunk_events = int(target_chunk_events)
        self.eval_batch_size = int(eval_batch_size)

        self.n_ev = int(self.src.size)
        self.out_s2 = np.empty(self.n_ev, dtype=np.float32)
        if self.n_ev > 0:
            ticks = (self.t_first // TICK_NS).astype(np.int64)
            self.w_ends = np.r_[np.flatnonzero(ticks[1:] != ticks[:-1]) + 1, self.n_ev]
        else:
            self.w_ends = np.empty(0, dtype=np.int64)
        self.n_w = int(self.w_ends.size)
        self.wi = 0
        self.ev_pos = 0
        self.pair_offset = 0

        # Active sliding window of computed whole-tick pair chunks:
        # list of (p0, p1, tick_min, tick_max, bhsd[n_p,128], bu[n_p,10])
        self.blocks: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
        self.f2_sec = 0.0

        self._h_pre_buf: list[Any] = []
        self._sp_out_buf: list[Any] = []
        self._hk1 = f2_model.mlp[-1].register_forward_pre_hook(lambda m, inp: self._h_pre_buf.append(inp[0].detach()))
        self._hk2 = f2_model.state_proj.register_forward_hook(lambda m, inp, out: self._sp_out_buf.append(out.detach()))

    def close(self) -> None:
        if self._hk1 is not None:
            self._hk1.remove()
            self._hk1 = None
        if self._hk2 is not None:
            self._hk2.remove()
            self._hk2 = None
        self.blocks.clear()

    def _compute_next_block(self) -> bool:
        import torch
        import torch.nn.functional as F

        if self.wi >= self.n_w:
            return False
        t0 = perf_counter()
        wj = self.wi
        while wj + 1 < self.n_w and (int(self.w_ends[wj]) - self.ev_pos) < self.target_chunk_events:
            wj += 1
        ev_end = int(self.w_ends[wj])
        c_src = np.ascontiguousarray(self.src[self.ev_pos:ev_end], dtype=np.int32)
        c_dst = np.ascontiguousarray(self.dst[self.ev_pos:ev_end], dtype=np.int32)
        c_tf = np.ascontiguousarray(self.t_first[self.ev_pos:ev_end], dtype=np.int64)
        c_cnt = np.ascontiguousarray(self.count[self.ev_pos:ev_end], dtype=np.int32)
        c_rel = np.ascontiguousarray(self.rel[self.ev_pos:ev_end], dtype=np.int8)
        c_st = np.ascontiguousarray(self.stage[self.ev_pos:ev_end], dtype=np.int8)

        c_ticks = (c_tf // TICK_NS).astype(np.int64)
        t0_c = int(c_ticks[0])
        trel_c = c_ticks - t0_c
        max_n = max(int(c_src.max()), int(c_dst.max()))
        if max_n < (1 << 24) and int(trel_c.max()) < (1 << 15) and int(trel_c.min()) >= 0:
            keys = (
                (trel_c.astype(np.uint64) << np.uint64(48))
                | (c_src.astype(np.uint64) << np.uint64(24))
                | c_dst.astype(np.uint64)
            )
            ord_c = np.argsort(keys, kind="mergesort")
            sk = keys[ord_c]
            is_new = np.empty(c_src.size, dtype=np.bool_)
            is_new[0] = True
            is_new[1:] = sk[1:] != sk[:-1]
            pidx_s = np.cumsum(is_new, dtype=np.int64) - 1
            n_p = int(pidx_s[-1]) + 1
            uk = sk[is_new]
            p_tick = (uk >> np.uint64(48)).astype(np.int64) + t0_c
            p_src = ((uk >> np.uint64(24)) & np.uint64(0xFFFFFF)).astype(np.int32)
            p_dst = (uk & np.uint64(0xFFFFFF)).astype(np.int32)
        else:
            ord_c = np.lexsort((c_dst, c_src, c_ticks))
            ts_s, ss_s, ds_s = c_ticks[ord_c], c_src[ord_c], c_dst[ord_c]
            is_new = np.empty(c_src.size, dtype=np.bool_)
            is_new[0] = True
            is_new[1:] = (ts_s[1:] != ts_s[:-1]) | (ss_s[1:] != ss_s[:-1]) | (ds_s[1:] != ds_s[:-1])
            pidx_s = np.cumsum(is_new, dtype=np.int64) - 1
            n_p = int(pidx_s[-1]) + 1
            p_tick = ts_s[is_new].astype(np.int64)
            p_src = ss_s[is_new].astype(np.int32)
            p_dst = ds_s[is_new].astype(np.int32)

        e2p_c = np.empty(c_src.size, dtype=np.int32)
        e2p_c[ord_c] = pidx_s.astype(np.int32)

        yb_np = np.zeros((n_p, NUM_RELS), dtype=np.float32)
        yb_np[e2p_c, c_rel] = 1.0

        p_tick = np.ascontiguousarray(p_tick, dtype=np.int64)
        p_src = np.ascontiguousarray(p_src, dtype=np.int32)
        p_dst = np.ascontiguousarray(p_dst, dtype=np.int32)
        hc = np.empty((n_p, HIST_CONT_TOTAL), dtype=np.float16)
        hp = np.empty((n_p, 2), dtype=np.int8)
        he = np.empty((n_p, HIST_EMA_TOTAL), dtype=np.float16)
        self.lib.scan_split_win_pairs(
            self.st_ptr, int(c_src.size), n_p, int(TICK_NS),
            c_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            c_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            c_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.node_tpl_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.tpl_w2v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p_tick.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            p_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            he.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )

        stpl = np.ascontiguousarray(self.node_tpl_id[p_src], dtype=np.int32)
        dtpl = np.ascontiguousarray(self.node_tpl_id[p_dst], dtype=np.int32)
        p_s2 = np.empty(n_p, dtype=np.float32)
        bhsd = np.empty((n_p, 128), dtype=np.float16)
        bu = np.empty((n_p, NUM_RELS), dtype=np.float16)

        with torch.no_grad():
            for s in range(0, n_p, self.eval_batch_size):
                e = min(s + self.eval_batch_size, n_p)
                self._h_pre_buf.clear()
                self._sp_out_buf.clear()
                xs = self.tpl_gpu[torch.from_numpy(stpl[s:e]).to(self.device, dtype=torch.long, non_blocking=True)]
                xd = self.tpl_gpu[torch.from_numpy(dtpl[s:e]).to(self.device, dtype=torch.long, non_blocking=True)]
                hc_t = torch.from_numpy(hc[s:e]).to(self.device, non_blocking=True)
                hp_t = torch.from_numpy(hp[s:e]).to(self.device, non_blocking=True)
                he_t = torch.from_numpy(he[s:e]).to(self.device, non_blocking=True)
                yb_t = torch.from_numpy(yb_np[s:e]).to(self.device, non_blocking=True)
                logits = self.f2_model(xs, xd, hc_t, hp_t, he_t)
                seen_s = hc_t[:, 30:31].float()
                seen_d = hc_t[:, 62:63].float()
                s_s = self._sp_out_buf[0] * seen_s
                s_d = self._sp_out_buf[1] * seen_d
                u_mat = F.softplus(-(logits - self.log_w_gpu))
                y_cnt = yb_t.sum(dim=-1).clamp_min(1.0)
                p_s2[s:e] = ((u_mat * yb_t).sum(dim=-1) / y_cnt).cpu().numpy()
                bhsd[s:e] = torch.cat((self._h_pre_buf[0], s_s, s_d), dim=-1).to(torch.float16).cpu().numpy()
                bu[s:e] = u_mat.to(torch.float16).cpu().numpy()

        self.out_s2[self.ev_pos:ev_end] = p_s2[e2p_c]
        p0, p1 = self.pair_offset, self.pair_offset + n_p
        tick_min = int(p_tick[0])
        tick_max = int(p_tick[-1])
        self.blocks.append((p0, p1, tick_min, tick_max, bhsd, bu))
        self.pair_offset = p1
        self.ev_pos = ev_end
        self.wi = wj + 1
        self.f2_sec += perf_counter() - t0
        return True

    def ensure_range(
        self,
        p_min: int,
        p_max: int,
        *,
        min_tick: int | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Advance F2 until `p_max` is covered, safely evict strictly-finished tick blocks,
        and return `(base_offset, bhsd[n,128], bu[n,10])` covering `[p_min, p_max]`.

        NEVER mutates `self.blocks` into a merged snowball: straddling chunks receive a tiny
        temporary `[p_min, p_max + 1)` slice so steady-state RAM stays bounded at <=2 tick blocks!
        """
        while (not self.blocks or self.blocks[-1][1] <= p_max) and self._compute_next_block():
            pass
        if min_tick is not None:
            while len(self.blocks) > 1 and self.blocks[0][3] < min_tick and self.blocks[0][1] <= p_min:
                self.blocks.pop(0)
        else:
            while len(self.blocks) > 1 and self.blocks[0][1] <= p_min:
                self.blocks.pop(0)
        assert self.blocks and self.blocks[0][0] <= p_min and self.blocks[-1][1] > p_max, (
            f"Pair range [{p_min}, {p_max}] not covered by F2 blocks "
            f"[{self.blocks[0][0] if self.blocks else -1}, {self.blocks[-1][1] if self.blocks else -1})"
        )
        if len(self.blocks) == 1:
            p0, _p1, _tmin, _tmax, bhsd, bu = self.blocks[0]
            return p0, bhsd, bu
        # Rare straddle across 2 tick blocks: return temporary slice covering ONLY [p_min, p_max + 1)!
        hsd_parts = []
        u_parts = []
        for bp0, bp1, _tmin, _tmax, bhsd, bu in self.blocks:
            lo = max(bp0, p_min)
            hi = min(bp1, p_max + 1)
            if lo < hi:
                hsd_parts.append(bhsd[lo - bp0 : hi - bp0])
                u_parts.append(bu[lo - bp0 : hi - bp0])
        if len(hsd_parts) == 1:
            return p_min, np.ascontiguousarray(hsd_parts[0]), np.ascontiguousarray(u_parts[0])
        return p_min, np.concatenate(hsd_parts, axis=0), np.concatenate(u_parts, axis=0)

    def finish_remaining(self) -> np.ndarray:
        """Finish any remaining ticks (if any) and return full `out_s2`."""
        while self._compute_next_block():
            self.blocks.clear()
        self.blocks.clear()
        return self.out_s2


# =============================================================================
# 2. Fast Zero-Drift GPU Trans-4-Head Chunk Evaluator
# =============================================================================

class TransChunkEvaluator:
    """Zero-drift C++ OpenMP + pinned-DMA GPU evaluator for frozen `CausaLiteTransHeads`.

    Eliminates 30+ per-batch NumPy allocations, 23 redundant H2D transfers, and 4/5 blocking
    GPU-to-CPU stalls per batch while preserving exact `batch_size=32768` and FP32 precision.
    """

    def __init__(
        self,
        model: Any,
        device: Any,
        *,
        batch_size: int = 32768,
        num_threads: int = 4,
    ) -> None:
        import torch
        import p1_trans_fast as ptf

        self.model = model
        self.device = device
        self.batch_size = int(batch_size)
        self.num_threads = int(num_threads)
        self.lib = ptf.get_trans_fast_lib()

        # Preallocated reusable pinned host staging buffers (~15 MB total)
        self._t_i32 = torch.empty((self.batch_size, 22), dtype=torch.int32, pin_memory=True)
        self._t_cont = torch.empty((self.batch_size, 32), dtype=torch.float32, pin_memory=True)
        self._t_hsd = torch.empty((self.batch_size, 128), dtype=torch.float16, pin_memory=True)
        self._np_i32 = self._t_i32.numpy()
        self._np_cont = self._t_cont.numpy()
        self._np_hsd_u16 = self._t_hsd.numpy().view(np.uint16)
        self._nan_gpu = torch.tensor(float("nan"), dtype=torch.float32, device=device)

    def eval_chunk(
        self,
        hist_chunk: np.ndarray,
        agg_chunk: np.ndarray,
        pair_local: np.ndarray,
        agg_src: np.ndarray,
        agg_dst: np.ndarray,
        agg_rel: np.ndarray,
        node_types: np.ndarray,
        node_role_v: np.ndarray,
        node_dir_v: np.ndarray,
        node_cat_v: np.ndarray,
        dir_train_vocab: np.ndarray,
        role_train_vocab: np.ndarray,
        pair_hsd: np.ndarray,
        pair_u: np.ndarray | None = None,
        *,
        need_u_fb: bool = False,
    ) -> dict[str, np.ndarray]:
        import torch
        import torch.nn.functional as F

        n_tot = int(agg_chunk.size)
        if n_tot == 0:
            empty = np.empty(0, dtype=np.float32)
            out = {"x1": empty, "x2": empty, "x3": empty, "x4a": empty, "x4b": empty}
            if need_u_fb:
                out["u_fb"] = empty
            return out

        x1 = np.empty(n_tot, dtype=np.float32)
        x2 = np.empty(n_tot, dtype=np.float32)
        x3 = np.empty(n_tot, dtype=np.float32)
        x4a = np.empty(n_tot, dtype=np.float32)
        x4b = np.empty(n_tot, dtype=np.float32)

        hist_c = np.ascontiguousarray(hist_chunk)
        agg_c = np.ascontiguousarray(agg_chunk, dtype=np.int32)
        pl_c = np.ascontiguousarray(pair_local, dtype=np.int32)
        hsd_u16 = np.ascontiguousarray(pair_hsd).view(np.uint16)

        hist_base = hist_c.ctypes.data
        hist_item = int(hist_c.strides[0])
        agg_base = agg_c.ctypes.data
        pl_base = pl_c.ctypes.data

        asrc_p = agg_src.ctypes.data
        adst_p = agg_dst.ctypes.data
        arel_p = agg_rel.ctypes.data
        nt_p = node_types.ctypes.data
        nrv_p = node_role_v.ctypes.data
        ndv_p = node_dir_v.ctypes.data
        ncv_p = node_cat_v.ctypes.data
        dv_p = dir_train_vocab.ctypes.data
        n_dirs_t = int(dir_train_vocab.size)
        rv_p = role_train_vocab.ctypes.data
        n_roles_t = int(role_train_vocab.size)
        hsd_p = hsd_u16.ctypes.data
        out_i32_p = self._np_i32.ctypes.data
        out_cont_p = self._np_cont.ctypes.data
        out_hsd_p = self._np_hsd_u16.ctypes.data

        bs_max = self.batch_size
        dev = self.device
        nan_t = self._nan_gpu

        with torch.no_grad():
            for s in range(0, n_tot, bs_max):
                e = min(s + bs_max, n_tot)
                bs = e - s
                self.lib.fast_assemble_trans_batch(
                    bs,
                    hist_base + s * hist_item,
                    agg_base + s * 4,
                    pl_base + s * 4,
                    asrc_p, adst_p, arel_p,
                    nt_p, nrv_p, ndv_p, ncv_p,
                    dv_p, n_dirs_t, rv_p, n_roles_t,
                    hsd_p,
                    out_i32_p, out_cont_p, out_hsd_p,
                    self.num_threads,
                )
                # Only 3 pinned DMA H2D transfers per batch!
                idx_t = self._t_i32[:bs].to(dev, non_blocking=True).long().t().contiguous()
                cont_t = self._t_cont[:bs].to(dev, non_blocking=True)
                hsd_t = self._t_hsd[:bs].to(dev, non_blocking=True).float()

                inp = {
                    "h_pair": hsd_t[:, :64],
                    "s_src": hsd_t[:, 64:96],
                    "s_dst": hsd_t[:, 96:128],
                    "h1_s_in_rel": idx_t[0],
                    "h1_s_in_pt": idx_t[1],
                    "h1_s_in_dir": idx_t[2],
                    "h1_d_in_rel": idx_t[3],
                    "h1_d_in_pt": idx_t[4],
                    "h1_d_in_dir": idx_t[5],
                    "h1_s_wrole": idx_t[6],
                    "h1_s_wrel": idx_t[7],
                    "h1_s_wdc": idx_t[10],
                    "h1_d_wrole": idx_t[11],
                    "h1_d_wdc": idx_t[12],
                    "h1_cont": cont_t[:, :18],
                    "h23_s_role": idx_t[13],
                    "h23_s_in_rel": idx_t[0],
                    "h23_s_in_pt": idx_t[1],
                    "h23_s_in_dir": idx_t[2],
                    "h23_cont": cont_t[:, 18:24],
                    "h4_o_type": idx_t[14],
                    "h4_o_dir": idx_t[15],
                    "h4_o_cat": idx_t[16],
                    "h4_w_role": idx_t[6],
                    "h4_w_in_rel": idx_t[7],
                    "h4_w_in_pt": idx_t[8],
                    "h4_w_in_dir": idx_t[9],
                    "h4_w_dc": idx_t[10],
                    "h4_cont": cont_t[:, 24:32],
                }
                l1, l2, l3, l4a, l4b = self.model(inp)
                c1 = F.cross_entropy(l1, idx_t[17], reduction="none")
                y2, y3, y4a, y4b = idx_t[18], idx_t[19], idx_t[20], idx_t[21]
                c2 = torch.where(y2 >= 0, F.cross_entropy(l2, y2, ignore_index=-1, reduction="none"), nan_t)
                c3 = torch.where(y3 >= 0, F.cross_entropy(l3, y3, ignore_index=-1, reduction="none"), nan_t)
                c4a = torch.where(y4a >= 0, F.cross_entropy(l4a, y4a, ignore_index=-1, reduction="none"), nan_t)
                c4b = torch.where(y4b >= 0, F.cross_entropy(l4b, y4b, ignore_index=-1, reduction="none"), nan_t)
                # Single D2H copy per batch!
                out5 = torch.stack((c1, c2, c3, c4a, c4b), dim=0).cpu().numpy()
                x1[s:e] = out5[0]
                x2[s:e] = out5[1]
                x3[s:e] = out5[2]
                x4a[s:e] = out5[3]
                x4b[s:e] = out5[4]

        out = {"x1": x1, "x2": x2, "x3": x3, "x4a": x4a, "x4b": x4b}
        if (need_u_fb or (not np.isfinite(x1).all())) and (pair_u is not None):
            out["u_fb"] = pair_u[pl_c, agg_rel[agg_c]].astype(np.float32)
        return out


def eval_trans_chunk_surprises(
    model: Any,
    hist_chunk: np.ndarray,
    agg_chunk: np.ndarray,
    pair_local: np.ndarray,
    agg_src: np.ndarray,
    agg_dst: np.ndarray,
    agg_rel: np.ndarray,
    node_types: np.ndarray,
    node_role_v: np.ndarray,
    node_dir_v: np.ndarray,
    node_cat_v: np.ndarray,
    dir_train_vocab: np.ndarray,
    role_train_vocab: np.ndarray,
    pair_hsd: np.ndarray,
    pair_u: np.ndarray | None,
    device: Any,
    *,
    batch_size: int = 32768,
    need_u_fb: bool = True,
) -> dict[str, np.ndarray]:
    """Convenience wrapper delegating to `TransChunkEvaluator`."""
    ev = TransChunkEvaluator(model, device, batch_size=batch_size)
    return ev.eval_chunk(
        hist_chunk, agg_chunk, pair_local, agg_src, agg_dst, agg_rel,
        node_types, node_role_v, node_dir_v, node_cat_v,
        dir_train_vocab, role_train_vocab, pair_hsd, pair_u, need_u_fb=need_u_fb,
    )


def accumulate_chunk_to_agg(
    ar_c: np.ndarray,
    c_str: np.ndarray,
    c_ctx: np.ndarray,
    c_cm: np.ndarray,
    te_str_sum: np.ndarray,
    te_ctx_sum: np.ndarray,
    te_ctx_cnt: np.ndarray,
    te_m: np.ndarray,
) -> None:
    """Fast local-range `np.bincount` accumulation (bit-identical to `np.add.at` on float64!)."""
    if ar_c.size == 0:
        return
    lo = int(ar_c.min())
    hi = int(ar_c.max())
    span = hi - lo + 1
    rel_ar = ar_c - lo
    te_str_sum[lo : hi + 1] += np.bincount(rel_ar, weights=c_str.astype(np.float64), minlength=span)
    hc_m = c_cm > 0
    if np.any(hc_m):
        ar_hc = rel_ar[hc_m]
        te_ctx_sum[lo : hi + 1] += np.bincount(ar_hc, weights=c_ctx[hc_m].astype(np.float64), minlength=span)
        te_ctx_cnt[lo : hi + 1] += np.bincount(ar_hc, minlength=span)
        np.bitwise_or.at(te_m, ar_c[hc_m], c_cm[hc_m])


# =============================================================================
# 3. Fast Residual Shrinkage A_sh (Deploy TEST-Only from Snapshot Hierarchy)
# =============================================================================

def save_ref_hierarchy_npz(
    path: Path,
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]],
    by_rel: dict[int, tuple[np.ndarray, float]],
    glob_ref: tuple[np.ndarray, float] | None,
) -> None:
    payload: dict[str, Any] = {}
    rm_keys = sorted(by_rm.keys())
    payload["rm_keys"] = np.array(rm_keys, dtype=np.int32) if rm_keys else np.empty((0, 2), dtype=np.int32)
    payload["rm_spans"] = np.array([by_rm[k][1] for k in rm_keys], dtype=np.float64)
    for i, k in enumerate(rm_keys):
        payload[f"rm_{i}"] = np.ascontiguousarray(by_rm[k][0], dtype=np.float64)

    rel_keys = sorted(by_rel.keys())
    payload["rel_keys"] = np.array(rel_keys, dtype=np.int32) if rel_keys else np.empty(0, dtype=np.int32)
    payload["rel_spans"] = np.array([by_rel[k][1] for k in rel_keys], dtype=np.float64)
    for i, k in enumerate(rel_keys):
        payload[f"rel_{i}"] = np.ascontiguousarray(by_rel[k][0], dtype=np.float64)

    if glob_ref is not None:
        payload["has_glob"] = np.array([1], dtype=np.int8)
        payload["glob_span"] = np.array([glob_ref[1]], dtype=np.float64)
        payload["glob_c"] = np.ascontiguousarray(glob_ref[0], dtype=np.float64)
    else:
        payload["has_glob"] = np.array([0], dtype=np.int8)
    np.savez(path, **payload)


def load_ref_hierarchy_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        rm_keys = z["rm_keys"]
        rm_spans = z["rm_spans"]
        by_rm: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        for i in range(int(rm_keys.shape[0])):
            by_rm[(int(rm_keys[i, 0]), int(rm_keys[i, 1]))] = (z[f"rm_{i}"], float(rm_spans[i]))
        rel_keys = z["rel_keys"]
        rel_spans = z["rel_spans"]
        by_rel: dict[int, tuple[np.ndarray, float]] = {}
        for i in range(int(rel_keys.size)):
            by_rel[int(rel_keys[i])] = (z[f"rel_{i}"], float(rel_spans[i]))
        glob_ref = (z["glob_c"], float(z["glob_span"][0])) if int(z["has_glob"][0]) == 1 else None
    return by_rm, by_rel, glob_ref


def compute_test_residual_sh_from_ref(
    te_s0: np.ndarray,
    te_c: np.ndarray,
    te_rel: np.ndarray,
    te_m: np.ndarray,
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]],
    by_rel: dict[int, tuple[np.ndarray, float]],
    glob_ref: tuple[np.ndarray, float] | None,
    *,
    half_n: float = HALF_N_SHRINK,
) -> np.ndarray:
    """Compute exact `te_res["sh"]` (`float32`) on TEST directly from Post-VAL reference hierarchy."""
    n_q = int(te_s0.size)
    if n_q == 0 or glob_ref is None:
        return np.ascontiguousarray(te_s0, dtype=np.float32)
    ok = te_m > 0
    if not np.any(ok):
        return np.ascontiguousarray(te_s0, dtype=np.float32)

    out = te_s0.astype(np.float64, copy=True)
    ok_idx = np.flatnonzero(ok)
    rk = (te_rel[ok_idx].astype(np.int32) << 4) | te_m[ok_idx].astype(np.int32)
    for kv in np.unique(rk).tolist():
        rv, mv = kv >> 4, kv & 0xF
        ref = by_rm.get((rv, mv)) or by_rel.get(rv) or glob_ref
        if ref is None:
            continue
        ref_c, span = ref
        n_ref = int(ref_c.size)
        if span <= 0.0 or n_ref == 0:
            continue
        sub = ok_idx[rk == kv]
        k = np.searchsorted(ref_c, te_c[sub].astype(np.float64), side="left").astype(np.float64)
        u_b = k / float(n_ref)
        r_b = np.clip((u_b - 0.98) / 0.02, 0.0, 1.0)
        d_sh = (float(n_ref) / (float(n_ref) + float(half_n))) * (span * r_b)
        out[sub] += 0.5 * d_sh
    return out.astype(np.float32)


# =============================================================================
# 4. Fast Exact POT Calibrator Serialization & Fast VAL `_fit_pot_params`
# =============================================================================

def save_pot_calibrators_npz(path: Path, cals: dict[str, Any]) -> None:
    payload: dict[str, Any] = {}
    for k, cal in cals.items():
        payload[f"{k}_sorted_dev"] = np.ascontiguousarray(cal.sorted_dev_, dtype=np.float64)
        payload[f"{k}_scalars"] = np.array([
            float(cal.n_dev_), float(cal.max_dev_), float(cal.q_max_dev_),
            float(cal.u_anchor_), float(cal.n_tail_), float(cal.p_tail_u_),
            float(cal.q_u_), float(cal.sigma_tail_), float(cal.p0), float(cal.min_tail), float(cal.eps),
        ], dtype=np.float64)
    np.savez(path, **payload)


def load_pot_calibrators_npz(path: Path, tf_mod: Any, keys: tuple[str, ...] = ("c", "sh", "t")) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in keys:
            sc = z[f"{k}_scalars"]
            cal = tf_mod.QuantilePOTCalibrator(p0=float(sc[8]), min_tail=int(round(sc[9])), eps=float(sc[10]))
            cal.sorted_dev_ = np.ascontiguousarray(z[f"{k}_sorted_dev"], dtype=np.float64)
            cal.n_dev_ = int(round(sc[0]))
            cal.max_dev_ = float(sc[1])
            cal.q_max_dev_ = float(sc[2])
            cal.u_anchor_ = float(sc[3])
            cal.n_tail_ = int(round(sc[4]))
            cal.p_tail_u_ = float(sc[5])
            cal.q_u_ = float(sc[6])
            cal.sigma_tail_ = float(sc[7])
            out[k] = cal
    return out


def fit_pot_params_fast(
    cal: Any,
    x_va: np.ndarray,
    g_val: Any,
    val_hours: float,
    node_gamma_use: np.ndarray,
    tf_mod: Any,
    *,
    num_threads: int = 4,
) -> dict[str, Any]:
    """Exact bit-identical accelerated mirror of `ch3_trans_backend._fit_pot_params` using C++ `fast_find_weak_pairs`."""
    import p1_backend_fast as pbf

    raw_sigma = float(cal.sigma_tail_)
    q = cal.transform(x_va)
    tw, k_weak = cal.hourly_threshold_on_q(q, val_hours, tf_mod.R_WEAK_PRIMARY)
    w = np.flatnonzero((q >= tw) & (np.maximum(node_gamma_use[g_val.src], node_gamma_use[g_val.dst]) * q >= tw))
    kp = max(1, int(round(tf_mod.R_PAIR_DEV * val_hours)))
    _e1, _e2, _hops, p_sc = pbf.fast_find_weak_pairs(g_val, w, q)
    tp = float(p_sc[kp - 1]) if p_sc.size >= kp else 0.0
    return {
        "raw_sigma": raw_sigma,
        "effective_sigma": float(cal.sigma_tail_),
        "weak": float(tw),
        "k_weak": int(k_weak),
        "strong": float(cal.q_max_dev_),
        "pair": float(tp),
        "hours": float(val_hours),
    }


# =============================================================================
# 5. Fast Exact VAL `val_f1_p90` & Fast Low-RAM TEST `J_act_k8` Confirmation
# =============================================================================

def compute_val_f1_p90_fast(
    val_ev: dict[str, np.ndarray],
    x_val: np.ndarray,
    node_types: np.ndarray,
) -> float:
    """Optimization 3: Direct per-subject max `x_val` across incident VAL edges (ZERO val f2/f3, ZERO sorting!).
    Mathematically & bit-for-bit identical to original `_run_j_act_k8_from_agg` `val_f1_p90`."""
    src = val_ev["src"]
    dst = val_ev["dst"]
    if src.size == 0:
        return 0.0
    n_nodes = int(node_types.size)
    ms = (node_types[src] == 0)
    md = (node_types[dst] == 0)
    if not (np.any(ms) or np.any(md)):
        return 0.0
    x64 = x_val.astype(np.float64, copy=False)
    subj_max = np.full(n_nodes, -np.inf, dtype=np.float64)
    if np.any(ms):
        np.maximum.at(subj_max, src[ms], x64[ms])
    if np.any(md):
        np.maximum.at(subj_max, dst[md], x64[md])
    active_vals = subj_max[np.isfinite(subj_max)]
    if active_vals.size == 0:
        return 0.0
    return float(np.quantile(active_vals, 0.90))


def run_j_act_k8_fast(
    test_ev: dict[str, np.ndarray],
    te_str_agg: np.ndarray,
    q_test: np.ndarray,
    gamma: np.ndarray,
    node_types: np.ndarray,
    un: np.ndarray,
    tw_deploy: float,
    val_f1_p90: float,
    f3_centers: np.ndarray,
    f3_wins: np.ndarray,
    f3_vals: np.ndarray,
    act_nids: np.ndarray,
    act_wins: np.ndarray,
    c_emit_by_nid: dict[int, int],
    t_emit_by_nid: dict[int, int],
    *,
    k_h: int = 8,
) -> dict[int, int]:
    """Optimization 3: Exact zero-drift, low-RAM `J_act_k8` confirmation.
      - Reuses `q_test` from `run_books` (zero duplicate POT transform!).
      - Computes per-(subject, win) `(min_tf, max_x, any_weak)` directly without pair-dedup sort.
      - Uses monotonic boolean `has_weak` instead of sliding-window `f2` list.
      - Consumes compact C++ streaming `f3` and `active_sw` arrays directly (zero 150M raw arrays!).
      - Preserves exact Top-8 ranking & tie-break `(-run_f3, -run_f1, run_ft, uuid)` and exact occupied-slot semantics.
    """
    import paper2.backend_v2 as tf

    if not t_emit_by_nid:
        return {}
    src = test_ev["src"]
    dst = test_ev["dst"]
    tf_a = test_ev["t_first"]
    if src.size == 0:
        return {}

    ms = (node_types[src] == 0)
    md = (node_types[dst] == 0)
    if not (np.any(ms) or np.any(md)):
        return {}

    # Compute x_test ONLY on edges touching a subject (cuts RAM & work!)
    keep = ms | md
    src_k = src[keep]
    dst_k = dst[keep]
    tf_k = tf_a[keep]
    w_k = (tf_k // int(TICK_NS)).astype(np.int64)
    x_k = tf.familiarity_edge_score(te_str_agg[keep], src_k, dst_k, gamma).astype(np.float64)
    wk_k = (q_test[keep] >= float(tw_deploy)).astype(np.int8)

    ms_k = (node_types[src_k] == 0)
    md_k = (node_types[dst_k] == 0)
    sub_all = np.concatenate((src_k[ms_k], dst_k[md_k])).astype(np.int32, copy=False)
    w_all = np.concatenate((w_k[ms_k], w_k[md_k])).astype(np.int64, copy=False)
    tf_all = np.concatenate((tf_k[ms_k], tf_k[md_k])).astype(np.int64, copy=False)
    x_all = np.concatenate((x_k[ms_k], x_k[md_k])).astype(np.float64, copy=False)
    wk_all = np.concatenate((wk_k[ms_k], wk_k[md_k])).astype(np.int8, copy=False)
    del keep, src_k, dst_k, tf_k, w_k, x_k, wk_k, ms_k, md_k, ms, md

    # Group by (win, subj) directly so output is ALREADY sorted by `win` ASC!
    w_min = int(w_all.min())
    w_rel = w_all - w_min
    max_s = int(sub_all.max())
    if max_s < (1 << 32) and int(w_rel.max()) < (1 << 30):
        keys = (w_rel.astype(np.uint64) << np.uint64(32)) | sub_all.astype(np.uint64)
        ord_ws = np.argsort(keys, kind="quicksort")
        ks = keys[ord_ws]
        chg = np.empty(ks.size, dtype=bool)
        chg[0] = True
        chg[1:] = ks[1:] != ks[:-1]
        starts = np.flatnonzero(chg)
        del keys, ks, chg
    else:
        ord_ws = np.lexsort((sub_all, w_all))
        ws_t = w_all[ord_ws]
        ss_t = sub_all[ord_ws]
        chg = np.empty(ws_t.size, dtype=bool)
        chg[0] = True
        chg[1:] = (ws_t[1:] != ws_t[:-1]) | (ss_t[1:] != ss_t[:-1])
        starts = np.flatnonzero(chg)
        del ws_t, ss_t, chg

    t_win = w_all[ord_ws][starts]
    t_sub = sub_all[ord_ws][starts]
    t_ft = np.minimum.reduceat(tf_all[ord_ws], starts)
    t_f1 = np.maximum.reduceat(x_all[ord_ws], starts)
    t_wk = np.maximum.reduceat(wk_all[ord_ws], starts)
    del sub_all, w_all, tf_all, x_all, wk_all, ord_ws, starts

    m = int(t_sub.size)
    if m == 0:
        return {}

    # Build lightweight f3 lookup dict (only >0 entries, ~10k-300k items!)
    f3_map = {(int(c), int(w)): float(v) for c, w, v in zip(f3_centers.tolist(), f3_wins.tolist(), f3_vals.tolist())}

    # Filter active_sw ONLY to candidate subjects in `t_emit_by_nid`!! (Tiny set, < 500 entries!)
    t_emit_set = set(t_emit_by_nid.keys())
    if act_nids.size > 0 and t_emit_set:
        t_arr = np.array(sorted(t_emit_set), dtype=np.int32)
        keep_act = np.isin(act_nids, t_arr)
        active_sw = set(zip(act_nids[keep_act].tolist(), act_wins[keep_act].tolist()))
    else:
        active_sw = set()

    # Window slices on already win-sorted arrays
    chg_w = np.empty(m, dtype=bool)
    chg_w[0] = True
    chg_w[1:] = t_win[1:] != t_win[:-1]
    w_starts = np.flatnonzero(chg_w)
    w_ends = np.empty_like(w_starts)
    w_ends[:-1] = w_starts[1:]
    w_ends[-1] = m
    wf_by_win = {int(t_win[a]): (int(a), int(b)) for a, b in zip(w_starts.tolist(), w_ends.tolist())}

    t_win_set = {(et // int(TICK_NS)) - 1 for et in t_emit_by_nid.values()}
    all_wins = sorted(set(wf_by_win.keys()) | t_win_set)
    min_t_emit = min(t_emit_by_nid.values())

    run_f1: dict[int, float] = {}
    run_f3: dict[int, float] = {}
    run_ft: dict[int, int] = {}
    gated: set[int] = set()
    first_hit: dict[int, int] = {}
    j_act_out: dict[int, int] = {}
    f3_get = f3_map.get
    # Cache normalized ASCII uuid strings lazily for sort tie-breaks
    uuid_cache: dict[int, str] = {}

    def _u(nid: int) -> str:
        s = uuid_cache.get(nid)
        if s is None:
            raw_b = un[nid]
            s = (raw_b.decode("ascii") if isinstance(raw_b, (bytes, bytearray)) else str(raw_b)).strip().upper()
            uuid_cache[nid] = s
        return s

    sub_l = t_sub.tolist()
    f1_l = t_f1.tolist()
    wk_l = t_wk.tolist()
    ft_l = t_ft.tolist()

    for w in all_wins:
        win_end = (w + 1) * int(TICK_NS)
        bounds = wf_by_win.get(w)
        if bounds is not None:
            a, b = bounds
            for i in range(a, b):
                nid = sub_l[i]
                v1 = f1_l[i]
                vt = ft_l[i]
                v3 = f3_get((nid, w), 0.0)
                if nid not in run_f1:
                    run_f1[nid] = v1
                    run_f3[nid] = v3
                    run_ft[nid] = vt
                else:
                    if v1 > run_f1[nid]:
                        run_f1[nid] = v1
                    if v3 > run_f3[nid]:
                        run_f3[nid] = v3
                    if vt < run_ft[nid]:
                        run_ft[nid] = vt
                # Monotonic boolean weak-window gate (exact equivalence to run_f2 >= 1.0!)
                if wk_l[i] or run_f1[nid] >= val_f1_p90:
                    gated.add(nid)

        if win_end < min_t_emit or not gated:
            continue
        cand_t = [
            nid for nid, et in t_emit_by_nid.items()
            if et <= win_end and nid in gated and nid not in j_act_out and c_emit_by_nid.get(nid, 1 << 62) > win_end
        ]
        if not cand_t:
            continue
        c_now = {nid for nid, et in c_emit_by_nid.items() if et <= win_end}
        elig = [nid for nid in gated if nid not in c_now]
        if len(elig) > k_h:
            elig.sort(key=lambda n: (-run_f3[n], -run_f1[n], run_ft[n], _u(n)))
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
