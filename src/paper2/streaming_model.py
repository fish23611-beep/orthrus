"""Stage 3 (Innovation 1): Weight-independent stationary causal streaming history + lightweight 2-layer MLP.

Components:
1. `precompute_streaming_history_mmap`:
   - Strictly causal single-pass scan across chronological `train -> val -> test` interval edges.
   - Flushes node state updates at 15-minute window boundaries (`tick_sec=900`, strictly reading pre-window
     history before flushing) to eliminate intra-bucket `OPEN->READ / CONNECT->SENDTO / CLONE->EXECUTE`
     micro-syscall ordering shortcuts while preserving multi-window behavioral and neighborhood context.
   - Maintains strictly STATIONARY per-UUID instance state (zero drifting cumulative age/totals):
     * 3-timescale exponential decayed stage counts (`60s, 900s, 86400s` x `in/out` x 5 M1b stages = 30 dims)
     * `is_seen` (1 dim) + clamped normalized recency `log1p(min(dt_sec, 86400)) / log1p(86400)` (1 dim)
     * last substantive non-`OPEN` behavioral stage (`int8` in `0..5` -> 6-dim one-hot in model)
     * weight-independent exponentially decayed peer W2V EMA (`tau=3600s`, 64 dims per endpoint),
       delivering O(1) dynamic 1-hop neighborhood semantic context without any GNN message passing.
   - Accelerated via an auto-compiled C shared kernel (`gcc -O3`, cached in `experiments/p1/tmp/duckdb_tmp/`)
     with pure-Python reference self-verification on 500 prefix events (checking cont, pstage, and ema!).
   - Persists `hist_cont_{split}.f16.mmap`, `hist_pstage_{split}.i8.mmap`, `hist_ema_{split}.f16.mmap`.

2. `RelationMLPFrontend`:
   - `mode="static_mlp"` (VELOX-style baseline: direct static W2V + node_type + pairwise interactions)
   - `mode="streaming_mlp"` (Innovation 1: exact same static interactions + shared 32-dim stationary
     history projection + cross-endpoint peer-EMA cosine alignment + modality `hist_drop`)
   - Lightweight 2-layer MLP (`128 -> 64 -> num_relations`) with mild logit L2 regularization.
   - Fast GPU scalar-only validation loop; single final pass exports `val_loss_type.npy` & `test_loss_type.npy`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from paper2.schema import (
    DUCKDB_TEMP_DIR,
    PAPER2_CACHE_ROOT,
)

NUM_NODE_TYPES = 3
HIST_CONT_PER_NODE = 32   # 30 decayed (3 scales x 2 dirs x 5 stages) + seen + clamped dt_norm
HIST_CONT_TOTAL = HIST_CONT_PER_NODE * 2  # 64 (src + dst)
HIST_EMA_PER_NODE = 64    # decayed peer W2V EMA (64-dim)
HIST_EMA_TOTAL = HIST_EMA_PER_NODE * 2    # 128 (src + dst)
NUM_STAGES_INCLUDING_NONE = 6  # 0..5
DEFAULT_TICK_SEC = 900    # 15-minute window causal tick flush
HIST_VERSION = "paper2_streaming_hist_v2"

_C_KERNEL_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

typedef struct {
    float decayed[30];     // [scale(0..2)][dir(0=in,1=out)][stage(0..4)]
    float peer_ema[64];    // exponentially decayed sum of peer static W2V vectors
    float peer_wsum;       // exponentially decayed weight sum
    int64_t last_t;
    int8_t prev_stage;     // last non-OPEN behavioral stage 0..5
    int8_t seen;
} NodeStateV2;

static const double LOG1P_DAY = 11.366754533489012; // log1p(86400.0)

static inline void read_node_state(
    const NodeStateV2 *st,
    int64_t t_cur,
    uint16_t *out_cont,
    int8_t *out_pstage,
    uint16_t *out_ema
) {
    if (!st->seen) {
        for (int k = 0; k < 32; ++k) out_cont[k] = 0;
        *out_pstage = 0;
        for (int k = 0; k < 64; ++k) out_ema[k] = 0;
        return;
    }
    double dt_sec = (double)(t_cur - st->last_t) * 1e-9;
    if (dt_sec < 0.0) dt_sec = 0.0;

    float d0 = (dt_sec > 2000.0) ? 0.0f : expf((float)(-dt_sec / 60.0));
    float d1 = (dt_sec > 30000.0) ? 0.0f : expf((float)(-dt_sec / 900.0));
    float d2 = (dt_sec > 2500000.0) ? 0.0f : expf((float)(-dt_sec / 86400.0));
    float decays[3] = {d0, d1, d2};

    for (int s = 0; s < 3; ++s) {
        float fac = decays[s];
        int base = s * 10;
        for (int c = 0; c < 10; ++c) {
            out_cont[base + c] = f32_to_f16(log1pf(st->decayed[base + c] * fac));
        }
    }
    double dt_clamped = (dt_sec > 86400.0) ? 86400.0 : dt_sec;
    out_cont[30] = f32_to_f16(1.0f);
    out_cont[31] = f32_to_f16((float)(log1p(dt_clamped) / LOG1P_DAY));
    *out_pstage = st->prev_stage;

    if (st->peer_wsum > 1e-6f) {
        float inv = 1.0f / st->peer_wsum;
        for (int k = 0; k < 64; ++k) {
            out_ema[k] = f32_to_f16(st->peer_ema[k] * inv);
        }
    } else {
        for (int k = 0; k < 64; ++k) out_ema[k] = 0;
    }
}

static inline void update_node_state(
    NodeStateV2 *st,
    int64_t t_cur,
    int dir_is_out,
    int stage_1to5,
    int rel_id,
    int32_t raw_cnt,
    const float *peer_w2v
) {
    if (!st->seen) {
        st->seen = 1;
        st->last_t = t_cur;
    } else {
        double dt_sec = (double)(t_cur - st->last_t) * 1e-9;
        if (dt_sec > 0.0) {
            float d0 = (dt_sec > 2000.0) ? 0.0f : expf((float)(-dt_sec / 60.0));
            float d1 = (dt_sec > 30000.0) ? 0.0f : expf((float)(-dt_sec / 900.0));
            float d2 = (dt_sec > 2500000.0) ? 0.0f : expf((float)(-dt_sec / 86400.0));
            float dp = (dt_sec > 250000.0) ? 0.0f : expf((float)(-dt_sec / 3600.0));
            for (int c = 0; c < 10; ++c) st->decayed[c] *= d0;
            for (int c = 10; c < 20; ++c) st->decayed[c] *= d1;
            for (int c = 20; c < 30; ++c) st->decayed[c] *= d2;
            st->peer_wsum *= dp;
            for (int k = 0; k < 64; ++k) st->peer_ema[k] *= dp;
            st->last_t = t_cur;
        }
    }
    float w = log1pf((float)raw_cnt);
    if (stage_1to5 >= 1 && stage_1to5 <= 5) {
        int ch = (dir_is_out ? 5 : 0) + (stage_1to5 - 1);
        st->decayed[0 + ch] += w;
        st->decayed[10 + ch] += w;
        st->decayed[20 + ch] += w;
    }
    st->peer_wsum += w;
    for (int k = 0; k < 64; ++k) st->peer_ema[k] += w * peer_w2v[k];
    // EVENT_OPEN is rel_id == 2: preserve last substantive behavioral stage
    if (rel_id != 2 && stage_1to5 >= 1 && stage_1to5 <= 5) {
        st->prev_stage = (int8_t)stage_1to5;
    }
}

void *alloc_node_states_v2(int64_t num_nodes) {
    return calloc((size_t)num_nodes, sizeof(NodeStateV2));
}

void free_node_states_v2(void *ptr) {
    free(ptr);
}

void scan_split_causal_v2(
    void *states_ptr,
    int64_t num_events,
    int64_t tick_ns,
    const int32_t *src,
    const int32_t *dst,
    const int64_t *t_first,
    const int32_t *count,
    const int8_t *rel,
    const int8_t *stage,
    const int32_t *node_tpl_id,
    const float *tpl_w2v_64,
    uint16_t *out_cont_f16,
    int8_t *out_pstage_i8,
    uint16_t *out_ema_f16
) {
    NodeStateV2 *states = (NodeStateV2 *)states_ptr;
    int64_t i = 0;
    while (i < num_events) {
        int64_t j = i + 1;
        if (tick_ns > 0) {
            int64_t cur_tick = t_first[i] / tick_ns;
            while (j < num_events && (t_first[j] / tick_ns) == cur_tick) {
                ++j;
            }
        }
        // 1. Strictly causal READ of pre-tick state for all events in [i, j)
        for (int64_t p = i; p < j; ++p) {
            int32_t u = src[p];
            int32_t v = dst[p];
            int64_t tc = t_first[p];
            uint16_t *rc = out_cont_f16 + p * 64;
            int8_t *rp = out_pstage_i8 + p * 2;
            uint16_t *re = out_ema_f16 + p * 128;
            read_node_state(&states[u], tc, rc, &rp[0], re);
            read_node_state(&states[v], tc, rc + 32, &rp[1], re + 64);
        }
        // 2. Flush updates strictly AFTER reading tick [i, j)
        for (int64_t p = i; p < j; ++p) {
            int32_t u = src[p];
            int32_t v = dst[p];
            int64_t tc = t_first[p];
            const float *wu = tpl_w2v_64 + (int64_t)node_tpl_id[u] * 64;
            const float *wv = tpl_w2v_64 + (int64_t)node_tpl_id[v] * 64;
            update_node_state(&states[u], tc, 1, (int)stage[p], (int)rel[p], count[p], wv);
            update_node_state(&states[v], tc, 0, (int)stage[p], (int)rel[p], count[p], wu);
        }
        i = j;
    }
}
"""


def _load_c_kernel() -> ctypes.CDLL:
    os.makedirs(DUCKDB_TEMP_DIR, exist_ok=True)
    c_path = Path(DUCKDB_TEMP_DIR) / "paper2_streaming_hist_v2.c"
    so_path = Path(DUCKDB_TEMP_DIR) / "paper2_streaming_hist_v2.so"
    if not so_path.exists() or not c_path.exists() or c_path.read_text(encoding="utf-8") != _C_KERNEL_SOURCE:
        c_path.write_text(_C_KERNEL_SOURCE, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.alloc_node_states_v2.argtypes = [ctypes.c_int64]
    lib.alloc_node_states_v2.restype = ctypes.c_void_p
    lib.free_node_states_v2.argtypes = [ctypes.c_void_p]
    lib.free_node_states_v2.restype = None
    lib.scan_split_causal_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.scan_split_causal_v2.restype = None
    return lib


def _verify_c_kernel_against_python(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    count: np.ndarray,
    rel: np.ndarray,
    stage: np.ndarray,
    node_tpl_id: np.ndarray,
    tpl_w2v: np.ndarray,
    c_cont: np.ndarray,
    c_pstage: np.ndarray,
    c_ema: np.ndarray,
    *,
    tick_ns: int,
    check_prefix: int = 500,
) -> float:
    """Verify exact causal consistency between C kernel and pure-Python reference across multiple ticks."""
    n_tot = int(src.size)
    # Include at least check_prefix events (plus a sample across tick boundaries)
    k = min(int(check_prefix), n_tot)
    # Also ensure we cross at least 2 ticks if available within first 20k events
    if tick_ns > 0 and k < n_tot:
        t0_tick = int(t_first[0]) // tick_ns
        idx_next = np.flatnonzero((t_first[: min(n_tot, 25000)] // tick_ns) > t0_tick)
        if idx_next.size > 0:
            k = min(n_tot, int(idx_next[0]) + 150)

    log1p_day = math.log1p(86400.0)
    states: dict[int, dict[str, Any]] = {}
    max_err = 0.0
    i = 0
    while i < k:
        j = i + 1
        if tick_ns > 0:
            ct = int(t_first[i]) // tick_ns
            while j < k and (int(t_first[j]) // tick_ns) == ct:
                j += 1
        # Read phase
        for p in range(i, j):
            u, v = int(src[p]), int(dst[p])
            tc = int(t_first[p])
            for slot, nid in ((0, u), (1, v)):
                st = states.get(nid)
                exp_c = np.zeros(HIST_CONT_PER_NODE, dtype=np.float32)
                exp_e = np.zeros(HIST_EMA_PER_NODE, dtype=np.float32)
                exp_ps = 0
                if st is not None:
                    dt = max(0.0, (tc - st["last_t"]) * 1e-9)
                    dec = [math.exp(-dt / 60.0), math.exp(-dt / 900.0), math.exp(-dt / 86400.0)]
                    for si, fd in enumerate(dec):
                        exp_c[si * 10 : (si + 1) * 10] = np.log1p(st["decayed"][si] * fd)
                    exp_c[30] = 1.0
                    exp_c[31] = math.log1p(min(dt, 86400.0)) / log1p_day
                    exp_ps = st["prev_stage"]
                    if st["wsum"] > 1e-6:
                        exp_e = (st["ema"] / st["wsum"]).astype(np.float32)
                got_c = c_cont[p, slot * 32 : (slot + 1) * 32].astype(np.float32)
                got_e = c_ema[p, slot * 64 : (slot + 1) * 64].astype(np.float32)
                max_err = max(max_err, float(np.max(np.abs(got_c - exp_c))), float(np.max(np.abs(got_e - exp_e))))
                assert int(c_pstage[p, slot]) == exp_ps, (
                    f"prev_stage mismatch at p={p} slot={slot}: got {c_pstage[p, slot]} != {exp_ps}"
                )
        # Update phase
        for p in range(i, j):
            u, v = int(src[p]), int(dst[p])
            tc = int(t_first[p])
            w = math.log1p(float(count[p]))
            stg = int(stage[p])
            r = int(rel[p])
            wu = tpl_w2v[int(node_tpl_id[u])]
            wv = tpl_w2v[int(node_tpl_id[v])]
            for is_out, nid, pw in ((True, u, wv), (False, v, wu)):
                st = states.get(nid)
                if st is None:
                    st = {
                        "decayed": [np.zeros(10, dtype=np.float64) for _ in range(3)],
                        "ema": np.zeros(64, dtype=np.float64),
                        "wsum": 0.0,
                        "last_t": tc,
                        "prev_stage": 0,
                    }
                    states[nid] = st
                else:
                    dt = (tc - st["last_t"]) * 1e-9
                    if dt > 0.0:
                        st["decayed"][0] *= math.exp(-dt / 60.0)
                        st["decayed"][1] *= math.exp(-dt / 900.0)
                        st["decayed"][2] *= math.exp(-dt / 86400.0)
                        dp = math.exp(-dt / 3600.0)
                        st["wsum"] *= dp
                        st["ema"] *= dp
                        st["last_t"] = tc
                if 1 <= stg <= 5:
                    ch = (5 if is_out else 0) + (stg - 1)
                    for si in range(3):
                        st["decayed"][si][ch] += w
                st["wsum"] += w
                st["ema"] += w * pw
                if r != 2 and 1 <= stg <= 5:
                    st["prev_stage"] = stg
        i = j
    assert max_err < 0.02, f"C kernel v2 verification max_err={max_err} too large!"
    return max_err


def _peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _build_template_feature_table(cdir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compress [N, 67] node_features -> [T, 67] unique template feature table + int32[N] lookup.

    Reduces GPU static VRAM by 3x-95x with 100% bit-exact identical static features.
    """
    with np.load(cdir / "node_meta.npz") as nm:
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
    node_feats = np.load(cdir / "node_features.npy", mmap_mode="r")
    num_tpls = int(node_tpl_id.max()) + 1
    first_idx = np.zeros(num_tpls, dtype=np.int64)
    first_idx[node_tpl_id] = np.arange(node_tpl_id.size, dtype=np.int64)
    tpl_feats = np.ascontiguousarray(node_feats[first_idx], dtype=np.float32)
    return tpl_feats, node_tpl_id


def precompute_streaming_history_mmap(
    dataset_name: str,
    *,
    tick_sec: int = DEFAULT_TICK_SEC,
    cache_root: str | Path = PAPER2_CACHE_ROOT,
    force: bool = False,
) -> dict[str, Any]:
    """Single-pass strictly causal precomputation of stationary streaming history + peer W2V EMA -> mmap."""
    ds = dataset_name.lower()
    cdir = Path(cache_root) / ds
    hdir = cdir / "streaming_history"
    mf_path = hdir / "streaming_history_manifest.json"

    if not force and mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if mf.get("version") == HIST_VERSION and int(mf.get("tick_sec", -1)) == int(tick_sec):
            return mf

    t0 = perf_counter()
    hdir.mkdir(parents=True, exist_ok=True)
    cache_mf = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
    num_nodes = int(cache_mf["num_nodes"])
    tpl_feats, node_tpl_id = _build_template_feature_table(cdir)
    tpl_w2v = np.ascontiguousarray(tpl_feats[:, 3:], dtype=np.float32)

    tick_ns = int(tick_sec) * 1_000_000_000
    lib = _load_c_kernel()
    states_ptr = lib.alloc_node_states_v2(num_nodes)
    assert states_ptr, "Failed to allocate C NodeStateV2 array"

    split_meta: dict[str, Any] = {}
    total_bytes = 0
    verify_err = None

    try:
        for sp in ("train", "val", "test"):
            ts0 = perf_counter()
            with np.load(cdir / f"events_{sp}.npz") as z:
                src = np.ascontiguousarray(z["src"], dtype=np.int32)
                dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
                t_first = np.ascontiguousarray(z["t_first"], dtype=np.int64)
                count = np.ascontiguousarray(z["count"], dtype=np.int32)
                rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
                stage = np.ascontiguousarray(z["stage"], dtype=np.int8)

            n_ev = int(src.size)
            cont_path = hdir / f"hist_cont_{sp}.f16.mmap"
            ps_path = hdir / f"hist_pstage_{sp}.i8.mmap"
            ema_path = hdir / f"hist_ema_{sp}.f16.mmap"

            cont_mm = np.memmap(cont_path, dtype=np.float16, mode="w+", shape=(n_ev, HIST_CONT_TOTAL))
            ps_mm = np.memmap(ps_path, dtype=np.int8, mode="w+", shape=(n_ev, 2))
            ema_mm = np.memmap(ema_path, dtype=np.float16, mode="w+", shape=(n_ev, HIST_EMA_TOTAL))

            lib.scan_split_causal_v2(
                states_ptr,
                n_ev,
                tick_ns,
                src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_first.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                stage.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                node_tpl_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tpl_w2v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cont_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ps_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ema_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            cont_mm.flush()
            ps_mm.flush()
            ema_mm.flush()

            if sp == "train":
                verify_err = _verify_c_kernel_against_python(
                    src, dst, t_first, count, rel, stage, node_tpl_id, tpl_w2v,
                    cont_mm, ps_mm, ema_mm, tick_ns=tick_ns, check_prefix=500,
                )

            del cont_mm, ps_mm, ema_mm
            sz = cont_path.stat().st_size + ps_path.stat().st_size + ema_path.stat().st_size
            total_bytes += sz
            split_meta[sp] = {
                "num_events": n_ev,
                "cont_file": cont_path.name,
                "pstage_file": ps_path.name,
                "ema_file": ema_path.name,
                "disk_mb": round(sz / (1024 * 1024), 2),
                "scan_sec": round(perf_counter() - ts0, 3),
            }
    finally:
        lib.free_node_states_v2(states_ptr)

    elapsed = round(perf_counter() - t0, 3)
    mf = {
        "version": HIST_VERSION,
        "dataset": ds,
        "num_nodes": num_nodes,
        "tick_sec": int(tick_sec),
        "hist_cont_dim_per_node": HIST_CONT_PER_NODE,
        "hist_cont_total_dim": HIST_CONT_TOTAL,
        "hist_ema_dim_per_node": HIST_EMA_PER_NODE,
        "hist_ema_total_dim": HIST_EMA_TOTAL,
        "scales_sec": [60, 900, 86400],
        "peer_ema_tau_sec": 3600,
        "python_ref_verify_max_abs_err": round(float(verify_err or 0.0), 6),
        "total_precompute_sec": elapsed,
        "total_mmap_mb": round(total_bytes / (1024 * 1024), 2),
        "peak_rss_mib": _peak_rss_mib(),
        "splits": split_meta,
    }
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    print(
        f"[{ds}] Streaming history v2 mmap (tick={tick_sec}s) built in {elapsed:.2f}s | "
        f"disk={mf['total_mmap_mb']} MB | verify_err={mf['python_ref_verify_max_abs_err']} | "
        f"RSS={mf['peak_rss_mib']} MiB",
        flush=True,
    )
    return mf


# =============================================================================
# Lightweight 2-Layer Relation MLP Frontend (Static vs Stationary Streaming)
# =============================================================================


def compute_train_triplet_weights(
    src_type: np.ndarray,
    rel: np.ndarray,
    dst_type: np.ndarray,
    num_relations: int,
    *,
    power: float = 0.25,
    clip_min: float = 0.25,
    clip_max: float = 5.0,
    smoothing: float = 100.0,
) -> np.ndarray:
    """TRAIN-only smoothed inverse-frequency triplet weights."""
    num_triplets = NUM_NODE_TYPES * NUM_NODE_TYPES * num_relations
    tids = (
        src_type.astype(np.int64) * (NUM_NODE_TYPES * num_relations)
        + dst_type.astype(np.int64) * num_relations
        + rel.astype(np.int64)
    )
    counts = np.bincount(tids, minlength=num_triplets).astype(np.int64)
    pos = counts[counts > 0]
    ref = float(np.median(pos)) if pos.size else 1.0
    raw = np.power((ref + smoothing) / (counts.astype(np.float64) + smoothing), power)
    return np.clip(raw, clip_min, clip_max).astype(np.float32)


class RelationMLPFrontend(nn.Module):
    """Lightweight 2-layer MLP event relation scorer (Static-only vs Stationary Streaming-History).

    - `use_history=False`: VELOX-style pure static MLP over `(x_src, x_dst, w_s*w_d, |w_s-w_d|)`.
    - `use_history=True`: adds shared 32-dim projection of strictly causal pre-window stationary state
      `(30 decayed counts + seen + dt_norm + 6 prev_stage + 64 peer_ema = 102 -> 32)` plus pairwise
      state interactions `(s_s, s_d, s_s - s_d, s_s * s_d)` and cross-endpoint peer-EMA cosine
      alignment `(cos(ema_s, w_d), cos(ema_d, w_s))`, regularized with modality `hist_drop`.
    - `use_interval_feats=False` (default): optionally appends `[log1p(count), log1p(span_sec)]`.
    """

    def __init__(
        self,
        static_dim: int,
        num_relations: int,
        *,
        use_history: bool = True,
        use_interval_feats: bool = False,
        state_proj_dim: int = 32,
        hidden1: int = 128,
        hidden2: int = 64,
        dropout: float = 0.15,
        hist_drop: float = 0.35,
    ) -> None:
        super().__init__()
        self.static_dim = int(static_dim)
        self.w2v_dim = self.static_dim - 3
        self.num_relations = int(num_relations)
        self.use_history = bool(use_history)
        self.use_interval_feats = bool(use_interval_feats)
        self.hist_drop = float(hist_drop)

        # Direct static pair features: x_src(67) + x_dst(67) + w_s*w_d(64) + |w_s-w_d|(64) = 262
        in_dim = 2 * self.static_dim + 2 * self.w2v_dim

        if self.use_history:
            hist_in = HIST_CONT_PER_NODE + NUM_STAGES_INCLUDING_NONE + HIST_EMA_PER_NODE  # 32 + 6 + 64 = 102
            self.state_proj = nn.Sequential(
                nn.LayerNorm(hist_in),
                nn.Linear(hist_in, state_proj_dim),
                nn.GELU(),
            )
            # s_src(32) + s_dst(32) + (s_src - s_dst)(32) + (s_src * s_dst)(32) + 2 cosines = 130
            in_dim += 4 * state_proj_dim + 2
        else:
            self.state_proj = None

        if self.use_interval_feats:
            in_dim += 2

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Linear(hidden2, num_relations),
        )

    def forward(
        self,
        x_src: Tensor,
        x_dst: Tensor,
        hist_cont: Tensor | None = None,
        hist_pstage: Tensor | None = None,
        hist_ema: Tensor | None = None,
        interval_feats: Tensor | None = None,
    ) -> Tensor:
        w_s = x_src[:, 3:]
        w_d = x_dst[:, 3:]
        parts = [x_src, x_dst, w_s * w_d, (w_s - w_d).abs()]

        if self.use_history:
            assert (
                hist_cont is not None
                and hist_pstage is not None
                and hist_ema is not None
                and self.state_proj is not None
            )
            hc = hist_cont.float()
            he = hist_ema.float()
            u_c = hc[:, :HIST_CONT_PER_NODE]
            v_c = hc[:, HIST_CONT_PER_NODE:]
            seen_s = u_c[:, 30:31]
            seen_d = v_c[:, 30:31]
            ps_oh = F.one_hot(
                hist_pstage.long().clamp(0, NUM_STAGES_INCLUDING_NONE - 1),
                NUM_STAGES_INCLUDING_NONE,
            ).float()
            es_raw = he[:, :HIST_EMA_PER_NODE]
            ed_raw = he[:, HIST_EMA_PER_NODE:]

            s_src = self.state_proj(torch.cat([u_c, ps_oh[:, 0, :], es_raw], dim=-1)) * seen_s
            s_dst = self.state_proj(torch.cat([v_c, ps_oh[:, 1, :], ed_raw], dim=-1)) * seen_d
            cos_sd = F.cosine_similarity(es_raw, w_d, dim=-1, eps=1e-6).unsqueeze(-1) * seen_s
            cos_ds = F.cosine_similarity(ed_raw, w_s, dim=-1, eps=1e-6).unsqueeze(-1) * seen_d

            if self.training and self.hist_drop > 0.0:
                ms = (torch.rand(x_src.size(0), 1, device=x_src.device) >= self.hist_drop).float()
                md = (torch.rand(x_src.size(0), 1, device=x_src.device) >= self.hist_drop).float()
                s_src = s_src * ms
                cos_sd = cos_sd * ms
                s_dst = s_dst * md
                cos_ds = cos_ds * md

            parts.extend([s_src, s_dst, s_src - s_dst, s_src * s_dst, cos_sd, cos_ds])

        if self.use_interval_feats:
            assert interval_feats is not None
            parts.append(interval_feats.float())

        return self.mlp(torch.cat(parts, dim=-1))


def train_and_score_mlp_frontend(
    dataset_name: str,
    *,
    mode: str = "streaming_mlp",
    seed: int = 0,
    epochs: int = 12,
    batch_size: int = 16384,
    eval_batch_size: int = 32768,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    hidden1: int = 128,
    hidden2: int = 64,
    state_proj_dim: int = 32,
    dropout: float = 0.15,
    hist_drop: float = 0.35,
    logit_l2: float = 1e-3,
    triplet_weight_power: float = 0.25,
    label_smoothing: float = 0.0,
    ema_decay: float = 0.0,
    use_interval_feats: bool = False,
    cache_root: str | Path = PAPER2_CACHE_ROOT,
    out_dir: str | Path | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Train Static-MLP or Streaming-History-MLP on single RTX 4090 and export val/test loss_type.

    Strictly zero-leakage:
    - Model trained ONLY on TRAIN split.
    - Best checkpoint selected ONLY by unweighted exact-NLL benign VAL `loss_type` mean (GPU scalar).
    - TEST split is opened ONCE after training finishes for pure inference scoring.
    """
    assert mode in ("static_mlp", "streaming_mlp"), f"Invalid mode={mode}"
    use_history = mode == "streaming_mlp"

    ds = dataset_name.lower()
    cdir = Path(cache_root) / ds
    hdir = cdir / "streaming_history"
    save_dir = Path(out_dir) if out_dir is not None else (cdir / "models" / f"{mode}_s{seed}")
    save_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    cache_mf = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
    num_relations = len(cache_mf["active_rel_names"])
    tpl_feats_np, node_tpl_id = _build_template_feature_table(cdir)
    static_dim = int(tpl_feats_np.shape[1])

    def _load_split_arrays(sp: str) -> dict[str, Any]:
        with np.load(cdir / f"events_{sp}.npz") as z:
            src = z["src"].astype(np.int32)
            dst = z["dst"].astype(np.int32)
            rel = z["rel"].astype(np.int8)
            src_type = z["src_type"].astype(np.int8)
            dst_type = z["dst_type"].astype(np.int8)
            iv_f = None
            if use_interval_feats:
                cnt = np.log1p(z["count"].astype(np.float32))
                span = np.log1p(np.maximum(0.0, (z["t_last"] - z["t_first"]).astype(np.float64) * 1e-9)).astype(np.float32)
                iv_f = np.stack([cnt, span], axis=1)
        out_sp: dict[str, Any] = {
            "n": int(src.size),
            "src_tpl": np.ascontiguousarray(node_tpl_id[src], dtype=np.int32),
            "dst_tpl": np.ascontiguousarray(node_tpl_id[dst], dtype=np.int32),
            "rel": np.ascontiguousarray(rel, dtype=np.int8),
            "src_type": src_type,
            "dst_type": dst_type,
            "iv_feats": iv_f,
        }
        if use_history:
            out_sp["hist_cont"] = np.memmap(
                hdir / f"hist_cont_{sp}.f16.mmap", dtype=np.float16, mode="r", shape=(int(src.size), HIST_CONT_TOTAL)
            )
            out_sp["hist_pstage"] = np.memmap(
                hdir / f"hist_pstage_{sp}.i8.mmap", dtype=np.int8, mode="r", shape=(int(src.size), 2)
            )
            out_sp["hist_ema"] = np.memmap(
                hdir / f"hist_ema_{sp}.f16.mmap", dtype=np.float16, mode="r", shape=(int(src.size), HIST_EMA_TOTAL)
            )
        return out_sp

    tr_data = _load_split_arrays("train")
    va_data = _load_split_arrays("val")

    if triplet_weight_power > 0.0:
        tw_np = compute_train_triplet_weights(
            tr_data["src_type"], tr_data["rel"], tr_data["dst_type"], num_relations, power=triplet_weight_power
        )
        tr_tids = (
            tr_data["src_type"].astype(np.int64) * (NUM_NODE_TYPES * num_relations)
            + tr_data["dst_type"].astype(np.int64) * num_relations
            + tr_data["rel"].astype(np.int64)
        )
        tr_w_np = np.ascontiguousarray(tw_np[tr_tids], dtype=np.float32)
    else:
        tr_w_np = None

    if is_cuda:
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tpl_feats_gpu = torch.from_numpy(tpl_feats_np).to(device, non_blocking=True)
    model = RelationMLPFrontend(
        static_dim=static_dim,
        num_relations=num_relations,
        use_history=use_history,
        use_interval_feats=use_interval_feats,
        state_proj_dim=state_proj_dim,
        hidden1=hidden1,
        hidden2=hidden2,
        dropout=dropout,
        hist_drop=hist_drop if use_history else 0.0,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

    # Optional zero-overhead exponential moving average (EMA) of model weights for seed stability
    use_ema_weights = float(ema_decay) > 0.0
    ema_shadow: dict[str, Tensor] | None = (
        {k: v.detach().clone() for k, v in model.state_dict().items()} if use_ema_weights else None
    )

    # Multi-slab sequential stripe shuffling (4 x 64K sequential mmap chunks per shuffle buffer)
    CHUNK_SIZE = 65536
    STRIPE_K = 4

    def _run_val_scalar_gpu() -> tuple[float, float, float]:
        saved_live = None
        if use_ema_weights and ema_shadow is not None:
            saved_live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_shadow)
        model.eval()
        t_v0 = perf_counter()
        n_va = va_data["n"]
        ce_sum = torch.zeros((), dtype=torch.float64, device=device)
        acc_sum = torch.zeros((), dtype=torch.float64, device=device)
        with torch.no_grad():
            for s in range(0, n_va, eval_batch_size):
                e = min(s + eval_batch_size, n_va)
                s_tpl = torch.from_numpy(va_data["src_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                d_tpl = torch.from_numpy(va_data["dst_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                y = torch.from_numpy(va_data["rel"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                x_s = tpl_feats_gpu[s_tpl]
                x_d = tpl_feats_gpu[d_tpl]
                hc = torch.from_numpy(np.array(va_data["hist_cont"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                hp = torch.from_numpy(np.array(va_data["hist_pstage"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                he = torch.from_numpy(np.array(va_data["hist_ema"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                ivf = torch.from_numpy(va_data["iv_feats"][s:e]).to(device, non_blocking=True) if use_interval_feats else None
                logits = model(x_s, x_d, hc, hp, he, ivf)
                ce_sum += F.cross_entropy(logits, y, reduction="sum").double()
                acc_sum += (logits.argmax(dim=-1) == y).sum().double()
        if is_cuda:
            torch.cuda.synchronize(device)
        dt = perf_counter() - t_v0
        if saved_live is not None:
            model.load_state_dict(saved_live)
        return float(ce_sum.item() / max(n_va, 1)), float(acc_sum.item() / max(n_va, 1)), dt

    epoch_logs: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, Tensor] | None = None

    rng = np.random.default_rng(seed)
    n_tr = tr_data["n"]
    n_chunks = (n_tr + CHUNK_SIZE - 1) // CHUNK_SIZE

    t_train_all0 = perf_counter()
    total_train_only_sec = 0.0
    total_val_only_sec = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        t_ep0 = perf_counter()
        chunk_order = rng.permutation(n_chunks).tolist()
        tr_ce_sum = torch.zeros((), dtype=torch.float64, device=device)

        for grp_i in range(0, len(chunk_order), STRIPE_K):
            cids = chunk_order[grp_i : grp_i + STRIPE_K]
            slices = [(cid * CHUNK_SIZE, min((cid + 1) * CHUNK_SIZE, n_tr)) for cid in cids]
            s_tpl_buf = np.concatenate([tr_data["src_tpl"][a:b] for a, b in slices])
            d_tpl_buf = np.concatenate([tr_data["dst_tpl"][a:b] for a, b in slices])
            y_buf = np.concatenate([tr_data["rel"][a:b] for a, b in slices])
            m_len = int(y_buf.size)
            perm = rng.permutation(m_len)
            s_tpl_slab = s_tpl_buf[perm]
            d_tpl_slab = d_tpl_buf[perm]
            y_slab = y_buf[perm]
            w_slab = np.concatenate([tr_w_np[a:b] for a, b in slices])[perm] if tr_w_np is not None else None
            hc_slab = np.concatenate([np.array(tr_data["hist_cont"][a:b], copy=True) for a, b in slices])[perm] if use_history else None
            hp_slab = np.concatenate([np.array(tr_data["hist_pstage"][a:b], copy=True) for a, b in slices])[perm] if use_history else None
            he_slab = np.concatenate([np.array(tr_data["hist_ema"][a:b], copy=True) for a, b in slices])[perm] if use_history else None
            iv_slab = np.concatenate([tr_data["iv_feats"][a:b] for a, b in slices])[perm] if use_interval_feats else None

            for bs in range(0, m_len, batch_size):
                be = min(bs + batch_size, m_len)
                s_tpl = torch.from_numpy(s_tpl_slab[bs:be]).to(device, dtype=torch.long, non_blocking=True)
                d_tpl = torch.from_numpy(d_tpl_slab[bs:be]).to(device, dtype=torch.long, non_blocking=True)
                y = torch.from_numpy(y_slab[bs:be]).to(device, dtype=torch.long, non_blocking=True)
                x_s = tpl_feats_gpu[s_tpl]
                x_d = tpl_feats_gpu[d_tpl]
                hc = torch.from_numpy(hc_slab[bs:be]).to(device, non_blocking=True) if use_history else None
                hp = torch.from_numpy(hp_slab[bs:be]).to(device, non_blocking=True) if use_history else None
                he = torch.from_numpy(he_slab[bs:be]).to(device, non_blocking=True) if use_history else None
                ivf = torch.from_numpy(iv_slab[bs:be]).to(device, non_blocking=True) if use_interval_feats else None

                optimizer.zero_grad(set_to_none=True)
                logits = model(x_s, x_d, hc, hp, he, ivf)
                ce = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
                if w_slab is not None:
                    w = torch.from_numpy(w_slab[bs:be]).to(device, non_blocking=True)
                    loss = (ce * w).sum() / w.sum().clamp_min(1e-6)
                else:
                    loss = ce.mean()
                if logit_l2 > 0.0:
                    loss = loss + float(logit_l2) * (logits ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                if use_ema_weights and ema_shadow is not None:
                    with torch.no_grad():
                        d_ema = float(ema_decay)
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_shadow[k].mul_(d_ema).add_(v.detach(), alpha=1.0 - d_ema)
                            else:
                                ema_shadow[k].copy_(v.detach())

                with torch.no_grad():
                    tr_ce_sum += ce.sum().double()

        scheduler.step()
        if is_cuda:
            torch.cuda.synchronize(device)
        ep_train_sec = perf_counter() - t_ep0
        total_train_only_sec += ep_train_sec

        val_ce, val_acc, ep_val_sec = _run_val_scalar_gpu()
        total_val_only_sec += ep_val_sec

        tr_ce_mean = float(tr_ce_sum.item() / max(n_tr, 1))
        if val_ce < best_val_loss:
            best_val_loss = val_ce
            best_epoch = ep
            src_sd = ema_shadow if (use_ema_weights and ema_shadow is not None) else model.state_dict()
            best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

        epoch_logs.append(
            {
                "epoch": ep,
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "train_sec": round(ep_train_sec, 3),
                "train_ev_s": round(n_tr / max(ep_train_sec, 1e-6), 1),
                "val_sec": round(ep_val_sec, 3),
                "val_ev_s": round(va_data["n"] / max(ep_val_sec, 1e-6), 1),
                "train_loss_type": round(tr_ce_mean, 6),
                "val_loss_type": round(val_ce, 6),
                "val_acc": round(val_acc, 5),
            }
        )

    total_train_wall_sec = round(perf_counter() - t_train_all0, 3)
    train_peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if is_cuda else 0.0
    train_peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if is_cuda else 0.0

    assert best_state is not None
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_loss_type": best_val_loss,
            "config": {
                "dataset": ds,
                "mode": mode,
                "seed": seed,
                "static_dim": static_dim,
                "num_relations": num_relations,
                "use_history": use_history,
                "use_interval_feats": use_interval_feats,
                "state_proj_dim": state_proj_dim,
                "hidden1": hidden1,
                "hidden2": hidden2,
                "dropout": dropout,
                "hist_drop": hist_drop if use_history else 0.0,
                "logit_l2": logit_l2,
                "triplet_weight_power": triplet_weight_power,
                "label_smoothing": label_smoothing,
                "ema_decay": ema_decay,
            },
        },
        save_dir / "best_checkpoint.pt",
    )

    del tr_data, tr_w_np, optimizer, scheduler
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _export_split_scores(sp_data: dict[str, Any]) -> tuple[np.ndarray, float, float, float]:
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_inf0 = perf_counter()
        n_sp = sp_data["n"]
        out_arr = np.empty(n_sp, dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n_sp, eval_batch_size):
                e = min(s + eval_batch_size, n_sp)
                s_tpl = torch.from_numpy(sp_data["src_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                d_tpl = torch.from_numpy(sp_data["dst_tpl"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                y = torch.from_numpy(sp_data["rel"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                x_s = tpl_feats_gpu[s_tpl]
                x_d = tpl_feats_gpu[d_tpl]
                hc = torch.from_numpy(np.array(sp_data["hist_cont"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                hp = torch.from_numpy(np.array(sp_data["hist_pstage"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                he = torch.from_numpy(np.array(sp_data["hist_ema"][s:e], copy=True)).to(device, non_blocking=True) if use_history else None
                ivf = torch.from_numpy(sp_data["iv_feats"][s:e]).to(device, non_blocking=True) if use_interval_feats else None
                logits = model(x_s, x_d, hc, hp, he, ivf)
                out_arr[s:e] = F.cross_entropy(logits, y, reduction="none").cpu().numpy()
        if is_cuda:
            torch.cuda.synchronize(device)
        dt = perf_counter() - t_inf0
        p_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if is_cuda else 0.0
        p_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if is_cuda else 0.0
        return out_arr, dt, p_alloc, p_res

    val_scores, val_export_sec, _, _ = _export_split_scores(va_data)
    np.save(save_dir / "val_loss_type.npy", val_scores)
    del va_data

    # Load TEST strictly once for pure inference scoring
    te_data = _load_split_arrays("test")
    n_test = te_data["n"]
    test_scores, test_infer_sec, infer_peak_alloc_mib, infer_peak_res_mib = _export_split_scores(te_data)
    np.save(save_dir / "test_loss_type.npy", test_scores)
    del te_data, tpl_feats_gpu, model

    if is_cuda:
        torch.cuda.empty_cache()

    mean_ep_train_sec = round(total_train_only_sec / max(epochs, 1), 3)
    mean_ep_val_sec = round(total_val_only_sec / max(epochs, 1), 3)

    summary = {
        "dataset": ds,
        "mode": mode,
        "seed": seed,
        "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
        "num_params": int(n_params),
        "epochs": epochs,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "best_epoch": best_epoch,
        "best_val_loss_type": round(best_val_loss, 6),
        "timing": {
            "mean_epoch_train_sec": mean_ep_train_sec,
            "mean_epoch_train_ev_s": round(n_tr / max(mean_ep_train_sec, 1e-6), 1),
            "mean_epoch_val_sec": mean_ep_val_sec,
            "total_train_only_sec": round(total_train_only_sec, 3),
            "total_val_only_sec": round(total_val_only_sec, 3),
            "total_train_val_wall_sec": total_train_wall_sec,
            "final_val_export_sec": round(val_export_sec, 3),
            "test_infer_sec": round(test_infer_sec, 3),
            "test_infer_ev_s": round(n_test / max(test_infer_sec, 1e-6), 1),
        },
        "memory": {
            "train_peak_vram_allocated_mib": train_peak_alloc_mib,
            "train_peak_vram_reserved_mib": train_peak_res_mib,
            "infer_peak_vram_allocated_mib": infer_peak_alloc_mib,
            "infer_peak_vram_reserved_mib": infer_peak_res_mib,
            "peak_rss_mib": _peak_rss_mib(),
        },
        "scores_path": {
            "val": str(save_dir / "val_loss_type.npy"),
            "test": str(save_dir / "test_loss_type.npy"),
        },
        "epoch_logs": epoch_logs,
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{ds} {mode} s{seed}] ep_tr={mean_ep_train_sec:.2f}s ({summary['timing']['mean_epoch_train_ev_s']:,.0f} ev/s) | "
        f"ep_va={mean_ep_val_sec:.2f}s | tot_tr={total_train_wall_sec:.2f}s (best_ep={best_epoch}, val_ce={best_val_loss:.4f}) | "
        f"test_inf={test_infer_sec:.2f}s ({summary['timing']['test_infer_ev_s']:,.0f} ev/s) | "
        f"VRAM tr={train_peak_alloc_mib}/{train_peak_res_mib} inf={infer_peak_alloc_mib}/{infer_peak_res_mib} MiB | "
        f"RSS={summary['memory']['peak_rss_mib']} MiB",
        flush=True,
    )
    return summary
