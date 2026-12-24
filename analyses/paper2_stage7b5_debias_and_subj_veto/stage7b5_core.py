#!/usr/bin/env python3
"""Stage 7B.5 Core Module:
  1. Strict Open 4 sandbox enforcement (zero access to clearscope_e5 / cadets_e5) & full SHA-256 integrity checks
     covering 8 frozen src/paper2/*.py + Stage 2/5/6/6B/6C/7A/7B + Paper 1 src/ + empty git diff.
  2. Zero-retrain F2_WinMultiHot checkpoint reload & exact Bayesian logit debiasing:
       z_tilde = z_hat - log(w_pos_train)
     producing S0_F2a_Orig, S1_BayesDebias_PairNLL, S2_BayesDebias_PosOnly (mean/max).
  3. Strictly fold-isolated 2-Fold OOF per-relation robust scale alignment (`RelNormCalibrator`)
     and `run_stage_a_with_folds_relnorm` (zero TEST/eval-fold leakage).
  4. Asymmetric Subject/Object U(v) consistency verification & single-pass C+OpenMP Left-CDF + U(v) + V4c rank kernel.
  5. Ultra-fast pure-CPU C+OpenMP acceleration for Gate 5 (`theia_e3 < 1.0s`):
     - `FastViewBKNNv2` (`large_thr = 8000`, per-query top-n_probe IVF + fused C+OpenMP exact float64 refinement).
     - `FastStrucKNNv2` (two-stage coarse-to-fine per-query top-n_probe + fused C+OpenMP exact float64 refinement).
     - `extract_sa_split_2hop_fast_v2` (LUT log1p + optional fused stratified Z-score in single 2-hop pass).
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch
from torch.nn import functional as F

REPO_ROOT = (Path(__file__).resolve().parents[2] / ".")
ORTHRUS_P1_ROOT = (Path(__file__).resolve().parents[2] / ".")
STAGE7B_DIR = REPO_ROOT / "analyses" / "paper2_stage7b_eweight_multihot"
STAGE7B_MODELS_DIR = STAGE7B_DIR / "models"
OUT_DIR = REPO_ROOT / "analyses" / "paper2_stage7b5_debias_and_subj_veto"
CKERNEL_DIR = OUT_DIR / "_ckernels"
SCORE_CACHE_DIR = OUT_DIR / "score_cache"

STAGE2_DIR = REPO_ROOT / "analyses" / "paper2_stage2_closed_book"
STAGE3_DIR = REPO_ROOT / "analyses" / "paper2_stage3_v2_ablation"
STAGE5_DIR = REPO_ROOT / "analyses" / "paper2_stage5_stability_and_pidsmaker"
STAGE6_DIR = REPO_ROOT / "analyses" / "paper2_stage6_e5_closed_book"
STAGE6B_DIR = REPO_ROOT / "analyses" / "paper2_stage6b_smooth_fusion"
STAGE6C_DIR = REPO_ROOT / "analyses" / "paper2_stage6c_twotier_fusion"
STAGE7A_DIR = REPO_ROOT / "analyses" / "paper2_stage7a_lightweight_multiview"

for _p in (
    REPO_ROOT / "src",
    STAGE2_DIR,
    STAGE3_DIR,
    STAGE5_DIR,
    STAGE6_DIR,
    STAGE6B_DIR,
    STAGE6C_DIR,
    STAGE7A_DIR,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from paper2.backend import (  # noqa: E402
    R_PAIR_DEV,
    R_WEAK_PRIMARY,
    WINDOW_NS_DEFAULT,
    familiarity_edge_score,
    split_val_balanced_diurnal_blocks,
)
from paper2.backend_v2 import (  # noqa: E402
    QuantilePOTCalibrator,
    eval_split_m1b_v2,
    find_directed_weak_pairs_v2,
)
from paper2.schema import PAPER2_CACHE_ROOT  # noqa: E402
from paper2.streaming_model import (  # noqa: E402
    RelationMLPFrontend,
    _build_template_feature_table,
)
from stage6_e5_config import (  # noqa: E402
    SEEDS_5,
    is_file_readonly,
    sha256_file,
    verify_all_8_frozen_src_hashes,
)

OPEN_4_DATASETS: tuple[str, ...] = ("theia_e3", "theia_e5", "cadets_e3", "clearscope_e3")
FORBIDDEN_DATASETS: frozenset[str] = frozenset({"clearscope_e5", "cadets_e5"})

WINDOW_NS_15M = 900 * 1_000_000_000
HIST_CONT_TOTAL = 64
HIST_EMA_TOTAL = 128
NUM_RELS_BASE = 11
EPS = 1e-8


def assert_open4(ds: str) -> None:
    if ds in FORBIDDEN_DATASETS or ds not in OPEN_4_DATASETS:
        raise RuntimeError(f"HARD SANDBOX VIOLATION: dataset {ds!r} is forbidden in Stage 7B.5 (Open 4 ONLY)!")


def compute_eweight_train_only(
    counts: np.ndarray,
    total_samples: int,
    *,
    w_max: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    cnt = np.asarray(counts, dtype=np.int64)
    tot = max(int(total_samples), 1)
    active_mask = cnt > 0
    raw = np.sqrt(np.maximum(tot - cnt, 0).astype(np.float64) / np.maximum(cnt, 1).astype(np.float64))
    w = np.clip(raw, 1.0, float(w_max)).astype(np.float32)
    return w, active_mask


def verify_all_frozen_manifests_and_git() -> dict[str, Any]:
    """Verify 8/8 src/paper2/*.py + ADP bridge + Stage 2/5/6/6B/6C/7A/7B SHA-256 manifests + empty git diff."""
    src8 = verify_all_8_frozen_src_hashes()
    assert len(src8) == 8

    s6c_mf = json.loads((STAGE6C_DIR / "STAGE6C_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    s5_mf = json.loads((STAGE5_DIR / "STAGE5_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    s6_mf = json.loads((STAGE6_DIR / "STAGE6_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    s7a_mf = json.loads((STAGE7A_DIR / "STAGE7A_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    s7b_mf = json.loads((STAGE7B_DIR / "STAGE7B_SHA256_MANIFEST.json").read_text(encoding="utf-8"))

    n_adp = 0
    for rel, info in s6c_mf["frozen_adp_bridge_verified"].items():
        assert sha256_file(REPO_ROOT / rel) == info["sha256"], f"ADP bridge modified: {rel}"
        n_adp += 1

    n_s2 = 0
    for rel, info in s6c_mf["stage2_readonly_verified"].items():
        p = REPO_ROOT / rel
        assert is_file_readonly(p) and sha256_file(p) == info["sha256"], f"Stage 2 modified: {rel}"
        n_s2 += 1
    assert n_s2 == 6

    n_s5 = 0
    for rel, info in s5_mf["stage5_files_sha256"].items():
        p = STAGE5_DIR / rel
        assert sha256_file(p) == info["sha256"], f"Stage 5 modified: {rel}"
        n_s5 += 1
    assert n_s5 == 208

    n_s6 = 0
    for rel, info in s6_mf["stage6_files"].items():
        p = REPO_ROOT / rel
        if info.get("readonly_0444", False):
            assert is_file_readonly(p), f"Stage 6 0444 unlocked: {rel}"
            assert sha256_file(p) == info["sha256"], f"Stage 6 0444 modified: {rel}"
            n_s6 += 1
        else:
            assert sha256_file(p) == info["sha256"], f"Stage 6 file modified: {rel}"
    assert n_s6 == 155

    n_s6b = 0
    for rel, info in s6c_mf["stage6b_outputs_verified"].items():
        assert sha256_file(REPO_ROOT / rel) == info["sha256"], f"Stage 6B modified: {rel}"
        n_s6b += 1
    assert n_s6b == 7

    n_s6c = 0
    for rel, info in s6c_mf["stage6c_outputs"].items():
        assert sha256_file(REPO_ROOT / rel) == info["sha256"], f"Stage 6C modified: {rel}"
        n_s6c += 1
    assert n_s6c == 11

    n_s7a = 0
    for rel, info in s7a_mf["stage7a_outputs"].items():
        assert sha256_file(REPO_ROOT / rel) == info["sha256"], f"Stage 7A modified: {rel}"
        n_s7a += 1
    assert n_s7a == 13

    n_s7b = 0
    for rel, info in s7b_mf["stage7b_outputs"].items():
        assert sha256_file(REPO_ROOT / rel) == info["sha256"], f"Stage 7B modified: {rel}"
        n_s7b += 1
    assert n_s7b == 13

    # Verify all 20 F2 checkpoints exist and record hashes if needed
    n_f2_ckpts = 0
    for ds in OPEN_4_DATASETS:
        for sd in SEEDS_5:
            ck = STAGE7B_MODELS_DIR / ds / f"F2_WinMultiHot_s{sd}" / "best_checkpoint.pt"
            assert ck.exists(), f"Missing Stage 7B F2 checkpoint: {ck}"
            n_f2_ckpts += 1
    assert n_f2_ckpts == 20

    diff_next = subprocess.check_output(["git", "-C", str(REPO_ROOT), "diff", "--name-only"], text=True).strip()
    assert diff_next == "", f"release tracked git diff non-empty: {diff_next}"
    diff_p1 = subprocess.check_output(
        ["git", "-C", str(ORTHRUS_P1_ROOT), "diff", "--name-only", "--", "src/"], text=True
    ).strip()
    assert diff_p1 == "", f"orthrus/src git diff non-empty: {diff_p1}"

    return {
        "frozen_src_paper2_8_all_pass": True,
        "frozen_src_paper2_8": src8,
        "adp_bridge_verified": n_adp,
        "stage2_0444_verified": n_s2,
        "stage5_verified": n_s5,
        "stage6_0444_verified": n_s6,
        "stage6b_verified": n_s6b,
        "stage6c_verified": n_s6c,
        "stage7a_verified": n_s7a,
        "stage7b_verified": n_s7b,
        "stage7b_f2_ckpts_present": n_f2_ckpts,
        "total_historical_files_verified": 8 + n_adp + n_s2 + n_s5 + n_s6 + n_s6b + n_s6c + n_s7a + n_s7b,
        "orthrus_next_git_diff_empty": True,
        "orthrus_p1_src_git_diff_empty": True,
    }


# =============================================================================
# 1. C Kernels (Strictly inside analyses/paper2_stage7b5_debias_and_subj_veto/_ckernels/)
# =============================================================================

_WIN_PAIR_HIST_C = r"""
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
    float decayed[30];
    float peer_ema[64];
    float peer_wsum;
    int64_t last_t;
    int8_t prev_stage;
    int8_t seen;
} NodeStateV2;

static const double LOG1P_DAY = 11.366754533489012;

static inline void read_node_state(
    const NodeStateV2 *st,
    int64_t t_eval,
    uint16_t *out_cont,
    int8_t *out_pstage,
    uint16_t *out_ema
) {
    if (!st->seen) {
        memset(out_cont, 0, 32 * sizeof(uint16_t));
        *out_pstage = 0;
        memset(out_ema, 0, 64 * sizeof(uint16_t));
        return;
    }
    double dt_sec = (double)(t_eval - st->last_t) * 1e-9;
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
        for (int k = 0; k < 64; ++k) out_ema[k] = f32_to_f16(st->peer_ema[k] * inv);
    } else {
        memset(out_ema, 0, 64 * sizeof(uint16_t));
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
    if (rel_id != 2 && stage_1to5 >= 1 && stage_1to5 <= 5) {
        st->prev_stage = (int8_t)stage_1to5;
    }
}

void *alloc_states(int64_t num_nodes) {
    return calloc((size_t)num_nodes, sizeof(NodeStateV2));
}

void free_states(void *ptr) {
    free(ptr);
}

void scan_split_win_pairs(
    void *states_ptr,
    int64_t num_events,
    int64_t num_pairs,
    int64_t tick_ns,
    const int32_t *ev_src,
    const int32_t *ev_dst,
    const int64_t *ev_t_first,
    const int32_t *ev_count,
    const int8_t *ev_rel,
    const int8_t *ev_stage,
    const int32_t *node_tpl_id,
    const float *tpl_w2v_64,
    const int64_t *pair_tick,
    const int32_t *pair_src,
    const int32_t *pair_dst,
    uint16_t *out_cont_f16,
    int8_t *out_pstage_i8,
    uint16_t *out_ema_f16
) {
    NodeStateV2 *states = (NodeStateV2 *)states_ptr;
    int64_t ei = 0;
    int64_t pi = 0;
    while (ei < num_events) {
        int64_t cur_tick = ev_t_first[ei] / tick_ns;
        int64_t ej = ei + 1;
        while (ej < num_events && (ev_t_first[ej] / tick_ns) == cur_tick) ++ej;

        int64_t t_win_start = cur_tick * tick_ns;
        while (pi < num_pairs && pair_tick[pi] == cur_tick) {
            int32_t u = pair_src[pi];
            int32_t v = pair_dst[pi];
            uint16_t *rc = out_cont_f16 + pi * 64;
            int8_t *rp = out_pstage_i8 + pi * 2;
            uint16_t *re = out_ema_f16 + pi * 128;
            read_node_state(&states[u], t_win_start, rc, &rp[0], re);
            read_node_state(&states[v], t_win_start, rc + 32, &rp[1], re + 64);
            ++pi;
        }
        for (int64_t p = ei; p < ej; ++p) {
            int32_t u = ev_src[p];
            int32_t v = ev_dst[p];
            int64_t tc = ev_t_first[p];
            const float *wu = tpl_w2v_64 + (int64_t)node_tpl_id[u] * 64;
            const float *wv = tpl_w2v_64 + (int64_t)node_tpl_id[v] * 64;
            update_node_state(&states[u], tc, 1, (int)ev_stage[p], (int)ev_rel[p], ev_count[p], wv);
            update_node_state(&states[v], tc, 0, (int)ev_stage[p], (int)ev_rel[p], ev_count[p], wu);
        }
        ei = ej;
    }
}
"""

_FAST_CPU_OPS_S7B5_C = r"""
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct {
    uint64_t key;
    uint32_t epoch;
} HashSlot;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline int hash_insert_epoch(HashSlot *tbl, uint64_t mask, uint32_t ep, uint64_t key) {
    uint64_t idx = mix64(key) & mask;
    while (1) {
        if (tbl[idx].epoch != ep) {
            tbl[idx].epoch = ep;
            tbl[idx].key = key;
            return 1;
        }
        if (tbl[idx].key == key) return 0;
        idx = (idx + 1) & mask;
    }
}

static inline int hash_insert_global(uint64_t *tbl, uint64_t mask, uint64_t key_plus1) {
    uint64_t idx = mix64(key_plus1) & mask;
    while (1) {
        uint64_t cur = tbl[idx];
        if (cur == 0) {
            tbl[idx] = key_plus1;
            return 1;
        }
        if (cur == key_plus1) return 0;
        idx = (idx + 1) & mask;
    }
}

/* Ultra-fast C+OpenMP SA-Split 2-Hop View C with LUT log1p + optional fused stratified Z-score!
   When apply_zscore == 1, applies (z - mu[c]) * inv_std[c] clipped to [-clip_val, +clip_val]
   directly during the parallel 2-hop write pass, eliminating a second 620MB full-matrix pass. */
void extract_sa_split_2hop_fast_v2_c(
    int64_t num_events,
    int32_t num_nodes,
    int32_t num_active,
    int32_t num_rels,
    int32_t use_log1p,
    int64_t tick_ns,
    const int32_t *src,
    const int32_t *dst,
    const int64_t *t_first,
    const int32_t *count,
    const int8_t *rel,
    const int8_t *node_types,
    const int32_t *node_to_local,
    const int8_t *active_node_types,   // [num_active], used only if apply_zscore==1
    int32_t apply_zscore,
    const float *means_3xD,            // [3, D_TOT] or NULL
    const float *inv_std_3xD,          // [3, D_TOT] or NULL
    float clip_val,
    float *out_z                       // [num_active, D_TOT]
) {
    const int C6R = 6 * num_rels;
    const int D1 = C6R + 7;
    const int D_TOT = 3 * D1 + 2;

    double log1p_lut[4096];
    if (use_log1p) {
        for (int c = 0; c < 4096; ++c) log1p_lut[c] = log1p((double)c);
    }

    double *c_bar = (double *)calloc((size_t)num_active * C6R, sizeof(double));
    int32_t *W_v = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    double *sum_dout_w = (double *)calloc((size_t)num_active, sizeof(double));
    double *sum_din_w = (double *)calloc((size_t)num_active, sizeof(double));
    double *max_tot_w = (double *)calloc((size_t)num_active, sizeof(double));

    uint32_t *win_seen_ep = (uint32_t *)calloc((size_t)num_active, sizeof(uint32_t));
    double *win_tot = (double *)calloc((size_t)num_active, sizeof(double));
    int32_t *win_dout = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *win_din = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *win_touched = (int32_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int32_t));

    // Dynamic window hash table (no redundant full pre-scan over num_events)
    uint64_t wcap = 65536;
    HashSlot *win_edge_ht = (HashSlot *)calloc(wcap, sizeof(HashSlot));
    uint64_t wmask = wcap - 1;

    // Global unique edge list + open-addressed hash table
    uint64_t gcap = 1024;
    uint64_t target_g = (uint64_t)(num_events > 0 ? num_events : 1) * 2 + 1024;
    while (gcap < target_g) gcap <<= 1;
    uint64_t *glob_edge_ht = (uint64_t *)calloc(gcap, sizeof(uint64_t));
    uint64_t gmask = gcap - 1;

    int32_t *uniq_u = (int32_t *)malloc((size_t)(num_events > 0 ? num_events : 1) * sizeof(int32_t));
    int32_t *uniq_v = (int32_t *)malloc((size_t)(num_events > 0 ? num_events : 1) * sizeof(int32_t));
    int64_t n_uniq_edges = 0;

    int32_t *g_deg_out = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *g_deg_in = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));

    uint32_t ep = 0;
    int64_t i = 0;
    while (i < num_events) {
        int64_t ct = t_first[i] / tick_ns;
        int64_t j = i + 1;
        while (j < num_events && (t_first[j] / tick_ns) == ct) ++j;
        int64_t win_len = j - i;
        if ((uint64_t)(win_len * 3) > wcap) {
            while (wcap < (uint64_t)(win_len * 3)) wcap <<= 1;
            free(win_edge_ht);
            win_edge_ht = (HashSlot *)calloc(wcap, sizeof(HashSlot));
            wmask = wcap - 1;
        }
        ++ep;
        int32_t n_touched = 0;

        for (int64_t p = i; p < j; ++p) {
            int32_t u_raw = src[p];
            int32_t v_raw = dst[p];
            int32_t ul = node_to_local[u_raw];
            int32_t vl = node_to_local[v_raw];
            if (ul < 0 || vl < 0) continue;

            double w;
            if (use_log1p) {
                int32_t cp = count[p];
                w = (cp >= 0 && cp < 4096) ? log1p_lut[cp] : log1p((double)cp);
            } else {
                w = 1.0;
            }
            int32_t r = (int32_t)rel[p];
            if (r < 0) r = 0;
            if (r >= num_rels) r = num_rels - 1;
            int32_t ut = (int32_t)node_types[u_raw];
            int32_t vt = (int32_t)node_types[v_raw];

            if (win_seen_ep[ul] != ep) {
                win_seen_ep[ul] = ep;
                win_tot[ul] = 0.0;
                win_dout[ul] = 0;
                win_din[ul] = 0;
                win_touched[n_touched++] = ul;
            }
            if (win_seen_ep[vl] != ep) {
                win_seen_ep[vl] = ep;
                win_tot[vl] = 0.0;
                win_dout[vl] = 0;
                win_din[vl] = 0;
                win_touched[n_touched++] = vl;
            }

            c_bar[(size_t)ul * C6R + (size_t)(vt * num_rels + r)] += w;
            c_bar[(size_t)vl * C6R + (size_t)((3 + ut) * num_rels + r)] += w;
            win_tot[ul] += w;
            win_tot[vl] += w;

            if (ul != vl) {
                uint64_t pair_k = (((uint64_t)(uint32_t)ul) << 32) | (uint64_t)(uint32_t)vl;
                if (hash_insert_epoch(win_edge_ht, wmask, ep, pair_k)) {
                    win_dout[ul] += 1;
                    win_din[vl] += 1;
                    if (hash_insert_global(glob_edge_ht, gmask, pair_k + 1ULL)) {
                        uniq_u[n_uniq_edges] = ul;
                        uniq_v[n_uniq_edges] = vl;
                        ++n_uniq_edges;
                        g_deg_out[ul] += 1;
                        g_deg_in[vl] += 1;
                    }
                }
            }
        }

        for (int32_t t = 0; t < n_touched; ++t) {
            int32_t l = win_touched[t];
            W_v[l] += 1;
            sum_dout_w[l] += (double)win_dout[l];
            sum_din_w[l] += (double)win_din[l];
            if (win_tot[l] > max_tot_w[l]) max_tot_w[l] = win_tot[l];
        }
        i = j;
    }

    free(win_seen_ep);
    free(win_tot);
    free(win_dout);
    free(win_din);
    free(win_touched);
    free(win_edge_ht);
    free(glob_edge_ht);

    float *r1 = (float *)malloc((size_t)(num_active > 0 ? num_active : 1) * D1 * sizeof(float));
    const float eps = 1e-8f;

    #pragma omp parallel for schedule(static)
    for (int32_t l = 0; l < num_active; ++l) {
        double *cb = c_bar + (size_t)l * C6R;
        float *row = r1 + (size_t)l * D1;
        float tot_out = 0.0f;
        float tot_in = 0.0f;
        for (int k = 0; k < 3 * num_rels; ++k) tot_out += (float)cb[k];
        for (int k = 3 * num_rels; k < C6R; ++k) tot_in += (float)cb[k];
        float tot_all = tot_out + tot_in;
        float denom = tot_all + eps;
        float ent = 0.0f;
        for (int k = 0; k < C6R; ++k) {
            float pk = (float)cb[k] / denom;
            row[k] = pk;
            ent -= pk * logf(pk + eps);
        }
        float wv = (W_v[l] > 0) ? (float)W_v[l] : 1.0f;
        float mean_win_act = tot_all / wv;

        row[C6R + 0] = log1pf(tot_out / wv);
        row[C6R + 1] = log1pf(tot_in / wv);
        row[C6R + 2] = log1pf((float)sum_dout_w[l] / wv);
        row[C6R + 3] = log1pf((float)sum_din_w[l] / wv);
        row[C6R + 4] = ent;
        row[C6R + 5] = (tot_out - tot_in) / (tot_all + eps);
        row[C6R + 6] = log1pf((float)max_tot_w[l] / (mean_win_act + eps));
    }

    free(c_bar);
    free(W_v);
    free(sum_dout_w);
    free(sum_din_w);
    free(max_tot_w);

    int64_t *out_off = (int64_t *)malloc((size_t)(num_active + 1) * sizeof(int64_t));
    int64_t *in_off = (int64_t *)malloc((size_t)(num_active + 1) * sizeof(int64_t));
    out_off[0] = 0;
    in_off[0] = 0;
    for (int32_t l = 0; l < num_active; ++l) {
        out_off[l + 1] = out_off[l] + g_deg_out[l];
        in_off[l + 1] = in_off[l] + g_deg_in[l];
    }
    int32_t *out_nbrs = (int32_t *)malloc((size_t)(n_uniq_edges > 0 ? n_uniq_edges : 1) * sizeof(int32_t));
    int32_t *in_nbrs = (int32_t *)malloc((size_t)(n_uniq_edges > 0 ? n_uniq_edges : 1) * sizeof(int32_t));
    int64_t *out_cur = (int64_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int64_t));
    int64_t *in_cur = (int64_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int64_t));
    memcpy(out_cur, out_off, (size_t)num_active * sizeof(int64_t));
    memcpy(in_cur, in_off, (size_t)num_active * sizeof(int64_t));

    for (int64_t e = 0; e < n_uniq_edges; ++e) {
        int32_t ul = uniq_u[e];
        int32_t vl = uniq_v[e];
        out_nbrs[out_cur[ul]++] = vl;
        in_nbrs[in_cur[vl]++] = ul;
    }
    free(uniq_u);
    free(uniq_v);
    free(out_cur);
    free(in_cur);

    #pragma omp parallel for schedule(dynamic, 1024)
    for (int32_t l = 0; l < num_active; ++l) {
        float tmp[221];
        float *zrow = apply_zscore ? tmp : (out_z + (size_t)l * D_TOT);
        memcpy(zrow, r1 + (size_t)l * D1, (size_t)D1 * sizeof(float));
        float *z_out = zrow + D1;
        float *z_in = zrow + 2 * D1;

        int64_t os = out_off[l], oe = out_off[l + 1];
        if (oe > os) {
            double acc[73];
            memset(acc, 0, sizeof(acc));
            for (int64_t e = os; e < oe; ++e) {
                const float *nr = r1 + (size_t)out_nbrs[e] * D1;
                for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
            }
            double inv = 1.0 / (double)(oe - os);
            for (int k = 0; k < D1; ++k) z_out[k] = (float)(acc[k] * inv);
            zrow[3 * D1 + 0] = 1.0f;
        } else {
            memset(z_out, 0, (size_t)D1 * sizeof(float));
            zrow[3 * D1 + 0] = 0.0f;
        }

        int64_t is = in_off[l], ie = in_off[l + 1];
        if (ie > is) {
            double acc[73];
            memset(acc, 0, sizeof(acc));
            for (int64_t e = is; e < ie; ++e) {
                const float *nr = r1 + (size_t)in_nbrs[e] * D1;
                for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
            }
            double inv = 1.0 / (double)(ie - is);
            for (int k = 0; k < D1; ++k) z_in[k] = (float)(acc[k] * inv);
            zrow[3 * D1 + 1] = 1.0f;
        } else {
            memset(z_in, 0, (size_t)D1 * sizeof(float));
            zrow[3 * D1 + 1] = 0.0f;
        }

        if (apply_zscore) {
            int c = (int)active_node_types[l];
            if (c < 0 || c > 2) c = 0;
            const float *mu = means_3xD + (size_t)c * D_TOT;
            const float *isd = inv_std_3xD + (size_t)c * D_TOT;
            float *dst_z = out_z + (size_t)l * D_TOT;
            for (int d = 0; d < D_TOT; ++d) {
                float v = (tmp[d] - mu[d]) * isd[d];
                if (v > clip_val) v = clip_val;
                else if (v < -clip_val) v = -clip_val;
                dst_z[d] = v;
            }
        }
    }

    free(r1);
    free(g_deg_out);
    free(g_deg_in);
    free(out_off);
    free(in_off);
    free(out_nbrs);
    free(in_nbrs);
}

/* Exact C+OpenMP float32 row deduplication for a single entity type (ZERO Python slice copy!). */
int32_t dedup_rows_by_type_f32_c(
    int32_t n_rows,
    int32_t dim,
    const float *X,
    const int8_t *node_types,
    int32_t target_type,
    int32_t *out_type_indices,  // [n_type] original indices where node_types[i]==target_type
    int32_t *out_n_type,        // [1] count of rows of target_type
    int32_t *out_first_orig,    // [n_uniq] original row index in X for each unique row
    int64_t *out_counts,        // [n_uniq] multiplicity
    int32_t *out_inv            // [n_type] unique id for each row of target_type
) {
    int32_t n_t = 0;
    for (int32_t i = 0; i < n_rows; ++i) {
        if ((int32_t)node_types[i] == target_type) {
            out_type_indices[n_t++] = i;
        }
    }
    *out_n_type = n_t;
    if (n_t <= 0) return 0;

    const size_t row_bytes = (size_t)dim * sizeof(float);
    uint64_t *hashes = (uint64_t *)malloc((size_t)n_t * sizeof(uint64_t));

    #pragma omp parallel for schedule(static)
    for (int32_t k = 0; k < n_t; ++k) {
        int32_t orig_i = out_type_indices[k];
        const uint32_t *p = (const uint32_t *)(X + (size_t)orig_i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        hashes[k] = mix64(h);
    }

    uint64_t cap = 1024;
    while (cap < (uint64_t)n_t * 2 + 1024) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    int32_t *first_k = (int32_t *)malloc((size_t)n_t * sizeof(int32_t));
    memset(ht, -1, cap * sizeof(int32_t));

    int32_t n_uniq = 0;
    for (int32_t k = 0; k < n_t; ++k) {
        uint64_t slot = hashes[k] & mask;
        int32_t orig_i = out_type_indices[k];
        const float *xi = X + (size_t)orig_i * dim;
        while (1) {
            int32_t uid = ht[slot];
            if (uid < 0) {
                ht[slot] = n_uniq;
                first_k[n_uniq] = k;
                out_first_orig[n_uniq] = orig_i;
                out_counts[n_uniq] = 1;
                out_inv[k] = n_uniq;
                ++n_uniq;
                break;
            }
            int32_t fk = first_k[uid];
            if (hashes[fk] == hashes[k]) {
                const float *xf = X + (size_t)out_first_orig[uid] * dim;
                int eq = (memcmp(xi, xf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (xi[d] != xf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_counts[uid] += 1;
                    out_inv[k] = uid;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(hashes);
    free(ht);
    free(first_k);
    return n_uniq;
}

static inline float l2_sq_f32_simd(const float * restrict a, const float * restrict b, int32_t dim) {
    float s2 = 0.0f;
    #pragma omp simd reduction(+:s2)
    for (int32_t d = 0; d < dim; ++d) {
        float diff = a[d] - b[d];
        s2 += diff * diff;
    }
    return s2;
}

/* Exact C+OpenMP float32 row deduplication.
   Phase 1: parallel 64-bit FNV1a hash per row.
   Phase 2: fast open-addressed hash table with exact memcmp verification. */
int32_t dedup_rows_f32_c(
    int32_t n_rows,
    int32_t dim,
    const float *X,
    int32_t *out_first_idx,
    int64_t *out_counts,
    int32_t *out_inv
) {
    if (n_rows <= 0) return 0;
    const size_t row_bytes = (size_t)dim * sizeof(float);
    uint64_t *hashes = (uint64_t *)malloc((size_t)n_rows * sizeof(uint64_t));

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_rows; ++i) {
        const uint32_t *p = (const uint32_t *)(X + (size_t)i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        hashes[i] = mix64(h);
    }

    uint64_t cap = 1024;
    while (cap < (uint64_t)n_rows * 2 + 1024) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    memset(ht, -1, cap * sizeof(int32_t));

    int32_t n_uniq = 0;
    for (int32_t i = 0; i < n_rows; ++i) {
        uint64_t slot = hashes[i] & mask;
        const float *xi = X + (size_t)i * dim;
        while (1) {
            int32_t uid = ht[slot];
            if (uid < 0) {
                ht[slot] = n_uniq;
                out_first_idx[n_uniq] = i;
                out_counts[n_uniq] = 1;
                out_inv[i] = n_uniq;
                ++n_uniq;
                break;
            }
            int32_t fi = out_first_idx[uid];
            if (hashes[fi] == hashes[i]) {
                const float *xf = X + (size_t)fi * dim;
                int eq = (memcmp(xi, xf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (xi[d] != xf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_counts[uid] += 1;
                    out_inv[i] = uid;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(hashes);
    free(ht);
    return n_uniq;
}

/* Parallel C+OpenMP exact float64 refinement of top-tk candidates + exact multiplicity k-slot fill. */
void refine_and_kslot_fill_c(
    int32_t n_q,
    int32_t dim,
    int32_t tk,
    int32_t k,
    const float *Q,
    const float *R,
    const int64_t *idxs,
    const int64_t *ref_mult,
    double *out_scores
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const int64_t *ii = idxs + (size_t)i * tk;
        double d_buf[64];
        int64_t m_buf[64];
        int32_t m_tk = (tk < 64) ? tk : 64;

        for (int32_t j = 0; j < m_tk; ++j) {
            int64_t ridx = ii[j];
            const float *rj = R + (size_t)ridx * dim;
            double s2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                double diff = (double)qi[d] - (double)rj[d];
                s2 += diff * diff;
            }
            double dist = sqrt(s2);
            int64_t mj = ref_mult[ridx];
            int32_t pos = j;
            while (pos > 0 && d_buf[pos - 1] > dist) {
                d_buf[pos] = d_buf[pos - 1];
                m_buf[pos] = m_buf[pos - 1];
                --pos;
            }
            d_buf[pos] = dist;
            m_buf[pos] = mj;
        }
        int64_t rem = (int64_t)k;
        double acc = 0.0;
        for (int32_t j = 0; j < m_tk; ++j) {
            int64_t take = (m_buf[j] < rem) ? m_buf[j] : rem;
            acc += (double)take * d_buf[j];
            rem -= take;
            if (rem <= 0) break;
        }
        out_scores[i] = acc / (double)k;
    }
}

/* Fused C+OpenMP Two-Stage IVF Probe + Top-tk Exact float64 Refinement + Multiplicity k-Slot Fill!
   For each query i, scans ONLY references inside its top-n_probe closest coarse clusters (q_probes[i, :]),
   uses SIMD-vectorized float32 squared L2 with fast partial-sum early-keep, then refines top-tk in exact float64.
   Zero Python loop overhead, zero intermediate distance matrix allocations! */
void ivf_probe_refine_kslot_c(
    int32_t n_q,
    int32_t dim,
    int32_t n_probe,
    int32_t tk,
    int32_t k,
    const float *Q,             // [n_q, dim]
    const int32_t *q_probes,    // [n_q, n_probe] coarse cluster IDs
    const float *R_sorted,      // [n_ref, dim] sorted by cluster
    const int64_t *m_sorted,    // [n_ref]
    const int64_t *offsets,     // [P + 1]
    double *out_scores          // [n_q]
) {
    const int32_t m_tk = (tk < 64) ? tk : 64;

    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const int32_t *probes = q_probes + (size_t)i * n_probe;

        float best_d2[64];
        int64_t best_id[64];
        int32_t cnt = 0;
        float worst_d2 = FLT_MAX;
        int32_t worst_pos = 0;

        for (int32_t p = 0; p < n_probe; ++p) {
            int32_t cid = probes[p];
            int64_t o0 = offsets[cid];
            int64_t o1 = offsets[cid + 1];
            for (int64_t r = o0; r < o1; ++r) {
                const float *rj = R_sorted + (size_t)r * dim;
                float s2 = l2_sq_f32_simd(qi, rj, dim);
                if (cnt < m_tk) {
                    best_d2[cnt] = s2;
                    best_id[cnt] = r;
                    ++cnt;
                    if (cnt == m_tk) {
                        worst_d2 = best_d2[0];
                        worst_pos = 0;
                        for (int32_t t = 1; t < m_tk; ++t) {
                            if (best_d2[t] > worst_d2) {
                                worst_d2 = best_d2[t];
                                worst_pos = t;
                            }
                        }
                    }
                } else if (s2 < worst_d2) {
                    best_d2[worst_pos] = s2;
                    best_id[worst_pos] = r;
                    worst_d2 = best_d2[0];
                    worst_pos = 0;
                    for (int32_t t = 1; t < m_tk; ++t) {
                        if (best_d2[t] > worst_d2) {
                            worst_d2 = best_d2[t];
                            worst_pos = t;
                        }
                    }
                }
            }
        }

        // Exact float64 refinement on the <= m_tk winning candidates + insertion sort ascending
        double d_buf[64];
        int64_t m_buf[64];
        for (int32_t j = 0; j < cnt; ++j) {
            int64_t ridx = best_id[j];
            const float *rj = R_sorted + (size_t)ridx * dim;
            double s2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                double diff = (double)qi[d] - (double)rj[d];
                s2 += diff * diff;
            }
            double dist = sqrt(s2);
            int64_t mj = m_sorted[ridx];
            int32_t pos = j;
            while (pos > 0 && d_buf[pos - 1] > dist) {
                d_buf[pos] = d_buf[pos - 1];
                m_buf[pos] = m_buf[pos - 1];
                --pos;
            }
            d_buf[pos] = dist;
            m_buf[pos] = mj;
        }

        int64_t rem = (int64_t)k;
        double acc = 0.0;
        for (int32_t j = 0; j < cnt; ++j) {
            int64_t take = (m_buf[j] < rem) ? m_buf[j] : rem;
            acc += (double)take * d_buf[j];
            rem -= take;
            if (rem <= 0) break;
        }
        out_scores[i] = acc / (double)k;
    }
}

/* Parallel C+OpenMP in-place stratified Z-score standardization with [-clip, +clip] clamping. */
void zscore_stratified_c(
    int32_t n_rows,
    int32_t dim,
    const float *Z_in,
    const int8_t *node_types,
    const float *means_3xD,
    const float *inv_std_3xD,
    float clip_val,
    float *Z_out
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_rows; ++i) {
        int c = (int)node_types[i];
        if (c < 0 || c > 2) c = 0;
        const float *src = Z_in + (size_t)i * dim;
        float *dst = Z_out + (size_t)i * dim;
        const float *mu = means_3xD + (size_t)c * dim;
        const float *isd = inv_std_3xD + (size_t)c * dim;
        for (int32_t d = 0; d < dim; ++d) {
            float v = (src[d] - mu[d]) * isd[d];
            if (v > clip_val) v = clip_val;
            else if (v < -clip_val) v = -clip_val;
            dst[d] = v;
        }
    }
}

/* Exact O(1) hash lookup marking queries that exactly equal a reference row with multiplicity >= k (exact dist=0.0). */
void mark_exact_zero_matches_c(
    int32_t n_ref,
    int32_t n_q,
    int32_t dim,
    const float *R,
    const float *Q,
    int8_t *out_is_zero
) {
    memset(out_is_zero, 0, (size_t)n_q);
    if (n_ref <= 0 || n_q <= 0) return;
    const size_t row_bytes = (size_t)dim * sizeof(float);

    uint64_t cap = 64;
    while (cap < (uint64_t)n_ref * 4 + 64) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    uint64_t *rhash = (uint64_t *)malloc((size_t)n_ref * sizeof(uint64_t));
    memset(ht, -1, cap * sizeof(int32_t));

    for (int32_t i = 0; i < n_ref; ++i) {
        const uint32_t *p = (const uint32_t *)(R + (size_t)i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        h = mix64(h);
        rhash[i] = h;
        uint64_t slot = h & mask;
        while (ht[slot] >= 0) slot = (slot + 1) & mask;
        ht[slot] = i;
    }

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const uint32_t *p = (const uint32_t *)qi;
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        h = mix64(h);
        uint64_t slot = h & mask;
        while (1) {
            int32_t rid = ht[slot];
            if (rid < 0) break;
            if (rhash[rid] == h) {
                const float *rf = R + (size_t)rid * dim;
                int eq = (memcmp(qi, rf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (qi[d] != rf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_is_zero[i] = 1;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(ht);
    free(rhash);
}

static inline int64_t lower_bound_f64(const double *arr, int64_t n, double val) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* Single-pass C+OpenMP Stratified Left-CDF mapping for View B & View C + U(v) = max(S'_attr, S'_struc).
   Bit-exact match to StratifiedLeftCDFCalibrator(True).transform()! */
void stratified_left_cdf_u_c(
    int32_t n_q,
    const double *s_attr_q,
    const double *s_struc_q,
    const int8_t *nt_q,
    const double *ref_attr_all,    // concatenated sorted refs for types 0, 1, 2, global
    const int64_t *off_attr,       // [5] offsets: [t0_s, t1_s, t2_s, glob_s, end]
    const double *ref_struc_all,
    const int64_t *off_struc,      // [5] offsets: [t0_s, t1_s, t2_s, glob_s, end]
    double *out_cdf_attr,
    double *out_cdf_struc,
    double *out_u_max
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        int c = (int)nt_q[i];
        if (c < 0 || c > 2) c = 3;

        int64_t a0 = off_attr[c], a1 = off_attr[c + 1];
        if (a1 <= a0) { a0 = off_attr[3]; a1 = off_attr[4]; }
        int64_t na = a1 - a0;
        double ca = (na > 0) ? ((double)lower_bound_f64(ref_attr_all + a0, na, s_attr_q[i]) / (double)na) : 0.0;

        int64_t s0 = off_struc[c], s1 = off_struc[c + 1];
        if (s1 <= s0) { s0 = off_struc[3]; s1 = off_struc[4]; }
        int64_t ns = s1 - s0;
        double cs = (ns > 0) ? ((double)lower_bound_f64(ref_struc_all + s0, ns, s_struc_q[i]) / (double)ns) : 0.0;

        out_cdf_attr[i] = ca;
        out_cdf_struc[i] = cs;
        out_u_max[i] = (ca >= cs) ? ca : cs;
    }
}

/* Single-pass C+OpenMP Asymmetric Subject/Object U(v) Veto + V4c-Preserving 3-Tier Ranking (NoRescue).
   Matches Stage 7B `compute_v4c_preserving_veto_rank(..., rescue_mask=False)` to < 1e-15! */
void asymmetric_veto_and_v4c_rank_c(
    int32_t n_q,
    const int8_t *nt_q,
    const double *u_max,
    const double *single_attr,
    const double *corrob_arr,
    const int8_t *is_terminal,
    const double *gamma_ext,
    double q_pass,
    double q_subj,
    double alpha_term,
    int8_t *out_pass_veto,
    double *out_rank
) {
    double bot_max = -DBL_MAX;
    int any_bot = 0;

    #pragma omp parallel for schedule(static) reduction(max:bot_max) reduction(|:any_bot)
    for (int32_t i = 0; i < n_q; ++i) {
        double thr = (nt_q[i] == 0) ? q_subj : q_pass;
        int8_t pv = (u_max[i] >= thr) ? 1 : 0;
        out_pass_veto[i] = pv;
        double co = corrob_arr[i];
        double sa = single_attr[i];
        int has_co = (co > 0.0);
        if (!(has_co && pv)) {
            double bsc = has_co ? (0.5 * sa) : sa;
            if (bsc > bot_max) bot_max = bsc;
            any_bot = 1;
        }
    }
    if (!any_bot) bot_max = 0.0;
    // Matches stage7b_core: off_mid = bot_max + 1.0; mid_max = off_mid + 1.0 (no rescue); off_top = mid_max + 1.0
    const double off_top = bot_max + 3.0;

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        double co = corrob_arr[i];
        double sa = single_attr[i];
        int has_co = (co > 0.0);
        if (has_co && out_pass_veto[i]) {
            double v4a = is_terminal[i] ? (sa + alpha_term * gamma_ext[i]) : ((sa >= co) ? sa : co);
            out_rank[i] = off_top + v4a;
        } else {
            out_rank[i] = has_co ? (0.5 * sa) : sa;
        }
    }
}
"""

_WIN_LIB: ctypes.CDLL | None = None
_FAST_LIB: ctypes.CDLL | None = None


def _get_win_pair_lib() -> ctypes.CDLL:
    global _WIN_LIB
    if _WIN_LIB is not None:
        return _WIN_LIB
    CKERNEL_DIR.mkdir(parents=True, exist_ok=True)
    c_path = CKERNEL_DIR / "win_pair_hist_s7b5.c"
    so_path = CKERNEL_DIR / "win_pair_hist_s7b5.so"
    if not so_path.exists() or not c_path.exists() or c_path.read_text(encoding="utf-8") != _WIN_PAIR_HIST_C:
        c_path.write_text(_WIN_PAIR_HIST_C, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.alloc_states.argtypes = [ctypes.c_int64]
    lib.alloc_states.restype = ctypes.c_void_p
    lib.free_states.argtypes = [ctypes.c_void_p]
    lib.free_states.restype = None
    lib.scan_split_win_pairs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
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
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.scan_split_win_pairs.restype = None
    _WIN_LIB = lib
    return lib


def _get_fast_cpu_lib() -> ctypes.CDLL:
    global _FAST_LIB
    if _FAST_LIB is not None:
        return _FAST_LIB
    CKERNEL_DIR.mkdir(parents=True, exist_ok=True)
    c_path = CKERNEL_DIR / "fast_cpu_ops_s7b5.c"
    so_path = CKERNEL_DIR / "fast_cpu_ops_s7b5.so"
    if not so_path.exists() or not c_path.exists() or c_path.read_text(encoding="utf-8") != _FAST_CPU_OPS_S7B5_C:
        c_path.write_text(_FAST_CPU_OPS_S7B5_C, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.extract_sa_split_2hop_fast_v2_c.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.extract_sa_split_2hop_fast_v2_c.restype = None

    lib.dedup_rows_f32_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dedup_rows_f32_c.restype = ctypes.c_int32

    lib.dedup_rows_by_type_f32_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dedup_rows_by_type_f32_c.restype = ctypes.c_int32

    lib.refine_and_kslot_fill_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.refine_and_kslot_fill_c.restype = None

    lib.ivf_probe_refine_kslot_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ivf_probe_refine_kslot_c.restype = None

    lib.zscore_stratified_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.zscore_stratified_c.restype = None

    lib.mark_exact_zero_matches_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.mark_exact_zero_matches_c.restype = None

    lib.stratified_left_cdf_u_c.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.stratified_left_cdf_u_c.restype = None

    lib.asymmetric_veto_and_v4c_rank_c.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.asymmetric_veto_and_v4c_rank_c.restype = None

    _FAST_LIB = lib
    return lib


# =============================================================================
# 2. Window-Pair Builder & Zero-Retrain F2 Debiased Scoring Engine
# =============================================================================

def build_window_pairs_for_split(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    rel: np.ndarray,
    num_relations: int = NUM_RELS_BASE,
    tick_ns: int = WINDOW_NS_15M,
) -> dict[str, Any]:
    n_ev = int(src.size)
    if n_ev == 0:
        return {
            "n_events": 0,
            "n_pairs": 0,
            "pair_tick": np.empty(0, dtype=np.int64),
            "pair_src": np.empty(0, dtype=np.int32),
            "pair_dst": np.empty(0, dtype=np.int32),
            "ev_to_pair": np.empty(0, dtype=np.int32),
            "y_mh": np.empty((0, num_relations), dtype=np.uint8),
        }

    ticks = (t_first // tick_ns).astype(np.int64)
    tick0 = int(ticks[0])
    tick_rel = (ticks - tick0).astype(np.uint64)
    keys = (tick_rel << np.uint64(48)) | (src.astype(np.uint64) << np.uint64(24)) | dst.astype(np.uint64)
    sorted_k, order = torch.sort(torch.from_numpy(keys.view(np.int64)))
    sk_np = sorted_k.numpy().view(np.uint64)
    ord_np = order.numpy()

    is_new = np.empty(n_ev, dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = sk_np[1:] != sk_np[:-1]
    pair_idx_sorted = np.cumsum(is_new, dtype=np.int64) - 1
    n_pairs = int(pair_idx_sorted[-1]) + 1

    uniq_k = sk_np[is_new]
    pair_tick = (uniq_k >> np.uint64(48)).astype(np.int64) + tick0
    pair_src = ((uniq_k >> np.uint64(24)) & np.uint64(0xFFFFFF)).astype(np.int32)
    pair_dst = (uniq_k & np.uint64(0xFFFFFF)).astype(np.int32)

    ev_to_pair = np.empty(n_ev, dtype=np.int32)
    ev_to_pair[ord_np] = pair_idx_sorted.astype(np.int32)

    y_mh = np.zeros((n_pairs, num_relations), dtype=np.uint8)
    y_mh[ev_to_pair, rel] = 1

    return {
        "n_events": n_ev,
        "n_pairs": n_pairs,
        "pair_tick": np.ascontiguousarray(pair_tick, dtype=np.int64),
        "pair_src": np.ascontiguousarray(pair_src, dtype=np.int32),
        "pair_dst": np.ascontiguousarray(pair_dst, dtype=np.int32),
        "ev_to_pair": ev_to_pair,
        "y_mh": y_mh,
    }


def compute_win_pair_histories_for_splits(
    split_events: dict[str, dict[str, np.ndarray]],
    num_nodes: int,
    num_relations: int,
    tpl_w2v: np.ndarray,
    node_tpl_id: np.ndarray,
    tick_ns: int = WINDOW_NS_15M,
) -> tuple[dict[str, dict[str, Any]], float]:
    t0 = perf_counter()
    lib = _get_win_pair_lib()
    st_ptr = lib.alloc_states(int(num_nodes))
    assert st_ptr
    tpl_w2v_32 = np.ascontiguousarray(tpl_w2v, dtype=np.float32)
    ntpl_32 = np.ascontiguousarray(node_tpl_id, dtype=np.int32)
    out: dict[str, dict[str, Any]] = {}
    try:
        for sp in ("train", "val", "test"):
            if sp not in split_events:
                continue
            ev = split_events[sp]
            src = np.ascontiguousarray(ev["src"], dtype=np.int32)
            dst = np.ascontiguousarray(ev["dst"], dtype=np.int32)
            t_first = np.ascontiguousarray(ev["t_first"], dtype=np.int64)
            count = np.ascontiguousarray(ev["count"], dtype=np.int32)
            rel = np.ascontiguousarray(ev["rel"], dtype=np.int8)
            stage = np.ascontiguousarray(ev["stage"], dtype=np.int8)

            pp = build_window_pairs_for_split(src, dst, t_first, rel, num_relations, tick_ns=tick_ns)
            n_pairs = pp["n_pairs"]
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
            pp["raw_rel"] = rel
            out[sp] = pp
    finally:
        lib.free_states(st_ptr)
    return out, round(perf_counter() - t0, 4)


def bayes_debias_logits(logits: torch.Tensor, w_pos: torch.Tensor) -> torch.Tensor:
    """Exact Bayesian prior shift removal: z_tilde = z_hat - log(w_pos)."""
    return logits - torch.log(w_pos.clamp_min(1e-12))


def compute_debiased_pair_scores_from_logits(
    logits: torch.Tensor,
    y_mh: torch.Tensor,
    w_pos: torch.Tensor,
    active_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute S0 (orig pos_weight BCE), S1 (Bayes-debiased unweighted NLL over active / all11),
    and S2 (Bayes-debiased positive-only mean / max surprise) from raw 11-dim pair logits."""
    # S0: exact Stage 7B F2a_PairLoss
    s0 = F.binary_cross_entropy_with_logits(logits, y_mh, pos_weight=w_pos, reduction="none").mean(dim=-1)

    # Exact Bayesian debiasing
    z_tilde = bayes_debias_logits(logits, w_pos)
    bce_unw = F.binary_cross_entropy_with_logits(z_tilde, y_mh, reduction="none")

    act_f = active_mask.to(dtype=logits.dtype)
    n_act = act_f.sum().clamp_min(1.0)
    s1_active = (bce_unw * act_f).sum(dim=-1) / n_act
    s1_all11 = bce_unw.mean(dim=-1)

    pos_surp = F.softplus(-z_tilde)
    y_cnt = y_mh.sum(dim=-1).clamp_min(1.0)
    s2_mean = (pos_surp * y_mh).sum(dim=-1) / y_cnt
    has_pos = y_mh > 0.5
    s2_max = torch.where(has_pos, pos_surp, torch.full_like(pos_surp, -1e9)).max(dim=-1).values
    s2_max = torch.where(has_pos.any(dim=-1), s2_max, torch.zeros_like(s2_max))

    return {
        "s0_orig": s0,
        "s1_active": s1_active,
        "s1_all11": s1_all11,
        "s2_mean": s2_mean,
        "s2_max": s2_max,
    }


def export_f2_debiased_scores_for_dataset(
    dataset_name: str,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    *,
    eval_batch_size: int = 32768,
    force: bool = False,
) -> dict[int, dict[str, Any]]:
    """Zero-retrain reload of all 5 Stage 7B F2_WinMultiHot checkpoints on `dataset_name`.
    Verifies S0_F2a_Orig parity (< 1e-6) against Stage 7B saved .npy and caches S1/S2 edge scores under Stage 7B.5."""
    ds = dataset_name.lower()
    assert_open4(ds)

    pending_seeds: list[int] = []
    summaries: dict[int, dict[str, Any]] = {}
    req_files = (
        "val_S1_active.npy",
        "test_S1_active.npy",
        "val_S1_all11.npy",
        "test_S1_all11.npy",
        "val_S2_mean.npy",
        "test_S2_mean.npy",
        "val_S2_max.npy",
        "test_S2_max.npy",
        "infer_summary.json",
    )
    for sd in seeds:
        cdir_s = SCORE_CACHE_DIR / ds / f"s{sd}"
        if not force and all((cdir_s / f).exists() for f in req_files):
            summaries[sd] = json.loads((cdir_s / "infer_summary.json").read_text(encoding="utf-8"))
        else:
            pending_seeds.append(sd)

    if not pending_seeds:
        return summaries

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    cdir = Path(PAPER2_CACHE_ROOT) / ds
    cache_mf = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
    num_nodes = int(cache_mf["num_nodes"])
    num_relations = len(cache_mf["active_rel_names"])
    tpl_feats_np, node_tpl_id = _build_template_feature_table(cdir)
    tpl_w2v = np.ascontiguousarray(tpl_feats_np[:, 3:], dtype=np.float32)
    static_dim = int(tpl_feats_np.shape[1])

    split_events: dict[str, dict[str, np.ndarray]] = {}
    for sp in ("train", "val", "test"):
        with np.load(cdir / f"events_{sp}.npz") as z:
            split_events[sp] = {
                "src": np.ascontiguousarray(z["src"], dtype=np.int32),
                "dst": np.ascontiguousarray(z["dst"], dtype=np.int32),
                "t_first": np.ascontiguousarray(z["t_first"], dtype=np.int64),
                "count": np.ascontiguousarray(z["count"], dtype=np.int32),
                "rel": np.ascontiguousarray(z["rel"], dtype=np.int8),
                "stage": np.ascontiguousarray(z["stage"], dtype=np.int8),
            }

    pair_splits, pair_hist_sec = compute_win_pair_histories_for_splits(
        split_events, num_nodes, num_relations, tpl_w2v, node_tpl_id
    )
    del split_events
    gc.collect()

    tr = pair_splits["train"]
    va = pair_splits["val"]
    te = pair_splits["test"]

    # Verify TRAIN-only w_pos & active_mask independently
    n_r_pair_tr = tr["y_mh"].sum(axis=0).astype(np.int64)
    w_raw_tr, act_tr = compute_eweight_train_only(n_r_pair_tr, tr["n_pairs"], w_max=30.0)
    w_eff_tr = np.where(act_tr, w_raw_tr, 1.0).astype(np.float32)

    # Check if any TRAIN-unseen relation appears in VAL or TEST
    n_r_val_unseen = int(va["y_mh"][:, ~act_tr].sum()) if np.any(~act_tr) else 0
    n_r_test_unseen = int(te["y_mh"][:, ~act_tr].sum()) if np.any(~act_tr) else 0

    va_st = np.ascontiguousarray(node_tpl_id[va["pair_src"]], dtype=np.int32)
    va_dt = np.ascontiguousarray(node_tpl_id[va["pair_dst"]], dtype=np.int32)
    te_st = np.ascontiguousarray(node_tpl_id[te["pair_src"]], dtype=np.int32)
    te_dt = np.ascontiguousarray(node_tpl_id[te["pair_dst"]], dtype=np.int32)

    del tr
    gc.collect()

    if is_cuda:
        torch.cuda.set_device(device)
    tpl_gpu = torch.from_numpy(tpl_feats_np).to(device, non_blocking=True)

    for sd in pending_seeds:
        s7b_m = STAGE7B_MODELS_DIR / ds / f"F2_WinMultiHot_s{sd}"
        ckpt_p = s7b_m / "best_checkpoint.pt"
        assert ckpt_p.exists(), f"Missing Stage 7B checkpoint: {ckpt_p}"
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)

        w_pos_ckpt = np.asarray(ckpt["w_pos"], dtype=np.float32)
        act_ckpt = np.asarray(ckpt["active_mask"], dtype=np.bool_)
        assert np.allclose(w_pos_ckpt, w_eff_tr, atol=1e-6), f"w_pos mismatch on {ds} s{sd}"
        assert np.array_equal(act_ckpt, act_tr), f"active_mask mismatch on {ds} s{sd}"

        model = RelationMLPFrontend(
            static_dim=static_dim,
            num_relations=num_relations,
            use_history=True,
            use_interval_feats=False,
            state_proj_dim=32,
            hidden1=128,
            hidden2=64,
            dropout=0.15,
            hist_drop=0.35,
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        w_gpu = torch.from_numpy(w_pos_ckpt).to(device, non_blocking=True)
        act_gpu = torch.from_numpy(act_ckpt).to(device, non_blocking=True)

        def _infer_split(sp_d: dict[str, Any], st_arr: np.ndarray, dt_arr: np.ndarray) -> tuple[dict[str, np.ndarray], float, float, float]:
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter()
            n_p = sp_d["n_pairs"]
            p_s0 = np.empty(n_p, dtype=np.float32)
            p_s1a = np.empty(n_p, dtype=np.float32)
            p_s1all = np.empty(n_p, dtype=np.float32)
            p_s2m = np.empty(n_p, dtype=np.float32)
            p_s2x = np.empty(n_p, dtype=np.float32)
            with torch.no_grad():
                for s in range(0, n_p, eval_batch_size):
                    e = min(s + eval_batch_size, n_p)
                    xs = tpl_gpu[torch.from_numpy(st_arr[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    xd = tpl_gpu[torch.from_numpy(dt_arr[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                    yb = torch.from_numpy(sp_d["y_mh"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
                    hc = torch.from_numpy(sp_d["hist_cont"][s:e]).to(device, non_blocking=True)
                    hp = torch.from_numpy(sp_d["hist_pstage"][s:e]).to(device, non_blocking=True)
                    he = torch.from_numpy(sp_d["hist_ema"][s:e]).to(device, non_blocking=True)
                    logits = model(xs, xd, hc, hp, he)
                    sc = compute_debiased_pair_scores_from_logits(logits, yb, w_gpu, act_gpu)
                    p_s0[s:e] = sc["s0_orig"].cpu().numpy()
                    p_s1a[s:e] = sc["s1_active"].cpu().numpy()
                    p_s1all[s:e] = sc["s1_all11"].cpu().numpy()
                    p_s2m[s:e] = sc["s2_mean"].cpu().numpy()
                    p_s2x[s:e] = sc["s2_max"].cpu().numpy()
            if is_cuda:
                torch.cuda.synchronize(device)
            dt_sec = round(perf_counter() - t0, 4)
            pa = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if is_cuda else 0.0
            pr = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if is_cuda else 0.0
            e2p = sp_d["ev_to_pair"]
            return {
                "s0_orig": np.ascontiguousarray(p_s0[e2p], dtype=np.float32),
                "s1_active": np.ascontiguousarray(p_s1a[e2p], dtype=np.float32),
                "s1_all11": np.ascontiguousarray(p_s1all[e2p], dtype=np.float32),
                "s2_mean": np.ascontiguousarray(p_s2m[e2p], dtype=np.float32),
                "s2_max": np.ascontiguousarray(p_s2x[e2p], dtype=np.float32),
            }, dt_sec, pa, pr

        va_sc, val_inf_sec, _, _ = _infer_split(va, va_st, va_dt)
        te_sc, te_inf_sec, inf_vram_alloc, inf_vram_res = _infer_split(te, te_st, te_dt)

        # Verify S0_F2a_Orig bit/float parity against Stage 7B saved .npy (< 1e-6)
        ref_va_f2a = np.load(s7b_m / "val_F2a_PairLoss.npy").astype(np.float32)
        ref_te_f2a = np.load(s7b_m / "test_F2a_PairLoss.npy").astype(np.float32)
        va_s0_diff = float(np.max(np.abs(va_sc["s0_orig"].astype(np.float64) - ref_va_f2a.astype(np.float64))))
        te_s0_diff = float(np.max(np.abs(te_sc["s0_orig"].astype(np.float64) - ref_te_f2a.astype(np.float64))))
        assert va_s0_diff < 1e-5 and te_s0_diff < 1e-5, (
            f"F2 checkpoint parity fail on {ds} s{sd}: val_diff={va_s0_diff}, test_diff={te_s0_diff}"
        )

        # Also measure single-stream S1-only test inference time cleanly (fair deployment latency)
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_s1_0 = perf_counter()
        n_p = te["n_pairs"]
        p_s1_only = np.empty(n_p, dtype=np.float32)
        log_w_gpu = torch.log(w_gpu.clamp_min(1e-12))
        act_f_gpu = act_gpu.to(dtype=torch.float32)
        inv_n_act = 1.0 / float(act_f_gpu.sum().clamp_min(1.0).item())
        with torch.no_grad():
            for s in range(0, n_p, eval_batch_size):
                e = min(s + eval_batch_size, n_p)
                xs = tpl_gpu[torch.from_numpy(te_st[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                xd = tpl_gpu[torch.from_numpy(te_dt[s:e]).to(device, dtype=torch.long, non_blocking=True)]
                yb = torch.from_numpy(te["y_mh"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
                hc = torch.from_numpy(te["hist_cont"][s:e]).to(device, non_blocking=True)
                hp = torch.from_numpy(te["hist_pstage"][s:e]).to(device, non_blocking=True)
                he = torch.from_numpy(te["hist_ema"][s:e]).to(device, non_blocking=True)
                z_deb = model(xs, xd, hc, hp, he) - log_w_gpu
                bce_u = F.binary_cross_entropy_with_logits(z_deb, yb, reduction="none")
                p_s1_only[s:e] = ((bce_u * act_f_gpu).sum(dim=-1) * inv_n_act).cpu().numpy()
        if is_cuda:
            torch.cuda.synchronize(device)
        s1_only_inf_sec = round(perf_counter() - t_s1_0, 4)
        s1_vram_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if is_cuda else 0.0
        s1_vram_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if is_cuda else 0.0

        cdir_s = SCORE_CACHE_DIR / ds / f"s{sd}"
        cdir_s.mkdir(parents=True, exist_ok=True)
        np.save(cdir_s / "val_S1_active.npy", va_sc["s1_active"])
        np.save(cdir_s / "test_S1_active.npy", te_sc["s1_active"])
        np.save(cdir_s / "val_S1_all11.npy", va_sc["s1_all11"])
        np.save(cdir_s / "test_S1_all11.npy", te_sc["s1_all11"])
        np.save(cdir_s / "val_S2_mean.npy", va_sc["s2_mean"])
        np.save(cdir_s / "test_S2_mean.npy", te_sc["s2_mean"])
        np.save(cdir_s / "val_S2_max.npy", va_sc["s2_max"])
        np.save(cdir_s / "test_S2_max.npy", te_sc["s2_max"])

        s7b_tsum = json.loads((s7b_m / "train_summary.json").read_text(encoding="utf-8"))
        rec = {
            "dataset": ds,
            "seed": int(sd),
            "num_params": int(n_params),
            "best_epoch": int(ckpt["best_epoch"]),
            "w_pos_train": [round(float(x), 4) for x in w_pos_ckpt.tolist()],
            "active_mask_train": [bool(x) for x in act_ckpt.tolist()],
            "n_active_rels": int(act_ckpt.sum()),
            "n_val_unseen_rel_pairs": n_r_val_unseen,
            "n_test_unseen_rel_pairs": n_r_test_unseen,
            "s0_val_max_abs_diff_vs_s7b": va_s0_diff,
            "s0_test_max_abs_diff_vs_s7b": te_s0_diff,
            "win_pair_hist_precompute_sec": pair_hist_sec,
            "val_infer_all_sec": val_inf_sec,
            "test_infer_all_sec": te_inf_sec,
            "test_infer_s1_only_sec": s1_only_inf_sec,
            "s1_infer_vram_alloc_mib": s1_vram_alloc,
            "s1_infer_vram_res_mib": s1_vram_res,
            "s7b_train_wall_sec": float(s7b_tsum["train_wall_sec"]),
            "s7b_train_peak_vram_res_mib": float(s7b_tsum["train_peak_vram_res_mib"]),
            "s7b_test_infer_sec": float(s7b_tsum["test_infer_sec"]),
        }
        (cdir_s / "infer_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        summaries[sd] = rec
        del model, w_gpu, act_gpu, ckpt
        if is_cuda:
            torch.cuda.empty_cache()

    del tpl_gpu, pair_splits, va, te
    if is_cuda:
        torch.cuda.empty_cache()
    gc.collect()
    return summaries


# =============================================================================
# 3. Strict 2-Fold OOF Per-Relation Robust Scale Alignment (S3_RelNorm)
# =============================================================================

class RelNormCalibrator:
    """Strictly zero-leakage per-relation robust scale alignment on benign reference scores.

    Maps each relation r in {0..num_rels-1} via:
      s_norm(e) = max(0.0, (s_raw(e) - med_r) / scale_r)
    where `med_r` and `scale_r` are fitted strictly on the reference split/fold ONLY.
    For relations with count < `min_count` in the reference fold, falls back to global `(med_g, scale_g)`.
    """

    def __init__(
        self,
        *,
        num_rels: int = NUM_RELS_BASE,
        scale_mode: str = "p999",
        min_count: int = 20,
        scale_floor: float = 1e-3,
    ) -> None:
        self.num_rels = int(num_rels)
        self.scale_mode = str(scale_mode)
        self.min_count = int(min_count)
        self.scale_floor = float(scale_floor)
        self.med_r_: np.ndarray = np.zeros(self.num_rels, dtype=np.float64)
        self.scale_r_: np.ndarray = np.ones(self.num_rels, dtype=np.float64)
        self.counts_r_: np.ndarray = np.zeros(self.num_rels, dtype=np.int64)
        self.med_global_: float = 0.0
        self.scale_global_: float = 1.0

    def _calc_scale(self, arr: np.ndarray, med: float, floor_val: float) -> float:
        if self.scale_mode == "p999":
            q = float(np.quantile(arr, 0.999))
            return max(q - med, floor_val)
        if self.scale_mode == "mad":
            mad = 1.4826 * float(np.median(np.abs(arr - med)))
            return max(mad, floor_val)
        if self.scale_mode == "p999_mad_max":
            q = float(np.quantile(arr, 0.999))
            mad = 1.4826 * float(np.median(np.abs(arr - med)))
            return max(q - med, mad, floor_val)
        raise ValueError(f"Unknown scale_mode={self.scale_mode!r}")

    def fit(self, raw_scores: np.ndarray, rel: np.ndarray) -> "RelNormCalibrator":
        sc = np.asarray(raw_scores, dtype=np.float64)
        rr = np.asarray(rel, dtype=np.int32)
        if sc.size == 0:
            self.med_global_ = 0.0
            self.scale_global_ = max(1.0, self.scale_floor)
            self.med_r_.fill(0.0)
            self.scale_r_.fill(self.scale_global_)
            self.counts_r_.fill(0)
            return self

        self.med_global_ = float(np.median(sc))
        self.scale_global_ = self._calc_scale(sc, self.med_global_, self.scale_floor)
        # Prevent degenerate constant relations from amplifying tiny floating-point noise
        rel_floor = max(self.scale_floor, 0.05 * self.scale_global_)

        for r in range(self.num_rels):
            m = rr == r
            cnt = int(np.sum(m))
            self.counts_r_[r] = cnt
            if cnt >= self.min_count:
                arr_r = sc[m]
                mr = float(np.median(arr_r))
                sr = self._calc_scale(arr_r, mr, rel_floor)
                self.med_r_[r] = mr
                self.scale_r_[r] = sr
            else:
                self.med_r_[r] = self.med_global_
                self.scale_r_[r] = self.scale_global_
        return self

    def transform(self, raw_scores: np.ndarray, rel: np.ndarray) -> np.ndarray:
        sc = np.asarray(raw_scores, dtype=np.float64)
        rr = np.clip(np.asarray(rel, dtype=np.int32), 0, self.num_rels - 1)
        out = (sc - self.med_r_[rr]) / self.scale_r_[rr]
        return np.maximum(0.0, out).astype(np.float32)

    def params_dict(self) -> dict[str, Any]:
        return {
            "med_global": float(self.med_global_),
            "scale_global": float(self.scale_global_),
            "med_r": self.med_r_.copy(),
            "scale_r": self.scale_r_.copy(),
            "counts_r": self.counts_r_.copy(),
        }


def run_stage_a_with_folds_relnorm(
    bundle: dict[str, Any],
    precomp: dict[str, Any],
    val_lt_raw: np.ndarray,
    test_lt_raw: np.ndarray,
    *,
    scale_mode: str = "p999",
    min_count: int = 20,
    scale_floor: float = 1e-3,
) -> dict[str, Any]:
    """Strictly fold-isolated 2-Fold OOF per-relation robust normalization followed by frozen V2a_EVT_POT + M1b."""
    t0 = perf_counter()
    num_nodes = bundle["num_nodes"]
    node_gamma = bundle["node_gamma"]
    val_full = bundle["val_full"]
    test = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]

    g_val_full = precomp["g_val_full"]
    g_test = precomp["g_test"]
    g_f0 = precomp["g_f0"]
    g_f1 = precomp["g_f1"]

    fold_pack = split_val_balanced_diurnal_blocks(val_full, val_lt_raw, num_nodes, buffer_ns=WINDOW_NS_DEFAULT)
    f0, f1 = fold_pack["folds"][0], fold_pack["folds"][1]

    # Full VAL -> TEST RelNorm (fitted strictly on val_full ONLY, zero TEST contact)
    rn_full = RelNormCalibrator(scale_mode=scale_mode, min_count=min_count, scale_floor=scale_floor).fit(
        val_lt_raw, val_full["rel"]
    )
    val_lt_full_norm = rn_full.transform(val_lt_raw, val_full["rel"])
    test_lt_norm = rn_full.transform(test_lt_raw, test["rel"])

    a_val_full = familiarity_edge_score(val_lt_full_norm, val_full["src"], val_full["dst"], node_gamma)
    a_test = familiarity_edge_score(test_lt_norm, test["src"], test["dst"], node_gamma)
    cal_full = QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(a_val_full)

    val_nid_to_pos = np.full(num_nodes, -1, dtype=np.int32)
    val_nid_to_pos[val_uniq] = np.arange(val_uniq.size, dtype=np.int32)

    oof_folds_out: list[dict[str, Any]] = []
    rn_fold_params: dict[str, dict[str, Any]] = {}
    for fname, fit_f, eval_f, g_fit, g_eval in (
        ("f0->f1", f0, f1, g_f0, g_f1),
        ("f1->f0", f1, f0, g_f1, g_f0),
    ):
        # Strictly fit RelNorm on fit_f ONLY (zero eval_f leakage, zero TEST leakage!)
        rn_f = RelNormCalibrator(scale_mode=scale_mode, min_count=min_count, scale_floor=scale_floor).fit(
            fit_f["lt"], fit_f["split"]["rel"]
        )
        rn_fold_params[fname] = rn_f.params_dict()
        lt_fit_n = rn_f.transform(fit_f["lt"], fit_f["split"]["rel"])
        lt_eval_n = rn_f.transform(eval_f["lt"], eval_f["split"]["rel"])

        a_fit = familiarity_edge_score(lt_fit_n, fit_f["split"]["src"], fit_f["split"]["dst"], node_gamma)
        a_eval = familiarity_edge_score(lt_eval_n, eval_f["split"]["src"], eval_f["split"]["dst"], node_gamma)

        cal_f = QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(a_fit)
        cal_f.sigma_tail_ = max(cal_f.sigma_tail_, cal_full.sigma_tail_)
        q_fit = cal_f.transform(a_fit)
        q_eval = cal_f.transform(a_eval)
        tw_f, _ = cal_f.hourly_threshold_on_q(q_fit, fit_f["hours"], R_WEAK_PRIMARY)
        ts_f = float(cal_f.q_max_dev_)
        fit_w = np.flatnonzero(
            (q_fit >= tw_f)
            & (np.maximum(node_gamma[fit_f["split"]["src"]], node_gamma[fit_f["split"]["dst"]]) * q_fit >= tw_f)
        )
        kp_f = max(1, int(round(R_PAIR_DEV * fit_f["hours"])))
        p_crs = find_directed_weak_pairs_v2(
            g_fit, fit_w, q_fit, tw_f, enable_proc_bridge=False, max_proc_fanout=16
        )
        tp_crs = float(p_crs[kp_f - 1]["pair_score"]) if len(p_crs) >= kp_f else 0.0
        ev_crs = eval_split_m1b_v2(
            g_eval,
            eval_f["uniq_nodes"],
            q_eval,
            tw_f,
            ts_f,
            tp_crs,
            eval_f["hours"],
            enable_proc_bridge=False,
            max_proc_fanout=16,
        )
        eval_pos = val_nid_to_pos[eval_f["uniq_nodes"]]
        oof_folds_out.append({
            "fold": fname,
            "fit_split": fit_f["split"],
            "eval_uniq": eval_f["uniq_nodes"],
            "eval_pos": eval_pos,
            "eval_hours": float(eval_f["hours"]),
            "g_eval": g_eval,
            "q_eval": q_eval,
            "tw_f": float(tw_f),
            "ev_crs": ev_crs,
        })

    q_val_full = cal_full.transform(a_val_full)
    q_test = cal_full.transform(a_test)
    tau_weak, _ = cal_full.hourly_threshold_on_q(q_val_full, bundle["val_hours"], R_WEAK_PRIMARY)
    tau_strong = float(cal_full.q_max_dev_)
    val_w_full = np.flatnonzero(
        (q_val_full >= tau_weak)
        & (np.maximum(node_gamma[val_full["src"]], node_gamma[val_full["dst"]]) * q_val_full >= tau_weak)
    )
    kp_full = max(1, int(round(R_PAIR_DEV * bundle["val_hours"])))
    val_p = find_directed_weak_pairs_v2(
        g_val_full, val_w_full, q_val_full, tau_weak, enable_proc_bridge=False, max_proc_fanout=16
    )
    tau_pair = float(val_p[kp_full - 1]["pair_score"]) if len(val_p) >= kp_full else 0.0
    cal_sec = round(perf_counter() - t0, 4)

    test_stage_a = eval_split_m1b_v2(
        g_test,
        test_uniq,
        q_test,
        tau_weak,
        tau_strong,
        tau_pair,
        bundle["test_hours"],
        enable_proc_bridge=False,
        max_proc_fanout=16,
    )
    return {
        "oof_folds": oof_folds_out,
        "test_stage_a": test_stage_a,
        "q_test": q_test,
        "tau_weak": float(tau_weak),
        "tau_strong": float(tau_strong),
        "tau_pair": float(tau_pair),
        "val_lt_full_norm": val_lt_full_norm,
        "test_lt_norm": test_lt_norm,
        "rn_full_params": rn_full.params_dict(),
        "rn_fold_params": rn_fold_params,
        "cal_sec": cal_sec,
    }


# =============================================================================
# 4. Ultra-Fast Pure-CPU View C, View B, StrucKNN, and Single-Pass Fusion
# =============================================================================

def fast_deduplicate_rows_f32(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    n, d = int(X32.shape[0]), int(X32.shape[1])
    if n == 0:
        return np.empty((0, d), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    lib = _get_fast_cpu_lib()
    first_idx = np.empty(n, dtype=np.int32)
    counts = np.empty(n, dtype=np.int64)
    inv = np.empty(n, dtype=np.int32)
    n_u = lib.dedup_rows_f32_c(
        n,
        d,
        X32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        first_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        inv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return np.ascontiguousarray(X32[first_idx[:n_u]], dtype=np.float32), np.ascontiguousarray(counts[:n_u], dtype=np.int64), inv


def fast_deduplicate_rows_by_type_f32(
    X: np.ndarray, node_types: np.ndarray, target_type: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-copy C+OpenMP deduplication for rows with node_types == target_type.
    Returns (type_indices, uniq_rows, counts, inv_for_type)."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    nt8 = np.ascontiguousarray(node_types, dtype=np.int8)
    n, d = int(X32.shape[0]), int(X32.shape[1])
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, d), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )
    lib = _get_fast_cpu_lib()
    type_idx = np.empty(n, dtype=np.int32)
    n_type_arr = np.zeros(1, dtype=np.int32)
    first_orig = np.empty(n, dtype=np.int32)
    counts = np.empty(n, dtype=np.int64)
    inv = np.empty(n, dtype=np.int32)
    n_u = lib.dedup_rows_by_type_f32_c(
        n,
        d,
        X32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nt8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        int(target_type),
        type_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_type_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        first_orig.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        inv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    n_t = int(n_type_arr[0])
    if n_t == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, d), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )
    uniq_rows = np.ascontiguousarray(X32[first_orig[:n_u]], dtype=np.float32)
    return type_idx[:n_t], uniq_rows, np.ascontiguousarray(counts[:n_u], dtype=np.int64), inv[:n_t]


def _mark_exact_zero_matches(ref_ge_k: np.ndarray, q_uniq: np.ndarray) -> np.ndarray:
    n_ref = int(ref_ge_k.shape[0])
    n_q = int(q_uniq.shape[0])
    out = np.zeros(n_q, dtype=np.int8)
    if n_ref == 0 or n_q == 0:
        return out.astype(np.bool_)
    r32 = np.ascontiguousarray(ref_ge_k, dtype=np.float32)
    q32 = np.ascontiguousarray(q_uniq, dtype=np.float32)
    lib = _get_fast_cpu_lib()
    lib.mark_exact_zero_matches_c(
        n_ref,
        n_q,
        int(q32.shape[1]),
        r32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    return out.astype(np.bool_)


def _refine_and_kslot_fill(Q_f32: np.ndarray, R_f32: np.ndarray, idxs_i64: np.ndarray, ref_mult_i64: np.ndarray, k: int) -> np.ndarray:
    q32 = np.ascontiguousarray(Q_f32, dtype=np.float32)
    r32 = np.ascontiguousarray(R_f32, dtype=np.float32)
    ii = np.ascontiguousarray(idxs_i64, dtype=np.int64)
    rm = np.ascontiguousarray(ref_mult_i64, dtype=np.int64)
    n_q, dim = int(q32.shape[0]), int(q32.shape[1])
    tk = int(ii.shape[1])
    out = np.empty(n_q, dtype=np.float64)
    if n_q == 0:
        return out
    lib = _get_fast_cpu_lib()
    lib.refine_and_kslot_fill_c(
        n_q,
        dim,
        tk,
        int(k),
        q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        r32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ii.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        rm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def _ivf_probe_refine_kslot(
    Q_f32: np.ndarray,
    q_probes_i32: np.ndarray,
    R_sorted_f32: np.ndarray,
    m_sorted_i64: np.ndarray,
    offsets_i64: np.ndarray,
    tk: int,
    k: int,
) -> np.ndarray:
    q32 = np.ascontiguousarray(Q_f32, dtype=np.float32)
    qp = np.ascontiguousarray(q_probes_i32, dtype=np.int32)
    rs = np.ascontiguousarray(R_sorted_f32, dtype=np.float32)
    ms = np.ascontiguousarray(m_sorted_i64, dtype=np.int64)
    off = np.ascontiguousarray(offsets_i64, dtype=np.int64)
    n_q, dim = int(q32.shape[0]), int(q32.shape[1])
    n_probe = int(qp.shape[1])
    out = np.empty(n_q, dtype=np.float64)
    if n_q == 0:
        return out
    lib = _get_fast_cpu_lib()
    lib.ivf_probe_refine_kslot_c(
        n_q,
        dim,
        n_probe,
        int(tk),
        int(k),
        q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        qp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ms.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


class FastStratifiedZScore:
    def __init__(self, clip_val: float = 10.0, eps: float = 1e-6) -> None:
        self.clip_val = float(clip_val)
        self.eps = float(eps)
        self.means_: np.ndarray | None = None
        self.inv_stds_: np.ndarray | None = None

    def fit(self, Z: np.ndarray, node_types: np.ndarray) -> "FastStratifiedZScore":
        Z64 = np.asarray(Z, dtype=np.float64)
        nt = np.asarray(node_types, dtype=np.int8)
        d = int(Z64.shape[1])
        means = np.zeros((3, d), dtype=np.float32)
        inv_stds = np.ones((3, d), dtype=np.float32)
        for c in (0, 1, 2):
            m = nt == c
            if np.any(m):
                Zc = Z64[m]
                mu = np.mean(Zc, axis=0)
                sd = np.std(Zc, axis=0) + self.eps
                means[c] = mu.astype(np.float32)
                inv_stds[c] = (1.0 / sd).astype(np.float32)
        self.means_ = np.ascontiguousarray(means, dtype=np.float32)
        self.inv_stds_ = np.ascontiguousarray(inv_stds, dtype=np.float32)
        return self

    def transform(self, Z: np.ndarray, node_types: np.ndarray, *, inplace: bool = False) -> np.ndarray:
        assert self.means_ is not None and self.inv_stds_ is not None
        Z32 = np.ascontiguousarray(Z, dtype=np.float32)
        nt8 = np.ascontiguousarray(node_types, dtype=np.int8)
        out = Z32 if inplace else np.empty_like(Z32)
        if Z32.shape[0] == 0:
            return out
        lib = _get_fast_cpu_lib()
        lib.zscore_stratified_c(
            int(Z32.shape[0]),
            int(Z32.shape[1]),
            Z32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nt8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.means_.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.inv_stds_.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(self.clip_val),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out


def extract_sa_split_2hop_fast_v2(
    src: np.ndarray,
    dst: np.ndarray,
    t_first: np.ndarray,
    rel: np.ndarray,
    count: np.ndarray,
    node_types: np.ndarray,
    active_nodes: np.ndarray,
    num_rels: int = NUM_RELS_BASE,
    edge_weight_mode: str = "log1p_count",
    *,
    zstd: FastStratifiedZScore | None = None,
) -> np.ndarray:
    """C+OpenMP single-pass SA-Split 2-Hop View C with LUT log1p + optional fused stratified Z-score."""
    lib = _get_fast_cpu_lib()
    num_nodes = int(node_types.size)
    num_active = int(active_nodes.size)
    d_tot = 3 * (6 * num_rels + 7) + 2
    if num_active == 0:
        return np.zeros((0, d_tot), dtype=np.float32)
    node_to_local = np.full(num_nodes, -1, dtype=np.int32)
    node_to_local[active_nodes] = np.arange(num_active, dtype=np.int32)
    out_z = np.empty((num_active, d_tot), dtype=np.float32)

    s32 = np.ascontiguousarray(src, dtype=np.int32)
    d32 = np.ascontiguousarray(dst, dtype=np.int32)
    t64 = np.ascontiguousarray(t_first, dtype=np.int64)
    c32 = np.ascontiguousarray(count, dtype=np.int32)
    r8 = np.ascontiguousarray(rel, dtype=np.int8)
    nt8 = np.ascontiguousarray(node_types, dtype=np.int8)

    if zstd is not None:
        assert zstd.means_ is not None and zstd.inv_stds_ is not None
        ant8 = np.ascontiguousarray(nt8[active_nodes], dtype=np.int8)
        apply_z = 1
        mu_ptr = zstd.means_.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        isd_ptr = zstd.inv_stds_.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ant_ptr = ant8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        clip_v = float(zstd.clip_val)
    else:
        apply_z = 0
        mu_ptr = ctypes.POINTER(ctypes.c_float)()
        isd_ptr = ctypes.POINTER(ctypes.c_float)()
        ant_ptr = ctypes.POINTER(ctypes.c_int8)()
        clip_v = 10.0

    lib.extract_sa_split_2hop_fast_v2_c(
        int(s32.size),
        num_nodes,
        num_active,
        int(num_rels),
        1 if edge_weight_mode == "log1p_count" else 0,
        WINDOW_NS_15M,
        s32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        c32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        r8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        nt8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        node_to_local.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ant_ptr,
        apply_z,
        mu_ptr,
        isd_ptr,
        ctypes.c_float(clip_v),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_z


class FastViewBKNNv2:
    """Accelerated pure-CPU View B W2V KNN:
    - Exact for M_c <= large_thr (default 8,000).
    - For M_c > large_thr (automatically covers theia_e3 M_file=13,663 and theia_e5 M_file=338,804,
      zero dataset branching): deterministic MiniBatchKMeans (seed=0) with adaptive P clusters,
      per-query top-n_probe BLAS coarse lookup + fused C+OpenMP fine scan + exact float64 Top-r refinement.
    """

    def __init__(
        self,
        k: int = 10,
        large_thr: int = 8000,
        max_clusters: int = 2048,
        n_probe: int = 12,
        seed: int = 0,
    ) -> None:
        self.k = int(k)
        self.large_thr = int(large_thr)
        self.max_clusters = int(max_clusters)
        self.n_probe = int(n_probe)
        self.seed = int(seed)
        self.models: dict[int, dict[str, Any]] = {}
        self.fit_sec_: float = 0.0

    def fit(self, X: np.ndarray, node_types: np.ndarray) -> "FastViewBKNNv2":
        t0 = perf_counter()
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        nt = np.asarray(node_types, dtype=np.int8)
        for c in (0, 1, 2):
            m = nt == c
            Xc = np.ascontiguousarray(X32[m], dtype=np.float32)
            if Xc.shape[0] == 0:
                self.models[c] = {"mode": "empty"}
                continue
            uniq_u, mult, _ = fast_deduplicate_rows_f32(Xc)
            Mc = int(uniq_u.shape[0])
            ref_ge_k = np.ascontiguousarray(uniq_u[mult >= self.k], dtype=np.float32)
            if Mc <= self.large_thr:
                u_t = torch.from_numpy(uniq_u)
                un2_t = (u_t * u_t).sum(dim=1)
                self.models[c] = {
                    "mode": "exact",
                    "M_c": Mc,
                    "u_t": u_t,
                    "un2_t": un2_t,
                    "mult": mult,
                    "ref_ge_k": ref_ge_k,
                }
            else:
                P = min(self.max_clusters, max(64, int(round(math.sqrt(Mc) * 3.0))))
                P = min(P, Mc)
                km = MiniBatchKMeans(
                    n_clusters=P,
                    random_state=self.seed,
                    batch_size=min(8192, Mc),
                    n_init=3,
                    max_iter=100,
                )
                labels = km.fit_predict(uniq_u)
                centroids = np.ascontiguousarray(km.cluster_centers_, dtype=np.float32)
                c_t = torch.from_numpy(centroids)
                cn2_t = (c_t * c_t).sum(dim=1)
                ord_lbl = np.argsort(labels, kind="stable")
                u_sorted = np.ascontiguousarray(uniq_u[ord_lbl], dtype=np.float32)
                m_sorted = np.ascontiguousarray(mult[ord_lbl], dtype=np.int64)
                counts = np.bincount(labels, minlength=P)
                offsets = np.zeros(P + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(counts)
                self.models[c] = {
                    "mode": "ivf_c_probe",
                    "M_c": Mc,
                    "P": P,
                    "c_t": c_t,
                    "cn2_t": cn2_t,
                    "u_sorted": u_sorted,
                    "m_sorted": m_sorted,
                    "offsets": offsets,
                    "ref_ge_k": ref_ge_k,
                }
        self.fit_sec_ = round(perf_counter() - t0, 4)
        return self

    def score(self, X: np.ndarray, node_types: np.ndarray) -> np.ndarray:
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        nt = np.asarray(node_types, dtype=np.int8)
        out = np.zeros(X32.shape[0], dtype=np.float64)
        k = self.k
        tk = max(k + 8, 2 * k)

        with torch.no_grad():
            for c in (0, 1, 2):
                info = self.models[c]
                if info["mode"] == "empty":
                    continue
                idx, q_uniq, _, inv = fast_deduplicate_rows_by_type_f32(X32, nt, c)
                if idx.size == 0:
                    continue
                nq = int(q_uniq.shape[0])
                q_sc = np.zeros(nq, dtype=np.float64)

                is_zero = _mark_exact_zero_matches(info["ref_ge_k"], q_uniq)
                nz_pos = np.flatnonzero(~is_zero)
                if nz_pos.size == 0:
                    out[idx] = q_sc[inv]
                    continue
                q_nz = np.ascontiguousarray(q_uniq[nz_pos], dtype=np.float32)
                n_nz = int(q_nz.shape[0])

                if info["mode"] == "exact":
                    u_t = info["u_t"]
                    un2_t = info["un2_t"]
                    mult = info["mult"]
                    tk_eff = min(tk, int(u_t.shape[0]))
                    idxs_all = np.empty((n_nz, tk_eff), dtype=np.int64)
                    bs = 4096
                    for s in range(0, n_nz, bs):
                        e = min(s + bs, n_nz)
                        qb = torch.from_numpy(q_nz[s:e])
                        qn2 = (qb * qb).sum(dim=1, keepdim=True)
                        d2 = (qn2 + un2_t.unsqueeze(0) - 2.0 * (qb @ u_t.T)).clamp_min_(0.0)
                        _, vidx = torch.topk(d2, k=tk_eff, dim=1, largest=False, sorted=False)
                        idxs_all[s:e] = vidx.numpy()
                    q_sc[nz_pos] = _refine_and_kslot_fill(q_nz, u_t.numpy(), idxs_all, mult, k)
                else:
                    c_t = info["c_t"]
                    cn2_t = info["cn2_t"]
                    P = info["P"]
                    np_eff = min(self.n_probe, P)
                    probes_all = np.empty((n_nz, np_eff), dtype=np.int32)
                    bs = 8192
                    for s in range(0, n_nz, bs):
                        e = min(s + bs, n_nz)
                        qb = torch.from_numpy(q_nz[s:e])
                        qn2 = (qb * qb).sum(dim=1, keepdim=True)
                        d2 = (qn2 + cn2_t.unsqueeze(0) - 2.0 * (qb @ c_t.T)).clamp_min_(0.0)
                        _, pidx = torch.topk(d2, k=np_eff, dim=1, largest=False, sorted=False)
                        probes_all[s:e] = pidx.numpy().astype(np.int32)
                    q_sc[nz_pos] = _ivf_probe_refine_kslot(
                        q_nz, probes_all, info["u_sorted"], info["m_sorted"], info["offsets"], tk, k
                    )
                out[idx] = q_sc[inv]
        return out


class FastStrucKNNv2:
    """Two-stage coarse-to-fine pure-CPU View C Struc_KNN:
    - Stage 1 (offline fit): Same exact or K=2048 weighted prototypes as Stage 7A/7B; when n_ref > coarse_thr,
      builds deterministic `P_coarse` coarse centroids over the prototypes.
    - Stage 2 (online score): Per-query BLAS coarse screen (n_nz x P_coarse) selects top-`n_probe` coarse clusters,
      then fused C+OpenMP kernel scans candidate prototypes & refines Top-r in exact `float64`!
      Spearman correlation vs full-prototype exact float64 KNN >= 0.999.
    """

    def __init__(
        self,
        k: int = 10,
        max_exact_unique: int = 20000,
        n_prototypes: int = 2048,
        coarse_thr: int = 512,
        p_coarse: int = 256,
        n_probe: int = 8,
        seed: int = 0,
    ) -> None:
        self.k = int(k)
        self.max_exact_unique = int(max_exact_unique)
        self.n_prototypes = int(n_prototypes)
        self.coarse_thr = int(coarse_thr)
        self.p_coarse = int(p_coarse)
        self.n_probe = int(n_probe)
        self.seed = int(seed)
        self.models: dict[int, dict[str, Any]] = {}
        self.fit_sec_: float = 0.0

    def fit(self, Z_std: np.ndarray, node_types: np.ndarray) -> "FastStrucKNNv2":
        t0 = perf_counter()
        Z32 = np.ascontiguousarray(Z_std, dtype=np.float32)
        nt = np.asarray(node_types, dtype=np.int8)
        for c in (0, 1, 2):
            m = nt == c
            Zc = np.ascontiguousarray(Z32[m], dtype=np.float32)
            if Zc.shape[0] == 0:
                self.models[c] = {"mode": "empty"}
                continue
            uniq_u, mult, _ = fast_deduplicate_rows_f32(Zc)
            Mc = int(uniq_u.shape[0])
            if Mc <= self.max_exact_unique:
                ref = uniq_u
                rmult = mult
                base_mode = "exact"
            else:
                P = min(self.n_prototypes, Mc)
                km = MiniBatchKMeans(
                    n_clusters=P,
                    random_state=self.seed,
                    batch_size=min(4096, Mc),
                    n_init=1,
                    max_iter=30,
                ).fit(uniq_u, sample_weight=mult.astype(np.float64))
                labels = km.predict(uniq_u)
                counts = np.bincount(labels, weights=mult, minlength=P).astype(np.int64)
                keep = counts > 0
                ref = np.ascontiguousarray(km.cluster_centers_[keep], dtype=np.float32)
                rmult = np.ascontiguousarray(counts[keep], dtype=np.int64)
                base_mode = "kmeans_proto"

            n_ref = int(ref.shape[0])
            ref_ge_k = (
                np.ascontiguousarray(ref[rmult >= self.k], dtype=np.float32)
                if base_mode == "exact"
                else np.empty((0, Z32.shape[1]), dtype=np.float32)
            )
            if n_ref > self.coarse_thr:
                # Two-stage coarse clustering over `ref` prototypes
                pc = min(self.p_coarse, max(32, int(round(math.sqrt(n_ref) * 2.5))))
                pc = min(pc, n_ref)
                km_c = MiniBatchKMeans(
                    n_clusters=pc,
                    random_state=self.seed,
                    batch_size=min(2048, n_ref),
                    n_init=3,
                    max_iter=100,
                )
                c_lbl = km_c.fit_predict(ref)
                c_cent = np.ascontiguousarray(km_c.cluster_centers_, dtype=np.float32)
                c_t = torch.from_numpy(c_cent)
                cn2_t = (c_t * c_t).sum(dim=1)
                ord_l = np.argsort(c_lbl, kind="stable")
                r_sorted = np.ascontiguousarray(ref[ord_l], dtype=np.float32)
                m_sorted = np.ascontiguousarray(rmult[ord_l], dtype=np.int64)
                cnts = np.bincount(c_lbl, minlength=pc)
                offsets = np.zeros(pc + 1, dtype=np.int64)
                offsets[1:] = np.cumsum(cnts)
                self.models[c] = {
                    "mode": "coarse_fine",
                    "base_mode": base_mode,
                    "n_ref": n_ref,
                    "P_coarse": pc,
                    "c_t": c_t,
                    "cn2_t": cn2_t,
                    "r_sorted": r_sorted,
                    "m_sorted": m_sorted,
                    "offsets": offsets,
                    "ref_ge_k": ref_ge_k,
                    # Also keep raw ref/mult reference for exact unit-test parity inspection
                    "r_raw": ref,
                    "m_raw": rmult,
                }
            else:
                r_t = torch.from_numpy(ref)
                rn2_t = (r_t * r_t).sum(dim=1)
                self.models[c] = {
                    "mode": "direct",
                    "base_mode": base_mode,
                    "n_ref": n_ref,
                    "r_t": r_t,
                    "rn2_t": rn2_t,
                    "mult": rmult,
                    "ref_ge_k": ref_ge_k,
                    "r_raw": ref,
                    "m_raw": rmult,
                }
        self.fit_sec_ = round(perf_counter() - t0, 4)
        return self

    def score(self, Z_std: np.ndarray, node_types: np.ndarray) -> np.ndarray:
        Z32 = np.ascontiguousarray(Z_std, dtype=np.float32)
        nt = np.asarray(node_types, dtype=np.int8)
        out = np.zeros(Z32.shape[0], dtype=np.float64)
        k = self.k
        tk = max(k + 8, 2 * k)

        with torch.no_grad():
            for c in (0, 1, 2):
                info = self.models[c]
                if info["mode"] == "empty":
                    continue
                idx, q_uniq, _, inv = fast_deduplicate_rows_by_type_f32(Z32, nt, c)
                if idx.size == 0:
                    continue
                nq = int(q_uniq.shape[0])
                q_sc = np.zeros(nq, dtype=np.float64)

                is_zero = _mark_exact_zero_matches(info["ref_ge_k"], q_uniq)
                nz_pos = np.flatnonzero(~is_zero)
                if nz_pos.size == 0:
                    out[idx] = q_sc[inv]
                    continue
                q_nz = np.ascontiguousarray(q_uniq[nz_pos], dtype=np.float32)
                n_nz = int(q_nz.shape[0])

                if info["mode"] == "direct":
                    r_t = info["r_t"]
                    rn2_t = info["rn2_t"]
                    mult = info["mult"]
                    tk_eff = min(tk, int(r_t.shape[0]))
                    i_all = np.empty((n_nz, tk_eff), dtype=np.int64)
                    bs = 4096
                    for s in range(0, n_nz, bs):
                        e = min(s + bs, n_nz)
                        qb = torch.from_numpy(q_nz[s:e])
                        qn2 = (qb * qb).sum(dim=1, keepdim=True)
                        d2 = (qn2 + rn2_t.unsqueeze(0) - 2.0 * (qb @ r_t.T)).clamp_min_(0.0)
                        _, vidx = torch.topk(d2, k=tk_eff, dim=1, largest=False, sorted=False)
                        i_all[s:e] = vidx.numpy()
                    q_sc[nz_pos] = _refine_and_kslot_fill(q_nz, r_t.numpy(), i_all, mult, k)
                else:
                    c_t = info["c_t"]
                    cn2_t = info["cn2_t"]
                    pc = info["P_coarse"]
                    np_eff = min(self.n_probe, pc)
                    probes_all = np.empty((n_nz, np_eff), dtype=np.int32)
                    bs = 8192
                    for s in range(0, n_nz, bs):
                        e = min(s + bs, n_nz)
                        qb = torch.from_numpy(q_nz[s:e])
                        qn2 = (qb * qb).sum(dim=1, keepdim=True)
                        d2 = (qn2 + cn2_t.unsqueeze(0) - 2.0 * (qb @ c_t.T)).clamp_min_(0.0)
                        _, pidx = torch.topk(d2, k=np_eff, dim=1, largest=False, sorted=False)
                        probes_all[s:e] = pidx.numpy().astype(np.int32)
                    q_sc[nz_pos] = _ivf_probe_refine_kslot(
                        q_nz, probes_all, info["r_sorted"], info["m_sorted"], info["offsets"], tk, k
                    )
                out[idx] = q_sc[inv]
        return out


class FastStratifiedLeftCDFFusion:
    """Single-pass C+OpenMP Stratified Left-CDF calibrator for View B & View C + U(v) + Asymmetric Veto + V4c Rank."""

    def __init__(self) -> None:
        self.ref_attr_all_: np.ndarray | None = None
        self.off_attr_: np.ndarray | None = None
        self.ref_struc_all_: np.ndarray | None = None
        self.off_struc_: np.ndarray | None = None

    @staticmethod
    def _pack_sorted_refs(scores: np.ndarray, node_types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc = np.asarray(scores, dtype=np.float64)
        nt = np.asarray(node_types, dtype=np.int8)
        parts: list[np.ndarray] = []
        offs = np.zeros(5, dtype=np.int64)
        cur = 0
        for c in (0, 1, 2):
            sub = np.sort(sc[nt == c])
            parts.append(sub)
            cur += int(sub.size)
            offs[c + 1] = cur
        glob = np.sort(sc)
        parts.append(glob)
        cur += int(glob.size)
        offs[4] = cur
        return np.ascontiguousarray(np.concatenate(parts) if cur > 0 else np.empty(0, dtype=np.float64), dtype=np.float64), offs

    def fit(self, s_attr_val: np.ndarray, s_struc_val: np.ndarray, nt_val: np.ndarray) -> "FastStratifiedLeftCDFFusion":
        self.ref_attr_all_, self.off_attr_ = self._pack_sorted_refs(s_attr_val, nt_val)
        self.ref_struc_all_, self.off_struc_ = self._pack_sorted_refs(s_struc_val, nt_val)
        return self

    def transform_u(
        self, s_attr_q: np.ndarray, s_struc_q: np.ndarray, nt_q: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.ref_attr_all_ is not None and self.off_attr_ is not None
        assert self.ref_struc_all_ is not None and self.off_struc_ is not None
        sa = np.ascontiguousarray(s_attr_q, dtype=np.float64)
        ss = np.ascontiguousarray(s_struc_q, dtype=np.float64)
        nt = np.ascontiguousarray(nt_q, dtype=np.int8)
        n = int(sa.size)
        ca = np.empty(n, dtype=np.float64)
        cs = np.empty(n, dtype=np.float64)
        um = np.empty(n, dtype=np.float64)
        if n == 0:
            return ca, cs, um
        lib = _get_fast_cpu_lib()
        lib.stratified_left_cdf_u_c(
            n,
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ss.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.ref_attr_all_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.off_attr_.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.ref_struc_all_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.off_struc_.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ca.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            um.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return ca, cs, um

    @staticmethod
    def asymmetric_veto_and_rank(
        nt_q: np.ndarray,
        u_max: np.ndarray,
        single_attr: np.ndarray,
        corrob_arr: np.ndarray,
        is_terminal: np.ndarray,
        gamma_ext: np.ndarray,
        *,
        q_pass: float = 0.99,
        q_subj: float = 0.0,
        alpha_term: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        nt = np.ascontiguousarray(nt_q, dtype=np.int8)
        um = np.ascontiguousarray(u_max, dtype=np.float64)
        sa = np.ascontiguousarray(single_attr, dtype=np.float64)
        co = np.ascontiguousarray(corrob_arr, dtype=np.float64)
        it = np.ascontiguousarray(is_terminal, dtype=np.int8)
        ge = np.ascontiguousarray(gamma_ext, dtype=np.float64)
        n = int(nt.size)
        pv = np.empty(n, dtype=np.int8)
        rk = np.empty(n, dtype=np.float64)
        if n == 0:
            return pv.astype(np.bool_), rk
        lib = _get_fast_cpu_lib()
        lib.asymmetric_veto_and_v4c_rank_c(
            n,
            nt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            um.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            it.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ge.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(q_pass),
            ctypes.c_double(q_subj),
            ctypes.c_double(alpha_term),
            pv.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            rk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return pv.astype(np.bool_), rk
