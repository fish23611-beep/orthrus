#!/usr/bin/env python3
"""Section 4: CausaLite-Trans Frozen-F2 Backbone + 4 Zero-Leakage Conditional Heads (GPU Trainer & Calibrator).

Runs in `/home/yby/mstc/envs/mstc-pids/bin/python` on a single assigned RTX 4090 (`CUDA_VISIBLE_DEVICES`).
Strictly zero target leakage across all 4 heads (architecturally decoupled modules + mandatory leak test).
Never expands per-event F2 hidden vectors on disk: computes pair-level `(h_pair, s_src, s_dst, u_rel)`
on-the-fly via `F2.mlp[-1]` pre-hook & `F2.state_proj` forward-hook and indexes by `pair_row` in RAM.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

REPO = (Path(__file__).resolve().parents[3])
P1_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
P1_CACHE = P1_ROOT / "cache"
P1_MODELS = P1_ROOT / "models"
P1_WIN_SO = P1_ROOT / "kernels/win_pair_p1.so"
DATA_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
HIST_ROOT = DATA_ROOT / "hist_cache"
MODELS_ROOT = DATA_ROOT / "models"
TMP_DIR = DATA_ROOT / "tmp"
for _d in (MODELS_ROOT, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from paper2.streaming_model import RelationMLPFrontend  # noqa: E402

NUM_RELS = 10
TICK_NS = 900 * 1_000_000_000
HIST_CONT_TOTAL = 64
HIST_EMA_TOTAL = 128
MAX_TRAIN_EVENTS_PER_EPOCH = 8_000_000
MIN_VAL_CAL_SAMPLES = 500
TRANS_PROTOCOL_VERSION = "causalite_trans_v1"

# Identical 48-byte structured dtype matching C++ `EventHistCompact`
EVENT_HIST_DTYPE = np.dtype([
    ("src_subj_last_in_dir", np.int32),
    ("src_obj_writer_role", np.int32),
    ("src_obj_writer_in_dir", np.int32),
    ("dst_subj_last_in_dir", np.int32),
    ("dst_obj_writer_role", np.int32),
    ("src_to_dst_dir_c", np.uint16),
    ("src_dt_in_log16", np.uint16),
    ("src_n_in_log16", np.uint16),
    ("src_n_out_log16", np.uint16),
    ("src_obj_age_log16", np.uint16),
    ("dst_obj_age_log16", np.uint16),
    ("dst_obj_consumers", np.uint16),
    ("flags", np.uint16),
    ("src_subj_last_in_rel", np.int8),
    ("src_subj_last_in_ptype", np.int8),
    ("dst_subj_last_in_rel", np.int8),
    ("dst_subj_last_in_ptype", np.int8),
    ("src_obj_writer_in_rel", np.int8),
    ("src_obj_writer_in_ptype", np.int8),
    ("src_obj_write_dir_class", np.int8),
    ("dst_obj_write_dir_class", np.int8),
    ("y_head2_trans", np.int8),
    ("y_head3_dir_class", np.int8),
    ("y_head4_consume_rel", np.int8),
    ("src_n_dirs_read_q16", np.uint8),
], align=False)


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Architecturally Decoupled 4 Zero-Leakage Conditional Heads (hidden=64)
# =============================================================================

class _Head1CurrentRel(nn.Module):
    """Head 1: Predicts current native relation (0..9) from frozen F2 dual repr + pre-window states + past history.
    NEVER receives current `rel` or any rel-derived flags (bits 8/9)."""

    def __init__(self, dir_vocab: int, role_vocab: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_rel_s = nn.Embedding(11, 4)
        self.emb_pt_s = nn.Embedding(4, 2)
        self.emb_dir_s = nn.Embedding(dir_vocab, 8)
        self.emb_rel_d = nn.Embedding(11, 4)
        self.emb_pt_d = nn.Embedding(4, 2)
        self.emb_dir_d = nn.Embedding(dir_vocab, 8)
        self.emb_wrole_s = nn.Embedding(role_vocab, 8)
        self.emb_wrel_s = nn.Embedding(11, 4)
        self.emb_wdc_s = nn.Embedding(4, 2)
        self.emb_wrole_d = nn.Embedding(role_vocab, 8)
        self.emb_wdc_d = nn.Embedding(4, 2)
        # h_pair(64) + s_src(32) + s_dst(32) + embeds(52) + cont_flags(18) = 198
        in_dim = 64 + 32 + 32 + 52 + 18
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, NUM_RELS),
        )

    def forward(self, b: dict[str, Tensor]) -> Tensor:
        x = torch.cat([
            b["h_pair"],
            b["s_src"],
            b["s_dst"],
            self.emb_rel_s(b["h1_s_in_rel"]),
            self.emb_pt_s(b["h1_s_in_pt"]),
            self.emb_dir_s(b["h1_s_in_dir"]),
            self.emb_rel_d(b["h1_d_in_rel"]),
            self.emb_pt_d(b["h1_d_in_pt"]),
            self.emb_dir_d(b["h1_d_in_dir"]),
            self.emb_wrole_s(b["h1_s_wrole"]),
            self.emb_wrel_s(b["h1_s_wrel"]),
            self.emb_wdc_s(b["h1_s_wdc"]),
            self.emb_wrole_d(b["h1_d_wrole"]),
            self.emb_wdc_d(b["h1_d_wdc"]),
            b["h1_cont"],
        ], dim=-1)
        return self.net(x)


class _Head2SubjTrans(nn.Module):
    """Head 2: Predicts {0: same_obj, 1: same_parent_dir_diff_obj, 2: cross_dir}.
    STRICTLY MASKS `h_pair`, `s_dst`, and ALL current output object `dst` attributes!"""

    def __init__(self, dir_vocab: int, role_vocab: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_role = nn.Embedding(role_vocab, 8)
        self.emb_in_rel = nn.Embedding(11, 4)
        self.emb_in_pt = nn.Embedding(4, 2)
        self.emb_in_dir = nn.Embedding(dir_vocab, 8)
        # s_src(32) + embeds(22) + cont(6) = 60
        in_dim = 32 + 22 + 6
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, b: dict[str, Tensor]) -> Tensor:
        x = torch.cat([
            b["s_src"],
            self.emb_role(b["h23_s_role"]),
            self.emb_in_rel(b["h23_s_in_rel"]),
            self.emb_in_pt(b["h23_s_in_pt"]),
            self.emb_in_dir(b["h23_s_in_dir"]),
            b["h23_cont"],
        ], dim=-1)
        return self.net(x)


class _Head3WriteCtx(nn.Module):
    """Head 3: Predicts destination parent dir past class {0: first, 1: read_only, 2: prev_written}.
    STRICTLY MASKS `h_pair`, `s_dst`, current target file `dst`, current target directory, and `c`!"""

    def __init__(self, dir_vocab: int, role_vocab: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_role = nn.Embedding(role_vocab, 8)
        self.emb_in_rel = nn.Embedding(11, 4)
        self.emb_in_pt = nn.Embedding(4, 2)
        self.emb_in_dir = nn.Embedding(dir_vocab, 8)
        in_dim = 32 + 22 + 6
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, b: dict[str, Tensor]) -> Tensor:
        x = torch.cat([
            b["s_src"],
            self.emb_role(b["h23_s_role"]),
            self.emb_in_rel(b["h23_s_in_rel"]),
            self.emb_in_pt(b["h23_s_in_pt"]),
            self.emb_in_dir(b["h23_s_in_dir"]),
            b["h23_cont"],
        ], dim=-1)
        return self.net(x)


class _Head4ObjConsume(nn.Module):
    """Head 4: Predicts (consume_rel [10], consumer_role [role_vocab]) from write-time object origin/dir +
    writer history + pre-read object history. STRICTLY MASKS `h_pair`, `s_dst`, and current consumer `dst`!"""

    def __init__(self, dir_vocab: int, role_vocab: int, cat_vocab: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_otype = nn.Embedding(4, 4)
        self.emb_odir = nn.Embedding(dir_vocab, 8)
        self.emb_ocat = nn.Embedding(cat_vocab, 8)
        self.emb_wrole = nn.Embedding(role_vocab, 8)
        self.emb_wrel = nn.Embedding(11, 4)
        self.emb_wpt = nn.Embedding(4, 2)
        self.emb_wdir = nn.Embedding(dir_vocab, 8)
        self.emb_wdc = nn.Embedding(4, 4)
        # s_src(32) + embeds(46) + cont(8) = 86
        in_dim = 32 + 46 + 8
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.out_rel = nn.Linear(hidden, NUM_RELS)
        self.out_role = nn.Linear(hidden, role_vocab)

    def forward(self, b: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        x = torch.cat([
            b["s_src"],
            self.emb_otype(b["h4_o_type"]),
            self.emb_odir(b["h4_o_dir"]),
            self.emb_ocat(b["h4_o_cat"]),
            self.emb_wrole(b["h4_w_role"]),
            self.emb_wrel(b["h4_w_in_rel"]),
            self.emb_wpt(b["h4_w_in_pt"]),
            self.emb_wdir(b["h4_w_in_dir"]),
            self.emb_wdc(b["h4_w_dc"]),
            b["h4_cont"],
        ], dim=-1)
        h = self.trunk(x)
        return self.out_rel(h), self.out_role(h)


class CausaLiteTransHeads(nn.Module):
    """Four strictly decoupled zero-leakage conditional heads (hidden=64, zero shared trainable layers)."""

    def __init__(self, dir_vocab: int, role_vocab: int, cat_vocab: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.dir_vocab = int(dir_vocab)
        self.role_vocab = int(role_vocab)
        self.cat_vocab = int(cat_vocab)
        self.hidden = int(hidden)
        self.head1 = _Head1CurrentRel(dir_vocab, role_vocab, hidden=hidden, dropout=dropout)
        self.head2 = _Head2SubjTrans(dir_vocab, role_vocab, hidden=hidden, dropout=dropout)
        self.head3 = _Head3WriteCtx(dir_vocab, role_vocab, hidden=hidden, dropout=dropout)
        self.head4 = _Head4ObjConsume(dir_vocab, role_vocab, cat_vocab, hidden=hidden, dropout=dropout)

    def forward(self, b: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        l1 = self.head1(b)
        l2 = self.head2(b)
        l3 = self.head3(b)
        l4a, l4b = self.head4(b)
        return l1, l2, l3, l4a, l4b


# =============================================================================
# 2. Vectorized Batch Feature Assembly (ZERO Python per-event loops!)
# =============================================================================

def _u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr_u16.view(np.float16), dtype=np.float32)


def assemble_batch_tensors(
    hist_slice: np.ndarray,
    agg_row: np.ndarray,
    pair_row: np.ndarray,
    agg_src: np.ndarray,
    agg_dst: np.ndarray,
    agg_rel: np.ndarray,
    node_types: np.ndarray,
    node_role_v: np.ndarray,
    node_dir_v: np.ndarray,
    node_cat_v: np.ndarray,
    dir_train_vocab: np.ndarray,
    role_train_vocab: np.ndarray,
    pair_h: np.ndarray,
    pair_s_src: np.ndarray,
    pair_s_dst: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Pure-NumPy vectorized batch tensor assembly -> GPU (0 Python loops!)."""
    src = agg_src[agg_row]
    dst = agg_dst[agg_row]
    rel = agg_rel[agg_row].astype(np.int64)

    fl = hist_slice["flags"].astype(np.uint16)
    # Strictly non-leaky flags for Head 1: bits 0..7, 10, 11 ONLY (NEVER bits 8, 9!)
    f_b0 = ((fl & 1) != 0).astype(np.float32)
    f_b1 = ((fl & 2) != 0).astype(np.float32)
    f_b2 = ((fl & 4) != 0).astype(np.float32)
    f_b3 = ((fl & 8) != 0).astype(np.float32)
    f_b4 = ((fl & 16) != 0).astype(np.float32)
    f_b5 = ((fl & 32) != 0).astype(np.float32)
    f_b6 = ((fl & 64) != 0).astype(np.float32)
    f_b7 = ((fl & 128) != 0).astype(np.float32)
    f_b10 = ((fl & 1024) != 0).astype(np.float32)
    f_b11 = ((fl & 2048) != 0).astype(np.float32)

    s_dt = _u16_to_f32(hist_slice["src_dt_in_log16"])
    s_nin = _u16_to_f32(hist_slice["src_n_in_log16"])
    s_nout = _u16_to_f32(hist_slice["src_n_out_log16"])
    s_age = _u16_to_f32(hist_slice["src_obj_age_log16"])
    d_age = _u16_to_f32(hist_slice["dst_obj_age_log16"])
    d_cons = np.log1p(hist_slice["dst_obj_consumers"].astype(np.float32))
    s_dr_log = hist_slice["src_n_dirs_read_q16"].astype(np.float32) / 16.0
    c_log = np.log1p(hist_slice["src_to_dst_dir_c"].astype(np.float32))

    # Map raw dir/role IDs through strictly TRAIN-only vocab tables (clamped safely)
    n_dirs_t = int(dir_train_vocab.size)
    n_roles_t = int(role_train_vocab.size)
    def _map_dir(arr: np.ndarray) -> np.ndarray:
        a = np.where((arr >= 0) & (arr < n_dirs_t), arr, 0)
        return dir_train_vocab[a].astype(np.int64)
    def _map_role(arr: np.ndarray) -> np.ndarray:
        a = np.where((arr >= 0) & (arr < n_roles_t), arr, 0)
        return role_train_vocab[a].astype(np.int64)

    s_in_rel = np.clip(hist_slice["src_subj_last_in_rel"].astype(np.int64) + 1, 0, 10)
    s_in_pt = np.clip(hist_slice["src_subj_last_in_ptype"].astype(np.int64) + 1, 0, 3)
    s_in_dir = _map_dir(hist_slice["src_subj_last_in_dir"])
    d_in_rel = np.clip(hist_slice["dst_subj_last_in_rel"].astype(np.int64) + 1, 0, 10)
    d_in_pt = np.clip(hist_slice["dst_subj_last_in_ptype"].astype(np.int64) + 1, 0, 3)
    d_in_dir = _map_dir(hist_slice["dst_subj_last_in_dir"])

    s_wrole = _map_role(hist_slice["src_obj_writer_role"])
    s_wrel = np.clip(hist_slice["src_obj_writer_in_rel"].astype(np.int64) + 1, 0, 10)
    s_wpt = np.clip(hist_slice["src_obj_writer_in_ptype"].astype(np.int64) + 1, 0, 3)
    s_wdir = _map_dir(hist_slice["src_obj_writer_in_dir"])
    s_wdc = np.clip(hist_slice["src_obj_write_dir_class"].astype(np.int64) + 1, 0, 3)
    d_wrole = _map_role(hist_slice["dst_obj_writer_role"])
    d_wdc = np.clip(hist_slice["dst_obj_write_dir_class"].astype(np.int64) + 1, 0, 3)

    h1_cont = np.column_stack([
        c_log, s_dt, s_nin, s_nout, s_age, d_age, d_cons, s_dr_log,
        f_b0, f_b1, f_b2, f_b3, f_b4, f_b5, f_b6, f_b7, f_b10, f_b11,
    ]).astype(np.float32)

    h23_cont = np.column_stack([s_dt, s_nin, s_nout, s_age, s_dr_log, f_b0]).astype(np.float32)

    h4_cont = np.column_stack([s_age, s_dt, s_nin, s_nout, f_b2, f_b3, f_b6, f_b11]).astype(np.float32)

    def _to_dev(arr: np.ndarray, dtype: torch.dtype | None = None) -> Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if dtype is not None:
            t = t.to(dtype=dtype)
        return t.to(device, non_blocking=True)

    inputs = {
        "h_pair": _to_dev(pair_h[pair_row], torch.float32),
        "s_src": _to_dev(pair_s_src[pair_row], torch.float32),
        "s_dst": _to_dev(pair_s_dst[pair_row], torch.float32),
        # Head 1
        "h1_s_in_rel": _to_dev(s_in_rel, torch.long),
        "h1_s_in_pt": _to_dev(s_in_pt, torch.long),
        "h1_s_in_dir": _to_dev(s_in_dir, torch.long),
        "h1_d_in_rel": _to_dev(d_in_rel, torch.long),
        "h1_d_in_pt": _to_dev(d_in_pt, torch.long),
        "h1_d_in_dir": _to_dev(d_in_dir, torch.long),
        "h1_s_wrole": _to_dev(s_wrole, torch.long),
        "h1_s_wrel": _to_dev(s_wrel, torch.long),
        "h1_s_wdc": _to_dev(s_wdc, torch.long),
        "h1_d_wrole": _to_dev(d_wrole, torch.long),
        "h1_d_wdc": _to_dev(d_wdc, torch.long),
        "h1_cont": _to_dev(h1_cont, torch.float32),
        # Heads 2 & 3 (strictly src-only!)
        "h23_s_role": _to_dev(node_role_v[src], torch.long),
        "h23_s_in_rel": _to_dev(s_in_rel, torch.long),
        "h23_s_in_pt": _to_dev(s_in_pt, torch.long),
        "h23_s_in_dir": _to_dev(s_in_dir, torch.long),
        "h23_cont": _to_dev(h23_cont, torch.float32),
        # Head 4 (strictly src-object + writer-history ONLY!)
        "h4_o_type": _to_dev(np.clip(node_types[src].astype(np.int64), 0, 3), torch.long),
        "h4_o_dir": _to_dev(node_dir_v[src], torch.long),
        "h4_o_cat": _to_dev(node_cat_v[src], torch.long),
        "h4_w_role": _to_dev(s_wrole, torch.long),
        "h4_w_in_rel": _to_dev(s_wrel, torch.long),
        "h4_w_in_pt": _to_dev(s_wpt, torch.long),
        "h4_w_in_dir": _to_dev(s_wdir, torch.long),
        "h4_w_dc": _to_dev(s_wdc, torch.long),
        "h4_cont": _to_dev(h4_cont, torch.float32),
    }

    y4_rel = hist_slice["y_head4_consume_rel"].astype(np.int64)
    y4_role = np.where(y4_rel >= 0, node_role_v[dst].astype(np.int64), -1)
    targets = {
        "y1": _to_dev(rel, torch.long),
        "y2": _to_dev(hist_slice["y_head2_trans"].astype(np.int64), torch.long),
        "y3": _to_dev(hist_slice["y_head3_dir_class"].astype(np.int64), torch.long),
        "y4a": _to_dev(y4_rel, torch.long),
        "y4b": _to_dev(y4_role, torch.long),
    }
    return inputs, targets


# =============================================================================
# 3. Frozen F2 Pair Hidden-Vector Extractor (via forward_pre_hook & forward_hook)
# =============================================================================

def _load_win_pair_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(P1_WIN_SO))
    lib.alloc_states.argtypes = [ctypes.c_int64]
    lib.alloc_states.restype = ctypes.c_void_p
    lib.free_states.argtypes = [ctypes.c_void_p]
    lib.free_states.restype = None
    lib.scan_split_win_pairs.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.scan_split_win_pairs.restype = None
    return lib


def extract_f2_pair_reprs_for_split(
    lib: ctypes.CDLL,
    st_ptr: ctypes.c_void_p,
    f2_model: RelationMLPFrontend,
    tpl_gpu: Tensor,
    log_w_gpu: Tensor,
    device: torch.device,
    cdir: Path,
    split: str,
    node_tpl_id: np.ndarray,
    tpl_w2v: np.ndarray,
    expected_agg_to_pair: np.ndarray,
    *,
    target_chunk_events: int = 1_500_000,
    eval_batch_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream whole-window chunks through frozen `F2` (`eval()`) using:
      - `f2_model.mlp[-1]` `forward_pre_hook` -> `h_pair [n_pairs, 64]` (float16)
      - `f2_model.state_proj` `forward_hook` * `seen` -> `s_src [n_pairs, 32]`, `s_dst [n_pairs, 32]` (float16)
      - `u_rel [n_pairs, 10] = softplus(-(logits - log_w))` (float16)
    Strictly verifies 100% alignment with `expected_agg_to_pair` from `hist_cache`!
    Returns in-RAM float16 arrays (NEVER written to disk!)."""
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
    if n_ev == 0:
        return out_h, out_ss, out_sd, out_u

    # Register exact hooks on frozen F2!
    h_pre_buf: list[Tensor] = []
    sp_out_buf: list[Tensor] = []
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

            # Build chunk window pairs matching exact global `expected_agg_to_pair` ordering!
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
            # Hard-assert exact alignment with hist_cache's agg_to_pair!
            assert np.array_equal(e2p_c + pair_offset, expected_agg_to_pair[ev_pos:ev_end]), (
                f"{split}: pair_row mismatch vs hist_cache at ev_pos={ev_pos}!"
            )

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
                    logits = f2_model(xs, xd, hc_t, hp_t, he_t)
                    assert len(h_pre_buf) == 1 and len(sp_out_buf) == 2
                    seen_s = hc_t[:, 30:31].float()
                    seen_d = hc_t[:, 62:63].float()
                    s_s = sp_out_buf[0] * seen_s
                    s_d = sp_out_buf[1] * seen_d
                    u_mat = F.softplus(-(logits - log_w_gpu))
                    g0, g1 = pair_offset + s, pair_offset + e
                    out_h[g0:g1] = h_pre_buf[0].to(torch.float16).cpu().numpy()
                    out_ss[g0:g1] = s_s.to(torch.float16).cpu().numpy()
                    out_sd[g0:g1] = s_d.to(torch.float16).cpu().numpy()
                    out_u[g0:g1] = u_mat.to(torch.float16).cpu().numpy()

            pair_offset += n_p
            ev_pos = ev_end
            wi = wj + 1
            del hc, hp, he, stpl, dtpl, p_tick, p_src, p_dst, c_src, c_dst, c_tf, c_cnt, c_rel, c_st
    finally:
        hk1.remove()
        hk2.remove()

    assert pair_offset == n_pairs_tot, f"{split}: pair_offset {pair_offset} != {n_pairs_tot}"
    del src, dst, t_first, count, rel, stage, ticks, w_ends
    gc.collect()
    return out_h, out_ss, out_sd, out_u


# =============================================================================
# 4. Empirical Upper-Tail Calibration & Out-of-Fold VAL + TEST Scoring
# =============================================================================

def _tail_scores(sorted_ref: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Exact empirical upper-tail score: -log[(1 + count(ref >= x)) / (1 + n_ref)]."""
    n = int(sorted_ref.size)
    assert n > 0, "Empty calibration reference!"
    idx = np.searchsorted(sorted_ref, vals, side="left")
    cnt_ge = (n - idx).astype(np.float64)
    return (-np.log((1.0 + cnt_ge) / (1.0 + float(n)))).astype(np.float32)


def _eval_surprises_stream(
    model: CausaLiteTransHeads,
    mm_hist: np.ndarray,
    mm_agg: np.ndarray,
    mm_pair: np.ndarray,
    agg_src: np.ndarray,
    agg_dst: np.ndarray,
    agg_rel: np.ndarray,
    node_types: np.ndarray,
    node_role_v: np.ndarray,
    node_dir_v: np.ndarray,
    node_cat_v: np.ndarray,
    dir_train_vocab: np.ndarray,
    role_train_vocab: np.ndarray,
    pair_h: np.ndarray,
    pair_s_src: np.ndarray,
    pair_s_dst: np.ndarray,
    pair_u: np.ndarray,
    device: torch.device,
    *,
    indices: np.ndarray | None = None,
    batch_size: int = 32768,
) -> dict[str, np.ndarray]:
    """Stream-infer per-event raw NLL surprises `(x1, x2, x3, x4a, x4b)` + validity masks (zero Python loops)."""
    model.eval()
    n_tot = int(indices.size) if indices is not None else int(mm_agg.size)
    x1 = np.empty(n_tot, dtype=np.float32)
    x2 = np.full(n_tot, np.nan, dtype=np.float32)
    x3 = np.full(n_tot, np.nan, dtype=np.float32)
    x4a = np.full(n_tot, np.nan, dtype=np.float32)
    x4b = np.full(n_tot, np.nan, dtype=np.float32)
    u_fb = np.empty(n_tot, dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n_tot, batch_size):
            e = min(s + batch_size, n_tot)
            idx = indices[s:e] if indices is not None else slice(s, e)
            h_sl = mm_hist[idx]
            a_sl = mm_agg[idx]
            p_sl = mm_pair[idx]
            inp, tgt = assemble_batch_tensors(
                h_sl, a_sl, p_sl, agg_src, agg_dst, agg_rel,
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, pair_h, pair_s_src, pair_s_dst, device,
            )
            l1, l2, l3, l4a, l4b = model(inp)
            y1, y2, y3, y4a, y4b = tgt["y1"], tgt["y2"], tgt["y3"], tgt["y4a"], tgt["y4b"]
            x1[s:e] = F.cross_entropy(l1, y1, reduction="none").cpu().numpy()

            m2 = y2 >= 0
            if m2.any():
                vals2 = np.full(e - s, np.nan, dtype=np.float32)
                vals2[m2.cpu().numpy()] = F.cross_entropy(l2[m2], y2[m2], reduction="none").cpu().numpy()
                x2[s:e] = vals2
            m3 = y3 >= 0
            if m3.any():
                vals3 = np.full(e - s, np.nan, dtype=np.float32)
                vals3[m3.cpu().numpy()] = F.cross_entropy(l3[m3], y3[m3], reduction="none").cpu().numpy()
                x3[s:e] = vals3
            m4 = y4a >= 0
            if m4.any():
                m4_np = m4.cpu().numpy()
                v4a = np.full(e - s, np.nan, dtype=np.float32)
                v4b = np.full(e - s, np.nan, dtype=np.float32)
                v4a[m4_np] = F.cross_entropy(l4a[m4], y4a[m4], reduction="none").cpu().numpy()
                v4b[m4_np] = F.cross_entropy(l4b[m4], y4b[m4], reduction="none").cpu().numpy()
                x4a[s:e] = v4a
                x4b[s:e] = v4b
            u_fb[s:e] = pair_u[p_sl, agg_rel[a_sl]].astype(np.float32)
    return {"x1": x1, "x2": x2, "x3": x3, "x4a": x4a, "x4b": x4b, "u_fb": u_fb}


def _combine_calibrated_scores(
    surp: dict[str, np.ndarray],
    refs: dict[str, np.ndarray],
    *,
    oof_blocks: int = 0,
    use_train_tail_flags: dict[str, bool] | None = None,
) -> np.ndarray:
    """Apply empirical upper-tail calibration per task (5-block chronological OOF when `oof_blocks > 0`,
    full `refs` for TEST or heads calibrated on held-out TRAIN tail-20%), average Head 4's two sub-heads
    into 1 term, then equal-weight average across valid heads (fallback to calibrated frozen relation score)."""
    n = int(surp["x1"].size)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    ut_flags = use_train_tail_flags or {}
    cal_t: dict[str, np.ndarray] = {}

    for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
        vals = surp[k]
        valid = np.isfinite(vals)
        out_k = np.full(n, np.nan, dtype=np.float32)
        if not np.any(valid):
            cal_t[k] = out_k
            continue
        if oof_blocks > 1 and (not ut_flags.get(k, False)):
            # Chronological K-block out-of-fold self-eval on VAL (events are already time-sorted!)
            edges = np.linspace(0, n, oof_blocks + 1, dtype=np.int64)
            for bi in range(oof_blocks):
                b0, b1 = int(edges[bi]), int(edges[bi + 1])
                if b1 <= b0:
                    continue
                v_blk = valid[b0:b1]
                if not np.any(v_blk):
                    continue
                # Reference = all valid VAL events OUTSIDE [b0, b1)
                mask_ref = valid.copy()
                mask_ref[b0:b1] = False
                ref_arr = np.sort(vals[mask_ref])
                if ref_arr.size < 30:
                    ref_arr = refs[k]
                sub_out = np.full(b1 - b0, np.nan, dtype=np.float32)
                sub_out[v_blk] = _tail_scores(ref_arr, vals[b0:b1][v_blk])
                out_k[b0:b1] = sub_out
        else:
            out_k[valid] = _tail_scores(refs[k], vals[valid])
        cal_t[k] = out_k

    # Combine: Head 4 sub-heads averaged into 1 item -> equal-weight mean of valid heads {t1, t2, t3, t4}
    t1 = cal_t["x1"]
    t2 = cal_t["x2"]
    t3 = cal_t["x3"]
    m4 = np.isfinite(cal_t["x4a"]) & np.isfinite(cal_t["x4b"])
    t4 = np.where(m4, 0.5 * (cal_t["x4a"] + cal_t["x4b"]), np.nan).astype(np.float32)

    tot = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int32)
    for arr in (t1, t2, t3, t4):
        ok = np.isfinite(arr)
        tot[ok] += arr[ok]
        cnt[ok] += 1
    out = np.where(cnt > 0, tot / np.maximum(cnt, 1), cal_t["u_fb"]).astype(np.float32)
    assert np.all(np.isfinite(out)), "Non-finite value in S_trans!"
    return out


# =============================================================================
# 5. Single-Cell GPU Training & Export Entrypoint
# =============================================================================

def train_and_export_trans_cell(
    ds: str,
    seed: int,
    *,
    epochs: int = 3,
    batch_size: int = 4096,
    eval_batch_size: int = 32768,
    lr: float = 1e-3,
    hidden: int = 64,
    force: bool = False,
) -> dict[str, Any]:
    ds_u = ds.upper()
    sdir = MODELS_ROOT / ds_u / f"s{seed}"
    sum_p = sdir / "trans_train_summary.json"
    if (
        (not force)
        and sum_p.exists()
        and (sdir / "best_trans_ckpt.pt").exists()
        and (sdir / "val_S_trans_agg.npy").exists()
        and (sdir / "test_S_trans_agg.npy").exists()
    ):
        old = json.loads(sum_p.read_text(encoding="utf-8"))
        if old.get("version") == TRANS_PROTOCOL_VERSION:
            print(f"[TRANS {ds_u} S{seed}] Already complete, skipping.", flush=True)
            return old

    assert torch.cuda.is_available(), f"CUDA required for CausaLite-Trans on {ds_u} S{seed}!"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _seed_everything(seed)
    sdir.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()

    cdir = P1_CACHE / ds_u
    mdir = P1_MODELS / ds_u / f"s{seed}"
    hdir = HIST_ROOT / ds_u
    h_mf = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    assert h_mf.get("status") == "OK", f"Missing verified hist_cache for {ds_u}"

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
    dir_vocab_sz = int(h_mf["dir_vocab_size"])
    role_vocab_sz = int(h_mf["role_vocab_size"])
    cat_vocab_sz = int(h_mf["cat_vocab_size"])
    num_nodes = int(node_types.size)

    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    n_tpl, w2v_dim = int(tpl_w2v.shape[0]), int(tpl_w2v.shape[1])
    static_dim = 3 + w2v_dim
    tpl_feats_np = np.zeros((n_tpl, static_dim), dtype=np.float32)
    tpl_feats_np[np.arange(n_tpl), tpl_types] = 1.0
    tpl_feats_np[:, 3:] = tpl_w2v
    tpl_gpu = torch.from_numpy(tpl_feats_np).to(device, non_blocking=True)

    # Load frozen F2 model (strictly eval() + requires_grad=False!)
    f2_ckpt = torch.load(mdir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    w_pos = np.asarray(f2_ckpt["w_pos"], dtype=np.float32)
    log_w_gpu = torch.log(torch.from_numpy(w_pos).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=NUM_RELS,
        use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()
    for p in f2_model.parameters():
        p.requires_grad_(False)

    # Open hist_cache mmaps for train & val
    def _open_split(sp: str) -> dict[str, Any]:
        sp_dir = hdir / sp
        n_r = int(h_mf["splits"][sp]["n_raw_events"])
        with np.load(cdir / f"events_{sp}.npz") as z:
            asrc = np.ascontiguousarray(z["src"], dtype=np.int32)
            adst = np.ascontiguousarray(z["dst"], dtype=np.int32)
            arel = np.ascontiguousarray(z["rel"], dtype=np.int8)
            acnt = np.ascontiguousarray(z["count"], dtype=np.int32)
        return {
            "n_raw": n_r,
            "agg_src": asrc, "agg_dst": adst, "agg_rel": arel, "agg_cnt": acnt,
            "agg_to_pair": np.load(sp_dir / "agg_to_pair.i32.npy"),
            "mm_agg": np.memmap(sp_dir / "agg_row.i32.mmap", dtype=np.int32, mode="r", shape=(n_r,)),
            "mm_pair": np.memmap(sp_dir / "pair_row.i32.mmap", dtype=np.int32, mode="r", shape=(n_r,)),
            "mm_tns": np.memmap(sp_dir / "t_ns.i64.mmap", dtype=np.int64, mode="r", shape=(n_r,)),
            "mm_hist": np.memmap(sp_dir / "hist.bin.mmap", dtype=EVENT_HIST_DTYPE, mode="r", shape=(n_r,)),
        }

    tr_sp = _open_split("train")
    va_sp = _open_split("val")

    # Determine which heads need TRAIN tail-20% contiguous time-block calibration (e.g. VAL samples < 500 or 0!)
    n_va_h2 = int(h_mf["splits"]["val"]["n_head2_valid"])
    n_va_h3 = int(h_mf["splits"]["val"]["n_head3_valid"])
    n_va_h4 = int(h_mf["splits"]["val"]["n_head4_valid"])
    use_tail20 = {
        "x1": int(va_sp["n_raw"]) < MIN_VAL_CAL_SAMPLES,
        "x2": n_va_h2 < MIN_VAL_CAL_SAMPLES,
        "x3": n_va_h3 < MIN_VAL_CAL_SAMPLES,
        "x4a": n_va_h4 < MIN_VAL_CAL_SAMPLES,
        "x4b": n_va_h4 < MIN_VAL_CAL_SAMPLES,
        "u_fb": int(va_sp["n_raw"]) < MIN_VAL_CAL_SAMPLES,
    }
    any_tail20 = any(use_tail20.values())
    tr_n = int(tr_sp["n_raw"])
    # Exact contiguous last-20% time boundary on chronologically sorted TRAIN events!
    tail20_start_idx = int(tr_n * 0.80)
    tail20_t_cut = int(tr_sp["mm_tns"][tail20_start_idx]) if tr_n > 0 else 0
    # Advance/retreat to exact timestamp boundary so no same-ns events split across train/tail20
    while tail20_start_idx > 0 and int(tr_sp["mm_tns"][tail20_start_idx - 1]) >= tail20_t_cut:
        tail20_start_idx -= 1

    print(
        f"[TRANS {ds_u} S{seed}] START | tr={tr_n:,} va={va_sp['n_raw']:,} | "
        f"vocab(dir={dir_vocab_sz},role={role_vocab_sz},cat={cat_vocab_sz}) | "
        f"tail20={ {k:v for k,v in use_tail20.items() if v} }",
        flush=True,
    )

    # Extract frozen F2 pair-level representations for TRAIN & VAL (keeping C state alive for TEST!)
    lib = _load_win_pair_lib()
    st_ptr = lib.alloc_states(num_nodes)
    assert st_ptr
    t_f2_0 = perf_counter()
    try:
        tr_h, tr_ss, tr_sd, tr_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "train",
            node_tpl_id, tpl_w2v, tr_sp["agg_to_pair"],
        )
        va_h, va_ss, va_sd, va_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "val",
            node_tpl_id, tpl_w2v, va_sp["agg_to_pair"],
        )
        f2_tr_va_sec = round(perf_counter() - t_f2_0, 3)

        model = CausaLiteTransHeads(dir_vocab_sz, role_vocab_sz, cat_vocab_sz, hidden=hidden, dropout=0.1).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        best_val_loss = float("inf")
        best_ep = -1
        best_state: dict[str, Tensor] | None = None
        ep_logs: list[dict[str, Any]] = []

        # Pre-select deterministic validation subset of TRAIN tail-20% if any head uses tail20 (for fast epoch selection)
        tail20_eval_idx = None
        if any_tail20:
            n_t20 = tr_n - tail20_start_idx
            if n_t20 > 2_000_000:
                rng_t20 = np.random.default_rng(20261228 + seed * 17)
                tail20_eval_idx = np.sort(tail20_start_idx + rng_t20.choice(n_t20, size=2_000_000, replace=False))
            else:
                tail20_eval_idx = np.arange(tail20_start_idx, tr_n, dtype=np.int64)

        # Validation indices (subsample ONLY for fast epoch-loss check if VAL > 4M; full VAL ALWAYS used for final calibration!)
        va_n = int(va_sp["n_raw"])
        if va_n > 4_000_000:
            rng_ve = np.random.default_rng(20261229 + seed * 17)
            va_ep_idx = np.sort(rng_ve.choice(va_n, size=4_000_000, replace=False))
        else:
            va_ep_idx = None

        t_tr0 = perf_counter()
        for ep in range(1, epochs + 1):
            t_e0 = perf_counter()
            model.train()
            rng_ep = np.random.default_rng(20261228 + seed * 100 + ep)
            if tr_n > MAX_TRAIN_EVENTS_PER_EPOCH:
                ep_idx = rng_ep.choice(tr_n, size=MAX_TRAIN_EVENTS_PER_EPOCH, replace=False)
                rng_ep.shuffle(ep_idx)
            else:
                ep_idx = rng_ep.permutation(tr_n)

            # Process in super-chunks of 1,048,576 to keep mmap I/O sequential-friendly while remaining shuffled!
            tr_loss_sum = 0.0
            tr_steps = 0
            for bs in range(0, ep_idx.size, batch_size):
                b_idx = ep_idx[bs : bs + batch_size]
                h_sl = tr_sp["mm_hist"][b_idx]
                a_sl = tr_sp["mm_agg"][b_idx]
                p_sl = tr_sp["mm_pair"][b_idx]
                inp, tgt = assemble_batch_tensors(
                    h_sl, a_sl, p_sl, tr_sp["agg_src"], tr_sp["agg_dst"], tr_sp["agg_rel"],
                    node_types, node_role_v, node_dir_v, node_cat_v,
                    dir_train_vocab, role_train_vocab, tr_h, tr_ss, tr_sd, device,
                )
                in_fit80 = torch.from_numpy(b_idx < tail20_start_idx).to(device, non_blocking=True) if any_tail20 else None

                opt.zero_grad(set_to_none=True)
                l1, l2, l3, l4a, l4b = model(inp)
                y1, y2, y3, y4a, y4b = tgt["y1"], tgt["y2"], tgt["y3"], tgt["y4a"], tgt["y4b"]

                losses = []
                m1 = in_fit80 if (use_tail20["x1"] and in_fit80 is not None) else None
                if m1 is None:
                    losses.append(F.cross_entropy(l1, y1))
                elif m1.any():
                    losses.append(F.cross_entropy(l1[m1], y1[m1]))

                m2 = (y2 >= 0) & in_fit80 if (use_tail20["x2"] and in_fit80 is not None) else (y2 >= 0)
                if m2.any():
                    losses.append(F.cross_entropy(l2[m2], y2[m2]))

                m3 = (y3 >= 0) & in_fit80 if (use_tail20["x3"] and in_fit80 is not None) else (y3 >= 0)
                if m3.any():
                    losses.append(F.cross_entropy(l3[m3], y3[m3]))

                m4 = (y4a >= 0) & in_fit80 if (use_tail20["x4a"] and in_fit80 is not None) else (y4a >= 0)
                if m4.any():
                    l4_tot = 0.5 * (F.cross_entropy(l4a[m4], y4a[m4]) + F.cross_entropy(l4b[m4], y4b[m4]))
                    losses.append(l4_tot)

                loss = sum(losses) / float(len(losses))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"NaN/Inf loss on {ds_u} S{seed} ep={ep}!")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tr_loss_sum += float(loss.item())
                tr_steps += 1

            # Unified VAL loss across all 4 heads (using held-out tail20 for heads with use_tail20[k])
            va_s = _eval_surprises_stream(
                model, va_sp["mm_hist"], va_sp["mm_agg"], va_sp["mm_pair"],
                va_sp["agg_src"], va_sp["agg_dst"], va_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, va_h, va_ss, va_sd, va_u, device,
                indices=va_ep_idx, batch_size=eval_batch_size,
            )
            t20_s = None
            if any_tail20 and tail20_eval_idx is not None:
                t20_s = _eval_surprises_stream(
                    model, tr_sp["mm_hist"], tr_sp["mm_agg"], tr_sp["mm_pair"],
                    tr_sp["agg_src"], tr_sp["agg_dst"], tr_sp["agg_rel"],
                    node_types, node_role_v, node_dir_v, node_cat_v,
                    dir_train_vocab, role_train_vocab, tr_h, tr_ss, tr_sd, tr_u, device,
                    indices=tail20_eval_idx, batch_size=eval_batch_size,
                )

            v_losses = []
            for k in ("x1", "x2", "x3"):
                src_d = t20_s if (use_tail20[k] and t20_s is not None) else va_s
                arr = src_d[k]
                ok = np.isfinite(arr)
                if np.any(ok):
                    v_losses.append(float(np.mean(arr[ok])))
            src_4 = t20_s if (use_tail20["x4a"] and t20_s is not None) else va_s
            ok4 = np.isfinite(src_4["x4a"]) & np.isfinite(src_4["x4b"])
            if np.any(ok4):
                v_losses.append(0.5 * (float(np.mean(src_4["x4a"][ok4])) + float(np.mean(src_4["x4b"][ok4]))))
            val_loss = sum(v_losses) / max(1, len(v_losses))
            ep_sec = round(perf_counter() - t_e0, 2)
            ep_logs.append({"epoch": ep, "tr_loss": round(tr_loss_sum / max(1, tr_steps), 5), "val_loss": round(val_loss, 5), "sec": ep_sec})
            print(f"  [TRANS {ds_u} S{seed}] ep {ep}/{epochs} tr={tr_loss_sum/max(1,tr_steps):.4f} val={val_loss:.4f} ({ep_sec:.1f}s)", flush=True)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_sec = round(perf_counter() - t_tr0, 3)
        assert best_state is not None
        torch.save({
            "version": TRANS_PROTOCOL_VERSION,
            "dataset": ds_u, "seed": int(seed), "best_epoch": int(best_ep),
            "dir_vocab_size": dir_vocab_sz, "role_vocab_size": role_vocab_sz, "cat_vocab_size": cat_vocab_sz,
            "hidden": hidden, "use_tail20": use_tail20, "tail20_t_cut": tail20_t_cut,
            "model_state_dict": best_state,
        }, sdir / "best_trans_ckpt.pt")

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()

        # Full-stream VAL calibration (and full tail-20% TRAIN calibration for any head with use_tail20[k])
        t_cal0 = perf_counter()
        va_full_s = _eval_surprises_stream(
            model, va_sp["mm_hist"], va_sp["mm_agg"], va_sp["mm_pair"],
            va_sp["agg_src"], va_sp["agg_dst"], va_sp["agg_rel"],
            node_types, node_role_v, node_dir_v, node_cat_v,
            dir_train_vocab, role_train_vocab, va_h, va_ss, va_sd, va_u, device,
            batch_size=eval_batch_size,
        )
        t20_full_s = None
        if any_tail20:
            t20_idx_all = np.arange(tail20_start_idx, tr_n, dtype=np.int64)
            t20_full_s = _eval_surprises_stream(
                model, tr_sp["mm_hist"], tr_sp["mm_agg"], tr_sp["mm_pair"],
                tr_sp["agg_src"], tr_sp["agg_dst"], tr_sp["agg_rel"],
                node_types, node_role_v, node_dir_v, node_cat_v,
                dir_train_vocab, role_train_vocab, tr_h, tr_ss, tr_sd, tr_u, device,
                indices=t20_idx_all, batch_size=eval_batch_size,
            )

        # Free TRAIN pair tensors immediately BEFORE TEST extraction!
        del tr_h, tr_ss, tr_sd, tr_u, tr_sp
        gc.collect()

        # Build sorted empirical upper-tail references per task
        refs: dict[str, np.ndarray] = {}
        ref_counts: dict[str, int] = {}
        for k in ("x1", "x2", "x3", "x4a", "x4b", "u_fb"):
            src_d = t20_full_s if (use_tail20[k] and t20_full_s is not None) else va_full_s
            arr = src_d[k]
            ok = np.isfinite(arr)
            if np.any(ok):
                r_s = np.sort(arr[ok].astype(np.float32))
            else:
                r_s = np.array([0.0], dtype=np.float32)
            refs[k] = r_s
            ref_counts[k] = int(r_s.size)

        # Out-of-fold VAL event scores -> save `val_S_trans_raw.f32.mmap` & closed-window agg mean `val_S_trans_agg.npy`
        val_s_raw = _combine_calibrated_scores(va_full_s, refs, oof_blocks=5, use_train_tail_flags=use_tail20)
        mm_va_out = np.memmap(sdir / "val_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(val_s_raw.size,))
        mm_va_out[:] = val_s_raw
        mm_va_out.flush()
        del mm_va_out

        va_agg_cnt = va_sp["agg_cnt"].astype(np.float64)
        va_agg_sum = np.bincount(va_sp["mm_agg"], weights=val_s_raw.astype(np.float64), minlength=va_agg_cnt.size)
        val_s_agg = (va_agg_sum / np.maximum(va_agg_cnt, 1.0)).astype(np.float32)
        np.save(sdir / "val_S_trans_agg.npy", val_s_agg)
        del va_h, va_ss, va_sd, va_u, va_full_s, t20_full_s, val_s_raw, va_sp
        gc.collect()
        val_cal_sec = round(perf_counter() - t_cal0, 3)

        # Full-stream TEST inference -> save `test_S_trans_raw.f32.mmap` & closed-window agg mean `test_S_trans_agg.npy`
        t_te0 = perf_counter()
        te_sp = _open_split("test")
        te_h, te_ss, te_sd, te_u = extract_f2_pair_reprs_for_split(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, "test",
            node_tpl_id, tpl_w2v, te_sp["agg_to_pair"],
        )
        te_n = int(te_sp["n_raw"])
        mm_te_out = np.memmap(sdir / "test_S_trans_raw.f32.mmap", dtype=np.float32, mode="w+", shape=(te_n,))
        te_agg_sum = np.zeros(te_sp["agg_cnt"].size, dtype=np.float64)

        # Stream TEST in chunks of 2,000,000 native events to keep peak RAM tiny even on CADETS_E5!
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
            c_sc = _combine_calibrated_scores(c_surp, refs, oof_blocks=0, use_train_tail_flags=use_tail20)
            mm_te_out[s0:s1] = c_sc
            np.add.at(te_agg_sum, te_sp["mm_agg"][s0:s1], c_sc.astype(np.float64))
            del c_surp, c_sc

        mm_te_out.flush()
        del mm_te_out
        test_s_agg = (te_agg_sum / np.maximum(te_sp["agg_cnt"].astype(np.float64), 1.0)).astype(np.float32)
        assert np.all(np.isfinite(test_s_agg)), f"Non-finite test_S_trans_agg on {ds_u} S{seed}"
        np.save(sdir / "test_S_trans_agg.npy", test_s_agg)
        te_inf_sec = round(perf_counter() - t_te0, 3)

        del te_h, te_ss, te_sd, te_u, te_sp
        gc.collect()
    finally:
        lib.free_states(st_ptr)

    vram_alloc = round(torch.cuda.max_memory_allocated(device) / float(1024**2), 1)
    vram_res = round(torch.cuda.max_memory_reserved(device) / float(1024**2), 1)
    summary = {
        "version": TRANS_PROTOCOL_VERSION,
        "dataset": ds_u, "seed": int(seed),
        "num_params": n_params,
        "best_epoch": int(best_ep), "best_val_loss": round(float(best_val_loss), 6),
        "epochs_log": ep_logs,
        "use_tail20": use_tail20, "ref_counts": ref_counts,
        "f2_tr_va_sec": f2_tr_va_sec, "train_sec": train_sec,
        "val_cal_sec": val_cal_sec, "test_inf_sec": te_inf_sec,
        "total_sec": round(perf_counter() - t_all, 3),
        "peak_vram_alloc_mb": vram_alloc, "peak_vram_res_mb": vram_res,
        "peak_rss_mb": _peak_rss_mb(),
        "val_agg_stats": {
            "mean": round(float(val_s_agg.mean()), 4), "p99": round(float(np.quantile(val_s_agg, 0.99)), 4),
            "max": round(float(val_s_agg.max()), 4),
        },
        "test_agg_stats": {
            "mean": round(float(test_s_agg.mean()), 4), "p99": round(float(np.quantile(test_s_agg, 0.99)), 4),
            "max": round(float(test_s_agg.max()), 4),
        },
    }
    tmp_s = sum_p.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_s, sum_p)
    print(
        f"[TRANS {ds_u} S{seed}] DONE in {summary['total_sec']}s | ep={best_ep}/{epochs} val={best_val_loss:.4f} "
        f"| tr={train_sec}s te={te_inf_sec}s | VRAM={vram_alloc}/{vram_res}MB RSS={summary['peak_rss_mb']}MB",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    train_and_export_trans_cell(args.dataset, args.seed, epochs=args.epochs, batch_size=args.batch_size, force=args.force)


if __name__ == "__main__":
    main()
