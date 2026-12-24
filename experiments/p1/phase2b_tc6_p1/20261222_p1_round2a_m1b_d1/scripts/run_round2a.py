#!/usr/bin/env python3
"""Round 2A: First-Emission Closed-Window Audit + 5 Controlled Replay Configs (P1/H, B, B_frz, A, AB).

STRICT ISOLATION & DISCIPLINE:
  - Read-only inputs: experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/
  - All code, logs, checkpoints, TMPDIR, kernels, and deliverables written ONLY inside:
    experiments/p1/phase2b_tc6_p1/20261222_p1_round2a_m1b_d1/
  - Pure CPU (CUDA_VISIBLE_DEVICES=""), 4 threads, zero GPU touch, zero retraining.
  - Zero dataset/path/template/GT branching in detection rules; uniform cross-dataset/cross-seed rules.
  - Freezes predictions BEFORE loading TC6 GT on every cell.
  - Hard disk redline check via shutil.disk_usage before every cell (. < 15 GiB or / < 3 GiB).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import datetime
import gc
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter
from typing import Any

# Force pure-CPU + isolated temp BEFORE importing numpy/common_p1_tc6
R2A_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_round2a_m1b_d1")
R2A_SCRIPTS = R2A_ROOT / "scripts"
R2A_LOGS = R2A_ROOT / "logs"
R2A_CKPTS = R2A_ROOT / "checkpoints"
R2A_KERNELS = R2A_ROOT / "kernels"
R2A_TMP = R2A_ROOT / "tmp"

for _d in (R2A_ROOT, R2A_SCRIPTS, R2A_LOGS, R2A_CKPTS, R2A_KERNELS, R2A_TMP):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TMPDIR"] = str(R2A_TMP)
os.environ["TEMP"] = str(R2A_TMP)
os.environ["TMP"] = str(R2A_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Import frozen input modules read-only and redirect writable dirs to R2A_ROOT BEFORE importing eval_stream_cell
SRC_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g")
sys.path.insert(0, str(SRC_ROOT / "scripts"))
import common_p1_tc6 as cp1  # noqa: E402

# Copy compiled C kernels read-only into R2A_KERNELS so zero writes ever happen in SRC_ROOT
for _kf in (SRC_ROOT / "kernels").iterdir():
    if _kf.is_file():
        _dst = R2A_KERNELS / _kf.name
        if not _dst.exists() or _dst.stat().st_size != _kf.stat().st_size:
            shutil.copyfile(_kf, _dst)

cp1.OUT_ROOT = R2A_ROOT
cp1.SCRIPTS_DIR = R2A_SCRIPTS
cp1.KERNELS_DIR = R2A_KERNELS
cp1.LOGS_DIR = R2A_LOGS
cp1.TMP_ROOT = R2A_TMP
cp1.set_isolated_tmp_env()

import eval_stream_cell as esc  # noqa: E402
import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

SRC_CACHE_ROOT = SRC_ROOT / "cache"
SRC_MODELS_ROOT = SRC_ROOT / "models"
SRC_EVAL_ROOT = SRC_ROOT / "eval"

CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

# Execution order mandated by prompt: 4 high-info smoke cells first, then remaining 26 cells (heaviest last)
SMOKE_CELLS: tuple[tuple[str, int], ...] = (
    ("CLEARSCOPE_E3", 2),
    ("CLEARSCOPE_E3", 1),
    ("CLEARSCOPE_E3", 4),
    ("THEIA_E3", 0),
)
REMAINING_CELLS: tuple[tuple[str, int], ...] = (
    ("CLEARSCOPE_E3", 0), ("CLEARSCOPE_E3", 3),
    ("THEIA_E3", 1), ("THEIA_E3", 2), ("THEIA_E3", 3), ("THEIA_E3", 4),
    ("CLEARSCOPE_E5", 0), ("CLEARSCOPE_E5", 1), ("CLEARSCOPE_E5", 2), ("CLEARSCOPE_E5", 3), ("CLEARSCOPE_E5", 4),
    ("CADETS_E3", 0), ("CADETS_E3", 1), ("CADETS_E3", 2), ("CADETS_E3", 3), ("CADETS_E3", 4),
    ("THEIA_E5", 0), ("THEIA_E5", 1), ("THEIA_E5", 2), ("THEIA_E5", 3), ("THEIA_E5", 4),
    ("CADETS_E5", 0), ("CADETS_E5", 1), ("CADETS_E5", 2), ("CADETS_E5", 3), ("CADETS_E5", 4),
)
ALL_30_CELLS: tuple[tuple[str, int], ...] = SMOKE_CELLS + REMAINING_CELLS

CONFIGS_R2A: tuple[str, ...] = ("P1/H", "B", "B_frz", "A", "AB")
NT_NAMES: dict[int, str] = {0: "Subject", 1: "File", 2: "Netflow"}

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0


# =============================================================================
# 1. Disk Safety & Provenance-Tracking M1b + Variant B Attribution
# =============================================================================

def check_disk_redline(context: str) -> tuple[bool, dict[str, float]]:
    du_root = shutil.disk_usage("/")
    du_data = shutil.disk_usage(".")
    info = {
        "root_free_gib": round(du_root.free / float(1024**3), 3),
        "data_free_gib": round(du_data.free / float(1024**3), 3),
    }
    ok = (info["data_free_gib"] >= DISK_REDLINE_DATA_GIB) and (info["root_free_gib"] >= DISK_REDLINE_ROOT_GIB)
    if not ok:
        cp1.log(
            f"[DISK_REDLINE] {context}: /={info['root_free_gib']:.2f}GiB (<{DISK_REDLINE_ROOT_GIB}) "
            f"or .={info['data_free_gib']:.2f}GiB (<{DISK_REDLINE_DATA_GIB}) -> SAFE EXIT!"
        )
    return ok, info


def compute_m1b_corroboration_r2a(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    un: np.ndarray,
    *,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
    """Exact mirror of compute_m1b_corroboration_decomp + deterministic top supporting edge provenance."""
    out: dict[int, dict[str, Any]] = {}
    if not reg_eids:
        return out

    fwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    bwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    nodes_in_rec: set[int] = set()
    for eid in reg_eids:
        u, v = int(graph.src[eid]), int(graph.dst[eid])
        if u == v:
            continue
        tf_e = int(graph.t_first[eid])
        tl_e = int(graph.t_last[eid])
        fwd[u].append((tf_e, tl_e, v, eid))
        bwd[v].append((tf_e, tl_e, u, eid))
        nodes_in_rec.add(u)
        nodes_in_rec.add(v)
    for u in fwd:
        fwd[u].sort(key=lambda x: x[0])
    for v in bwd:
        bwd[v].sort(key=lambda x: x[0])

    edge_base_supp: dict[int, float] = {}
    edge_pair: dict[int, tuple[int, int]] = {}
    edge_coarse: dict[int, tuple[int, int, int]] = {}
    edge_st: dict[int, int] = {}
    for eid in reg_eids:
        qv = float(q_scores[eid])
        if qv >= tau_weak:
            u, v = int(graph.src[eid]), int(graph.dst[eid])
            w_fam = math.sqrt(float(graph.node_gamma[u]) * float(graph.node_gamma[v]))
            edge_base_supp[eid] = w_fam * qv
        else:
            edge_base_supp[eid] = 0.0
        edge_pair[eid] = graph.edge_pair_key(eid)
        edge_coarse[eid] = graph.edge_coarse_key(eid)
        edge_st[eid] = int(graph.edge_stage[eid])

    use_iv = graph.use_interval

    for x in sorted(nodes_in_rec):
        is_terminal = x in term_nom_edge
        nom_eid = term_nom_edge.get(x, -1)
        nom_pair = edge_pair.get(nom_eid) if nom_eid >= 0 else None
        nom_coarse = edge_coarse.get(nom_eid) if nom_eid >= 0 else None
        nom_st = edge_st.get(nom_eid, -1) if nom_eid >= 0 else -1
        nom_tf = int(graph.t_first[nom_eid]) if nom_eid >= 0 else None
        nom_tl = int(graph.t_last[nom_eid]) if nom_eid >= 0 else None

        is_passive_x = int(graph.node_types[x]) in (1, 2)
        if nom_tf is not None and nom_tl is not None:
            t_anchor_lo = nom_tf - window_ns
            t_anchor_hi = nom_tl + window_ns
            nom_in = int(graph.dst[nom_eid]) == x
            nom_out = int(graph.src[nom_eid]) == x
        else:
            inc_tf = [e[0] for e in fwd.get(x, ())] + [e[0] for e in bwd.get(x, ())]
            inc_tl = [e[1] for e in fwd.get(x, ())] + [e[1] for e in bwd.get(x, ())]
            t_anchor_lo = min(inc_tf) - window_ns if inc_tf else 0
            t_anchor_hi = max(inc_tl) + window_ns if inc_tl else 0
            nom_in = False
            nom_out = False

        supp_edge_min_hop: dict[int, int] = {}

        f_lo = nom_tf if (is_passive_x and nom_tf is not None and nom_in) else t_anchor_lo
        f_best_t: dict[int, int] = {}
        fq: deque[tuple[int, int, int]] = deque()
        for tf_e, tl_e, nxt, eid in fwd.get(x, ()):
            if tl_e < f_lo or tf_e > t_anchor_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[nxt]:
                arr = max(f_lo, tf_e) if use_iv else tf_e
                pt = f_best_t.get(nxt)
                if pt is None or arr < pt:
                    f_best_t[nxt] = arr
                    fq.append((nxt, arr, 1))
        while fq:
            w, tw, hop = fq.popleft()
            if hop > max_corrob_hops or tw > f_best_t.get(w, tw):
                continue
            for tf_e, tl_e, nxt, eid in fwd.get(w, ()):
                if tl_e < tw or tf_e > t_anchor_hi:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[nxt]:
                    arr = max(tw, tf_e) if use_iv else tf_e
                    pt = f_best_t.get(nxt)
                    if pt is None or arr < pt:
                        f_best_t[nxt] = arr
                        fq.append((nxt, arr, hop + 1))

        b_hi = nom_tl if (is_passive_x and nom_tl is not None and nom_out) else t_anchor_hi
        b_best_t: dict[int, int] = {}
        bq: deque[tuple[int, int, int]] = deque()
        for tf_e, tl_e, prv, eid in bwd.get(x, ()):
            if tl_e < t_anchor_lo or tf_e > b_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[prv]:
                dep = min(b_hi, tl_e) if use_iv else tf_e
                pt = b_best_t.get(prv)
                if pt is None or dep > pt:
                    b_best_t[prv] = dep
                    bq.append((prv, dep, 1))
        while bq:
            w, tw, hop = bq.popleft()
            if hop > max_corrob_hops or tw < b_best_t.get(w, tw):
                continue
            for tf_e, tl_e, prv, eid in bwd.get(w, ()):
                if tf_e > tw or tl_e < t_anchor_lo:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[prv]:
                    dep = min(tw, tl_e) if use_iv else tf_e
                    pt = b_best_t.get(prv)
                    if pt is None or dep > pt:
                        b_best_t[prv] = dep
                        bq.append((prv, dep, hop + 1))

        gamma_x = float(graph.node_gamma[x])
        self_q = float(q_scores[nom_eid]) if (is_terminal and nom_eid >= 0) else 0.0

        # cg -> (wd, stage, best_eid, dh) with deterministic tie-break via _tie_edge
        coarse_gmax: dict[tuple[int, int, int], tuple[float, int, int, int]] = {}
        for eid, dh in supp_edge_min_hop.items():
            bw = edge_base_supp.get(eid, 0.0)
            if bw <= 0.0:
                continue
            if nom_eid >= 0 and (eid == nom_eid or edge_pair[eid] == nom_pair or edge_coarse[eid] == nom_coarse):
                continue
            wd = bw * (hop_decay ** dh)
            cg = edge_coarse[eid]
            prev_c = coarse_gmax.get(cg)
            if prev_c is None or wd > prev_c[0] or (
                wd == prev_c[0] and esc._tie_edge(graph, eid, un) < esc._tie_edge(graph, prev_c[2], un)
            ):
                coarse_gmax[cg] = (wd, edge_st[eid], eid, dh)

        if not coarse_gmax:
            continue
        min_req = 1 if is_terminal else 2
        if len(coarse_gmax) < min_req:
            continue
        sts_present = {z[1] for z in coarse_gmax.values()}
        ok_st = any(st != nom_st for st in sts_present) if is_terminal else (len(sts_present) >= 2)
        if not ok_st:
            continue

        ranked = sorted(coarse_gmax.values(), key=lambda z: (-z[0], esc._tie_edge(graph, z[2], un)))[:top_m_groups]
        c_vals = [z[0] for z in ranked]
        top_eids = [int(z[2]) for z in ranked]
        top_eid = top_eids[0]
        top_dh = int(ranked[0][3])

        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            sc = gamma_x * (self_q + ext)
            out[x] = {
                "corrob": sc,
                "is_terminal": True,
                "gamma_self": gamma_x * self_q,
                "gamma_ext": gamma_x * ext,
                "nom_eid": int(nom_eid),
                "top_eid": top_eid,
                "top_dh": top_dh,
                "top_eids": top_eids,
            }
        else:
            k_rest = len(c_vals) - 1
            rest = (
                0.25 * (sum(c_vals[1:]) / float(k_rest)) * (1.0 + 0.5 * math.log(float(k_rest)))
                if k_rest > 0
                else 0.0
            )
            sc = gamma_x * 0.85 * (c_vals[0] + rest)
            out[x] = {
                "corrob": sc,
                "is_terminal": False,
                "gamma_self": 0.0,
                "gamma_ext": sc,
                "nom_eid": -1,
                "top_eid": top_eid,
                "top_dh": top_dh,
                "top_eids": top_eids,
            }
    return out


def _attribution_r2a(
    g: Any,
    ev: dict[str, Any],
    q: np.ndarray,
    tw: float,
    un: np.ndarray,
) -> dict[str, Any]:
    """Compute exact original D1 attribution AND Variant B full-coverage propagation attribution.

    LOCKED VARIANT B DEFINITION (uniform across all 30 cells, VAL OOF & TEST):
      - Subject (node_type == 0): untouched (m = 1).
      - Original direct D1 candidates (passive x in edges_p, i.e., is_terminal == True in winning region):
        untouched — exact original D1 key (actor, win, rel, inflow, node_cat_id) & m_d1, no double damping.
      - Un-damped passive propagation candidates (passive x in best & x not in edges_p, i.e., is_terminal == False,
        pure M1b propagation d=0, p=corrob):
        trace dominant supporting edge e_top of c_vals[0] (strictly >74.8% of score; tie-break via _tie_edge),
        resolve source_actor = g.edge_actor[e_top] (fallback to ranked c_vals[1:] if non-Subject).
        If source_actor is a Subject (node_type == 0):
          prop_key = (source_actor, t_first[e_top] // WINDOW_NS_15M, 'm1b_prop', node_cat_id[x])
          m_prop = count of distinct currently visible passive entities sharing prop_key in this window
                   (strictly BEFORE threshold filtering, V1, and emitted deduplication)
          co_new = 0 + p / sqrt(m_prop).
        If no Subject actor can be mapped: keep original score (m = 1), never merge unknown sources,
        and record unmapped count.
    """
    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}

    for region in ev["regions"]:
        nom = be._extract_region_terminals(g, region, q, tw)
        cm = compute_m1b_corroboration_r2a(g, region, nom, q, tw, un)
        for n, r in cm.items():
            prev = best.get(n)
            if prev is None or r["corrob"] > prev["corrob"] or (
                r["corrob"] == prev["corrob"]
                and esc._tie_edge(g, r["top_eid"], un) < esc._tie_edge(g, prev["top_eid"], un)
            ):
                best[n] = r
        for e in region:
            if float(q[e]) < tw:
                continue
            for n in (int(g.src[e]), int(g.dst[e])):
                if n not in nom or float(q[e]) != float(q[nom[n]]):
                    continue
                r = cm.get(n)
                strength = r["corrob"] if r else 0.0
                k = (-strength, -float(q[e]) if not strength else 0.0, *esc._tie_edge(g, e, un))
                if n not in ranks or k < ranks[n]:
                    ranks[n] = k
                    pool[n] = int(e)

    # Exact parity assertion against backend's ev["node_corrob"]
    assert best.keys() == ev["node_corrob"].keys() and all(
        abs(v["corrob"] - float(ev["node_corrob"][k])) < 1e-10 for k, v in best.items()
    ), "compute_m1b_corroboration_r2a diverged from backend node_corrob!"

    # Original D1 (exact parity with eval_stream_cell._attribution)
    edges_d1 = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys_d1 = {n: esc._coorigin_key(g, n, e) for n, e in edges_d1.items()}
    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}

    # Variant B: passive propagated nodes NOT covered by original D1 (passive x in best and x not in edges_d1)
    prop_keys: dict[int, tuple[Any, ...]] = {}
    prop_src_info: dict[int, dict[str, Any]] = {}
    n_prop_candidates = 0
    n_prop_unmapped = 0

    for n, r in best.items():
        if int(g.node_types[n]) == 0:
            continue
        if n in edges_d1:
            continue
        n_prop_candidates += 1
        mapped_actor = -1
        mapped_eid = -1
        for cand_eid in r["top_eids"]:
            act_n = int(g.edge_actor[cand_eid])
            if int(g.node_types[act_n]) == 0:
                mapped_actor = act_n
                mapped_eid = int(cand_eid)
                break
        if mapped_actor >= 0:
            win_b = int(g.t_first[mapped_eid]) // cp1.WINDOW_NS_15M
            pk = (mapped_actor, win_b, "m1b_prop", int(g.node_cat_id[n]))
            prop_keys[n] = pk
            prop_src_info[n] = {
                "mapped": True,
                "source_actor": mapped_actor,
                "source_eid": mapped_eid,
                "source_win": win_b,
                "top_dh": int(r["top_dh"]),
                "prop_key": pk,
            }
        else:
            n_prop_unmapped += 1
            prop_src_info[n] = {
                "mapped": False,
                "source_actor": -1,
                "source_eid": int(r["top_eid"]),
                "source_win": -1,
                "top_dh": int(r["top_dh"]),
                "prop_key": ("unmapped", int(n)),
            }

    cnt_prop = Counter(prop_keys.values())
    ms_prop_all = {n: cnt_prop[k] for n, k in prop_keys.items()}
    ms_prop_gt1 = {n: m for n, m in ms_prop_all.items() if m > 1}

    return {
        "best": best,
        "edges_d1": edges_d1,
        "keys_d1": keys_d1,
        "ms_d1": ms_d1,
        "prop_keys": prop_keys,
        "prop_src_info": prop_src_info,
        "ms_prop_all": ms_prop_all,
        "ms_prop_gt1": ms_prop_gt1,
        "n_prop_candidates": n_prop_candidates,
        "n_prop_unmapped": n_prop_unmapped,
    }


def _apply_damping_b(
    co_d1: np.ndarray,
    ix: np.ndarray,
    ms_prop_gt1: dict[int, int],
) -> np.ndarray:
    """Apply Variant B 1/sqrt(m) damping ONLY to non-D1 passive propagated nodes (zero double damping)."""
    out = co_d1.copy()
    if ms_prop_gt1:
        nids = list(ms_prop_gt1.keys())
        p = np.searchsorted(ix, nids)
        out[p] /= np.sqrt(np.asarray(list(ms_prop_gt1.values()), dtype=np.float64))
    return out


# =============================================================================
# 2. Shared-Horizon Strictly Causal Streaming Engine for Round 2A
# =============================================================================

def run_stream_r2a(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    bundle: dict[str, Any],
    node_seen: np.ndarray,
    un: np.ndarray,
    cal_pot: Any,
    m_pot: dict[str, Any],
    config_specs: dict[str, dict[str, Any]],
    vb_s_attr_by_nid: np.ndarray | None = None,
    vc_zstd: Any | None = None,
    vc_sknn: Any | None = None,
    vc_fus: Any | None = None,
    t_test_end_ns: int | None = None,
    collect_null_only: bool = False,
    capture_p1h_first_emit_audit: bool = False,
    capture_prop_m_dist: bool = False,
    tick_ns: int = cp1.WINDOW_NS_15M,
) -> dict[str, Any]:
    """Single-pass shared-horizon streaming replay for P1/H, B, B_frz, A, AB.

    All configs share identical (cal_pot, m_pot, tau, g_hz, evp, attribution, View C cache),
    while maintaining completely independent gating, V1 evaluation, and emitted state.
    ZERO GT is read inside this function.
    """
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_gamma = bundle["node_gamma"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)

    def _empty_res() -> dict[str, Any]:
        return {
            "configs": {
                cname: {
                    "emitted_alerts": {},
                    "max_co_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_si_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_ext_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "ever_term_by_nid": np.zeros(num_nodes, dtype=np.bool_),
                    "n_candidates_corrob": 0,
                }
                for cname in config_specs
            },
            "p1h_first_emit_audit": {},
            "prop_stats": {
                "n_prop_candidates": 0,
                "n_prop_unmapped": 0,
                "m_dist_all_prop_candidates": Counter(),
                "m_dist_p1h_above_thr_prop": Counter(),
                "top_prop_clusters": {},
            },
            "ab_vs_a_exact_co_equal": True,
            "ab_vs_a_diff_count": 0,
            "wall_s": round(perf_counter() - t0, 4),
        }

    if n_e == 0:
        return _empty_res()

    if n_e > 1 and np.any(tf_all[1:] < tf_all[:-1]):
        ord_e = np.argsort(tf_all, kind="mergesort")
        ev_s = esc._slice_events(ev_stream, ord_e)
        sc_s = np.asarray(raw_edge_scores[ord_e], dtype=np.float32)
    else:
        ev_s = ev_stream
        sc_s = np.asarray(raw_edge_scores, dtype=np.float32)

    src_s = np.asarray(ev_s["src"], dtype=np.int32)
    dst_s = np.asarray(ev_s["dst"], dtype=np.int32)
    tf_s = np.asarray(ev_s["t_first"], dtype=np.int64)
    tl_s = np.asarray(ev_s["t_last"], dtype=np.int64)
    cnt_s = np.asarray(ev_s["count"], dtype=np.int32)
    rel_s = np.asarray(ev_s["rel"], dtype=np.int8)
    ewin_s = (tf_s // tick_ns).astype(np.int64)

    if t_test_end_ns is None:
        t_test_end_ns = int(tl_s.max())

    w_change = np.flatnonzero(ewin_s[1:] != ewin_s[:-1]) + 1
    w_starts = np.r_[0, w_change]
    w_ends = np.r_[w_change, n_e]
    uniq_wins = ewin_s[w_starts]
    n_closed_w = int(len(uniq_wins))

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, node_gamma)
    qp_all = cal_pot.transform(x_all)
    if not np.all(np.isfinite(qp_all)):
        raise RuntimeError("NaN/Inf detected in POT-transformed edge scores qp_all!")

    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)

    need_vc = (
        (not collect_null_only)
        and (vc_zstd is not None)
        and (vc_sknn is not None)
        and (vc_fus is not None)
        and (vb_s_attr_by_nid is not None)
    )
    vc_streamer = cp1.CausalViewCStreamerR10M(num_nodes, node_types, num_rels=cp1.NUM_RELS_R10M, zstd=vc_zstd)

    cfg_state: dict[str, dict[str, Any]] = {
        cname: {
            "emitted_alerts": {},
            "max_co_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "max_si_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "max_ext_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "ever_term_by_nid": np.zeros(num_nodes, dtype=np.bool_),
            "corrob_nodes_seen": set(),
        }
        for cname in config_specs
    }

    tw_p = float(m_pot["weak"])
    st_p = float(m_pot["strong"])
    pr_p = float(m_pot["pair"])
    if not collect_null_only:
        taus_set = {round(float(spec["tau"]), 12) for spec in config_specs.values()}
        assert len(taus_set) == 1, f"Shared-horizon batch must share identical tau, got {taus_set}"
        min_tau = float(next(iter(config_specs.values()))["tau"])
    else:
        min_tau = 0.0

    p1h_first_emit_audit: dict[int, dict[str, Any]] = {}
    n_prop_cand_total = 0
    n_prop_unmapped_total = 0
    m_dist_all_prop: Counter[int] = Counter()
    m_dist_p1h_above_thr_prop: Counter[int] = Counter()
    top_prop_clusters: dict[tuple[Any, ...], dict[str, Any]] = {}
    ab_vs_a_exact_co_equal = True
    ab_vs_a_diff_count = 0

    thr_p1h_ref = float(config_specs["P1/H"]["thr"]) if ("P1/H" in config_specs and not collect_null_only) else None

    hz_ptr = 0
    try:
        for wi in range(n_closed_w):
            t_w0 = perf_counter()
            w_cur = int(uniq_wins[wi])
            window_end_ns = (w_cur + 1) * tick_ns
            is_pre_test_end = window_end_ns <= int(t_test_end_ns)
            s0, e0 = int(w_starts[wi]), int(w_ends[wi])

            w_src = src_s[s0:e0]
            w_dst = dst_s[s0:e0]
            w_tl = tl_s[s0:e0]
            w_cnt = cnt_s[s0:e0]
            w_rel = rel_s[s0:e0]
            qp_w = qp_all[s0:e0]

            np.maximum.at(max_tl_causal, w_src, w_tl)
            np.maximum.at(max_tl_causal, w_dst, w_tl)
            vc_streamer.ingest_window(w_src, w_dst, w_cnt, w_rel, deg_causal_out=deg_causal)

            w_si_s = node_gamma[w_src].astype(np.float64) * qp_w
            w_si_d = node_gamma[w_dst].astype(np.float64) * qp_w
            for cname in config_specs:
                st_d = cfg_state[cname]
                np.maximum.at(st_d["max_si_by_nid"], w_src, w_si_s)
                np.maximum.at(st_d["max_si_by_nid"], w_dst, w_si_d)

            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start = int(w_starts[hz_ptr])
            hz_end = e0

            has_cand = bool(np.any(qp_w >= tw_p))
            if not has_cand and not collect_null_only:
                sub_s_m = node_types[w_src] == 0
                sub_d_m = node_types[w_dst] == 0
                if (np.any(sub_s_m) and float(w_si_s[sub_s_m].max()) > min_tau) or (
                    np.any(sub_d_m) and float(w_si_d[sub_d_m].max()) > min_tau
                ):
                    has_cand = True
            if not has_cand:
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = esc._slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_pass_m = ~hz_sub_m
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                node_gamma, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )

            evp = tf.eval_split_m1b_v2(
                g_hz, hz_uniq, qp_hz, tw_p, st_p, pr_p, hz_hours,
                enable_proc_bridge=False, max_proc_fanout=16,
            )
            attr = _attribution_r2a(g_hz, evp, qp_hz, tw_p, un)
            best_p = attr["best"]
            edges_p = attr["edges_d1"]
            keys_p = attr["keys_d1"]
            ms_p = attr["ms_d1"]
            prop_src_info = attr["prop_src_info"]
            ms_prop_all = attr["ms_prop_all"]
            ms_prop_gt1 = attr["ms_prop_gt1"]

            n_prop_cand_total += attr["n_prop_candidates"]
            n_prop_unmapped_total += attr["n_prop_unmapped"]

            # Compute exact causal-horizon own effective edge >= tw (exact source-code >= on q and gamma*q)
            loc_s = np.searchsorted(hz_uniq, ev_hz["src"])
            loc_d = np.searchsorted(hz_uniq, ev_hz["dst"])
            hz_max_q = np.zeros(hz_uniq.size, dtype=np.float64)
            hz_max_eff = np.zeros(hz_uniq.size, dtype=np.float64)
            np.maximum.at(hz_max_q, loc_s, qp_hz)
            np.maximum.at(hz_max_q, loc_d, qp_hz)
            np.maximum.at(hz_max_eff, loc_s, node_gamma[ev_hz["src"]].astype(np.float64) * qp_hz)
            np.maximum.at(hz_max_eff, loc_d, node_gamma[ev_hz["dst"]].astype(np.float64) * qp_hz)
            has_own_eff_ge_tw = (hz_max_q >= tw_p) & (hz_max_eff >= tw_p)

            term_hz = np.zeros(hz_uniq.size, dtype=np.bool_)
            ext_hz = np.zeros(hz_uniq.size, dtype=np.float64)
            if best_p:
                pb = np.searchsorted(hz_uniq, list(best_p))
                term_hz[pb] = [v["is_terminal"] for v in best_p.values()]
                ext_hz[pb] = [v["gamma_ext"] for v in best_p.values()]

            co_raw = evp["corrob_arr"]
            si_raw = evp["single_attr"]

            # Compute the 4 distinct co_hz transforms ONCE per closed window
            co_d1 = esc._apply_damping(co_raw, hz_uniq, "D1", ms_p)
            co_b = _apply_damping_b(co_d1, hz_uniq, ms_prop_gt1)
            gate_a_zero = hz_pass_m & (~has_own_eff_ge_tw)
            co_a = np.where(gate_a_zero, 0.0, co_d1)
            co_ab = np.where(gate_a_zero, 0.0, co_b)

            diff_ab_a = int(np.count_nonzero(np.abs(co_ab - co_a) > 1e-12))
            if diff_ab_a > 0:
                ab_vs_a_exact_co_equal = False
                ab_vs_a_diff_count += diff_ab_a

            co_by_mode = {
                "D1": co_d1,
                "B": co_b,
                "A": co_a,
                "AB": co_ab,
            }

            if capture_prop_m_dist and prop_src_info:
                p_nids = list(prop_src_info.keys())
                p_pos = np.searchsorted(hz_uniq, p_nids)
                for p_i, nid_p in zip(p_pos.tolist(), p_nids):
                    m_v = int(ms_prop_all.get(nid_p, 1))
                    m_dist_all_prop[m_v] += 1
                    cr = float(co_d1[p_i])
                    cb = float(co_b[p_i])
                    if thr_p1h_ref is not None and cr > thr_p1h_ref:
                        m_dist_p1h_above_thr_prop[m_v] += 1
                    sinfo = prop_src_info[nid_p]
                    if sinfo["mapped"]:
                        pk = sinfo["prop_key"]
                        cl = top_prop_clusters.get(pk)
                        if cl is None:
                            cl = {
                                "source_actor": int(sinfo["source_actor"]),
                                "source_win": int(sinfo["source_win"]),
                                "cat_id": int(pk[3]),
                                "max_m": 0,
                                "nids": set(),
                                "nids_above_p1h": set(),
                                "nids_surv_b_frz": set(),
                                "max_co_raw": 0.0,
                                "max_co_b": 0.0,
                            }
                            top_prop_clusters[pk] = cl
                        if m_v > cl["max_m"]:
                            cl["max_m"] = m_v
                        cl["nids"].add(nid_p)
                        if thr_p1h_ref is not None and cr > thr_p1h_ref:
                            cl["nids_above_p1h"].add(nid_p)
                        if thr_p1h_ref is not None and cb > thr_p1h_ref:
                            cl["nids_surv_b_frz"].add(nid_p)
                        if cr > cl["max_co_raw"]:
                            cl["max_co_raw"] = cr
                        if cb > cl["max_co_b"]:
                            cl["max_co_b"] = cb

            reg_max_tl_by_node: dict[int, int] = {}
            if not collect_null_only and evp["regions"]:
                tl_hz = ev_hz["t_last"]
                src_hz_a = ev_hz["src"]
                dst_hz_a = ev_hz["dst"]
                for reg in evp["regions"]:
                    if not reg:
                        continue
                    r_arr = np.fromiter(reg, dtype=np.int64, count=len(reg))
                    r_tl = int(tl_hz[r_arr].max())
                    for e_id in reg:
                        u_n = int(src_hz_a[e_id])
                        v_n = int(dst_hz_a[e_id])
                        if r_tl > reg_max_tl_by_node.get(u_n, -1):
                            reg_max_tl_by_node[u_n] = r_tl
                        if r_tl > reg_max_tl_by_node.get(v_n, -1):
                            reg_max_tl_by_node[v_n] = r_tl

            vc_u_cache_win: dict[int, float] = {}

            for cname, cspec in config_specs.items():
                st_d = cfg_state[cname]
                mode = cspec["mode"]
                co_hz = co_by_mode[mode]

                np.maximum.at(st_d["max_co_by_nid"], hz_uniq, co_hz)
                np.maximum.at(st_d["max_si_by_nid"], hz_uniq, si_raw)
                np.maximum.at(st_d["max_ext_by_nid"], hz_uniq, ext_hz)
                if np.any(term_hz):
                    st_d["ever_term_by_nid"][hz_uniq[term_hz]] = True
                if not collect_null_only:
                    pos_co = np.flatnonzero(co_hz > 0.0)
                    if pos_co.size:
                        st_d["corrob_nodes_seen"].update(hz_uniq[pos_co].tolist())

                if collect_null_only:
                    continue

                thr_v = float(cspec["thr"])
                tau_v = float(cspec["tau"])
                t1_pre = (co_hz > thr_v) & (co_hz > 0.0)
                t2_hz = (~t1_pre) & hz_sub_m & (~node_seen[hz_uniq]) & (si_raw > tau_v) & (si_raw > 0.0)

                emitted = st_d["emitted_alerts"]
                pass_pos = [p for p in np.flatnonzero(t1_pre & hz_pass_m).tolist() if int(hz_uniq[p]) not in emitted]
                veto_hz = np.ones(hz_uniq.size, dtype=np.bool_)
                if pass_pos and need_vc:
                    need_nids = [int(hz_uniq[p]) for p in pass_pos if int(hz_uniq[p]) not in vc_u_cache_win]
                    if need_nids:
                        q_arr = np.asarray(need_nids, dtype=np.int32)
                        Z_q = vc_streamer.materialize(q_arr)
                        nt_q = node_types[q_arr]
                        s_str_q = vc_sknn.score(Z_q, nt_q)
                        s_attr_q = vb_s_attr_by_nid[q_arr]
                        _, _, u_q = vc_fus.transform_u(s_attr_q, s_str_q, nt_q)
                        for nid_i, uv in zip(need_nids, u_q.tolist()):
                            vc_u_cache_win[nid_i] = float(uv)
                    for p in pass_pos:
                        veto_hz[p] = vc_u_cache_win[int(hz_uniq[p])] >= 0.99

                t1_hz = t1_pre & veto_hz
                al_hz = t1_hz | t2_hz
                new_positions = np.flatnonzero(al_hz).tolist()
                if new_positions:
                    emit_proc_ms = (perf_counter() - t_w0) * 1000.0
                    for pos in new_positions:
                        nid = int(hz_uniq[pos])
                        if nid in emitted:
                            continue
                        tier_v = 1 if bool(t1_hz[pos]) else 2
                        e_attr = edges_p.get(nid, -1)
                        if tier_v == 2:
                            e_attr = esc._incident_best_edge(g_hz, nid, qp_hz, un)
                        if mode in ("B", "AB") and tier_v == 1 and nid in attr["prop_keys"]:
                            q1_key = attr["prop_keys"][nid]
                        else:
                            q1_key = esc._coorigin_key(g_hz, nid, e_attr)

                        if tier_v == 1 and nid in reg_max_tl_by_node:
                            ev_t_ns = int(reg_max_tl_by_node[nid])
                        elif e_attr >= 0:
                            ev_t_ns = int(g_hz.t_last[e_attr])
                        else:
                            ev_t_ns = int(max_tl_causal[nid])
                        if ev_t_ns > window_end_ns:
                            ev_t_ns = window_end_ns

                        if tier_v == 1:
                            aq_score = 1000.0 + float(co_hz[pos]) / max(thr_v, 1e-6)
                        else:
                            aq_score = 500.0 + float(si_raw[pos]) / max(tau_v, 1e-6)

                        emitted[nid] = {
                            "nid": nid,
                            "uuid": un[nid].decode("ascii"),
                            "emit_win": w_cur,
                            "tier": tier_v,
                            "score": float(co_hz[pos] if tier_v == 1 else si_raw[pos]),
                            "aq_score": float(aq_score),
                            "co": float(co_hz[pos]),
                            "si": float(si_raw[pos]),
                            "event_time_ns": ev_t_ns,
                            "window_end_ns": int(window_end_ns),
                            "emit_time_ns": int(window_end_ns),
                            "emitted_pre_test_end": bool(is_pre_test_end),
                            "window_close_to_emit_ms": round(emit_proc_ms, 4),
                            "q1_group_tuple": q1_key,
                        }

                        # Capture exact first-emission closed-window forensics for P1/H (UNLABELED!)
                        if capture_p1h_first_emit_audit and cname == "P1/H":
                            nt_v = int(node_types[nid])
                            bp = best_p.get(nid)
                            is_term_v = bool(bp["is_terminal"]) if bp is not None else False
                            in_orig_d1 = nid in edges_p
                            orig_m = int(ms_p.get(nid, 1))
                            orig_key = keys_p.get(nid)
                            sinfo = prop_src_info.get(nid)

                            if tier_v == 2:
                                branch = "T2_single_subject"
                                ev_src = "t2_inc_edge"
                                src_act = int(g_hz.edge_actor[e_attr]) if e_attr >= 0 else nid
                                b_prop_attr = False
                                b_prop_unm = False
                                b_m_val = 1
                                b_win = int(g_hz.t_first[e_attr]) // cp1.WINDOW_NS_15M if e_attr >= 0 else w_cur
                                top_dh_v = 0
                            elif nt_v == 0:
                                branch = "T1_subject_direct" if is_term_v else "T1_subject_prop"
                                ev_src = "nom_edge" if is_term_v else "m1b_c0_edge"
                                src_act = int(g_hz.edge_actor[e_attr]) if (is_term_v and e_attr >= 0) else (
                                    int(g_hz.edge_actor[bp["top_eid"]]) if bp is not None else nid
                                )
                                b_prop_attr = False
                                b_prop_unm = False
                                b_m_val = 1
                                b_win = int(g_hz.t_first[e_attr]) // cp1.WINDOW_NS_15M if (is_term_v and e_attr >= 0) else (
                                    int(g_hz.t_first[bp["top_eid"]]) // cp1.WINDOW_NS_15M if bp is not None else w_cur
                                )
                                top_dh_v = int(bp["top_dh"]) if bp is not None else -1
                            elif in_orig_d1:
                                branch = "T1_passive_direct_d1"
                                ev_src = "nom_edge"
                                src_act = int(g_hz.edge_actor[e_attr]) if e_attr >= 0 else -1
                                b_prop_attr = False
                                b_prop_unm = False
                                b_m_val = orig_m
                                b_win = int(g_hz.t_first[e_attr]) // cp1.WINDOW_NS_15M if e_attr >= 0 else -1
                                top_dh_v = 0
                            else:
                                branch = "T1_passive_prop_bypass"
                                ev_src = "m1b_c0_edge" if (sinfo and sinfo["mapped"]) else "unmapped"
                                src_act = int(sinfo["source_actor"]) if sinfo else -1
                                b_prop_attr = bool(sinfo and sinfo["mapped"])
                                b_prop_unm = bool(sinfo and not sinfo["mapped"])
                                b_m_val = int(ms_prop_all.get(nid, 1))
                                b_win = int(sinfo["source_win"]) if sinfo else -1
                                top_dh_v = int(sinfo["top_dh"]) if sinfo else -1

                            p1h_first_emit_audit[nid] = {
                                "nid": nid,
                                "uuid": un[nid].decode("ascii"),
                                "node_type": NT_NAMES[nt_v],
                                "tpl_id": int(node_tpl_id[nid]),
                                "cat_id": int(node_cat_id[nid]),
                                "emit_win": w_cur,
                                "tier": tier_v,
                                "is_terminal": is_term_v,
                                "has_own_eff_ge_tw": bool(has_own_eff_ge_tw[pos]),
                                "has_own_q_ge_tw": bool(hz_max_q[pos] >= tw_p),
                                "own_max_eff_win": round(float(hz_max_eff[pos]), 6),
                                "own_max_q_win": round(float(hz_max_q[pos]), 6),
                                "gamma": round(float(node_gamma[nid]), 6),
                                "branch": branch,
                                "evidence_source": ev_src,
                                "source_actor_nid": src_act,
                                "source_actor_tpl_id": int(node_tpl_id[src_act]) if src_act >= 0 else -1,
                                "source_win": b_win,
                                "top_dh": top_dh_v,
                                "orig_in_d1": in_orig_d1,
                                "orig_d1_m": orig_m,
                                "orig_d1_key_str": (
                                    f"act={orig_key[0]}|w={orig_key[1]}|r={orig_key[2]}|inf={int(orig_key[3])}|cat={orig_key[4]}"
                                    if (orig_key is not None and len(orig_key) == 5)
                                    else ("node_self" if orig_key is not None else "none")
                                ),
                                "b_prop_attributed": b_prop_attr,
                                "b_prop_unmapped": b_prop_unm,
                                "b_m": b_m_val,
                                "co_raw": round(float(co_raw[pos]), 6),
                                "co_p1h": round(float(co_d1[pos]), 6),
                                "co_b": round(float(co_b[pos]), 6),
                                "co_a": round(float(co_a[pos]), 6),
                                "si_win": round(float(si_raw[pos]), 6),
                                "thr_p1h": round(thr_v, 6),
                                "tau_p1h": round(tau_v, 6),
                                "tw": round(tw_p, 6),
                                "v1_u": round(float(vc_u_cache_win[nid]), 6) if nid in vc_u_cache_win else None,
                                "co_b_le_thr_p1h": bool(tier_v == 1 and float(co_b[pos]) <= thr_v),
                            }
    finally:
        vc_streamer.close()

    for cname in cfg_state:
        cfg_state[cname]["n_candidates_corrob"] = len(cfg_state[cname].pop("corrob_nodes_seen"))

    return {
        "configs": cfg_state,
        "p1h_first_emit_audit": p1h_first_emit_audit,
        "prop_stats": {
            "n_prop_candidates": n_prop_cand_total,
            "n_prop_unmapped": n_prop_unmapped_total,
            "m_dist_all_prop_candidates": m_dist_all_prop,
            "m_dist_p1h_above_thr_prop": m_dist_p1h_above_thr_prop,
            "top_prop_clusters": top_prop_clusters,
        },
        "ab_vs_a_exact_co_equal": ab_vs_a_exact_co_equal,
        "ab_vs_a_diff_count": ab_vs_a_diff_count,
        "wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 3. 2-Fold Frozen H Calibration (Symmetric OOF for P1/H, B, A, AB)
# =============================================================================

def fit_2fold_h_r2a(
    *,
    bundle: dict[str, Any],
    va_scores: np.ndarray,
    un: np.ndarray,
    cal_full_std: Any,
) -> dict[str, Any]:
    """Single-pass 2-fold balanced diurnal H calibration (lower = cal_full_std.sigma_tail_)
    yielding exact thresholds for P1/H, B, A, AB symmetrically."""
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    val_full = bundle["val_full"]
    v_uniq = bundle["val_uniq"]
    gamma = bundle["node_gamma"]
    dummy_seen = np.zeros(num_nodes, dtype=np.bool_)

    def fam(z: np.ndarray, e: dict[str, np.ndarray]) -> np.ndarray:
        return tf.familiarity_edge_score(z, e["src"], e["dst"], gamma)

    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [esc._make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]
    lower_val = float(cal_full_std.sigma_tail_)

    oof_modes = {"P1/H": "D1", "B": "B", "A": "A", "AB": "AB"}
    pools_comb = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in oof_modes}
    pools_co = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in oof_modes}
    pool_si = np.zeros(len(v_uniq), dtype=np.float64)
    tau_max = 0.0

    fold_diags: list[dict[str, Any]] = []
    val_prop_cand = 0
    val_prop_unmapped = 0
    val_ab_vs_a_exact_co_equal = True
    val_ab_vs_a_diff_count = 0

    for i in range(2):
        f_fit = folds2[i]
        f_ev = folds2[1 - i]
        x_fit = fam(va_scores[f_fit["lt"]], f_fit["split"])
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        mf = esc._fit_pot_params_explicit(
            c_f, x_fit, g_f2[i], f_fit["hours"], lower=lower_val, call_tag=f"R2A_H_f{i}->f{1-i}"
        )
        fold_diags.append({"fold": f"f{i}->f{1-i}", **mf})

        res_null = run_stream_r2a(
            ev_stream=f_ev["split"],
            raw_edge_scores=va_scores[f_ev["lt"]],
            bundle=bundle,
            node_seen=dummy_seen,
            un=un,
            cal_pot=c_f,
            m_pot=mf,
            config_specs={k: {"mode": m} for k, m in oof_modes.items()},
            collect_null_only=True,
        )
        val_prop_cand += int(res_null["prop_stats"]["n_prop_candidates"])
        val_prop_unmapped += int(res_null["prop_stats"]["n_prop_unmapped"])
        if not res_null["ab_vs_a_exact_co_equal"]:
            val_ab_vs_a_exact_co_equal = False
            val_ab_vs_a_diff_count += int(res_null["ab_vs_a_diff_count"])

        u_ev = f_ev["uniq_nodes"]
        pos_ev = np.searchsorted(v_uniq, u_ev)
        si_ev = res_null["configs"]["P1/H"]["max_si_by_nid"][u_ev]
        if si_ev.size:
            tau_max = max(tau_max, float(si_ev.max()))
            np.maximum.at(pool_si, pos_ev, si_ev)
        for k in oof_modes:
            co_ev = res_null["configs"][k]["max_co_by_nid"][u_ev]
            np.maximum.at(pools_co[k], pos_ev, co_ev)
            np.maximum.at(pools_comb[k], pos_ev, np.maximum(co_ev, si_ev))

    thresholds: dict[str, tuple[float, float]] = {}
    oof_audit: dict[str, dict[str, int]] = {}
    for k in oof_modes:
        pl = pools_comb[k]
        thr = float(np.partition(pl, -6)[-6]) if len(pl) >= 6 else (float(pl.max()) if len(pl) else 0.0)
        thresholds[k] = (thr, float(tau_max))
        oof_audit[k] = {
            "oof_exceed_comb_pool": int(np.sum(pl > thr)),
            "oof_exceed_co_pool": int(np.sum(pools_co[k] > thr)),
            "oof_exceed_si_pool": int(np.sum(pool_si > tau_max)),
        }

    # B_frz freezes P1/H thr & tau
    thresholds["B_frz"] = thresholds["P1/H"]
    oof_audit["B_frz"] = {
        "oof_exceed_comb_pool": int(np.sum(pools_comb["B"] > thresholds["P1/H"][0])),
        "oof_exceed_co_pool": int(np.sum(pools_co["B"] > thresholds["P1/H"][0])),
        "oof_exceed_si_pool": int(np.sum(pool_si > thresholds["P1/H"][1])),
    }

    return {
        "thresholds": thresholds,
        "oof_audit": oof_audit,
        "folds": fold_diags,
        "val_prop_candidates": val_prop_cand,
        "val_prop_unmapped": val_prop_unmapped,
        "val_ab_vs_a_exact_co_equal": val_ab_vs_a_exact_co_equal,
        "val_ab_vs_a_diff_count": val_ab_vs_a_diff_count,
        "val_cal_wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 4. Single-Cell Execution Driver (Strict Predict-Freeze -> GT Association)
# =============================================================================

def _ckpt_path(ds: str, seed: int) -> Path:
    return R2A_CKPTS / f"{ds}_s{seed}.json"


def _run_one_cell(ds: str, seed: int, *, force: bool = False) -> dict[str, Any]:
    ck_p = _ckpt_path(ds, seed)
    if (not force) and ck_p.exists():
        cp1.log(f"[CELL {ds} S{seed}] Checkpoint exists ({ck_p.name}), reusing.")
        return cp1.read_json(ck_p)

    ok_disk, disk_info = check_disk_redline(f"pre_cell_{ds}_S{seed}")
    if not ok_disk:
        raise cp1.DiskRedlineError(f"Disk redline hit before {ds} S{seed}: {disk_info}")

    t_cell0 = perf_counter()
    cp1.log(
        f"[CELL {ds} S{seed}] START (disk free /={disk_info['root_free_gib']:.2f}GiB "
        f".={disk_info['data_free_gib']:.2f}GiB)"
    )

    cdir = SRC_CACHE_ROOT / ds
    mdir = SRC_MODELS_ROOT / ds / f"s{seed}"
    orig_eval = cp1.read_json(SRC_EVAL_ROOT / ds / f"s{seed}" / "eval_result.json")
    orig_p1h = orig_eval["metrics_by_config"]["P1/H"]

    # 1. Load frozen cache + S2_mean scores (read-only)
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        node_gamma = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)

    vocab = cp1.read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    id_to_cat: list[str] = vocab["id_to_cat"]

    with np.load(cdir / "events_val.npz") as z:
        val_full = {k: z[k] for k in z.files}
    with np.load(cdir / "events_test.npz") as z:
        test_ev = {k: z[k] for k in z.files}

    val_uniq, _, val_deg_dense = be.compute_unique_neighbor_degrees(val_full["src"], val_full["dst"], num_nodes)
    test_uniq, _, test_deg_dense = be.compute_unique_neighbor_degrees(test_ev["src"], test_ev["dst"], num_nodes)
    val_uniq = val_uniq.astype(np.int32)
    test_uniq = test_uniq.astype(np.int32)

    hub_deg_passive, hub_deg_subject = be.fit_adaptive_hub_thresholds(
        val_uniq, val_deg_dense, node_types, quantile=99.5, passive_floor=50, subject_floor=200
    )
    val_hours = max(0.25, float(int(val_full["t_last"].max()) - int(val_full["t_first"].min())) / 3.6e12) if val_full["t_first"].size else 0.0
    test_hours = max(0.25, float(int(test_ev["t_last"].max()) - int(test_ev["t_first"].min())) / 3.6e12) if test_ev["t_first"].size else 0.0

    bundle = {
        "dataset": ds,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tpl_id": node_tpl_id,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_train_tpl_count": node_train_tpl_count,
        "node_gamma": node_gamma,
        "val_full": val_full,
        "test": test_ev,
        "val_hours": val_hours,
        "test_hours": test_hours,
        "val_uniq": val_uniq,
        "val_deg_dense": val_deg_dense,
        "test_uniq": test_uniq,
        "test_deg_dense": test_deg_dense,
        "hub_deg_passive_val": hub_deg_passive,
        "hub_deg_subject_val": hub_deg_subject,
    }

    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz") as au:
        un[au["nids"]] = au["uuids"]

    tv_cat_seen = np.load(cdir / "tv_cat_seen.npy")
    node_seen_all = tv_cat_seen[node_cat_id]

    with np.load(cdir / "vb_scores.npz") as vbz:
        vb_s_attr_all = np.zeros(num_nodes, dtype=np.float64)
        vb_s_attr_all[vbz["val_uniq"]] = vbz["vb_s_attr_val"]
        vb_s_attr_all[vbz["test_uniq"]] = vbz["vb_s_attr_test"]

    with (cdir / "viewc_models.pkl").open("rb") as fh:
        vc_models = pickle.load(fh)
    vc_zstd = vc_models["zstd"]
    vc_sknn = vc_models["sknn"]

    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
    assert va_scores.size == val_full["src"].size and te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # 2. Fit causal View C fusion strictly on benign VAL
    t_vc0 = perf_counter()
    va_ew = cp1.compute_node_first_peak_eval_windows(val_full, val_uniq, node_types, edge_score=va_scores)
    Z_va_cau = cp1.extract_causal_prefix_viewc_r10m(
        val_full["src"], val_full["dst"], val_full["t_first"], val_full["rel"], val_full["count"],
        node_types, val_uniq, va_ew, num_rels=cp1.NUM_RELS_R10M, zstd=vc_zstd,
    )
    vc_fus_sd = esc.s7b5.FastStratifiedLeftCDFFusion().fit(
        vb_s_attr_all[val_uniq], vc_sknn.score(Z_va_cau, node_types[val_uniq]), node_types[val_uniq]
    )
    del Z_va_cau
    vc_fus_wall_s = round(perf_counter() - t_vc0, 4)

    # 3. Fit full-VAL deploy POT (std) + 2-fold H OOF thresholds for P1/H, B, B_frz, A, AB
    g_val_full = esc._make_itg(bundle, val_full, val_deg_dense)
    x_val_full = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], node_gamma)
    cal_full_std = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val_full)
    m_full_std = esc._fit_pot_params_explicit(
        cal_full_std, x_val_full, g_val_full, val_hours, lower=None, call_tag="deploy_std_fullVAL"
    )
    del g_val_full, x_val_full

    h_fit = fit_2fold_h_r2a(bundle=bundle, va_scores=va_scores, un=un, cal_full_std=cal_full_std)
    thrs = h_fit["thresholds"]

    # Strict parity assertion on P1/H threshold, tau, tw against frozen 20261222_p1_vs_9g!
    assert abs(thrs["P1/H"][0] - float(orig_p1h["thr"])) < 1e-9, (
        f"P1/H thr parity mismatch on {ds} S{seed}: {thrs['P1/H'][0]} vs {orig_p1h['thr']}"
    )
    assert abs(thrs["P1/H"][1] - float(orig_p1h["tau"])) < 1e-9, (
        f"P1/H tau parity mismatch on {ds} S{seed}: {thrs['P1/H'][1]} vs {orig_p1h['tau']}"
    )
    assert abs(float(m_full_std["weak"]) - float(orig_p1h["tw"])) < 1e-9, (
        f"deploy_std tw parity mismatch on {ds} S{seed}!"
    )

    # 4. Single-pass TEST streaming replay across ALL 5 configs (P1/H, B, B_frz, A, AB)
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    config_specs = {
        "P1/H": {"mode": "D1", "thr": thrs["P1/H"][0], "tau": thrs["P1/H"][1]},
        "B": {"mode": "B", "thr": thrs["B"][0], "tau": thrs["B"][1]},
        "B_frz": {"mode": "B", "thr": thrs["B_frz"][0], "tau": thrs["B_frz"][1]},
        "A": {"mode": "A", "thr": thrs["A"][0], "tau": thrs["A"][1]},
        "AB": {"mode": "AB", "thr": thrs["AB"][0], "tau": thrs["AB"][1]},
    }
    test_out = run_stream_r2a(
        ev_stream=test_ev,
        raw_edge_scores=te_scores,
        bundle=bundle,
        node_seen=node_seen_all,
        un=un,
        cal_pot=cal_full_std,
        m_pot=m_full_std,
        config_specs=config_specs,
        vb_s_attr_by_nid=vb_s_attr_all,
        vc_zstd=vc_zstd,
        vc_sknn=vc_sknn,
        vc_fus=vc_fus_sd,
        t_test_end_ns=t_test_end,
        collect_null_only=False,
        capture_p1h_first_emit_audit=True,
        capture_prop_m_dist=True,
    )

    # Check exact reuse/equivalence flags (STRICT: both VAL OOF and TEST co_hz & thresholds identical!)
    reused_from: dict[str, str] = {c: "none" for c in CONFIGS_R2A}
    if abs(thrs["B"][0] - thrs["P1/H"][0]) < 1e-12 and abs(thrs["B"][1] - thrs["P1/H"][1]) < 1e-12:
        reused_from["B_frz"] = "equiv_to_B"
    if (
        h_fit["val_ab_vs_a_exact_co_equal"]
        and test_out["ab_vs_a_exact_co_equal"]
        and abs(thrs["AB"][0] - thrs["A"][0]) < 1e-12
        and abs(thrs["AB"][1] - thrs["A"][1]) < 1e-12
    ):
        reused_from["AB"] = "equiv_to_A"

    # 5. FREEZE PREDICTIONS IN MEMORY / CHECKPOINT STRUCTURE BEFORE READING GT!
    frozen_alerts_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for cname in CONFIGS_R2A:
        em = test_out["configs"][cname]["emitted_alerts"]
        frozen_alerts_by_cfg[cname] = [
            {
                "nid": int(r["nid"]),
                "uuid": str(r["uuid"]),
                "node_type": NT_NAMES[int(node_types[int(r["nid"])])],
                "tier": int(r["tier"]),
                "emit_win": int(r["emit_win"]),
                "score": round(float(r["score"]), 6),
                "template": id_to_tpl[int(node_tpl_id[int(r["nid"])])],
            }
            for _nid, r in sorted(em.items())
        ]

    # 6. NOW (strictly post-freeze) load canonical TC6 GT and evaluate all 5 configs!
    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)
    eval_uuids: set[str] = truth["eval_uuids"]
    gt_uuids: set[str] = truth["gt_uuids"]
    scen_uuids: dict[str, set[str]] = truth["scen_uuids"]
    u_to_scens: dict[str, list[str]] = defaultdict(list)
    for sn, sset in scen_uuids.items():
        for u in sset:
            u_to_scens[u].append(sn)

    metrics_by_config: dict[str, dict[str, Any]] = {}
    for cname in CONFIGS_R2A:
        m = esc._evaluate_one_config_on_tc6_truth(
            ds=ds,
            seed=seed,
            cfg_name=cname,
            cfg_out=test_out["configs"][cname],
            thr=thrs[cname][0],
            tau=thrs[cname][1],
            tw=float(m_full_std["weak"]),
            test_uniq=test_uniq,
            un=un,
            node_types=node_types,
            truth=truth,
        )
        m["reused_from"] = reused_from[cname]
        m["oof_exceed_comb_pool"] = int(h_fit["oof_audit"][cname]["oof_exceed_comb_pool"])
        m["oof_exceed_co_pool"] = int(h_fit["oof_audit"][cname]["oof_exceed_co_pool"])
        m["oof_exceed_si_pool"] = int(h_fit["oof_audit"][cname]["oof_exceed_si_pool"])
        m["n_prop_candidates_val"] = int(h_fit["val_prop_candidates"])
        m["n_prop_unmapped_val"] = int(h_fit["val_prop_unmapped"])
        m["n_prop_candidates_test"] = int(test_out["prop_stats"]["n_prop_candidates"])
        m["n_prop_unmapped_test"] = int(test_out["prop_stats"]["n_prop_unmapped"])
        if not m["scenarios_detected"]:
            m["scenarios_detected"] = "NONE"
        metrics_by_config[cname] = m

    # Hard parity assertions on P1/H across EVERY cell against frozen 20261222_p1_vs_9g!
    m_p1h = metrics_by_config["P1/H"]
    assert int(m_p1h["TP"]) == int(orig_p1h["TP"]) and int(m_p1h["FP"]) == int(orig_p1h["FP"]), (
        f"P1/H TP/FP parity FAILED on {ds} S{seed}: got {m_p1h['TP']}/{m_p1h['FP']} vs orig {orig_p1h['TP']}/{orig_p1h['FP']}"
    )
    assert abs(float(m_p1h["MCC"]) - float(orig_p1h["MCC"])) < 1e-6, (
        f"P1/H MCC parity FAILED on {ds} S{seed}: got {m_p1h['MCC']} vs orig {orig_p1h['MCC']}"
    )
    assert str(m_p1h["alerts_sha256"]) == str(orig_p1h["alerts_sha256"]), (
        f"P1/H alerts_sha256 parity FAILED on {ds} S{seed}!"
    )
    if ds == "THEIA_E3" and seed == 0:
        assert int(m_p1h["TP"]) == 47 and int(m_p1h["FP"]) == 29 and abs(float(m_p1h["MCC"]) - 0.49624) < 1e-5, (
            f"THEIA_E3 S0 mandated assertion FAILED: got {m_p1h['TP']}/{m_p1h['FP']} MCC={m_p1h['MCC']}"
        )
        cp1.log("[ASSERT PASS] THEIA_E3 S0 P1/H = 47/29, MCC = 0.496240!")

    # 7. Enrich P1/H first-emission closed-window audit records with post-freeze GT & survival flags
    emitted_uuid_sets = {
        cname: {r["uuid"] for r in frozen_alerts_by_cfg[cname] if r["uuid"] in eval_uuids}
        for cname in CONFIGS_R2A
    }
    p1h_audit_records: list[dict[str, Any]] = []
    for nid, rec in sorted(test_out["p1h_first_emit_audit"].items()):
        u = rec["uuid"]
        if u not in eval_uuids:
            continue
        is_gt = u in gt_uuids
        src_tpl_id = int(rec["source_actor_tpl_id"])
        rec_out = {
            "dataset": ds,
            "seed": int(seed),
            "nid": int(nid),
            "uuid": u,
            "is_gt": bool(is_gt),
            "scenarios": ";".join(sorted(u_to_scens.get(u, []))) if is_gt else "NONE",
            "node_type": rec["node_type"],
            "template": id_to_tpl[int(rec["tpl_id"])],
            "cat": id_to_cat[int(rec["cat_id"])],
            "emit_win": int(rec["emit_win"]),
            "tier": int(rec["tier"]),
            "is_terminal": bool(rec["is_terminal"]),
            "has_own_eff_ge_tw": bool(rec["has_own_eff_ge_tw"]),
            "has_own_q_ge_tw": bool(rec["has_own_q_ge_tw"]),
            "own_max_eff_win": rec["own_max_eff_win"],
            "own_max_q_win": rec["own_max_q_win"],
            "gamma": rec["gamma"],
            "branch": rec["branch"],
            "evidence_source": rec["evidence_source"],
            "source_actor_nid": int(rec["source_actor_nid"]),
            "source_actor_tpl": id_to_tpl[src_tpl_id] if src_tpl_id >= 0 else "NONE",
            "source_win": int(rec["source_win"]),
            "top_dh": int(rec["top_dh"]),
            "orig_in_d1": bool(rec["orig_in_d1"]),
            "orig_d1_m": int(rec["orig_d1_m"]),
            "orig_d1_key_str": rec["orig_d1_key_str"],
            "b_prop_attributed": bool(rec["b_prop_attributed"]),
            "b_prop_unmapped": bool(rec["b_prop_unmapped"]),
            "b_m": int(rec["b_m"]),
            "co_raw": rec["co_raw"],
            "co_p1h": rec["co_p1h"],
            "co_b": rec["co_b"],
            "co_a": rec["co_a"],
            "si_win": rec["si_win"],
            "thr_p1h": rec["thr_p1h"],
            "tau_p1h": rec["tau_p1h"],
            "tw": rec["tw"],
            "v1_u": rec["v1_u"],
            "co_b_le_thr_p1h": bool(rec["co_b_le_thr_p1h"]),
            "vanished_in_B_frz": bool(u not in emitted_uuid_sets["B_frz"]),
            "vanished_in_B": bool(u not in emitted_uuid_sets["B"]),
            "vanished_in_A": bool(u not in emitted_uuid_sets["A"]),
            "vanished_in_AB": bool(u not in emitted_uuid_sets["AB"]),
        }
        p1h_audit_records.append(rec_out)

    # Format top propagation clusters post-freeze
    raw_clusters = sorted(
        test_out["prop_stats"]["top_prop_clusters"].values(),
        key=lambda c: (-len(c["nids_above_p1h"]), -c["max_m"], -c["max_co_raw"]),
    )[:20]
    top_prop_clusters_out = []
    for cl in raw_clusters:
        act_nid = int(cl["source_actor"])
        n_abv = cl["nids_above_p1h"]
        n_srv = cl["nids_surv_b_frz"]
        fp_abv = sum(1 for n in n_abv if un[n].decode("ascii") in eval_uuids and un[n].decode("ascii") not in gt_uuids)
        tp_abv = sum(1 for n in n_abv if un[n].decode("ascii") in gt_uuids)
        fp_srv = sum(1 for n in n_srv if un[n].decode("ascii") in eval_uuids and un[n].decode("ascii") not in gt_uuids)
        tp_srv = sum(1 for n in n_srv if un[n].decode("ascii") in gt_uuids)
        top_prop_clusters_out.append({
            "source_actor_nid": act_nid,
            "source_actor_tpl": id_to_tpl[int(node_tpl_id[act_nid])],
            "source_win": int(cl["source_win"]),
            "cat": id_to_cat[int(cl["cat_id"])],
            "max_m": int(cl["max_m"]),
            "unique_members": len(cl["nids"]),
            "above_p1h_TP": tp_abv,
            "above_p1h_FP": fp_abv,
            "surv_b_frz_TP": tp_srv,
            "surv_b_frz_FP": fp_srv,
            "max_co_raw": round(float(cl["max_co_raw"]), 4),
            "max_co_b": round(float(cl["max_co_b"]), 4),
        })

    # Per-config compact emitted alert list (in eval universe, with post-freeze is_gt) for UUID diffing
    alerts_in_eval_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for cname in CONFIGS_R2A:
        alerts_in_eval_by_cfg[cname] = [
            {
                "uuid": r["uuid"],
                "is_gt": bool(r["uuid"] in gt_uuids),
                "node_type": r["node_type"],
                "tier": r["tier"],
                "template": r["template"],
                "emit_win": r["emit_win"],
                "score": r["score"],
            }
            for r in frozen_alerts_by_cfg[cname]
            if r["uuid"] in eval_uuids
        ]

    cell_wall_s = round(perf_counter() - t_cell0, 4)
    rss_mib = cp1.peak_rss_mib()
    for cname in CONFIGS_R2A:
        metrics_by_config[cname]["cell_wall_s"] = cell_wall_s
        metrics_by_config[cname]["peak_rss_mib"] = rss_mib

    ckpt = {
        "dataset": ds,
        "seed": int(seed),
        "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cell_wall_s": cell_wall_s,
        "vc_fus_wall_s": vc_fus_wall_s,
        "val_cal_wall_s": h_fit["val_cal_wall_s"],
        "test_stream_wall_s": test_out["wall_s"],
        "peak_rss_mib": rss_mib,
        "thresholds": {c: [float(thrs[c][0]), float(thrs[c][1])] for c in CONFIGS_R2A},
        "reused_from": reused_from,
        "ab_vs_a_parity": {
            "val_exact_co_equal": h_fit["val_ab_vs_a_exact_co_equal"],
            "val_diff_count": h_fit["val_ab_vs_a_diff_count"],
            "test_exact_co_equal": test_out["ab_vs_a_exact_co_equal"],
            "test_diff_count": test_out["ab_vs_a_diff_count"],
        },
        "prop_stats_summary": {
            "val_prop_candidates": int(h_fit["val_prop_candidates"]),
            "val_prop_unmapped": int(h_fit["val_prop_unmapped"]),
            "test_prop_candidates": int(test_out["prop_stats"]["n_prop_candidates"]),
            "test_prop_unmapped": int(test_out["prop_stats"]["n_prop_unmapped"]),
            "m_dist_all_prop_candidates": {str(k): int(v) for k, v in sorted(test_out["prop_stats"]["m_dist_all_prop_candidates"].items())},
            "m_dist_p1h_above_thr_prop": {str(k): int(v) for k, v in sorted(test_out["prop_stats"]["m_dist_p1h_above_thr_prop"].items())},
            "top_prop_clusters": top_prop_clusters_out,
        },
        "metrics_by_config": metrics_by_config,
        "p1h_first_emit_audit": p1h_audit_records,
        "alerts_in_eval_by_cfg": alerts_in_eval_by_cfg,
    }
    cp1.write_json(ck_p, ckpt)

    cp1.log(
        f"[CELL {ds} S{seed}] DONE in {cell_wall_s:.1f}s (rss={rss_mib:.0f}MiB) | "
        f"P1/H={m_p1h['TP']}/{m_p1h['FP']}({m_p1h['MCC']:.4f}) | "
        f"B={metrics_by_config['B']['TP']}/{metrics_by_config['B']['FP']}({metrics_by_config['B']['MCC']:.4f}) | "
        f"B_frz={metrics_by_config['B_frz']['TP']}/{metrics_by_config['B_frz']['FP']}({metrics_by_config['B_frz']['MCC']:.4f}) | "
        f"A={metrics_by_config['A']['TP']}/{metrics_by_config['A']['FP']}({metrics_by_config['A']['MCC']:.4f}) | "
        f"AB={metrics_by_config['AB']['TP']}/{metrics_by_config['AB']['FP']}({metrics_by_config['AB']['MCC']:.4f}) "
        f"[AB:{reused_from['AB']}]"
    )

    # Free large arrays immediately
    del val_full, test_ev, va_scores, te_scores, bundle, un, vb_s_attr_all, test_out, vc_models, vc_fus_sd
    gc.collect()
    return ckpt


# =============================================================================
# 5. State Management, Smoke Summary & Main Loop
# =============================================================================

def _update_state(
    *,
    status: str,
    completed: list[str],
    current: str | None,
    t_run0: float,
    cell_walls: dict[str, float],
    smoke_done: bool,
    extra: dict[str, Any] | None = None,
) -> None:
    _, disk_info = check_disk_redline("state_update")
    elapsed = round(perf_counter() - t_run0, 2)
    n_done = len(completed)
    # Estimate remaining seconds using dataset-size-weighted heuristic or average per-cell wall time
    if cell_walls and n_done < 30:
        avg_s = sum(cell_walls.values()) / float(len(cell_walls))
        est_rem = round(avg_s * (30 - n_done), 1)
    else:
        est_rem = 0.0
    st = {
        "status": status,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "completed_count": n_done,
        "total_cells": 30,
        "smoke_done": smoke_done,
        "current_cell": current,
        "elapsed_s": elapsed,
        "est_remaining_s_naive": est_rem,
        "disk": disk_info,
        "completed_cells": completed,
        "cell_walls_s": cell_walls,
    }
    if extra:
        st.update(extra)
    cp1.write_json(R2A_ROOT / "state.json", st)


def _write_smoke_summary(smoke_ckpts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Write concise smoke_summary.json after the 4 smoke cells finish."""
    rows = []
    for ds, seed in SMOKE_CELLS:
        key = f"{ds}_s{seed}"
        ck = smoke_ckpts[key]
        audit = ck["p1h_first_emit_audit"]
        pass_audit = [r for r in audit if r["node_type"] in ("File", "Netflow")]
        bypass_fp = [r for r in pass_audit if (not r["is_gt"]) and r["branch"] == "T1_passive_prop_bypass"]
        bypass_tp = [r for r in pass_audit if r["is_gt"] and r["branch"] == "T1_passive_prop_bypass"]
        m_counts_fp = Counter(r["b_m"] for r in bypass_fp)
        rows.append({
            "cell": key,
            "wall_s": ck["cell_wall_s"],
            "thresholds": ck["thresholds"],
            "reused_from": ck["reused_from"],
            "metrics": {
                c: {
                    k: ck["metrics_by_config"][c][k]
                    for k in ("TP", "FP", "file_TP", "file_FP", "subj_TP", "subj_FP", "net_TP", "net_FP", "MCC", "adp_online_queue_q0")
                }
                for c in CONFIGS_R2A
            },
            "n_p1h_first_emits": len(audit),
            "n_passive_bypass_fp": len(bypass_fp),
            "n_passive_bypass_tp": len(bypass_tp),
            "bypass_fp_m_dist": {str(k): int(v) for k, v in sorted(m_counts_fp.items())},
            "bypass_fp_co_b_le_thr": sum(1 for r in bypass_fp if r["co_b_le_thr_p1h"]),
            "bypass_fp_vanished_B_frz": sum(1 for r in bypass_fp if r["vanished_in_B_frz"]),
            "bypass_fp_vanished_B": sum(1 for r in bypass_fp if r["vanished_in_B"]),
            "bypass_tp_details": [
                {
                    "uuid": r["uuid"],
                    "node_type": r["node_type"],
                    "template": r["template"],
                    "is_terminal": r["is_terminal"],
                    "has_own_eff_ge_tw": r["has_own_eff_ge_tw"],
                    "b_m": r["b_m"],
                    "co_p1h": r["co_p1h"],
                    "co_b": r["co_b"],
                    "thr_p1h": r["thr_p1h"],
                    "vanished_in_B_frz": r["vanished_in_B_frz"],
                    "vanished_in_B": r["vanished_in_B"],
                    "vanished_in_A": r["vanished_in_A"],
                }
                for r in bypass_tp
            ],
        })
    # Estimate remaining 26 cells using measured wall times (CLEARSCOPE_E3 / THEIA_E3) + dataset edge-count scaling
    cs3_s = float(np.mean([smoke_ckpts[f"CLEARSCOPE_E3_s{s}"]["cell_wall_s"] for s in (1, 2, 4)]))
    th3_s = float(smoke_ckpts["THEIA_E3_s0"]["cell_wall_s"])
    # Edge counts (approx relative scale vs THEIA_E3=3.65M): CS3=0.5M, CS5=3.88M, CAD3=1.63M, TH5=13.3M, CAD5=35.6M
    est_rem_s = round(
        2 * cs3_s + 4 * th3_s + 5 * (th3_s * 0.9) + 5 * (th3_s * 0.9) + 5 * (th3_s * 2.5) + 5 * (th3_s * 5.0),
        1,
    )
    summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke_cells": rows,
        "mean_cs3_wall_s": round(cs3_s, 2),
        "theia_e3_s0_wall_s": round(th3_s, 2),
        "est_remaining_26_cells_s": est_rem_s,
        "est_remaining_26_cells_min": round(est_rem_s / 60.0, 1),
    }
    cp1.write_json(R2A_ROOT / "smoke_summary.json", summary)
    cp1.log(
        f"[SMOKE 4/4 COMPLETE] Wrote smoke_summary.json | "
        f"CS3 avg={cs3_s:.1f}s, THEIA_E3_S0={th3_s:.1f}s -> est remaining 26 cells ~{est_rem_s/60.0:.1f} min"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-run cells even if checkpoint exists")
    ap.add_argument("--smoke-only", action="store_true", help="Stop after 4 smoke cells")
    args = ap.parse_args()

    t_run0 = perf_counter()
    completed: list[str] = []
    cell_walls: dict[str, float] = {}
    smoke_ckpts: dict[str, dict[str, Any]] = {}
    smoke_set = {f"{d}_s{s}" for d, s in SMOKE_CELLS}

    # Pre-scan existing checkpoints for resume support
    for ds, seed in ALL_30_CELLS:
        ck_p = _ckpt_path(ds, seed)
        key = f"{ds}_s{seed}"
        if (not args.force) and ck_p.exists():
            ck = cp1.read_json(ck_p)
            completed.append(key)
            cell_walls[key] = float(ck.get("cell_wall_s", 0.0))
            if key in smoke_set:
                smoke_ckpts[key] = ck

    smoke_done = all(f"{d}_s{s}" in smoke_ckpts for d, s in SMOKE_CELLS)
    _update_state(
        status="RUNNING",
        completed=completed,
        current=None,
        t_run0=t_run0,
        cell_walls=cell_walls,
        smoke_done=smoke_done,
    )

    target_cells = SMOKE_CELLS if args.smoke_only else ALL_30_CELLS
    try:
        for ds, seed in target_cells:
            key = f"{ds}_s{seed}"
            if (not args.force) and key in completed:
                continue
            _update_state(
                status="RUNNING",
                completed=completed,
                current=key,
                t_run0=t_run0,
                cell_walls=cell_walls,
                smoke_done=smoke_done,
            )
            ck = _run_one_cell(ds, seed, force=args.force)
            if key not in completed:
                completed.append(key)
            cell_walls[key] = float(ck["cell_wall_s"])
            if key in smoke_set:
                smoke_ckpts[key] = ck
                if (not smoke_done) and all(f"{d}_s{s}" in smoke_ckpts for d, s in SMOKE_CELLS):
                    smoke_done = True
                    _write_smoke_summary(smoke_ckpts)
            _update_state(
                status="RUNNING",
                completed=completed,
                current=None,
                t_run0=t_run0,
                cell_walls=cell_walls,
                smoke_done=smoke_done,
            )

        if len(completed) == 30 and not args.smoke_only:
            cp1.log("[ALL 30/30 CELLS COMPLETE] Compiling r2a_cells.csv, m1b_d1_audit.md, R2A_REPORT_ZH.md...")
            sys.path.insert(0, str(R2A_SCRIPTS))
            import compile_r2a_reports as comp  # noqa: E402
            comp.compile_all()
            _update_state(
                status="DONE",
                completed=completed,
                current=None,
                t_run0=t_run0,
                cell_walls=cell_walls,
                smoke_done=True,
                extra={"reports_compiled": True},
            )
            cp1.log("[ROUND 2A COMPLETE] All 4 deliverables generated and validated!")
        else:
            _update_state(
                status="SMOKE_DONE" if args.smoke_only else "PARTIAL",
                completed=completed,
                current=None,
                t_run0=t_run0,
                cell_walls=cell_walls,
                smoke_done=smoke_done,
            )
    except cp1.DiskRedlineError as e:
        cp1.log(f"[PAUSED_DISK] {e}")
        _update_state(
            status="PAUSED_DISK",
            completed=completed,
            current=None,
            t_run0=t_run0,
            cell_walls=cell_walls,
            smoke_done=smoke_done,
            extra={"error": str(e)},
        )
        sys.exit(2)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        cp1.log(f"[ERROR] {e}\n{tb}")
        _update_state(
            status="ERROR",
            completed=completed,
            current=None,
            t_run0=t_run0,
            cell_walls=cell_walls,
            smoke_done=smoke_done,
            extra={"error": str(e)},
        )
        raise


if __name__ == "__main__":
    main()
