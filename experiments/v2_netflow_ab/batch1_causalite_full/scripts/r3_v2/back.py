from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import datetime
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

# Force pure-CPU + isolated temp strictly inside batch1_causalite_full/
REPO_V2 = Path(__file__).resolve().parents[5]
DATA_V2 = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/data_v2")
BASE_P1 = REPO_V2 / "experiments/p1/phase2b_tc6_p1"
R2C_ROOT = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_core_ablations")
R2C_SCRIPTS = Path(__file__).resolve().parent
R2C_LOGS = R2C_ROOT / "logs"
R2C_CKPTS = R2C_ROOT / "checkpoints"
R2C_KERNELS = R2C_ROOT / "kernels"
R2C_TMP = R2C_ROOT / "tmp"
R2C_NF_META = R2C_ROOT / "netflow_meta_cache"

for _d in (R2C_ROOT, R2C_LOGS, R2C_CKPTS, R2C_KERNELS, R2C_TMP, R2C_NF_META, R2C_ROOT / "outputs", R2C_ROOT / "state", R2C_ROOT / "weights"):
    _d.mkdir(parents=True, exist_ok=True)
os.chdir(REPO_V2)


os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TMPDIR"] = str(R2C_TMP)
os.environ["TEMP"] = str(R2C_TMP)
os.environ["TMP"] = str(R2C_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Read-only input roots
SRC_ROOT = BASE_P1 / "20261222_p1_vs_9g"
R2B_ROOT = BASE_P1 / "20261222_p1_round2b_backend"
ABL_ROOT = BASE_P1 / "20261222_p1_cpu_ablation"

sys.path.insert(0, str(R2C_SCRIPTS))
sys.path.insert(0, str(SRC_ROOT / "scripts"))
import round2c_v2 as r2c  # noqa: E402
import common_p1_tc6 as cp1  # noqa: E402


cp1.OUT_ROOT = R2C_ROOT
cp1.SCRIPTS_DIR = R2C_SCRIPTS
cp1.KERNELS_DIR = R2C_KERNELS
cp1.LOGS_DIR = R2C_LOGS
cp1.TMP_ROOT = R2C_TMP
cp1.set_isolated_tmp_env()

import eval_stream_cell as esc  # noqa: E402
import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
from paper2.schema import INFLOW_TO_SUBJECT_RELS as INF_RELS  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402
ev9.P3_ROOT = cp1.P3_CACHE_ROOT.parent
ev9.PM6_SRC = cp1.ORTHRUS_NEXT_ROOT / "experiments/stage9g/pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0"

SRC_CACHE_ROOT = DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/cache"
SRC_MODELS_ROOT = DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/models"
ABL_G3_CACHE = ABL_ROOT / "g3_cache"
R2B_CELLS_CSV = R2B_ROOT / "r2b_cells.csv"

# Mandated Round 2C execution order
EXEC_DS_ORDER: tuple[str, ...] = (
    "CLEARSCOPE_E3",
    "CADETS_E5",
    "THEIA_E3",
    "THEIA_E5",
    "CLEARSCOPE_E5",
    "CADETS_E3",
)
CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)
ALL_30_CELLS: tuple[tuple[str, int], ...] = tuple(
    (ds, s) for ds in EXEC_DS_ORDER for s in SEEDS_5
)

MAIN_CONFIGS_4: tuple[str, ...] = ("C", "N_sym", "C+T3", "N_sym+T3")
DIAG_CONFIGS_6: tuple[str, ...] = ("N_frz", "C+T0", "C+T1", "C+T2", "D", "C+R")
CONFIGS_10: tuple[str, ...] = MAIN_CONFIGS_4 + DIAG_CONFIGS_6
BASE_CONFIGS_4=("C",)
AUX_BRANCHES_5: tuple[str, ...] = ("T0", "T1", "T2", "T3", "R")
CFG_AUX_BRANCH: dict[str, str] = {
    "C": "none",
    "N_sym": "none",
    "N_frz": "none",
    "D": "none",
    "C+T0": "T0",
    "C+T1": "T1",
    "C+T2": "T2",
    "C+T3": "T3",
    "N_sym+T3": "T3",
    "C+R": "R",
}
NT_NAMES: dict[int, str] = {0: "Subject", 1: "File", 2: "Netflow"}

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0

# Bit packing constants for Netflow context key: (actor_tpl, rel, nf_key_id)
# Note: proto is globally absent from TC6 schemas -> fixed None slot; norm_dir, service_port, peer_addr
# are bijectively compressed into nf_key_id (< 2^20; max observed across TC6 is 1,224).
_CTX_SHIFT_REL = 20
_CTX_SHIFT_TPL = 24
_CTX_MAX_NF_KEY = 1 << _CTX_SHIFT_REL
_CTX_MAX_REL = 1 << (_CTX_SHIFT_TPL - _CTX_SHIFT_REL)


# =============================================================================
# 1. Disk Safety & R2B Anchor Loader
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
            f"or .={info['data_free_gib']:.2f}GiB (<{DISK_REDLINE_DATA_GIB}) -> SAFE PAUSE!"
        )
    return ok, info


def _compute_wom1b_window(
    ev_hz: dict[str, np.ndarray],
    qp_hz: np.ndarray,
    hz_uniq: np.ndarray,
    node_types: np.ndarray,
    node_cat_id: np.ndarray,
    node_gamma_use: np.ndarray,
    tw_p: float,
    un: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, tuple[Any, ...]]]:
    """Compute w/o M1b single-edge Tier-1 score `si_hz` + Direct-D1 damped copy `co_hz` on passive direct candidates.
      - Subject: co = si
      - Passive direct candidate (incident edge with q >= tw_p and gamma*q >= tw_p): winning edge e_win -> Direct-D1 -> co = si / sqrt(m)
      - Other passive nodes (below tw_p): co = si (no propagation candidates generated).
    """
    src = ev_hz["src"]
    dst = ev_hz["dst"]
    rel = ev_hz["rel"]
    tf_e = ev_hz["t_first"]

    loc_s = np.searchsorted(hz_uniq, src)
    loc_d = np.searchsorted(hz_uniq, dst)
    si_s = node_gamma_use[src].astype(np.float64) * qp_hz
    si_d = node_gamma_use[dst].astype(np.float64) * qp_hz

    si_hz = np.zeros(hz_uniq.size, dtype=np.float64)
    np.maximum.at(si_hz, loc_s, si_s)
    np.maximum.at(si_hz, loc_d, si_d)

    # Identify passive direct candidates (q >= tw_p & gamma[n]*q >= tw_p) & winning edge
    cand_eids = np.flatnonzero(qp_hz >= tw_p)
    best_rank: dict[int, tuple[Any, ...]] = {}
    win_edge: dict[int, int] = {}

    if cand_eids.size > 0:
        for e in cand_eids.tolist():
            qv = float(qp_hz[e])
            u = int(src[e])
            v = int(dst[e])
            for n in (u, v):
                if int(node_types[n]) == 0:
                    continue
                attr_v = float(node_gamma_use[n]) * qv
                if attr_v < tw_p:
                    continue
                rk = (-qv, int(tf_e[e]), un[u], un[v], int(rel[e]), int(e))
                prev = best_rank.get(n)
                if prev is None or rk < prev:
                    best_rank[n] = rk
                    win_edge[n] = int(e)

    keys_d1: dict[int, tuple[Any, ...]] = {}
    for n, e in win_edge.items():
        r_i = int(rel[e])
        is_inf = bool(INF_RELS[r_i])
        act = int(dst[e]) if is_inf else int(src[e])
        peer = int(src[e]) if is_inf else int(dst[e])
        if peer == n and int(node_types[act]) == 0:
            keys_d1[n] = (act, int(tf_e[e]) // cp1.WINDOW_NS_15M, r_i, is_inf, int(node_cat_id[n]))
        else:
            keys_d1[n] = ("node", int(n))

    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}
    co_hz = si_hz.copy()
    if ms_d1:
        p = np.searchsorted(hz_uniq, list(ms_d1.keys()))
        co_hz[p] /= np.sqrt(np.asarray(list(ms_d1.values()), dtype=np.float64))
    return co_hz, si_hz, win_edge, keys_d1


def load_dataset_context(ds: str) -> dict[str, Any]:
    """Load immutable dataset-level cache, TRAIN repeated contexts, VAL folds & TEST events ONCE per dataset."""
    t0 = perf_counter()
    cdir = SRC_CACHE_ROOT / ds
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)
    gamma_real.setflags(write=False)

    vocab = cp1.read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    num_tpls = len(id_to_tpl)
    assert num_tpls < (1 << 39), f"num_tpls overflow: {num_tpls}"

    tpl_is_known = np.array(
        [bool(t) and (not t.endswith(":<empty>")) and ("<unknown>" not in t.lower()) for t in id_to_tpl],
        dtype=np.bool_,
    )
    node_tpl_known = np.where(tpl_is_known[node_tpl_id], node_tpl_id, -1).astype(np.int32)

    ratio_g3_tpl=node_nf_key_id=repeated_ctx_set=train_ctx_stats=()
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
    val_hours = (
        max(0.25, float(int(val_full["t_last"].max()) - int(val_full["t_first"].min())) / 3.6e12)
        if val_full["t_first"].size
        else 0.0
    )
    test_hours = (
        max(0.25, float(int(test_ev["t_last"].max()) - int(test_ev["t_first"].min())) / 3.6e12)
        if test_ev["t_first"].size
        else 0.0
    )

    bundle = {
        "dataset": ds,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tpl_id": node_tpl_id,
        "node_tpl_known": node_tpl_known,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_train_tpl_count": node_train_tpl_count,
        "node_gamma": gamma_real,
        "node_nf_key_id": node_nf_key_id,
        "ratio_g3_tpl": ratio_g3_tpl,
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

    # Build shared 2-fold balanced diurnal VAL partition + graphs ONCE per dataset
    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [esc._make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]
    g_val_full = esc._make_itg(bundle, val_full, val_deg_dense)

    # Exact VAL bucket -> block_id map for Pairs segment boundaries
    b_min_val = int((val_full["t_first"] // cp1.WINDOW_NS_15M).min())
    b_max_val = int((val_full["t_last"] // cp1.WINDOW_NS_15M).max())
    m_slots = b_max_val - b_min_val + 1
    slot_to_blk = np.full(m_slots, -1, dtype=np.int16)
    st_s = 0
    for b_idx, g_slot in enumerate(folds2_pack["gap_slots"]):
        slot_to_blk[st_s:g_slot] = b_idx
        st_s = int(g_slot) + 1
    slot_to_blk[st_s:m_slots] = int(folds2_pack["n_blocks"]) - 1

    cp1.log(
        f"[LOAD_DS {ds}] loaded in {perf_counter() - t0:.2f}s | nodes={num_nodes:,} "
        f"val_edges={val_full['src'].size:,} test_edges={test_ev['src'].size:,} "
        f"rep_ctx={len(repeated_ctx_set):,} rss={cp1.peak_rss_mib():.0f}MiB"
    )
    return {
        "dataset": ds,
        "bundle": bundle,
        "id_to_tpl": id_to_tpl,
        "un": un,
        "node_seen_all": node_seen_all,
        "repeated_ctx_set": repeated_ctx_set,
        "train_ctx_stats": train_ctx_stats,
        "folds2": folds2,
        "g_f2": g_f2,
        "g_val_full": g_val_full,
        "val_b_min": b_min_val,
        "val_slot_to_blk": slot_to_blk,
    }


# =============================================================================
# 3. Exact Base C (B/H w/o V1) POT + M1b + Attribution + Tied Netflow Winners
# =============================================================================

def _fit_pot_params_explicit_r2c(
    cal: Any,
    x: np.ndarray,
    g: Any,
    hours: float,
    *,
    node_gamma_use: np.ndarray,
    lower: float | None,
) -> dict[str, Any]:
    """Exact mirror of run_round2b._fit_pot_params_explicit_r2b (E=1, N=1)."""
    raw_sigma = float(cal.sigma_tail_)
    if lower is not None:
        cal.sigma_tail_ = max(raw_sigma, float(lower))
    q = cal.transform(x)
    tw, k_weak = cal.hourly_threshold_on_q(q, hours, tf.R_WEAK_PRIMARY)
    w = np.flatnonzero((q >= tw) & (np.maximum(node_gamma_use[g.src], node_gamma_use[g.dst]) * q >= tw))
    kp = max(1, int(round(tf.R_PAIR_DEV * hours)))
    pairs = tf.find_directed_weak_pairs_v2(g, w, q, tw, enable_proc_bridge=False, max_proc_fanout=16)
    tp = float(pairs[kp - 1]["pair_score"]) if len(pairs) >= kp else 0.0
    return {
        "raw_sigma": raw_sigma,
        "effective_sigma": float(cal.sigma_tail_),
        "weak": float(tw),
        "k_weak": int(k_weak),
        "strong": float(cal.q_max_dev_),
        "pair": float(tp),
        "hours": float(hours),
    }


def _merge_traces_into_regions_r2c(
    graph: Any,
    traces: list[dict[str, Any]],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
    *,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_region_edges: int = 2000,
) -> list[list[int]]:
    if not traces:
        return []
    k = len(traces)
    trace_terms: list[set[int]] = []
    trace_t_min: list[int] = []
    trace_t_max: list[int] = []
    for tr in traces:
        eids = tr["edges"]
        terms: set[int] = set()
        t_lo = int(tr["t_center"])
        t_hi = int(tr["t_center"])
        for e in eids:
            tf_e = int(graph.t_first[e])
            tl_e = int(graph.t_last[e])
            if tf_e < t_lo:
                t_lo = tf_e
            if tl_e > t_hi:
                t_hi = tl_e
            if float(q_scores[e]) >= tau_weak:
                for w in (int(graph.src[e]), int(graph.dst[e])):
                    if not graph.is_hub[w] and float(node_gamma_use[w]) * float(q_scores[e]) >= tau_weak:
                        terms.add(w)
        trace_terms.append(terms)
        trace_t_min.append(t_lo)
        trace_t_max.append(t_hi)

    parent = list(range(k))
    comp_tmin = list(trace_t_min)
    comp_tmax = list(trace_t_max)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        nmin = min(comp_tmin[ra], comp_tmin[rb])
        nmax = max(comp_tmax[ra], comp_tmax[rb])
        if (nmax - nmin) > 2 * window_ns:
            return
        parent[rb] = ra
        comp_tmin[ra] = nmin
        comp_tmax[ra] = nmax

    term_to_traces: dict[int, list[int]] = {}
    for i, ts in enumerate(trace_terms):
        for w in ts:
            term_to_traces.setdefault(w, []).append(i)

    for idxs in term_to_traces.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda idx: traces[idx]["t_center"])
        for j in range(1, len(idxs)):
            if traces[idxs[j]]["t_center"] - traces[idxs[j - 1]]["t_center"] <= window_ns:
                union(idxs[j - 1], idxs[j])

    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)

    regions: list[list[int]] = []
    for member_idxs in groups.values():
        eset: set[int] = set()
        seed_set: set[int] = set()
        for idx in member_idxs:
            eset.update(traces[idx]["edges"])
            seed_set.update(traces[idx]["seed_eids"])
        if len(eset) > max_region_edges:
            rest = sorted(eset - seed_set, key=lambda e: (-float(q_scores[e]), int(graph.t_first[e])))
            keep = list(seed_set) + rest[: max(0, max_region_edges - len(seed_set))]
            eset = set(keep)
        regions.append(sorted(eset, key=lambda e: (int(graph.t_first[e]), e)))
    return regions


def _extract_region_terminals_r2c(
    graph: Any,
    region_eids: list[int],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
) -> dict[int, int]:
    term_nom_edge: dict[int, int] = {}
    term_nom_score: dict[int, float] = {}
    for eid in region_eids:
        qv = float(q_scores[eid])
        if qv < tau_weak:
            continue
        for w in (int(graph.src[eid]), int(graph.dst[eid])):
            attr_w = float(node_gamma_use[w]) * qv
            if attr_w >= tau_weak:
                prev = term_nom_score.get(w)
                if prev is None or attr_w > prev:
                    term_nom_score[w] = attr_w
                    term_nom_edge[w] = eid
    return term_nom_edge


def _compute_m1b_corroboration_r2c(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    un: np.ndarray,
    *,
    gamma_real: np.ndarray,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
    from collections import deque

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
            w_fam = math.sqrt(float(edge_gamma[u])*float(edge_gamma[v]))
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

        gamma_x = float(gamma_real[x])
        self_q = float(q_scores[nom_eid]) if (is_terminal and nom_eid >= 0) else 0.0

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

        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            sc = gamma_x * (self_q + ext)
            out[x] = {
                "corrob": sc,
                "is_terminal": True,
                "gamma_ext": gamma_x * ext,
                "top_eid": top_eid,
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
                "gamma_ext": 0.0,
                "top_eid": top_eid,
                "top_eids": top_eids,
            }
    return out


def eval_split_m1b_and_attr_r2c(
    graph: Any,
    uniq_nodes: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    tau_strong: float,
    tau_pair: float,
    split_hours: float,
    un: np.ndarray,
    *,
    gamma_real: np.ndarray,
    max_cand_events: int = 6000,
    max_strong_seeds: int = 200,
    max_weak_pair_per_hour: float = be.PAIR_CAP_PER_HOUR,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
    """Exact base C M1b + Direct-D1 + Prop-D1 (soft) + tied highest attribution evidence for Netflows."""
    g_src = gamma_real[graph.src]
    g_dst = gamma_real[graph.dst]
    max_attr = np.maximum(g_src, g_dst) * q_scores

    cand_mask = (q_scores >= tau_weak) & (max_attr >= tau_weak)
    cand_eids = np.flatnonzero(cand_mask)
    if cand_eids.size > max_cand_events:
        top_ord = np.argpartition(q_scores[cand_eids], -max_cand_events)[-max_cand_events:]
        cand_eids = np.sort(cand_eids[top_ord])

    strong_mask = (
        (q_scores[cand_eids] > tau_strong) & (max_attr[cand_eids] > tau_strong)
        if cand_eids.size > 0
        else np.empty(0, dtype=bool)
    )
    strong_raw = cand_eids[strong_mask] if cand_eids.size > 0 else np.empty(0, dtype=np.int64)
    strong_seeds: list[int] = []
    seen_strong_grp: set[tuple[int, int, int]] = set()
    if strong_raw.size > 0:
        ord_s = strong_raw[np.argsort(-q_scores[strong_raw], kind="mergesort")]
        for e in ord_s.tolist():
            pk = graph.edge_pair_key(e)
            tb = int(graph.t_first[e]) // window_ns
            gkey = (pk[0], pk[1], tb)
            if gkey in seen_strong_grp:
                continue
            seen_strong_grp.add(gkey)
            strong_seeds.append(e)
            if len(strong_seeds) >= max_strong_seeds:
                break

    all_pairs = graph.find_directed_weak_pairs(cand_eids, q_scores, window_ns=window_ns, max_hops=max_hops)
    max_pairs = max(10, int(round(max_weak_pair_per_hour * max(split_hours, 1.0))))
    selected_pairs: list[dict[str, Any]] = []
    seen_pair_sig: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for p in all_pairs:
        if p["pair_score"] < tau_pair:
            continue
        p1 = graph.edge_pair_key(p["e1"])
        p2 = graph.edge_pair_key(p["e2"])
        sig = (p1, p2) if p1 <= p2 else (p2, p1)
        if sig in seen_pair_sig:
            continue
        seen_pair_sig.add(sig)
        selected_pairs.append(p)
        if len(selected_pairs) >= max_pairs:
            break

    all_traces: list[dict[str, Any]] = []
    for e in strong_seeds:
        tr_eids = graph.trace_local_directed(
            [e], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        all_traces.append({"seed_eids": [e], "kind": "strong", "t_center": int(graph.t_first[e]), "edges": tr_eids})
    for p in selected_pairs:
        tr_eids = graph.trace_local_directed(
            [p["e1"], p["e2"]], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        t_mid = (int(graph.t_first[p["e1"]]) + int(graph.t_first[p["e2"]])) // 2
        all_traces.append({"seed_eids": [p["e1"], p["e2"]], "kind": "weak_pair", "t_center": t_mid, "edges": tr_eids})

    regions = _merge_traces_into_regions_r2c(graph, all_traces, q_scores, tau_weak, gamma_real, window_ns=window_ns)

    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}

    # Track ALL tied highest-q incident attribution evidence edges for every Netflow node in `best`
    nf_best_corrob: dict[int, float] = {}
    nf_win_eids: dict[int, set[int]] = {}

    for reg_eids in regions:
        nom = _extract_region_terminals_r2c(graph, reg_eids, q_scores, tau_weak, gamma_real)
        cm = _compute_m1b_corroboration_r2c(
            graph, reg_eids, nom, q_scores, tau_weak, un, gamma_real=gamma_real, window_ns=window_ns
        )

        # Collect incident edges per Netflow node inside this region (only if any Netflow is in cm)
        nf_in_cm = [n for n, r in cm.items() if int(graph.node_types[n]) == 2 and float(r["corrob"]) > 0.0]
        if nf_in_cm:
            nf_set_cm = set(nf_in_cm)
            reg_nf_inc: dict[int, list[int]] = {n: [] for n in nf_in_cm}
            for e in reg_eids:
                u, v = int(graph.src[e]), int(graph.dst[e])
                if u in nf_set_cm:
                    reg_nf_inc[u].append(int(e))
                if v in nf_set_cm:
                    reg_nf_inc[v].append(int(e))
            for n in nf_in_cm:
                sc_n = float(cm[n]["corrob"])
                inc_e = reg_nf_inc[n]
                if not inc_e:
                    ties: list[int] = []
                else:
                    if n in nom:
                        mx_q = float(q_scores[nom[n]])
                    else:
                        mx_q = max(float(q_scores[e]) for e in inc_e)
                    ties = [e for e in inc_e if float(q_scores[e]) == mx_q]
                prev_sc = nf_best_corrob.get(n, -1.0)
                if sc_n > prev_sc:
                    nf_best_corrob[n] = sc_n
                    nf_win_eids[n] = set(ties)
                elif sc_n == prev_sc:
                    nf_win_eids[n].update(ties)

        for n, r in cm.items():
            prev = best.get(n)
            if prev is None or r["corrob"] > prev["corrob"] or (
                r["corrob"] == prev["corrob"]
                and esc._tie_edge(graph, r["top_eid"], un) < esc._tie_edge(graph, prev["top_eid"], un)
            ):
                best[n] = r
        for e in reg_eids:
            if float(q_scores[e]) < tau_weak:
                continue
            for n in (int(graph.src[e]), int(graph.dst[e])):
                if n not in nom or float(q_scores[e]) != float(q_scores[nom[n]]):
                    continue
                r = cm.get(n)
                strength = r["corrob"] if r else 0.0
                k = (-strength, -float(q_scores[e]) if not strength else 0.0, *esc._tie_edge(graph, e, un))
                if n not in ranks or k < ranks[n]:
                    ranks[n] = k
                    pool[n] = int(e)

    n_u = int(uniq_nodes.size)
    max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
    np.maximum.at(max_node_q, graph.src, gamma_real[graph.src] * q_scores)
    np.maximum.at(max_node_q, graph.dst, gamma_real[graph.dst] * q_scores)
    single_attr = max_node_q[uniq_nodes].astype(np.float64)

    nid_to_pos = np.full(graph.num_nodes, -1, dtype=np.int32)
    nid_to_pos[uniq_nodes] = np.arange(n_u, dtype=np.int32)
    corrob_arr = np.zeros(n_u, dtype=np.float64)
    for nid, r in best.items():
        sc = float(r["corrob"])
        if sc > 0.0:
            pos = int(nid_to_pos[nid])
            if pos >= 0:
                corrob_arr[pos] = sc

    # Base C Direct-D1 + Prop-D1 (soft 1/sqrt(m))
    edges_d1 = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys_d1 = {n: esc._coorigin_key(graph, n, e) for n, e in edges_d1.items()}
    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}

    prop_keys: dict[int, tuple[Any, ...]] = {}
    for n, r in best.items():
        if int(graph.node_types[n]) == 0 or n in edges_d1:
            continue
        mapped_actor = -1
        mapped_eid = -1
        for cand_eid in r["top_eids"]:
            act_n = int(graph.edge_actor[cand_eid])
            if int(graph.node_types[act_n]) == 0:
                mapped_actor = act_n
                mapped_eid = int(cand_eid)
                break
        if mapped_actor >= 0:
            win_b = int(graph.t_first[mapped_eid]) // cp1.WINDOW_NS_15M
            prop_keys[n] = (mapped_actor, win_b, "m1b_prop", int(graph.node_cat_id[n]))

    cnt_prop = Counter(prop_keys.values())
    ms_prop_gt1 = {n: cnt_prop[k] for n, k in prop_keys.items() if cnt_prop[k] > 1}

    co_c=esc._apply_damping(corrob_arr,uniq_nodes,"D1",{} if variant in ("Direct-D1","Both D1") else ms_d1)
    if ms_prop_gt1 and variant not in ("Prop-D1","Both D1"):
        p = np.searchsorted(uniq_nodes, list(ms_prop_gt1.keys()))
        co_c[p] /= np.sqrt(np.asarray(list(ms_prop_gt1.values()), dtype=np.float64))

    return {
        "regions": regions,
        "best": best,
        "co_c": co_c,
        "single_attr": single_attr,
        "edges_d1": edges_d1,
        "prop_keys": prop_keys,
        "nf_win_eids": nf_win_eids,
    }


import ctypes
import subprocess
degree_source = R2C_SCRIPTS / "degree.cpp"
degree_lib = R2C_KERNELS / "degree.so"
if not degree_lib.exists() or degree_lib.stat().st_mtime < degree_source.stat().st_mtime:
    tmp_lib = degree_lib.with_suffix(f".{os.getpid()}.so")
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", str(degree_source), "-o", str(tmp_lib)], check=True)
    os.replace(tmp_lib, degree_lib)
lib = ctypes.CDLL(str(degree_lib))
lib.create.restype=ctypes.c_void_p
class Degree:
    def __init__(self):self.ptr=ctypes.c_void_p(lib.create())
    def ingest_window(self,s,d,c,r,deg_causal_out):
        s,d=map(np.ascontiguousarray,(s,d))
        lib.step(self.ptr,len(s),*[ctypes.c_void_p(x.ctypes.data) for x in (s,d,deg_causal_out)])
    def close(self):lib.dispose(self.ptr)
def run_stream_r2c(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    ds_ctx: dict[str, Any],
    cal_pot: Any,
    m_pot: dict[str, Any],
    collect_null_only: bool,
    segment_fn: Any,
    oof_obj: r2c.OOF | None = None,
    cal_aux: r2c.Cal | None = None,
    oof_extra: dict[str, np.ndarray] | None = None,
    thresholds_main: tuple[float, float, float] | None = None,
    thresholds_aux: dict[str, float] | None = None,
    t_test_end_ns: int | None = None,
    record_cs3_trace: bool = False,
    tick_ns: int = cp1.WINDOW_NS_15M,
) -> dict[str, Any]:
    """Run shared single-pass closed-window streaming for VAL OOF or TEST (ZERO GT read inside)."""
    t0 = perf_counter()
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    node_seen = ds_ctx["node_seen_all"]
    repeated_ctx_set = ds_ctx["repeated_ctx_set"]

    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_tpl_known = bundle["node_tpl_known"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    gamma_real = bundle["node_gamma"]
    node_nf_key_id = bundle["node_nf_key_id"]
    ratio_g3_tpl = bundle["ratio_g3_tpl"]
    val_uniq = bundle["val_uniq"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)

    nonfinite_ratio_count = 0
    if n_e == 0:
        return {"wall_s": round(perf_counter() - t0, 4), "nonfinite_ratio_count": 0}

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

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, edge_gamma)
    qp_all = cal_pot.transform(x_all)
    if not np.all(np.isfinite(qp_all)):
        raise RuntimeError("NaN/Inf detected in POT-transformed edge scores qp_all!")

    tw_cur = float(m_pot["weak"])
    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)
    vc_streamer=Degree()

    pairs = r2c.Pairs()

    # TEST-only state containers (strictly separate per config, ZERO cross-masking!)
    book: dict[str, dict[int, int]] = {}
    book_ub: dict[int, int] = {}
    emitted_detail: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in BASE_CONFIGS_4}
    aux_emit_detail: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in AUX_BRANCHES_5}
    max_co_c = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_co_n = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_si_all = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_t0_by_nid = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    corrob_seen_c: set[int] = set()
    corrob_seen_n: set[int] = set()
    c_net_first_funnel: dict[int, dict[str, Any]] = {}
    c_t2_first_audit: dict[int, dict[str, Any]] = {}
    cs3_atomic_trace: dict[int, dict[int, tuple[float, float]]] = {}
    cs3_pair_trace: list[dict[str, Any]] = []

    thr_c = thr_n = tau_c = 0.0
    if not collect_null_only:
        assert thresholds_main is not None and thresholds_aux is not None
        thr_c, thr_n, tau_c = thresholds_main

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

            ws_s = gamma_real[w_src].astype(np.float64) * qp_w
            ws_d = gamma_real[w_dst].astype(np.float64) * qp_w
            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_s = np.searchsorted(val_uniq, w_src)
                pos_d = np.searchsorted(val_uniq, w_dst)
                z_s = np.zeros(ws_s.size, dtype=np.float64)
                oof_obj.add(pos_s, z_s, z_s, ws_s)
                oof_obj.add(pos_d, z_s, z_s, ws_d)
                np.maximum.at(oof_extra["si"], pos_s, ws_s)
                np.maximum.at(oof_extra["si"], pos_d, ws_d)
            else:
                assert max_si_all is not None
                np.maximum.at(max_si_all, w_src, ws_s)
                np.maximum.at(max_si_all, w_dst, ws_d)


            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start = int(w_starts[hz_ptr])
            hz_end = e0

            has_weak_w = bool(np.any(qp_w >= tw_cur))
            max_subj_si_w = -1.0
            if not has_weak_w and not collect_null_only:
                sub_s_m = node_types[w_src] == 0
                sub_d_m = node_types[w_dst] == 0
                if np.any(sub_s_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_s[sub_s_m].max()))
                if np.any(sub_d_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_d[sub_d_m].max()))

            need_active = has_weak_w or (not collect_null_only and max_subj_si_w > tau_c)
            if variant=="M1b" and not collect_null_only:
                need_active |= max(ws_s.max(),ws_d.max())>thr_c
                if not need_active:
                    np.maximum.at(max_co_c,w_src,ws_s)
                    np.maximum.at(max_co_c,w_dst,ws_d)
            if not need_active:
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = esc._slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)


            # -----------------------------------------------------------------
            # Shared M1b + Direct-D1 + Prop-D1 (soft) for C, N_frz, N_sym, D
            # -----------------------------------------------------------------
            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                gamma_real, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )
            if variant=="M1b":
                co_c,si_hz,edges,_=_compute_wom1b_window(ev_hz,qp_hz,hz_uniq,node_types,bundle["node_cat_id"],gamma_real,tw_cur,un)
                res_m=dict(edges_d1=edges,prop_keys={},regions=[],best={})
            else:
                res_m = eval_split_m1b_and_attr_r2c(
                    g_hz, hz_uniq, qp_hz,
                    float(m_pot["weak"]), float(m_pot["strong"]), float(m_pot["pair"]),
                    hz_hours, un, gamma_real=gamma_real,
                )
                co_c = res_m["co_c"]
                si_hz = res_m["single_attr"]


            co_n=co_c
            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_hz = np.searchsorted(val_uniq, hz_uniq)
                oof_obj.add(pos_hz, co_c, co_n, si_hz)
                np.maximum.at(oof_extra["co_c"], pos_hz, co_c)
                np.maximum.at(oof_extra["co_n"], pos_hz, co_n)
                np.maximum.at(oof_extra["si"], pos_hz, si_hz)
                continue

            # TEST emission & tracking (strictly independent per config!)
            assert max_co_c is not None and max_co_n is not None and max_si_all is not None
            np.maximum.at(max_co_c, hz_uniq, co_c)
            np.maximum.at(max_co_n, hz_uniq, co_n)
            np.maximum.at(max_si_all, hz_uniq, si_hz)

            pos_c_nz = np.flatnonzero(co_c > 0.0)
            if pos_c_nz.size:
                corrob_seen_c.update(hz_uniq[pos_c_nz].tolist())
            pos_n_nz = np.flatnonzero(co_n > 0.0)
            if pos_n_nz.size:
                corrob_seen_n.update(hz_uniq[pos_n_nz].tolist())

            cold_hz = hz_sub_m & (~node_seen[hz_uniq])
            a_c = (co_c > thr_c) & (co_c > 0.0)
            b_c = cold_hz & (si_hz > tau_c) & (si_hz > 0.0)

            masks={"C":a_c if variant=="Tier-2" else a_c|b_c}

            # Build region max t_last map only if any config emits a new alert in this window
            any_new = False
            for cname in BASE_CONFIGS_4:
                em_d = emitted_detail[cname]
                for pos in np.flatnonzero(masks[cname]).tolist():
                    if int(hz_uniq[pos]) not in em_d:
                        any_new = True
                        break
                if any_new:
                    break

            rmap: dict[int, int] = {}
            if any_new and res_m["regions"]:
                tl_hz = ev_hz["t_last"]
                src_hz_a = ev_hz["src"]
                dst_hz_a = ev_hz["dst"]
                for reg in res_m["regions"]:
                    if not reg:
                        continue
                    r_arr = np.fromiter(reg, dtype=np.int64, count=len(reg))
                    r_tl = int(tl_hz[r_arr].max())
                    for e_id in reg:
                        u_n = int(src_hz_a[e_id])
                        v_n = int(dst_hz_a[e_id])
                        if r_tl > rmap.get(u_n, -1):
                            rmap[u_n] = r_tl
                        if r_tl > rmap.get(v_n, -1):
                            rmap[v_n] = r_tl

            if any_new:
                emit_proc_ms = (perf_counter() - t_w0) * 1000.0
                edges_p = res_m["edges_d1"]
                prop_keys = res_m["prop_keys"]
                best_m = res_m["best"]
                t1_by_cfg = {
                    "C": a_c,
                    "N_frz": (co_n > thr_c) & (co_n > 0.0),
                    "N_sym": (co_n > thr_n) & (co_n > 0.0),
                    "D": a_c,
                }
                co_by_cfg = {"C": co_c, "N_frz": co_n, "N_sym": co_n, "D": co_c}
                thr_by_cfg = {"C": thr_c, "N_frz": thr_c, "N_sym": thr_n, "D": thr_c}

                for cname in BASE_CONFIGS_4:
                    em_d = emitted_detail[cname]
                    bk_d = book.setdefault(cname, {})
                    t1_m = t1_by_cfg[cname]
                    co_arr = co_by_cfg[cname]
                    thr_v = thr_by_cfg[cname]
                    for pos in np.flatnonzero(masks[cname]).tolist():
                        nid = int(hz_uniq[pos])
                        if nid in em_d:
                            continue
                        tier_v = 1 if bool(t1_m[pos]) else 2
                        e_attr = edges_p.get(nid, -1)
                        if tier_v == 2:
                            e_attr = esc._incident_best_edge(g_hz, nid, qp_hz, un)
                        if tier_v == 1 and nid in prop_keys:
                            q1_key = prop_keys[nid]
                        else:
                            q1_key = esc._coorigin_key(g_hz, nid, e_attr)

                        if tier_v == 1 and nid in rmap:
                            ev_t_ns = int(rmap[nid])
                        elif e_attr >= 0:
                            ev_t_ns = int(g_hz.t_last[e_attr])
                        else:
                            ev_t_ns = int(max_tl_causal[nid])
                        if ev_t_ns > window_end_ns:
                            ev_t_ns = window_end_ns

                        aq_score = (
                            (1000.0 + float(co_arr[pos]) / max(thr_v, 1e-6))
                            if tier_v == 1
                            else (500.0 + float(si_hz[pos]) / max(tau_c, 1e-6))
                        )
                        em_d[nid] = {
                            "nid": nid,
                            "uuid": un[nid].decode("ascii"),
                            "emit_win": w_cur,
                            "tier": tier_v,
                            "score": float(co_arr[pos] if tier_v == 1 else si_hz[pos]),
                            "aq_score": float(aq_score),
                            "co": float(co_arr[pos]),
                            "si": float(si_hz[pos]),
                            "event_time_ns": ev_t_ns,
                            "window_end_ns": int(window_end_ns),
                            "emit_time_ns": int(window_end_ns),
                            "emitted_pre_test_end": bool(is_pre_test_end),
                            "window_close_to_emit_ms": round(emit_proc_ms, 4),
                            "q1_group_tuple": q1_key,
                        }
                        bk_d[nid] = int(window_end_ns)

    finally:
        vc_streamer.close()

    if collect_null_only:
        return {
            "wall_s": round(perf_counter() - t0, 4),
            "nonfinite_ratio_count": nonfinite_ratio_count,
        }

    return {
        "wall_s": round(perf_counter() - t0, 4),
        "nonfinite_ratio_count": nonfinite_ratio_count,
        "book": book,
        "book_ub": book_ub,
        "emitted_detail": emitted_detail,
        "aux_emit_detail": aux_emit_detail,
        "max_co_c": max_co_c,
        "max_co_n": max_co_n,
        "max_si_all": max_si_all,
        "max_t0_by_nid": max_t0_by_nid,
        "n_cand_corrob_c": len(corrob_seen_c),
        "n_cand_corrob_n": len(corrob_seen_n),
        "c_net_first_funnel": c_net_first_funnel,
        "c_t2_first_audit": c_t2_first_audit,
        "cs3_atomic_trace": cs3_atomic_trace,
        "cs3_pair_trace": cs3_pair_trace,
    }


# =============================================================================
# 5. Post-Freeze Evaluator & Weak-Set / Mechanism Audits
# =============================================================================

def _evaluate_r2c_config(
    *,
    ds: str,
    seed: int,
    cfg_name: str,
    cfg_book: dict[int, int],
    base_name: str,
    aux_branch: str,
    emitted_detail_base: dict[int, dict[str, Any]],
    aux_emit_detail_branch: dict[int, dict[str, Any]] | None,
    c_eval_map: dict[str, int],
    thr: float,
    tau: float,
    tw: float,
    aux_thr: float | None,
    aux_oof_count: int | None,
    oof_audit: dict[str, int],
    max_co_arr: np.ndarray | None,
    max_si_arr: np.ndarray | None,
    n_cand_corrob: int,
    test_uniq: np.ndarray,
    un: np.ndarray,
    node_types: np.ndarray,
    truth: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Evaluate one frozen Round 2C config on canonical TC6 truth (ADP='NA' for aux-branch configs)."""
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    in_eval_nids: list[int] = []
    outside_count = 0
    eval_time_map: dict[str, int] = {}
    for nid, t_ns in cfg_book.items():
        u = un[int(nid)].decode("ascii")
        if u in eval_uuids:
            in_eval_nids.append(int(nid))
            eval_time_map[u] = int(t_ns)
        else:
            outside_count += 1

    pred_in = set(eval_time_map.keys())
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p_gt - tp
    tn = n_univ - p_gt - fp
    assert tp + fp + fn + tn == n_univ

    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / float(p_gt)) if p_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and (prec + rec) > 0) else 0.0
    mcc = ev9.scalar_mcc(tp, fp, n_univ, p_gt)
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if bool(tp_set & ss))

    subj_tp = subj_fp = file_tp = file_fp = net_tp = net_fp = 0
    t1_tp = t1_fp = t2_tp = t2_fp = aux_tp = aux_fp = 0
    for nid in in_eval_nids:
        u = un[nid].decode("ascii")
        is_gt = u in gt_uuids
        nt = int(node_types[nid])
        if nt == 0:
            if is_gt: subj_tp += 1
            else: subj_fp += 1
        elif nt == 1:
            if is_gt: file_tp += 1
            else: file_fp += 1
        elif nt == 2:
            if is_gt: net_tp += 1
            else: net_fp += 1

        # Determine earliest source (T1 / T2 / AUX)
        b_rec = emitted_detail_base.get(nid)
        a_rec = aux_emit_detail_branch.get(nid) if aux_emit_detail_branch is not None else None
        if b_rec is not None and (a_rec is None or int(b_rec["emit_time_ns"]) <= int(a_rec["emit_time_ns"])):
            if int(b_rec["tier"]) == 1:
                if is_gt: t1_tp += 1
                else: t1_fp += 1
            else:
                if is_gt: t2_tp += 1
                else: t2_fp += 1
        else:
            if is_gt: aux_tp += 1
            else: aux_fp += 1

    assert (subj_tp + file_tp + net_tp) == tp and (subj_fp + file_fp + net_fp) == fp
    assert (t1_tp + t2_tp + aux_tp) == tp and (t1_fp + t2_fp + aux_fp) == fp

    # Delta vs C (using round2c_v2.delta)
    if cfg_name == "C":
        d_vs_c = dict(add_tp=0, add_fp=0, lost_tp=0, lost_fp=0, later=0)
        earlier = 0
    else:
        d_vs_c = r2c.delta(c_eval_map, eval_time_map, gt_uuids)
        earlier = sum(eval_time_map[u] < c_eval_map[u] for u in (c_eval_map.keys() & eval_time_map.keys()))

    # Full-period ADP only for configs without an auxiliary branch (else 'NA')
    if aux_branch == "none":
        assert max_co_arr is not None and max_si_arr is not None
        emitted_in_eval_list = [r for r in emitted_detail_base.values() if r["uuid"] in eval_uuids]
        max_co_ix = max_co_arr[test_uniq]
        max_si_ix = max_si_arr[test_uniq]
        cont_ix = np.where(max_co_ix > 0.0, 1000.0 + max_co_ix, max_si_ix)
        base_offset = float(np.max(cont_ix)) + 1000.0 if cont_ix.size else 1000.0

        aligned_sc = np.full(n_univ, np.nan, dtype=np.float64)
        cov_nodes = 0
        for nid_i, cval in zip(test_uniq.tolist(), cont_ix.tolist()):
            u = un[nid_i].decode("ascii")
            pos = u2p.get(u)
            if pos is not None:
                if math.isnan(aligned_sc[pos]):
                    cov_nodes += 1
                    aligned_sc[pos] = cval
                elif cval > aligned_sc[pos]:
                    aligned_sc[pos] = cval
        for r in emitted_in_eval_list:
            pos = u2p[r["uuid"]]
            if math.isnan(aligned_sc[pos]):
                cov_nodes += 1
            aligned_sc[pos] = base_offset + float(r["aq_score"])

        fin = aligned_sc[np.isfinite(aligned_sc)]
        fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
        aligned_sc = np.where(np.isfinite(aligned_sc), aligned_sc, fill)
        rank_m = ev9.compute_pidsmaker_adp_exact(
            aligned_sc, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
        if variant=="C":
            y=truth["gt_mask"]
            n=int(ev9.rank_report(aligned_sc,y)["oracle_alerts"])
            tp_o=int(np.asarray(y)[np.argsort(aligned_sc,kind="stable")[::-1][:n]].sum())
            record=dict(dataset=ds,seed=seed,TP=tp_o,FP=n-tp_o,Precision=tp_o/max(1,n),Recall=tp_o/sum(y),MCC=rank_m["oracle_mcc"])
            (R2C_ROOT/"outputs"/f"oracle_{ds}_{seed}.json").write_text(json.dumps(record))
        adp_pidsmaker: Any = rank_m["adp_pidsmaker"]
        adp_tie_safe: Any = rank_m["adp_tie_safe"]
        ap_full: Any = rank_m["ap_full"]
        oracle_mcc: Any = rank_m["oracle_mcc"]
        adp_oq_q0: Any = esc._compute_online_queue_adp(emitted_in_eval_list, truth, q_mode="Q0")
        max_co_test = float(max_co_ix.max()) if max_co_ix.size else 0.0
        max_si_test = float(max_si_ix.max()) if max_si_ix.size else 0.0
    else:
        cov_nodes = sum(1 for nid_i in test_uniq.tolist() if un[nid_i].decode("ascii") in u2p)
        adp_pidsmaker = "NA"
        adp_tie_safe = "NA"
        ap_full = "NA"
        oracle_mcc = "NA"
        adp_oq_q0 = "NA"
        max_co_test = float(max_co_arr[test_uniq].max()) if (max_co_arr is not None and test_uniq.size) else 0.0
        max_si_test = float(max_si_arr[test_uniq].max()) if (max_si_arr is not None and test_uniq.size) else 0.0

    aux_silent_reason = (
        "none"
        if aux_branch == "none"
        else ("empty_val_oof_pool" if (aux_oof_count == 0 or aux_thr is None) else "active")
    )

    rec = {
        "config": cfg_name,
        "group": "main_4" if cfg_name in MAIN_CONFIGS_4 else "diag_6",
        "dataset": ds,
        "seed": int(seed),
        "eval_universe": n_univ,
        "n_gt_active": p_gt,
        "covered_eval_nodes": int(cov_nodes),
        "uuid_coverage_rate": round(cov_nodes / float(n_univ), 6),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "alerts_in_eval": tp + fp,
        "alerts_outside_eval": outside_count,
        "all_zero_pred": int((tp + fp) == 0),
        "zero_tp_run": int(tp == 0),
        "subj_TP": subj_tp,
        "subj_FP": subj_fp,
        "file_TP": file_tp,
        "file_FP": file_fp,
        "net_TP": net_tp,
        "net_FP": net_fp,
        "t1_TP": t1_tp,
        "t1_FP": t1_fp,
        "t2_TP": t2_tp,
        "t2_FP": t2_fp,
        "aux_TP": aux_tp,
        "aux_FP": aux_fp,
        "add_tp": int(d_vs_c["add_tp"]),
        "lost_tp": int(d_vs_c["lost_tp"]),
        "add_fp": int(d_vs_c["add_fp"]),
        "lost_fp": int(d_vs_c["lost_fp"]),
        "later": int(d_vs_c["later"]),
        "earlier": int(earlier),
        "Precision": "NA" if prec is None else round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "adp_pidsmaker": adp_pidsmaker,
        "adp_tie_safe": adp_tie_safe,
        "ap_full": ap_full,
        "oracle_mcc": oracle_mcc,
        "adp_online_queue_q0": adp_oq_q0,
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
        "thr": float(thr),
        "tau": float(tau),
        "tw": float(tw),
        "aux_branch": aux_branch,
        "aux_thr": "NA" if (aux_branch == "none" or aux_thr is None) else float(aux_thr),
        "aux_oof_count": "NA" if aux_branch == "none" else int(aux_oof_count or 0),
        "aux_silent_reason": aux_silent_reason,
        "oof_exceed_comb_pool": int(oof_audit["comb"]),
        "oof_exceed_co_pool": int(oof_audit["co"]),
        "oof_exceed_si_pool": int(oof_audit["si"]),
        "max_co_test": max_co_test,
        "max_si_test": max_si_test,
        "n_candidates_corrob": int(n_cand_corrob),
        "alerts_sha256": cp1.sha256_bytes("\n".join(sorted(pred_in)).encode("utf-8")),
    }
    return rec, eval_time_map



def _ckpt_path(ds: str, seed: int) -> Path:
    return R2C_CKPTS / f"{ds}_s{seed}.json"


def _run_one_cell(
    ds_ctx: dict[str, Any],
    seed: int,
    c_anchor: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    ds = ds_ctx["dataset"]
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

    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    id_to_tpl = ds_ctx["id_to_tpl"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    global edge_gamma
    raw=ds_ctx.setdefault("raw_gamma",bundle["node_gamma"])
    edge_gamma=np.ones_like(raw) if variant in ("Edge Gamma","Both Gamma") else raw
    gamma_real=bundle["node_gamma"]=np.ones_like(raw) if variant in ("Node Gamma","Both Gamma") else raw
    val_hours = float(bundle["val_hours"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]
    val_b_min = int(ds_ctx["val_b_min"])
    val_slot_to_blk = ds_ctx["val_slot_to_blk"]

    mdir=score_dir or SRC_MODELS_ROOT / ds / f"s{seed}"
    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
    assert va_scores.size == val_full["src"].size and te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # 1. Fit full-VAL deploy POT (exact base C: E=1, N=1)
    t_val0 = perf_counter()
    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], edge_gamma)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = _fit_pot_params_explicit_r2c(
        cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None
    )
    tw_deploy = float(m_full["weak"])
    lower_val = float(cal_full.sigma_tail_)
    del x_val

    # 2. Shared 2-fold balanced diurnal VAL OOF (C, N_sym, T0, T1, T2, T3, R)
    oof_obj = r2c.OOF(len(val_uniq), dtype=np.float64)
    oof_extra = {
        "co_c": np.zeros(len(val_uniq), dtype=np.float64),
        "co_n": np.zeros(len(val_uniq), dtype=np.float64),
        "si": np.zeros(len(val_uniq), dtype=np.float64),
    }
    cal_aux = r2c.Cal()
    val_nonfin_ratio = 0

    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(
            va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], edge_gamma
        )
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = _fit_pot_params_explicit_r2c(
            c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=None if variant=="H-floor" else lower_val
        )
        del x_fit

        def _val_seg(w_cur: int, _fi: int = fi) -> tuple[int, int]:
            return (_fi, int(val_slot_to_blk[w_cur - val_b_min]))

        r_val = run_stream_r2c(
            ev_stream=f_ev["split"],
            raw_edge_scores=va_scores[f_ev["lt"]],
            ds_ctx=ds_ctx,
            cal_pot=c_f,
            m_pot=m_f,
            collect_null_only=True,
            segment_fn=_val_seg,
            oof_obj=oof_obj,
            cal_aux=cal_aux,
            oof_extra=oof_extra,
        )
        val_nonfin_ratio += int(r_val["nonfinite_ratio_count"])

    thr_c, thr_n, tau_c = oof_obj.finish()
    aux_th, aux_counts = cal_aux.finish(tw_deploy)
    val_wall_s = round(perf_counter() - t_val0, 4)



    oof_audit_c = {
        "comb": int(np.sum(oof_obj.c > thr_c)),
        "co": int(np.sum(oof_extra["co_c"] > thr_c)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    oof_audit_n = {
        "comb": int(np.sum(oof_obj.n > thr_n)),
        "co": int(np.sum(oof_extra["co_n"] > thr_n)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    del oof_obj, oof_extra, cal_aux

    # 3. Single-pass TEST closed-window replay for ALL 10 configs + unconditional UB
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_out = run_stream_r2c(
        ev_stream=test_ev,
        raw_edge_scores=te_scores,
        ds_ctx=ds_ctx,
        cal_pot=cal_full,
        m_pot=m_full,
        collect_null_only=False,
        segment_fn=lambda _w: "test",
        thresholds_main=(thr_c, thr_n, tau_c),
        thresholds_aux=aux_th,
        t_test_end_ns=t_test_end,
        record_cs3_trace=(ds == "CLEARSCOPE_E3"),
    )
    test_wall_s = float(test_out["wall_s"])

    # 4. FREEZE ALL 10 CONFIG PREDICTIONS BEFORE TOUCHING ANY GT!
    book = test_out["book"]
    configs_10_books={"C":book.get("C",{})}

    # 5. NOW (strictly post-freeze) load canonical TC6 truth and evaluate!
    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)
    eval_uuids: set[str] = truth["eval_uuids"]
    gt_uuids: set[str] = truth["gt_uuids"]

    emitted_detail = test_out["emitted_detail"]
    aux_emit_detail = test_out["aux_emit_detail"]

    metrics_by_config: dict[str, dict[str, Any]] = {}
    eval_maps: dict[str, dict[str, int]] = {}

    # Evaluate C first so c_eval_map is available for delta(C, cfg, gt)
    m_c, c_eval_map = _evaluate_r2c_config(
        ds=ds, seed=seed, cfg_name="C", cfg_book=configs_10_books["C"],
        base_name="C", aux_branch="none",
        emitted_detail_base=emitted_detail["C"], aux_emit_detail_branch=None,
        c_eval_map={}, thr=thr_c, tau=tau_c, tw=tw_deploy,
        aux_thr=None, aux_oof_count=None, oof_audit=oof_audit_c,
        max_co_arr=test_out["max_co_c"], max_si_arr=test_out["max_si_all"],
        n_cand_corrob=test_out["n_cand_corrob_c"],
        test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
    )
    m_c["config"]=variant
    m_c["alerts"]=c_eval_map
    m_c["tiers"]={x["uuid"]:x["tier"] for x in emitted_detail["C"].values()}
    return m_c
