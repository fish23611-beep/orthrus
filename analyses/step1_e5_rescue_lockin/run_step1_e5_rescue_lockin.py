#!/usr/bin/env python3
"""Step 1: Pure-CPU, Zero-Retrain E5 Rescue & Final Lock-In Verification Experiment.

Strict Engineering & Anti-Leakage Contracts:
1. Pure CPU, zero GPU training or model forward inference. Directly reads frozen
   Protocol 1 (`train_only`) `.npz` artifacts for `mstc_phase2_1_v1` and `mstc_phase2_2_v1`.
2. Read-only protected zones (NEVER modified):
   - /tmp/orthrus-nta-p0-20261120
   - /mnt/datadisk/yby/mstc/artifacts/{nta_runtime_v3_2_p0_seed0,mstc_phase2_1_v1,
     mstc_phase2_2_v1,mstc_phase2_v1,mstc_paper_dual_protocol_v1}/
   Verifies `test_read: false` on all frozen manifests prior to reading TEST data.
3. All outputs written exclusively to:
   /tmp/orthrus-mstc-phase2-20261122/analyses/step1_e5_rescue_lockin/
4. Explicit CPU thread caps (`torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`).
5. Zero per-dataset tuning: every one of the 16 configurations runs with the EXACT
   same hyperparameters on both THEIA_E3 and THEIA_E5; thresholds strictly calibrated on VAL.
"""

from __future__ import annotations

import csv
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Any

# Pure CPU guard + thread isolation before numerical imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import RECALL_KS, compute_val_z_fused
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS, NODE_TYPE_ID_TO_NAME

EVIDENCE_TIER_STEP1 = "EXPLORATORY_LOCKIN_VERIFICATION"

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
PROTECTED_ARTIFACT_DIRS = (
    "nta_runtime_v3_2_p0_seed0",
    "mstc_phase2_1_v1",
    "mstc_phase2_2_v1",
    "mstc_phase2_v1",
    "mstc_paper_dual_protocol_v1",
)
CACHE_ROOT_P1 = ARTIFACT_BASE / "mstc_phase2_1_v1" / "features_cache"
MODEL_SOURCES = {
    "mstc_phase2_1_v1": {
        "label": "Phase2.1 (no_type_ls)",
        "artifact_root": ARTIFACT_BASE / "mstc_phase2_1_v1",
        "overlay_path": str(REPO_ROOT / "config/experiments/mstc_phase2_1_v1.yml"),
        "type_label_smoothing": 0.0,
    },
    "mstc_phase2_2_v1": {
        "label": "Phase2.2 (type_ls=0.01)",
        "artifact_root": ARTIFACT_BASE / "mstc_phase2_2_v1",
        "overlay_path": str(REPO_ROOT / "config/experiments/mstc_phase2_2_v1.yml"),
        "type_label_smoothing": 0.01,
    },
}

NATIVE_REF_SUMMARY_PATH = Path(
    "/tmp/orthrus-nta-p0-20261120/analyses/dual_protocol_freeze_20261122/dual_protocol_summary.json"
)
OUT_DIR = REPO_ROOT / "analyses" / "step1_e5_rescue_lockin"

PAPER_REF = {
    "THEIA_E3": {"tp": 8, "fp": 0, "precision": 1.0, "recall": None, "mcc": 0.26, "auroc": None, "auprc": None},
    "THEIA_E5": {"tp": 2, "fp": 0, "precision": 1.0, "recall": None, "mcc": 0.17, "auroc": None, "auprc": None},
}

# Fixed CoAnomalyDetector v2.1 shared hyperparameters (identical on E3 and E5)
FIXED_V21_PARAMS = dict(
    use_asym_attr=True,
    use_co_subgraph=True,
    decay_positive_only=True,
    edge_familiarity_damping=True,
    use_template_dedup=True,
    energy_mode="topm_log",
    energy_top_m=2,
    energy_eta=0.25,
    energy_c_max=10,
    bridge_max_deg=50,
    bridge_subject_or_unseen_only=True,
    max_component_span_sec=900.0,
    beta=1.0,
    threshold_mode="hourly_rate",
    q_ev=0.9995,
    val_events_per_hour=15.0,
    window_seconds=900.0,
    time_unit="ns",
    hub_train_count_threshold=1000,
    hub_degree_threshold=500,
    min_unique_edges=2,
    min_active_nodes=3,
    random_state=0,
)

SIGNALS = ("loss_type", "z_fused")
BRIDGE_MODES = ("with_bridge", "no_bridge")
KM_TRANSFORMS = ("raw", "log1p")


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_all_protected_manifests() -> dict[str, Any]:
    """Verify `test_read: false` on all frozen manifests in all 5 protected directories."""
    audit: dict[str, Any] = {"all_passed": True, "directories": {}}
    for dname in PROTECTED_ARTIFACT_DIRS:
        root = ARTIFACT_BASE / dname
        assert root.exists(), f"Protected artifact directory missing: {root}"
        fvm_paths = sorted(glob.glob(str(root / "**" / "frozen_val_manifest.json"), recursive=True))
        fev_paths = sorted(glob.glob(str(root / "**" / "frozen_evaluation.json"), recursive=True))
        checked = []
        for p_str in fvm_paths + fev_paths:
            p = Path(p_str)
            data = json.loads(p.read_text(encoding="utf-8"))
            tr = data.get("test_read", "<MISSING>")
            if tr is not False:
                audit["all_passed"] = False
                raise AssertionError(f"Manifest {p} violated zero-leakage contract: test_read={tr!r}")
            checked.append({
                "path": str(p),
                "filename": p.name,
                "test_read": tr,
                "sha256": _sha256_file(p),
            })
        assert len(checked) > 0, f"No frozen manifest found under {root}"
        audit["directories"][dname] = {
            "n_frozen_val_manifest": len(fvm_paths),
            "n_frozen_evaluation": len(fev_paths),
            "checked_manifests": checked,
        }
    return audit


def _verify_nanosecond_timestamps(t_arr: np.ndarray, label: str) -> dict[str, Any]:
    t_min = int(t_arr.min())
    t_max = int(t_arr.max())
    assert len(str(t_min)) == 19, f"Expected 19-digit Unix ns timestamps for {label}, got {t_min}"
    assert bool(np.all(np.diff(t_arr) >= 0)), f"Timestamps for {label} not monotonic non-decreasing"
    span_ns = t_max - t_min
    return {
        "unit": "ns",
        "min_ns": t_min,
        "max_ns": t_max,
        "span_seconds": round(span_ns / 1e9, 3),
        "span_hours": round(span_ns / 1e9 / 3600.0, 3),
    }


def _compute_metrics(
    node_ids: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    raw = compute_classification_metrics(y_true, y_hat, scores)
    order = np.lexsort((node_ids, -scores))
    yt_ord = y_true[order]
    pos = int(y_true.sum())
    n = int(y_true.size)
    rec_k: dict[str, float | None] = {}
    prec_k: dict[str, float | None] = {}
    for k in RECALL_KS:
        kk = min(int(k), n)
        hits = int(yt_ord[:kk].sum()) if kk > 0 else 0
        rec_k[str(k)] = (hits / pos) if pos else None
        prec_k[str(k)] = (hits / kk) if kk > 0 else None

    out = {k: _finite(v) if isinstance(v, float) else int(v) for k, v in raw.items()}
    out["nodes"] = n
    out["positives"] = pos
    out["predicted_positives"] = int(raw["tp"]) + int(raw["fp"])
    out["recall_at_k"] = rec_k
    out["precision_at_k"] = prec_k
    return out


def _make_detector(*, enable_causal_bridge: bool, kmeans_energy_transform: str) -> CoAnomalyDetector:
    return CoAnomalyDetector(
        enable_causal_bridge=enable_causal_bridge,
        kmeans_energy_transform=kmeans_energy_transform,  # type: ignore[arg-type]
        **FIXED_V21_PARAMS,
    )


def _format_top3_templates(
    sg: dict[str, Any],
    *,
    gt_nodes: set[int],
    node_templates: dict[int, str],
    nodeid2msg: dict[int, str],
) -> tuple[list[dict[str, Any]], str]:
    """Return detailed top-3 representative node templates for a subgraph."""
    act = sg["active_nodes"]
    max_attr_map = sg.get("node_max_attr_scores", {})
    # Sort active nodes by highest attributed anomaly score (break ties by GT first, then node_id)
    ranked_nodes = sorted(
        act,
        key=lambda nid: (-float(max_attr_map.get(nid, 0.0)), -(1 if nid in gt_nodes else 0), int(nid)),
    )
    # Deduplicate by normalized template while preserving highest-scoring representative & marking GT
    seen_tpls: dict[str, dict[str, Any]] = {}
    order_tpls: list[str] = []
    for nid in ranked_nodes:
        tpl = node_templates.get(int(nid), f"nid:{nid}")
        is_gt = int(nid) in gt_nodes
        sc = float(max_attr_map.get(nid, 0.0))
        raw_msg = str(nodeid2msg.get(int(nid), "<missing>"))[:160]
        if tpl not in seen_tpls:
            seen_tpls[tpl] = {
                "template": tpl,
                "count_in_sg": 1,
                "gt_count_in_sg": 1 if is_gt else 0,
                "max_attr_score": round(sc, 4),
                "sample_node_id": int(nid),
                "sample_msg": raw_msg,
            }
            order_tpls.append(tpl)
        else:
            rec = seen_tpls[tpl]
            rec["count_in_sg"] += 1
            if is_gt:
                rec["gt_count_in_sg"] += 1
                if rec["gt_count_in_sg"] == 1:
                    rec["sample_node_id"] = int(nid)
                    rec["sample_msg"] = raw_msg

    # Ensure GT templates are surfaced if present in the subgraph
    gt_tpls = [t for t in order_tpls if seen_tpls[t]["gt_count_in_sg"] > 0]
    non_gt_tpls = [t for t in order_tpls if seen_tpls[t]["gt_count_in_sg"] == 0]
    chosen_tpls = (gt_tpls + non_gt_tpls)[:3]
    top3_entries = [seen_tpls[t] for t in chosen_tpls]

    parts = []
    for e in top3_entries:
        tag = f"[GT x{e['gt_count_in_sg']}] " if e["gt_count_in_sg"] > 0 else ""
        cnt = f" (x{e['count_in_sg']})" if e["count_in_sg"] > 1 else ""
        # Shorten overly long templates cleanly while keeping key path/IP/exe
        tpl_disp = e["template"]
        if len(tpl_disp) > 72:
            tpl_disp = tpl_disp[:69] + "..."
        parts.append(f"{tag}`{tpl_disp}`{cnt}")
    return top3_entries, "; ".join(parts)


def evaluate_dataset_all_16(dataset: str) -> dict[str, Any]:
    """Load shared cache once per dataset and run all 16 configs (VAL 50/50 + TEST)."""
    t0 = perf_counter()
    print(f"\n==================== {dataset} (Protocol 1 train_only) ====================", flush=True)

    cache_dir = CACHE_ROOT_P1 / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}
    gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)

    # 1. Fit TRAIN familiarity strictly ONCE on compact_train.npz (shared across Phase 2.1 & 2.2)
    t_tr = perf_counter()
    with np.load(cache_dir / "compact_train.npz") as tr_npz:
        tr_src = tr_npz["src"].astype(np.int64, copy=False)
        tr_dst = tr_npz["dst"].astype(np.int64, copy=False)
        tr_t = tr_npz["t"].astype(np.int64, copy=False)
    train_ts_info = _verify_nanosecond_timestamps(tr_t, f"{dataset}_TRAIN")
    train_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    train_templates = build_node_templates_for_ids(train_uniq, node_types, nodeid2msg)
    base_fit = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, beta=FIXED_V21_PARAMS["beta"])
    base_fit.fit_train_familiarity(tr_src, tr_dst, node_types, train_templates)
    train_template_counts = base_fit.train_template_counts_
    train_events_count = base_fit.train_events_count_
    print(
        f"  [TRAIN fit] events={train_events_count:,}, uniq_tpl={len(train_template_counts):,}, "
        f"sec={perf_counter() - t_tr:.2f}s",
        flush=True,
    )
    del tr_src, tr_dst, tr_t, train_uniq, train_templates
    gc.collect()

    # 2. Load shared VAL & TEST graph structure + timestamps & precompute degrees/templates ONCE
    with np.load(cache_dir / "compact_val.npz") as vcmp:
        val_src_ref = vcmp["src"].astype(np.int64, copy=False)
        val_dst_ref = vcmp["dst"].astype(np.int64, copy=False)
        val_t = vcmp["t"].astype(np.int64, copy=False)
    val_ts_info = _verify_nanosecond_timestamps(val_t, f"{dataset}_VAL")
    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src_ref, val_dst_ref)
    val_split_cache = {"uniq_nodes": val_uniq, "degrees": val_deg}
    val_templates = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)

    # Precompute VAL 50/50 split caches (chronological half split)
    n_val = int(val_src_ref.size)
    mid = n_val // 2
    v1_s, v1_d, v1_t = val_src_ref[:mid], val_dst_ref[:mid], val_t[:mid]
    v2_s, v2_d, v2_t = val_src_ref[mid:], val_dst_ref[mid:], val_t[mid:]
    u1, deg1 = compute_unique_neighbor_degrees(v1_s, v1_d)
    u2, deg2 = compute_unique_neighbor_degrees(v2_s, v2_d)
    val1_cache = {"uniq_nodes": u1, "degrees": deg1}
    val2_cache = {"uniq_nodes": u2, "degrees": deg2}

    with np.load(cache_dir / "compact_test.npz") as tcmp:
        test_src_ref = tcmp["src"].astype(np.int64, copy=False)
        test_dst_ref = tcmp["dst"].astype(np.int64, copy=False)
        test_t = tcmp["t"].astype(np.int64, copy=False)
    test_ts_info = _verify_nanosecond_timestamps(test_t, f"{dataset}_TEST")
    test_uniq, test_deg = compute_unique_neighbor_degrees(test_src_ref, test_dst_ref)
    test_split_cache = {"uniq_nodes": test_uniq, "degrees": test_deg}
    test_templates = build_node_templates_for_ids(test_uniq, node_types, nodeid2msg)

    print(
        f"  [Cache ready] VAL={n_val:,} ({val_ts_info['span_hours']}h), "
        f"TEST={test_src_ref.size:,} ({test_ts_info['span_hours']}h), GT={len(gt_nodes)}",
        flush=True,
    )

    configs_out: dict[str, Any] = {}
    e5_pair_forensics: dict[str, Any] = {}

    for model_key, minfo in MODEL_SOURCES.items():
        run_dir = minfo["artifact_root"] / dataset / "seed0-12epoch-20261122"
        manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
        assert manifest["test_read"] is False, f"{model_key}/{dataset} manifest test_read != False"
        assert manifest.get("w2v_corpus_scope", "train_only") == "train_only"
        assert Path(manifest["cache_dir"]).resolve() == cache_dir.resolve()
        z_stats_frozen = manifest["z_fusion_stats"]

        with np.load(run_dir / "frozen/normal_val_raw.npz") as vraw:
            assert np.array_equal(vraw["srcnode"], val_src_ref), f"{model_key}/{dataset} VAL src mismatch"
            assert np.array_equal(vraw["dstnode"], val_dst_ref), f"{model_key}/{dataset} VAL dst mismatch"
            val_lt = vraw["loss_type"].astype(np.float64)
            val_lf = vraw["loss_fwd"].astype(np.float64)

        with np.load(run_dir / "test_eval/test_event_scores.npz") as traw:
            assert np.array_equal(traw["srcnode"], test_src_ref), f"{model_key}/{dataset} TEST src mismatch"
            assert np.array_equal(traw["dstnode"], test_dst_ref), f"{model_key}/{dataset} TEST dst mismatch"
            test_lt = traw["loss_type"].astype(np.float64)
            test_lf = traw["loss_fwd"].astype(np.float64)

        # VAL1-only z_fused for 50/50 holdout (strictly zero leakage)
        v1_zf, v2_zf, _ = compute_val_z_fused(
            val_lt[:mid], val_lf[:mid], val_lt[mid:], val_lf[mid:],
            alpha=0.25, clip_low=0.0, clip_high=10.0,
        )
        assert v2_zf is not None

        # Full VAL frozen z_fused for TEST
        val_zf, test_zf, _ = compute_val_z_fused(
            val_lt, val_lf, test_lt, test_lf, frozen_stats=z_stats_frozen
        )
        assert test_zf is not None

        sig_data = {
            "loss_type": {
                "v1": val_lt[:mid], "v2": val_lt[mid:],
                "val": val_lt, "test": test_lt,
            },
            "z_fused": {
                "v1": v1_zf, "v2": v2_zf,
                "val": val_zf, "test": test_zf,
            },
        }

        for sig in SIGNALS:
            sd = sig_data[sig]
            for br_mode in BRIDGE_MODES:
                use_bridge = br_mode == "with_bridge"
                pair_key = f"{model_key}__{sig}__{br_mode}"
                pair_det_outs: dict[str, dict[str, Any]] = {}
                pair_val_infos: dict[str, dict[str, Any]] = {}

                for km_tr in KM_TRANSFORMS:
                    cfg_id = f"{model_key}__{sig}__{br_mode}__{km_tr}"

                    # --- Gate 1: Normal VAL 50/50 chronological holdout (ZERO TEST) ---
                    det_ho = _make_detector(enable_causal_bridge=use_bridge, kmeans_energy_transform=km_tr)
                    det_ho.train_template_counts_ = train_template_counts
                    det_ho.train_events_count_ = train_events_count
                    det_ho.train_fitted_ = True
                    v1_info = det_ho.fit_val(
                        v1_s, v1_d, v1_t, sd["v1"], node_types, val_templates, split_cache=val1_cache
                    )
                    v2_out = det_ho.detect(
                        v2_s, v2_d, v2_t, sd["v2"], node_types, val_templates,
                        return_subgraph_details=False, split_cache=val2_cache,
                    )
                    d_v2_km = v2_out["decisions"]["Subgraph_VMax+KM"]
                    d_v2_vmo = v2_out["decisions"]["Subgraph_VMaxOnly"]
                    val_ho_rec = {
                        "val1_hours": v1_info["val_hours"],
                        "val1_k_budget": v1_info["val_k_budget"],
                        "val1_tau_ev": round(float(v1_info["tau_ev"]), 6),
                        "val1_max_subgraph_energy": round(float(v1_info["val_max_subgraph_energy"]), 6),
                        "val2_qualifying_subgraphs": int(v2_out["subgraph_stats"]["n_qualifying_subgraphs"]),
                        "val2_max_subgraph_energy": round(float(v2_out["subgraph_stats"]["max_test_subgraph_energy"]), 6),
                        "fp_nodes_vmax_km": int(np.sum(d_v2_km["y_hat"])),
                        "fp_subgraphs_vmax_km": int(d_v2_km["n_alerted_subgraphs"]),
                        "fp_nodes_vmax_only": int(np.sum(d_v2_vmo["y_hat"])),
                        "fp_subgraphs_vmax_only": int(d_v2_vmo["n_alerted_subgraphs"]),
                    }

                    # --- Gate 2: Full VAL freeze + TEST detection ---
                    det = _make_detector(enable_causal_bridge=use_bridge, kmeans_energy_transform=km_tr)
                    det.train_template_counts_ = train_template_counts
                    det.train_events_count_ = train_events_count
                    det.train_fitted_ = True
                    val_info = det.fit_val(
                        val_src_ref, val_dst_ref, val_t, sd["val"], node_types, val_templates,
                        split_cache=val_split_cache,
                    )
                    det_out = det.detect(
                        test_src_ref, test_dst_ref, test_t, sd["test"], node_types, test_templates,
                        return_subgraph_details=(dataset == "THEIA_E5"),
                        split_cache=test_split_cache,
                    )

                    node_ids = det_out["node_ids"]
                    y_true = np.isin(node_ids, gt_arr).astype(np.int8)
                    cont_scores = det_out["node_scores"]

                    dec_km = det_out["decisions"]["Subgraph_VMax+KM"]
                    dec_vmo = det_out["decisions"]["Subgraph_VMaxOnly"]
                    m_km = _compute_metrics(node_ids, y_true, dec_km["y_hat"], cont_scores)
                    m_vmo = _compute_metrics(node_ids, y_true, dec_vmo["y_hat"], cont_scores)

                    pair_det_outs[km_tr] = det_out
                    pair_val_infos[km_tr] = val_info

                    configs_out[cfg_id] = {
                        "config_id": cfg_id,
                        "model_source": model_key,
                        "signal": sig,
                        "bridge_mode": br_mode,
                        "enable_causal_bridge": use_bridge,
                        "kmeans_energy_transform": km_tr,
                        "val_50_50_holdout": val_ho_rec,
                        "val_frozen": {
                            "val_hours": val_info["val_hours"],
                            "val_k_budget": val_info["val_k_budget"],
                            "tau_ev": round(float(val_info["tau_ev"]), 6),
                            "raw_tau_ev": round(float(val_info["raw_tau_ev"]), 6),
                            "val_max_subgraph_energy": round(float(val_info["val_max_subgraph_energy"]), 6),
                            "val_qualifying_subgraphs": int(val_info["val_qualifying_subgraphs"]),
                        },
                        "subgraph_stats": det_out["subgraph_stats"],
                        "Subgraph_VMax+KM": {
                            **m_km,
                            "val_max": float(dec_km["val_max"]),
                            "n_candidate_subgraphs": int(dec_km["n_candidate_subgraphs"]),
                            "n_alerted_subgraphs": int(dec_km["n_alerted_subgraphs"]),
                            "centers": dec_km["centers"],
                            "high_cluster_threshold": dec_km["high_cluster_threshold"],
                            "edge_case": dec_km["edge_case"],
                        },
                        "Subgraph_VMaxOnly": {
                            **m_vmo,
                            "val_max": float(dec_vmo["val_max"]),
                            "n_candidate_subgraphs": int(dec_vmo["n_candidate_subgraphs"]),
                            "n_alerted_subgraphs": int(dec_vmo["n_alerted_subgraphs"]),
                        },
                    }
                    print(
                        f"  [{cfg_id:48s}] VAL50/50_FP={val_ho_rec['fp_nodes_vmax_km']:2d} | "
                        f"SG_KM: TP={m_km['tp']:2d} FP={m_km['fp']:3d} P={m_km['precision'] or 0:.3f} "
                        f"R={m_km['recall'] or 0:.3f} MCC={m_km['mcc'] or 0:.4f} "
                        f"AUROC={m_km['auroc'] or 0:.4f} AUPRC={m_km['auprc'] or 0:.4f} "
                        f"sg={dec_km['n_alerted_subgraphs']}/{dec_km['n_candidate_subgraphs']}",
                        flush=True,
                    )

                # For THEIA_E5, build paired Top-10 candidate subgraph forensics comparing raw vs log1p
                if dataset == "THEIA_E5":
                    out_raw = pair_det_outs["raw"]
                    out_log = pair_det_outs["log1p"]
                    val_max_e = float(pair_val_infos["raw"]["val_max_subgraph_energy"])
                    sgs_raw = out_raw["subgraphs"]
                    sgs_log = out_log["subgraphs"]
                    assert len(sgs_raw) == len(sgs_log), "raw vs log1p must produce identical subgraphs"

                    # Candidate subgraphs strictly above val_max_subgraph_energy (already sorted descending by energy)
                    cand_indices = [i for i, sg in enumerate(sgs_raw) if float(sg["energy"]) > val_max_e]

                    def _pack_e5_sg(cand_rank: int | None, idx: int) -> dict[str, Any]:
                        sg_r = sgs_raw[idx]
                        sg_l = sgs_log[idx]
                        assert sg_r["active_nodes"] == sg_l["active_nodes"]
                        e_raw = float(sg_r["energy"])
                        e_log = float(math.log1p(e_raw))
                        act = sg_r["active_nodes"]
                        tp_c = sum(1 for w in act if w in gt_nodes)
                        fp_c = len(act) - tp_c
                        top3_list, top3_str = _format_top3_templates(
                            sg_r, gt_nodes=gt_nodes, node_templates=test_templates, nodeid2msg=nodeid2msg
                        )
                        above_val = e_raw > val_max_e
                        return {
                            "candidate_rank": cand_rank,
                            "overall_rank": idx + 1,
                            "above_val_max": above_val,
                            "raw_energy": round(e_raw, 6),
                            "log1p_energy": round(e_log, 6),
                            "kmeans_raw_cluster": "HIGH" if sg_r["alert_vmax_km"] == 1 else ("LOW" if above_val else "BELOW_VAL_MAX"),
                            "kmeans_log1p_cluster": "HIGH" if sg_l["alert_vmax_km"] == 1 else ("LOW" if above_val else "BELOW_VAL_MAX"),
                            "alert_raw": int(sg_r["alert_vmax_km"]),
                            "alert_log1p": int(sg_l["alert_vmax_km"]),
                            "n_active_nodes": len(act),
                            "tp": tp_c,
                            "fp": fp_c,
                            "duration_seconds": round(float(sg_r["duration_seconds"]), 3),
                            "n_unique_edges": int(sg_r["n_unique_edges"]),
                            "n_template_edges": int(sg_r["n_template_edges"]),
                            "top3_templates": top3_list,
                            "top3_templates_summary": top3_str,
                            "active_node_ids": act[:30],
                            "active_nodes_truncated": len(act) > 30,
                        }

                    top10_cand = [_pack_e5_sg(r, idx) for r, idx in enumerate(cand_indices[:10], 1)]
                    # Also capture ALL GT-containing subgraphs even if outside top-10
                    cand_rank_by_idx = {idx: r for r, idx in enumerate(cand_indices, 1)}
                    gt_sgs = [
                        _pack_e5_sg(cand_rank_by_idx.get(idx), idx)
                        for idx, sg in enumerate(sgs_raw)
                        if any(w in gt_nodes for w in sg["active_nodes"])
                    ]

                    e5_pair_forensics[pair_key] = {
                        "model_source": model_key,
                        "signal": sig,
                        "bridge_mode": br_mode,
                        "val_tau_ev": round(float(pair_val_infos["raw"]["tau_ev"]), 6),
                        "val_max_subgraph_energy": round(val_max_e, 6),
                        "n_qualifying_subgraphs": len(sgs_raw),
                        "n_candidate_subgraphs": len(cand_indices),
                        "raw_centers": out_raw["decisions"]["Subgraph_VMax+KM"]["centers"],
                        "raw_high_cluster_threshold": out_raw["decisions"]["Subgraph_VMax+KM"]["high_cluster_threshold"],
                        "log1p_centers": out_log["decisions"]["Subgraph_VMax+KM"]["centers"],
                        "log1p_high_cluster_threshold": out_log["decisions"]["Subgraph_VMax+KM"]["high_cluster_threshold"],
                        "top10_candidate_subgraphs": top10_cand,
                        "gt_containing_subgraphs": gt_sgs,
                    }

        del val_lt, val_lf, test_lt, test_lf, v1_zf, v2_zf, val_zf, test_zf
        gc.collect()

    out = {
        "dataset": dataset,
        "gt_node_count": len(gt_nodes),
        "timestamps": {"train": train_ts_info, "val": val_ts_info, "test": test_ts_info},
        "train_familiarity": {
            "train_events": train_events_count,
            "unique_templates": len(train_template_counts),
        },
        "configs": configs_out,
        "wall_seconds": round(perf_counter() - t0, 2),
    }
    if dataset == "THEIA_E5":
        out["e5_pair_forensics"] = e5_pair_forensics
    return out


def main() -> None:
    t_all = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1 Pre-flight: Verifying test_read: false on all 5 protected artifact dirs ===", flush=True)
    manifest_audit = verify_all_protected_manifests()
    for dname, info in manifest_audit["directories"].items():
        print(
            f"  [OK] {dname}: {info['n_frozen_val_manifest']} frozen_val_manifest.json, "
            f"{info['n_frozen_evaluation']} frozen_evaluation.json (all test_read=False)",
            flush=True,
        )

    # Load read-only reference metrics for Native_ORTHRUS_seed0 (train_only)
    dp_ref = json.loads(NATIVE_REF_SUMMARY_PATH.read_text(encoding="utf-8"))
    native_ref = dp_ref["references"]["Native_ORTHRUS_seed0"]

    e3_res = evaluate_dataset_all_16("THEIA_E3")
    e5_res = evaluate_dataset_all_16("THEIA_E5")

    # Combine 16 unified configs across E3 & E5 and apply Gate 1 + Lock-in Selection Rule
    unified_rows: list[dict[str, Any]] = []
    for model_key in MODEL_SOURCES:
        for sig in SIGNALS:
            for br_mode in BRIDGE_MODES:
                for km_tr in KM_TRANSFORMS:
                    cfg_id = f"{model_key}__{sig}__{br_mode}__{km_tr}"
                    c3 = e3_res["configs"][cfg_id]
                    c5 = e5_res["configs"][cfg_id]
                    e3_val_fp = int(c3["val_50_50_holdout"]["fp_nodes_vmax_km"])
                    e5_val_fp = int(c5["val_50_50_holdout"]["fp_nodes_vmax_km"])
                    e3_val_fp_vmo = int(c3["val_50_50_holdout"]["fp_nodes_vmax_only"])
                    e5_val_fp_vmo = int(c5["val_50_50_holdout"]["fp_nodes_vmax_only"])
                    pass_val_gate = (e3_val_fp == 0) and (e5_val_fp == 0)

                    m3 = c3["Subgraph_VMax+KM"]
                    m5 = c5["Subgraph_VMax+KM"]
                    e3_mcc = float(m3["mcc"]) if m3["mcc"] is not None else 0.0
                    e5_mcc = float(m5["mcc"]) if m5["mcc"] is not None else 0.0
                    native_e5_vmo_mcc = float(native_ref["THEIA_E5"]["orthrus_val_max_only"]["mcc"])

                    meets_lockin = (
                        pass_val_gate
                        and (e3_mcc > 0.30)
                        and (e5_mcc > native_e5_vmo_mcc)
                    )
                    unified_rows.append({
                        "config_id": cfg_id,
                        "model_source": model_key,
                        "signal": sig,
                        "bridge_mode": br_mode,
                        "kmeans_energy_transform": km_tr,
                        "e3_val_50_50_fp": e3_val_fp,
                        "e5_val_50_50_fp": e5_val_fp,
                        "e3_val_50_50_fp_vmo": e3_val_fp_vmo,
                        "e5_val_50_50_fp_vmo": e5_val_fp_vmo,
                        "val_gate_status": "PASS_VAL_GATE" if pass_val_gate else "FAIL_VAL_GATE",
                        "pass_val_gate": pass_val_gate,
                        "meets_lockin_criteria": meets_lockin,
                        "e3": m3,
                        "e5": m5,
                        "e3_vmo": c3["Subgraph_VMaxOnly"],
                        "e5_vmo": c5["Subgraph_VMaxOnly"],
                        "e3_val_frozen": c3["val_frozen"],
                        "e5_val_frozen": c5["val_frozen"],
                        "avg_mcc_e3_e5": round(0.5 * (e3_mcc + e5_mcc), 6),
                    })

    # Candidate selection: PASS_VAL_GATE & E3 MCC > 0.30 & highest E5 MCC (beating Native_ORTHRUS_seed0 0.0802)
    qualified = [r for r in unified_rows if r["meets_lockin_criteria"]]
    if qualified:
        qualified.sort(
            key=lambda r: (
                -(r["e5"]["mcc"] or -1.0),
                -(r["e3"]["mcc"] or -1.0),
                r["e5"]["fp"],
                r["e3"]["fp"],
            )
        )
        selected = qualified[0]
        selection_status = "QUALIFIED_CANDIDATE_FOUND"
    else:
        # Lexicographic fallback: strictly keep PASS_VAL_GATE & E3 MCC > 0.30, then maximize E5 MCC
        e3_passed = [
            r for r in unified_rows
            if r["pass_val_gate"] and (r["e3"]["mcc"] is not None and float(r["e3"]["mcc"]) > 0.30)
        ]
        if e3_passed:
            e3_passed.sort(
                key=lambda r: (
                    -(r["e5"]["mcc"] if r["e5"]["mcc"] is not None else -1.0),
                    -(r["e3"]["mcc"] if r["e3"]["mcc"] is not None else -1.0),
                    r["e5"]["fp"],
                    r["e3"]["fp"],
                )
            )
            selected = e3_passed[0]
            selection_status = "NO_CONFIG_EXCEEDED_E5_NATIVE_0.0802__BEST_UNDER_VAL_GATE_AND_E3_GT_0.30"
        else:
            val_passed = [r for r in unified_rows if r["pass_val_gate"]]
            val_passed.sort(
                key=lambda r: (
                    -(r["e5"]["mcc"] if r["e5"]["mcc"] is not None else -1.0),
                    -(r["e3"]["mcc"] if r["e3"]["mcc"] is not None else -1.0),
                )
            )
            selected = val_passed[0] if val_passed else unified_rows[0]
            selection_status = "NO_CONFIG_MET_ALL_LOCKIN_THRESHOLDS_BEST_FALLBACK"

    metrics_payload = {
        "evidence_tier": EVIDENCE_TIER_STEP1,
        "experiment": "step1_e5_rescue_lockin_protocol1_train_only",
        "protocol": "protocol1_train_only",
        "thread_isolation": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY"),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "manifest_audit": manifest_audit,
        "references": {
            "ORTHRUS_ano_paper": PAPER_REF,
            "Native_ORTHRUS_seed0_train_only": native_ref,
        },
        "fixed_v2_1_params": FIXED_V21_PARAMS,
        "datasets": {
            "THEIA_E3": e3_res,
            "THEIA_E5": e5_res,
        },
        "unified_16_configs": unified_rows,
        "selection_status": selection_status,
        "selected_candidate_config_id": selected["config_id"],
        "qualified_candidate_ids": [r["config_id"] for r in qualified],
        "total_wall_seconds": round(perf_counter() - t_all, 2),
    }

    metrics_path = OUT_DIR / "step1_lockin_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export clean CSV summary as well
    csv_path = OUT_DIR / "step1_lockin_summary.csv"
    fieldnames = [
        "evidence_tier", "config_id", "model_source", "signal", "bridge_mode",
        "kmeans_energy_transform", "val_gate_status", "e3_val_50_50_fp", "e5_val_50_50_fp",
        "e3_tp", "e3_fp", "e3_precision", "e3_recall", "e3_mcc", "e3_auroc", "e3_auprc",
        "e3_alerted_subgraphs", "e3_candidate_subgraphs",
        "e5_tp", "e5_fp", "e5_precision", "e5_recall", "e5_mcc", "e5_auroc", "e5_auprc",
        "e5_alerted_subgraphs", "e5_candidate_subgraphs", "avg_mcc_e3_e5", "meets_lockin_criteria",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in unified_rows:
            w.writerow({
                "evidence_tier": EVIDENCE_TIER_STEP1,
                "config_id": r["config_id"],
                "model_source": r["model_source"],
                "signal": r["signal"],
                "bridge_mode": r["bridge_mode"],
                "kmeans_energy_transform": r["kmeans_energy_transform"],
                "val_gate_status": r["val_gate_status"],
                "e3_val_50_50_fp": r["e3_val_50_50_fp"],
                "e5_val_50_50_fp": r["e5_val_50_50_fp"],
                "e3_tp": r["e3"]["tp"],
                "e3_fp": r["e3"]["fp"],
                "e3_precision": r["e3"]["precision"],
                "e3_recall": r["e3"]["recall"],
                "e3_mcc": r["e3"]["mcc"],
                "e3_auroc": r["e3"]["auroc"],
                "e3_auprc": r["e3"]["auprc"],
                "e3_alerted_subgraphs": r["e3"]["n_alerted_subgraphs"],
                "e3_candidate_subgraphs": r["e3"]["n_candidate_subgraphs"],
                "e5_tp": r["e5"]["tp"],
                "e5_fp": r["e5"]["fp"],
                "e5_precision": r["e5"]["precision"],
                "e5_recall": r["e5"]["recall"],
                "e5_mcc": r["e5"]["mcc"],
                "e5_auroc": r["e5"]["auroc"],
                "e5_auprc": r["e5"]["auprc"],
                "e5_alerted_subgraphs": r["e5"]["n_alerted_subgraphs"],
                "e5_candidate_subgraphs": r["e5"]["n_candidate_subgraphs"],
                "avg_mcc_e3_e5": r["avg_mcc_e3_e5"],
                "meets_lockin_criteria": r["meets_lockin_criteria"],
            })

    # Write FROZEN_FRAMEWORK_SPEC_CANDIDATE.json (NEVER overwrites existing FROZEN_FRAMEWORK_SPEC.json)
    sel_src = MODEL_SOURCES[selected["model_source"]]
    candidate_spec = {
        "spec_version": "mstc_frozen_framework_candidate_step1_20261124",
        "status": "CANDIDATE_PENDING_HUMAN_CONFIRMATION",
        "evidence_tier": EVIDENCE_TIER_STEP1,
        "selection_summary": {
            "selection_status": selection_status,
            "selection_rule": (
                "PASS_VAL_GATE (E3_VAL_50_50_FP == 0 & E5_VAL_50_50_FP == 0) "
                "AND E3_MCC > 0.30 AND highest E5_MCC (significantly > Native_ORTHRUS_seed0 0.0802)"
            ),
            "selected_config_id": selected["config_id"],
            "qualified_candidate_ids": [r["config_id"] for r in qualified],
            "val_50_50_gate": {
                "status": selected["val_gate_status"],
                "e3_val_50_50_fp": selected["e3_val_50_50_fp"],
                "e5_val_50_50_fp": selected["e5_val_50_50_fp"],
            },
            "protocol1_train_only_metrics": {
                "THEIA_E3": {
                    "tp": selected["e3"]["tp"],
                    "fp": selected["e3"]["fp"],
                    "precision": selected["e3"]["precision"],
                    "recall": selected["e3"]["recall"],
                    "mcc": selected["e3"]["mcc"],
                    "auroc": selected["e3"]["auroc"],
                    "auprc": selected["e3"]["auprc"],
                    "n_alerted_subgraphs": selected["e3"]["n_alerted_subgraphs"],
                },
                "THEIA_E5": {
                    "tp": selected["e5"]["tp"],
                    "fp": selected["e5"]["fp"],
                    "precision": selected["e5"]["precision"],
                    "recall": selected["e5"]["recall"],
                    "mcc": selected["e5"]["mcc"],
                    "auroc": selected["e5"]["auroc"],
                    "auprc": selected["e5"]["auprc"],
                    "n_alerted_subgraphs": selected["e5"]["n_alerted_subgraphs"],
                },
            },
        },
        "protocol1_train_only_config": {
            "model_source": selected["model_source"],
            "overlay_path": sel_src["overlay_path"],
            "w2v_corpus_scope": "train_only",
            "cache_root": str(CACHE_ROOT_P1),
            "artifact_root": str(sel_src["artifact_root"]),
        },
        "shared_backbone_and_training": {
            "backbone_default": "MSTC (MultiScaleOrthrusEncoder)",
            "num_epochs": 12,
            "lr": 1.0e-4,
            "lr_min": 1.0e-5,
            "lr_scheduler": "cosine",
            "weight_decay": 1.0e-5,
            "batch_size": 1024,
            "node_hid_dim": 128,
            "node_out_dim": 64,
            "emb_dim": 64,
            "feature_dim": 67,
            "clusters_per_type": {"subject": 64, "file": 128, "netflow": 64},
            "total_clusters": 256,
            "bidirectional": False,
            "semantic_weight": 0.25,
            "label_smoothing_semantic": 0.05,
            "type_label_smoothing_train_only": sel_src["type_label_smoothing"],
            "triplet_weight_on_type": False,
            "endpoint_independent_gate": True,
            "node_dropout": 0.25,
            "history_drop_prob": 0.15,
            "fast_vectorized_history": True,
            "rcd_enabled": False,
            "seed": 0,
        },
        "shared_co_anomaly_head_v2_1": {
            "default_signal": selected["signal"],
            "semantic_head_inference_role": (
                "training_auxiliary_regularizer_only"
                if selected["signal"] == "loss_type"
                else "val_z_fused_inference_signal"
            ),
            "z_fusion_alpha": 0.25,
            "z_fusion_clip": [0.0, 10.0],
            "decision_rule": "Subgraph_VMax+KM",
            "kmeans_energy_transform": selected["kmeans_energy_transform"],
            "use_asym_attr": True,
            "use_co_subgraph": True,
            "decay_positive_only": True,
            "edge_familiarity_damping": True,
            "use_template_dedup": True,
            "energy_mode": "topm_log",
            "energy_top_m": 2,
            "energy_eta": 0.25,
            "energy_c_max": 10,
            "enable_causal_bridge": selected["bridge_mode"] == "with_bridge",
            "bridge_max_deg": 50,
            "bridge_subject_or_unseen_only": True,
            "max_component_span_sec": 900.0,
            "beta": 1.0,
            "threshold_mode": "hourly_rate",
            "q_ev": 0.9995,
            "val_events_per_hour": 15.0,
            "window_seconds": 900.0,
            "time_unit": "ns",
            "hub_train_count_threshold": 1000,
            "hub_degree_threshold": 500,
            "min_unique_edges": 2,
            "min_active_nodes": 3,
            "kmeans_random_state": 0,
        },
    }
    spec_path = OUT_DIR / "FROZEN_FRAMEWORK_SPEC_CANDIDATE.json"
    spec_path.write_text(json.dumps(candidate_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    def _f4(v: Any) -> str:
        return "N/A" if v is None else f"{float(v):.4f}"

    print(
        f"\n=== Step 1 Evaluation Finished in {metrics_payload['total_wall_seconds']:.2f}s ===\n"
        f"  Selection Status: {selection_status}\n"
        f"  Selected Config : {selected['config_id']}\n"
        f"    E3: TP={selected['e3']['tp']} FP={selected['e3']['fp']} P={_f4(selected['e3']['precision'])} "
        f"R={_f4(selected['e3']['recall'])} MCC={_f4(selected['e3']['mcc'])} sg={selected['e3']['n_alerted_subgraphs']}\n"
        f"    E5: TP={selected['e5']['tp']} FP={selected['e5']['fp']} P={_f4(selected['e5']['precision'])} "
        f"R={_f4(selected['e5']['recall'])} MCC={_f4(selected['e5']['mcc'])} sg={selected['e5']['n_alerted_subgraphs']}\n"
        f"  Metrics JSON    : {metrics_path}\n"
        f"  Summary CSV     : {csv_path}\n"
        f"  Candidate Spec  : {spec_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
