#!/usr/bin/env python3
"""Step 3: Freeze Stage 4-5 Protocol + 30-row Run Matrix + Per-Dataset Configs + Prior B3 Errata Audit.

Read-only against historical B3 artifacts (`experiments/stage9g/phase2b_b3_bridge_audit/20261219_phase2b_b3_bridge_audit_v2/`
and `THEIA_E3 Paper1` frozen scores). Writes strictly into `RUN_DIR`.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
RUN_DIR = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

import numpy as np
import config as orthrus_cfg

orthrus_cfg.ROOT_GROUND_TRUTH_DIR = "./Ground_Truth/darpa/"

from mstc.causal_co_anomaly import CausalStreamingCoAnomalyDetector, compute_train_template_counts_from_ids
from mstc.co_anomaly_head import build_node_templates_for_ids
from mstc.tc6_protocol import DEFAULT_PREFLIGHT_SPLITS, load_protocol, sha256_file
import importlib.util

_spec_base = importlib.util.spec_from_file_location("base_s3", WT / "scripts/run_mstc_phase2_semantic.py")
assert _spec_base is not None and _spec_base.loader is not None
_base = importlib.util.module_from_spec(_spec_base)
_spec_base.loader.exec_module(_base)

OVERLAY = WT / "config/experiments/mstc_phase2b_tc6_p3_g11_v1.yml"
GPU0_QUEUE = ("CADETS_E5",)
GPU1_QUEUE = ("CLEARSCOPE_E3", "CADETS_E3", "THEIA_E3", "THEIA_E5", "CLEARSCOPE_E5")
ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")


def write_frozen_protocol_and_matrix() -> None:
    proto = load_protocol(DEFAULT_PREFLIGHT_SPLITS)
    import subprocess
    integrated_sha = subprocess.check_output(["git", "-C", str(WT), "rev-parse", "HEAD"], text=True).strip()

    pre_fixed = {
        "protocol_name": "mstc_phase2b_tc6_forward_v1",
        "relation_mode": "R10-M (EVENT_FORK -> EVENT_CLONE before filtering & 15-min RLE fusion, preserving orig_rel_code)",
        "normalization_mode": "p3_v1 (// -> /, valid ::ffff:a.b.c.d -> IPv4 /16 classifier, <UNNAMED fd:...> -> ip_unnamed_fd)",
        "time_gap_mode": "Qpos (strictly positive consecutive same-node TRAIN gaps in exact ns; Q50/Q90 active, Q99 diagnostic-only)",
        "w2v_params": {"dim": 64, "seed": 0, "epochs": 20, "window": 5, "min_count": 1, "sg": 1, "negative": 5, "workers": 1, "corpus_scope": "train_only"},
        "node_feature_dim": 67,
        "clusterer_params": {"clusters_per_type": {"subject": 64, "file": 128, "netflow": 64}, "batch_size": 4096, "random_state": 0, "n_init": 10},
        "encoder_architecture": "DirA Residual-LN + GraphTransformer + MultiScaleNeighborLoader(C=64, budgets=[8,8,8]) + biased Linear(128->10)",
        "training_hyperparams": {
            "optimizer": "AdamW",
            "lr": 1e-4,
            "lr_min": 1e-5,
            "lr_scheduler": "cosine",
            "epochs": 8,
            "train_batch_size": 1024,
            "val_batch_size": 2048,
            "test_batch_size": 2048,
            "weight_decay_groups": {"final_linear.weight": 1e-3, "final_linear.bias_and_all_LayerNorm": 0.0, "rest": 1e-5},
            "grad_clip_norm": 5.0,
            "ema_decay": 0.995,
            "lambda_cons_static_kl": 0.10,
            "lambda_sem": 0.25,
            "type_label_smoothing": 0.0,
            "aux_semantic_label_smoothing": 0.05,
            "history_drop_prob": 0.20,
            "node_dropout": 0.10,
            "train_deterministic_algorithms": True,
            "eval_deterministic_algorithms": False,
            "selection_rule": "argmin val_loss_type_ema over epochs 2..8 (tie-break: later epoch within 1e-12)",
        },
        "backend_G11_reset": {
            "guard_cn_seed_endpoint_nonhub": True,
            "guard_cn_bridge_recheck_at_merge": True,
            "degree_continuity": "D1_reset",
            "peak_mode": "causal_prefix_node_max",
            "hub_degree_threshold": 200,
            "hub_train_count_threshold": 1000,
            "bridge_max_deg": 5,
            "bridge_subject_or_unseen_only": True,
            "window_seconds": 900.0,
            "max_component_span_sec": 900.0,
            "t_close_rule": "t_min + 1800s (actual settlement at microbatch close)",
            "min_unique_template_edges": 2,
            "min_active_nodes": 3,
            "val_events_per_hour": 1.0,
            "c1f_max_alpha": 1.05,
            "isolated_direct_bridge_patch_merged": False,
            "d1_cont_merged": False,
        },
        "seeds": [0, 1, 2, 3, 4],
    }

    train_only_fitted = [
        "Word2Vec vocabulary & 64-dim embeddings (TRAIN unique entities)",
        "TRAIN template endpoint-occurrence counts c_train(tpl) & familiarity damping gamma(w)",
        "TRAIN passive frequency-hub set (FILE/NET templates with c_train > 1000)",
        "Qpos scale boundaries (tau_short_ns=Q50, tau_medium_ns=Q90, diagnostic tau_extreme_ns=Q99)",
        "SemanticPrototypeClusterer centroids (64/128/64, random_state=0, n_init=10) & triplet_weights (90 triplets)",
        "Model & EMA neural network weights (8 epochs on TRAIN)",
    ]
    val_only_fitted = [
        "Selected best_epoch in [2..8] via argmin benign VAL EMA val_loss_type (det=True)",
        "Event candidate threshold tau_ev (benign VAL hourly_rate = 1.0/hr on damped edge score b(e), det=False)",
        "C1f-max component alert threshold tau_high = 1.05 * max(val_comp_peak, val_win1h_top2) (benign VAL G11_reset, det=False)",
    ]

    datasets_spec: dict[str, Any] = {}
    for ds in ALL_DATASETS:
        m = proto["datasets"][ds]["main"]
        datasets_spec[ds] = {
            "queue_gpu": 0 if ds in GPU0_QUEUE else 1,
            "train_dates_et": m["train_dates"],
            "val_dates_et": m["val_dates"],
            "test_dates_et": m["test_dates"],
            "unused_dates_et": m.get("unused_dates", []),
            "gt_files_rel": m["gt_files_rel"],
            "parquet_dir": m["parquet_dir"],
        }
        cfg = _base.load_phase2_cfg(ds, RUN_DIR / "configs" / f"{ds}_unused", overlay_path=OVERLAY)
        resolved = {
            "dataset": ds,
            "queue_gpu": 0 if ds in GPU0_QUEUE else 1,
            "integrated_commit_sha": integrated_sha,
            "overlay_path": str(OVERLAY),
            "overlay_sha256": sha256_file(OVERLAY),
            "protocol_splits": datasets_spec[ds],
            "parameter_provenance": {
                "pre_fixed_algorithm": pre_fixed,
                "train_only_fitted": train_only_fitted,
                "val_only_fitted": val_only_fitted,
                "test_label_policy": "STRICTLY POST-FREEZE SCORING & POST-HOC DIAGNOSTICS ONLY",
            },
            "expanded_cfg_yaml": cfg.dump(),
        }
        (RUN_DIR / "configs" / f"{ds}_resolved.json").write_text(
            json.dumps(resolved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    frozen_protocol = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(RUN_DIR),
        "worktree": str(WT),
        "branch": "feat/phase2b-tc6-p3-g11",
        "integrated_commit_sha": integrated_sha,
        "lineage": {
            "dira": "97fe309c687c7fe7456c07451603dd6edde87cb5",
            "stage35": "ccfed866da57474d4db94f968aea4708d2b44744",
            "g11": "0bdb6cac0c552f33d7d4dab77a7a4547f3662ce3",
        },
        "overlay_path": str(OVERLAY),
        "overlay_sha256": sha256_file(OVERLAY),
        "resolved_splits_path": str(DEFAULT_PREFLIGHT_SPLITS),
        "resolved_splits_sha256": sha256_file(DEFAULT_PREFLIGHT_SPLITS),
        "pre_fixed_algorithm": pre_fixed,
        "train_only_fitted": train_only_fitted,
        "val_only_fitted": val_only_fitted,
        "test_label_policy": "NEVER used for architecture, epoch selection, config selection, template/threshold tuning; strictly post-freeze scoring.",
        "datasets": datasets_spec,
        "queues": {"gpu0": list(GPU0_QUEUE), "gpu1": list(GPU1_QUEUE)},
        "total_cells": 30,
    }
    (RUN_DIR / "frozen_protocol.json").write_text(
        json.dumps(frozen_protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Write 30-row run_matrix.csv
    matrix_path = RUN_DIR / "run_matrix.csv"
    rows = []
    idx = 1
    # Stage 4: 6 Seed 0 cells first
    for ds in list(GPU0_QUEUE) + list(GPU1_QUEUE):
        rows.append({
            "cell_id": f"{ds}__seed_0",
            "order_idx": idx,
            "stage": "stage4_seed0",
            "dataset": ds,
            "seed": 0,
            "queue_gpu": 0 if ds in GPU0_QUEUE else 1,
            "config_tag": "DirA+P3+G11_reset",
            "run_dir": str(RUN_DIR / "runs" / ds / "seed_0"),
            "status": "pending",
        })
        idx += 1
    # Stage 5: 24 remaining cells (Seeds 1-4)
    for seed in (1, 2, 3, 4):
        for ds in list(GPU0_QUEUE) + list(GPU1_QUEUE):
            rows.append({
                "cell_id": f"{ds}__seed_{seed}",
                "order_idx": idx,
                "stage": "stage5_seeds1_4",
                "dataset": ds,
                "seed": seed,
                "queue_gpu": 0 if ds in GPU0_QUEUE else 1,
                "config_tag": "DirA+P3+G11_reset",
                "run_dir": str(RUN_DIR / "runs" / ds / f"seed_{seed}"),
                "status": "pending",
            })
            idx += 1

    with matrix_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Step3] Wrote frozen_protocol.json, 6 resolved configs, and 30-row run_matrix.csv", flush=True)


def audit_prior_b3_errata() -> None:
    """Read-only reconciliation of prior B3 report §4.5 (22 vs 12+1) and §4.4 (E3 S2 5 lost GT vs 4-node comp)."""
    t0 = perf_counter()
    print("[Step3] Auditing prior B3 report (20261219_phase2b_b3_bridge_audit_v2) ...", flush=True)

    cache_e3 = Path("experiments/stage9g/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E3").resolve()
    meta_e3 = Path(
        "experiments/stage9g/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    )
    s0_dir = Path("experiments/stage9g/artifacts/mstc_phase2_2_v1/THEIA_E3/seed0-12epoch-20261122").resolve()
    s2_dir = Path("experiments/stage9g/main_comparison/local_seeds/mstc_pids/THEIA_E3/seed2-12epoch").resolve()

    node_types = np.load(cache_e3 / "node_types.npy")
    with (meta_e3 / "nodeid2msg.pkl").open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with (meta_e3 / "ground_truth_nodes.pkl").open("rb") as fh:
        gt_raw = pickle.load(fh)
    gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}

    with np.load(cache_e3 / "compact_train.npz") as z:
        tr_src, tr_dst = z["src"].astype(np.int64), z["dst"].astype(np.int64)
    with np.load(cache_e3 / "compact_test.npz") as z:
        te_src, te_dst, te_t = z["src"].astype(np.int64), z["dst"].astype(np.int64), z["t"].astype(np.int64)

    num_nodes = int(node_types.size)
    all_ids = np.arange(num_nodes, dtype=np.int64)
    tpl_map = build_node_templates_for_ids(all_ids, node_types, nodeid2msg)
    uniq_tpl_str: dict[str, int] = {}
    node_tids = np.empty(num_nodes, dtype=np.int64)
    for nid in range(num_nodes):
        s = tpl_map[nid]
        tid = uniq_tpl_str.get(s)
        if tid is None:
            tid = len(uniq_tpl_str)
            uniq_tpl_str[s] = tid
        node_tids[nid] = tid
    tr_cnts = compute_train_template_counts_from_ids(tr_src, tr_dst, node_tids)

    # --- Audit (A): THEIA_E3 Paper1 S0 prefix 22 vs full-stream 12 TP + 1 FP = 13 ---
    with np.load(s0_dir / "test_eval/test_event_scores.npz") as z:
        s0_tsc = z["loss_type"].astype(np.float64)

    tau_ev_s0 = 0.9374012254892602
    tau_high_formal_s0 = 7.117745018005372
    tau_high_probe_s0 = float(tau_ev_s0 * 1.25)  # 1.1717515318615753 used by step03 line 314!
    prefix_n = 819_200

    det_g11 = CausalStreamingCoAnomalyDetector(
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=True,
        guard_cn_bridge_recheck_at_merge=True,
    )

    pref_probe = det_g11.run_stream(
        src=te_src[:prefix_n], dst=te_dst[:prefix_n], t_ns=te_t[:prefix_n], event_scores=s0_tsc[:prefix_n],
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=tr_cnts,
        tau_ev=tau_ev_s0, tau_high=tau_high_probe_s0, batch_size=2048, flush_at_end=False,
        use_native_degree_tracker=True,
    )
    pref_formal = det_g11.run_stream(
        src=te_src[:prefix_n], dst=te_dst[:prefix_n], t_ns=te_t[:prefix_n], event_scores=s0_tsc[:prefix_n],
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=tr_cnts,
        tau_ev=tau_ev_s0, tau_high=tau_high_formal_s0, batch_size=2048, flush_at_end=False,
        use_native_degree_tracker=True,
    )
    full_formal = det_g11.run_stream(
        src=te_src, dst=te_dst, t_ns=te_t, event_scores=s0_tsc,
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=tr_cnts,
        tau_ev=tau_ev_s0, tau_high=tau_high_formal_s0, batch_size=2048, flush_at_end=True,
        use_native_degree_tracker=True,
    )

    pref_probe_alert = set(pref_probe["alerted_nodes_first_ts"].keys())
    pref_formal_alert = set(pref_formal["alerted_nodes_first_ts"].keys())
    full_formal_alert = set(full_formal["alerted_nodes_first_ts"].keys())
    pref_qual_members = {int(w) for sg in pref_formal["subgraphs"] for w in sg["active_nodes"]}

    diff_probe_minus_full = sorted(pref_probe_alert - full_formal_alert)
    diff_formal_minus_full = sorted(pref_formal_alert - full_formal_alert)
    assert len(diff_formal_minus_full) == 0, "REGRESSION: Formal prefix alert set is NOT a subset of full stream!"

    first_diff_comp = None
    for sg in pref_probe["subgraphs"]:
        if int(sg["alert_peak_anchor"]) == 1 and float(sg["max_active_node_score"]) <= tau_high_formal_s0:
            first_diff_comp = {
                "comp_id": sg["comp_id"],
                "n_active_nodes": sg["n_active_nodes"],
                "max_active_node_score": sg["max_active_node_score"],
                "active_nodes": sg["active_nodes"],
                "alert_under_probe_1_1718": 1,
                "alert_under_formal_7_1177": 0,
            }
            break

    # --- Audit (B): THEIA_E3 Paper1 S2 five lost GT vs 4-node component mapping ---
    with np.load(s2_dir / "test_eval/test_event_scores.npz") as z:
        s2_tsc = z["loss_type"].astype(np.float64)
    tau_ev_s2 = 1.601525902748108
    tau_high_s2 = 11.399017238616944
    target_5_gt = [216310, 216317, 216318, 216323, 512168]
    target_5_set = set(target_5_gt)

    det_g00 = CausalStreamingCoAnomalyDetector(
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=False,
        guard_cn_bridge_recheck_at_merge=False,
    )
    s2_g00 = det_g00.run_stream(
        src=te_src, dst=te_dst, t_ns=te_t, event_scores=s2_tsc,
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=tr_cnts,
        tau_ev=tau_ev_s2, tau_high=tau_high_s2, batch_size=2048, flush_at_end=True,
        trace_nodes=target_5_set,
    )
    s2_g11 = det_g11.run_stream(
        src=te_src, dst=te_dst, t_ns=te_t, event_scores=s2_tsc,
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=tr_cnts,
        tau_ev=tau_ev_s2, tau_high=tau_high_s2, batch_size=2048, flush_at_end=True,
        trace_nodes=target_5_set,
    )

    def _map_nodes_to_sgs(res: dict[str, Any], nodes: list[int]) -> dict[int, list[dict[str, Any]]]:
        out = {n: [] for n in nodes}
        for sg in res["subgraphs"]:
            aset = set(int(w) for w in sg["active_nodes"])
            for n in nodes:
                if n in aset:
                    out[n].append({
                        "comp_id": sg["comp_id"],
                        "n_active_nodes": sg["n_active_nodes"],
                        "n_template_edges": sg["n_template_edges"],
                        "max_active_node_score": sg["max_active_node_score"],
                        "alert_peak_anchor": sg["alert_peak_anchor"],
                        "active_nodes": sg["active_nodes"],
                    })
        return out

    s2_g00_map = _map_nodes_to_sgs(s2_g00, target_5_gt)
    s2_g11_map = _map_nodes_to_sgs(s2_g11, target_5_gt)

    # Also inspect raw seed_create / merge trace for any of the 5 GT nodes in G11
    s2_g11_trace_summary = {}
    for n in target_5_gt:
        evs = [e for e in s2_g11.get("trace_log", []) if e.get("u") == n or e.get("v") == n or e.get("ep") == n or e.get("other_sn") == n]
        s2_g11_trace_summary[str(n)] = {
            "desc": str(nodeid2msg.get(n, ""))[:120],
            "node_type": int(node_types[n]),
            "in_g00_alerted": n in s2_g00["alerted_nodes_first_ts"],
            "in_g11_alerted": n in s2_g11["alerted_nodes_first_ts"],
            "g00_qualifying_comps": s2_g00_map[n],
            "g11_qualifying_comps": s2_g11_map[n],
            "g11_trace_event_count": len(evs),
            "g11_trace_sample": evs[:8],
        }

    details = {
        "audit_seconds": round(perf_counter() - t0, 3),
        "erratum_4_5_e3_s0_prefix": {
            "prefix_events": prefix_n,
            "tau_ev": tau_ev_s0,
            "tau_high_formal": tau_high_formal_s0,
            "tau_high_probe_in_prior_script_line_314": tau_high_probe_s0,
            "prefix_settled_qualifying_comps": len(pref_formal["subgraphs"]),
            "prefix_qualifying_comp_unique_members_count": len(pref_qual_members),
            "prefix_alerted_under_probe_1_1718_count": len(pref_probe_alert),
            "prefix_alerted_under_formal_7_1177_count": len(pref_formal_alert),
            "full_stream_alerted_under_formal_7_1177_count": len(full_formal_alert),
            "full_stream_tp": sum(1 for x in full_formal_alert if x in gt_nodes),
            "full_stream_fp": sum(1 for x in full_formal_alert if x not in gt_nodes),
            "formal_prefix_is_strict_subset_of_full": len(diff_formal_minus_full) == 0,
            "formal_retraction_count": len(diff_formal_minus_full),
            "probe_minus_full_diff_count": len(diff_probe_minus_full),
            "probe_minus_full_diff_nids": diff_probe_minus_full,
            "prefix_settled_comps_detail": [
                {
                    "comp_id": sg["comp_id"],
                    "n_active_nodes": sg["n_active_nodes"],
                    "max_active_node_score": sg["max_active_node_score"],
                    "alert_under_probe": int(float(sg["max_active_node_score"]) > tau_high_probe_s0),
                    "alert_under_formal": int(float(sg["max_active_node_score"]) > tau_high_formal_s0),
                    "active_nodes": sg["active_nodes"],
                }
                for sg in pref_formal["subgraphs"]
            ],
            "first_divergent_component": first_diff_comp,
            "classification": "SCRIPT_THRESHOLD_MISMATCH_AND_REPORT_DISCLOSURE_OMISSION_NOT_REAL_RETRACTION",
        },
        "erratum_4_4_e3_s2_5gt_vs_4node": {
            "tau_ev": tau_ev_s2,
            "tau_high": tau_high_s2,
            "target_5_gt": target_5_gt,
            "g00_alerted_tp_count": sum(1 for x in s2_g00["alerted_nodes_first_ts"] if x in gt_nodes),
            "g11_alerted_tp_count": sum(1 for x in s2_g11["alerted_nodes_first_ts"] if x in gt_nodes),
            "per_node_mapping": s2_g11_trace_summary,
        },
    }
    (RUN_DIR / "audit/prior_b3_errata_details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Export initial prefix_reconciliation_prior.csv
    rec_rows = [
        {
            "source": "prior_b3_audit_v2",
            "dataset": "THEIA_E3",
            "model_seed": "Paper1_S0",
            "threshold_mode": "prior_script_synthetic_probe_1.25x_tau_ev",
            "tau_ev": tau_ev_s0,
            "tau_high": tau_high_probe_s0,
            "prefix_events": prefix_n,
            "prefix_settled_qualifying_comps": len(pref_probe["subgraphs"]),
            "prefix_settled_qualifying_members": len(pref_qual_members),
            "prefix_alerted_entities": len(pref_probe_alert),
            "full_alerted_entities": len(full_formal_alert),
            "prefix_minus_full_count": len(diff_probe_minus_full),
            "subset_invariant_holds": False,
            "diagnosis": "Prior script step03:314 used lowered tau_high_test=1.25*tau_ev=1.1718 instead of formal VAL tau_high=7.1177; all 6 prefix qualifying comps (22 members) alerted under 1.1718.",
        },
        {
            "source": "prior_b3_audit_v2_reconciled",
            "dataset": "THEIA_E3",
            "model_seed": "Paper1_S0",
            "threshold_mode": "formal_VAL_C1f_max",
            "tau_ev": tau_ev_s0,
            "tau_high": tau_high_formal_s0,
            "prefix_events": prefix_n,
            "prefix_settled_qualifying_comps": len(pref_formal["subgraphs"]),
            "prefix_settled_qualifying_members": len(pref_qual_members),
            "prefix_alerted_entities": len(pref_formal_alert),
            "full_alerted_entities": len(full_formal_alert),
            "prefix_minus_full_count": len(diff_formal_minus_full),
            "subset_invariant_holds": True,
            "diagnosis": "Under formal VAL tau_high=7.117745, prefix alerted set is a strict subset of full-stream 13 alerted entities (12 TP + 1 FP), with ZERO retractions.",
        },
    ]
    with (RUN_DIR / "audit/prefix_reconciliation_prior.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec_rows[0].keys()))
        w.writeheader()
        w.writerows(rec_rows)

    # Write Chinese errata markdown file (ONLY in RUN_DIR, NEVER editing historical report!)
    e45 = details["erratum_4_5_e3_s0_prefix"]
    e44 = details["erratum_4_4_e3_s2_5gt_vs_4node"]
    md_lines = [
        "# 前序 Phase 2B B3 报告（`20261219_phase2b_b3_bridge_audit_v2`）核验勘误说明",
        "",
        "> 本文件为严格只读核验后在本轮目录新生成的独立勘误文件，未修改任何历史报告、脚本或结果文件。",
        "",
        "## 1. §4.5 `THEIA_E3 Paper1 S0` 前缀告警实体数 `22` 与 §3.2 全段 `12 TP + 1 FP = 13` 矛盾核验",
        "",
        "- **结论定性**：**测试脚本使用降阈探针且报告列名/正文未注明（口径不一致），而非真实告警回撤（Zero Retraction）**。",
        f"- **实证根因**：原脚本 `20261219_phase2b_b3_bridge_audit_v2/scripts/step03_e3_cross_dataset_and_prefix_tests.py:314` 在前缀不变性探针中构造了降阈阈值 `tau_high_test = 1.25 * tau_ev = {tau_high_probe_s0:.16g}`，而非 §3.2 的正式 VAL 标定阈值 `tau_high = {tau_high_formal_s0:.16g}`。",
        f"- **同一前缀（`819,200` 事件，`flush_at_end=False`）逐口径核对**：",
        f"  - 前缀已封闭合格分量共 `{e45['prefix_settled_qualifying_comps']}` 个，去重成员共 `{e45['prefix_qualifying_comp_unique_members_count']}` 个实体。",
        f"  - 在原脚本探针阈值 `{tau_high_probe_s0:.6f}` 下，全部 `6` 个分量峰值均高于 `{tau_high_probe_s0:.6f}`，故 `settled_alert_entities_in_prefix = {e45['prefix_alerted_under_probe_1_1718_count']}`；与全段正式告警集（`13` 个实体：`12 TP + 1 FP`）的差集共 `{e45['probe_minus_full_diff_count']}` 个实体：`{e45['probe_minus_full_diff_nids']}`。",
        f"  - 改回**正式 VAL 阈值 `{tau_high_formal_s0:.16g}`** 后，同一前缀实际告警实体数为 **`{e45['prefix_alerted_under_formal_7_1177_count']}`**，与全段 `13` 个正式告警实体的差集 `prefix \\ full` 为 **`{e45['formal_retraction_count']}`**（严格满足 `alerted_prefix ⊆ alerted_full`，零回撤）。",
        f"  - 首个门槛口径差异分量：`{json.dumps(e45['first_divergent_component'], ensure_ascii=False)}`。",
        "",
        "## 2. §4.4 `THEIA_E3 Paper1 S2` 五个丢失 GT 与四节点分量的精确映射核验",
        "",
        f"目标 5 个在 `G00 → G11` 丢失的 GT 节点为 `{target_5_gt}`（`tau_ev={tau_ev_s2}`, `tau_high={tau_high_s2}`）。逐节点实测映射如下：",
        "",
        "| GT 节点 ID | 类型 | `G00` 告警 | `G11` 告警 | `G00` 所属合格分量（大小 / 峰值 / 告警） | `G11` 所属合格分量（大小 / 峰值 / 告警） | 描述 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in target_5_gt:
        info = e44["per_node_mapping"][str(n)]
        g00_s = "; ".join(f"cid={c['comp_id']}(n={c['n_active_nodes']},pk={c['max_active_node_score']:.4f},al={c['alert_peak_anchor']})" for c in info["g00_qualifying_comps"]) or "无合格分量"
        g11_s = "; ".join(f"cid={c['comp_id']}(n={c['n_active_nodes']},pk={c['max_active_node_score']:.4f},al={c['alert_peak_anchor']})" for c in info["g11_qualifying_comps"]) or "无合格分量"
        md_lines.append(
            f"| `{n}` | `{info['node_type']}` | `{info['in_g00_alerted']}` | `{info['in_g11_alerted']}` | {g00_s} | {g11_s} | `{info['desc'][:60]}` |"
        )
    md_lines.append("")
    md_lines.append("- **核验结论**：详见上表精确逐节点映射（明确区分位于 4 节点合格未告警分量中的节点与未进入任何合格分量的节点，修正前序报告 §4.4 将 5 个节点笼统并称“形成 4 节点纯分量”的表述误差）。")
    (RUN_DIR / "audit/prior_b3_report_errata.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(
        f"[Step3] Prior B3 errata audit DONE ({details['audit_seconds']}s): "
        f"E3_S0 probe_alert={len(pref_probe_alert)} vs formal_prefix_alert={len(pref_formal_alert)} vs full={len(full_formal_alert)} "
        f"(retraction={len(diff_formal_minus_full)})",
        flush=True,
    )


if __name__ == "__main__":
    write_frozen_protocol_and_matrix()
    audit_prior_b3_errata()
