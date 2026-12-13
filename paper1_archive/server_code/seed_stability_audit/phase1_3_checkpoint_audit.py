#!/usr/bin/env python3
"""Phase 1.3 & Phase 3 Read-Only Multi-Epoch Checkpoint Trajectory & Offline SWA Audit.

Strictly ZERO retraining, ZERO gradient computation, ZERO modification to frozen files.
Performs read-only `model.eval()` + `torch.no_grad()` forward inference on ALREADY-SAVED
epoch checkpoints (`checkpoints/epoch_001.pt .. epoch_012.pt`) and post-hoc uniform
weight averages (offline SWA / checkpoint soup) of those saved checkpoints.
"""

from __future__ import annotations

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

FROZEN_REPO = Path("/home/yby/mstc/code/orthrus-next")
if str(FROZEN_REPO / "src") not in sys.path:
    sys.path.insert(0, str(FROZEN_REPO / "src"))
if str(FROZEN_REPO) not in sys.path:
    sys.path.insert(0, str(FROZEN_REPO))

AUDIT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.phase2_semantic import Phase2FastHistory, SemanticPrototypeClusterer
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
LOCAL_SEEDS_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds")
PLAN_A_SPEC_PATH = FROZEN_REPO / "analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json"
OVERLAY_PATH = FROZEN_REPO / "config/experiments/mstc_phase2_1_v1.yml"
RUNNER_PATH = FROZEN_REPO / "scripts/run_mstc_phase2_semantic.py"

META_DIRS = {
    "THEIA_E3": Path(
        "/mnt/datadisk/yby/mstc/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
    "THEIA_E5": Path(
        "/mnt/datadisk/yby/mstc/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
}

MSTC_3SEED_DIRS = {
    "THEIA_E3": {
        0: P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122",
        1: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E3" / "seed1-12epoch",
        2: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E3" / "seed2-12epoch",
    },
    "THEIA_E5": {
        0: P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122",
        1: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E5" / "seed1-12epoch",
        2: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E5" / "seed2-12epoch",
    },
}


def load_runner_module():
    import config as _orthrus_cfg
    _orthrus_cfg.ROOT_GROUND_TRUTH_DIR = "/home/yby/mstc/code/orthrus/Ground_Truth/darpa/"
    spec = importlib.util.spec_from_file_location("mstc_phase2_runner_ro", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_plan_a_kwargs() -> dict[str, Any]:
    spec = json.loads(PLAN_A_SPEC_PATH.read_text(encoding="utf-8"))
    h = spec["shared_co_anomaly_head_plan_a"]
    return {
        "use_asym_attr": bool(h["use_asym_attr"]),
        "use_co_subgraph": bool(h["use_co_subgraph"]),
        "decay_positive_only": bool(h["decay_positive_only"]),
        "edge_familiarity_damping": bool(h["edge_familiarity_damping"]),
        "use_template_dedup": bool(h["use_template_dedup"]),
        "energy_mode": str(h["energy_mode"]),
        "energy_top_m": int(h["energy_top_m"]),
        "energy_eta": float(h["energy_eta"]),
        "energy_c_max": int(h["energy_c_max"]),
        "enable_causal_bridge": bool(h["enable_causal_bridge"]),
        "bridge_max_deg": int(h["bridge_max_deg"]),
        "bridge_subject_or_unseen_only": bool(h["bridge_subject_or_unseen_only"]),
        "window_seconds": float(h["window_seconds"]),
        "max_component_span_sec": float(h["max_component_span_sec"]),
        "time_unit": str(h["time_unit"]),
        "beta": float(h["beta"]),
        "threshold_mode": str(h["threshold_mode"]),
        "val_events_per_hour": float(h["val_events_per_hour"]),
        "q_ev": float(h["q_ev"]),
        "hub_train_count_threshold": int(h["hub_train_count_threshold"]),
        "hub_degree_threshold": int(h["hub_degree_threshold"]),
        "min_unique_edges": int(h["min_unique_edges"]),
        "min_active_nodes": int(h["min_active_nodes"]),
        "topk": int(h["topk"]),
        "kmeans_top_K": int(h["kmeans_top_K"]),
        "kmeans_energy_transform": str(h["kmeans_energy_transform"]),
        "subgraph_gating_mode": str(h["subgraph_gating_mode"]),
        "peak_anchor_alpha": 1.00,
        "random_state": int(h["random_state"]),
    }


def load_eval_context(dataset: str) -> dict[str, Any]:
    import pickle
    from collections import defaultdict

    cache_dir = P21_ROOT / "features_cache" / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    meta_dir = META_DIRS[dataset]

    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with (meta_dir / "node_id_to_uuid.pkl").open("rb") as fh:
        nid2uuid = pickle.load(fh)
    with (meta_dir / "ground_truth_nodes.pkl").open("rb") as fh:
        gt_raw = pickle.load(fh)
    with (meta_dir / "attack_to_nodes.pkl").open("rb") as fh:
        atk_raw = pickle.load(fh)
    gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}
    gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)

    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)
    base_det = CoAnomalyDetector()
    base_det.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    train_tpl_counts = dict(base_det.train_template_counts_)
    train_ev_cnt = int(base_det.train_events_count_)
    del tr_src, tr_dst, tr_uniq, tr_tpls

    with np.load(cache_dir / "compact_val.npz") as vc:
        val_src, val_dst, val_t = vc["src"].astype(np.int64), vc["dst"].astype(np.int64), vc["t"].astype(np.int64)
    mid = int(val_src.size // 2)
    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src, val_dst)
    val_tpls = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)
    v1_uniq, v1_deg = compute_unique_neighbor_degrees(val_src[:mid], val_dst[:mid])
    v2_uniq, v2_deg = compute_unique_neighbor_degrees(val_src[mid:], val_dst[mid:])

    with np.load(cache_dir / "compact_test.npz") as tc:
        test_src, test_dst, test_t = tc["src"].astype(np.int64), tc["dst"].astype(np.int64), tc["t"].astype(np.int64)
    test_uniq, test_deg = compute_unique_neighbor_degrees(test_src, test_dst)
    test_tpls = build_node_templates_for_ids(test_uniq, node_types, nodeid2msg)
    test_y_true = np.isin(test_uniq, gt_arr).astype(np.int8)

    test_uuids = np.array([str(nid2uuid[int(nid)]) for nid in test_uniq], dtype=object)
    uuid_order = np.argsort(test_uuids.astype(str))
    uuid_rank = np.empty(test_uniq.size, dtype=np.int64)
    uuid_rank[uuid_order] = np.arange(test_uniq.size, dtype=np.int64)

    test_node_set = set(test_uniq.tolist())
    node2attacks: dict[int, set[int]] = defaultdict(set)
    for aid, aname in enumerate(sorted(atk_raw.keys())):
        anodes = atk_raw[aname]
        if isinstance(anodes, dict):
            anodes = anodes.get("nids", anodes.keys())
        for n in anodes:
            ni = int(n)
            if ni in gt_nodes and ni in test_node_set:
                node2attacks[ni].add(aid)

    return {
        "dataset": dataset, "node_types": node_types, "gt_nodes": gt_nodes, "node2attacks": dict(node2attacks),
        "train_template_counts": train_tpl_counts, "train_events_count": train_ev_cnt,
        "val_src": val_src, "val_dst": val_dst, "val_t": val_t, "val_uniq": val_uniq, "val_deg": val_deg, "val_tpls": val_tpls,
        "v1_src": val_src[:mid], "v1_dst": val_dst[:mid], "v1_t": val_t[:mid], "v1_uniq": v1_uniq, "v1_deg": v1_deg,
        "v2_src": val_src[mid:], "v2_dst": val_dst[mid:], "v2_t": val_t[mid:], "v2_uniq": v2_uniq, "v2_deg": v2_deg,
        "val_mid": mid,
        "test_src": test_src, "test_dst": test_dst, "test_t": test_t,
        "test_uniq": test_uniq, "test_deg": test_deg, "test_tpls": test_tpls,
        "test_y_true": test_y_true, "uuid_rank": uuid_rank,
    }


def avg_state_dicts(ckpt_paths: list[Path]) -> dict[str, torch.Tensor]:
    sds = [torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"] for p in ckpt_paths]
    out: dict[str, torch.Tensor] = {}
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = v0.to(torch.float64).clone()
            for sd in sds[1:]:
                acc += sd[k].to(torch.float64)
            acc /= float(len(sds))
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def eval_scores_metrics(
    ds: dict[str, Any],
    val_lt: np.ndarray,
    test_lt: np.ndarray,
    det_kwargs: dict[str, Any],
) -> dict[str, Any]:
    mid = ds["val_mid"]

    def _make():
        d = CoAnomalyDetector(**det_kwargs)
        d.train_template_counts_ = ds["train_template_counts"]
        d.train_events_count_ = ds["train_events_count"]
        d.train_fitted_ = True
        return d

    det50 = _make()
    det50.fit_val(
        ds["v1_src"], ds["v1_dst"], ds["v1_t"], val_lt[:mid],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
    )
    out_v2 = det50.detect(
        ds["v2_src"], ds["v2_dst"], ds["v2_t"], val_lt[mid:],
        ds["node_types"], ds["val_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
    )
    v1_g, _ = det50.compute_node_gamma_and_train_counts(ds["v1_uniq"], ds["node_types"], ds["val_tpls"])
    v1_gs, v1_gd = det50._map_per_node_to_endpoints(ds["v1_src"], ds["v1_dst"], ds["v1_uniq"], v1_g)
    v1_na = np.sort(aggregate_attributed_node_scores(ds["v1_src"], ds["v1_dst"], val_lt[:mid], v1_gs, v1_gd, topk=5, decay_positive_only=True)["node_max"])[::-1]

    det = _make()
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], val_lt,
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
    )
    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], test_lt,
        ds["node_types"], ds["test_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
    )
    vg, _ = det.compute_node_gamma_and_train_counts(ds["val_uniq"], ds["node_types"], ds["val_tpls"])
    vgs, vgd = det._map_per_node_to_endpoints(ds["val_src"], ds["val_dst"], ds["val_uniq"], vg)
    val_na = np.sort(aggregate_attributed_node_scores(ds["val_src"], ds["val_dst"], val_lt, vgs, vgd, topk=5, decay_positive_only=True)["node_max"])[::-1]

    asym = out_test["node_asym_max"]
    cont = out_test["node_scores"]
    y_true = ds["test_y_true"]
    order = np.lexsort((ds["uuid_rank"], -asym))
    inv_rk = np.empty(asym.size, dtype=np.int64)
    inv_rk[order] = np.arange(1, asym.size + 1)
    atk_idx = np.flatnonzero(y_true == 1)
    atk_rk = np.sort(inv_rk[atk_idx])
    cm_asym = compute_classification_metrics(y_true, np.zeros_like(y_true), asym)

    sgs = out_test["subgraphs"]
    gt_sgs = []
    ben_sgs = []
    for sg in sgs:
        n_gt = sum(1 for w in sg["active_nodes"] if w in ds["gt_nodes"])
        rec = {"peak": float(sg["max_active_node_score"]), "energy": float(sg["energy"]), "n_gt": n_gt, "n_fp": len(sg["active_nodes"]) - n_gt}
        (gt_sgs if n_gt > 0 else ben_sgs).append(rec)
    all_sgs_sorted = sorted(gt_sgs + ben_sgs, key=lambda x: (-x["peak"], -x["energy"]))
    best_gt_peak = max((g["peak"] for g in gt_sgs), default=float("nan"))
    best_ben_peak = max((b["peak"] for b in ben_sgs), default=float("nan"))
    best_gt_rank = next((i + 1 for i, r in enumerate(all_sgs_sorted) if r["n_gt"] > 0), -1)

    def _gate(tau_v1: float, tau_f: float) -> dict[str, Any]:
        node_ids = out_test["node_ids"]
        dense = np.full(int(node_ids[-1]) + 1, -1, dtype=np.int64)
        dense[node_ids] = np.arange(node_ids.size, dtype=np.int64)
        yh = np.zeros(node_ids.size, dtype=np.int8)
        n_sg = 0
        for sg in sgs:
            if float(sg["max_active_node_score"]) > tau_f:
                n_sg += 1
                yh[dense[np.asarray(sg["active_nodes"], dtype=np.int64)]] = 1
        v2_ids = out_v2["node_ids"]
        v50_fp = 0
        if v2_ids.size > 0:
            v2_dense = np.full(int(v2_ids[-1]) + 1, -1, dtype=np.int64)
            v2_dense[v2_ids] = np.arange(v2_ids.size, dtype=np.int64)
            yv2 = np.zeros(v2_ids.size, dtype=np.int8)
            for sg in out_v2["subgraphs"]:
                if float(sg["max_active_node_score"]) > tau_v1:
                    yv2[v2_dense[np.asarray(sg["active_nodes"], dtype=np.int64)]] = 1
            v50_fp = int(np.sum(yv2))
        cm = compute_classification_metrics(y_true, yh, cont)
        return {
            "tp": int(cm["tp"]), "fp": int(cm["fp"]),
            "prec": float(cm["precision"]) if np.isfinite(cm["precision"]) else 0.0,
            "f1": float(cm["f1"]) if np.isfinite(cm["f1"]) else 0.0,
            "mcc": float(cm["mcc"]) if np.isfinite(cm["mcc"]) else 0.0,
            "v50_fp": v50_fp, "alert_sg": n_sg,
        }

    return {
        "val_lt_mean": float(np.mean(val_lt)),
        "val_max": float(val_na[0]),
        "val_top2": float(val_na[1]),
        "val_top3": float(val_na[2]),
        "val_max_over_top2": float(val_na[0] / val_na[1]),
        "tau_ev": float(val_sum["tau_ev"]),
        "asym_auroc": float(cm_asym["auroc"]),
        "asym_auprc": float(cm_asym["auprc"]),
        "test_attack_max": float(np.max(asym[atk_idx])),
        "asym_top1_rank": int(atk_rk[0]),
        "asym_median_rank": float(np.median(atk_rk)),
        "n_qualifying_sg": len(sgs),
        "n_gt_sg": len(gt_sgs),
        "best_gt_sg_peak": best_gt_peak,
        "best_gt_sg_peak_rank": best_gt_rank,
        "best_benign_sg_peak": best_ben_peak,
        "gate_plan_a_1.00": _gate(float(v1_na[0]), float(val_na[0])),
        "gate_top2_1.00": _gate(float(v1_na[1]), float(val_na[1])),
        "gate_mean13_1.05": _gate(float(1.05 * np.mean(v1_na[:3])), float(1.05 * np.mean(val_na[:3]))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    ap.add_argument("--seeds", type=str, required=True, help="Comma-separated seeds, e.g. 0,1,2")
    ap.add_argument("--epochs", type=str, default="3,6,8,10,11,12", help="Comma-separated epochs to inspect")
    ap.add_argument("--swa", type=str, default="9-12,7-12", help="Comma-separated inclusive epoch ranges for offline SWA")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    runner = load_runner_module()
    det_kwargs = load_plan_a_kwargs()
    ds = load_eval_context(args.dataset)
    cache_dir = P21_ROOT / "features_cache" / args.dataset
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    epoch_list = [int(x) for x in args.epochs.split(",") if x.strip()]
    swa_ranges = []
    for item in args.swa.split(","):
        item = item.strip()
        if item:
            a, b = item.split("-")
            swa_ranges.append((int(a), int(b)))

    results: dict[str, Any] = {"dataset": args.dataset, "gpu": args.gpu, "seeds": {}}

    for seed in seeds:
        run_dir = MSTC_3SEED_DIRS[args.dataset][seed]
        manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
        best_ep = int(manifest["best_epoch"])
        cfg = runner.load_phase2_cfg(args.dataset, AUDIT_DIR / "_tmp_cfg_unused", overlay_path=OVERLAY_PATH)
        clusterer = SemanticPrototypeClusterer.from_dict(
            json.loads((run_dir / "clusterer.json").read_text(encoding="utf-8"))
        )
        clusters = clusterer.assign(node_features, node_types)
        triplet_weights = np.load(run_dir / "triplet_weights.npy")

        history = Phase2FastHistory(cache_dir, clusters, device)
        model = runner.build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)

        seed_out: dict[str, Any] = {"best_epoch": best_ep, "entries": []}

        # Build list of (label, state_dict_or_cached)
        targets: list[tuple[str, list[Path]]] = []
        for ep in epoch_list:
            p = run_dir / "checkpoints" / f"epoch_{ep:03d}.pt"
            if p.exists():
                targets.append((f"ep{ep:02d}", [p]))
        for a, b in swa_ranges:
            ps = [run_dir / "checkpoints" / f"epoch_{ep:03d}.pt" for ep in range(a, b + 1)]
            if all(p.exists() for p in ps):
                targets.append((f"swa_{a:02d}_{b:02d}", ps))

        for label, ckpt_paths in targets:
            t0 = perf_counter()
            if len(ckpt_paths) == 1:
                ck = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
                sd = ck["model_state_dict"]
            else:
                sd = avg_state_dicts(ckpt_paths)

            model.load_state_dict(sd)
            model.eval()
            model.reset_state()

            with torch.no_grad():
                runner._replay_commit_only(model, history, ("train",), batch_size=8192)
                val_raw = runner._run_split_inference(model, history, "val", batch_size=args.batch_size, allow_test=False)
                test_raw = runner._run_split_inference(model, history, "test", batch_size=args.batch_size, allow_test=True)
            torch.cuda.synchronize(device)

            val_lt = val_raw["loss_type"].astype(np.float64)
            test_lt = test_raw["loss_type"].astype(np.float64)

            # Bit-exact check when label matches best_epoch
            max_diff_saved = None
            if label == f"ep{best_ep:02d}":
                with np.load(run_dir / "test_eval" / "test_event_scores.npz") as ref_t:
                    max_diff_saved = float(np.max(np.abs(test_lt - ref_t["loss_type"].astype(np.float64))))

            metrics = eval_scores_metrics(ds, val_lt, test_lt, det_kwargs)
            elapsed = round(perf_counter() - t0, 2)
            entry = {
                "label": label,
                "is_best_epoch": (label == f"ep{best_ep:02d}"),
                "elapsed_sec": elapsed,
                "max_abs_diff_vs_saved_best": max_diff_saved,
                **metrics,
            }
            seed_out["entries"].append(entry)
            pa = entry["gate_plan_a_1.00"]
            t2 = entry["gate_top2_1.00"]
            m13 = entry["gate_mean13_1.05"]
            print(
                f"[{args.dataset} S{seed} {label:<10s}] ({elapsed:5.1f}s) "
                f"val_lt={entry['val_lt_mean']:.5f} val_max={entry['val_max']:.2f} top2={entry['val_top2']:.2f} (r={entry['val_max_over_top2']:.2f}) | "
                f"atk_max={entry['test_attack_max']:.2f} r1={entry['asym_top1_rank']:4d} sg_rk={entry['best_gt_sg_peak_rank']:2d}/{entry['n_qualifying_sg']:2d} ben={entry['best_benign_sg_peak']:.2f} | "
                f"PlanA={pa['tp']}/{pa['fp']}(MCC={pa['mcc']:.4f}) top2={t2['tp']}/{t2['fp']}(MCC={t2['mcc']:.4f}) m13={m13['tp']}/{m13['fp']}(MCC={m13['mcc']:.4f})"
                + (f" diff={max_diff_saved:.2e}" if max_diff_saved is not None else ""),
                flush=True,
            )
            # Incremental save so progress is never lost
            results["seeds"][str(seed)] = seed_out
            Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        del history, model
        torch.cuda.empty_cache()
        gc.collect()

    print(f"[DONE] Saved checkpoint trajectory audit to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
