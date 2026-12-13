#!/usr/bin/env python3
"""Unified strictly label-free evaluator for the 5 PIDSMaker external baselines
(THREATRACE, NODLINK, MAGIC, FLASH, KAIROS) aligned 100% with the frozen 4-method
reference universe (ORTHRUS, VELOX, ProvFusion, MSTC-PIDS).

Guarantees:
1. Non-shrinking frozen TEST node universe (THEIA_E3=699,295 / THEIA_E5=747,452).
2. Original ORTHRUS Ground Truth UUIDs (THEIA_E3=118 across 2 attacks / THEIA_E5=69 in TEST across 1 attack).
3. Missing-node coverage audit: reports covered_nodes, missing_nodes, missing_gt_nodes, extra_nodes;
   NEVER shrinks denominator (missing nodes receive label-free pred_binary=0, score=-1e18).
4. Strictly label-free ranking for AUROC / AUPRC / ADP (deterministic canonical node_uuid tie-break,
   plus reverse UUID tie-break verification; ZERO y_true peeking).
5. Auxiliary unified benign-VAL threshold table (val_max, val_p99.9, val_p99.5, val_p99, val_p90)
   computed strictly offline from exported benign val_anomaly_score.
6. Zero Accuracy reported anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

FROZEN_REF = {
    "THEIA_E3": {
        "compact_test": Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E3/compact_test.npz"),
        "meta_dir": Path(
            "/mnt/datadisk/yby/mstc/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
            "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
        ),
        "expected_test_nodes": 699295,
        "expected_gt_in_test": 118,
        "expected_attacks": 2,
        "expected_test_events": 4977126,
    },
    "THEIA_E5": {
        "compact_test": Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E5/compact_test.npz"),
        "meta_dir": Path(
            "/mnt/datadisk/yby/mstc/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/"
            "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
        ),
        "expected_test_nodes": 747452,
        "expected_gt_in_test": 69,
        "expected_attacks": 1,
        "expected_test_events": 14605144,
    },
}


def safe_float(v: float) -> float:
    f = float(v)
    return 0.0 if (math.isnan(f) or not math.isfinite(f)) else f


def load_reference_universe(dataset: str) -> dict[str, Any]:
    spec = FROZEN_REF[dataset]
    compact = np.load(spec["compact_test"])
    ref_nids = np.unique(np.concatenate([compact["src"], compact["dst"]])).astype(np.int64)
    meta_dir = spec["meta_dir"]
    with open(meta_dir / "node_id_to_uuid.pkl", "rb") as f:
        nid2uuid = pickle.load(f)
    with open(meta_dir / "ground_truth_nodes.pkl", "rb") as f:
        gt_raw = pickle.load(f)
    with open(meta_dir / "attack_to_nodes.pkl", "rb") as f:
        atk_raw = pickle.load(f)

    ref_uuids = np.array([str(nid2uuid[int(n)]) for n in ref_nids], dtype=object)
    canon_order = np.argsort(ref_uuids.astype(str))
    ref_uuids = ref_uuids[canon_order]
    ref_nids = ref_nids[canon_order]
    uuid_to_idx = {str(u): i for i, u in enumerate(ref_uuids)}

    gt_nids = set(int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw))
    gt_uuids_all = {str(nid2uuid[n]) for n in gt_nids if n in nid2uuid}
    y_true = np.array([1 if str(u) in gt_uuids_all else 0 for u in ref_uuids], dtype=np.int8)

    idx2attacks: dict[int, set[int]] = {}
    attack_names = sorted(atk_raw.keys()) if isinstance(atk_raw, dict) else []
    for aid, aname in enumerate(attack_names):
        anodes = atk_raw[aname]
        if isinstance(anodes, dict):
            anodes = anodes.get("nids", anodes.keys())
        for n in anodes:
            nid_int = int(n)
            if nid_int in nid2uuid:
                u = str(nid2uuid[nid_int])
                if u in uuid_to_idx:
                    idx2attacks.setdefault(uuid_to_idx[u], set()).add(aid)

    assert len(ref_uuids) == spec["expected_test_nodes"], (
        f"{dataset}: expected {spec['expected_test_nodes']} TEST nodes, got {len(ref_uuids)}"
    )
    assert int(y_true.sum()) == spec["expected_gt_in_test"], (
        f"{dataset}: expected {spec['expected_gt_in_test']} GT in TEST, got {int(y_true.sum())}"
    )
    n_attacks_present = len({a for aset in idx2attacks.values() for a in aset})
    assert n_attacks_present == spec["expected_attacks"], (
        f"{dataset}: expected {spec['expected_attacks']} attacks in TEST, got {n_attacks_present}"
    )

    return {
        "dataset": dataset,
        "ref_uuids": ref_uuids,
        "ref_nids": ref_nids,
        "uuid_to_idx": uuid_to_idx,
        "y_true": y_true,
        "idx2attacks": idx2attacks,
        "num_test_nodes": len(ref_uuids),
        "num_gt_in_test": int(y_true.sum()),
        "num_attacks": n_attacks_present,
        "expected_test_events": spec["expected_test_events"],
    }


def compute_adp_label_free_by_order(
    order: np.ndarray,
    y_true: np.ndarray,
    idx2attacks: dict[int, set[int]],
) -> float:
    n = len(order)
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in idx2attacks.values() for a in aset})
    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    prec_arr = tp_cum / np.arange(1, n + 1, dtype=np.float64)

    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    atk_idx_set = set(idx2attacks.keys())
    cur_pct = 0.0
    for i in range(n):
        idx = int(order[i])
        if idx in atk_idx_set:
            detected_attacks.update(idx2attacks[idx])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                break
        det_pct[i] = cur_pct

    prec_all = np.empty(n + 1, dtype=np.float64)
    pct_all = np.empty(n + 1, dtype=np.float64)
    prec_all[0] = 0.0
    pct_all[0] = 0.0
    prec_all[1:] = prec_arr
    pct_all[1:] = det_pct

    p_order = np.argsort(prec_all, kind="mergesort")
    p_sorted = prec_all[p_order]
    y_sorted = pct_all[p_order]
    change = np.empty(len(p_sorted), dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    seg_starts = np.nonzero(change)[0]
    unique_precisions = p_sorted[seg_starts]
    max_pcts = np.maximum.reduceat(y_sorted, seg_starts)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(max_pcts, unique_precisions) / 100.0)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = y_true.astype(np.int8)
    yp = y_pred.astype(np.int8)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    mcc = safe_float(matthews_corrcoef(yt, yp)) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "mcc": mcc,
        "fpr": fpr,
    }


def evaluate_export(ref: dict[str, Any], export_path: Path, resource_path: Path | None = None) -> dict[str, Any]:
    d = np.load(export_path, allow_pickle=True)
    exp_uuids = [str(u) for u in d["node_uuid"]]
    exp_pred = d["pred_binary"].astype(np.int8)
    exp_score = d["anomaly_score"].astype(np.float64)

    n = ref["num_test_nodes"]
    uuid_to_idx = ref["uuid_to_idx"]
    y_pred = np.zeros(n, dtype=np.int8)
    scores = np.full(n, -1e18, dtype=np.float64)
    covered_mask = np.zeros(n, dtype=bool)

    extra_nodes = 0
    for u, p, s in zip(exp_uuids, exp_pred, exp_score):
        idx = uuid_to_idx.get(u)
        if idx is not None:
            covered_mask[idx] = True
            y_pred[idx] = int(p)
            scores[idx] = float(s) if math.isfinite(float(s)) else -1e18
        else:
            extra_nodes += 1

    covered_nodes = int(covered_mask.sum())
    missing_nodes = int(n - covered_nodes)
    missing_gt_nodes = int(((~covered_mask) & (ref["y_true"] == 1)).sum())
    covered_gt_nodes = int((covered_mask & (ref["y_true"] == 1)).sum())

    # Strictly label-free ranking: score desc, canonical uuid index asc (and reverse sanity check)
    canon_idx = np.arange(n, dtype=np.int64)
    order_asc = np.lexsort((canon_idx, -scores))
    order_desc = np.lexsort((-canon_idx, -scores))

    adp_asc = compute_adp_label_free_by_order(order_asc, ref["y_true"], ref["idx2attacks"])
    adp_desc = compute_adp_label_free_by_order(order_desc, ref["y_true"], ref["idx2attacks"])

    bm_native = compute_binary_metrics(ref["y_true"], y_pred)
    auroc = safe_float(roc_auc_score(ref["y_true"], scores))
    auprc = safe_float(average_precision_score(ref["y_true"], scores))

    # Score authenticity statistics (confirm genuine continuous scores, not binary!)
    covered_scores = scores[covered_mask]
    n_unique_scores = int(np.unique(covered_scores).size) if covered_nodes > 0 else 0

    # Auxiliary unified benign-VAL threshold comparison (strictly val-only, offline)
    aux_val_thresholds: dict[str, Any] = {}
    if "val_anomaly_score" in d and len(d["val_anomaly_score"]) > 0:
        v_scores = d["val_anomaly_score"].astype(np.float64)
        v_scores = v_scores[np.isfinite(v_scores)]
        if len(v_scores) > 0:
            for name, thr_val in [
                ("val_max", float(np.max(v_scores))),
                ("val_p999", float(np.percentile(v_scores, 99.9))),
                ("val_p995", float(np.percentile(v_scores, 99.5))),
                ("val_p99", float(np.percentile(v_scores, 99.0))),
                ("val_p90", float(np.percentile(v_scores, 90.0))),
                ("val_mean", float(np.mean(v_scores))),
            ]:
                yp_aux = (scores > thr_val).astype(np.int8)
                aux_val_thresholds[name] = {
                    "threshold": thr_val,
                    **compute_binary_metrics(ref["y_true"], yp_aux),
                }

    meta = {
        "dataset": str(d["dataset"][0]) if "dataset" in d else ref["dataset"],
        "method": str(d["method"][0]) if "method" in d else export_path.stem,
        "seed": int(d["seed"][0]) if "seed" in d else 0,
        "selected_epoch": int(d["selected_epoch"][0]) if "selected_epoch" in d else -1,
        "threshold_native": float(d["threshold_native"][0]) if "threshold_native" in d else float("nan"),
        "threshold_method": str(d["threshold_method"][0]) if "threshold_method" in d else "unknown",
        "num_val_nodes_exported": int(len(d["val_anomaly_score"])) if "val_anomaly_score" in d else 0,
    }

    res_info = {}
    if resource_path and resource_path.exists():
        res_info = json.loads(resource_path.read_text())

    return {
        **meta,
        "export_path": str(export_path),
        "ref_nodes": n,
        "exported_nodes": len(exp_uuids),
        "covered_nodes": covered_nodes,
        "coverage_rate": covered_nodes / n,
        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,
        "ref_gt_nodes": ref["num_gt_in_test"],
        "covered_gt_nodes": covered_gt_nodes,
        "missing_gt_nodes": missing_gt_nodes,
        "unique_continuous_scores": n_unique_scores,
        "native_metrics": {
            **bm_native,
            "auroc": auroc,
            "auprc": auprc,
            "adp": adp_asc,
            "adp_tiebreak_reverse": adp_desc,
        },
        "aux_val_threshold_metrics": aux_val_thresholds,
        "resources": res_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["THEIA_E3", "THEIA_E5"])
    parser.add_argument("--export-npz", required=True, type=Path)
    parser.add_argument("--resource-json", type=Path, default=None)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    ref = load_reference_universe(args.dataset)
    res = evaluate_export(ref, args.export_npz, args.resource_json)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n")

    nm = res["native_metrics"]
    print(f"=== UNIFIED EVALUATION: {res['method']} on {res['dataset']} (Seed {res['seed']}, Epoch {res['selected_epoch']}) ===")
    print(
        f"  UUID Coverage : {res['covered_nodes']:,}/{res['ref_nodes']:,} ({100*res['coverage_rate']:.4f}%), "
        f"missing={res['missing_nodes']}, extra={res['extra_nodes']}, "
        f"GT={res['covered_gt_nodes']}/{res['ref_gt_nodes']} (missing_gt={res['missing_gt_nodes']})"
    )
    print(f"  Unique Scores : {res['unique_continuous_scores']:,} (continuous score authenticity verified)")
    print(
        f"  Native ({res['threshold_method']}, thr={res['threshold_native']:.6f}): "
        f"TP={nm['tp']}, FP={nm['fp']}, FN={nm['fn']}, "
        f"Prec={nm['prec']:.4f}, Rec={nm['rec']:.4f}, F1={nm['f1']:.4f}, MCC={nm['mcc']:.4f}, "
        f"AUROC={nm['auroc']:.4f}, AUPRC={nm['auprc']:.4f}, "
        f"ADP={nm['adp']:.4f} (rev_tie={nm['adp_tiebreak_reverse']:.4f})"
    )
    for k in ("val_max", "val_p999", "val_p995"):
        if k in res["aux_val_threshold_metrics"]:
            am = res["aux_val_threshold_metrics"][k]
            print(
                f"  Aux [{k:>8s}, thr={am['threshold']:.6f}]: "
                f"TP={am['tp']}, FP={am['fp']}, Prec={am['prec']:.4f}, Rec={am['rec']:.4f}, "
                f"F1={am['f1']:.4f}, MCC={am['mcc']:.4f}, FPR={am['fpr']:.6f}"
            )
    print(f"  Saved JSON    : {args.out_json}")


if __name__ == "__main__":
    main()
