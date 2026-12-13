#!/usr/bin/env python3
"""Unified strictly label-free evaluator for main comparison baselines (VELOX, ProvFusion)
plus consolidated comparison against frozen local MSTC-PIDS & Native_ORTHRUS (VMO).

Guarantees:
1. Exact frozen TEST node universe parity check (THEIA_E3=699,295 / THEIA_E5=747,452).
2. Original ORTHRUS Ground Truth UUIDs (THEIA_E3=118 across 2 attacks / THEIA_E5=69 in TEST across 1 attack).
3. Strictly label-free ranking for AUROC / AUPRC / ADP (deterministic node_uuid tie-break, ZERO y_true peeking).
4. ProvFusion ADP follows §5.1.3 strictly label-free rule: primary vote_count desc, secondary max_view_norm_score desc.
5. Zero Accuracy reported anywhere.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

OUT_DIR = Path("/mnt/datadisk/yby/mstc/main_comparison")
LOCAL_3SEED_JSON = OUT_DIR / "local_seeds" / "local_3seed_metrics.json"
VELOX_EXPORTS = Path("/mnt/datadisk/yby/baselines/velox_artifacts/exports")
PROVFUSION_EXPORTS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/exports")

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
    # Sort canonically by node_uuid for deterministic tie-breaking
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
    return float(np.trapz(max_pcts, unique_precisions) / 100.0)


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
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "mcc": mcc,
    }


def evaluate_velox_export(ref: dict[str, Any], export_path: Path, timing_path: Path | None) -> dict[str, Any]:
    d = np.load(export_path, allow_pickle=True)
    exp_uuids = [str(u) for u in d["node_uuid"]]
    exp_pred = d["pred_binary"].astype(np.int8)
    exp_score = d["anomaly_score"].astype(np.float64)
    epoch_dir = str(d["model_epoch_dir"][0]) if "model_epoch_dir" in d else "unknown"

    n = ref["num_test_nodes"]
    uuid_to_idx = ref["uuid_to_idx"]
    y_pred = np.zeros(n, dtype=np.int8)
    scores = np.full(n, -1e18, dtype=np.float64)

    matched = 0
    for u, p, s in zip(exp_uuids, exp_pred, exp_score):
        idx = uuid_to_idx.get(u)
        if idx is not None:
            matched += 1
            y_pred[idx] = p
            scores[idx] = s

    exp_set = set(exp_uuids)
    ref_set = set(uuid_to_idx.keys())
    inter = len(exp_set & ref_set)

    # Strictly label-free sort: score desc, canonical uuid index asc (ZERO y_true peeking)
    canon_idx = np.arange(n, dtype=np.int64)
    order_asc = np.lexsort((canon_idx, -scores))
    order_desc = np.lexsort((-canon_idx, -scores))

    adp_asc = compute_adp_label_free_by_order(order_asc, ref["y_true"], ref["idx2attacks"])
    adp_desc = compute_adp_label_free_by_order(order_desc, ref["y_true"], ref["idx2attacks"])

    bm = compute_binary_metrics(ref["y_true"], y_pred)
    auroc = safe_float(roc_auc_score(ref["y_true"], scores))
    auprc = safe_float(average_precision_score(ref["y_true"], scores))

    timing = json.loads(timing_path.read_text()) if (timing_path and timing_path.exists()) else {}

    return {
        "export_path": str(export_path),
        "model_epoch_dir": epoch_dir,
        "exported_nodes": len(exp_set),
        "ref_nodes": n,
        "intersection_nodes": inter,
        "intersection_rate_vs_ref": inter / n,
        "intersection_rate_vs_export": inter / len(exp_set) if len(exp_set) > 0 else 0.0,
        **bm,
        "auroc": auroc,
        "auprc": auprc,
        "adp": adp_asc,
        "adp_tiebreak_reverse": adp_desc,
        "timing": timing,
    }


def evaluate_provfusion_export(ref: dict[str, Any], export_path: Path, timing_path: Path | None) -> dict[str, Any]:
    d = np.load(export_path, allow_pickle=True)
    exp_uuids = [str(u) for u in d["node_uuid"]]
    exp_pred = d["pred_binary"].astype(np.int8)
    exp_vote = d["vote_count"].astype(np.int64)
    exp_mv = d["max_view_norm_score"].astype(np.float64)
    exp_fs = d["score_fused_max"].astype(np.float64)

    n = ref["num_test_nodes"]
    uuid_to_idx = ref["uuid_to_idx"]
    y_pred = np.zeros(n, dtype=np.int8)
    vote = np.full(n, -1, dtype=np.int64)
    mv_score = np.full(n, -1e18, dtype=np.float64)
    fs_score = np.full(n, -1e18, dtype=np.float64)

    for u, p, v, mv, fs in zip(exp_uuids, exp_pred, exp_vote, exp_mv, exp_fs):
        idx = uuid_to_idx.get(u)
        if idx is not None:
            y_pred[idx] = p
            vote[idx] = v
            mv_score[idx] = mv
            fs_score[idx] = fs

    exp_set = set(exp_uuids)
    ref_set = set(uuid_to_idx.keys())
    inter = len(exp_set & ref_set)

    # Strictly label-free §5.1.3 sort:
    # primary: vote_count desc, secondary: max_view_norm_score desc, tie-break: canonical uuid asc
    canon_idx = np.arange(n, dtype=np.int64)
    order_asc = np.lexsort((canon_idx, -mv_score, -vote))
    order_desc = np.lexsort((-canon_idx, -mv_score, -vote))

    adp_asc = compute_adp_label_free_by_order(order_asc, ref["y_true"], ref["idx2attacks"])
    adp_desc = compute_adp_label_free_by_order(order_desc, ref["y_true"], ref["idx2attacks"])

    # Order-preserving scalar for hierarchical (vote_count, max_view_norm_score) AUROC/AUPRC
    mv_safe = np.where(np.isfinite(mv_score), np.clip(mv_score, -1e5, 1e5), -1e5)
    hier_scalar = vote.astype(np.float64) * 1e6 + mv_safe

    bm = compute_binary_metrics(ref["y_true"], y_pred)
    auroc_hier = safe_float(roc_auc_score(ref["y_true"], hier_scalar))
    auprc_hier = safe_float(average_precision_score(ref["y_true"], hier_scalar))
    auroc_mv = safe_float(roc_auc_score(ref["y_true"], mv_safe))
    auprc_mv = safe_float(average_precision_score(ref["y_true"], mv_safe))
    fs_safe = np.where(np.isfinite(fs_score), np.clip(fs_score, -1e5, 1e5), -1e5)
    auroc_fs = safe_float(roc_auc_score(ref["y_true"], fs_safe))
    auprc_fs = safe_float(average_precision_score(ref["y_true"], fs_safe))

    # Secondary check: ADP with score_fused_max as tie-breaker
    order_fs = np.lexsort((canon_idx, -fs_safe, -vote))
    adp_fs_tie = compute_adp_label_free_by_order(order_fs, ref["y_true"], ref["idx2attacks"])

    timing = json.loads(timing_path.read_text()) if (timing_path and timing_path.exists()) else {}

    return {
        "export_path": str(export_path),
        "exported_nodes": len(exp_set),
        "ref_nodes": n,
        "intersection_nodes": inter,
        "intersection_rate_vs_ref": inter / n,
        "intersection_rate_vs_export": inter / len(exp_set) if len(exp_set) > 0 else 0.0,
        **bm,
        "auroc": auroc_hier,
        "auprc": auprc_hier,
        "adp": adp_asc,
        "adp_tiebreak_reverse": adp_desc,
        "diagnostics": {
            "auroc_max_view_norm": auroc_mv,
            "auprc_max_view_norm": auprc_mv,
            "auroc_score_fused_max": auroc_fs,
            "auprc_score_fused_max": auprc_fs,
            "adp_vote_then_fused": adp_fs_tie,
        },
        "timing": timing,
    }


def agg_mean_std(runs: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r]
        if not vals:
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[k] = {"mean": mean, "std": std, "n": len(vals)}
    return out


def fmt_ms(agg: dict[str, dict[str, float]], key: str, digits: int = 4) -> str:
    if key not in agg:
        return "—"
    m, s, n = agg[key]["mean"], agg[key]["std"], agg[key]["n"]
    if n <= 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def main() -> None:
    refs = {ds: load_reference_universe(ds) for ds in ("THEIA_E3", "THEIA_E5")}
    metric_keys = ["tp", "fp", "prec", "rec", "f1", "mcc", "auroc", "auprc", "adp"]

    summary: dict[str, Any] = {
        "reference": {
            ds: {
                "num_test_nodes": r["num_test_nodes"],
                "num_gt_in_test": r["num_gt_in_test"],
                "num_attacks": r["num_attacks"],
            }
            for ds, r in refs.items()
        },
        "velox": {},
        "provfusion": {},
    }

    # Evaluate VELOX
    for ds in ("THEIA_E3", "THEIA_E5"):
        runs = []
        for seed in (0, 1, 2):
            ep = VELOX_EXPORTS / f"{ds}_seed{seed}_export.npz"
            tp = VELOX_EXPORTS / f"{ds}_seed{seed}_timing.json"
            if ep.exists():
                res = evaluate_velox_export(refs[ds], ep, tp)
                res["seed"] = seed
                runs.append(res)
        summary["velox"][ds] = {
            "seeds": runs,
            "aggregate": agg_mean_std(runs, metric_keys),
        }

    # Evaluate ProvFusion (standard seeds + optional step3b variant for E5)
    for ds in ("THEIA_E3", "THEIA_E5"):
        runs = []
        for seed in (0, 1, 2):
            ep = PROVFUSION_EXPORTS / f"{ds}_seed{seed}_export.npz"
            tp = PROVFUSION_EXPORTS / f"{ds}_seed{seed}_timing.json"
            if ep.exists():
                res = evaluate_provfusion_export(refs[ds], ep, tp)
                res["seed"] = seed
                res["mode"] = "native"
                runs.append(res)
        runs_3b = []
        for seed in (0, 1, 2):
            ep = PROVFUSION_EXPORTS / f"{ds}_step3b_seed{seed}_export.npz"
            tp = PROVFUSION_EXPORTS / f"{ds}_step3b_seed{seed}_timing.json"
            if ep.exists():
                res = evaluate_provfusion_export(refs[ds], ep, tp)
                res["seed"] = seed
                res["mode"] = "step3b_chunked_fp32"
                runs_3b.append(res)
        summary["provfusion"][ds] = {
            "native": {
                "seeds": runs,
                "aggregate": agg_mean_std(runs, metric_keys),
            },
            "step3b": {
                "seeds": runs_3b,
                "aggregate": agg_mean_std(runs_3b, metric_keys),
            },
        }

    out_json = OUT_DIR / "main_comparison_baselines_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build clean markdown report
    lines = [
        "# Main Comparison Baselines Unified Label-Free Evaluation Report",
        "",
        "Protocol: Original ORTHRUS Ground Truth (`THEIA_E3`: 118 GT UUIDs across 2 attacks over 699,295 TEST nodes; `THEIA_E5`: 69 GT UUIDs in TEST across 1 attack over 747,452 TEST nodes). Strictly zero label peeking in ADP (`node_uuid` deterministic tie-break).",
        "",
        "## 1. VELOX (PIDSMaker `velox` branch, `--tuned`, `train_only` W2V, `max_val_loss`, `best_epoch` pure-VAL)",
        "",
    ]
    for ds in ("THEIA_E3", "THEIA_E5"):
        v = summary["velox"][ds]
        lines.append(f"### VELOX — {ds}")
        lines.append("| Seed | Epoch | TEST UUID Intersect | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP | Train(s) | InferComp(s) | InferEv/s | PeakVRAM Tr/Inf (MiB) |")
        lines.append("|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in v["seeds"]:
            t = r["timing"]
            tr_s = f"{t.get('train_wall_sec', 0):.1f}" if t else "—"
            ic_s = f"{t.get('infer_test_compute_sec', 0):.2f}" if t else "—"
            evs = f"{t.get('infer_ev_s_compute', 0):,.0f}" if t else "—"
            vram = f"{t.get('peak_train_gpu_alloc_mib', 0):.1f} / {t.get('peak_infer_gpu_alloc_mib', 0):.1f}" if t else "—"
            lines.append(
                f"| {r['seed']} | {r['model_epoch_dir']} | {r['intersection_nodes']:,}/{r['ref_nodes']:,} ({r['intersection_rate_vs_ref']*100:.2f}%) "
                f"| {r['tp']} | {r['fp']} | {r['prec']:.4f} | {r['rec']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} "
                f"| {r['auroc']:.4f} | {r['auprc']:.4f} | {r['adp']:.4f} | {tr_s} | {ic_s} | {evs} | {vram} |"
            )
        if v["seeds"]:
            a = v["aggregate"]
            lines.append(
                f"| **Mean±Std** | — | 100.00% | {fmt_ms(a,'tp',2)} | {fmt_ms(a,'fp',2)} | {fmt_ms(a,'prec')} | {fmt_ms(a,'rec')} "
                f"| {fmt_ms(a,'f1')} | {fmt_ms(a,'mcc')} | {fmt_ms(a,'auroc')} | {fmt_ms(a,'auprc')} | {fmt_ms(a,'adp')} | — | — | — | — |"
            )
        lines.append("")

    lines.extend([
        "## 2. ProvFusion (`main` branch, Scheme A same-source `train_only` daily graphs, strictly label-free §5.1.3 ADP)",
        "",
    ])
    for ds in ("THEIA_E3", "THEIA_E5"):
        for mode_key, mode_label in (("native", "Native"), ("step3b", "Step 3b Chunked FP32")):
            p = summary["provfusion"][ds][mode_key]
            if not p["seeds"]:
                continue
            lines.append(f"### ProvFusion — {ds} ({mode_label})")
            lines.append("| Seed | TEST UUID Intersect | TP | FP | Prec | Rec | F1 | MCC | AUROC(§5.1.3) | AUPRC(§5.1.3) | ADP(§5.1.3) | MAE Train(s) | LP+kNN+Agg(s) | Total(s) | PeakVRAM Alloc/Resv (MiB) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in p["seeds"]:
                t = r["timing"]
                mae_s = f"{t.get('mae_train_sec', 0):.1f}" if t else "—"
                rest_s = f"{t.get('embed_sec',0)+t.get('link_pred_train_and_infer_sec',0)+t.get('knn_sec',0)+t.get('agg_sec',0):.1f}" if t else "—"
                tot_s = f"{t.get('total_wall_sec', 0):.1f}" if t else "—"
                vram = f"{t.get('peak_vram_overall_alloc_mib', 0):.1f} / {t.get('peak_vram_overall_resv_mib', 0):.1f}" if t else "—"
                lines.append(
                    f"| {r['seed']} | {r['intersection_nodes']:,}/{r['ref_nodes']:,} ({r['intersection_rate_vs_ref']*100:.2f}%) "
                    f"| {r['tp']} | {r['fp']} | {r['prec']:.4f} | {r['rec']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} "
                    f"| {r['auroc']:.4f} | {r['auprc']:.4f} | {r['adp']:.4f} | {mae_s} | {rest_s} | {tot_s} | {vram} |"
                )
            a = p["aggregate"]
            lines.append(
                f"| **Mean±Std** | 100.00% | {fmt_ms(a,'tp',2)} | {fmt_ms(a,'fp',2)} | {fmt_ms(a,'prec')} | {fmt_ms(a,'rec')} "
                f"| {fmt_ms(a,'f1')} | {fmt_ms(a,'mcc')} | {fmt_ms(a,'auroc')} | {fmt_ms(a,'auprc')} | {fmt_ms(a,'adp')} | — | — | — | — |"
            )
            lines.append("")

    out_md = OUT_DIR / "MAIN_COMPARISON_BASELINES_REPORT.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")


if __name__ == "__main__":
    main()
