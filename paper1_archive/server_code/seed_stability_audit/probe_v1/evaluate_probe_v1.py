#!/usr/bin/env python3
"""Stage 3 Read-Only Evaluation of Frozen Path C Probe Predictions Against TEST Ground Truth.

Strict zero-leakage protocol:
  1. Verifies SHA-256 of EVERY frozen prediction file in `frozen_test_predictions_manifest.json`
     and asserts `ground_truth_opened == False`.
  2. ONLY AFTER SHA-256 verification passes, opens `ground_truth_nodes.pkl` and `nodeid2msg.pkl`
     (strictly read-only).
  3. Computes full metrics (TP, FP, TN, FN, Precision, Recall, F1, MCC, FPR, AUROC, AUPRC, ADP,
     VAL 50/50 FP, GT subgraph peak & rank, highest benign subgraph peak, attack node rank)
     for the formal primary checkpoint (`best_ema`) and all pre-registered diagnostic controls
     across the 4 unified gates.
  4. Evaluates the pre-registered Go/No-Go criteria strictly on `best_ema`.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

PROBE_DIR = Path(__file__).resolve().parent
SPEC_PATH = PROBE_DIR / "PROBE_FROZEN_SPEC.json"
ORTHRUS_NEXT = Path("/home/yby/mstc/code/orthrus-next")
AUDIT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")

if str(ORTHRUS_NEXT / "src") not in sys.path:
    sys.path.insert(0, str(ORTHRUS_NEXT / "src"))
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from mstc.metrics import compute_classification_metrics
from phase1_forensics import compute_adp_label_free

GATES = ("G1_val_max_1.00", "G2_val_top2_1.00", "G3_val_top2_1.05", "G4_mean_top1_3_1.05")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_seed_manifest(run_dir: Path) -> dict[str, Any]:
    mf_path = run_dir / "frozen_test_predictions_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if mf.get("ground_truth_opened") is not False:
        raise RuntimeError(f"Contract violation in {mf_path}: ground_truth_opened != False")
    sha_map = mf["sha256"]
    for label, entry in mf["checkpoints"].items():
        if entry.get("alias_of") is not None:
            continue
        p_npz = Path(entry["predictions_npz_path"])
        p_sg = Path(entry["subgraphs_json_path"])
        if _sha256_file(p_npz) != sha_map[f"{label}_predictions_npz"]:
            raise ValueError(f"SHA-256 mismatch on {p_npz}")
        if _sha256_file(p_sg) != sha_map[f"{label}_subgraphs_json"]:
            raise ValueError(f"SHA-256 mismatch on {p_sg}")
    return mf


def evaluate_seed_dir(
    run_dir: Path,
    gt_nodes: set[int],
    nid2uuid: dict[int, str],
    atk_raw: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mf = verify_seed_manifest(run_dir)
    val_mf = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
    seed = int(mf["seed"])
    rows: list[dict[str, Any]] = []
    ckpt_details: dict[str, Any] = {}

    for label, entry in mf["checkpoints"].items():
        p_npz = Path(entry["predictions_npz_path"])
        p_sg = Path(entry["subgraphs_json_path"])
        sg_doc = json.loads(p_sg.read_text(encoding="utf-8"))

        with np.load(p_npz) as z:
            node_ids = z["test_node_ids"]
            node_scores = z["test_node_scores"]
            node_max_asym = z["test_node_max_asym"]
            y_hats = {g: z[f"test_y_hat_{g}"] for g in GATES}
            val2_y_hats = {g: z[f"val2_y_hat_{g}"] for g in GATES}

        y_true = np.array([1 if int(nid) in gt_nodes else 0 for nid in node_ids.tolist()], dtype=np.int8)
        n_gt = int(y_true.sum())
        n_nodes = int(node_ids.size)

        # Attack node ranking (pure AsymAttr node-max & continuous detector score)
        gt_mask = y_true == 1
        if n_gt > 0:
            atk_max_asym = float(np.max(node_max_asym[gt_mask]))
            atk_top1_rank = int(np.sum(node_max_asym > atk_max_asym) + 1)
            atk_med_asym = float(np.median(node_max_asym[gt_mask]))
            atk_med_rank = int(np.sum(node_max_asym > atk_med_asym) + 1)
        else:
            atk_max_asym = float("nan")
            atk_top1_rank = -1
            atk_med_asym = float("nan")
            atk_med_rank = -1

        # Subgraph peak rank forensics (GT vs benign qualifying subgraphs)
        sgs = sg_doc["subgraphs_sorted_by_peak"]
        best_gt_sg_peak = None
        best_gt_sg_rank = None
        best_gt_sg_n_gt = 0
        best_gt_sg_n_nodes = 0
        best_benign_sg_peak = None
        for rank_idx, sg in enumerate(sgs, 1):
            act = [int(x) for x in sg["active_nodes"]]
            n_gt_in_sg = sum(1 for x in act if x in gt_nodes)
            peak = float(sg["max_active_node_score"])
            if n_gt_in_sg > 0:
                if best_gt_sg_peak is None:
                    best_gt_sg_peak = peak
                    best_gt_sg_rank = rank_idx
                    best_gt_sg_n_gt = n_gt_in_sg
                    best_gt_sg_n_nodes = len(act)
            else:
                if best_benign_sg_peak is None:
                    best_benign_sg_peak = peak

        # Continuous ranking metrics (AUROC, AUPRC, ADP on continuous detector score & raw AsymAttr)
        base_m_cont = compute_classification_metrics(y_true, y_hats["G1_val_max_1.00"], node_scores)
        base_m_asym = compute_classification_metrics(y_true, y_hats["G1_val_max_1.00"], node_max_asym)

        # Exact label-free node_uuid ascending tie-rank + attack map matching Plan A
        test_uuids = np.array([str(nid2uuid.get(int(nid), f"{int(nid):010d}")) for nid in node_ids.tolist()], dtype=object)
        uuid_order = np.argsort(test_uuids.astype(str))
        tie_rank = np.empty(n_nodes, dtype=np.int64)
        tie_rank[uuid_order] = np.arange(n_nodes, dtype=np.int64)
        test_node_set = set(node_ids.tolist())
        node2attacks: dict[int, set[int]] = defaultdict(set)
        for aid, aname in enumerate(sorted(atk_raw.keys())):
            anodes = atk_raw[aname]
            if isinstance(anodes, dict):
                anodes = anodes.get("nids", anodes.keys())
            for n in anodes:
                ni = int(n)
                if ni in gt_nodes and ni in test_node_set:
                    node2attacks[ni].add(aid)

        if n_gt > 0 and node2attacks:
            adp_cont = compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank)
            adp_asym = compute_adp_label_free(node_ids, node_max_asym, y_true, node2attacks, tie_rank)
        else:
            adp_cont = float("nan")
            adp_asym = float("nan")

        gate_metrics: dict[str, Any] = {}
        tail = sg_doc["val_tail_stats_full"]
        for g in GATES:
            m = compute_classification_metrics(y_true, y_hats[g], node_scores)
            g_lf = sg_doc["gate_summary_label_free"][g]
            v50_fp = int(val2_y_hats[g].sum())
            assert v50_fp == int(g_lf["val_50_50_fp_nodes"])
            rec = {
                "seed": seed,
                "checkpoint_label": label,
                "is_formal_primary": bool(entry["is_formal_primary"]),
                "alias_of": entry.get("alias_of") or "",
                "epoch": int(entry["epoch"]),
                "weight_source": str(entry["weight_source"]),
                "gate": g,
                "tau_ev": round(float(sg_doc["tau_ev_full_val"]), 6),
                "tau_high": round(float(g_lf["tau_high_full_val"]), 6),
                "val_top1_asym": round(float(tail["val_top1_asym"]), 6),
                "val_top2_asym": round(float(tail["val_top2_asym"]), 6),
                "val_top3_asym": round(float(tail["val_top3_asym"]), 6),
                "val_tail_ratio": round(float(tail["tail_ratio_top1_over_top2"]), 6),
                "n_test_nodes": n_nodes,
                "n_gt_nodes": n_gt,
                "n_qualifying_subgraphs": len(sgs),
                "n_alerted_subgraphs": int(g_lf["test_n_alerted_subgraphs"]),
                "best_gt_sg_peak": round(best_gt_sg_peak, 6) if best_gt_sg_peak is not None else None,
                "best_gt_sg_rank": best_gt_sg_rank,
                "best_gt_sg_n_gt": best_gt_sg_n_gt,
                "best_gt_sg_n_nodes": best_gt_sg_n_nodes,
                "best_benign_sg_peak": round(best_benign_sg_peak, 6) if best_benign_sg_peak is not None else None,
                "atk_max_asym": round(atk_max_asym, 6) if np.isfinite(atk_max_asym) else None,
                "atk_top1_rank": atk_top1_rank,
                "tp": int(m["tp"]),
                "fp": int(m["fp"]),
                "tn": int(m["tn"]),
                "fn": int(m["fn"]),
                "precision": round(float(m["precision"]), 6) if np.isfinite(m["precision"]) else 0.0,
                "recall": round(float(m["recall"]), 6) if np.isfinite(m["recall"]) else 0.0,
                "f1": round(float(m["f1"]), 6) if np.isfinite(m["f1"]) else 0.0,
                "mcc": round(float(m["mcc"]), 6) if np.isfinite(m["mcc"]) else 0.0,
                "fpr": round(float(m["fpr"]), 8) if np.isfinite(m["fpr"]) else 0.0,
                "auroc": round(float(base_m_cont["auroc"]), 6) if np.isfinite(base_m_cont["auroc"]) else None,
                "auprc": round(float(base_m_cont["auprc"]), 6) if np.isfinite(base_m_cont["auprc"]) else None,
                "adp": round(float(adp_cont), 6) if np.isfinite(adp_cont) else None,
                "auroc_asym_raw": round(float(base_m_asym["auroc"]), 6) if np.isfinite(base_m_asym["auroc"]) else None,
                "auprc_asym_raw": round(float(base_m_asym["auprc"]), 6) if np.isfinite(base_m_asym["auprc"]) else None,
                "adp_asym_raw": round(float(adp_asym), 6) if np.isfinite(adp_asym) else None,
                "val_50_50_fp": v50_fp,
            }
            rows.append(rec)
            gate_metrics[g] = rec

        ckpt_details[label] = {
            "epoch": int(entry["epoch"]),
            "weight_source": str(entry["weight_source"]),
            "is_formal_primary": bool(entry["is_formal_primary"]),
            "alias_of": entry.get("alias_of"),
            "n_qualifying_subgraphs": len(sgs),
            "best_gt_sg_peak": best_gt_sg_peak,
            "best_gt_sg_rank": best_gt_sg_rank,
            "best_benign_sg_peak": best_benign_sg_peak,
            "gt_beats_benign": (
                best_gt_sg_peak is not None
                and (best_benign_sg_peak is None or best_gt_sg_peak > best_benign_sg_peak)
            ),
            "atk_max_asym": atk_max_asym if np.isfinite(atk_max_asym) else None,
            "atk_top1_rank": atk_top1_rank,
            "gates": gate_metrics,
        }

    seed_summary = {
        "seed": seed,
        "run_dir": str(run_dir),
        "best_epoch": int(val_mf["best_epoch"]),
        "clusterer_sha256": val_mf["sha256"]["clusterer"],
        "stage1_wall_seconds": val_mf["total_wall_seconds"],
        "stage2_wall_seconds": mf["total_stage2_wall_seconds"],
        "epochs_val_trajectory": [
            {
                "epoch": e["epoch"],
                "val_lt_ema": e["val_loss_type_ema"],
                "val_sem_ema": e["val_loss_semantic_ema"],
                "val_top1_asym": e["val_tail_stats_ema"]["val_top1_asym"],
                "val_top2_asym": e["val_tail_stats_ema"]["val_top2_asym"],
                "tail_ratio": e["val_tail_stats_ema"]["tail_ratio_top1_over_top2"],
                "j_val": e["j_val"],
            }
            for e in val_mf["epochs_history"]
        ],
        "checkpoints": ckpt_details,
    }
    return rows, seed_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args()

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    meta_dir = Path(spec["isolation"]["metadata_dir_read_only"])

    # Step 1: Verify ALL manifests BEFORE opening ground truth
    for sd in args.seed_dirs:
        verify_seed_manifest(sd)
    print(f"[Stage3] Verified SHA-256 & ground_truth_opened==False on {len(args.seed_dirs)} seed runs.", flush=True)

    # Step 2: Load GT & node UUIDs strictly read-only
    with (meta_dir / "ground_truth_nodes.pkl").open("rb") as fh:
        gt_raw = pickle.load(fh)
    gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}
    with (meta_dir / "node_id_to_uuid.pkl").open("rb") as fh:
        nid2uuid = {int(k): str(v) for k, v in pickle.load(fh).items()}
    with (meta_dir / "attack_to_nodes.pkl").open("rb") as fh:
        atk_raw = pickle.load(fh)

    all_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for sd in args.seed_dirs:
        rows, ssum = evaluate_seed_dir(sd, gt_nodes, nid2uuid, atk_raw)
        all_rows.extend(rows)
        per_seed[f"seed{ssum['seed']}"] = ssum

    # Step 3: Evaluate pre-registered Go/No-Go verdict strictly on formal primary checkpoint (`best_ema`)
    formal_s1 = per_seed.get("seed1", {}).get("checkpoints", {}).get("best_ema")
    formal_s2 = per_seed.get("seed2", {}).get("checkpoints", {}).get("best_ema")
    go_eval: dict[str, Any] = {"evaluated_on": "best_ema"}
    if formal_s1 and formal_s2:
        rank_pass_s1 = bool(formal_s1["gt_beats_benign"] and formal_s1["best_gt_sg_rank"] == 1)
        rank_pass_s2 = bool(formal_s2["gt_beats_benign"] and formal_s2["best_gt_sg_rank"] == 1)
        gate_pass: dict[str, Any] = {}
        for g in GATES:
            m1 = formal_s1["gates"][g]
            m2 = formal_s2["gates"][g]
            passed = (
                m1["tp"] > 0
                and m2["tp"] > 0
                and m1["val_50_50_fp"] == 0
                and m2["val_50_50_fp"] == 0
            )
            gate_pass[g] = {
                "both_pass_tp_and_val5050": passed,
                "s1_tp": m1["tp"],
                "s1_fp": m1["fp"],
                "s1_mcc": m1["mcc"],
                "s1_val5050_fp": m1["val_50_50_fp"],
                "s2_tp": m2["tp"],
                "s2_fp": m2["fp"],
                "s2_mcc": m2["mcc"],
                "s2_val5050_fp": m2["val_50_50_fp"],
            }
        # Primary Go criterion: rank #1 on both AND unified val_top2-family gate passes on both
        top2_family_pass = (
            gate_pass["G2_val_top2_1.00"]["both_pass_tp_and_val5050"]
            or gate_pass["G3_val_top2_1.05"]["both_pass_tp_and_val5050"]
        )
        verdict = "GO" if (rank_pass_s1 and rank_pass_s2 and top2_family_pass) else "NO_GO"
        go_eval.update(
            {
                "verdict": verdict,
                "rank_pass_s1": rank_pass_s1,
                "rank_pass_s2": rank_pass_s2,
                "s1_best_gt_sg_rank": formal_s1["best_gt_sg_rank"],
                "s2_best_gt_sg_rank": formal_s2["best_gt_sg_rank"],
                "gate_checks": gate_pass,
                "clusterer_identical_across_seeds": (
                    per_seed["seed1"]["clusterer_sha256"] == per_seed["seed2"]["clusterer_sha256"]
                ),
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    out_payload = {
        "spec_version": spec["spec_version"],
        "dataset": spec["dataset"],
        "n_gt_nodes_total": len(gt_nodes),
        "go_no_go_verdict": go_eval,
        "per_seed": per_seed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Stage3 DONE] Wrote {args.out_csv} and {args.out_json}", flush=True)
    print(json.dumps(go_eval, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
