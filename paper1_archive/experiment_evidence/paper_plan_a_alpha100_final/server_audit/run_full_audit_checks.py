#!/usr/bin/env python3
"""Pure read-only programmatic consistency verification script for MSTC-PIDS Plan A (alpha = 1.00 x val_max).

Strictly read-only on all source files, configs, artifacts, tables, and figures.
Writes ONLY a JSON verification summary under:
  /mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/server_audit/audit_checks_output.json
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("TMPDIR", "/mnt/datadisk/yby/tmp")

import inspect
import json
import math
import pickle
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
FINAL_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final")
ALPHA100_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100")
MAIN_COMP_DIR = Path("/mnt/datadisk/yby/mstc/main_comparison")
AUDIT_DIR = FINAL_DIR / "server_audit"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def check_module1_cpp_history_equivalence() -> dict[str, Any]:
    """Stress-test C++ _rcd_native.history_insert vs Python HistoryStore._insert_vectorized."""
    from mstc.history_store import HistoryStore
    from mstc.native_sampler import backend

    prev_env = os.environ.get("MSTC_RCD_SAMPLER_BACKEND")
    os.environ["MSTC_RCD_SAMPLER_BACKEND"] = "native"
    try:
        native_mod = backend()
    except Exception as exc:
        if prev_env is None:
            os.environ.pop("MSTC_RCD_SAMPLER_BACKEND", None)
        else:
            os.environ["MSTC_RCD_SAMPLER_BACKEND"] = prev_env
        return {"status": "SKIP", "cases_tested": 0, "reason": f"{type(exc).__name__}: {exc}"}

    native_fn = getattr(native_mod, "history_insert", None)
    if native_fn is None:
        return {"status": "FAIL", "cases_tested": 0, "reason": "_rcd_native.history_insert not available"}

    rng = np.random.default_rng(20261201)
    cases_tested = 0
    mismatches: list[str] = []

    for store_dir in (True, False):
        for cap in (1, 4, 16, 64):
            num_nodes = 12
            hs_cpp = HistoryStore(num_nodes, cap, device="cpu", store_direction=store_dir)
            hs_py = HistoryStore(num_nodes, cap, device="cpu", store_direction=store_dir)

            # 5 sequential batches with ties, self-loops, out-of-range/negative IDs, explicit & None direction
            for step in range(5):
                m = 30
                src = rng.integers(-2, num_nodes + 2, size=m, dtype=np.int64)
                dst = rng.integers(-2, num_nodes + 2, size=m, dtype=np.int64)
                # Force some self-loops and heavy timestamp/event_id ties
                src[:3] = 2
                dst[:3] = 2
                ts = rng.integers(100, 104, size=m, dtype=np.int64) * 1_000_000_000
                eid = rng.integers(step * 10, step * 10 + 5, size=m, dtype=np.int64)
                use_explicit_dir = (step % 2 == 1) and store_dir
                direction = (
                    torch.from_numpy(rng.integers(0, 2, size=m, dtype=np.int8))
                    if use_explicit_dir
                    else None
                )

                src_t = torch.from_numpy(src)
                dst_t = torch.from_numpy(dst)
                eid_t = torch.from_numpy(eid)
                ts_t = torch.from_numpy(ts)

                # Path 1: normal insert (dispatches to C++ _rcd_native.history_insert on CPU)
                hs_cpp.insert(src_t, dst_t, eid_t, ts_t, direction=direction)

                # Path 2: direct Python _insert_vectorized (exact same expansion as insert lines 211-232)
                nodes_a = torch.cat([src_t.long(), dst_t.long()], dim=0)
                neighbors_b = torch.cat([dst_t.long(), src_t.long()], dim=0)
                events = torch.cat([eid_t.long(), eid_t.long()], dim=0)
                times = torch.cat([ts_t.long(), ts_t.long()], dim=0)
                if store_dir:
                    d_base = (
                        direction.long()
                        if direction is not None
                        else torch.zeros_like(src_t, dtype=torch.long)
                    )
                    dirs = torch.cat([d_base, 1 - d_base], dim=0)
                else:
                    dirs = None
                hs_py._insert_vectorized(nodes_a, neighbors_b, events, times, dirs)

                cases_tested += 1
                for attr in ("_neighbor_id", "_event_id", "_timestamp_ns", "_count", "_direction"):
                    va = getattr(hs_cpp, attr)
                    vb = getattr(hs_py, attr)
                    if va is None and vb is None:
                        continue
                    if not torch.equal(va, vb):
                        mismatches.append(f"store_dir={store_dir},cap={cap},step={step},attr={attr}")

    return {
        "status": "PASS" if not mismatches else "FAIL",
        "cases_tested": cases_tested,
        "mismatches": mismatches,
        "native_backend": str(native_mod),
    }


def check_module1_whitelist_and_metrics() -> dict[str, Any]:
    """Verify overlay whitelist behavior and metrics.py boundary edge cases."""
    from mstc.metrics import compute_classification_metrics
    import scripts.run_mstc_phase2_semantic as runner

    plan_a_yml = REPO_ROOT / "config/experiments/mstc_plan_a_alpha100_final.yml"
    whitelist_error = None
    try:
        runner._overlay_version(plan_a_yml)
    except Exception as exc:
        whitelist_error = f"{type(exc).__name__}: {exc}"

    # Metrics edge cases
    m_all_neg = compute_classification_metrics([1, 1, 0, 0], [0, 0, 0, 0], [0.9, 0.2, 0.5, 0.1])
    m_tp0_fp1 = compute_classification_metrics([1, 1, 0, 0], [0, 0, 1, 0], [0.9, 0.2, 0.95, 0.1])
    m_normal = compute_classification_metrics([1, 1, 0, 0], [1, 0, 1, 0], [0.9, 0.2, 0.8, 0.1])

    def _ser(d: dict[str, Any]) -> dict[str, Any]:
        return {k: ("NaN" if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}

    return {
        "supported_overlay_versions": list(runner.SUPPORTED_OVERLAY_VERSIONS),
        "artifact_root_keys": list(runner.ARTIFACT_ROOT_BY_VERSION.keys()),
        "plan_a_yml_whitelist_check": whitelist_error,
        "metrics_all_neg_pred": _ser(m_all_neg),
        "metrics_tp0_fp1": _ser(m_tp0_fp1),
        "metrics_normal": _ser(m_normal),
        "metrics_keys": list(m_normal.keys()),
        "has_accuracy_key": any("acc" in k.lower() for k in m_normal.keys()),
    }


def _compute_adp_local(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tie_rank: np.ndarray,
) -> float:
    n = len(node_ids)
    order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64)))
    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in node2attacks.values() for a in aset})
    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    prec_arr = tp_cum / np.arange(1, n + 1, dtype=np.float64)
    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    atk_node_set = set(node2attacks.keys())
    cur_pct = 0.0
    prev_i = 0
    for i in np.flatnonzero(sorted_labels).tolist():
        nid = int(sorted_nodes[i])
        if nid in atk_node_set:
            if cur_pct > 0.0 and i > prev_i:
                det_pct[prev_i:i] = cur_pct
            detected_attacks.update(node2attacks[nid])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            prev_i = i
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                prev_i = n
                break
    if cur_pct > 0.0 and prev_i < n:
        det_pct[prev_i:] = cur_pct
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


def check_module1_orthrus_adp_tiebreak() -> dict[str, Any]:
    """Measure exact difference for Native_ORTHRUS (VMO) ADP under node_id asc vs node_uuid asc/desc."""
    from mstc.orthrus_head import aggregate_node_scores

    p21_root = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")
    meta_dirs = {
        "THEIA_E3": Path("/mnt/datadisk/yby/mstc/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"),
        "THEIA_E5": Path("/mnt/datadisk/yby/mstc/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"),
    }

    native_dirs = {
        "THEIA_E3": {
            0: Path("/mnt/datadisk/yby/mstc/artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
            1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
            2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
        },
        "THEIA_E5": {
            0: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
            1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
            2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
        },
    }
    local_3seed = json.loads((MAIN_COMP_DIR / "local_seeds" / "local_3seed_metrics.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {}
    max_diff_nid_vs_uuid = 0.0
    max_diff_uuid_vs_rev = 0.0

    for ds_name in ("THEIA_E3", "THEIA_E5"):
        meta_dir = meta_dirs[ds_name]
        cache_dir = p21_root / "features_cache" / ds_name
        with np.load(cache_dir / "compact_test.npz") as tcmp:
            test_src = tcmp["src"].astype(np.int64)
            test_dst = tcmp["dst"].astype(np.int64)
        test_uniq = np.unique(np.concatenate((test_src, test_dst)))
        with (meta_dir / "node_id_to_uuid.pkl").open("rb") as fh:
            nid2uuid = pickle.load(fh)
        with (meta_dir / "ground_truth_nodes.pkl").open("rb") as fh:
            gt_raw = pickle.load(fh)
        with (meta_dir / "attack_to_nodes.pkl").open("rb") as fh:
            atk_raw = pickle.load(fh)

        gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}
        gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)
        test_y_true = np.isin(test_uniq, gt_arr).astype(np.int8)

        test_uuids = np.array([str(nid2uuid[int(nid)]) for nid in test_uniq], dtype=object)
        uuid_order = np.argsort(test_uuids.astype(str))
        uuid_rank = np.empty(test_uniq.size, dtype=np.int64)
        uuid_rank[uuid_order] = np.arange(test_uniq.size, dtype=np.int64)
        uuid_rank_rev = (test_uniq.size - 1) - uuid_rank

        test_node_set = set(test_uniq.tolist())
        node2attacks: dict[int, set[int]] = {}
        for aid, aname in enumerate(sorted(atk_raw.keys())):
            anodes = atk_raw[aname]
            if isinstance(anodes, dict):
                anodes = anodes.get("nids", anodes.keys())
            for n in anodes:
                ni = int(n)
                if ni in gt_nodes and ni in test_node_set:
                    node2attacks.setdefault(ni, set()).add(aid)

        ds_rows = []
        stored_seeds = {s["seed"]: s for s in local_3seed["methods"]["Native_ORTHRUS_VMO"][ds_name]["seeds"]}
        for seed in (0, 1, 2):
            te = np.load(native_dirs[ds_name][seed] / "test_events_raw.npy")
            test_s = te["score_raw"].astype(np.float64)
            test_agg = aggregate_node_scores(test_src, test_dst, test_s, topk=5)
            assert np.array_equal(test_agg["node_ids"], test_uniq)
            scores = test_agg["node_max"].astype(np.float64)
            adp_nid = _compute_adp_local(test_uniq, scores, test_y_true, node2attacks, test_uniq)
            adp_uuid = _compute_adp_local(test_uniq, scores, test_y_true, node2attacks, uuid_rank)
            adp_uuid_rev = _compute_adp_local(test_uniq, scores, test_y_true, node2attacks, uuid_rank_rev)
            stored_adp = float(stored_seeds[seed]["metrics"]["adp"])
            d_nu = abs(adp_nid - adp_uuid)
            d_ur = abs(adp_uuid - adp_uuid_rev)
            max_diff_nid_vs_uuid = max(max_diff_nid_vs_uuid, d_nu)
            max_diff_uuid_vs_rev = max(max_diff_uuid_vs_rev, d_ur)
            ds_rows.append({
                "seed": seed,
                "stored_adp": stored_adp,
                "adp_node_id": adp_nid,
                "adp_uuid_asc": adp_uuid,
                "adp_uuid_desc": adp_uuid_rev,
                "diff_stored_vs_nid": abs(stored_adp - adp_nid),
                "diff_nid_vs_uuid": d_nu,
                "diff_uuid_vs_rev": d_ur,
            })
        results[ds_name] = ds_rows

    return {
        "per_dataset": results,
        "max_diff_nid_vs_uuid": max_diff_nid_vs_uuid,
        "max_diff_uuid_vs_rev": max_diff_uuid_vs_rev,
    }


def check_module2_defaults_and_norm_scan() -> dict[str, Any]:
    """Compare CoAnomalyDetector.__init__ defaults vs Plan A YAML and scan repo for Norm/Accuracy."""
    from yacs.config import CfgNode
    from mstc.co_anomaly_head import CoAnomalyDetector

    sig = inspect.signature(CoAnomalyDetector.__init__)
    defaults = {
        k: v.default
        for k, v in sig.parameters.items()
        if k != "self" and v.default is not inspect.Parameter.empty
    }

    yml_text = (REPO_ROOT / "config/experiments/mstc_plan_a_alpha100_final.yml").read_text(encoding="utf-8")
    yml = CfgNode.load_cfg(yml_text)
    spec = json.loads((REPO_ROOT / "analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json").read_text(encoding="utf-8"))

    co_yml = dict(yml.co_anomaly_head)
    diffs = []
    extra_yml_keys = []
    missing_in_yml = []
    for k, dv in defaults.items():
        if k in co_yml:
            yv = co_yml[k]
            if yv != dv:
                diffs.append({"param": k, "class_default": dv, "plan_a_yaml": yv})
        else:
            missing_in_yml.append({"param": k, "class_default": dv})
    for k, yv in co_yml.items():
        if k not in defaults:
            extra_yml_keys.append({"yaml_key": k, "value": yv})

    # Scan for LayerNorm/BatchNorm/etc in final deliverables
    norm_hits = []
    for p in list((FINAL_DIR / "tables").glob("*")) + list((FINAL_DIR / "figures").glob("*.py")) + list((FINAL_DIR / "figures").glob("*.svg")) + [FINAL_DIR / "audit_bundle_manifest.json", FINAL_DIR / "build_audit_bundle.py"]:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if re.search(r"LayerNorm|BatchNorm|GroupNorm|InstanceNorm|RMSNorm", line, re.IGNORECASE):
                    norm_hits.append({"file": str(p), "line": lineno, "text": line.strip()[:160]})

    return {
        "co_anomaly_default_vs_yaml_diffs": diffs,
        "co_anomaly_extra_yaml_keys": extra_yml_keys,
        "co_anomaly_defaults_not_in_yaml_co_block": missing_in_yml,
        "spec_vs_yaml_peak_anchor_alpha": {
            "spec_frozen": spec["frozen_unified_config"]["peak_anchor_alpha"],
            "spec_head": spec["shared_co_anomaly_head_plan_a"]["peak_anchor_alpha"],
            "yaml": co_yml["peak_anchor_alpha"],
        },
        "deliverables_neural_norm_hits": norm_hits,
    }


def check_module3_tables() -> dict[str, Any]:
    """Programmatically audit FINAL_TABLES_PLAN_A.{md,tex} against JSON sources and KDD'26 Table 1."""
    all_tables = json.loads((ALPHA100_DIR / "plan_a_alpha100_all_tables.json").read_text(encoding="utf-8"))
    bench = json.loads((REPO_ROOT / "analyses/paper_final_experiments/table2_standardized_benchmark.json").read_text(encoding="utf-8"))
    local_3seed = json.loads((MAIN_COMP_DIR / "local_seeds/local_3seed_metrics.json").read_text(encoding="utf-8"))
    final_unified = json.loads((MAIN_COMP_DIR / "final_unified_comparison.json").read_text(encoding="utf-8"))

    md_path = FINAL_DIR / "tables/FINAL_TABLES_PLAN_A.md"
    tex_path = FINAL_DIR / "tables/FINAL_TABLES_PLAN_A.tex"
    md_text = md_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")

    issues: list[str] = []

    # 1. Forbidden 'accuracy' scan
    acc_md = [i for i, l in enumerate(md_text.splitlines(), 1) if "accuracy" in l.lower()]
    acc_tex = [i for i, l in enumerate(tex_text.splitlines(), 1) if "accuracy" in l.lower()]

    # 2. Check KDD'26 Table 1 rows & F1 calculation
    kdd26_expected = {
        "THEIA_E3": [
            ("THREATRACE", 118, 701000, "701k", 118, "0.00", "1.00", "0.0003*", "0.00", "0.10"),
            ("NODLINK",    94,  445000, "445k", 118, "0.00", "0.80", "0.0004*", "-0.00", "0.50"),
            ("MAGIC",      74,  196000, "196k", 118, "0.00", "0.63", "0.0008*", "-0.00", "0.00"),
            ("FLASH",      3,   8000,   "8k",   118, "0.00", "0.03", "0.0007*", "0.00", "0.05"),
            ("KAIROS",     2,   337,    "337",  118, "0.01", "0.02", "0.0088*", "0.00", "0.50"),
        ],
        "THEIA_E5": [
            ("THREATRACE", 64, 722000, "722k", 69, "0.00", "0.93", "0.0002*", "-0.01", "0.05"),
            ("NODLINK",    57, 273000, "273k", 69, "0.00", "0.83", "0.0004*", "0.01", "0.00"),
            ("MAGIC",      68, 445000, "445k", 69, "0.00", "0.99", "0.0003*", "0.00", "1.00"),
            ("FLASH",      31, 311000, "311k", 69, "0.00", "0.45", "0.0002*", "-0.00", "0.02"),
            ("KAIROS",     2,  15,     "15",   69, "0.12", "0.03", "0.0465*", "0.05", "0.50"),
        ],
    }
    kdd26_checks = []
    for ds, rows in kdd26_expected.items():
        for name, tp, fp_num, fp_disp, n_gt, prec, rec, f1_s, mcc, adp in rows:
            fn = n_gt - tp
            f1_calc = 2 * tp / (2 * tp + fp_num + fn)
            f1_exp = f"{f1_calc:.4f}*"
            ok_f1 = (f1_exp == f1_s)
            md_pat = f"| `{name}`† | 5-run Best | {tp} | {fp_disp} | {prec} | {rec} | {f1_s} | {mcc} | — | — | {adp} |"
            tex_pat = f"{name}$^\\dagger$ & PIDSMaker KDD'26 (Best/5) & {tp} & {fp_disp} & {prec} & {rec} & {f1_s} & {mcc} & -- & -- & {adp} \\\\"
            ok_md = md_pat in md_text
            ok_tex = tex_pat in tex_text
            kdd26_checks.append({
                "ds": ds, "method": name, "f1_calc": round(f1_calc, 6), "f1_str": f1_s,
                "ok_f1": ok_f1, "ok_md": ok_md, "ok_tex": ok_tex,
            })
            if not (ok_f1 and ok_md and ok_tex):
                issues.append(f"KDD26 mismatch {ds}/{name}: f1={ok_f1}, md={ok_md}, tex={ok_tex}")

    # Check if intermediate JSON still has old USENIX Sec'25 PIDSMaker values
    json_pidsmaker_diff = []
    for ds in ("THEIA_E3", "THEIA_E5"):
        for r in all_tables["table1_main_comparison"][ds]["group_a_literature_pidsmaker"]:
            if "USENIX Sec'25" in r.get("source", ""):
                json_pidsmaker_diff.append({
                    "ds": ds, "method": r["method"], "tp_best": r["tp_best"],
                    "fp_best_display": r["fp_best_display"], "source": r["source"],
                })

    # 3. Verify EVERY local 3-seed Mean+-Std and Best Seed row in Table 1 (.md and .tex) vs JSON
    t1_local_checks = []
    t1 = all_tables["table1_main_comparison"]
    for ds in ("THEIA_E3", "THEIA_E5"):
        loc = t1[ds]["group_a_local_3seed"]
        pf = t1[ds]["group_b_cross_paradigm_or_non_zero_leak"]["ProvFusion (Native FP32, train_only)"]
        entries = [
            ("ORTHRUS", loc["Native_ORTHRUS (VMO)"], "prec", "rec", False),
            ("VELOX", loc["VELOX"], "prec", "rec", False),
            ("MSTC-PIDS (Ours)", loc["MSTC-PIDS (Ours, alpha=1.00)"], "precision", "recall", True),
            ("ProvFusion", pf, "prec", "rec", False),
        ]
        for lbl, obj, pk, rk, is_bold in entries:
            a, b = obj["aggregate"], obj["best_seed"]
            # Check key formatted strings exist in both .md and .tex
            tp_md = f"{a['tp']['mean']:.2f} ± {a['tp']['std']:.2f}"
            fp_md = f"{a['fp']['mean']:.2f} ± {a['fp']['std']:.2f}"
            mcc_md = f"{a['mcc']['mean']:.4f} ± {a['mcc']['std']:.4f}"
            adp_md = f"{a['adp']['mean']:.4f} ± {a['adp']['std']:.4f}"
            tp_tex = f"${a['tp']['mean']:.2f} \\pm {a['tp']['std']:.2f}$"
            mcc_tex = f"${a['mcc']['mean']:.4f} \\pm {a['mcc']['std']:.4f}$"
            adp_tex = f"${a['adp']['mean']:.4f} \\pm {a['adp']['std']:.4f}$"
            best_md = f"| {int(round(b['tp']))} | {int(round(b['fp']))} | {b[pk]:.4f} | {b[rk]:.4f} | {b['f1']:.4f} | {b['mcc']:.4f} | {b['auroc']:.4f} | {b['auprc']:.4f} | {b['adp']:.4f} |"
            best_tex = f"& {int(round(b['tp']))} & {int(round(b['fp']))} & {b[pk]:.4f} & {b[rk]:.4f} & {b['f1']:.4f} & {b['mcc']:.4f} & {b['auroc']:.4f} & {b['auprc']:.4f} & {b['adp']:.4f} \\\\"
            ok = all([
                tp_md in md_text, fp_md in md_text, mcc_md in md_text, adp_md in md_text,
                tp_tex in tex_text, mcc_tex in tex_text, adp_tex in tex_text,
                best_md in md_text, best_tex in tex_text,
            ])
            t1_local_checks.append({"ds": ds, "method": lbl, "ok": ok, "best_seed": b["seed"]})
            if not ok:
                issues.append(f"Table 1 local mismatch: {ds}/{lbl}")

    # 4. Table 2 exact ratios recomputation from raw benchmark JSON & final_unified
    t2_audit: dict[str, Any] = {}
    t2 = all_tables["table2_efficiency_rtx4090"]
    for ds in ("THEIA_E3", "THEIA_E5"):
        mb = bench["models"]["mstc_ours"][ds]
        sys_d = t2[ds]["systems"]
        mstc = sys_d["MSTC-PIDS (Ours, Standardized Subprocess)"]
        pf = sys_d["ProvFusion (Native FP32)"]
        vmo = sys_d["Native_ORTHRUS (VMO)"]
        vlx = sys_d["VELOX"]

        # Verify MSTC matches isolated standardized subprocess benchmark verbatim
        assert math.isclose(mstc["infer_sec"], mb["infer_sec"], abs_tol=1e-6)
        assert math.isclose(mstc["infer_ev_s"], mb["infer_ev_s"], abs_tol=1e-6)
        assert math.isclose(mstc["train_alloc_mib"], mb["peak_vram_train_allocated_mib"], abs_tol=1e-6)
        assert math.isclose(mstc["eval_alloc_mib"], mb["peak_vram_infer_allocated_mib"], abs_tol=1e-6)
        assert math.isclose(mstc["train_resv_mib"], mb["peak_vram_train_reserved_mib"], abs_tol=1e-6)
        assert math.isclose(mstc["eval_resv_mib"], mb["peak_vram_infer_reserved_mib"], abs_tol=1e-6)

        recomputed_ratios = {
            "pf_train_alloc_x": pf["train_alloc_mib"] / mstc["train_alloc_mib"],
            "pf_eval_alloc_x": pf["eval_alloc_mib"] / mstc["eval_alloc_mib"],
            "pf_train_resv_x": pf["overall_resv_mib"] / mstc["train_resv_mib"],
            "pf_eval_resv_x": pf["overall_resv_mib"] / mstc["eval_resv_mib"],
            "pf_infer_ev_s_x": mstc["infer_ev_s"] / pf["infer_ev_s_raw"],
            "pf_infer_time_x": pf["infer_sec"] / mstc["infer_sec"],
            "vmo_infer_ev_s_x": mstc["infer_ev_s"] / vmo["infer_ev_s"],
            "vmo_infer_time_x": vmo["infer_sec"] / mstc["infer_sec"],
            "vmo_eval_alloc_x": vmo["eval_alloc_mib"] / mstc["eval_alloc_mib"],
            "vlx_eval_alloc_x": vlx["eval_alloc_mib"] / mstc["eval_alloc_mib"],
            "vlx_wall_ev_s_x": mstc["infer_ev_s"] / vlx["infer_ev_s_wall"],
        }
        # Per-seed ORTHRUS check to explain arithmetic mean of sec vs ev/s
        vmo_seeds = local_3seed["methods"]["Native_ORTHRUS_VMO"][ds]["seeds"]
        t2_audit[ds] = {
            "mstc_isolated_bench_exact_match": True,
            "recomputed_ratios": {k: round(v, 4) for k, v in recomputed_ratios.items()},
            "vmo_per_seed_infer": [
                {"seed": s["seed"], "infer_sec": s["efficiency"]["infer_sec"], "infer_ev_s": s["efficiency"]["infer_ev_s"]}
                for s in vmo_seeds
            ],
        }

    # Check claimed ratios in Table 2 notes against +-0.1x
    claimed_checks = [
        ("E5 PF Train Alloc", 8.0, t2_audit["THEIA_E5"]["recomputed_ratios"]["pf_train_alloc_x"]),
        ("E5 PF Eval Alloc", 11.2, t2_audit["THEIA_E5"]["recomputed_ratios"]["pf_eval_alloc_x"]),
        ("E5 PF Train Resv", 11.8, t2_audit["THEIA_E5"]["recomputed_ratios"]["pf_train_resv_x"]),
        ("E5 PF Eval Resv", 17.2, t2_audit["THEIA_E5"]["recomputed_ratios"]["pf_eval_resv_x"]),
        ("E5 PF Infer ev/s", 1.3, t2_audit["THEIA_E5"]["recomputed_ratios"]["pf_infer_ev_s_x"]),
        ("E3 PF Train Alloc", 4.6, t2_audit["THEIA_E3"]["recomputed_ratios"]["pf_train_alloc_x"]),
        ("E3 PF Eval Alloc", 4.8, t2_audit["THEIA_E3"]["recomputed_ratios"]["pf_eval_alloc_x"]),
        ("E3 PF Train Resv", 6.6, t2_audit["THEIA_E3"]["recomputed_ratios"]["pf_train_resv_x"]),
        ("E3 PF Eval Resv", 7.0, t2_audit["THEIA_E3"]["recomputed_ratios"]["pf_eval_resv_x"]),
        ("E3 PF Infer ev/s", 2.0, t2_audit["THEIA_E3"]["recomputed_ratios"]["pf_infer_ev_s_x"]),
        ("E3 VMO Infer ev/s", 6.8, t2_audit["THEIA_E3"]["recomputed_ratios"]["vmo_infer_ev_s_x"]),
        ("E5 VMO Infer ev/s", 11.4, t2_audit["THEIA_E5"]["recomputed_ratios"]["vmo_infer_ev_s_x"]),
        ("E5 VMO Wall Time Ratio", 14.0, t2_audit["THEIA_E5"]["recomputed_ratios"]["vmo_infer_time_x"]),
        ("E3 VMO Eval Alloc", 3.1, t2_audit["THEIA_E3"]["recomputed_ratios"]["vmo_eval_alloc_x"]),
        ("E5 VMO Eval Alloc", 3.5, t2_audit["THEIA_E5"]["recomputed_ratios"]["vmo_eval_alloc_x"]),
        ("E3 VELOX Eval Alloc", 5.9, t2_audit["THEIA_E3"]["recomputed_ratios"]["vlx_eval_alloc_x"]),
        ("E5 VELOX Eval Alloc", 2.4, t2_audit["THEIA_E5"]["recomputed_ratios"]["vlx_eval_alloc_x"]),
        ("E3 VELOX Wall ev/s", 1.5, t2_audit["THEIA_E3"]["recomputed_ratios"]["vlx_wall_ev_s_x"]),
        ("E5 VELOX Wall ev/s", 1.4, t2_audit["THEIA_E5"]["recomputed_ratios"]["vlx_wall_ev_s_x"]),
    ]
    ratio_results = []
    for label, claimed, exact in claimed_checks:
        diff = abs(claimed - exact)
        ok = diff <= 0.1
        ratio_results.append({"label": label, "claimed": claimed, "exact": round(exact, 4), "diff": round(diff, 4), "pass": ok})
        if not ok:
            issues.append(f"Table 2 ratio mismatch {label}: claimed={claimed} vs exact={exact:.4f}")

    # 5. Table 3, 4, 5, Route 2 spot & full checks
    t3 = all_tables["table3_module_ablation"]
    wo_sh_e3 = t3["THEIA_E3"]["leave_one_out"]["w/o SemHead"]["alpha_1.00"]
    full_e3 = t3["THEIA_E3"]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]
    t3_checks = {
        "e3_wo_semhead_tp_fp": [wo_sh_e3["tp"], wo_sh_e3["fp"]],
        "e3_wo_semhead_mcc": round(wo_sh_e3["mcc"], 4),
        "e3_wo_semhead_fp_ratio": round(wo_sh_e3["fp"] / full_e3["fp"], 2),
        "e3_wo_semhead_prec_diff_pp": round((wo_sh_e3["precision"] - full_e3["precision"]) * 100.0, 2),
        "e3_wo_semhead_auroc_diff": round(wo_sh_e3["auroc"] - full_e3["auroc"], 4),
        "e3_wo_semhead_auprc_diff": round(wo_sh_e3["auprc"] - full_e3["auprc"], 4),
        "e5_wo_semhead_tp_fp": [
            t3["THEIA_E5"]["leave_one_out"]["w/o SemHead"]["alpha_1.00"]["tp"],
            t3["THEIA_E5"]["leave_one_out"]["w/o SemHead"]["alpha_1.00"]["fp"],
        ],
    }

    t4 = all_tables["table4_encoder_synergy"]
    t4_single_scale = []
    for ds in ("THEIA_E3", "THEIA_E5"):
        for b in ("GraphSAGE", "GATv2", "GraphTransformer"):
            a100 = t4[ds][b]["ours_alpha_1.00"]
            a105 = t4[ds][b]["ours_alpha_1.05"]
            t4_single_scale.append({
                "ds": ds, "backbone": b,
                "a100_tp_fp": [a100["tp"], a100["fp"]],
                "a105_tp_fp": [a105["tp"], a105["fp"]],
                "identical_100_105": (a100["tp"] == a105["tp"] and a100["fp"] == a105["fp"] and a100["mcc"] == a105["mcc"]),
                "tp_is_zero": a100["tp"] == 0,
            })

    t5 = all_tables["table5_sensitivity_and_dual_protocol"]
    p2_e3 = t5["dual_protocol_and_control"]["THEIA_E3"]["Protocol 2 (paper_w2v reuse)"]["variants"]["alpha_1.00"]
    p2_e5 = t5["dual_protocol_and_control"]["THEIA_E5"]["Protocol 2 (paper_w2v reuse)"]["variants"]["alpha_1.00"]
    r2 = all_tables["route2_negative_ablation_audit"]
    r2_summary = {
        k: {
            "a100_tp_fp": [v["alpha_1.00"]["tp"], v["alpha_1.00"]["fp"]],
            "a105_tp_fp": [v["alpha_1.05"]["tp"], v["alpha_1.05"]["fp"]],
        }
        for k, v in r2["probes"].items()
    }

    # 6. LaTeX strict syntax audit: column counts, unescaped _ / % outside math/texttt/comments, booktabs, -0.0000
    tex_lines = tex_text.splitlines()
    latex_col_errors = []
    latex_escape_errors = []
    neg_zero_md = [i for i, l in enumerate(md_text.splitlines(), 1) if "-0.0000" in l]
    neg_zero_tex = [i for i, l in enumerate(tex_lines, 1) if "-0.0000" in l]

    in_tabular = False
    expected_cols = 0
    tab_idx = 0
    for lineno, raw_line in enumerate(tex_lines, 1):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        m_tab = re.search(r"\\begin\{tabular\}\{(.+)\}\s*$", line)
        if m_tab:
            spec_str = re.sub(r"@\{[^}]*\}", "", m_tab.group(1))
            expected_cols = sum(1 for ch in spec_str if ch in "lcrpX")
            in_tabular = True
            tab_idx += 1
            continue
        if r"\end{tabular}" in line:
            in_tabular = False
            continue
        if in_tabular:
            if line in (r"\toprule", r"\midrule", r"\bottomrule") or line.startswith(r"\addlinespace"):
                continue
            if line.endswith(r"\\"):
                body = line[:-2].strip()
                # Check multicolumn full-row (note nested braces like @{} inside align arg!)
                mc_full = re.match(r"^\\multicolumn\{(\d+)\}\{(?:[^{}]|\{[^{}]*\})*\}\{.*\}$", body)
                if mc_full and not re.search(r"(?<!\\)&", body):
                    mc_cols = int(mc_full.group(1))
                    if mc_cols != expected_cols:
                        latex_col_errors.append(f"L{lineno:03d} tab{tab_idx}: multicolumn {mc_cols} != {expected_cols}")
                else:
                    # Count unescaped &
                    n_amp = len(re.findall(r"(?<!\\)&", body))
                    if n_amp + 1 != expected_cols:
                        latex_col_errors.append(f"L{lineno:03d} tab{tab_idx}: cols {n_amp+1} != {expected_cols}")

        # Check unescaped _ or % outside $...$, \label{...}, \ref{...}, and trailing TeX line-continuation '%'
        stripped = re.sub(r"\\label\{[^}]*\}", "", line)
        stripped = re.sub(r"\\ref\{[^}]*\}", "", stripped)
        stripped = re.sub(r"\$[^$]*\$", "", stripped)
        stripped = re.sub(r"(?<!\\)%$", "", stripped)
        # Check for unescaped _ or %
        unesc_under = re.findall(r"(?<!\\)_", stripped)
        unesc_pct = re.findall(r"(?<!\\)%", stripped)
        if unesc_under:
            latex_escape_errors.append(f"L{lineno:03d}: unescaped '_' in {line[:120]}")
        if unesc_pct:
            latex_escape_errors.append(f"L{lineno:03d}: unescaped '%' in {line[:120]}")

    # Also verify EVERY Table 3, Table 4, Table 5, Route 2 cell in .md and .tex directly from JSON!
    deep_cell_mismatches: list[str] = []

    def _nz(f: float, d: int = 4) -> float:
        return 0.0 if abs(f) < 0.5 * (10.0 ** (-d)) else f

    def _fm(v: Any, d: int = 4, tex: bool = False) -> str:
        if v is None or not math.isfinite(float(v)):
            return "--" if tex else "—"
        return f"{_nz(float(v), d):.{d}f}"

    # Table 3a progressive + Table 3b leave-one-out
    for ds in ("THEIA_E3", "THEIA_E5"):
        for r in t3[ds]["progressive_ladder"]:
            if r["step"] in {"0a", "1b", "2b", "3a", "3b"}:
                m = r["metrics"]
                md_tok = f"| {m['tp']} | {m['fp']} | {_fm(m['precision'])} | {_fm(m['recall'])} | {_fm(m['f1'])} | {_fm(m['mcc'])} | {_fm(m['auroc'])} | {_fm(m['auprc'])} | {_fm(m['adp'])} | {m['val_50_50_fp']} |"
                tex_tok = f"& {m['tp']}/{m['fp']} & {_fm(m['precision'],4,True)} & {_fm(m['recall'],4,True)} & {_fm(m['f1'],4,True)} & {_fm(m['mcc'],4,True)} & {_fm(m['auroc'],4,True)} & {_fm(m['auprc'],4,True)} & {_fm(m['adp'],4,True)} & {m['val_50_50_fp']} &"
                if md_tok not in md_text:
                    deep_cell_mismatches.append(f"T3a MD missing {ds} step={r['step']}: {md_tok}")
                if tex_tok not in tex_text:
                    deep_cell_mismatches.append(f"T3a TEX missing {ds} step={r['step']}: {tex_tok}")
        for vname, vobj in t3[ds]["leave_one_out"].items():
            m1, m5 = vobj["alpha_1.00"], vobj["alpha_1.05"]
            md_tok = f"| {m1['tp']}/{m1['fp']} | {_fm(m1['precision'])} | {_fm(m1['recall'])} | {_fm(m1['f1'])} | {_fm(m1['mcc'])} | {m5['tp']}/{m5['fp']} ({_fm(m5['mcc'])}) | {_fm(m1['auroc'])} | {_fm(m1['auprc'])} | {_fm(m1['adp'])} | {m1['val_50_50_fp']} |"
            tex_tok = f"& {m1['tp']}/{m1['fp']} & {_fm(m1['precision'],4,True)} & {_fm(m1['recall'],4,True)} & {_fm(m1['f1'],4,True)} & {_fm(m1['mcc'],4,True)} & {_fm(m1['auroc'],4,True)} & {_fm(m1['auprc'],4,True)} & {_fm(m1['adp'],4,True)} & {m1['val_50_50_fp']} & {_fm(m5['mcc'],4,True)} \\\\"
            if md_tok not in md_text:
                deep_cell_mismatches.append(f"T3b MD missing {ds} {vname}")
            if tex_tok not in tex_text:
                deep_cell_mismatches.append(f"T3b TEX missing {ds} {vname}")

    # Table 4
    for ds in ("THEIA_E3", "THEIA_E5"):
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            o = t4[ds][b]
            v, a1, td = o["vanilla_vmax_km"], o["ours_alpha_1.00"], o["tail_diagnostics"]
            pk_md = f"{td['best_gt_subgraph_peak_over_val_max']:.3f}×" if td["best_gt_subgraph_peak_over_val_max"] is not None else "—"
            pk_tex = f"{td['best_gt_subgraph_peak_over_val_max']:.3f}$\\times$" if td["best_gt_subgraph_peak_over_val_max"] is not None else "--"
            md_tok = f"| {v['tp']}/{v['fp']} · {_fm(v['precision'])} · {_fm(v['mcc'])} · {v['val_50_50_fp']} | {a1['tp']}/{a1['fp']} · {_fm(a1['precision'])} · {_fm(a1['recall'])} · {_fm(a1['mcc'])} · {_fm(a1['adp'])} · {a1['val_50_50_fp']} |"
            tex_tok = f"& {v['tp']}/{v['fp']} & {_fm(v['mcc'],4,True)} & {a1['tp']}/{a1['fp']} & {_fm(a1['precision'],4,True)} & {_fm(a1['mcc'],4,True)} & {_fm(a1['auroc'],4,True)} & {_fm(a1['auprc'],4,True)} & {_fm(a1['adp'],4,True)} & {td['n_gt_candidate_subgraphs']}/{td['n_qualifying_subgraphs']} & {pk_tex} \\\\"
            if md_tok not in md_text or f"| {pk_md} |" not in md_text:
                deep_cell_mismatches.append(f"T4 MD missing {ds} {b}")
            if tex_tok not in tex_text:
                deep_cell_mismatches.append(f"T4 TEX missing {ds} {b}")

    # Table 5a (all overlapping rows in tex & md), 5b (hub/bridge), 5c (dual protocol), Route 2
    for vk in ("alpha_0.95", "alpha_1.00", "alpha_1.05", "alpha_1.10", "val_top2_1.00"):
        a3 = t5["alpha_sweep_3seed_p21"]["THEIA_E3"][vk]["aggregate"]
        a5 = t5["alpha_sweep_3seed_p21"]["THEIA_E5"][vk]["aggregate"]
        tex_tok = (
            f"& ${a3['tp']['mean']:.1f}/{a3['fp']['mean']:.1f}$ "
            f"& ${_nz(a3['precision']['mean']):.4f} \\pm {_nz(a3['precision']['std']):.4f}$ "
            f"& ${_nz(a3['mcc']['mean']):.4f} \\pm {_nz(a3['mcc']['std']):.4f}$ "
            f"& ${a5['tp']['mean']:.1f}/{a5['fp']['mean']:.1f}$ "
            f"& ${_nz(a5['precision']['mean']):.4f} \\pm {_nz(a5['precision']['std']):.4f}$ "
            f"& ${_nz(a5['mcc']['mean']):.4f} \\pm {_nz(a5['mcc']['std']):.4f}$ & 0 / 0 \\\\"
        )
        if tex_tok not in tex_text:
            deep_cell_mismatches.append(f"T5a TEX missing {vk}: {tex_tok}")
    for ds in ("THEIA_E3", "THEIA_E5"):
        for vk in ("alpha_0.90", "alpha_0.95", "alpha_1.00", "alpha_1.02", "alpha_1.05", "alpha_1.08", "alpha_1.10", "val_top2_1.00"):
            a = t5["alpha_sweep_3seed_p21"][ds][vk]["aggregate"]
            s0 = t5["alpha_sweep_seed0_p21"][ds][vk]
            md_tok = (
                f"| {_nz(a['tp']['mean'],2):.2f} ± {_nz(a['tp']['std'],2):.2f} / {_nz(a['fp']['mean'],2):.2f} ± {_nz(a['fp']['std'],2):.2f} "
                f"| {_nz(a['precision']['mean']):.4f} ± {_nz(a['precision']['std']):.4f} "
                f"| {_nz(a['mcc']['mean']):.4f} ± {_nz(a['mcc']['std']):.4f} "
                f"| {_nz(a['adp']['mean']):.4f} ± {_nz(a['adp']['std']):.4f} "
                f"| {_nz(a['val_50_50_fp']['mean'],2):.2f} ± {_nz(a['val_50_50_fp']['std'],2):.2f} "
                f"| {s0['tp']}/{s0['fp']} ({_fm(s0['mcc'])}) |"
            )
            if md_tok not in md_text:
                deep_cell_mismatches.append(f"T5a MD missing {ds} {vk}")

    for pname in ("Protocol 1 (train_only, type_ls=0.0, P2.1)", "Protocol 2 (paper_w2v reuse)", "P2.2 Control (train_only, type_ls=0.01)"):
        m3 = t5["dual_protocol_and_control"]["THEIA_E3"][pname]["variants"]["alpha_1.00"]
        m5 = t5["dual_protocol_and_control"]["THEIA_E5"][pname]["variants"]["alpha_1.00"]
        tex_tok = f"& {m3['tp']}/{m3['fp']} & {_fm(m3['precision'],4,True)} & {_fm(m3['mcc'],4,True)} & {m5['tp']}/{m5['fp']} & {_fm(m5['precision'],4,True)} & {_fm(m5['mcc'],4,True)} & 0 / 0 \\\\"
        if tex_tok not in tex_text:
            deep_cell_mismatches.append(f"T5c TEX missing {pname}")

    for gtag in ("E3_gamma025", "E3_gamma050", "E5_gamma025", "E5_gamma050"):
        po = r2["probes"][gtag]
        m1, m5, td = po["alpha_1.00"], po["alpha_1.05"], po["tail_diagnostics"]
        pk_tex = f"{td['best_gt_subgraph_peak_over_val_max']:.4f}$\\times$" if td["best_gt_subgraph_peak_over_val_max"] is not None else "--"
        tex_tok = f"& {m5['tp']}/{m5['fp']} & {m1['tp']}/{m1['fp']} & {_fm(m1['precision'],4,True)} & {_fm(m1['mcc'],4,True)} & {td['n_gt_candidate_subgraphs']} & {pk_tex} & \\textbf{{FAIL}} \\\\"
        if tex_tok not in tex_text:
            deep_cell_mismatches.append(f"Route2 TEX missing {gtag}: {tex_tok}")

    if deep_cell_mismatches:
        issues.extend(deep_cell_mismatches)

    return {
        "forbidden_accuracy_md_lines": acc_md,
        "forbidden_accuracy_tex_lines": acc_tex,
        "kdd26_table1_checks": kdd26_checks,
        "intermediate_json_old_sec25_pidsmaker_rows": json_pidsmaker_diff,
        "table1_local_3seed_checks": t1_local_checks,
        "table2_audit": t2_audit,
        "table2_ratio_checks": ratio_results,
        "table3_key_checks": t3_checks,
        "table4_single_scale_checks": t4_single_scale,
        "table5_protocol2_alpha100": {
            "THEIA_E3_tp_fp": [p2_e3["tp"], p2_e3["fp"]],
            "THEIA_E3_mcc": round(p2_e3["mcc"], 4),
            "THEIA_E5_tp_fp": [p2_e5["tp"], p2_e5["fp"]],
        },
        "route2_summary": r2_summary,
        "deep_cell_mismatches": deep_cell_mismatches,
        "latex_tabular_count": tab_idx,
        "latex_booktabs_counts": {
            "toprule": tex_text.count(r"\toprule"),
            "midrule": tex_text.count(r"\midrule"),
            "bottomrule": tex_text.count(r"\bottomrule"),
        },
        "latex_col_errors": latex_col_errors,
        "latex_escape_errors": latex_escape_errors,
        "cosmetic_neg_zero_md_lines": neg_zero_md,
        "cosmetic_neg_zero_tex_lines": neg_zero_tex,
        "issues": issues,
    }


def parse_png_info(path: Path) -> dict[str, Any]:
    """Read PNG width, height, and DPI directly from IHDR and pHYs chunks."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {path}"
    pos = 8
    width = height = 0
    dpi_x = dpi_y = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", cdata[:8])
        elif ctype == b"pHYs":
            ppux, ppuy, unit = struct.unpack(">IIB", cdata[:9])
            if unit == 1:  # pixels per meter
                dpi_x = round(ppux * 0.0254, 1)
                dpi_y = round(ppuy * 0.0254, 1)
        pos += 12 + length
    return {
        "width_px": width,
        "height_px": height,
        "dpi_x": dpi_x,
        "dpi_y": dpi_y,
        "bytes": len(data),
        "kb": round(len(data) / 1024.0, 1),
    }


def check_module4_figures() -> dict[str, Any]:
    """Audit Figs. 1-5 PNGs, SVGs, PDFs, SVG text nodes, and data provenance (incl. Fig. 5 1.083x vs 1.085x)."""
    fig_dir = FINAL_DIR / "figures"
    qa_report = json.loads((fig_dir / "figures_qa_report.json").read_text(encoding="utf-8"))
    all_tables = json.loads((ALPHA100_DIR / "plan_a_alpha100_all_tables.json").read_text(encoding="utf-8"))
    sens_json = json.loads((REPO_ROOT / "analyses/freeze_v2_2_sensitivity/sensitivity_curves.json").read_text(encoding="utf-8"))
    forensics_json = json.loads((REPO_ROOT / "analyses/backbone_tail_forensics/backbone_tail_forensics.json").read_text(encoding="utf-8"))

    stems = [
        ("fig1", "fig1_framework_architecture"),
        ("fig2", "fig2_pareto_efficiency"),
        ("fig3", "fig3_tail_forensics"),
        ("fig4", "fig4_ablation_and_sensitivity"),
        ("fig5", "fig5_case_study_subgraphs"),
    ]

    fig_summary = {}
    for key, stem in stems:
        png_p = fig_dir / f"{stem}.png"
        svg_p = fig_dir / f"{stem}.svg"
        pdf_p = fig_dir / f"{stem}.pdf"
        png_info = parse_png_info(png_p)
        svg_text = svg_p.read_text(encoding="utf-8")

        # Extract all text nodes / comment strings in SVG (matplotlib svg.fonttype='none' emits <text> / <tspan>)
        root = ET.fromstring(svg_text)
        extracted_texts = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "text":
                full_t = "".join(elem.itertext()).strip()
                if full_t:
                    extracted_texts.append(full_t)

        joined_svg = "\n".join(extracted_texts)
        acc_hits = [t for t in extracted_texts if "accuracy" in t.lower()]
        norm_hits = [t for t in extracted_texts if re.search(r"layernorm|batchnorm", t, re.IGNORECASE)]
        garbled_hits = [t for t in extracted_texts if "\ufffd" in t]
        legacy_18_2 = [t for t in extracted_texts if "18/2" in t or "18 TP / 2 FP" in t]

        fig_summary[key] = {
            "stem": stem,
            "png": png_info,
            "svg_bytes": svg_p.stat().st_size,
            "pdf_bytes": pdf_p.stat().st_size,
            "qa_report": {
                "qa_pass": qa_report[key]["qa_pass"],
                "text_items": qa_report[key]["text_items"],
                "minimum_font_pt": qa_report[key]["minimum_font_pt"],
                "outside_canvas": qa_report[key]["outside_canvas"],
                "collisions": qa_report[key]["collisions"],
            },
            "svg_text_count": len(extracted_texts),
            "svg_accuracy_hits": acc_hits,
            "svg_neural_norm_hits": norm_hits,
            "svg_garbled_hits": garbled_hits,
            "svg_legacy_18_2_hits": legacy_18_2,
            "svg_texts_sample": extracted_texts,
        }

    # Explain Fig. 5 (1.083x) vs Table 4 / Fig. 3 (1.085x) on E3 Seed 0
    e3_clusters = sens_json["regression_verification"]["THEIA_E3"]["measured"]["alerted_clusters"]
    e3_t4_diag = all_tables["table4_encoder_synergy"]["THEIA_E3"]["MSTC"]["tail_diagnostics"]

    # Check Fig. 2 hardcoded annotation text vs JSON values
    t1_e3 = all_tables["table1_main_comparison"]["THEIA_E3"]
    t1_e5 = all_tables["table1_main_comparison"]["THEIA_E5"]
    t2_e3 = all_tables["table2_efficiency_rtx4090"]["THEIA_E3"]["systems"]
    t2_e5 = all_tables["table2_efficiency_rtx4090"]["THEIA_E5"]["systems"]
    fig2_data_check = {
        "E3_MSTC": {
            "eval_alloc_gb": round(t2_e3["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_alloc_mib"] / 1000.0, 2),
            "infer_k_ev_s": round(t2_e3["MSTC-PIDS (Ours, Standardized Subprocess)"]["infer_ev_s"] / 1000.0, 1),
            "best_mcc": round(t1_e3["group_a_local_3seed"]["MSTC-PIDS (Ours, alpha=1.00)"]["best_seed"]["mcc"], 3),
            "mean_mcc": round(t1_e3["group_a_local_3seed"]["MSTC-PIDS (Ours, alpha=1.00)"]["aggregate"]["mcc"]["mean"], 3),
        },
        "E5_MSTC": {
            "eval_alloc_gb": round(t2_e5["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_alloc_mib"] / 1000.0, 2),
            "infer_k_ev_s": round(t2_e5["MSTC-PIDS (Ours, Standardized Subprocess)"]["infer_ev_s"] / 1000.0, 1),
            "best_mcc": round(t1_e5["group_a_local_3seed"]["MSTC-PIDS (Ours, alpha=1.00)"]["best_seed"]["mcc"], 3),
            "mean_mcc": round(t1_e5["group_a_local_3seed"]["MSTC-PIDS (Ours, alpha=1.00)"]["aggregate"]["mcc"]["mean"], 3),
        },
        "E5_VELOX_host_rss_gib": t2_e5["VELOX"]["host_rss_gib"],
    }

    return {
        "figures": fig_summary,
        "fig5_e3_clusters_check": {
            "alerted_clusters_alpha105_archive": e3_clusters,
            "table4_best_gt_sg_peak": e3_t4_diag["best_gt_subgraph_peak"],
            "table4_val_max": e3_t4_diag["val_max"],
            "table4_ratio": e3_t4_diag["best_gt_subgraph_peak_over_val_max"],
            "gtcache_cluster0_peak": e3_clusters[0]["max_active_node_score"],
            "gtcache_cluster0_ratio": round(e3_clusters[0]["max_active_node_score"] / e3_t4_diag["val_max"], 6),
        },
        "fig2_data_check": fig2_data_check,
    }


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    print("[1/5] Checking C++ history_insert vs Python _insert_vectorized equivalence...", flush=True)
    report["module1_cpp_history_equiv"] = check_module1_cpp_history_equivalence()
    print("  ->", report["module1_cpp_history_equiv"]["status"], f"({report['module1_cpp_history_equiv']['cases_tested']} cases)", flush=True)

    print("[2/5] Checking overlay whitelist & metrics.py edge cases...", flush=True)
    report["module1_whitelist_and_metrics"] = check_module1_whitelist_and_metrics()
    print("  -> whitelist:", report["module1_whitelist_and_metrics"]["plan_a_yml_whitelist_check"], flush=True)

    print("[3/5] Checking Native_ORTHRUS (VMO) ADP node_id vs node_uuid tie-breaking...", flush=True)
    report["module1_orthrus_adp_tiebreak"] = check_module1_orthrus_adp_tiebreak()
    print(
        "  -> max |ADP(nid)-ADP(uuid)| =",
        f"{report['module1_orthrus_adp_tiebreak']['max_diff_nid_vs_uuid']:.12f}",
        "max |ADP(uuid)-ADP(rev)| =",
        f"{report['module1_orthrus_adp_tiebreak']['max_diff_uuid_vs_rev']:.12f}",
        flush=True,
    )

    print("[4/5] Checking Module 2 class defaults vs YAML & neural norm scan...", flush=True)
    report["module2_defaults_and_norm"] = check_module2_defaults_and_norm_scan()
    print("  -> diffs:", len(report["module2_defaults_and_norm"]["co_anomaly_default_vs_yaml_diffs"]),
          "deliverable norm hits:", len(report["module2_defaults_and_norm"]["deliverables_neural_norm_hits"]), flush=True)

    print("[5/5] Checking Module 3 Tables 1-5 & Module 4 Figs. 1-5...", flush=True)
    report["module3_tables"] = check_module3_tables()
    report["module4_figures"] = check_module4_figures()
    print(
        "  -> Table issues:", len(report["module3_tables"]["issues"]),
        "| LaTeX col errs:", len(report["module3_tables"]["latex_col_errors"]),
        "| LaTeX esc errs:", len(report["module3_tables"]["latex_escape_errors"]),
        flush=True,
    )

    out_path = AUDIT_DIR / "audit_checks_output.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
