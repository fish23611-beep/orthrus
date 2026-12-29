#!/usr/bin/env python3
"""Step 1 Read-Only Micro-Audits for CausaLite Paper 1 (`publication_r5`):
  1.1 Exact J_act Top-8 truncation vs T(<=w) intersection order check (Order A vs Order B).
  1.2 Exact tie-break prefix comparison (`UUID ASC` vs `entity_type:UUID ASC`) for CausaLite (`11_k8`)
      `queue_offline` across all 30 (dataset, seed) cells at K=40 and K=50, plus conservative
      `guaranteed` K80=32 / K90=40 tie-invariance verification.
  1.3 Auxiliary exact CSV verification for Step 3 tables (pair_cost 15 comparators, inverse.csv,
      unrounded Base-C 5-seed Macro MCC SD, per-dataset Empty/5 counts, efficiency summary).

Strictly pure CPU, read-only on all historical directories, writes only `$R5/code/audit_r5_micro.json`.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import duckdb
import numpy as np

REPO = (Path(__file__).resolve().parents[5])
P1_DIR = REPO / "experiments/paper2_recon/causalite_p1_final"
P1_CODE = P1_DIR / "code"
P1_TABLES = P1_DIR / "tables"
V23_DIR = REPO / "experiments/paper2_recon/thesis_trans_23"
DP1_DIR = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[5] / "paper/P1/results"))) / "causalite_p1_final")
R5_CODE = P1_DIR / "publication_r5/code"

if str(P1_CODE) not in sys.path:
    sys.path.insert(0, str(P1_CODE))

import p1_common as pc  # noqa: E402
import review_tc6 as rev  # noqa: E402


def audit_tie_break_30cells() -> dict[str, Any]:
    con = duckdb.connect()
    pq_path = str(DP1_DIR / "inputs/unified_alert_roots.parquet")
    pq_rows = con.execute(
        """
        SELECT dataset, seed, entity_key, entity_type, rank, tie_block, order_kind
        FROM read_parquet(?)
        WHERE method = '11_k8' AND track = 'queue_offline'
        ORDER BY dataset, seed, rank
        """,
        [pq_path],
    ).fetchall()

    pq_by_cell: dict[tuple[str, int], list[tuple[str, str, int, int, str]]] = defaultdict(list)
    for ds, sd, ek, et, rk, tb, ok in pq_rows:
        pq_by_cell[(ds, int(sd))].append((ek, et, int(rk), int(tb), ok))

    total_cells = 0
    total_alerts = 0
    n_cells_with_ties = 0
    tie_blocks_gt1: list[dict[str, Any]] = []
    diffs_k40: list[dict[str, Any]] = []
    diffs_k50: list[dict[str, Any]] = []
    diffs_k40_pq_vs_uuid: list[dict[str, Any]] = []
    diffs_k50_pq_vs_uuid: list[dict[str, Any]] = []
    diffs_k40_pq_vs_ek: list[dict[str, Any]] = []
    diffs_k50_pq_vs_ek: list[dict[str, Any]] = []
    pq_diff_vs_uuid: list[dict[str, Any]] = []
    order_diff_anywhere: list[dict[str, Any]] = []

    # Track guaranteed scenario hits and inverse K80/K90 via rev.prep on BOTH sort orders
    cells_uuid = []
    cells_ek = []
    prefix_hits_uuid = {40: 0, 50: 0}
    prefix_hits_ek = {40: 0, 50: 0}
    prefix_tp_uuid = {40: 0, 50: 0}
    prefix_fp_uuid = {40: 0, 50: 0}
    prefix_tp_ek = {40: 0, 50: 0}
    prefix_fp_ek = {40: 0, 50: 0}

    for ds in pc.ALL_DATASETS:
        tr = pc.load_canonical_truth(ds)
        eval_u = tr["eval_uuids"]
        u2p = tr["uuid_to_pos"]
        gt_mask = tr["gt_mask"]
        scen_mask = tr["scen_mask"]
        ntypes = tr["node_types"]
        sc_names = tr["scen_names"]
        sc_sizes = tr["scen_sizes"]
        sc_nsub = tr["scen_nsubject"]
        y_vec = gt_mask.astype(np.int8)
        s_vec = tr["subject_mask"].astype(np.int8)
        m_vec = scen_mask.astype(np.int32)

        for sd in pc.SEEDS:
            total_cells += 1
            a_map, c_map, _ = pc.load_11k8_cell(ds, sd, eval_u)
            pq_cell = pq_by_cell[(ds, sd)]
            assert len(a_map) == len(pq_cell), f"Count mismatch {ds} S{sd}"
            total_alerts += len(a_map)

            # Build per-entity tuples: (score, uuid, entity_key, entity_type, pos)
            items = []
            for u in a_map:
                pos = u2p[u]
                nt = pc.NTYPE_ID_TO_NAME[int(ntypes[pos])]
                ek = f"{nt}:{u}"
                items.append((float(c_map[u]), u, ek, nt, pos))

            # Order 1: (-aq_score, uuid ASC) -- input order passed to review_tc6.summarize(ordered=False)
            ord_uuid = sorted(items, key=lambda x: (-x[0], x[1]))
            # Order 2: (-aq_score, entity_type:UUID ASC)
            ord_ek = sorted(items, key=lambda x: (-x[0], x[2]))
            # Order 3: (-aq_score, pos_can ASC) -- exact order written to unified_alert_roots.parquet
            ord_pos = sorted(items, key=lambda x: (-x[0], x[4]))
            pq_eks = [r[0] for r in pq_cell]
            assert [x[2] for x in ord_pos] == pq_eks, f"Parquet order mismatch even vs pos_can at {ds} S{sd}"
            if [x[2] for x in ord_uuid] != pq_eks:
                pq_diff_vs_uuid.append({
                    "dataset": ds, "seed": sd, "n_alerts": len(ord_uuid),
                    "differing_ranks": [i + 1 for i in range(len(ord_uuid)) if ord_uuid[i][2] != pq_eks[i]],
                })

            # Inspect tie blocks (same exact float score)
            by_sc: dict[float, list[tuple]] = defaultdict(list)
            for it in ord_uuid:
                by_sc[it[0]].append(it)
            cell_has_tie = False
            # Compute rank span of each tie block in ord_uuid
            idx = 0
            while idx < len(ord_uuid):
                j = idx + 1
                while j < len(ord_uuid) and ord_uuid[j][0] == ord_uuid[idx][0]:
                    j += 1
                if j - idx > 1:
                    cell_has_tie = True
                    blk = ord_uuid[idx:j]
                    types_in_blk = sorted({b[3] for b in blk})
                    tie_blocks_gt1.append({
                        "dataset": ds,
                        "seed": sd,
                        "rank_start": idx + 1,
                        "rank_end": j,
                        "size": j - idx,
                        "score": blk[0][0],
                        "entity_types": types_in_blk,
                        "n_gt_in_block": sum(1 for b in blk if gt_mask[b[4]]),
                    })
                idx = j
            if cell_has_tie:
                n_cells_with_ties += 1

            if [x[1] for x in ord_uuid] != [x[1] for x in ord_ek]:
                diff_pos = [
                    i + 1 for i in range(len(ord_uuid)) if ord_uuid[i][1] != ord_ek[i][1]
                ]
                order_diff_anywhere.append({
                    "dataset": ds,
                    "seed": sd,
                    "n_alerts": len(ord_uuid),
                    "differing_ranks": diff_pos,
                })

            # Compare prefixes at K=40 and K=50
            def _prefix_stats(seq: list[tuple], k: int) -> dict[str, Any]:
                pref = seq[:k]
                uu = {x[1] for x in pref}
                tp = sum(1 for x in pref if gt_mask[x[4]])
                fp = len(pref) - tp
                hit_mask = 0
                for x in pref:
                    if gt_mask[x[4]]:
                        hit_mask |= int(scen_mask[x[4]])
                n_sc = sum(1 for si in range(len(sc_names)) if (hit_mask & (1 << si)) != 0)
                return {
                    "uuids": uu,
                    "ordered_uuids": [x[1] for x in pref],
                    "tp": tp,
                    "fp": fp,
                    "scen_mask": hit_mask,
                    "n_scen": n_sc,
                }

            for k, diff_list, dpq_u, dpq_e in (
                (40, diffs_k40, diffs_k40_pq_vs_uuid, diffs_k40_pq_vs_ek),
                (50, diffs_k50, diffs_k50_pq_vs_uuid, diffs_k50_pq_vs_ek),
            ):
                su = _prefix_stats(ord_uuid, k)
                se = _prefix_stats(ord_ek, k)
                sp = _prefix_stats(ord_pos, k)
                prefix_hits_uuid[k] += su["n_scen"]
                prefix_hits_ek[k] += se["n_scen"]
                prefix_tp_uuid[k] += su["tp"]
                prefix_fp_uuid[k] += su["fp"]
                prefix_tp_ek[k] += se["tp"]
                prefix_fp_ek[k] += se["fp"]
                if (
                    su["uuids"] != se["uuids"]
                    or su["tp"] != se["tp"]
                    or su["fp"] != se["fp"]
                    or su["scen_mask"] != se["scen_mask"]
                ):
                    diff_list.append({
                        "dataset": ds,
                        "seed": sd,
                        "n_alerts": len(ord_uuid),
                        "only_in_uuid_order": sorted(su["uuids"] - se["uuids"]),
                        "only_in_ek_order": sorted(se["uuids"] - su["uuids"]),
                        "tp_uuid": su["tp"], "tp_ek": se["tp"],
                        "fp_uuid": su["fp"], "fp_ek": se["fp"],
                        "scen_mask_uuid": su["scen_mask"], "scen_mask_ek": se["scen_mask"],
                    })
                if su["uuids"] != sp["uuids"] or su["tp"] != sp["tp"] or su["scen_mask"] != sp["scen_mask"]:
                    dpq_u.append({"dataset": ds, "seed": sd, "tp_uuid": su["tp"], "tp_pq": sp["tp"], "scen_u": su["scen_mask"], "scen_pq": sp["scen_mask"]})
                if se["uuids"] != sp["uuids"] or se["tp"] != sp["tp"] or se["scen_mask"] != sp["scen_mask"]:
                    dpq_e.append({"dataset": ds, "seed": sd, "tp_ek": se["tp"], "tp_pq": sp["tp"], "scen_e": se["scen_mask"], "scen_pq": sp["scen_mask"]})

            # Verify guaranteed mode K80/K90 and scenario hits via review_tc6.summarize + rev.prep on BOTH orderings!
            for seq, clist in ((ord_uuid, cells_uuid), (ord_ek, cells_ek)):
                pos_arr = np.array([x[4] for x in seq], dtype=np.int64)
                sc_arr = np.array([x[0] for x in seq], dtype=np.float64)
                sm = rev.summarize(
                    sc_arr, y_vec[pos_arr], s_vec[pos_arr], m_vec[pos_arr],
                    sc_names, sc_sizes, sc_nsub, ordered=False,
                )
                clist.append(rev.prep(sm))

    guar_hits_uuid = {k: int(round(rev.metrics(cells_uuid, k, "guaranteed")["SC"] * 60)) for k in (31, 32, 39, 40)}
    guar_hits_ek = {k: int(round(rev.metrics(cells_ek, k, "guaranteed")["SC"] * 60)) for k in (31, 32, 39, 40)}
    guar_k80_uuid = rev.inverse(cells_uuid, "guaranteed", 48)
    guar_k90_uuid = rev.inverse(cells_uuid, "guaranteed", 54)
    guar_k80_ek = rev.inverse(cells_ek, "guaranteed", 48)
    guar_k90_ek = rev.inverse(cells_ek, "guaranteed", 54)
    exp_k80_uuid = rev.inverse(cells_uuid, "expected", 48)
    exp_k90_uuid = rev.inverse(cells_uuid, "expected", 54)
    exp_k80_ek = rev.inverse(cells_ek, "expected", 48)
    exp_k90_ek = rev.inverse(cells_ek, "expected", 54)
    stored_k80_uuid = rev.inverse(cells_uuid, "stored", 48)
    stored_k90_uuid = rev.inverse(cells_uuid, "stored", 54)
    stored_k80_ek = rev.inverse(cells_ek, "stored", 48)
    stored_k90_ek = rev.inverse(cells_ek, "stored", 54)

    # Also read inverse.csv guaranteed values for 11_k8
    inv_rows = [
        r for r in csv.DictReader((DP1_DIR / "review/out/inverse.csv").open())
        if r["method"] == "11_k8" and r["track"] == "queue_offline"
    ]

    return {
        "total_cells": total_cells,
        "total_alerts": total_alerts,
        "n_cells_with_ties": n_cells_with_ties,
        "n_tie_blocks_gt1": len(tie_blocks_gt1),
        "tie_blocks_gt1": tie_blocks_gt1,
        "order_diff_anywhere_count": len(order_diff_anywhere),
        "order_diff_anywhere": order_diff_anywhere,
        "pq_diff_vs_uuid_count": len(pq_diff_vs_uuid),
        "pq_diff_vs_uuid": pq_diff_vs_uuid,
        "diffs_k40_count": len(diffs_k40),
        "diffs_k40": diffs_k40,
        "diffs_k50_count": len(diffs_k50),
        "diffs_k50": diffs_k50,
        "diffs_k40_pq_vs_uuid": diffs_k40_pq_vs_uuid,
        "diffs_k50_pq_vs_uuid": diffs_k50_pq_vs_uuid,
        "diffs_k40_pq_vs_ek": diffs_k40_pq_vs_ek,
        "diffs_k50_pq_vs_ek": diffs_k50_pq_vs_ek,
        "prefix_totals": {
            "K40_uuid": {"TP": prefix_tp_uuid[40], "FP": prefix_fp_uuid[40], "Hits": prefix_hits_uuid[40]},
            "K40_ek": {"TP": prefix_tp_ek[40], "FP": prefix_fp_ek[40], "Hits": prefix_hits_ek[40]},
            "K50_uuid": {"TP": prefix_tp_uuid[50], "FP": prefix_fp_uuid[50], "Hits": prefix_hits_uuid[50]},
            "K50_ek": {"TP": prefix_tp_ek[50], "FP": prefix_fp_ek[50], "Hits": prefix_hits_ek[50]},
        },
        "guaranteed_hits_uuid": guar_hits_uuid,
        "guaranteed_hits_ek": guar_hits_ek,
        "inverse_recomputed": {
            "guaranteed_uuid": {"K80": guar_k80_uuid, "K90": guar_k90_uuid},
            "guaranteed_ek": {"K80": guar_k80_ek, "K90": guar_k90_ek},
            "expected_uuid": {"K80": exp_k80_uuid, "K90": exp_k90_uuid},
            "expected_ek": {"K80": exp_k80_ek, "K90": exp_k90_ek},
            "stored_uuid": {"K80": stored_k80_uuid, "K90": stored_k90_uuid},
            "stored_ek": {"K80": stored_k80_ek, "K90": stored_k90_ek},
        },
        "inverse_csv_11k8": inv_rows,
    }


def audit_auxiliary_tables() -> dict[str, Any]:
    # 1) All 15 comparators in pair_cost.csv (queue_offline, guaranteed)
    pc_rows = [
        r for r in csv.DictReader((P1_TABLES / "pair_cost.csv").open())
        if r["track"] == "queue_offline" and r["mode"] == "guaranteed"
    ]
    by_c: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in pc_rows:
        by_c[r["comparator"]][r["method"]] = r
    pair_summary = []
    for c in sorted(by_c):
        ro = by_c[c]["11_k8"]
        rc = by_c[c][c]
        pair_summary.append({
            "comparator": c,
            "common": int(ro["common"]),
            "cl_only": int(ro["reference_only"]),
            "oth_only": int(ro["comparator_only"]),
            "cl_K": ro["K_all_common"],
            "cl_nodes": ro["checked_per_seed"],
            "oth_K": rc["K_all_common"],
            "oth_nodes": rc["checked_per_seed"],
        })

    # 2) inverse.csv all non-NA rows on queue_offline
    inv_non_na = [
        r for r in csv.DictReader((DP1_DIR / "review/out/inverse.csv").open())
        if r["track"] == "queue_offline" and r["K"] not in ("", "NA")
    ]

    # 3) Exact Base-C and 11_k8 5-seed Macro MCC SD from V23 ch3_ablation.csv
    ab = list(csv.DictReader((V23_DIR / "ch3_ablation.csv").open()))
    exact_sd = {}
    for m in ("C", "11_k8"):
        by_sd = defaultdict(list)
        for r in ab:
            if r["method"] == m:
                by_sd[int(r["seed"])].append(float(r["MCC"]))
        sd_means = [sum(by_sd[s]) / len(by_sd[s]) for s in sorted(by_sd)]
        exact_sd[m] = {
            "seed_means": sd_means,
            "mean": statistics.mean(sd_means),
            "sd": statistics.stdev(sd_means),
        }

    # 4) Empty /5 counts for Table 3 (7 tuned baselines + Base-C + 11_k8)
    t5 = list(csv.DictReader(open("/mnt/datadisk/yby/mstc/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/all8_tuned_5seed_cells.csv")))
    empty_counts: dict[str, int] = defaultdict(int)
    for r in t5:
        if int(r["TP"]) + int(r["FP"]) == 0:
            empty_counts[f"T_{r['method']}__{r['dataset']}"] += 1
    for r in ab:
        if r["method"] in ("C", "11_k8") and int(r["TP"]) + int(r["FP"]) == 0:
            k = "Base-C" if r["method"] == "C" else "11_k8"
            empty_counts[f"{k}__{r['dataset']}"] += 1

    # 5) Efficiency summary by method
    eff = list(csv.DictReader((P1_TABLES / "p1_efficiency.csv").open()))
    by_em = defaultdict(list)
    for r in eff:
        by_em[(r["row_type"], r["method"])].append(r)
    eff_summary = {}
    for (rt, m), rs in by_em.items():
        ws = [float(r["total_e2e_sec"]) for r in rs if r["total_e2e_sec"] != ""]
        vs = [float(r["peak_vram_alloc_mb"]) for r in rs if r["peak_vram_alloc_mb"] != ""]
        rss = [float(r["peak_rss_mb"]) for r in rs if r["peak_rss_mb"] != ""]
        mx_w = max(ws)
        mx_ds = [r["dataset"] for r in rs if float(r["total_e2e_sec"]) == mx_w][0]
        eff_summary[f"{rt}:{m}"] = {
            "n": len(rs),
            "tot_sec": sum(ws),
            "mean_sec": sum(ws) / len(ws),
            "max_sec": mx_w,
            "max_ds": mx_ds,
            "max_vram_mib": max(vs),
            "max_rss_mib": max(rss),
        }

    # 6) Check U_ORTHRUS / U_VELOX origin in all8_5seed_cells.csv
    u5 = list(csv.DictReader(open("/mnt/datadisk/yby/mstc/phase2b_tc6_stage9b_all8/20261221_5baselines_s1_s4/all8_5seed_cells.csv")))
    u5_src = defaultdict(lambda: defaultdict(int))
    for r in u5:
        u5_src[r["method"]][r.get("source", "NONE")] += 1

    # 7) Check tuned source breakdown for 7 baselines
    t5_src = defaultdict(int)
    for r in t5:
        if r["method"] in pc.EXT_BASELINES_7:
            t5_src[r["source"]] += 1

    return {
        "pair_summary": pair_summary,
        "inverse_non_na": inv_non_na,
        "exact_sd": exact_sd,
        "empty_counts": dict(sorted(empty_counts.items())),
        "eff_summary": eff_summary,
        "u5_sources": {k: dict(v) for k, v in u5_src.items()},
        "t5_ext7_sources": dict(t5_src),
    }


def main() -> None:
    # Quick inspect review_tc6 API for eval_cell_at_k or summarize format
    tie_res = None
    try:
        tie_res = audit_tie_break_30cells()
    except AttributeError:
        # Inspect review_tc6 functions dynamically if eval_cell_at_k is named differently
        print("review_tc6 attrs:", [a for a in dir(rev) if not a.startswith("_")])
        raise

    aux_res = audit_auxiliary_tables()
    out = {"tie_break": tie_res, "auxiliary": aux_res}
    out_p = R5_CODE / "audit_r5_micro.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== STEP 1.2 TIE-BREAK AUDIT ===")
    print(f"Total cells={tie_res['total_cells']}, alerts={tie_res['total_alerts']}, cells_with_ties={tie_res['n_cells_with_ties']}, tie_blocks_gt1={tie_res['n_tie_blocks_gt1']}")
    print(f"Order diff anywhere (UUID vs EK): {tie_res['order_diff_anywhere_count']} cells -> {tie_res['order_diff_anywhere']}")
    print(f"Parquet (pos_can) diff vs UUID  : {tie_res['pq_diff_vs_uuid_count']} cells -> {tie_res['pq_diff_vs_uuid']}")
    print(f"Diffs at K=40 (UUID vs EK): {tie_res['diffs_k40_count']} -> {tie_res['diffs_k40']}")
    print(f"Diffs at K=50 (UUID vs EK): {tie_res['diffs_k50_count']} -> {tie_res['diffs_k50']}")
    print(f"Diffs at K=40/50 (PQ vs UUID): {len(tie_res['diffs_k40_pq_vs_uuid'])} / {len(tie_res['diffs_k50_pq_vs_uuid'])}")
    print(f"Diffs at K=40/50 (PQ vs EK)  : {len(tie_res['diffs_k40_pq_vs_ek'])} / {len(tie_res['diffs_k50_pq_vs_ek'])}")
    print(f"Prefix totals: {tie_res['prefix_totals']}")
    print(f"Guaranteed hits UUID: {tie_res['guaranteed_hits_uuid']}")
    print(f"Guaranteed hits EK  : {tie_res['guaranteed_hits_ek']}")
    print(f"Inverse recomputed  : {tie_res['inverse_recomputed']}")
    print(f"Tie blocks (>1)     : {tie_res['tie_blocks_gt1']}")
    print("\n=== PAIR COST (15 COMPARATORS) ===")
    for r in aux_res["pair_summary"]:
        print(f"  {r['comparator']:13s} common={r['common']:2d} cl_only={r['cl_only']:2d} oth_only={r['oth_only']:2d} CL={r['cl_K']}({r['cl_nodes']}) OTH={r['oth_K']}({r['oth_nodes']})")
    print("\n=== INVERSE NON-NA (queue_offline) ===")
    for r in aux_res["inverse_non_na"]:
        print(f"  {r['method']:12s} {r['mode']:10s} goal={r['goal']} K={r['K']:>7s} nodes={float(r['checked_per_seed']):>10.1f}")
    print("\n=== EXACT 5-SEED MACRO MCC SD ===")
    for m, v in aux_res["exact_sd"].items():
        print(f"  {m:6s}: mean={v['mean']:.8f}, sd={v['sd']:.8f}")
    print("\n=== EMPTY/5 COUNTS ===")
    print(" ", aux_res["empty_counts"])
    print("\n=== T5 EXT7 SOURCES ===")
    print(" ", aux_res["t5_ext7_sources"])
    print("\n=== U5 SOURCES ===")
    print(" ", aux_res["u5_sources"])
    print("\n=== EFFICIENCY SUMMARY ===")
    for k, v in aux_res["eff_summary"].items():
        print(f"  {k:30s} tot={v['tot_sec']:9.2f} mean={v['mean_sec']:8.2f} max={v['max_sec']:8.4f}({v['max_ds']}) vram={v['max_vram_mib']:7.1f} rss={v['max_rss_mib']:7.1f}")


if __name__ == "__main__":
    main()
