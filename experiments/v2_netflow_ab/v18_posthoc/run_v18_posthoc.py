#!/usr/bin/env python3
"""V18 Pure-CPU Post-Hoc Diagnostics, Alignment Verification & Table 4(b) Compiler
for CausaLite (Paper 1) V2 Tuned-Only Official Results (240 cells = 8 methods x 6 DS x 5 seeds).

Strictly read-only on all V1/V2 source directories (`batch1_causalite_full/`,
`batch2_baselines_tuned/`, `final_v2_tables/`, `external data`).
Writes ONLY inside `experiments/v2_netflow_ab/v18_posthoc/`.
"""
from __future__ import annotations

import os, sys
from collections import defaultdict
import csv
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Fixed paths
REPO_NEXT = Path(__file__).resolve().parents[3]
AB_ROOT = REPO_NEXT / "experiments/v2_netflow_ab"
BATCH1_ROOT = AB_ROOT / "batch1_causalite_full"
BATCH2_ROOT = AB_ROOT / "batch2_baselines_tuned"
FINAL_V2 = AB_ROOT / "final_v2_tables"
OUT_ROOT = AB_ROOT / "v18_posthoc"
CACHE_DIR = OUT_ROOT / "cache"
MSTC_ROOT = Path(os.environ.get("MSTC_ROOT", ".causalite"))

TUNED_210_CSV = (
    Path(__file__).resolve().parents[3]
    / "experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C/final_paper_tables/tuned_cells_210.csv"
)
V1_TUNED_EFF_CSV = REPO_NEXT / "paper/P1/results/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/all8_tuned_efficiency_5seed.csv"
V1_P1_CODE = REPO_NEXT / "experiments/paper2_recon/causalite_p1_final/code"
V2_MANIFEST = BATCH1_ROOT / "data_v2/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json"
V2_P3_CACHE = Path(__file__).resolve().parents[3] / "experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1/cache"
V1_REVIEW_CELLS = MSTC_ROOT / "causalite_p1_final/review/cells/queue_offline"

sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(V1_P1_CODE))

import v18core  # noqa: E402
import p1_common as pc_v1  # noqa: E402
import review_tc6 as rev  # noqa: E402

CANONICAL_DS = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
V1_KEEP_DS = ("THEIA_E3", "CADETS_E3", "THEIA_E5", "CADETS_E5")
V2_UPG_DS = ("CLEARSCOPE_E3", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)

BASELINES_7 = ("VELOX", "ORTHRUS", "MAGIC", "KAIROS", "NODLINK", "FLASH", "THREATRACE")
BASELINES_7_PAPER_ORDER = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
RERUN_5 = ("VELOX", "FLASH", "ORTHRUS", "KAIROS", "NODLINK")
REUSED_2 = ("MAGIC", "THREATRACE")
METHODS_8 = ("11_k8", "T_VELOX", "T_ORTHRUS", "T_MAGIC", "T_KAIROS", "T_NODLINK", "T_FLASH", "T_THREATRACE")

METHOD_DISPLAY = {
    "11_k8": "CausaLite",
    "T_VELOX": "T-VELOX",
    "T_ORTHRUS": "T-ORTHRUS",
    "T_MAGIC": "T-MAGIC",
    "T_KAIROS": "T-KAIROS",
    "T_NODLINK": "T-NODLINK",
    "T_FLASH": "T-FLASH",
    "T_THREATRACE": "T-THREATRACE",
}
DS_PAPER = {
    "THEIA_E3": "E3-THEIA",
    "CADETS_E3": "E3-CADETS",
    "CLEARSCOPE_E3": "E3-CLEARSCOPE",
    "THEIA_E5": "E5-THEIA",
    "CADETS_E5": "E5-CADETS",
    "CLEARSCOPE_E5": "E5-CLEARSCOPE",
}
NTYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_delim(path: Path, rows: list[dict[str, Any]], *, delimiter: str = ",", fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter=delimiter, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("NA" if r.get(k) is None else r.get(k)) for k in cols})
    os.replace(tmp, path)


def mean_v(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def sd_v(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def scalar_mcc(tp: int, fp: int, n: int, p: int) -> float:
    fn = p - tp
    tn = n - p - fp
    d = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    return ((tp * tn - fp * fn) / math.sqrt(d)) if d > 0.0 else 0.0


def fmt_med(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def resolve_v1_tuned_path(rel: str) -> Path:
    for pref in ("experiments/p1/", "experiments/stage9g/"):
        if rel.startswith(pref):
            return MSTC_ROOT / rel[len(pref):]
    return Path(rel)


def provenance_tag(m: str, ds: str) -> str:
    if ds == "MACRO_6":
        if m == "11_k8":
            return "v2_batch1_causalite_merged_6ds"
        if m in ("T_MAGIC", "T_THREATRACE"):
            return "reused_byte_identical"
        return "v2_batch2_rerun_tuned_merged_6ds"
    if ds in V1_KEEP_DS:
        return "reused_v1_unaffected"
    if m == "11_k8":
        return "v2_batch1_causalite"
    if m in ("T_MAGIC", "T_THREATRACE"):
        return "reused_byte_identical"
    return "v2_batch2_rerun_tuned"


def load_v2_truth_for_dataset(ds: str) -> dict[str, Any]:
    """Load canonical truth for dataset `ds`.
    Uses V2 `benchmark_manifest.json` + V2 `P3` cache for CLEARSCOPE_E3/E5,
    and SHA256-verified canonical cache for the 4 unchanged datasets.
    """
    mf = json.loads(V2_MANIFEST.read_text(encoding="utf-8"))
    ds_mf = mf["datasets"][ds]
    if ds in V1_KEEP_DS:
        tr = pc_v1.load_canonical_truth(ds)
        assert int(tr["eval_universe"]) == int(ds_mf["eval_universe"])
        assert int(tr["n_gt_active"]) == int(ds_mf["n_gt_active"])
        uuids_arr = np.asarray(tr["uuids"], dtype="<U36")
        gt_mask = np.asarray(tr["gt_mask"], dtype=np.int8)
        subj_mask = np.asarray(tr["subject_mask"], dtype=np.int8)
        scen_mask = np.asarray(tr["scen_mask"], dtype=np.int32)
        scen_names = list(tr["scen_names"])
        scen_sizes = list(tr["scen_sizes"])
        scen_nsubject = list(tr["scen_nsubject"])
    else:
        cdir = V2_P3_CACHE / ds
        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        with np.load(cdir / "compact_test.npz") as te:
            te_uniq = np.unique(np.concatenate([te["src"], te["dst"]]))
        te_set = set(te_uniq.tolist())
        assert len(te_set) == int(ds_mf["eval_universe"])

        gt_nids = {int(x) for x in gt_info["gt_in_fused_test_nids"]}
        scen_names = sorted(Path(sn).stem for sn in gt_info["scenarios"].keys())
        scen_nids = {
            Path(sn).stem: {int(x) for x in sinfo["in_fused_test_nids"]}
            for sn, sinfo in gt_info["scenarios"].items()
        }

        records: list[tuple[str, str, int, int]] = []
        with gzip.open(cdir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
            hdr = fh.readline()
            if not hdr.startswith("index_id\t"):
                fh.seek(0)
            for line in fh:
                ps = line.rstrip("\n").split("\t")
                if len(ps) < 3:
                    continue
                nid = int(ps[0])
                if nid in te_set:
                    nt = int(ps[1])
                    u_s = ps[2].strip().upper()
                    sk = f"{NTYPE_ID_TO_NAME[nt]}:{ps[2]}"
                    records.append((sk, u_s, nid, nt))
        assert len(records) == len(te_set)
        records.sort(key=lambda x: x[0])
        h = hashlib.sha256()
        for r in records:
            h.update(r[0].encode("utf-8"))
            h.update(b"\n")
        assert h.hexdigest() == ds_mf["eval_universe_stable_keys_sha256"], f"SHA256 mismatch on V2 {ds}"

        uuids_arr = np.asarray([r[1] for r in records], dtype="<U36")
        nids = np.asarray([r[2] for r in records], dtype=np.int64)
        node_types = np.asarray([r[3] for r in records], dtype=np.int8)
        nid_to_pos = {int(n): i for i, n in enumerate(nids.tolist())}
        gt_mask = np.zeros(len(records), dtype=np.int8)
        for gn in gt_nids:
            gt_mask[nid_to_pos[gn]] = 1
        assert int(gt_mask.sum()) == int(ds_mf["n_gt_active"])

        scen_mask = np.zeros(len(records), dtype=np.int32)
        scen_sizes = []
        scen_nsubject = []
        for si, sn in enumerate(scen_names):
            sn_set = scen_nids[sn]
            scen_sizes.append(len(sn_set))
            ns_cnt = 0
            for gn in sn_set:
                pos = nid_to_pos[gn]
                scen_mask[pos] |= (1 << si)
                if int(node_types[pos]) == 0:
                    ns_cnt += 1
            scen_nsubject.append(ns_cnt)
        subj_mask = (node_types == 0).astype(np.int8)

    if ds == "CLEARSCOPE_E3":
        assert int(gt_mask.sum()) == 41, f"CLEARSCOPE_E3 GT != 41"
    elif ds == "CLEARSCOPE_E5":
        assert int(gt_mask.sum()) == 51, f"CLEARSCOPE_E5 GT != 51"

    # Build fast sorted-UUID lookup index (100% ASCII uppercase <S36)
    uuids_bytes = uuids_arr.astype("S36")
    sort_idx = np.argsort(uuids_bytes)
    sorted_ub = uuids_bytes[sort_idx]
    assert np.all(sorted_ub[1:] != sorted_ub[:-1]), f"Duplicate UUIDs in canonical truth {ds}!"

    u2p = {u: i for i, u in enumerate(uuids_arr.tolist())}
    eval_uuids = set(u2p.keys())
    gt_uuids = {uuids_arr[i].item() for i in np.flatnonzero(gt_mask).tolist()}
    scen_uuids = {
        sn: {uuids_arr[i].item() for i in np.flatnonzero((scen_mask & (1 << si)) != 0).tolist()}
        for si, sn in enumerate(scen_names)
    }
    return {
        "dataset": ds,
        "eval_universe": int(len(uuids_arr)),
        "n_gt_active": int(gt_mask.sum()),
        "n_scenarios": len(scen_names),
        "scen_names": scen_names,
        "scen_sizes": scen_sizes,
        "scen_nsubject": scen_nsubject,
        "uuids": uuids_arr,
        "uuids_bytes": uuids_bytes,
        "sorted_ub": sorted_ub,
        "sort_idx": sort_idx,
        "u2p": u2p,
        "eval_uuids": eval_uuids,
        "gt_uuids": gt_uuids,
        "scen_uuids": scen_uuids,
        "gt_mask": gt_mask,
        "subj_mask": subj_mask,
        "scen_mask": scen_mask,
    }


def _to_upper_s36(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized uppercase + strip conversion of UUID string array to S36."""
    if arr.dtype.kind == "U" and arr.dtype.itemsize <= 36 * 4:
        b = arr.astype("S36")
        v = b.view(np.uint8).reshape(len(b), 36)
        # Check if any whitespace exists
        if np.any(v == 32) or np.any(v == 9):
            return np.asarray([str(x).strip().upper() for x in arr.tolist()], dtype="S36")
        low = (v >= 97) & (v <= 122)
        if np.any(low):
            b = b.copy()
            v2 = b.view(np.uint8).reshape(len(b), 36)
            v2[low] -= 32
        return b
    return np.asarray([str(x).strip().upper() for x in arr.tolist()], dtype="S36")


def load_baseline_npz_vectorized(npz_path: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """Load baseline `node_preds.npz` onto full canonical `eval_universe` using exact
    original evaluation protocol (max score on duplicate UUIDs, uncovered/non-finite -> min_finite - 1.0)."""
    n = truth["eval_universe"]
    sorted_ub = truth["sorted_ub"]
    sort_idx = truth["sort_idx"]

    with np.load(npz_path, allow_pickle=True) as z:
        raw_u = np.asarray(z["node_uuid"])
        pred_raw = np.asarray(z["pred_binary"]).astype(bool)
        sc_raw = np.asarray(z["anomaly_score"], dtype=np.float64)
        thr = float(z["threshold_native"].item()) if "threshold_native" in z else float("nan")
        thr_m = str(z["threshold_method"].item()) if "threshold_method" in z else ""

    n_nonfinite_raw = int(np.sum(~np.isfinite(sc_raw)))
    ub = _to_upper_s36(raw_u)

    idx = np.searchsorted(sorted_ub, ub)
    in_bounds = idx < n
    matched = np.zeros(len(ub), dtype=bool)
    matched[in_bounds] = sorted_ub[idx[in_bounds]] == ub[in_bounds]

    m_pos = sort_idx[idx[matched]]
    m_pred = pred_raw[matched]
    m_sc = sc_raw[matched]

    pred_mask = np.zeros(n, dtype=bool)
    np.logical_or.at(pred_mask, m_pos, m_pred)

    scores = np.full(n, -np.inf, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    fin_m = np.isfinite(m_sc)
    if np.any(fin_m):
        np.maximum.at(scores, m_pos[fin_m], m_sc[fin_m])
        seen[m_pos[fin_m]] = True

    cov = int(seen.sum())
    if cov > 0:
        fill = float(np.min(scores[seen])) - 1.0
    else:
        fill = -1.0
    scores[~seen] = fill
    assert np.isfinite(scores).all(), f"Non-finite aligned scores in {npz_path}"

    # Verify direction: if any alerts emitted, check whether alerted scores are strictly >= non-alerted tail or check min alert score vs threshold
    return {
        "pred_mask": pred_mask,
        "scores": scores,
        "covered": cov,
        "n_nonfinite_raw": n_nonfinite_raw,
        "threshold_native": thr,
        "threshold_method": thr_m,
    }


def load_causalite_cell(ds: str, sd: int, truth: dict[str, Any]) -> dict[str, Any]:
    """Load CausaLite (`11_k8`) deduplicated emitted alerts & offline priority (`aq_score`)."""
    eval_u = truth["eval_uuids"]
    u2p = truth["u2p"]
    gt_mask = truth["gt_mask"]

    if ds in V1_KEEP_DS:
        a_map, c_map, _ = pc_v1.load_11k8_cell(ds, sd, eval_u)
        uids = sorted(a_map.keys())
        priorities = np.asarray([float(c_map[u]) for u in uids], dtype=np.float64)
        positions = np.asarray([u2p[u] for u in uids], dtype=np.int64)
        labels = gt_mask[positions].astype(np.int8)
        # Cross-check V1 ch3_ablation_v2.csv for ADP/MCC reference
        return {
            "uids": np.asarray(uids, dtype="<U36"),
            "priorities": priorities,
            "positions": positions,
            "labels": labels,
        }
    else:
        p = BATCH1_ROOT / f"results_ch3/{ds}_s{sd}/11_k8_alerts_s{sd}.json"
        al_list = json.loads(p.read_text(encoding="utf-8"))
        uids = []
        pri = []
        seen = set()
        for item in al_list:
            u = str(item["uuid"]).strip().upper()
            assert u in eval_u, f"Alert outside eval_universe: {ds} S{sd} {u}"
            assert u not in seen, f"Duplicate alert in {p}: {u}"
            seen.add(u)
            uids.append(u)
            pri.append(float(item["aq_score"]))
        positions = np.asarray([u2p[u] for u in uids], dtype=np.int64)
        labels = gt_mask[positions].astype(np.int8)
        # Verify is_gt flag parity
        for item, lb in zip(al_list, labels.tolist()):
            assert int(item["is_gt"]) == lb, f"is_gt mismatch in {p}"
        return {
            "uids": np.asarray(uids, dtype="<U36"),
            "priorities": np.asarray(pri, dtype=np.float64),
            "positions": positions,
            "labels": labels,
        }


def compile_table4b_overhead() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Step 2: Synchronize Table 4(b) 6-dataset resource overhead (CausaLite V2 + 7 Tuned baselines)."""
    # 1. CausaLite V2 Seed 0 from batch1 tab4_overhead_v2.csv & speed_v1_bench_runs_v2.csv
    t4_cl_rows = read_csv(BATCH1_ROOT / "tables/tab4_overhead_v2.csv")
    t4_cl_by_ds = {r["dataset"]: r for r in t4_cl_rows}
    sp_dep = {
        r["dataset"]: r
        for r in read_csv(BATCH1_ROOT / "tables/speed_v1_bench_runs_v2.csv")
        if r["mode"] == "Deploy"
    }

    per_ds_rows: list[dict[str, Any]] = []
    for ds in CANONICAL_DS:
        r = t4_cl_by_ds[ds]
        sp = sp_dep[ds]
        per_ds_rows.append({
            "method": "11_k8",
            "display": "CausaLite",
            "dataset": ds,
            "timing_source": "v2_batch1_s0_isolated" if ds in V2_UPG_DS else "v1_unaffected_s0_isolated",
            "n_seeds": 1,
            "train_sec": round(float(r["V2_Train_s"]), 3),
            "val_sec": round(float(r["V2_Val_total_s"]), 3),
            "infer_sec": round(float(r["V2_Infer_s"]), 3),
            "total_sec": round(float(r["V2_Total_s"]), 3),
            "peak_ram_mib": round(float(r["V2_RAM_MiB"]), 2),
            "peak_vram_mib": round(float(r["V2_VRAM_MiB"]), 2),
            "peak_vram_smi_mib": round(float(sp["peak_vram_smi_mb"]), 1),
            "vram_metric_tool": "PyTorch_peak_allocated",
        })

    # 2. 7 Tuned external baselines (5-seed means per dataset; forced Batch 2 override for 5 rerun baselines on CS E3/E5)
    v1_eff = read_csv(V1_TUNED_EFF_CSV)
    v1_eff_cell: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in v1_eff:
        if r["method"] in BASELINES_7 and r["seed"] in ("0", "1", "2", "3", "4"):
            v1_eff_cell[(r["method"], r["dataset"], int(r["seed"]))] = r

    for bl in BASELINES_7_PAPER_ORDER:
        mk = f"T_{bl}"
        for ds in CANONICAL_DS:
            tr_l, va_l, inf_l, tot_l, ram_l, vram_l = [], [], [], [], [], []
            is_v2_rerun = (bl in RERUN_5) and (ds in V2_UPG_DS)
            for sd in SEEDS:
                if is_v2_rerun:
                    cdir = BATCH2_ROOT / f"cells/{bl}_{ds}_S{sd}"
                    tel = json.loads((cdir / "phase_telemetry.json").read_text(encoding="utf-8"))
                    res = json.loads((cdir / "resources.json").read_text(encoding="utf-8"))
                    tr_l.append(float(tel["task_times_s"]["time_training"]))
                    va_l.append(float(tel["training"]["val_selection_total_wall_s"]))
                    inf_l.append(float(tel["inference"]["test_selected"]["wall_s"]))
                    tot_l.append(float(res["wall_sec"]))
                    ram_l.append(float(res["peak_rss_mib"]))
                    vram_l.append(float(res["peak_vram_mib"]))
                else:
                    rc = v1_eff_cell[(bl, ds, sd)]
                    tr_l.append(float(rc["train_sec"]))
                    va_l.append(float(rc["val_sec"]))
                    inf_l.append(float(rc["test_infer_sec"]))
                    tot_l.append(float(rc["wall_sec"]))
                    ram_l.append(float(rc["peak_rss_mib"]))
                    vram_l.append(float(rc["peak_vram_mib"]))

            if is_v2_rerun:
                tsrc = "v2_batch2_rerun_5seed"
            elif bl in REUSED_2:
                tsrc = "reused_v1_timing"
            else:
                tsrc = "reused_v1_unaffected_5seed"

            per_ds_rows.append({
                "method": mk,
                "display": METHOD_DISPLAY[mk],
                "dataset": ds,
                "timing_source": tsrc,
                "n_seeds": 5,
                "train_sec": round(mean_v(tr_l), 3),
                "val_sec": round(mean_v(va_l), 3),
                "infer_sec": round(mean_v(inf_l), 3),
                "total_sec": round(mean_v(tot_l), 3),
                "peak_ram_mib": round(max(ram_l), 2),
                "peak_vram_mib": round(max(vram_l), 2),
                "peak_vram_smi_mib": round(max(vram_l), 2),
                "vram_metric_tool": "nvidia_smi_peak",
            })

    # Aggregate 6-dataset Table 4(b)
    by_m = defaultdict(list)
    for r in per_ds_rows:
        by_m[r["method"]].append(r)

    summary_rows: list[dict[str, Any]] = []
    # CausaLite first, then 7 Tuned baselines in paper order
    order_t4b = ["11_k8"] + [f"T_{bl}" for bl in BASELINES_7_PAPER_ORDER]
    for mk in order_t4b:
        rs = by_m[mk]
        assert len(rs) == 6
        tr_sum = sum(r["train_sec"] for r in rs)
        va_sum = sum(r["val_sec"] for r in rs)
        inf_sum = sum(r["infer_sec"] for r in rs)
        tot_sum = sum(r["total_sec"] for r in rs)
        peak_ram = max(r["peak_ram_mib"] for r in rs)
        peak_vram = max(r["peak_vram_mib"] for r in rs)
        peak_vram_smi = max(r["peak_vram_smi_mib"] for r in rs)

        if mk == "11_k8":
            tsrc = "v2_batch1_s0_merged_6ds"
            seed_scope = "Seed 0 isolated (1 seed)"
            vram_tool = "PyTorch peak allocated (nvidia-smi peak=904.0 MiB)"
            t_note = "Total=Train+Val(incl. 198.6s one-time offline prep)+Infer; exact Seed 0 isolated Deploy timing."
        elif mk in ("T_MAGIC", "T_THREATRACE"):
            tsrc = "reused_v1_timing"
            seed_scope = "5-seed mean per dataset (sum across 6 DS; peak across 30 runs)"
            vram_tool = "nvidia-smi peak"
            t_note = "reused_v1_timing (byte-identical inputs in V2; not re-timed); Total=end-to-end wall_sec (incl. graph/feat/export, != Train+Val+Infer)."
        else:
            tsrc = "v2_batch2_rerun_cs_plus_v1_4ds"
            seed_scope = "5-seed mean per dataset (sum across 6 DS; peak across 30 runs)"
            vram_tool = "nvidia-smi peak"
            t_note = "CLEARSCOPE_E3/E5 from V2 Batch 2 phase_telemetry/resources, 4 unchanged DS from V1 logs; Total=end-to-end wall_sec (incl. graph/feat/export, != Train+Val+Infer)."

        summary_rows.append({
            "method": mk,
            "display": METHOD_DISPLAY[mk],
            "timing_source": tsrc,
            "seed_scope": seed_scope,
            "Train_s": round(tr_sum, 3),
            "Val_s": round(va_sum, 3),
            "Infer_s": round(inf_sum, 3),
            "Total_s": round(tot_sum, 3),
            "Total_equals_sum3": "YES" if abs(tot_sum - (tr_sum + va_sum + inf_sum)) < 0.05 else "NO",
            "Peak_RAM_MiB": round(peak_ram, 2),
            "Peak_VRAM_MiB": round(peak_vram, 2),
            "Peak_VRAM_smi_MiB": round(peak_vram_smi, 1),
            "vram_metric_tool": vram_tool,
            "notes": t_note,
        })

    return summary_rows, per_ds_rows


def main() -> None:
    t0 = perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Load benchmark reference tables (ZERO-DIFF alignment target)
    ref_t2 = {(r["scope"], r["method"]): r for r in read_csv(FINAL_V2 / "table2_main_tuned_v2.csv")}
    ref_cl6 = {r["dataset"]: r for r in read_csv(FINAL_V2 / "causalite_6ds_full_metrics_v2.csv")}
    ref_ch3 = {
        (r["dataset"], int(r["seed"])): r
        for r in read_csv(BATCH1_ROOT / "tables/ch3_ablation_v2.csv")
        if r["method"] == "11_k8"
    }
    ref_t210 = {
        (r["method"], r["dataset"], int(r["seed"])): r
        for r in read_csv(TUNED_210_CSV)
    }
    assert len(ref_t210) == 210, f"Expected 210 rows in tuned_cells_210.csv, got {len(ref_t210)}"
    assert len(ref_ch3) == 30, f"Expected 30 rows for 11_k8 in ch3_ablation_v2.csv, got {len(ref_ch3)}"

    # Accumulators
    per_cell_rows: list[dict[str, Any]] = []
    # For native table verification & means table
    cell_native: dict[tuple[str, str, int], dict[str, Any]] = {}
    # For Table 6 & budget summaries
    cell_atB: dict[tuple[str, str, int], dict[str, Any]] = {}
    cell_at30: dict[tuple[str, str, int], dict[str, Any]] = {}
    cell_at10: dict[tuple[str, str, int], dict[str, Any]] = {}
    cell_at50: dict[tuple[str, str, int], dict[str, Any]] = {}
    cell_oracle: dict[tuple[str, str, int], dict[str, Any]] = {}
    cell_q50: dict[tuple[str, str, int], tuple[int, int]] = {}
    # Best-of-7 per cell
    ext_best_atB: dict[tuple[str, int], dict[str, Any]] = {}
    ext_best_at30: dict[tuple[str, int], dict[str, Any]] = {}
    ext_best_oracle: dict[tuple[str, int], dict[str, Any]] = {}
    # Pair check accumulators: by (scope, bl) where scope is dataset or ALL_6DS
    pair_counts_agg: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: dict(common=0, c_less=0, b_less=0, unresolved=0, c_only=0, b_only=0)
    )
    pair_ahead_L_c: dict[tuple[str, str], list[int]] = defaultdict(list)
    pair_ahead_U_c: dict[tuple[str, str], list[int]] = defaultdict(list)
    pair_ahead_L_b: dict[tuple[str, str], list[int]] = defaultdict(list)
    pair_ahead_U_b: dict[tuple[str, str], list[int]] = defaultdict(list)

    # Review_tc6 summaries for Fig 5 V2 Alert-Prefix PR/FROC curves
    rev_qoff: dict[str, dict[tuple[str, int], Any]] = defaultdict(dict)

    oracle_ref_max_diff = 0.0
    nonfinite_log: list[str] = []

    print("[STEP 1] Single-read, single-sort scan across 6 datasets x 5 seeds x 8 methods (240 cells)...", flush=True)
    for ds in CANONICAL_DS:
        t_ds = perf_counter()
        truth = load_v2_truth_for_dataset(ds)
        n_eval = truth["eval_universe"]
        n_gt = truth["n_gt_active"]
        n_neg = n_eval - n_gt
        gt_mask = truth["gt_mask"]
        subj_mask = truth["subj_mask"]
        scen_mask = truth["scen_mask"]
        scen_names = truth["scen_names"]
        scen_sizes = truth["scen_sizes"]
        scen_nsubject = truth["scen_nsubject"]
        uuids_arr = truth["uuids"]

        # Load CausaLite 11_k8 for all 5 seeds of this dataset
        cl_by_sd: dict[int, dict[str, Any]] = {}
        cl_qstat_by_sd: dict[int, dict[str, Any]] = {}
        for sd in SEEDS:
            cl = load_causalite_cell(ds, sd, truth)
            qstat = v18core.queue_stats(cl["uids"], cl["priorities"], cl["labels"], limits=(10, 30, 50), k=50)
            tp_c, fp_c = qstat["native"]
            fn_c = n_gt - tp_c
            tn_c = n_eval - n_gt - fp_c
            ref_r = ref_ch3[(ds, sd)]
            assert tp_c == int(ref_r["TP"]) and fp_c == int(ref_r["FP"]), (
                f"11_k8 native mismatch {ds} S{sd}: got {tp_c}/{fp_c} vs ch3 {ref_r['TP']}/{ref_r['FP']}"
            )
            # Compute scenario hits directly from positions
            pos_tp = cl["positions"][cl["labels"] == 1]
            sm_tp = scen_mask[pos_tp]
            hits_c = sum(1 for si in range(len(scen_names)) if np.any((sm_tp & (1 << si)) != 0))
            assert hits_c == int(ref_r["n_scenarios_detected"]), f"11_k8 hits mismatch {ds} S{sd}"
            prec_c = tp_c / float(tp_c + fp_c) if (tp_c + fp_c) else 0.0
            rec_c = tp_c / float(n_gt)
            f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) else 0.0
            mcc_c = scalar_mcc(tp_c, fp_c, n_eval, n_gt)
            assert abs(mcc_c - float(ref_r["MCC"])) < 2e-6, f"11_k8 MCC mismatch {ds} S{sd}"

            # Verify V1 tie-blocks match review/cells/queue_offline/11_k8 on unchanged datasets!
            rev_sum = rev.summarize(
                cl["priorities"], cl["labels"], subj_mask[cl["positions"]], scen_mask[cl["positions"]],
                scen_names, scen_sizes, scen_nsubject, ordered=False,
            )
            if ds in V1_KEEP_DS:
                v1_rev_p = V1_REVIEW_CELLS / f"11_k8/{ds}_S{sd}.json"
                if v1_rev_p.exists():
                    v1_rev = json.loads(v1_rev_p.read_text(encoding="utf-8"))
                    assert rev_sum["n"] == v1_rev["n"] and rev_sum["positive"] == v1_rev["positive"], (
                        f"11_k8 V1 queue tie-block drift on {ds} S{sd}!"
                    )
            rev_qoff["11_k8"][(ds, sd)] = rev.prep(rev_sum)

            cl_by_sd[sd] = {
                "TP": tp_c, "FP": fp_c, "FN": fn_c, "TN": tn_c,
                "Precision": prec_c, "Recall": rec_c, "F1": f1_c, "MCC": mcc_c,
                "ADP": float(ref_r["adp_fixed_bg_pidsmaker"]),
                "ADP_tie_safe": float(ref_r["adp_fixed_bg_tie_safe"]),
                "Hits": hits_c,
            }
            cl_qstat_by_sd[sd] = qstat
            cell_native[("11_k8", ds, sd)] = cl_by_sd[sd]
            cell_atB[("11_k8", ds, sd)] = dict(tp=tp_c, fp=fp_c, cut=None)
            cell_at10[("11_k8", ds, sd)] = qstat["at"][10]
            cell_at30[("11_k8", ds, sd)] = qstat["at"][30]
            cell_at50[("11_k8", ds, sd)] = qstat["at"][50]
            cell_q50[("11_k8", ds, sd)] = qstat["topk_tp"]

            per_cell_rows.append({
                "row_type": "causalite",
                "dataset": ds, "seed": sd, "method": "11_k8", "display": "CausaLite",
                "provenance_tag": provenance_tag("11_k8", ds),
                "eval_universe": n_eval, "n_gt_active": n_gt, "n_scenarios_total": len(scen_names),
                "native_TP": tp_c, "native_FP": fp_c, "native_FN": fn_c, "native_TN": tn_c,
                "native_Precision": round(prec_c, 6), "native_Recall": round(rec_c, 6),
                "native_F1": round(f1_c, 6), "native_MCC": round(mcc_c, 6),
                "native_ADP": round(float(ref_r["adp_fixed_bg_pidsmaker"]), 6),
                "native_ADP_tie_safe": round(float(ref_r["adp_fixed_bg_tie_safe"]), 6),
                "native_Hits": hits_c, "native_threshold": "NA",
                "B_causalite_FP": fp_c,
                "atB_TP": tp_c, "atB_FP": fp_c, "atB_cut": "NA",
                "atB_best_baselines": "NA", "atB_outcome_vs_C": "REF",
                "at10_TP": qstat["at"][10]["tp"], "at10_FP": qstat["at"][10]["fp"],
                "at10_cut": "NA" if qstat["at"][10]["cut"] is None else round(float(qstat["at"][10]["cut"]), 6),
                "at30_TP": qstat["at"][30]["tp"], "at30_FP": qstat["at"][30]["fp"],
                "at30_cut": "NA" if qstat["at"][30]["cut"] is None else round(float(qstat["at"][30]["cut"]), 6),
                "at30_best_baselines": "NA",
                "at50_TP": qstat["at"][50]["tp"], "at50_FP": qstat["at"][50]["fp"],
                "at50_cut": "NA" if qstat["at"][50]["cut"] is None else round(float(qstat["at"][50]["cut"]), 6),
                "oracle_TP": "NA", "oracle_FP": "NA", "oracle_cut": "NA", "oracle_MCC": "NA",
                "oracle_best_baselines": "NA",
                "q50_tp_lo": qstat["topk_tp"][0], "q50_tp_hi": qstat["topk_tp"][1],
                "pair_common": "NA", "pair_c_less": "NA", "pair_b_less": "NA",
                "pair_unresolved": "NA", "pair_c_only": "NA", "pair_b_only": "NA",
            })

        # Now scan all 7 external Tuned baselines x 5 seeds (single read, single full-universe sort!)
        for bl in BASELINES_7:
            mk = f"T_{bl}"
            for sd in SEEDS:
                is_b2 = (bl in RERUN_5) and (ds in V2_UPG_DS)
                if is_b2:
                    cdir = BATCH2_ROOT / f"cells/{bl}_{ds}_S{sd}"
                    npz_p = cdir / "node_preds.npz"
                    ev_ref = json.loads((cdir / "unified_eval.json").read_text(encoding="utf-8"))
                else:
                    ev_ref = ref_t210[(bl, ds, sd)]
                    npz_p = resolve_v1_tuned_path(ev_ref["source_artifact"])

                vec = load_baseline_npz_vectorized(npz_p, truth)
                if vec["n_nonfinite_raw"] > 0:
                    nonfinite_log.append(f"{mk}_{ds}_S{sd}:raw_nonfinite={vec['n_nonfinite_raw']}")

                pm = vec["pred_mask"]
                scores = vec["scores"]
                tp_b = int(np.sum(pm & (gt_mask == 1)))
                fp_b = int(np.sum(pm & (gt_mask == 0)))
                fn_b = n_gt - tp_b
                tn_b = n_eval - n_gt - fp_b
                assert tp_b == int(ev_ref["TP"]) and fp_b == int(ev_ref["FP"]), (
                    f"Baseline native TP/FP mismatch {mk} {ds} S{sd}: got {tp_b}/{fp_b} vs ref {ev_ref['TP']}/{ev_ref['FP']}"
                )
                assert int(ev_ref["eval_universe"]) == n_eval and int(ev_ref["n_gt_active"]) == n_gt

                pos_tp_b = np.flatnonzero(pm & (gt_mask == 1))
                sm_tp_b = scen_mask[pos_tp_b]
                hits_b = sum(1 for si in range(len(scen_names)) if np.any((sm_tp_b & (1 << si)) != 0))
                assert hits_b == int(ev_ref["n_scenarios_detected"]), f"Hits mismatch {mk} {ds} S{sd}"

                prec_b = tp_b / float(tp_b + fp_b) if (tp_b + fp_b) else 0.0
                rec_b = tp_b / float(n_gt)
                f1_b = (2.0 * prec_b * rec_b / (prec_b + rec_b)) if (prec_b + rec_b) else 0.0
                mcc_b = scalar_mcc(tp_b, fp_b, n_eval, n_gt)
                assert abs(mcc_b - float(ev_ref["MCC"])) < 2e-6, f"MCC mismatch {mk} {ds} S{sd}"

                B = cl_by_sd[sd]["FP"]
                TP_C = cl_by_sd[sd]["TP"]

                # SINGLE FULL-UNIVERSE SORT via v18core.scan_scores!
                scan = v18core.scan_scores(scores, gt_mask, [B, 10, 30, 50], mode="full", P=n_gt, N=n_neg)
                ora = scan["oracle"]
                assert ora is not None
                ref_ora = float(ev_ref["oracle_mcc"])
                oracle_ref_max_diff = max(oracle_ref_max_diff, abs(ora["mcc"] - ref_ora))
                assert abs(ora["mcc"] - ref_ora) < 2e-5, (
                    f"Oracle MCC mismatch {mk} {ds} S{sd}: v18core={ora['mcc']:.6f} vs ref={ref_ora:.6f}"
                )

                # Emitted alerts queue_stats & pair_counts
                em_idx = np.flatnonzero(pm)
                b_qstat = v18core.queue_stats(
                    uuids_arr[em_idx], scores[em_idx], gt_mask[em_idx], limits=(10, 30, 50), k=50
                )
                assert b_qstat["native"] == (tp_b, fp_b), f"queue_stats native mismatch {mk} {ds} S{sd}"
                pc_res = v18core.pair_counts(cl_qstat_by_sd[sd], b_qstat)

                # Collect ahead-FP intervals for all common TPs
                c_ah = cl_qstat_by_sd[sd]["ahead"]
                b_ah = b_qstat["ahead"]
                common_uids = c_ah.keys() & b_ah.keys()
                assert len(common_uids) == pc_res["common"]
                for scope_k in (ds, "ALL_6DS"):
                    agg = pair_counts_agg[(scope_k, mk)]
                    for k_pc in ("common", "c_less", "b_less", "unresolved", "c_only", "b_only"):
                        agg[k_pc] += int(pc_res[k_pc])
                    for uid_k in common_uids:
                        pair_ahead_L_c[(scope_k, mk)].append(c_ah[uid_k][0])
                        pair_ahead_U_c[(scope_k, mk)].append(c_ah[uid_k][1])
                        pair_ahead_L_b[(scope_k, mk)].append(b_ah[uid_k][0])
                        pair_ahead_U_b[(scope_k, mk)].append(b_ah[uid_k][1])

                # Alert-prefix curve summary for Fig 5 V2
                rev_sum_b = rev.summarize(
                    scores[em_idx], gt_mask[em_idx], subj_mask[em_idx], scen_mask[em_idx],
                    scen_names, scen_sizes, scen_nsubject, ordered=False,
                )
                rev_qoff[mk][(ds, sd)] = rev.prep(rev_sum_b)

                cell_native[(mk, ds, sd)] = {
                    "TP": tp_b, "FP": fp_b, "FN": fn_b, "TN": tn_b,
                    "Precision": prec_b, "Recall": rec_b, "F1": f1_b, "MCC": mcc_b,
                    "ADP": float(ev_ref["adp_pidsmaker"]),
                    "ADP_tie_safe": float(ev_ref["adp_tie_safe"]),
                    "Hits": hits_b,
                }
                cell_atB[(mk, ds, sd)] = scan["at"][B]
                cell_at10[(mk, ds, sd)] = scan["at"][10]
                cell_at30[(mk, ds, sd)] = scan["at"][30]
                cell_at50[(mk, ds, sd)] = scan["at"][50]
                cell_oracle[(mk, ds, sd)] = ora
                cell_q50[(mk, ds, sd)] = b_qstat["topk_tp"]

                atB_tp = scan["at"][B]["tp"]
                out_c = "C_WIN" if TP_C > atB_tp else ("TIE" if TP_C == atB_tp else "C_LOSS")
                per_cell_rows.append({
                    "row_type": "baseline",
                    "dataset": ds, "seed": sd, "method": mk, "display": METHOD_DISPLAY[mk],
                    "provenance_tag": provenance_tag(mk, ds),
                    "eval_universe": n_eval, "n_gt_active": n_gt, "n_scenarios_total": len(scen_names),
                    "native_TP": tp_b, "native_FP": fp_b, "native_FN": fn_b, "native_TN": tn_b,
                    "native_Precision": round(prec_b, 6), "native_Recall": round(rec_b, 6),
                    "native_F1": round(f1_b, 6), "native_MCC": round(mcc_b, 6),
                    "native_ADP": round(float(ev_ref["adp_pidsmaker"]), 6),
                    "native_ADP_tie_safe": round(float(ev_ref["adp_tie_safe"]), 6),
                    "native_Hits": hits_b,
                    "native_threshold": "NA" if math.isnan(vec["threshold_native"]) else round(vec["threshold_native"], 6),
                    "B_causalite_FP": B,
                    "atB_TP": atB_tp, "atB_FP": scan["at"][B]["fp"],
                    "atB_cut": "NA" if scan["at"][B]["cut"] is None else round(float(scan["at"][B]["cut"]), 6),
                    "atB_best_baselines": "NA", "atB_outcome_vs_C": out_c,
                    "at10_TP": scan["at"][10]["tp"], "at10_FP": scan["at"][10]["fp"],
                    "at10_cut": "NA" if scan["at"][10]["cut"] is None else round(float(scan["at"][10]["cut"]), 6),
                    "at30_TP": scan["at"][30]["tp"], "at30_FP": scan["at"][30]["fp"],
                    "at30_cut": "NA" if scan["at"][30]["cut"] is None else round(float(scan["at"][30]["cut"]), 6),
                    "at30_best_baselines": "NA",
                    "at50_TP": scan["at"][50]["tp"], "at50_FP": scan["at"][50]["fp"],
                    "at50_cut": "NA" if scan["at"][50]["cut"] is None else round(float(scan["at"][50]["cut"]), 6),
                    "oracle_TP": ora["tp"], "oracle_FP": ora["fp"],
                    "oracle_cut": "NA" if ora["cut"] is None else round(float(ora["cut"]), 6),
                    "oracle_MCC": round(float(ora["mcc"]), 6),
                    "oracle_best_baselines": "NA",
                    "q50_tp_lo": b_qstat["topk_tp"][0], "q50_tp_hi": b_qstat["topk_tp"][1],
                    "pair_common": pc_res["common"], "pair_c_less": pc_res["c_less"],
                    "pair_b_less": pc_res["b_less"], "pair_unresolved": pc_res["unresolved"],
                    "pair_c_only": pc_res["c_only"], "pair_b_only": pc_res["b_only"],
                })
                del pm, scores, vec

        # Compute per-cell post-hoc best-of-7 external baselines (pick best per cell FIRST!)
        for sd in SEEDS:
            B = cl_by_sd[sd]["FP"]
            TP_C = cl_by_sd[sd]["TP"]

            def _best_cap(cap_dict: dict[tuple[str, str, int], dict[str, Any]]) -> tuple[int, int, list[str]]:
                max_tp = max(cap_dict[(f"T_{bl}", ds, sd)]["tp"] for bl in BASELINES_7)
                tied_bl = [f"T-{bl}" for bl in BASELINES_7 if cap_dict[(f"T_{bl}", ds, sd)]["tp"] == max_tp]
                min_fp = min(cap_dict[(f"T_{bl}", ds, sd)]["fp"] for bl in BASELINES_7 if cap_dict[(f"T_{bl}", ds, sd)]["tp"] == max_tp)
                return max_tp, min_fp, tied_bl

            b_tp, b_fp, b_names = _best_cap(cell_atB)
            c10_tp, c10_fp, _ = _best_cap(cell_at10)
            c30_tp, c30_fp, c30_names = _best_cap(cell_at30)
            c50_tp, c50_fp, _ = _best_cap(cell_at50)

            max_omcc = max(cell_oracle[(f"T_{bl}", ds, sd)]["mcc"] for bl in BASELINES_7)
            ora_names = [
                f"T-{bl}" for bl in BASELINES_7
                if abs(cell_oracle[(f"T_{bl}", ds, sd)]["mcc"] - max_omcc) < 1e-12
            ]
            ora_ref_bl = next(bl for bl in BASELINES_7 if abs(cell_oracle[(f"T_{bl}", ds, sd)]["mcc"] - max_omcc) < 1e-12)
            ora_best_rec = cell_oracle[(f"T_{ora_ref_bl}", ds, sd)]

            out_best = "C_WIN" if TP_C > b_tp else ("TIE" if TP_C == b_tp else "C_LOSS")
            ext_best_atB[(ds, sd)] = dict(tp=b_tp, fp=b_fp, names=b_names, outcome=out_best)
            ext_best_at30[(ds, sd)] = dict(tp=c30_tp, fp=c30_fp, names=c30_names)
            ext_best_oracle[(ds, sd)] = dict(mcc=max_omcc, tp=ora_best_rec["tp"], fp=ora_best_rec["fp"], names=ora_names)

            per_cell_rows.append({
                "row_type": "ext_best_of_7",
                "dataset": ds, "seed": sd, "method": "EXT_BEST_OF_7", "display": "Best-of-7 Tuned (Post-Hoc)",
                "provenance_tag": "posthoc_cellwise_best_of_7",
                "eval_universe": n_eval, "n_gt_active": n_gt, "n_scenarios_total": len(scen_names),
                "native_TP": "NA", "native_FP": "NA", "native_FN": "NA", "native_TN": "NA",
                "native_Precision": "NA", "native_Recall": "NA",
                "native_F1": "NA", "native_MCC": "NA",
                "native_ADP": "NA", "native_ADP_tie_safe": "NA",
                "native_Hits": "NA", "native_threshold": "NA",
                "B_causalite_FP": B,
                "atB_TP": b_tp, "atB_FP": b_fp, "atB_cut": "NA",
                "atB_best_baselines": "|".join(b_names), "atB_outcome_vs_C": out_best,
                "at10_TP": c10_tp, "at10_FP": c10_fp, "at10_cut": "NA",
                "at30_TP": c30_tp, "at30_FP": c30_fp, "at30_cut": "NA",
                "at30_best_baselines": "|".join(c30_names),
                "at50_TP": c50_tp, "at50_FP": c50_fp, "at50_cut": "NA",
                "oracle_TP": ora_best_rec["tp"], "oracle_FP": ora_best_rec["fp"], "oracle_cut": "NA",
                "oracle_MCC": round(float(max_omcc), 6),
                "oracle_best_baselines": "|".join(ora_names),
                "q50_tp_lo": "NA", "q50_tp_hi": "NA",
                "pair_common": "NA", "pair_c_less": "NA", "pair_b_less": "NA",
                "pair_unresolved": "NA", "pair_c_only": "NA", "pair_b_only": "NA",
            })

        del truth
        gc.collect()
        print(f"  [DONE {ds:13s}] 40 cells verified & scanned in {perf_counter() - t_ds:.1f}s", flush=True)

    # =========================================================================
    # HARD GATE 1: Zero-Discrepancy Verification vs final_v2_tables/table2_main_tuned_v2.csv
    #              and causalite_6ds_full_metrics_v2.csv
    # =========================================================================
    t2_means_rows: list[dict[str, Any]] = []
    for scope in (*CANONICAL_DS, "MACRO_6"):
        for mk in METHODS_8:
            ref_r = ref_t2[(scope, mk)]
            if scope == "MACRO_6":
                rs = [cell_native[(mk, ds, sd)] for ds in CANONICAL_DS for sd in SEEDS]
                seed_tp = [sum(cell_native[(mk, ds, sd)]["TP"] for ds in CANONICAL_DS) for sd in SEEDS]
                seed_fp = [sum(cell_native[(mk, ds, sd)]["FP"] for ds in CANONICAL_DS) for sd in SEEDS]
                seed_fn = [sum(cell_native[(mk, ds, sd)]["FN"] for ds in CANONICAL_DS) for sd in SEEDS]
                seed_p = [mean_v([cell_native[(mk, ds, sd)]["Precision"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_r = [mean_v([cell_native[(mk, ds, sd)]["Recall"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_f1 = [mean_v([cell_native[(mk, ds, sd)]["F1"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_mcc = [mean_v([cell_native[(mk, ds, sd)]["MCC"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_adp = [mean_v([cell_native[(mk, ds, sd)]["ADP"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_ts = [mean_v([cell_native[(mk, ds, sd)]["ADP_tie_safe"] for ds in CANONICAL_DS]) for sd in SEEDS]
                seed_hits = [sum(cell_native[(mk, ds, sd)]["Hits"] for ds in CANONICAL_DS) for sd in SEEDS]
                hits_tot_per_seed = 12
                tp_sum = sum(seed_tp)
                fp_sum = sum(seed_fp)
                fn_sum = sum(seed_fn)
                hits_sum = sum(seed_hits)
                tp_mu, tp_sd = mean_v(seed_tp), sd_v(seed_tp)
                fp_mu, fp_sd = mean_v(seed_fp), sd_v(seed_fp)
                fn_mu = mean_v(seed_fn)
                al_mu, al_sd = mean_v([a + b for a, b in zip(seed_tp, seed_fp)]), sd_v([a + b for a, b in zip(seed_tp, seed_fp)])
                p_mu, p_sd = mean_v(seed_p), sd_v(seed_p)
                r_mu, r_sd = mean_v(seed_r), sd_v(seed_r)
                f1_mu, f1_sd = mean_v(seed_f1), sd_v(seed_f1)
                mcc_mu, mcc_sd = mean_v(seed_mcc), sd_v(seed_mcc)
                adp_mu, adp_sd = mean_v(seed_adp), sd_v(seed_adp)
                ts_mu = mean_v(seed_ts)
                h_mu, h_sd = mean_v(seed_hits), sd_v(seed_hits)
            else:
                ds = scope
                rs = [cell_native[(mk, ds, sd)] for sd in SEEDS]
                tp_l = [x["TP"] for x in rs]
                fp_l = [x["FP"] for x in rs]
                fn_l = [x["FN"] for x in rs]
                hits_l = [x["Hits"] for x in rs]
                hits_tot_per_seed = int(ref_r["Hits_total"]) // 5
                tp_sum, fp_sum, fn_sum, hits_sum = sum(tp_l), sum(fp_l), sum(fn_l), sum(hits_l)
                tp_mu, tp_sd = mean_v(tp_l), sd_v(tp_l)
                fp_mu, fp_sd = mean_v(fp_l), sd_v(fp_l)
                fn_mu = mean_v(fn_l)
                al_mu, al_sd = mean_v([a + b for a, b in zip(tp_l, fp_l)]), sd_v([a + b for a, b in zip(tp_l, fp_l)])
                p_mu, p_sd = mean_v([x["Precision"] for x in rs]), sd_v([x["Precision"] for x in rs])
                r_mu, r_sd = mean_v([x["Recall"] for x in rs]), sd_v([x["Recall"] for x in rs])
                f1_mu, f1_sd = mean_v([x["F1"] for x in rs]), sd_v([x["F1"] for x in rs])
                mcc_mu, mcc_sd = mean_v([x["MCC"] for x in rs]), sd_v([x["MCC"] for x in rs])
                adp_mu, adp_sd = mean_v([x["ADP"] for x in rs]), sd_v([x["ADP"] for x in rs])
                ts_mu = mean_v([x["ADP_tie_safe"] for x in rs])
                h_mu, h_sd = mean_v(hits_l), sd_v(hits_l)

            # Assert ZERO discrepancy against final_v2_tables/table2_main_tuned_v2.csv!
            assert tp_sum == int(ref_r["TP_sum"]), f"TP_sum diff {scope} {mk}: {tp_sum} vs {ref_r['TP_sum']}"
            assert fp_sum == int(ref_r["FP_sum"]), f"FP_sum diff {scope} {mk}: {fp_sum} vs {ref_r['FP_sum']}"
            assert fn_sum == int(ref_r["FN_sum"]), f"FN_sum diff {scope} {mk}: {fn_sum} vs {ref_r['FN_sum']}"
            assert hits_sum == int(ref_r["Hits_sum"]), f"Hits_sum diff {scope} {mk}"
            assert abs(mcc_mu - float(ref_r["MCC_mean"])) < 2e-6, f"MCC_mean diff {scope} {mk}"
            assert abs(mcc_sd - float(ref_r["MCC_sd"])) < 2e-6, f"MCC_sd diff {scope} {mk}"
            assert abs(adp_mu - float(ref_r["ADP_mean"])) < 2e-6, f"ADP_mean diff {scope} {mk}"
            assert abs(f1_mu - float(ref_r["F1_mean"])) < 2e-6, f"F1_mean diff {scope} {mk}"

            if mk == "11_k8":
                r_cl = ref_cl6[scope]
                assert abs(tp_mu - float(r_cl["TP_mean"])) < 1e-6
                assert abs(fp_mu - float(r_cl["FP_mean"])) < 1e-6
                assert abs(mcc_mu - float(r_cl["MCC_mean"])) < 2e-6
                assert abs(adp_mu - float(r_cl["ADP_FixedBG_mean"])) < 2e-6

            t2_means_rows.append({
                "scope": scope,
                "method": mk,
                "display": METHOD_DISPLAY[mk],
                "setting": "Full" if mk == "11_k8" else "Tuned",
                "provenance_tag": provenance_tag(mk, scope),
                "TP_per_seed_mean": round(tp_mu, 2),
                "TP_per_seed_sd": round(tp_sd, 2),
                "FP_per_seed_mean": round(fp_mu, 2),
                "FP_per_seed_sd": round(fp_sd, 2),
                "FN_per_seed_mean": round(fn_mu, 2),
                "Alerts_per_seed_mean": round(al_mu, 2),
                "Alerts_per_seed_sd": round(al_sd, 2),
                "Mean_FP_per_cell": round(fp_mu / 6.0, 2) if scope == "MACRO_6" else round(fp_mu, 2),
                "Prec_mean": round(p_mu, 6), "Prec_sd": round(p_sd, 6),
                "Rec_mean": round(r_mu, 6), "Rec_sd": round(r_sd, 6),
                "F1_mean": round(f1_mu, 6), "F1_sd": round(f1_sd, 6),
                "MCC_mean": round(mcc_mu, 6), "MCC_sd": round(mcc_sd, 6),
                "ADP_mean": round(adp_mu, 6), "ADP_sd": round(adp_sd, 6),
                "ADP_tie_safe_mean": round(ts_mu, 6),
                "Hits_per_seed_mean": round(h_mu, 2),
                "Hits_per_seed_sd": round(h_sd, 2),
                "Hits_per_seed_total": hits_tot_per_seed,
            })

    print(
        f"[ALIGNMENT GATE PASS] 240/240 cells match table2_main_tuned_v2.csv & causalite_6ds_full_metrics_v2.csv "
        f"with ZERO discrepancy! (max oracle_mcc diff vs upstream={oracle_ref_max_diff:.2e}; nonfinite_raw={len(nonfinite_log)})",
        flush=True,
    )

    # =========================================================================
    # HARD GATE 2: 4-Dataset Reuse Self-Check
    # =========================================================================
    ref_4ds_check = {
        "THEIA_E3": (76.6, 32.6, 13.8),
        "THEIA_E5": (10.8, 10.6, 2.0),
        "CADETS_E3": (24.6, 3.8, 8.8),
        "CADETS_E5": (6.0, 36.4, 4.4),
    }
    print("\n[4-DATASET REUSE SELF-CHECK]", flush=True)
    selfcheck_ok = True
    sum_c_4 = 0.0
    sum_ext_4 = 0.0
    wins_4 = 0
    for ds, (exp_c_tp, exp_c_fp, exp_ext_tp) in ref_4ds_check.items():
        got_c_tp = mean_v([cell_native[("11_k8", ds, sd)]["TP"] for sd in SEEDS])
        got_c_fp = mean_v([cell_native[("11_k8", ds, sd)]["FP"] for sd in SEEDS])
        got_ext_tp = mean_v([ext_best_atB[(ds, sd)]["tp"] for sd in SEEDS])
        w = sum(1 for sd in SEEDS if ext_best_atB[(ds, sd)]["outcome"] == "C_WIN")
        sum_c_4 += got_c_tp
        sum_ext_4 += got_ext_tp
        wins_4 += w
        ok_ds = (
            abs(got_c_tp - exp_c_tp) < 1e-6
            and abs(got_c_fp - exp_c_fp) < 1e-6
            and abs(got_ext_tp - exp_ext_tp) < 1e-6
        )
        selfcheck_ok &= ok_ds
        print(
            f"  {ds:10s}: C={got_c_tp:.1f}/{got_c_fp:.1f} (ref {exp_c_tp}/{exp_c_fp}) | "
            f"ExtBest@B={got_ext_tp:.1f} (ref {exp_ext_tp}) | W={w}/5 | {'PASS' if ok_ds else 'DIFF!'}",
            flush=True,
        )
    c_e5_30 = mean_v([cell_at30[("11_k8", "CADETS_E5", sd)]["tp"] for sd in SEEDS])
    ext_e5_30 = mean_v([ext_best_at30[("CADETS_E5", sd)]["tp"] for sd in SEEDS])
    ok_30 = abs(c_e5_30 - 2.4) < 1e-6 and abs(ext_e5_30 - 3.6) < 1e-6
    ok_4sum = abs(sum_c_4 - 118.0) < 1e-6 and abs(sum_ext_4 - 29.0) < 1e-6 and wins_4 == 20
    selfcheck_ok &= (ok_30 and ok_4sum)
    print(
        f"  4-DS Sum  : C={sum_c_4:.1f} vs ExtBest@B={sum_ext_4:.1f} (ref 118.0 vs 29.0), wins={wins_4}/20 | {'PASS' if ok_4sum else 'DIFF!'}\n"
        f"  CADETS_E5 @FP<=30: C={c_e5_30:.1f} vs ExtBest={ext_e5_30:.1f} (ref 2.4 vs 3.6) | {'PASS' if ok_30 else 'DIFF!'}",
        flush=True,
    )
    assert selfcheck_ok, "4-dataset reuse self-check FAILED! Inspect discrepancy before proceeding."

    # =========================================================================
    # Build Table 6 (`table6_oracle_budget_v2.csv`)
    # =========================================================================
    t6_rows: list[dict[str, Any]] = []
    no_theia_e3_ds = tuple(ds for ds in CANONICAL_DS if ds != "THEIA_E3")

    ext_oracle_macro_by_m: dict[str, tuple[float, float]] = {}
    ext_native_macro_by_m: dict[str, tuple[float, float]] = {}

    for mk in METHODS_8:
        seed_nat = [mean_v([cell_native[(mk, ds, sd)]["MCC"] for ds in CANONICAL_DS]) for sd in SEEDS]
        nat_mu, nat_sd = mean_v(seed_nat), sd_v(seed_nat)
        cs3_nat = mean_v([cell_native[(mk, "CLEARSCOPE_E3", sd)]["MCC"] for sd in SEEDS])
        cs5_nat = mean_v([cell_native[(mk, "CLEARSCOPE_E5", sd)]["MCC"] for sd in SEEDS])

        atB_tp_6 = sum(mean_v([cell_atB[(mk, ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS)
        atB_fp_6 = sum(mean_v([cell_atB[(mk, ds, sd)]["fp"] for sd in SEEDS]) for ds in CANONICAL_DS)
        atB_tp_5 = sum(mean_v([cell_atB[(mk, ds, sd)]["tp"] for sd in SEEDS]) for ds in no_theia_e3_ds)
        at30_tp_6 = sum(mean_v([cell_at30[(mk, ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS)

        if mk == "11_k8":
            ora_mu = ora_sd = diff_mu = cs3_ora = cs5_ora = "NA"
            note = "CausaLite multi-branch detector; single-threshold Oracle MCC = NA; at30 restricted to emitted alert queue."
        else:
            seed_ora = [mean_v([cell_oracle[(mk, ds, sd)]["mcc"] for ds in CANONICAL_DS]) for sd in SEEDS]
            ora_mu_f, ora_sd_f = mean_v(seed_ora), sd_v(seed_ora)
            ext_oracle_macro_by_m[mk] = (ora_mu_f, ora_sd_f)
            ext_native_macro_by_m[mk] = (nat_mu, nat_sd)
            ora_mu = round(ora_mu_f, 6)
            ora_sd = round(ora_sd_f, 6)
            diff_mu = round(ora_mu_f - nat_mu, 6)
            cs3_ora = round(mean_v([cell_oracle[(mk, "CLEARSCOPE_E3", sd)]["mcc"] for sd in SEEDS]), 6)
            cs5_ora = round(mean_v([cell_oracle[(mk, "CLEARSCOPE_E5", sd)]["mcc"] for sd in SEEDS]), 6)
            note = "Full-universe scan_scores(mode='full'); tie-block atomic, empty prefix preserved."

        t6_rows.append({
            "row_type": "method",
            "method": mk,
            "display": METHOD_DISPLAY[mk],
            "provenance_tag": provenance_tag(mk, "MACRO_6"),
            "native_macro6_MCC_mean": round(nat_mu, 6),
            "native_macro6_MCC_sd": round(nat_sd, 6),
            "oracle_macro6_MCC_mean": ora_mu,
            "oracle_macro6_MCC_sd": ora_sd,
            "oracle_minus_native_macro6": diff_mu,
            "CS_E3_native_MCC": round(cs3_nat, 6),
            "CS_E3_oracle_MCC": cs3_ora,
            "CS_E5_native_MCC": round(cs5_nat, 6),
            "CS_E5_oracle_MCC": cs5_ora,
            "atB_tp_6ds_sum_of_means": round(atB_tp_6, 2),
            "atB_fp_6ds_sum_of_means": round(atB_fp_6, 2),
            "atB_tp_no_theia_e3_5ds_sum_of_means": round(atB_tp_5, 2),
            "at30_tp_6ds_sum_of_means": round(at30_tp_6, 2),
            "notes": note,
        })

    # Upper bound 1: Best single external method's 6-DS Macro Oracle MCC (macro-average per method first, then max)
    best_ora_mk = max(ext_oracle_macro_by_m, key=lambda m: ext_oracle_macro_by_m[m][0])
    best_nat_mk = max(ext_native_macro_by_m, key=lambda m: ext_native_macro_by_m[m][0])
    best_atB_mk = max(
        [f"T_{bl}" for bl in BASELINES_7],
        key=lambda m: sum(mean_v([cell_atB[(m, ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS),
    )
    best_cs3_nat_bl = max(BASELINES_7, key=lambda bl: mean_v([cell_native[(f"T_{bl}", "CLEARSCOPE_E3", sd)]["MCC"] for sd in SEEDS]))
    best_cs3_ora_bl = max(BASELINES_7, key=lambda bl: mean_v([cell_oracle[(f"T_{bl}", "CLEARSCOPE_E3", sd)]["mcc"] for sd in SEEDS]))
    best_cs5_nat_bl = max(BASELINES_7, key=lambda bl: mean_v([cell_native[(f"T_{bl}", "CLEARSCOPE_E5", sd)]["MCC"] for sd in SEEDS]))
    best_cs5_ora_bl = max(BASELINES_7, key=lambda bl: mean_v([cell_oracle[(f"T_{bl}", "CLEARSCOPE_E5", sd)]["mcc"] for sd in SEEDS]))
    cs3_nat_max = mean_v([cell_native[(f"T_{best_cs3_nat_bl}", "CLEARSCOPE_E3", sd)]["MCC"] for sd in SEEDS])
    cs3_ora_max = mean_v([cell_oracle[(f"T_{best_cs3_ora_bl}", "CLEARSCOPE_E3", sd)]["mcc"] for sd in SEEDS])
    cs5_nat_max = mean_v([cell_native[(f"T_{best_cs5_nat_bl}", "CLEARSCOPE_E5", sd)]["MCC"] for sd in SEEDS])
    cs5_ora_max = mean_v([cell_oracle[(f"T_{best_cs5_ora_bl}", "CLEARSCOPE_E5", sd)]["mcc"] for sd in SEEDS])
    t6_rows.append({
        "row_type": "upper_bound_method_macro_max",
        "method": "EXT_UPPER_METHOD_MACRO_MAX",
        "display": f"Upper Bound 1: Method-Mean Max (Macro6={METHOD_DISPLAY[best_ora_mk]})",
        "provenance_tag": "upper_bound_1_macro_then_max",
        "native_macro6_MCC_mean": round(ext_native_macro_by_m[best_nat_mk][0], 6),
        "native_macro6_MCC_sd": round(ext_native_macro_by_m[best_nat_mk][1], 6),
        "oracle_macro6_MCC_mean": round(ext_oracle_macro_by_m[best_ora_mk][0], 6),
        "oracle_macro6_MCC_sd": round(ext_oracle_macro_by_m[best_ora_mk][1], 6),
        "oracle_minus_native_macro6": round(ext_oracle_macro_by_m[best_ora_mk][0] - ext_native_macro_by_m[best_ora_mk][0], 6),
        "CS_E3_native_MCC": round(cs3_nat_max, 6),
        "CS_E3_oracle_MCC": round(cs3_ora_max, 6),
        "CS_E5_native_MCC": round(cs5_nat_max, 6),
        "CS_E5_oracle_MCC": round(cs5_ora_max, 6),
        "atB_tp_6ds_sum_of_means": round(sum(mean_v([cell_atB[(best_atB_mk, ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS), 2),
        "atB_fp_6ds_sum_of_means": round(sum(mean_v([cell_atB[(best_atB_mk, ds, sd)]["fp"] for sd in SEEDS]) for ds in CANONICAL_DS), 2),
        "atB_tp_no_theia_e3_5ds_sum_of_means": round(sum(mean_v([cell_atB[(best_atB_mk, ds, sd)]["tp"] for sd in SEEDS]) for ds in no_theia_e3_ds), 2),
        "at30_tp_6ds_sum_of_means": round(max(sum(mean_v([cell_at30[(f"T_{bl}", ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS) for bl in BASELINES_7), 2),
        "notes": (
            f"Average per method first, then take max across 7 external Tuned baselines within each scope: "
            f"Macro6 Native/Oracle/atB/at30 winner={METHOD_DISPLAY[best_ora_mk]}; "
            f"CS_E3 Native winner=T-{best_cs3_nat_bl} ({cs3_nat_max:.6f}), CS_E3 Oracle winner=T-{best_cs3_ora_bl} ({cs3_ora_max:.6f}); "
            f"CS_E5 Native/Oracle winner=T-{best_cs5_ora_bl}."
        ),
    })

    # Upper bound 2: Pick highest external baseline per cell FIRST, then macro-average across 6 DS!
    seed_cw_ora = [mean_v([ext_best_oracle[(ds, sd)]["mcc"] for ds in CANONICAL_DS]) for sd in SEEDS]
    seed_cw_nat = [
        mean_v([max(cell_native[(f"T_{bl}", ds, sd)]["MCC"] for bl in BASELINES_7) for ds in CANONICAL_DS])
        for sd in SEEDS
    ]
    cw_atB_6 = sum(mean_v([ext_best_atB[(ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS)
    cw_atB_fp_6 = sum(mean_v([ext_best_atB[(ds, sd)]["fp"] for sd in SEEDS]) for ds in CANONICAL_DS)
    cw_atB_5 = sum(mean_v([ext_best_atB[(ds, sd)]["tp"] for sd in SEEDS]) for ds in no_theia_e3_ds)
    cw_at30_6 = sum(mean_v([ext_best_at30[(ds, sd)]["tp"] for sd in SEEDS]) for ds in CANONICAL_DS)
    t6_rows.append({
        "row_type": "upper_bound_cellwise_max_macro",
        "method": "EXT_UPPER_CELL_WISE_MAX_MACRO",
        "display": "Cell-Wise Best-of-7 Ext Upper Bound",
        "provenance_tag": "upper_bound_2_cellmax_then_macro",
        "native_macro6_MCC_mean": round(mean_v(seed_cw_nat), 6),
        "native_macro6_MCC_sd": round(sd_v(seed_cw_nat), 6),
        "oracle_macro6_MCC_mean": round(mean_v(seed_cw_ora), 6),
        "oracle_macro6_MCC_sd": round(sd_v(seed_cw_ora), 6),
        "oracle_minus_native_macro6": round(mean_v(seed_cw_ora) - mean_v(seed_cw_nat), 6),
        "CS_E3_native_MCC": round(mean_v([max(cell_native[(f"T_{bl}", "CLEARSCOPE_E3", sd)]["MCC"] for bl in BASELINES_7) for sd in SEEDS]), 6),
        "CS_E3_oracle_MCC": round(mean_v([ext_best_oracle[("CLEARSCOPE_E3", sd)]["mcc"] for sd in SEEDS]), 6),
        "CS_E5_native_MCC": round(mean_v([max(cell_native[(f"T_{bl}", "CLEARSCOPE_E5", sd)]["MCC"] for bl in BASELINES_7) for sd in SEEDS]), 6),
        "CS_E5_oracle_MCC": round(mean_v([ext_best_oracle[("CLEARSCOPE_E5", sd)]["mcc"] for sd in SEEDS]), 6),
        "atB_tp_6ds_sum_of_means": round(cw_atB_6, 2),
        "atB_fp_6ds_sum_of_means": round(cw_atB_fp_6, 2),
        "atB_tp_no_theia_e3_5ds_sum_of_means": round(cw_atB_5, 2),
        "at30_tp_6ds_sum_of_means": round(cw_at30_6, 2),
        "notes": "Pick highest external Tuned baseline per (dataset, seed) cell first (post-hoc model selection), then macro-average/sum means across 6 datasets.",
    })

    # =========================================================================
    # Build V2 pair_check (`pair_check_v2.csv`) for ALL 7 baselines (incl. FLASH)
    # =========================================================================
    pair_rows: list[dict[str, Any]] = []
    for scope in ("ALL_6DS", *CANONICAL_DS):
        ds_list = CANONICAL_DS if scope == "ALL_6DS" else (scope,)
        c_q50_lo = sum(mean_v([cell_q50[("11_k8", ds, sd)][0] for sd in SEEDS]) for ds in ds_list)
        c_q50_hi = sum(mean_v([cell_q50[("11_k8", ds, sd)][1] for sd in SEEDS]) for ds in ds_list)
        for bl in BASELINES_7:
            mk = f"T_{bl}"
            agg = pair_counts_agg[(scope, mk)]
            com = agg["common"]
            cl = agg["c_less"]
            bl_cnt = agg["b_less"]
            unr = agg["unresolved"]
            b_q50_lo = sum(mean_v([cell_q50[(mk, ds, sd)][0] for sd in SEEDS]) for ds in ds_list)
            b_q50_hi = sum(mean_v([cell_q50[(mk, ds, sd)][1] for sd in SEEDS]) for ds in ds_list)

            if com > 0:
                c_pct = round(100.0 * cl / com, 2)
                b_pct = round(100.0 * bl_cnt / com, 2)
                u_pct = round(100.0 * unr / com, 2)
                mcL = float(np.median(pair_ahead_L_c[(scope, mk)]))
                mcU = float(np.median(pair_ahead_U_c[(scope, mk)]))
                mbL = float(np.median(pair_ahead_L_b[(scope, mk)]))
                mbU = float(np.median(pair_ahead_U_b[(scope, mk)]))
                c_med_int = f"{fmt_med(mcL)}-{fmt_med(mcU)}"
                b_med_int = f"{fmt_med(mbL)}-{fmt_med(mbU)}"
            else:
                c_pct = b_pct = u_pct = "NA"
                mcL = mcU = mbL = mbU = "NA"
                c_med_int = b_med_int = "NA"

            pair_rows.append({
                "scope": scope,
                "baseline": mk,
                "display": METHOD_DISPLAY[mk],
                "provenance_tag": provenance_tag(mk, "MACRO_6" if scope == "ALL_6DS" else scope),
                "common_tp_per_seed_mean": round(com / 5.0, 2),
                "common_tp_sum": com,
                "c_less_sum": cl,
                "b_less_sum": bl_cnt,
                "unresolved_sum": unr,
                "c_only_sum": agg["c_only"],
                "b_only_sum": agg["b_only"],
                "c_strictly_fewer_fp_pct": c_pct,
                "b_strictly_fewer_fp_pct": b_pct,
                "unresolved_pct": u_pct,
                "causalite_median_ahead_L": mcL if mcL == "NA" else round(mcL, 2),
                "causalite_median_ahead_U": mcU if mcU == "NA" else round(mcU, 2),
                "causalite_median_ahead_interval": c_med_int,
                "baseline_median_ahead_L": mbL if mbL == "NA" else round(mbL, 2),
                "baseline_median_ahead_U": mbU if mbU == "NA" else round(mbU, 2),
                "baseline_median_ahead_interval": b_med_int,
                "causalite_top50_tp_lo_per_seed": round(c_q50_lo, 2),
                "causalite_top50_tp_hi_per_seed": round(c_q50_hi, 2),
                "baseline_top50_tp_lo_per_seed": round(b_q50_lo, 2),
                "baseline_top50_tp_hi_per_seed": round(b_q50_hi, 2),
            })

    # =========================================================================
    # Compute V2 Alert-Prefix Curves (for Fig 5a/5b) using exact review_tc6.metrics
    # =========================================================================
    curve_rows: list[dict[str, Any]] = []
    for mk in METHODS_8:
        cells = list(rev_qoff[mk].values())
        end = max((c[0] for c in cells), default=0)
        knots = {
            x for c in cells for r in c[3] for f in ("SC", "SC3", "Subject")
            for x in rev.bounds(r[f]) if x is not None
        }
        # Also include every tie-block end boundary across cells for smooth exact PR/FROC curve!
        # Sample dense log-spaced K up to end so large-queue baselines (MAGIC/NODLINK) plot smoothly
        dense_k = {1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000}
        if end > 1000:
            for v in np.geomspace(1000, end, 120):
                dense_k.add(int(round(v)))
        for c in cells:
            if c[0] <= 2000:
                for a, b, _ in c[2]:
                    dense_k.add(a)
                    dense_k.add(b)
            dense_k.add(c[0])
        grid = sorted(k for k in (set(rev.FIXED) | knots | dense_k | {end}) if k > 0 and k <= max(end, 1))
        for K in grid:
            m_exp = rev.metrics(cells, K, "expected")
            if m_exp["checked"] == 0:
                continue
            curve_rows.append({
                "method": mk,
                "K": K,
                "checked_per_seed": round(m_exp["checked"] / 5.0, 4),
                "TP_per_seed": round(m_exp["TP"] / 5.0, 4),
                "FP_per_seed": round(m_exp["FP"] / 5.0, 4),
                "FP_per_cell": round(m_exp["FP"] / 30.0, 4),
                "recall_pct": round(100.0 * m_exp["TP"] / 2370.0, 6),
                "precision_pct": round(100.0 * float(m_exp["precision"]), 6),
            })

    # =========================================================================
    # Step 2: Table 4(b) Resource Overhead Sync
    # =========================================================================
    t4b_summary, t4b_per_ds = compile_table4b_overhead()

    # =========================================================================
    # Write ALL Step 1 & Step 2 Outputs
    # =========================================================================
    write_delim(OUT_ROOT / "table2_main_tuned_v2_means.csv", t2_means_rows, delimiter=",")
    write_delim(OUT_ROOT / "per_cell_v2.tsv", per_cell_rows, delimiter="\t")
    write_delim(OUT_ROOT / "table6_oracle_budget_v2.csv", t6_rows, delimiter=",")
    write_delim(OUT_ROOT / "pair_check_v2.csv", pair_rows, delimiter=",")
    write_delim(OUT_ROOT / "table4b_overhead_v2.csv", t4b_summary, delimiter=",")
    write_delim(CACHE_DIR / "table4b_overhead_v2_per_dataset.csv", t4b_per_ds, delimiter=",")
    write_delim(CACHE_DIR / "curves_v2_queue_offline.csv", curve_rows, delimiter=",")

    # =========================================================================
    # Build Structured JSON Summary (budget breakdowns, dual cases, fixed-30 counterexamples)
    # =========================================================================
    budget_by_ds: dict[str, Any] = {}
    for ds in CANONICAL_DS:
        c_tp = mean_v([cell_native[("11_k8", ds, sd)]["TP"] for sd in SEEDS])
        c_fp = mean_v([cell_native[("11_k8", ds, sd)]["FP"] for sd in SEEDS])
        ext_tp = mean_v([ext_best_atB[(ds, sd)]["tp"] for sd in SEEDS])
        ext_fp = mean_v([ext_best_atB[(ds, sd)]["fp"] for sd in SEEDS])
        w = sum(1 for sd in SEEDS if ext_best_atB[(ds, sd)]["outcome"] == "C_WIN")
        t = sum(1 for sd in SEEDS if ext_best_atB[(ds, sd)]["outcome"] == "TIE")
        l = sum(1 for sd in SEEDS if ext_best_atB[(ds, sd)]["outcome"] == "C_LOSS")

        c30 = mean_v([cell_at30[("11_k8", ds, sd)]["tp"] for sd in SEEDS])
        c30_fp = mean_v([cell_at30[("11_k8", ds, sd)]["fp"] for sd in SEEDS])
        e30 = mean_v([ext_best_at30[(ds, sd)]["tp"] for sd in SEEDS])
        e30_fp = mean_v([ext_best_at30[(ds, sd)]["fp"] for sd in SEEDS])
        w30 = sum(1 for sd in SEEDS if cell_at30[("11_k8", ds, sd)]["tp"] > ext_best_at30[(ds, sd)]["tp"])
        t30 = sum(1 for sd in SEEDS if cell_at30[("11_k8", ds, sd)]["tp"] == ext_best_at30[(ds, sd)]["tp"])
        l30 = sum(1 for sd in SEEDS if cell_at30[("11_k8", ds, sd)]["tp"] < ext_best_at30[(ds, sd)]["tp"])

        budget_by_ds[ds] = {
            "C_tp_mean": round(c_tp, 2), "C_fp_mean": round(c_fp, 2),
            "ExtBest_atB_tp_mean": round(ext_tp, 2), "ExtBest_atB_fp_mean": round(ext_fp, 2),
            "atB_W": w, "atB_T": t, "atB_L": l,
            "C_at30_tp_mean": round(c30, 2), "C_at30_fp_mean": round(c30_fp, 2),
            "ExtBest_at30_tp_mean": round(e30, 2), "ExtBest_at30_fp_mean": round(e30_fp, 2),
            "at30_W": w30, "at30_T": t30, "at30_L": l30,
        }

    # Dual Case Studies: THEIA_E5 (5 seeds) and CADETS_E3 (Seed 3)
    case_theia_e5 = []
    for sd in SEEDS:
        cn = cell_native[("11_k8", "THEIA_E5", sd)]
        vn = cell_native[("T_VELOX", "THEIA_E5", sd)]
        vo = cell_oracle[("T_VELOX", "THEIA_E5", sd)]
        vb = cell_atB[("T_VELOX", "THEIA_E5", sd)]
        case_theia_e5.append({
            "seed": sd, "n_scenarios": 1, "GT": 69,
            "C_TP": cn["TP"], "C_FP": cn["FP"], "C_ADP": round(cn["ADP"], 6), "C_MCC": round(cn["MCC"], 6),
            "V_TP": vn["TP"], "V_FP": vn["FP"], "V_ADP": round(vn["ADP"], 6), "V_MCC": round(vn["MCC"], 6),
            "V_Oracle_MCC": round(vo["mcc"], 6), "V_Oracle_TP": vo["tp"], "V_Oracle_FP": vo["fp"],
            "V_atB_TP": vb["tp"], "V_atB_FP": vb["fp"], "B": cn["FP"],
        })
    cn3 = cell_native[("11_k8", "CADETS_E3", 3)]
    vn3 = cell_native[("T_VELOX", "CADETS_E3", 3)]
    vo3 = cell_oracle[("T_VELOX", "CADETS_E3", 3)]
    vb3 = cell_atB[("T_VELOX", "CADETS_E3", 3)]
    case_cadets_e3_s3 = {
        "seed": 3, "n_scenarios": 3, "GT": 72,
        "C_TP": cn3["TP"], "C_FP": cn3["FP"], "C_ADP": round(cn3["ADP"], 6), "C_MCC": round(cn3["MCC"], 6),
        "V_TP": vn3["TP"], "V_FP": vn3["FP"], "V_ADP": round(vn3["ADP"], 6), "V_MCC": round(vn3["MCC"], 6),
        "V_Oracle_MCC": round(vo3["mcc"], 6), "V_Oracle_TP": vo3["tp"], "V_Oracle_FP": vo3["fp"],
        "V_atB_TP": vb3["tp"], "V_atB_FP": vb3["fp"], "B": cn3["FP"],
    }

    summary_payload = {
        "elapsed_sec": round(perf_counter() - t0, 2),
        "oracle_ref_max_diff": oracle_ref_max_diff,
        "nonfinite_raw_events": nonfinite_log,
        "selfcheck_4ds_pass": selfcheck_ok,
        "budget_by_ds": budget_by_ds,
        "budget_all30": {
            "C_tp_sum_of_means": round(sum(v["C_tp_mean"] for v in budget_by_ds.values()), 2),
            "C_fp_sum_of_means": round(sum(v["C_fp_mean"] for v in budget_by_ds.values()), 2),
            "ExtBest_atB_tp_sum_of_means": round(sum(v["ExtBest_atB_tp_mean"] for v in budget_by_ds.values()), 2),
            "atB_W": sum(v["atB_W"] for v in budget_by_ds.values()),
            "atB_T": sum(v["atB_T"] for v in budget_by_ds.values()),
            "atB_L": sum(v["atB_L"] for v in budget_by_ds.values()),
            "C_at30_tp_sum_of_means": round(sum(v["C_at30_tp_mean"] for v in budget_by_ds.values()), 2),
            "ExtBest_at30_tp_sum_of_means": round(sum(v["ExtBest_at30_tp_mean"] for v in budget_by_ds.values()), 2),
            "at30_W": sum(v["at30_W"] for v in budget_by_ds.values()),
            "at30_T": sum(v["at30_T"] for v in budget_by_ds.values()),
            "at30_L": sum(v["at30_L"] for v in budget_by_ds.values()),
        },
        "budget_no_theia_e3_25": {
            "C_tp_sum_of_means": round(sum(budget_by_ds[ds]["C_tp_mean"] for ds in no_theia_e3_ds), 2),
            "C_fp_sum_of_means": round(sum(budget_by_ds[ds]["C_fp_mean"] for ds in no_theia_e3_ds), 2),
            "ExtBest_atB_tp_sum_of_means": round(sum(budget_by_ds[ds]["ExtBest_atB_tp_mean"] for ds in no_theia_e3_ds), 2),
            "atB_W": sum(budget_by_ds[ds]["atB_W"] for ds in no_theia_e3_ds),
            "atB_T": sum(budget_by_ds[ds]["atB_T"] for ds in no_theia_e3_ds),
            "atB_L": sum(budget_by_ds[ds]["atB_L"] for ds in no_theia_e3_ds),
            "C_at30_tp_sum_of_means": round(sum(budget_by_ds[ds]["C_at30_tp_mean"] for ds in no_theia_e3_ds), 2),
            "ExtBest_at30_tp_sum_of_means": round(sum(budget_by_ds[ds]["ExtBest_at30_tp_mean"] for ds in no_theia_e3_ds), 2),
            "at30_W": sum(budget_by_ds[ds]["at30_W"] for ds in no_theia_e3_ds),
            "at30_T": sum(budget_by_ds[ds]["at30_T"] for ds in no_theia_e3_ds),
            "at30_L": sum(budget_by_ds[ds]["at30_L"] for ds in no_theia_e3_ds),
        },
        "case_theia_e5": case_theia_e5,
        "case_cadets_e3_s3": case_cadets_e3_s3,
    }
    (CACHE_DIR / "v18_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Pretty stdout summary for immediate audit
    print("\n================ V18 STEP 1 & STEP 2 SUMMARY ================", flush=True)
    print(f"Elapsed: {summary_payload['elapsed_sec']}s", flush=True)
    print("\n[FP <= B] Per-Dataset Single-Seed Means (CausaLite TP/FP vs Best-of-7 Ext TP | W/T/L):", flush=True)
    for ds in CANONICAL_DS:
        v = budget_by_ds[ds]
        print(
            f"  {ds:13s}: C={v['C_tp_mean']:5.1f} / {v['C_fp_mean']:5.1f} | "
            f"ExtBest@B={v['ExtBest_atB_tp_mean']:5.1f} (FP={v['ExtBest_atB_fp_mean']:5.1f}) | "
            f"W/T/L={v['atB_W']}/{v['atB_T']}/{v['atB_L']} || "
            f"@FP<=30: C={v['C_at30_tp_mean']:5.1f} vs ExtBest={v['ExtBest_at30_tp_mean']:5.1f} "
            f"(W/T/L={v['at30_W']}/{v['at30_T']}/{v['at30_L']})",
            flush=True,
        )
    a30 = summary_payload["budget_all30"]
    n25 = summary_payload["budget_no_theia_e3_25"]
    print(
        f"  ALL 30 CELLS : C={a30['C_tp_sum_of_means']:.1f} / {a30['C_fp_sum_of_means']:.1f} | "
        f"ExtBest@B={a30['ExtBest_atB_tp_sum_of_means']:.1f} | W/T/L={a30['atB_W']}/{a30['atB_T']}/{a30['atB_L']} || "
        f"@FP<=30: C={a30['C_at30_tp_sum_of_means']:.1f} vs ExtBest={a30['ExtBest_at30_tp_sum_of_means']:.1f} "
        f"(W/T/L={a30['at30_W']}/{a30['at30_T']}/{a30['at30_L']})",
        flush=True,
    )
    print(
        f"  NO THEIA_E3  : C={n25['C_tp_sum_of_means']:.1f} / {n25['C_fp_sum_of_means']:.1f} | "
        f"ExtBest@B={n25['ExtBest_atB_tp_sum_of_means']:.1f} | W/T/L={n25['atB_W']}/{n25['atB_T']}/{n25['atB_L']} || "
        f"@FP<=30: C={n25['C_at30_tp_sum_of_means']:.1f} vs ExtBest={n25['ExtBest_at30_tp_sum_of_means']:.1f} "
        f"(W/T/L={n25['at30_W']}/{n25['at30_T']}/{n25['at30_L']})",
        flush=True,
    )
    print("\n[TABLE 6 ORACLE & BUDGET]:", flush=True)
    for r in t6_rows:
        print(
            f"  {r['display']:38s} | NatMCC={r['native_macro6_MCC_mean']} | "
            f"OraMCC={r['oracle_macro6_MCC_mean']} | CS_E3={r['CS_E3_native_MCC']}/{r['CS_E3_oracle_MCC']} | "
            f"CS_E5={r['CS_E5_native_MCC']}/{r['CS_E5_oracle_MCC']} | atB_TP={r['atB_tp_6ds_sum_of_means']}",
            flush=True,
        )
    print("\n[PAIR CHECK ALL_6DS]:", flush=True)
    for r in pair_rows:
        if r["scope"] == "ALL_6DS":
            print(
                f"  {r['display']:14s} | common/sd={r['common_tp_per_seed_mean']:5.1f} ({r['common_tp_sum']:3d}) | "
                f"C_less={r['c_less_sum']}/{r['common_tp_sum']} ({r['c_strictly_fewer_fp_pct']}%) | "
                f"C_med={r['causalite_median_ahead_interval']} vs B_med={r['baseline_median_ahead_interval']} | "
                f"Top50 C=[{r['causalite_top50_tp_lo_per_seed']},{r['causalite_top50_tp_hi_per_seed']}] "
                f"B=[{r['baseline_top50_tp_lo_per_seed']},{r['baseline_top50_tp_hi_per_seed']}]",
                flush=True,
            )
    print("\n[TABLE 4(b) OVERHEAD V2]:", flush=True)
    for r in t4b_summary:
        print(
            f"  {r['display']:14s} | {r['timing_source']:30s} | Tr={r['Train_s']:8.1f} Val={r['Val_s']:7.1f} "
            f"Inf={r['Infer_s']:7.1f} Tot={r['Total_s']:8.1f} | RAM={r['Peak_RAM_MiB']:8.1f} VRAM={r['Peak_VRAM_MiB']:7.1f}",
            flush=True,
        )
    print("\n[DUAL CASE STUDIES]:", flush=True)
    print("  CADETS_E3 S3:", case_cadets_e3_s3, flush=True)
    for c5 in case_theia_e5:
        print("  THEIA_E5 S" + str(c5["seed"]) + ":", c5, flush=True)


if __name__ == "__main__":
    main()
