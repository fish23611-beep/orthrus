#!/usr/bin/env python3
"""Shared constants, canonical TC6 truth/subject/scenario loader, and 18-method artifact resolver
for CausaLite (11_k8) Paper 1 Final Experiments.

Strictly read-only on all historical directories. Zero retraining, zero GT leakage into decisions.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import statistics
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO = (Path(__file__).resolve().parents[4])
W_DIR = REPO / "experiments/paper2_recon/causalite_p1_final"
CODE_DIR = W_DIR / "code"
TABLES_DIR = W_DIR / "tables"
FIGS_DIR = W_DIR / "figs"

V23_DIR = REPO / "experiments/paper2_recon/thesis_trans_23"
V22_DIR = REPO / "experiments/paper2_recon/thesis_trans_22"
V21_DIR = REPO / "experiments/paper2_recon/thesis_trans_21"
V1_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"

D_DIR = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[4] / "paper/P1/results"))) / "causalite_p1_final")
D_CACHE = D_DIR / "cache"
D_REVIEW = D_DIR / "review"
D_INPUTS = D_DIR / "inputs"
D_BENCH = D_DIR / "bench"
D_LOGS = D_DIR / "logs"

D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[4] / "paper/P1/results"))) / "thesis_clear_trans_run")
D1 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[4] / "paper/P1/results"))) / "thesis_trans_21")
D23 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[4] / "paper/P1/results"))) / "thesis_trans_23")

MSTC_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[4] / "paper/P1/results"))))
P3_ROOT = MSTC_ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
STAGE7_DIR = MSTC_ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
STAGE8_DIR = MSTC_ROOT / "phase2b_tc6_stage8/20261220_stage8_v1"
STAGE9_DIR = MSTC_ROOT / "phase2b_tc6_stage9/20261221_stage9_v1"
STAGE9B_UNTUNED_DIR = MSTC_ROOT / "phase2b_tc6_stage9b_all8/20261221_5baselines_s1_s4"
STAGE9B_TUNED_DIR = MSTC_ROOT / "phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed"
STAGE9B_PRECHECK_DIR = MSTC_ROOT / "phase2b_tc6_stage9b_all8/20261222_precheck_tuned_audit"
STAGE9G_V1_DIR = MSTC_ROOT / "phase2b_tc6_stage9g/20261221_stage9g_v1"
STAGE9G_FREEZE_DIR = MSTC_ROOT / "phase2b_tc6_stage9g/20261221_stage9g_freeze"
P1_VS_9G_DIR = MSTC_ROOT / "phase2b_tc6_p1/20261222_p1_vs_9g"
R3_C_DIR = MSTC_ROOT / "phase2b_tc6_p1/20261223_p1_round3_C"
R3_C_STATE = R3_C_DIR / "state"
PM6_THEIA_EXPORTS = MSTC_ROOT / "pidsmaker_5baselines_repro/exports"

ORTHRUS_LEGACY_RUNS = {
    "THEIA_E3": {
        0: MSTC_ROOT / "artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0",
        1: MSTC_ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1",
        2: MSTC_ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2",
    },
    "THEIA_E5": {
        0: MSTC_ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0",
        1: MSTC_ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1",
        2: MSTC_ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2",
    },
}
ORTHRUS_LEGACY_META = {
    "THEIA_E3": MSTC_ROOT / "artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/node_id_to_uuid.pkl",
    "THEIA_E5": MSTC_ROOT / "artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/node_id_to_uuid.pkl",
}

ALL_DATASETS = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
DS_SHORT = {
    "THEIA_E3": "THEIA-E3",
    "CADETS_E3": "CADETS-E3",
    "CLEARSCOPE_E3": "CLEAR-E3",
    "THEIA_E5": "THEIA-E5",
    "CADETS_E5": "CADETS-E5",
    "CLEARSCOPE_E5": "CLEAR-E5",
}
SEEDS = (0, 1, 2, 3, 4)
TICK_NS = 900 * 1_000_000_000
NTYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

EXT_BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
UNTUNED_METHODS_7 = tuple(f"U_{m}" for m in EXT_BASELINES_7)
TUNED_METHODS_7 = tuple(f"T_{m}" for m in EXT_BASELINES_7)
PAPER_METHODS_16 = ("11_k8", "Base-C") + UNTUNED_METHODS_7 + TUNED_METHODS_7
INTERNAL_MSTC_2 = ("MSTC_Main", "MSTC_LowFP")
ALL_METHODS_18 = PAPER_METHODS_16 + INTERNAL_MSTC_2

FAST_PRIORITY_METHODS = ("11_k8", "Base-C", "U_MAGIC", "T_MAGIC", "U_NODLINK", "T_NODLINK", "MSTC_Main", "MSTC_LowFP")

METHOD_DISPLAY = {
    "11_k8": "CausaLite (11_k8)",
    "Base-C": "Base-C",
    "U_THREATRACE": "U-THREATRACE",
    "U_NODLINK": "U-NODLINK",
    "U_MAGIC": "U-MAGIC",
    "U_FLASH": "U-FLASH",
    "U_KAIROS": "U-KAIROS",
    "U_ORTHRUS": "U-ORTHRUS",
    "U_VELOX": "U-VELOX",
    "T_THREATRACE": "T-THREATRACE",
    "T_NODLINK": "T-NODLINK",
    "T_MAGIC": "T-MAGIC",
    "T_FLASH": "T-FLASH",
    "T_KAIROS": "T-KAIROS",
    "T_ORTHRUS": "T-ORTHRUS",
    "T_VELOX": "T-VELOX",
    "MSTC_Main": "MSTC Main (Internal)",
    "MSTC_LowFP": "MSTC LowFP (Internal)",
}


def ensure_dirs() -> None:
    for p in (W_DIR, CODE_DIR, TABLES_DIR, FIGS_DIR, D_DIR, D_CACHE, D_REVIEW, D_INPUTS, D_BENCH, D_LOGS):
        p.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> None:
    if indent is None:
        s = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        s = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    atomic_write_text(path, s)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def mean_val(vs: list[float]) -> float:
    return float(sum(vs)) / len(vs) if vs else 0.0


def sd_val(vs: list[float]) -> float:
    return float(statistics.stdev(vs)) if len(vs) >= 2 else 0.0


def scalar_mcc(tp: int, fp: int, n: int, p: int) -> float:
    k = tp + fp
    d = float(k) * float(n - k) * float(p) * float(n - p)
    if d <= 0.0:
        return 0.0
    return float(tp * n - k * p) / math.sqrt(d)


def merge_first_emit(
    alerts_pri: dict[str, int],
    conf_pri: dict[str, float],
    src_pri: dict[str, str],
    alerts_sec: dict[str, int],
    conf_sec: dict[str, float],
    src_sec: dict[str, str],
) -> tuple[dict[str, int], dict[str, float], dict[str, str]]:
    out_t: dict[str, int] = {}
    out_c: dict[str, float] = {}
    out_s: dict[str, str] = {}
    for u in set(alerts_pri) | set(alerts_sec):
        in_p = u in alerts_pri
        in_s = u in alerts_sec
        if in_p and (not in_s or int(alerts_pri[u]) <= int(alerts_sec[u])):
            out_t[u] = int(alerts_pri[u])
            out_c[u] = float(conf_pri.get(u, 0.0))
            out_s[u] = src_pri[u]
        else:
            out_t[u] = int(alerts_sec[u])
            out_c[u] = float(conf_sec.get(u, 0.0))
            out_s[u] = src_sec[u]
    return out_t, out_c, out_s


# =============================================================================
# Canonical Truth, Subject Flags, Scenario Masks, PM6 Common68, First-Event Times
# =============================================================================

_TRUTH_MEM: dict[str, dict[str, Any]] = {}


def load_cadets_e3_missing4() -> set[str]:
    p = STAGE9B_PRECHECK_DIR / "cadets_e3_missing_gt_trace.csv"
    return {norm_u(r["uuid"]) for r in read_csv(p)}


def load_canonical_truth(ds: str) -> dict[str, Any]:
    """Load (and cache in `$D/cache/truth_<DS>.*`) exact canonical TC6 truth bundle:
      - `uuids`, `nids`, `node_types` (0=subject, 1=file, 2=netflow), `subject_mask`
      - `gt_mask`, `scen_names`, `scen_masks` (bitmask per node), `scen_sizes`, `scen_nsubject`
      - `shared_gt_uuids`, `scen_first_event_ns` (first native test event touching any GT node of scenario)
      - `test_start_ns` (min t_first in test split)
    Verified 100% against `benchmark_manifest.json` SHA256!"""
    ds_u = ds.upper()
    if ds_u in _TRUTH_MEM:
        return _TRUTH_MEM[ds_u]

    ensure_dirs()
    meta_p = D_CACHE / f"truth_{ds_u}.json"
    npz_p = D_CACHE / f"truth_{ds_u}.npz"

    if meta_p.exists() and npz_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        with np.load(npz_p, allow_pickle=False) as z:
            uuids = z["uuids"].astype(str).tolist()
            nids = z["nids"].astype(np.int64)
            node_types = z["node_types"].astype(np.int8)
            gt_mask = z["gt_mask"].astype(bool)
            scen_mask = z["scen_mask"].astype(np.int32)
        uuid_to_pos = {u: i for i, u in enumerate(uuids)}
        nid_to_pos = {int(n): i for i, n in enumerate(nids.tolist())}
        scen_names = list(meta["scen_names"])
        scen_uuids = {
            sn: {uuids[i] for i in np.flatnonzero((scen_mask & (1 << si)) != 0).tolist()}
            for si, sn in enumerate(scen_names)
        }
        pos_to_attacks: dict[int, list[int]] = {}
        for i in np.flatnonzero(gt_mask).tolist():
            bm = int(scen_mask[i])
            pos_to_attacks[i] = [si for si in range(len(scen_names)) if (bm & (1 << si))]
        tr = {
            **meta,
            "uuids": uuids,
            "nids": nids,
            "node_types": node_types,
            "subject_mask": (node_types == 0),
            "gt_mask": gt_mask,
            "scen_mask": scen_mask,
            "uuid_to_pos": uuid_to_pos,
            "nid_to_pos": nid_to_pos,
            "eval_uuids": set(uuids),
            "gt_uuids": {uuids[i] for i in np.flatnonzero(gt_mask).tolist()},
            "scen_uuids": scen_uuids,
            "pos_to_attacks": pos_to_attacks,
        }
        _TRUTH_MEM[ds_u] = tr
        return tr

    mf = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    ds_mf = mf["datasets"][ds_u]
    cdir = P3_ROOT / "cache" / ds_u
    gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))

    with np.load(cdir / "compact_test.npz") as te:
        te_src = te["src"].astype(np.int64, copy=False)
        te_dst = te["dst"].astype(np.int64, copy=False)
        te_tf = te["t"].astype(np.int64, copy=False)
        te_uniq = np.unique(np.concatenate([te_src, te_dst]))
        test_start_ns = int(te_tf.min()) if te_tf.size else 0
    te_set = set(te_uniq.tolist())
    assert len(te_set) == int(ds_mf["eval_universe"])

    gt_nids = {int(x) for x in gt_info["gt_in_fused_test_nids"]}
    scen_names = sorted(Path(sn).stem for sn in gt_info["scenarios"].keys())
    scen_nids = {
        Path(sn).stem: {int(x) for x in sinfo["in_fused_test_nids"]}
        for sn, sinfo in gt_info["scenarios"].items()
    }

    records: list[tuple[str, str, int, int]] = []  # (stable_key, uuid, nid, ntype)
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
    assert h.hexdigest() == ds_mf["eval_universe_stable_keys_sha256"]

    uuids = [r[1] for r in records]
    nids = np.array([r[2] for r in records], dtype=np.int64)
    node_types = np.array([r[3] for r in records], dtype=np.int8)
    nid_to_pos = {int(n): i for i, n in enumerate(nids.tolist())}

    gt_mask = np.zeros(len(records), dtype=bool)
    for gn in gt_nids:
        gt_mask[nid_to_pos[gn]] = True
    assert int(gt_mask.sum()) == int(ds_mf["n_gt_active"])

    scen_mask = np.zeros(len(records), dtype=np.int32)
    scen_sizes: list[int] = []
    scen_nsubject: list[int] = []
    scen_first_event_ns: dict[str, int] = {}

    # Compute first native event time per scenario on compact_test.npz
    max_nid = int(max(int(nids.max()), int(te_src.max()), int(te_dst.max()))) + 1
    for si, sn in enumerate(scen_names):
        sn_set = scen_nids[sn]
        scen_sizes.append(len(sn_set))
        ns_cnt = 0
        in_sn = np.zeros(max_nid, dtype=bool)
        for gn in sn_set:
            pos = nid_to_pos[gn]
            scen_mask[pos] |= (1 << si)
            in_sn[gn] = True
            if int(node_types[pos]) == 0:
                ns_cnt += 1
        scen_nsubject.append(ns_cnt)
        hit_e = in_sn[te_src] | in_sn[te_dst]
        scen_first_event_ns[sn] = int(te_tf[hit_e].min()) if np.any(hit_e) else test_start_ns

    # Verify every GT node maps to >=1 scenario
    unmapped = int(np.sum(gt_mask & (scen_mask == 0)))
    assert unmapped == 0, f"{ds_u}: found {unmapped} GT nodes with no scenario!"
    shared_gt_uuids = sorted(
        uuids[i] for i in np.flatnonzero(gt_mask).tolist() if bin(int(scen_mask[i])).count("1") > 1
    )

    meta = {
        "dataset": ds_u,
        "eval_universe": len(records),
        "n_gt_active": int(gt_mask.sum()),
        "n_scenarios": len(scen_names),
        "scen_names": scen_names,
        "scen_sizes": scen_sizes,
        "scen_nsubject": scen_nsubject,
        "scen_first_event_ns": scen_first_event_ns,
        "test_start_ns": test_start_ns,
        "n_unmapped_gt": unmapped,
        "shared_gt_uuids": shared_gt_uuids,
    }
    np.savez_compressed(
        npz_p,
        uuids=np.array(uuids, dtype="<U36"),
        nids=nids,
        node_types=node_types,
        gt_mask=gt_mask,
        scen_mask=scen_mask,
    )
    atomic_write_json(meta_p, meta, indent=2)
    return load_canonical_truth(ds_u)


# =============================================================================
# 18-Method Cell Artifact Resolver (`manifest_inputs.csv`)
# =============================================================================

def build_manifest_inputs() -> list[dict[str, Any]]:
    """Resolve exact read-only artifact paths for ALL 18 methods x 6 datasets x 5 seeds = 540 cells."""
    unt_rows = {(r["method"], r["dataset"], int(r["seed"])): r for r in read_csv(STAGE9B_UNTUNED_DIR / "all8_5seed_cells.csv")}
    tun_rows = {(r["method"], r["dataset"], int(r["seed"])): r for r in read_csv(STAGE9B_TUNED_DIR / "all8_tuned_5seed_cells.csv")}
    r3_rows = {(r["dataset"], int(r["seed"])): r for r in read_csv(R3_C_DIR / "backend_cells.csv") if r["config"] == "C"}
    v23_rows = {(r["method"], r["dataset"], int(r["seed"])): r for r in read_csv(REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/ch3_ablation_v2.csv")}

    manifest_rows: list[dict[str, Any]] = []

    for ds in ALL_DATASETS:
        for sd in SEEDS:
            # 1. 11_k8 (New CausaLite)
            fe11 = D23 / f"cells/FE_11_sh_{ds}_s{sd}.json"
            jtr = D23 / f"cells/j_traj_{ds}.json"
            ct_p = D0 / f"cells/C_trans_{ds}_s{sd}.json"
            assert fe11.exists() and jtr.exists() and ct_p.exists()
            r_v23 = v23_rows[("11_k8", ds, sd)]
            manifest_rows.append({
                "method": "11_k8", "group": "ours_main", "in_paper_main": 1,
                "dataset": ds, "seed": sd, "source_tag": "V23_11_K8",
                "artifact_type": "v23_11_k8_bundle",
                "artifact_path": str(fe11), "aux_path": f"{jtr};{ct_p}",
                "has_full_scores": 1, "has_online_time": 1,
                "ref_TP": int(r_v23["TP"]), "ref_FP": int(r_v23["FP"]),
                "ref_F1": float(r_v23["F1"]), "ref_MCC": float(r_v23["MCC"]),
                "ref_adp_pm": float(r_v23["adp_fixed_bg_pidsmaker"]),
                "ref_adp_ts": float(r_v23["adp_fixed_bg_tie_safe"]),
                "ref_wall_sec": "", "ref_peak_rss_mib": "", "ref_peak_vram_mib": "",
            })

            # 2. Base-C (Original C)
            c_st = R3_C_STATE / f"C_{ds}_{sd}.json"
            c_cf = D0 / f"cells/C_conf_{ds}_s{sd}.json"
            assert c_st.exists() and c_cf.exists()
            r_c = r3_rows[(ds, sd)]
            r_cv23 = v23_rows[("C", ds, sd)]
            manifest_rows.append({
                "method": "Base-C", "group": "ours_base", "in_paper_main": 1,
                "dataset": ds, "seed": sd, "source_tag": "R3_C_FROZEN",
                "artifact_type": "base_c_json",
                "artifact_path": str(c_st), "aux_path": str(c_cf),
                "has_full_scores": 1, "has_online_time": 1,
                "ref_TP": int(r_c["TP"]), "ref_FP": int(r_c["FP"]),
                "ref_F1": float(r_c["F1"]), "ref_MCC": float(r_c["MCC"]),
                "ref_adp_pm": float(r_cv23["adp_fixed_bg_pidsmaker"]),
                "ref_adp_ts": float(r_cv23["adp_fixed_bg_tie_safe"]),
                "ref_wall_sec": "", "ref_peak_rss_mib": "", "ref_peak_vram_mib": "",
            })

            # 3. 7 Untuned External Baselines
            for bl in EXT_BASELINES_7:
                csv_m = "VELOX_UNIFIED" if bl == "VELOX" else bl
                rr = unt_rows[(csv_m, ds, sd)]
                src = rr["source"]
                atype = "node_preds_npz"
                aux = ""
                if src == "DONE_STAGE7_EXISTING":
                    if bl == "THREATRACE" and ds == "THEIA_E3":
                        art = PM6_THEIA_EXPORTS / "THEIA_E3/THEIA_E3_threatrace_phase1_accept_seed0_node_preds.npz"
                    else:
                        art = PM6_THEIA_EXPORTS / f"{ds}/{ds}_{bl.lower()}_seed0_b1_node_preds.npz"
                elif src == "DONE_STAGE8B":
                    art = STAGE8_DIR / f"baselines_8b/cells/{bl}_{ds}_S0/node_preds.npz"
                elif src == "ALL8_5SEED_S1_S4":
                    art = STAGE9B_UNTUNED_DIR / f"cells/{bl}_{ds}_S{sd}/node_preds.npz"
                elif src == "STAGE9B_30OF30":
                    c9 = STAGE9_DIR / f"baselines_9b/cells/{bl}_{ds}_S{sd}/node_preds.npz"
                    c8 = STAGE8_DIR / f"baselines_8b/cells/{bl}_{ds}_S0/node_preds.npz"
                    if c9.exists():
                        art = c9
                    elif sd == 0 and c8.exists():
                        art = c8
                    elif bl == "ORTHRUS" and ds in ORTHRUS_LEGACY_RUNS and sd in ORTHRUS_LEGACY_RUNS[ds]:
                        art = ORTHRUS_LEGACY_RUNS[ds][sd]
                        aux = str(ORTHRUS_LEGACY_META[ds])
                        atype = "orthrus_legacy_p52"
                    else:
                        raise FileNotFoundError(f"Cannot resolve untuned {bl} {ds} S{sd} ({src})")
                else:
                    raise ValueError(f"Unknown untuned source={src} for {bl} {ds} S{sd}")
                assert art.exists(), f"Missing untuned artifact: {art}"
                manifest_rows.append({
                    "method": f"U_{bl}", "group": "ext_untuned", "in_paper_main": 1,
                    "dataset": ds, "seed": sd, "source_tag": src,
                    "artifact_type": atype,
                    "artifact_path": str(art), "aux_path": aux,
                    "has_full_scores": 1, "has_online_time": 0,
                    "ref_TP": int(rr["TP"]), "ref_FP": int(rr["FP"]),
                    "ref_F1": float(rr["F1"]), "ref_MCC": float(rr["MCC"]),
                    "ref_adp_pm": float(rr["adp_pidsmaker"]),
                    "ref_adp_ts": float(rr["adp_tie_safe"]),
                    "ref_wall_sec": rr.get("wall_sec", ""),
                    "ref_peak_rss_mib": rr.get("peak_rss_mib", ""),
                    "ref_peak_vram_mib": rr.get("peak_vram_mib", ""),
                })

            # 4. 7 Tuned External Baselines
            for bl in EXT_BASELINES_7:
                rr = tun_rows[(bl, ds, sd)]
                art = Path(rr["source_artifact"])
                assert art.exists(), f"Missing tuned artifact: {art}"
                manifest_rows.append({
                    "method": f"T_{bl}", "group": "ext_tuned", "in_paper_main": 1,
                    "dataset": ds, "seed": sd, "source_tag": rr["source"],
                    "artifact_type": "node_preds_npz",
                    "artifact_path": str(art), "aux_path": "",
                    "has_full_scores": 1, "has_online_time": 0,
                    "ref_TP": int(rr["TP"]), "ref_FP": int(rr["FP"]),
                    "ref_F1": float(rr["F1"]), "ref_MCC": float(rr["MCC"]),
                    "ref_adp_pm": float(rr["adp_pidsmaker"]),
                    "ref_adp_ts": float(rr["adp_tie_safe"]),
                    "ref_wall_sec": rr.get("wall_sec", ""),
                    "ref_peak_rss_mib": rr.get("peak_rss_mib", ""),
                    "ref_peak_vram_mib": rr.get("peak_vram_mib", ""),
                })

            # 5. 2 Internal-Only MSTC Methods (NEVER in Paper 1 main tables/figures!)
            p9g = STAGE9G_V1_DIR / f"cache/preds/{ds}_S{sd}.json"
            assert p9g.exists(), f"Missing MSTC 9g pred json: {p9g}"
            for m_int, csv_k in (("MSTC_Main", "M+G4_pair+G3_L"), ("MSTC_LowFP", "B+G4_pair+G3_L")):
                rr = unt_rows[(csv_k, ds, sd)]
                manifest_rows.append({
                    "method": m_int, "group": "internal_mstc", "in_paper_main": 0,
                    "dataset": ds, "seed": sd, "source_tag": rr["source"],
                    "artifact_type": "mstc_9g_json",
                    "artifact_path": str(p9g), "aux_path": csv_k,
                    "has_full_scores": 0, "has_online_time": 1,
                    "ref_TP": int(rr["TP"]), "ref_FP": int(rr["FP"]),
                    "ref_F1": float(rr["F1"]), "ref_MCC": float(rr["MCC"]),
                    "ref_adp_pm": float(rr["adp_pidsmaker"]),
                    "ref_adp_ts": float(rr["adp_tie_safe"]),
                    "ref_wall_sec": rr.get("wall_sec", ""),
                    "ref_peak_rss_mib": rr.get("peak_rss_mib", ""),
                    "ref_peak_vram_mib": rr.get("peak_vram_mib", ""),
                })

    write_csv(TABLES_DIR / "manifest_inputs.csv", manifest_rows)
    return manifest_rows


def load_11k8_cell(ds: str, sd: int, eval_u: set[str]) -> tuple[dict[str, int], dict[str, float], dict[str, str]]:
    """Exact bit-identical reconstruction of `11_k8 = S_sh U J_act_k8` from frozen v2.3 caches."""
    fe11 = json.loads((D23 / f"cells/FE_11_sh_{ds}_s{sd}.json").read_text(encoding="utf-8"))
    jtr = json.loads((D23 / f"cells/j_traj_{ds}.json").read_text(encoding="utf-8"))
    ct = json.loads((D0 / f"cells/C_trans_{ds}_s{sd}.json").read_text(encoding="utf-8"))
    c_cf = json.loads((D0 / f"cells/C_conf_{ds}_s{sd}.json").read_text(encoding="utf-8"))

    c_set = {norm_u(u) for u in fe11["c_uuids"]}
    c_conf = {norm_u(u): float(v) for u, v in c_cf["alert_conf"].items() if norm_u(u) in eval_u}
    s_sh_a = {norm_u(u): int(t) for u, t in fe11["s_alerts"].items() if norm_u(u) in eval_u}
    # Recover pure S_sh confidence (restore c_conf whenever J_act preempted C in FE_11_sh!)
    s_sh_c = {
        u: (c_conf[u] if (fe11["first_emit_source"].get(u) == "J_act" and u in c_conf) else float(fe11["alert_conf"][u]))
        for u in s_sh_a
    }
    t_conf = {norm_u(u): float(v) for u, v in ct["alert_conf"].items() if norm_u(u) in eval_u}
    ents8 = jtr["seeds"][str(sd)]["k8"]["entities"]
    jact8_a = {
        norm_u(u): int(v["j_act_emit_ns"])
        for u, v in ents8.items()
        if norm_u(u) in eval_u and v["j_act_emit_ns"] is not None
    }
    jact8_c = {u: float(t_conf[u]) for u in jact8_a}
    u_a, u_c, u_src = merge_first_emit(
        s_sh_a, s_sh_c, {u: ("C_and_S" if u in c_set else "S_minus_C") for u in s_sh_a},
        jact8_a, jact8_c, {u: "J_act_k8" for u in jact8_a},
    )
    return u_a, u_c, u_src


def load_base_c_cell(ds: str, sd: int, eval_u: set[str]) -> tuple[dict[str, int], dict[str, float]]:
    ref_c = json.loads((R3_C_STATE / f"C_{ds}_{sd}.json").read_text(encoding="utf-8"))
    c_cf = json.loads((D0 / f"cells/C_conf_{ds}_s{sd}.json").read_text(encoding="utf-8"))
    c_a = {norm_u(u): int(t) for u, t in ref_c["alerts"].items() if norm_u(u) in eval_u}
    c_c = {norm_u(u): float(v) for u, v in c_cf["alert_conf"].items() if norm_u(u) in eval_u}
    return c_a, c_c


def load_mstc_9g_cell(ds: str, sd: int, csv_k: str, eval_u: set[str]) -> tuple[dict[str, int], dict[str, float]]:
    d9g = json.loads((STAGE9G_V1_DIR / f"cache/preds/{ds}_S{sd}.json").read_text(encoding="utf-8"))
    t0_ns = int(d9g["t0_ns"])
    base_k = "M" if csv_k.startswith("M+") else "B"
    rules_k = "rules_M" if base_k == "M" else "rules_B"
    # Merge earliest relative timestamp across base, G4_pair, G3_L
    merged_rel: dict[str, int] = {}
    for mp in (d9g["bases"][base_k], d9g[rules_k]["G4_pair"], d9g[rules_k]["G3_L"]):
        for k, rel_ns in mp.items():
            u = norm_u(k.split(":", 1)[1] if ":" in k else k)
            if u not in eval_u:
                continue
            ts = t0_ns + int(rel_ns)
            if u not in merged_rel or ts < merged_rel[u]:
                merged_rel[u] = ts
    # Pool score R (or R_activity05) if available, else 0.0
    ps_r = {}
    for k, v in (d9g.get("pool_scores", {}).get("R") or {}).items():
        u = norm_u(k.split(":", 1)[1] if ":" in k else k)
        ps_r[u] = float(v)
    confs = {u: ps_r.get(u, 0.0) for u in merged_rel}
    return merged_rel, confs


def load_external_cell_vectors(
    rec: dict[str, Any],
    truth: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Load an external baseline cell onto canonical `eval_universe` vector:
    Returns `(pred_mask[N], aligned_scores[N], covered_eval_nodes, threshold_native)`.
    Uses exact `stage9b_eval_and_adp.py` semantics (max score on duplicate UUIDs; uncovered -> min - 1.0)."""
    n = int(truth["eval_universe"])
    u2p = truth["uuid_to_pos"]
    atype = rec["artifact_type"]
    art = Path(rec["artifact_path"])

    if atype == "node_preds_npz":
        with np.load(art, allow_pickle=True) as z:
            uuids_raw = np.asarray(z["node_uuid"], dtype=str)
            pred_raw = np.asarray(z["pred_binary"]).astype(bool)
            sc_raw = np.asarray(z["anomaly_score"], dtype=np.float64)
            thr = float(z["threshold_native"].item()) if "threshold_native" in z else float("nan")
        pred_mask = np.zeros(n, dtype=bool)
        scores = np.full(n, np.nan, dtype=np.float64)
        cov = 0
        for u_s, pb, sc in zip(uuids_raw.tolist(), pred_raw.tolist(), sc_raw.tolist()):
            pos = u2p.get(u_s.strip().upper())
            if pos is None:
                continue
            if pb:
                pred_mask[pos] = True
            if math.isnan(scores[pos]):
                cov += 1
                scores[pos] = sc
            elif sc > scores[pos]:
                scores[pos] = sc
        fin = scores[np.isfinite(scores)]
        fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
        scores = np.where(np.isfinite(scores), scores, fill)
        return pred_mask, scores, cov, thr

    if atype == "orthrus_legacy_p52":
        meta_p = Path(rec["aux_path"])
        with meta_p.open("rb") as fh:
            nid2uuid = pickle.load(fh)
        v = np.load(art / "selected_validation.npy")
        te = np.load(art / "test_events_raw.npy")
        val_max = float(np.max(v["score_raw"].astype(np.float64)))
        te_src = te["srcnode"].astype(np.int64, copy=False)
        te_dst = te["dstnode"].astype(np.int64, copy=False)
        te_s = te["score_raw"].astype(np.float64, copy=False)
        max_nid = int(max(int(te_src.max()), int(te_dst.max()))) + 1
        node_max = np.full(max_nid, -np.inf, dtype=np.float64)
        np.maximum.at(node_max, te_src, te_s)
        np.maximum.at(node_max, te_dst, te_s)
        act_nids = np.flatnonzero(np.isfinite(node_max))
        pred_mask = np.zeros(n, dtype=bool)
        scores = np.full(n, np.nan, dtype=np.float64)
        cov = 0
        for nid in act_nids.tolist():
            u = nid2uuid.get(nid)
            if u is None:
                continue
            pos = u2p.get(str(u).strip().upper())
            if pos is None:
                continue
            sc = float(node_max[nid])
            if sc > val_max:
                pred_mask[pos] = True
            if math.isnan(scores[pos]):
                cov += 1
                scores[pos] = sc
            elif sc > scores[pos]:
                scores[pos] = sc
        fin = scores[np.isfinite(scores)]
        fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
        scores = np.where(np.isfinite(scores), scores, fill)
        return pred_mask, scores, cov, val_max

    raise ValueError(f"Unsupported external artifact_type={atype}")
