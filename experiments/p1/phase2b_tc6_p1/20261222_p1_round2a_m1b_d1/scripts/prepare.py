#!/usr/bin/env python3
"""Step 1 (Prepare): Export 7 default baselines (210 cells) + 9G + P1 + tuned snapshot
into baseline_by_dataset.csv (zero model computation, strict read-only inputs).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

MSTC_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1")
OUT_ROOT = MSTC_ROOT / "phase2b_tc6_p1" / "20261222_p1_round2a_m1b_d1"

ALL8_UNTUNED_CSV = MSTC_ROOT / "phase2b_tc6_stage9b_all8" / "20261221_5baselines_s1_s4" / "all8_5seed_cells.csv"
STAGE9G_CELLS_CSV = MSTC_ROOT / "phase2b_tc6_stage9g" / "20261221_stage9g_freeze" / "cells.csv"
STAGE9G_RANKING_CSV = MSTC_ROOT / "phase2b_tc6_stage9g" / "20261221_stage9g_freeze" / "ranking.csv"
P1_OPT_CELLS_CSV = MSTC_ROOT / "phase2b_tc6_p1" / "20261222_p1_cpu_ablation" / "opt_cells.csv"
TUNED_DIR = MSTC_ROOT / "phase2b_tc6_stage9b_all8" / "20261222_all7_tuned_5seed"
TUNED_CELLS_CSV = TUNED_DIR / "all8_tuned_5seed_cells.csv"
TUNED_CELLS_SUBDIR = TUNED_DIR / "cells"

BASELINES_7: tuple[str, ...] = (
    "ORTHRUS",
    "VELOX_UNIFIED",
    "MAGIC",
    "THREATRACE",
    "FLASH",
    "NODLINK",
    "KAIROS",
)
DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
P1_REF_CONFIGS: tuple[str, ...] = (
    "P1/H",
    "P0/H",
    "P1/H-no-floor",
    "P1/H+G3",
)
TUNED_METHOD_MAP: dict[str, str] = {
    "ORTHRUS": "ORTHRUS",
    "VELOX": "VELOX_UNIFIED",
    "VELOX_UNIFIED": "VELOX_UNIFIED",
    "MAGIC": "MAGIC",
    "THREATRACE": "THREATRACE",
    "FLASH": "FLASH",
    "NODLINK": "NODLINK",
    "KAIROS": "KAIROS",
}


def _fmt_float(val: float | None, digits: int = 6) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "NA"
    return f"{val:.{digits}f}"


def _mean_std_ddof1(vals: list[float]) -> tuple[float | None, float | None, str]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None, "NA"
    m = float(np.mean(clean))
    if len(clean) >= 2:
        s = float(np.std(clean, ddof=1))
        return m, s, f"{m:.6f} ± {s:.6f}"
    return m, None, f"{m:.6f} ± NA"


def _aggregate_group(
    df_sub: pd.DataFrame,
    track: str,
    method: str,
    ds: str,
    has_q0: bool,
) -> dict[str, Any]:
    n_seeds = int(len(df_sub))
    sum_tp = int(df_sub["TP"].sum())
    sum_fp = int(df_sub["FP"].sum())
    denom = float(n_seeds) if n_seeds > 0 else 1.0
    mean_tp = sum_tp / denom
    mean_fp = sum_fp / denom
    if (sum_tp + sum_fp) > 0:
        pooled_prec_str = f"{(sum_tp / float(sum_tp + sum_fp)):.6f}"
    else:
        pooled_prec_str = "NA"

    mcc_m, mcc_s, mcc_pm = _mean_std_ddof1(df_sub["MCC"].astype(float).tolist())
    adp_vals = [
        float(v)
        for v in df_sub["adp_pidsmaker"].tolist()
        if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "NaN")
    ]
    adp_m, adp_s, adp_pm = _mean_std_ddof1(adp_vals)

    if has_q0 and "Q0" in df_sub.columns:
        q0_vals = [
            float(v)
            for v in df_sub["Q0"].tolist()
            if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "NaN")
        ]
        q0_m, q0_s, q0_pm = _mean_std_ddof1(q0_vals)
    else:
        q0_m, q0_s, q0_pm = None, None, "NA"

    return {
        "track": track,
        "method": method,
        "dataset": ds,
        "n_seeds": n_seeds,
        "sum_TP": sum_tp,
        "sum_FP": sum_fp,
        "mean_TP_per_seed": f"{mean_tp:.2f}",
        "mean_FP_per_seed": f"{mean_fp:.2f}",
        "pooled_PREC": pooled_prec_str,
        "MCC_mean": _fmt_float(mcc_m, 6),
        "MCC_std": _fmt_float(mcc_s, 6),
        "MCC_mean_pm_std": mcc_pm,
        "adp_pidsmaker_mean": _fmt_float(adp_m, 6),
        "adp_pidsmaker_std": _fmt_float(adp_s, 6),
        "adp_pidsmaker_mean_pm_std": adp_pm,
        "Q0_mean": _fmt_float(q0_m, 6),
        "Q0_std": _fmt_float(q0_s, 6),
        "Q0_mean_pm_std": q0_pm,
    }


def _macro_mcc_5seed(df_cells: pd.DataFrame) -> tuple[float, float, int, int]:
    """Per-seed equal-weight mean across 6 datasets, then 5-seed mean ± std (ddof=1)."""
    seed_means = []
    for s in (0, 1, 2, 3, 4):
        sub = df_cells[df_cells["seed"] == s]
        assert len(sub) == 6, f"Expected 6 datasets for seed {s}, got {len(sub)}"
        seed_means.append(float(sub["MCC"].mean()))
    return (
        float(np.mean(seed_means)),
        float(np.std(seed_means, ddof=1)),
        int(df_cells["TP"].sum()),
        int(df_cells["FP"].sum()),
    )


def _load_tuned_snapshot() -> pd.DataFrame:
    """Read-only snapshot of currently completed tuned baseline cells (no waiting)."""
    records: dict[tuple[str, str, int], dict[str, Any]] = {}

    if TUNED_CELLS_CSV.exists():
        df_t = pd.read_csv(TUNED_CELLS_CSV)
        df_t = df_t[df_t["run_status"] == "DONE"]
        for _, row in df_t.iterrows():
            raw_m = str(row["method"])
            if raw_m not in TUNED_METHOD_MAP:
                continue
            m_norm = TUNED_METHOD_MAP[raw_m]
            ds = str(row["dataset"])
            seed = int(row["seed"])
            records[(m_norm, ds, seed)] = {
                "method": m_norm,
                "dataset": ds,
                "seed": seed,
                "TP": int(row["TP"]),
                "FP": int(row["FP"]),
                "MCC": float(row["MCC"]),
                "adp_pidsmaker": float(row["adp_pidsmaker"]) if pd.notna(row["adp_pidsmaker"]) else None,
            }

    if TUNED_CELLS_SUBDIR.exists():
        for cell_dir in sorted(TUNED_CELLS_SUBDIR.iterdir()):
            if not cell_dir.is_dir():
                continue
            st_p = cell_dir / "STATUS.json"
            ev_p = cell_dir / "unified_eval.json"
            if not (st_p.exists() and ev_p.exists()):
                continue
            try:
                st = json.loads(st_p.read_text(encoding="utf-8"))
                if st.get("status") != "DONE":
                    continue
                ev = json.loads(ev_p.read_text(encoding="utf-8"))
                raw_m = str(ev.get("baseline", ""))
                if raw_m not in TUNED_METHOD_MAP:
                    continue
                m_norm = TUNED_METHOD_MAP[raw_m]
                ds = str(ev["dataset"])
                seed = int(ev["seed"])
                records[(m_norm, ds, seed)] = {
                    "method": m_norm,
                    "dataset": ds,
                    "seed": seed,
                    "TP": int(ev["TP"]),
                    "FP": int(ev["FP"]),
                    "MCC": float(ev["MCC"]),
                    "adp_pidsmaker": float(ev["adp_pidsmaker"]) if ev.get("adp_pidsmaker") is not None else None,
                }
            except Exception:
                # Ignore any cell currently mid-write by the GPU queues
                continue

    if not records:
        return pd.DataFrame(columns=["method", "dataset", "seed", "TP", "FP", "MCC", "adp_pidsmaker"])
    return pd.DataFrame(list(records.values()))


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []

    # 1. Seven default baselines (210 cells) from all8_5seed_cells.csv
    df_all8 = pd.read_csv(ALL8_UNTUNED_CSV)
    df_b7 = df_all8[df_all8["method"].isin(BASELINES_7)].copy()
    assert (df_b7["run_status"] == "DONE").all(), "Non-DONE row found in 7 default baselines!"
    df_b7 = df_b7.drop_duplicates(subset=["method", "dataset", "seed"], keep="first")
    assert len(df_b7) == 210, f"Expected 210 deduplicated cells for 7 baselines, got {len(df_b7)}"
    for m in BASELINES_7:
        for ds in DS_ORDER:
            sub = df_b7[(df_b7["method"] == m) & (df_b7["dataset"] == ds)]
            assert len(sub) == 5, f"Expected 5 seeds for {m} {ds}, got {len(sub)}"
            out_rows.append(_aggregate_group(sub, "untuned_default_7", m, ds, has_q0=False))

    # 2. Stage 9G freeze (9G Main & 9G LowFP) from stage9g_freeze/cells.csv + ranking.csv
    df_9g = pd.read_csv(STAGE9G_CELLS_CSV)
    df_9gr = pd.read_csv(STAGE9G_RANKING_CSV)
    df_9gr_cell = df_9gr[(df_9gr["row_type"] == "cell") & (df_9gr["method"] == "MSTC_R_activity05")][
        ["dataset", "seed", "adp_pidsmaker"]
    ].copy()
    df_9gr_cell["seed"] = df_9gr_cell["seed"].astype(int)
    df_9gr_cell["adp_pidsmaker"] = df_9gr_cell["adp_pidsmaker"].astype(float)

    for raw_name, disp_name in (("M+G4_pair+G3_L", "9G Main"), ("B+G4_pair+G3_L", "9G LowFP")):
        sub_m = df_9g[df_9g["method"] == raw_name].copy()
        sub_m = sub_m.drop_duplicates(subset=["dataset", "seed"], keep="first")
        assert len(sub_m) == 30, f"Expected 30 cells for {disp_name}, got {len(sub_m)}"
        sub_m["seed"] = sub_m["seed"].astype(int)
        sub_m = sub_m.merge(df_9gr_cell, on=["dataset", "seed"], how="left", validate="one_to_one")
        assert sub_m["adp_pidsmaker"].notna().all(), f"Missing ADP for {disp_name}"
        if disp_name == "9G Main":
            mcc_m, mcc_s, stp, sfp = _macro_mcc_5seed(sub_m)
            assert stp == 260 and sfp == 838, f"9G Main TP/FP mismatch: {stp}/{sfp}"
            assert abs(mcc_m - 0.161268) < 1e-5, f"9G Main MCC mismatch: {mcc_m:.6f}"
            print(f"[CHECK PASS] 9G Main = {stp}/{sfp} (macro MCC = {mcc_m:.6f} ± {mcc_s:.6f})")
        for ds in DS_ORDER:
            sub = sub_m[sub_m["dataset"] == ds]
            assert len(sub) == 5
            out_rows.append(_aggregate_group(sub, "stage9g_freeze", disp_name, ds, has_q0=False))

    # 3. P1 reference configs from opt_cells.csv
    df_opt = pd.read_csv(P1_OPT_CELLS_CSV)
    for cfg in P1_REF_CONFIGS:
        sub_c = df_opt[df_opt["config"] == cfg].copy()
        sub_c = sub_c.drop_duplicates(subset=["dataset", "seed"], keep="first")
        assert len(sub_c) == 30, f"Expected 30 cells for {cfg}, got {len(sub_c)}"
        sub_c["Q0"] = sub_c["adp_online_queue_q0"]
        if cfg == "P1/H":
            mcc_m, mcc_s, stp, sfp = _macro_mcc_5seed(sub_c)
            assert stp == 526 and sfp == 1144, f"P1/H TP/FP mismatch: {stp}/{sfp}"
            assert abs(mcc_m - 0.269594) < 1e-5, f"P1/H MCC mismatch: {mcc_m:.6f}"
            print(f"[CHECK PASS] P1/H    = {stp}/{sfp} (macro MCC = {mcc_m:.6f} ± {mcc_s:.6f})")
        for ds in DS_ORDER:
            sub = sub_c[sub_c["dataset"] == ds]
            assert len(sub) == 5
            out_rows.append(_aggregate_group(sub, "p1_ref", cfg, ds, has_q0=True))

    # 4. Tuned snapshot (completed cells only, strictly non-blocking)
    df_tuned = _load_tuned_snapshot()
    print(f"[INFO] Tuned snapshot completed cells: {len(df_tuned)}/210")
    for m in BASELINES_7:
        for ds in DS_ORDER:
            sub = df_tuned[(df_tuned["method"] == m) & (df_tuned["dataset"] == ds)]
            if len(sub) == 0:
                continue
            out_rows.append(_aggregate_group(sub, "tuned_snapshot", f"{m}_tuned", ds, has_q0=False))

    # Write CSV atomically
    fieldnames = [
        "track",
        "method",
        "dataset",
        "n_seeds",
        "sum_TP",
        "sum_FP",
        "mean_TP_per_seed",
        "mean_FP_per_seed",
        "pooled_PREC",
        "MCC_mean",
        "MCC_std",
        "MCC_mean_pm_std",
        "adp_pidsmaker_mean",
        "adp_pidsmaker_std",
        "adp_pidsmaker_mean_pm_std",
        "Q0_mean",
        "Q0_std",
        "Q0_mean_pm_std",
    ]
    out_csv = OUT_ROOT / "baseline_by_dataset.csv"
    tmp_csv = OUT_ROOT / f".baseline_by_dataset.{os.getpid()}.csv"
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    os.replace(tmp_csv, out_csv)

    # Validate zero NaN / PENDING in written CSV
    txt = out_csv.read_text(encoding="utf-8")
    assert "NaN" not in txt and "nan" not in txt.lower().replace("nano", ""), "Found NaN in baseline_by_dataset.csv!"
    assert "PENDING" not in txt, "Found PENDING in baseline_by_dataset.csv!"
    print(f"[OK] Wrote {out_csv} ({len(out_rows)} rows)")

    # Print the 42-row default baseline table (7 baselines x 6 datasets)
    print("\n=== 7 DEFAULT BASELINES x 6 DATASETS (42 ROWS) ===")
    print("| Method | Dataset | Seeds | ΣTP | ΣFP | TP/5 | FP/5 | PREC | MCC (mean ± std) | ADP_pidsmaker (mean ± std) | Q0 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in out_rows:
        if r["track"] != "untuned_default_7":
            continue
        print(
            f"| `{r['method']}` | `{r['dataset']}` | {r['n_seeds']} | {r['sum_TP']} | {r['sum_FP']} | "
            f"{r['mean_TP_per_seed']} | {r['mean_FP_per_seed']} | {r['pooled_PREC']} | "
            f"{r['MCC_mean_pm_std']} | {r['adp_pidsmaker_mean_pm_std']} | {r['Q0_mean_pm_std']} |"
        )


if __name__ == "__main__":
    main()
