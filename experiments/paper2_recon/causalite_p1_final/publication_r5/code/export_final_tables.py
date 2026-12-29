#!/usr/bin/env python3
"""Export Final Publication-Grade LaTeX Tables (`publication_r5`) & Compile 450-DPI Preview PNGs.

Reads strictly from frozen CSV artifacts (ZERO retraining, ZERO re-inference, ZERO recomputation):
  - `$P1/tables/*.csv`
  - `$V23/tables/ch3_paper.csv` and `$V23/ch3_ablation.csv`
  - `$DP1/review/out/inverse.csv`
  - Historical per-seed raw CSV (`all8_tuned_5seed_cells.csv`)

Writes strictly to `$P1/publication_r5/tables/` and `$P1/publication_r5/table_pngs/`:
  - Individual TeX fragments:
      1. `tab2_overall.tex`        (Table 2: 16 submission methods, CCF-A bold/underline, Base-C SD=0.0171)
      2. `tab3_per_dataset.tex`    (Tables 3(a) E3 & 3(b) E5 with `Empty /5` column & bold/underline)
      3. `tab4_review_cost.tex`    (Table 4: Refined 3-panel review-cost table with Cost Ratio Other/CL)
      4. `tab5_efficiency.tex`     (Tables 5(a) CausaLite S0 & 5(b) protocol-separated cross-system, KAIROS 6,919.5s)
      5. `tab6_ablation.tex`       (Table 6: Single-module + complete width-16 2x2 + CausaLite Top-8, Base-C SD=0.0171)
      6. `tabA_pair_full.tex`      (Appendix Table A1: Full 15-comparator paired inspection cost)
  - Standalone combined TeX: `tab_CausaLite_final.tex` (proper `\addtocounter{table}{-1}` subtable numbering)
  - 2-pass compiled PDF: `CausaLite_Tables_Final.pdf` (8 pages: Tables 2, 3a, 3b, 4, 5a, 5b, 6, A1)
  - 450-DPI single-page PNGs in `$R5/table_pngs/` via `pdftoppm -png -r 450`

Hard Purification Guarantees:
  - Reader-facing public name strictly `CausaLite`.
  - Standard half-up rounding (`ROUND_HALF_UP`) so boundary values (`0.017050... -> 0.0171`, `6919.45 -> 6,919.5`)
    are completely consistent across tables and prose.
  - ZERO occurrences of `11_k8`, `11\\_k8`, or `MSTC` anywhere in generated `.tex` or `.pdf` files.
"""
from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import math
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO = (Path(__file__).resolve().parents[5])
P1_DIR = REPO / "experiments/paper2_recon/causalite_p1_final"
P1_TABLES = P1_DIR / "tables"
V23_DIR = REPO / "experiments/paper2_recon/thesis_trans_23"
DP1_REVIEW_OUT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[5] / "paper/P1/results"))) / "causalite_p1_final/review/out")
R5_DIR = P1_DIR / "publication_r5"
OUT_TABLES = R5_DIR / "tables"
OUT_PNGS = R5_DIR / "table_pngs"

TUNED_RAW_CSV = REPO / "experiments/p1/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/all8_tuned_5seed_cells.csv"
TOTAL_NEG_30 = 25_635_290

EXT_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
EXT_SC = {
    "THREATRACE": "\\textsc{ThreaTrace}",
    "NODLINK": "\\textsc{NodLink}",
    "MAGIC": "\\textsc{Magic}",
    "FLASH": "\\textsc{Flash}",
    "KAIROS": "\\textsc{Kairos}",
    "ORTHRUS": "\\textsc{Orthrus}",
    "VELOX": "\\textsc{Velox}",
}
E3_DATASETS = ("CADETS_E3", "CLEARSCOPE_E3", "THEIA_E3")
E5_DATASETS = ("CADETS_E5", "CLEARSCOPE_E5", "THEIA_E5")
ALL_DS_EFF = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
DS_PAPER = {
    "CADETS_E3": "E3-CADETS",
    "CLEARSCOPE_E3": "E3-CLEARSCOPE",
    "THEIA_E3": "E3-THEIA",
    "CADETS_E5": "E5-CADETS",
    "CLEARSCOPE_E5": "E5-CLEARSCOPE",
    "THEIA_E5": "E5-THEIA",
}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fhu(val: float, dec: int, *, comma: bool = False) -> str:
    """Standard half-up numeric formatting (avoids Python round-half-to-even drift on .xx5)."""
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    d = Decimal(f"{val:.12f}").quantize(q, rounding=ROUND_HALF_UP)
    if comma:
        return f"{d:,.{dec}f}" if dec > 0 else f"{int(d):,}"
    return f"{d:.{dec}f}" if dec > 0 else str(int(d))


def fmt_compact_cnt(v: float, *, dec_small: int = 1) -> str:
    if v >= 10_000:
        return f"{fhu(v / 1000.0, 0, comma=True)}k"
    if v >= 1_000:
        return f"{fhu(v / 1000.0, 1)}k"
    return fhu(v, dec_small, comma=True)


def write_tex(name: str, lines: list[str]) -> Path:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines).rstrip() + "\n"
    low = text.lower()
    for bad in ("11_k8", "11\\_k8", "mstc"):
        assert bad not in low, f"Banned token {bad!r} found in {name}!"
    p = OUT_TABLES / name
    p.write_text(text, encoding="utf-8")
    print(f"[R5-TEX] Wrote {p.name} ({len(lines)} lines)", flush=True)
    return p


def rank_top2(vals: list[tuple[str, float | None]], *, higher_better: bool = True, tol: float = 1e-12) -> tuple[set[str], set[str]]:
    valid = [(k, v) for k, v in vals if v is not None and math.isfinite(v)]
    if not valid:
        return set(), set()
    uniq = sorted({v for _, v in valid}, reverse=higher_better)
    dedup: list[float] = []
    for u in uniq:
        if not dedup or abs(u - dedup[-1]) > tol:
            dedup.append(u)
    best_v = dedup[0]
    best_k = {k for k, v in valid if abs(v - best_v) <= tol}
    sec_k: set[str] = set()
    if len(dedup) >= 2:
        sec_v = dedup[1]
        sec_k = {k for k, v in valid if abs(v - sec_v) <= tol}
    return best_k, sec_k


def decorate(s: str, key: str, best_k: set[str], sec_k: set[str]) -> str:
    if key in best_k:
        return f"\\textbf{{{s}}}"
    if key in sec_k:
        return f"\\underline{{{s}}}"
    return s


def compute_exact_basec_and_ours_sd() -> dict[str, float]:
    """Compute exact unrounded 5-seed Macro MCC SD (ddof=1) directly from ch3_ablation.csv."""
    rows = read_csv(V23_DIR / "ch3_ablation.csv")
    out: dict[str, float] = {}
    for m_raw, m_key in (("C", "Base-C"), ("11_k8", "11_k8")):
        by_sd: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            if r["method"] == m_raw:
                by_sd[int(r["seed"])].append(float(r["MCC"]))
        sd_means = [sum(by_sd[s]) / len(by_sd[s]) for s in sorted(by_sd)]
        out[m_key] = statistics.stdev(sd_means)
    assert fhu(out["Base-C"], 4) == "0.0171", f"Unexpected Base-C SD: {out['Base-C']}"
    return out


# =============================================================================
# 1. Table 2: Overall 16-Method Detection Comparison (`tab2_overall.tex`)
# =============================================================================

def build_tab2_overall(exact_sds: dict[str, float]) -> list[str]:
    macro = {r["method"]: r for r in read_csv(P1_TABLES / "p1_macro_table.csv")}
    pooled = {r["method"]: r for r in read_csv(P1_TABLES / "p1_pooled_table.csv")}
    full_combo = {
        r["method"]: r
        for r in read_csv(P1_TABLES / "p1_ranking_full.csv")
        if r["track"] == "full_combo"
    }
    abl_mac = {
        r["method"]: r
        for r in read_csv(P1_TABLES / "p1_ablation.csv")
        if r["scope"] == "MACRO_6"
    }

    # Verify exact Tuned (T) 210-run breakdown from disk
    t5 = read_csv(TUNED_RAW_CSV)
    src_cnt: dict[str, int] = defaultdict(int)
    for r in t5:
        if r["method"] in EXT_7:
            src_cnt[r["source"]] += 1
    assert src_cnt["rerun_tuned"] == 170 and src_cnt["rerun_default_fallback"] == 25 and src_cnt["reused_b1_identical"] == 15

    row_order: list[tuple[str, str, str]] = []
    for bl in EXT_7:
        row_order.append((f"U_{bl}", EXT_SC[bl], "Default"))
    for bl in EXT_7:
        sfx = "$^*$" if bl == "FLASH" else ""
        row_order.append((f"T_{bl}", f"{EXT_SC[bl]}{sfx}", "Tuned"))
    row_order.append(("Base-C", "\\textsc{Base-C}", "Base"))
    row_order.append(("11_k8", "\\textbf{\\textsc{CausaLite}}", "Full"))

    recs: dict[str, dict[str, Any]] = {}
    for m, _, _ in row_order:
        pr = pooled[m]
        mr = macro[m]
        fc = full_combo[m]
        tp_s = int(pr["Pooled_TP"]) / 5.0
        fp_s = int(pr["Pooled_FP"]) / 5.0
        p_pct = float(pr["Pooled_P"]) * 100.0
        r_pct = float(pr["Pooled_R"]) * 100.0
        pf1_pct = float(pr["Pooled_F1"]) * 100.0
        fpr_pct = (int(pr["Pooled_FP"]) / float(TOTAL_NEG_30)) * 100.0
        mf1_pct = float(mr["Macro_F1_mean"]) * 100.0
        mmcc = float(mr["Macro_MCC_mean"])
        mmcc_sd = exact_sds[m] if m in exact_sds else float(mr["Macro_MCC_sd"])
        hits = int(mr["Hits_60"])
        adp_c = float(fc["macro_adp_pidsmaker"])
        adp_q0: float | None = None
        if m in ("11_k8", "Base-C"):
            adp_q0 = float(abl_mac[m]["adp_online_queue_q0_mean"])
        is_zero = (int(pr["Pooled_Alerts"]) == 0)
        recs[m] = dict(
            tp_s=tp_s, fp_s=fp_s, p_pct=p_pct, r_pct=r_pct, pf1_pct=pf1_pct,
            fpr_pct=fpr_pct, mf1_pct=mf1_pct, mmcc=mmcc, mmcc_sd=mmcc_sd,
            hits=hits, adp_c=adp_c, adp_q0=adp_q0, is_zero=is_zero,
        )

    b_tp, s_tp = rank_top2([(m, recs[m]["tp_s"]) for m, _, _ in row_order], higher_better=True)
    b_fp, s_fp = rank_top2([(m, None if recs[m]["is_zero"] else recs[m]["fp_s"]) for m, _, _ in row_order], higher_better=False)
    b_p, s_p = rank_top2([(m, None if recs[m]["is_zero"] else recs[m]["p_pct"]) for m, _, _ in row_order], higher_better=True)
    b_r, s_r = rank_top2([(m, recs[m]["r_pct"]) for m, _, _ in row_order], higher_better=True)
    b_pf1, s_pf1 = rank_top2([(m, recs[m]["pf1_pct"]) for m, _, _ in row_order], higher_better=True)
    b_fpr, s_fpr = rank_top2([(m, None if recs[m]["is_zero"] else recs[m]["fpr_pct"]) for m, _, _ in row_order], higher_better=False)
    b_mf1, s_mf1 = rank_top2([(m, recs[m]["mf1_pct"]) for m, _, _ in row_order], higher_better=True)
    b_q0, s_q0 = rank_top2([(m, recs[m]["adp_q0"]) for m, _, _ in row_order], higher_better=True)
    b_adp, s_adp = rank_top2([(m, recs[m]["adp_c"]) for m, _, _ in row_order], higher_better=True)
    b_mcc, s_mcc = rank_top2([(m, recs[m]["mmcc"]) for m, _, _ in row_order], higher_better=True)
    b_hit, s_hit = rank_top2([(m, float(recs[m]["hits"])) for m, _, _ in row_order], higher_better=True)

    lines = [
        "% Table 2: Overall six-dataset, five-seed detection performance across 16 submission methods.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Six-dataset, five-seed overall detection performance across 16 submission configurations (7 Default and 7 Tuned PIDS baselines, \\textsc{Base-C}, and \\textsc{CausaLite}). \\emph{Per seed} reports mean TP/FP totals per 6-dataset run; \\emph{Pooled} reports micro-averaged Precision, Recall, F1, and FPR across all 30 runs ($25{,}635{,}290$ negative node-runs); \\emph{Macro} reports same-seed six-dataset macro averages then five-seed means ($\\pm$ sample SD, $\\mathrm{ddof}=1$). Best values are \\textbf{bold} and second-best are \\underline{underlined}. Across the 210 Tuned baseline runs (7 baselines $\\times$ 30 runs), 170 used newly tuned parameters, 25 fell back to default parameters on validation failure, and 15 reused identical baseline-1 configurations. $^*$Tuned \\textsc{Flash} emits zero alerts across all 30 runs (Precision undefined, excluded from lowest-FP/FPR ranking). $^{\\dagger}\\mathrm{ADP}_{c}$ evaluates alert-promoted full-universe ranking under a fixed \\textsc{Base-C} background for \\textsc{CausaLite} (and each baseline's own alert-promoted background), whereas $\\mathrm{ADP}_{Q0}$ evaluates the streaming alert queue alone.}",
        "\\label{tab:overall}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.3pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}ll|rr|rrrr|rrrr|r@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c|}{\\textbf{Per seed}} & \\multicolumn{4}{c|}{\\textbf{Pooled (\\%)}} & \\multicolumn{4}{c|}{\\textbf{Macro (6 DS $\\times$ 5 Seeds)}} & \\textbf{Hits} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}",
        "\\textbf{Method} & \\textbf{Setting} & \\textbf{TP}$\\uparrow$ & \\textbf{FP}$\\downarrow$ & \\textbf{P}$\\uparrow$ & \\textbf{R}$\\uparrow$ & \\textbf{F1}$\\uparrow$ & \\textbf{FPR}$\\downarrow$ & \\textbf{F1 (\\%)}$\\uparrow$ & $\\mathbf{ADP}_{Q0}\\uparrow$ & $\\mathbf{ADP}_{c}^{\\dagger}\\uparrow$ & \\textbf{MCC ($\\pm$SD)}$\\uparrow$ & \\textbf{/60}$\\uparrow$ \\\\",
        "\\midrule",
    ]

    for m, disp, setting in row_order:
        if m in ("T_THREATRACE", "Base-C"):
            lines.append("\\midrule")
        r = recs[m]
        tp_s = decorate(fhu(r["tp_s"], 1), m, b_tp, s_tp)
        fp_raw = "0.0$^*$" if r["is_zero"] else fmt_compact_cnt(r["fp_s"], dec_small=1)
        fp_s = fp_raw if r["is_zero"] else decorate(fp_raw, m, b_fp, s_fp)
        p_s = "---" if r["is_zero"] else decorate(fhu(r["p_pct"], 2), m, b_p, s_p)
        r_s = decorate(fhu(r["r_pct"], 2), m, b_r, s_r)
        pf1_s = decorate(fhu(r["pf1_pct"], 2), m, b_pf1, s_pf1)
        fpr_raw = "0.0000$^*$" if r["is_zero"] else fhu(r["fpr_pct"], 4)
        fpr_s = fpr_raw if r["is_zero"] else decorate(fpr_raw, m, b_fpr, s_fpr)
        mf1_s = decorate(fhu(r["mf1_pct"], 2), m, b_mf1, s_mf1)
        q0_s = "---" if r["adp_q0"] is None else decorate(fhu(r["adp_q0"], 4), m, b_q0, s_q0)
        adp_s = decorate(fhu(r["adp_c"], 4), m, b_adp, s_adp)
        mcc_core = f"{fhu(r['mmcc'], 4)}$\\pm${fhu(r['mmcc_sd'], 4)}"
        mcc_s = decorate(mcc_core, m, b_mcc, s_mcc)
        hit_s = decorate(f"{r['hits']}/60", m, b_hit, s_hit)
        lines.append(
            f"{disp} & {setting} & {tp_s} & {fp_s} & {p_s} & {r_s} & {pf1_s} & {fpr_s} "
            f"& {mf1_s} & {q0_s} & {adp_s} & {mcc_s} & {hit_s} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    write_tex("tab2_overall.tex", lines)
    return lines


# =============================================================================
# 2. Table 3(a) & 3(b): Per-Dataset Five-Seed Breakdown (`tab3_per_dataset.tex`)
# =============================================================================

def build_tab3_per_dataset() -> tuple[list[str], list[str]]:
    tun_raw = read_csv(TUNED_RAW_CSV)
    v23_raw = read_csv(V23_DIR / "ch3_ablation.csv")
    pds_ref = {(r["method"], r["dataset"]): r for r in read_csv(P1_TABLES / "p1_per_dataset.csv")}

    per_seed: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in tun_raw:
        if r["method"] in EXT_7:
            per_seed[(f"T_{r['method']}", r["dataset"])].append(r)
    for r in v23_raw:
        if r["method"] == "11_k8":
            per_seed[("11_k8", r["dataset"])].append(r)
        elif r["method"] == "C":
            per_seed[("Base-C", r["dataset"])].append(r)

    sys_order = [
        ("T_THREATRACE", EXT_SC["THREATRACE"]),
        ("T_NODLINK", EXT_SC["NODLINK"]),
        ("T_MAGIC", EXT_SC["MAGIC"]),
        ("T_FLASH", f"{EXT_SC['FLASH']}$^*$"),
        ("T_KAIROS", EXT_SC["KAIROS"]),
        ("T_ORTHRUS", EXT_SC["ORTHRUS"]),
        ("T_VELOX", EXT_SC["VELOX"]),
        ("Base-C", "\\textsc{Base-C}"),
        ("11_k8", "\\textbf{\\textsc{CausaLite}}"),
    ]

    def _emit(ds_list: tuple[str, ...], tag: str, label: str, caption: str) -> list[str]:
        out = [
            f"% Table 3({tag}): Per-dataset five-seed breakdown ({', '.join(DS_PAPER[d] for d in ds_list)}).",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.8pt}",
            "\\renewcommand{\\arraystretch}{1.06}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{@{}l|rrrr|rrr|rr|r@{}}",
            "\\toprule",
            "\\textbf{System} & \\multicolumn{4}{c|}{\\textbf{MCC (5 Seeds)}} & \\multicolumn{3}{c|}{\\textbf{Precision (\\%, 5 Seeds)}} & \\textbf{TP} & \\textbf{FP} & \\textbf{Empty} \\\\",
            " & Mean & Min & Max & SD & Mean & Min & Max & Mean & Mean & /5 \\\\",
            "\\midrule",
        ]
        for d_idx, ds in enumerate(ds_list):
            if d_idx > 0:
                out.append("\\midrule")
            out.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textbf{{\\texttt{{{DS_PAPER[ds]}}}}}}} \\\\")
            stats_by_m: dict[str, dict[str, Any]] = {}
            for m, _ in sys_order:
                rs = per_seed[(m, ds)]
                assert len(rs) == 5
                mccs = [float(x["MCC"]) for x in rs]
                precs = [float(x["Precision"]) * 100.0 for x in rs]
                tps = [float(x["TP"]) for x in rs]
                fps = [float(x["FP"]) for x in rs]
                n_empty = sum(1 for x in rs if int(x["TP"]) + int(x["FP"]) == 0)
                mcc_mu = sum(mccs) / 5.0
                mcc_sd = statistics.stdev(mccs)
                p_mu = sum(precs) / 5.0
                tp_mu = sum(tps) / 5.0
                fp_mu = sum(fps) / 5.0
                ref = pds_ref[(m, ds)]
                assert abs(mcc_mu - float(ref["MCC_mean"])) < 1e-4
                assert abs(tp_mu - float(ref["TP_mean"])) < 0.05
                all_zero = (n_empty == 5)
                stats_by_m[m] = dict(
                    mcc_mu=mcc_mu, mcc_min=min(mccs), mcc_max=max(mccs), mcc_sd=mcc_sd,
                    p_mu=p_mu, p_min=min(precs), p_max=max(precs),
                    tp_mu=tp_mu, fp_mu=fp_mu, n_empty=n_empty, all_zero=all_zero,
                )

            b_mcc, s_mcc = rank_top2([(m, stats_by_m[m]["mcc_mu"]) for m, _ in sys_order], higher_better=True)
            b_pmu, s_pmu = rank_top2(
                [(m, None if stats_by_m[m]["all_zero"] else stats_by_m[m]["p_mu"]) for m, _ in sys_order],
                higher_better=True,
            )
            b_tp, s_tp = rank_top2([(m, stats_by_m[m]["tp_mu"]) for m, _ in sys_order], higher_better=True)
            b_fp, s_fp = rank_top2(
                [(m, None if stats_by_m[m]["all_zero"] else stats_by_m[m]["fp_mu"]) for m, _ in sys_order],
                higher_better=False,
            )

            def _fmt_mcc(v: float) -> str:
                if abs(v) < 5e-4:
                    return "0.000"
                return f"$-${fhu(abs(v), 3)}" if v < 0 else fhu(v, 3)

            for m, disp in sys_order:
                st = stats_by_m[m]
                lbl = f"{disp}$^*$" if (m == "T_ORTHRUS" and ds == "CLEARSCOPE_E5" and st["all_zero"]) else disp
                mc_mu_s = decorate(_fmt_mcc(st["mcc_mu"]), m, b_mcc, s_mcc)
                p_mu_s = "0.0" if st["all_zero"] else decorate(fhu(st["p_mu"], 1), m, b_pmu, s_pmu)
                tp_s = decorate(fhu(st["tp_mu"], 1), m, b_tp, s_tp)
                fp_raw = fmt_compact_cnt(st["fp_mu"], dec_small=1)
                fp_s = fp_raw if st["all_zero"] else decorate(fp_raw, m, b_fp, s_fp)
                emp_s = f"{st['n_empty']}/5"
                out.append(
                    f"{lbl} & {mc_mu_s} & {_fmt_mcc(st['mcc_min'])} & {_fmt_mcc(st['mcc_max'])} & {fhu(st['mcc_sd'], 3)} "
                    f"& {p_mu_s} & {fhu(st['p_min'], 1)} & {fhu(st['p_max'], 1)} & {tp_s} & {fp_s} & {emp_s} \\\\"
                )
        out.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
        return out

    lines_e3 = _emit(
        E3_DATASETS,
        "a",
        "tab:per_dataset_e3",
        (
            "Per-dataset five-seed detection results on DARPA TC Engagement 3 (7 Tuned external baselines, "
            "\\textsc{Base-C} reference, and \\textsc{CausaLite}; Mean/Min/Max/SD computed directly from "
            "per-seed raw CSVs, $\\mathrm{ddof}=1$). \\emph{Empty /5} counts seeds emitting zero alerts. "
            "Best values per dataset are \\textbf{bold} and second-best are \\underline{underlined}; "
            "all-empty configurations ($^*$, 5/5) are excluded from Precision and lowest-FP rankings. "
            "On \\texttt{E3-CADETS} common-mappable 68/72 GT entities (excluding 4 pure \\texttt{EVENT\\_FORK} entities), "
            "\\textsc{CausaLite} achieves $0.558$ MCC vs.\\ $0.542$ over all 72."
        ),
    )
    lines_e5 = _emit(
        E5_DATASETS,
        "b",
        "tab:per_dataset_e5",
        (
            "Per-dataset five-seed detection results on DARPA TC Engagement 5 (7 Tuned external baselines, "
            "\\textsc{Base-C} reference, and \\textsc{CausaLite}). Per-seed Mean/Min/Max/SD, \\emph{Empty /5}, "
            "bold/underline, and all-empty ($^*$) conventions follow Table~\\ref{tab:per_dataset_e3}."
        ),
    )
    write_tex("tab3_per_dataset.tex", lines_e3 + [""] + lines_e5)
    return lines_e3, lines_e5


# =============================================================================
# 3. Table 4 (Refined 3-Panel Review Cost) + Appendix Table A1 (Full 15 Pairs)
# =============================================================================

def _format_ratio(other_nodes: float, cl_nodes: float) -> str:
    ratio = other_nodes / cl_nodes
    if ratio >= 100.0:
        return f"{fhu(ratio, 1, comma=True)}$\\times$"
    if ratio >= 10.0:
        return f"{fhu(ratio, 1)}$\\times$"
    return f"{fhu(ratio, 2)}$\\times$"


def build_tab4_and_appendix() -> tuple[list[str], list[str]]:
    ic = {r["method"]: r for r in read_csv(P1_TABLES / "p1_inspection_cost.csv")}
    inv = read_csv(DP1_REVIEW_OUT / "inverse.csv")
    inv_guar = {
        (r["method"], int(r["goal"])): r
        for r in inv
        if r["track"] == "queue_offline" and r["mode"] == "guaranteed"
    }
    pair_rows = [
        r for r in read_csv(P1_TABLES / "pair_cost.csv")
        if r["track"] == "queue_offline" and r["mode"] == "guaranteed"
    ]
    pair_by_comp: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in pair_rows:
        pair_by_comp[r["comparator"]][r["method"]] = r

    panel_ab_methods = [
        ("11_k8", "\\textbf{\\textsc{CausaLite}}"),
        ("Base-C", "\\textsc{Base-C}"),
        ("U_MAGIC", "U-\\textsc{Magic}"),
        ("T_MAGIC", "T-\\textsc{Magic}"),
        ("U_NODLINK", "U-\\textsc{NodLink}"),
        ("T_NODLINK", "T-\\textsc{NodLink}"),
        ("T_VELOX", "T-\\textsc{Velox}"),
        ("U_ORTHRUS", "U-\\textsc{Orthrus}"),
    ]

    # Panel A rankings (K=50 expected)
    b_tp50, s_tp50 = rank_top2([(m, float(ic[m]["TP@50_exp"])) for m, _ in panel_ab_methods], higher_better=True)
    b_fp50, s_fp50 = rank_top2([(m, float(ic[m]["FP@50_exp"])) for m, _ in panel_ab_methods], higher_better=False)
    b_p50, s_p50 = rank_top2([(m, float(ic[m]["Precision@50_exp"]) * 100.0) for m, _ in panel_ab_methods], higher_better=True)
    b_sc50, s_sc50 = rank_top2([(m, float(ic[m]["SC@50_exp"]) * 100.0) for m, _ in panel_ab_methods], higher_better=True)
    b_sub50, s_sub50 = rank_top2([(m, float(ic[m]["Subject_SC@50_exp"]) * 100.0) for m, _ in panel_ab_methods], higher_better=True)
    b_sc3, s_sc3 = rank_top2([(m, float(ic[m]["SC3@50_exp"]) * 100.0) for m, _ in panel_ab_methods], higher_better=True)

    # Panel B values & rankings (guaranteed)
    ours_n80 = float(inv_guar[("11_k8", 48)]["checked_per_seed"])
    ours_n90 = float(inv_guar[("11_k8", 54)]["checked_per_seed"])

    def _get_g(m: str, goal: int) -> tuple[int | None, float | None]:
        r = inv_guar.get((m, goal))
        if not r or r["K"] in ("", "NA"):
            return None, None
        return int(r["K"]), float(r["checked_per_seed"])

    b_k80, s_k80 = rank_top2([(m, float(_get_g(m, 48)[0]) if _get_g(m, 48)[0] is not None else None) for m, _ in panel_ab_methods], higher_better=False)
    b_n80, s_n80 = rank_top2([(m, _get_g(m, 48)[1]) for m, _ in panel_ab_methods], higher_better=False)
    b_k90, s_k90 = rank_top2([(m, float(_get_g(m, 54)[0]) if _get_g(m, 54)[0] is not None else None) for m, _ in panel_ab_methods], higher_better=False)
    b_n90, s_n90 = rank_top2([(m, _get_g(m, 54)[1]) for m, _ in panel_ab_methods], higher_better=False)

    # Build clean 3-panel table using three matched-width tabular* blocks (exact same native font size, even column fill!)
    lines_t4 = [
        "% Table 4: Refined 3-panel offline alert-queue inspection cost and paired workload comparison.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Offline alert-queue inspection cost (\\texttt{queue\\_offline}) across 60 scenario--seed opportunities (6 datasets $\\times$ 5 seeds). Panel~A evaluates fixed per-cell budget $K=50$ under exact expected tie breaking; Panel~B reports the exact minimum cap ($K_{80}, K_{90}$) and mean inspected nodes/seed guaranteeing 80\\% (48/60) and 90\\% (54/60) coverage under conservative worst-case tie breaking (\\texttt{guaranteed}; NR = not reachable); Panel~C compares paired workload on identical commonly detected scenario--seed opportunities (\\texttt{guaranteed}), reporting the Cost Ratio (Other/CL; $>1\\times$ means \\textsc{CausaLite} requires fewer inspections, while $<1\\times$ reflects higher coverage on shared subsets where the comparator misses additional scenarios). Full 15-comparator pairings appear in Appendix Table~\\ref{tab:pair_full}. Best values per column are \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:review_cost}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{0pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        # Panel A
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{8}{@{}l}{\\makebox[0pt][l]{\\textbf{Panel A: Fixed Per-Cell Review Cap $K=50$ (Expected Tie Handling)}}} \\\\",
        "\\midrule",
        "\\textbf{Method} & \\textbf{Checked} & \\textbf{TP}$\\uparrow$ & \\textbf{FP}$\\downarrow$ & \\textbf{P (\\%)}$\\uparrow$ & \\textbf{Coverage (\\%)}$\\uparrow$ & \\textbf{Subject (\\%)}$\\uparrow$ & \\textbf{3+ (\\%)}$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for m, disp in panel_ab_methods:
        r = ic[m]
        chk50 = int(float(r["checked@50"]))
        tp50 = float(r["TP@50_exp"])
        fp50 = float(r["FP@50_exp"])
        p50 = float(r["Precision@50_exp"]) * 100.0
        sc50 = float(r["SC@50_exp"]) * 100.0
        sub50 = float(r["Subject_SC@50_exp"]) * 100.0
        sc3 = float(r["SC3@50_exp"]) * 100.0
        lines_t4.append(
            f"{disp} & {chk50:,} & {decorate(fhu(tp50, 1), m, b_tp50, s_tp50)} "
            f"& {decorate(fhu(fp50, 1, comma=True), m, b_fp50, s_fp50)} "
            f"& {decorate(fhu(p50, 2), m, b_p50, s_p50)} "
            f"& {decorate(fhu(sc50, 1), m, b_sc50, s_sc50)} "
            f"& {decorate(fhu(sub50, 1), m, b_sub50, s_sub50)} "
            f"& {decorate(fhu(sc3, 1), m, b_sc3, s_sc3)} \\\\"
        )
    lines_t4.extend([
        "\\midrule",
        "\\end{tabular*}\\\\[4pt]",
        # Panel B
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
        "\\multicolumn{7}{@{}l}{\\makebox[0pt][l]{\\textbf{Panel B: Minimum Budget \\& Mean Nodes/Seed for 80\\% and 90\\% Coverage (Conservative \\texttt{guaranteed} Ties)}}} \\\\",
        "\\midrule",
        "\\textbf{Method} & $\\mathbf{K_{80}}\\downarrow$ & \\textbf{Nodes@80\\%}$\\downarrow$ & \\textbf{Saving vs.\\ CL} & $\\mathbf{K_{90}}\\downarrow$ & \\textbf{Nodes@90\\%}$\\downarrow$ & \\textbf{Saving vs.\\ CL} \\\\",
        "\\midrule",
    ])
    for m, disp in panel_ab_methods:
        k80, n80 = _get_g(m, 48)
        k90, n90 = _get_g(m, 54)
        k80_s = "NR" if k80 is None else decorate(f"{k80:,}", m, b_k80, s_k80)
        n80_s = "NR" if n80 is None else decorate(fhu(n80, 1, comma=True), m, b_n80, s_n80)
        if m == "11_k8":
            sv80 = "Ref."
        elif n80 is None:
            sv80 = "NR"
        else:
            sv80 = f"{fhu((1.0 - ours_n80 / n80) * 100.0, 2)}\\%"
        k90_s = "NR" if k90 is None else decorate(f"{k90:,}", m, b_k90, s_k90)
        n90_s = "NR" if n90 is None else decorate(fhu(n90, 1, comma=True), m, b_n90, s_n90)
        if m == "11_k8":
            sv90 = "Ref."
        elif n90 is None:
            sv90 = "NR"
        else:
            sv90 = f"{fhu((1.0 - ours_n90 / n90) * 100.0, 2)}\\%"
        lines_t4.append(f"{disp} & {k80_s} & {n80_s} & {sv80} & {k90_s} & {n90_s} & {sv90} \\\\")

    lines_t4.extend([
        "\\midrule",
        "\\end{tabular*}\\\\[4pt]",
        # Panel C (refined 7 rows, Cost Ratio Other/CL)
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
        "\\multicolumn{7}{@{}l}{\\makebox[0pt][l]{\\textbf{Panel C: Paired Inspection Cost on Identical Shared Scenario--Seed Opportunities (Conservative \\texttt{guaranteed} Ties)}}} \\\\",
        "\\midrule",
        "\\textbf{Comparator} & \\textbf{Shared} & \\textbf{CL only} & \\textbf{Other only} & \\textbf{CL cap (nodes)} & \\textbf{Other cap (nodes)} & \\textbf{Cost Ratio (Other/CL)} \\\\",
        "\\midrule",
    ])

    panel_c_7 = [
        ("Base-C", "\\textsc{Base-C}"),
        ("U_MAGIC", "U-\\textsc{Magic}"),
        ("T_MAGIC", "T-\\textsc{Magic}"),
        ("U_NODLINK", "U-\\textsc{NodLink}"),
        ("T_NODLINK", "T-\\textsc{NodLink}"),
        ("T_VELOX", "T-\\textsc{Velox}"),
        ("U_ORTHRUS", "U-\\textsc{Orthrus}"),
    ]

    def _emit_pair_row(comp: str, disp: str) -> str:
        ro = pair_by_comp[comp]["11_k8"]
        rc = pair_by_comp[comp][comp]
        common = int(ro["common"])
        cl_only = int(ro["reference_only"])
        oth_only = int(ro["comparator_only"])
        if common == 0 or ro["K_all_common"] in ("", "NA"):
            return f"{disp} & 0/0 & {cl_only} & {oth_only} & --- & --- & --- \\\\"
        ko = int(ro["K_all_common"]); no = float(ro["checked_per_seed"])
        kc = int(rc["K_all_common"]); nc = float(rc["checked_per_seed"])
        rat = _format_ratio(nc, no)
        if nc / no >= 1.0:
            rat = f"\\textbf{{{rat}}}"
        return (
            f"{disp} & {common}/{common} & {cl_only} & {oth_only} "
            f"& {ko:,} ({fhu(no, 1, comma=True)}) & {kc:,} ({fhu(nc, 1, comma=True)}) & {rat} \\\\"
        )

    for comp, disp in panel_c_7:
        lines_t4.append(_emit_pair_row(comp, disp))

    lines_t4.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\end{table*}",
    ])
    write_tex("tab4_review_cost.tex", lines_t4)

    # --- Appendix Table A1: Full 15-comparator paired inspection cost (`tabA_pair_full.tex`) ---
    full_15 = [
        ("Base-C", "\\textsc{Base-C}"),
    ] + [
        (f"T_{bl}", f"T-{EXT_SC[bl]}") for bl in EXT_7
    ] + [
        (f"U_{bl}", f"U-{EXT_SC[bl]}") for bl in EXT_7
    ]
    lines_app = [
        "% Appendix Table A1: Full 15-comparator paired inspection cost on identical shared scenario--seed opportunities.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Complete 15-comparator paired offline alert-queue inspection cost (\\texttt{queue\\_offline}, conservative \\texttt{guaranteed} tie handling) supplementing Table~\\ref{tab:review_cost} Panel~C. Each row evaluates \\textsc{CausaLite} (CL) and the comparator on the exact intersection of commonly detected scenario--seed opportunities (\\emph{Shared}), while reporting scenarios detected exclusively by \\textsc{CausaLite} (\\emph{CL only}) or the comparator (\\emph{Other only}). Cost Ratio (Other/CL) $>1\\times$ (\\textbf{bold}) indicates \\textsc{CausaLite} inspects fewer nodes/seed on the shared set; ratios $<1\\times$ occur only on smaller shared subsets where the comparator misses 6--43 opportunities detected by \\textsc{CausaLite}.}",
        "\\label{tab:pair_full}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\renewcommand{\\arraystretch}{1.07}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Comparator} & \\textbf{Shared} & \\textbf{CL only} & \\textbf{Other only} & \\textbf{CL cap (nodes)} & \\textbf{Other cap (nodes)} & \\textbf{Cost Ratio (Other/CL)} \\\\",
        "\\midrule",
    ]
    for comp, disp in full_15:
        if comp in ("T_THREATRACE", "U_THREATRACE"):
            lines_app.append("\\midrule")
        lines_app.append(_emit_pair_row(comp, disp))
    lines_app.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    write_tex("tabA_pair_full.tex", lines_app)
    return lines_t4, lines_app


# =============================================================================
# 4. Table 5(a) & 5(b): Efficiency Breakdown & Cross-System (`tab5_efficiency.tex`)
# =============================================================================

def build_tab5_efficiency() -> tuple[list[str], list[str]]:
    eff = read_csv(P1_TABLES / "p1_efficiency.csv")
    ours_s0 = {(r["method"], r["dataset"]): r for r in eff if r["row_type"] == "ours_s0_clean"}
    ext_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eff:
        if r["row_type"] in ("ext_untuned_hist", "ext_tuned_hist"):
            ext_by_m[r["method"]].append(r)
    macro = {r["method"]: r for r in read_csv(P1_TABLES / "p1_macro_table.csv")}

    # --- Table 5(a): CausaLite S0 six-dataset breakdown ---
    tot_ev = 0
    tot_cl = tot_h = tot_gpu = tot_rpc = tot_e2e = tot_stream = 0.0
    max_vram = 0.0
    rss_vals = []
    param_vals = []
    body_a = []
    for ds in ALL_DS_EFF:
        r = ours_s0[("11_k8", ds)]
        ev = int(r["test_raw_events"])
        ptot = int(r["params_total"]); pf2 = int(r["params_f2"]); ptr = int(r["params_trans"])
        cl = float(r["cold_start_sec"]) + float(r["data_load_sec"])
        hs = float(r["hist_scan_sec"])
        gpu = float(r["f2_feat_gpu_sec"]) + float(r["trans_gpu_sec"])
        rpc = float(r["residual_shrink_sec"]) + float(r["pot_stream_agg_sec"]) + float(r["j_act_k8_confirm_sec"])
        e2e = float(r["total_e2e_sec"])
        strm = float(r["stream_infer_sec"])
        thr = float(r["throughput_raw_ev_per_sec"])
        vram = float(r["peak_vram_alloc_mb"])
        rss = float(r["peak_rss_mb"])
        tot_ev += ev; tot_cl += cl; tot_h += hs; tot_gpu += gpu; tot_rpc += rpc; tot_e2e += e2e; tot_stream += strm
        max_vram = max(max_vram, vram); rss_vals.append(rss); param_vals.append(ptot)
        body_a.append(
            f"\\texttt{{{DS_PAPER[ds]}}} & {ev:,} & {ptot:,} ({round(pf2/1000)}k+{round(ptr/1000)}k) "
            f"& {fhu(cl, 2, comma=True)} & {fhu(hs, 2, comma=True)} & {fhu(gpu, 2, comma=True)} & {fhu(rpc, 2, comma=True)} & \\textbf{{{fhu(e2e, 2, comma=True)}}} "
            f"& {fhu(thr, 0, comma=True)} & {fhu(vram, 1)} & {fhu(rss, 1, comma=True)} \\\\"
        )
    agg_thr_stream = tot_ev / tot_stream
    agg_thr_e2e = tot_ev / tot_e2e
    assert fhu(agg_thr_stream, 0, comma=True) == "115,612"
    assert fhu(agg_thr_e2e, 0, comma=True) == "113,412"

    lines_a = [
        "% Table 5(a): Isolated single-process Seed-0 inference breakdown of CausaLite across six DARPA TC datasets.",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Isolated single-process Seed-0 test-time inference breakdown, streaming throughput, and memory footprint of \\textsc{{CausaLite}} across all six DARPA TC datasets (single GPU, zero contention, CUDA-synchronized; frozen weights and thresholds, excluding offline training, 2-fold validation OOF threshold search, and ground-truth evaluation). Throughput reports raw audit events divided by streaming inference time excluding Cold+Load ($115{{,}}612$\\,ev/s aggregate; including the $40.19$\\,s Cold+Load overhead yields $113{{,}}412$\\,ev/s across all $239{{,}}492{{,}}976$ raw events). Memory is reported in binary $\\mathrm{{MiB}}$ ($1024^2$ bytes): Peak VRAM is PyTorch \\texttt{{max\\_memory\\_allocated}} (excluding CUDA driver context) and Peak RSS is peak Linux \\texttt{{VmHWM}} across sequential history-scan and GPU+streaming workers. $^{{\\dagger}}$Six-dataset maximum (mean Peak RSS: $11{{,}}614.1$\\,MiB).}}",
        "\\label{tab:eff_breakdown}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.3pt}",
        "\\renewcommand{\\arraystretch}{1.07}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Test Events} & \\textbf{Params} & \\textbf{Cold+Load} & \\textbf{Hist Scan} & \\textbf{Base+Ctx GPU} & \\textbf{Res+POT+Conf.} & \\textbf{Total E2E} & \\textbf{Throughput} & \\textbf{Peak VRAM} & \\textbf{Peak RSS} \\\\",
        " & (raw) & (Base+Ctx) & (s) & (s) & (s) & (s) & (s) & (raw ev/s) & (MiB) & (MiB) \\\\",
        "\\midrule",
    ] + body_a + [
        "\\midrule",
        f"\\textbf{{Total / Agg.}} & \\textbf{{{tot_ev:,}}} & \\textbf{{{round(min(param_vals)/1000)}k--{round(max(param_vals)/1000)}k}} "
        f"& \\textbf{{{fhu(tot_cl, 2, comma=True)}}} & \\textbf{{{fhu(tot_h, 2, comma=True)}}} & \\textbf{{{fhu(tot_gpu, 2, comma=True)}}} & \\textbf{{{fhu(tot_rpc, 2, comma=True)}}} "
        f"& \\textbf{{{fhu(tot_e2e, 2, comma=True)}}} & \\textbf{{{fhu(agg_thr_stream, 0, comma=True)}}} "
        f"& \\textbf{{{fhu(max_vram, 1)}}}$^\\dagger$ & \\textbf{{{fhu(max(rss_vals), 1, comma=True)}}}$^\\dagger$ \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ]

    # --- Table 5(b): Protocol-Separated Cross-System Efficiency ---
    lines_b = [
        "% Table 5(b): Protocol-separated cross-system runtime, memory, and effectiveness comparison.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-system runtime, memory footprint, and detection effectiveness across all six DARPA TC datasets, grouped strictly by measurement protocol. The top block reports isolated single-process Seed-0 test-time inference with frozen weights and thresholds ($^{\\dagger}$PyTorch \\texttt{max\\_memory\\_allocated} VRAM excluding CUDA context; \\texttt{VmHWM} RSS). The bottom block reports historical five-seed mean end-to-end wall time including data preparation, training, validation, test inference, and score export (1\\,Hz process-tree \\texttt{nvidia-smi} VRAM including CUDA context; \\texttt{VmRSS} RSS). $^*$U-\\textsc{Orthrus} and U-\\textsc{Velox} reflect historical five-seed summaries consolidated from the separate 30-run baseline aggregation batch. All memory values are in binary $\\mathrm{MiB}$ ($1024^2$ bytes). Best values within each protocol group are \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:eff_cross}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\renewcommand{\\arraystretch}{1.07}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Params} & \\textbf{Total (s)}$\\downarrow$ & \\textbf{Mean (s)}$\\downarrow$ & \\textbf{Max (s)}$\\downarrow$ & \\textbf{VRAM (MiB)}$\\downarrow$ & \\textbf{RSS (MiB)}$\\downarrow$ & \\textbf{MCC}$\\uparrow$ & \\textbf{Hits/60}$\\uparrow$ \\\\",
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textbf{Seed 0, test-time inference pipeline (frozen weights \\& thresholds)}} \\\\",
        "\\midrule",
    ]

    for m, disp, p_str in (("Base-C", "\\textsc{Base-C}", "63k"), ("11_k8", "\\textbf{\\textsc{CausaLite}}", "120k--313k")):
        ws = [float(ours_s0[(m, ds)]["total_e2e_sec"]) for ds in ALL_DS_EFF]
        vs = [float(ours_s0[(m, ds)]["peak_vram_alloc_mb"]) for ds in ALL_DS_EFF]
        rs = [float(ours_s0[(m, ds)]["peak_rss_mb"]) for ds in ALL_DS_EFF]
        tot_w, mu_w, mx_w, mx_v, mx_r = sum(ws), sum(ws) / 6.0, max(ws), max(vs), max(rs)
        mcc = float(macro[m]["Macro_MCC_mean"])
        hits = int(macro[m]["Hits_60"])
        if m == "Base-C":
            lines_b.append(
                f"{disp} & {p_str} & \\textbf{{{fhu(tot_w, 1, comma=True)}}} & \\textbf{{{fhu(mu_w, 1, comma=True)}}} "
                f"& \\textbf{{{fhu(mx_w, 1, comma=True)}}} & \\textbf{{{fhu(mx_v, 1, comma=True)}}}$^\\dagger$ "
                f"& \\textbf{{{fhu(mx_r, 1, comma=True)}}} & \\underline{{{fhu(mcc, 4)}}} & \\underline{{{hits}/60}} \\\\"
            )
        else:
            lines_b.append(
                f"{disp} & {p_str} & \\underline{{{fhu(tot_w, 1, comma=True)}}} & \\underline{{{fhu(mu_w, 1, comma=True)}}} "
                f"& \\underline{{{fhu(mx_w, 1, comma=True)}}} & \\underline{{{fhu(mx_v, 1, comma=True)}}}$^\\dagger$ "
                f"& \\underline{{{fhu(mx_r, 1, comma=True)}}} & \\textbf{{{fhu(mcc, 4)}}} & \\textbf{{{hits}/60}} \\\\"
            )

    lines_b.extend([
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textbf{Historical five-seed means (incl.\\ training \\& export)}} \\\\",
        "\\midrule",
    ])

    ext_order = [
        (f"T_{bl}", f"T-{EXT_SC[bl]}") for bl in EXT_7
    ] + [
        (f"U_{bl}", f"U-{EXT_SC[bl]}{'$^*$' if bl in ('ORTHRUS', 'VELOX') else ''}") for bl in EXT_7
    ]
    ext_stats: dict[str, dict[str, Any]] = {}
    for m, _ in ext_order:
        sub = ext_by_m[m]
        ws = [float(r["total_e2e_sec"]) for r in sub if r["total_e2e_sec"] != ""]
        vs = [float(r["peak_vram_alloc_mb"]) for r in sub if r["peak_vram_alloc_mb"] != ""]
        rs = [float(r["peak_rss_mb"]) for r in sub if r["peak_rss_mb"] != ""]
        ext_stats[m] = dict(
            tot_w=sum(ws), mu_w=sum(ws) / len(ws), mx_w=max(ws),
            mx_v=max(vs), mx_r=max(rs),
            mcc=float(macro[m]["Macro_MCC_mean"]), hits=int(macro[m]["Hits_60"]),
        )
    # Verify KAIROS max rounds half-up to 6,919.5
    assert fhu(ext_stats["T_KAIROS"]["mx_w"], 1, comma=True) == "6,919.5"
    assert fhu(ext_stats["U_KAIROS"]["mx_w"], 1, comma=True) == "6,919.5"

    b_w, s_w = rank_top2([(m, ext_stats[m]["tot_w"]) for m, _ in ext_order], higher_better=False)
    b_mu, s_mu = rank_top2([(m, ext_stats[m]["mu_w"]) for m, _ in ext_order], higher_better=False)
    b_mx, s_mx = rank_top2([(m, ext_stats[m]["mx_w"]) for m, _ in ext_order], higher_better=False)
    b_v, s_v = rank_top2([(m, ext_stats[m]["mx_v"]) for m, _ in ext_order], higher_better=False)
    b_r, s_r = rank_top2([(m, ext_stats[m]["mx_r"]) for m, _ in ext_order], higher_better=False)
    b_em, s_em = rank_top2([(m, ext_stats[m]["mcc"]) for m, _ in ext_order], higher_better=True)
    b_eh, s_eh = rank_top2([(m, float(ext_stats[m]["hits"])) for m, _ in ext_order], higher_better=True)

    for m, disp in ext_order:
        if m == "U_THREATRACE":
            lines_b.append("\\midrule")
        st = ext_stats[m]
        hits_lbl = f"{st['hits']}/60"
        lines_b.append(
            f"{disp} & --- & {decorate(fhu(st['tot_w'], 1, comma=True), m, b_w, s_w)} "
            f"& {decorate(fhu(st['mu_w'], 1, comma=True), m, b_mu, s_mu)} "
            f"& {decorate(fhu(st['mx_w'], 1, comma=True), m, b_mx, s_mx)} "
            f"& {decorate(fhu(st['mx_v'], 1, comma=True), m, b_v, s_v)} "
            f"& {decorate(fhu(st['mx_r'], 1, comma=True), m, b_r, s_r)} "
            f"& {decorate(fhu(st['mcc'], 4), m, b_em, s_em)} "
            f"& {decorate(hits_lbl, m, b_eh, s_eh)} \\\\"
        )

    lines_b.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    write_tex("tab5_efficiency.tex", lines_a + [""] + lines_b)
    return lines_a, lines_b


# =============================================================================
# 5. Table 6: Incremental & Complete Width-16 2x2 Ablation (`tab6_ablation.tex`)
# =============================================================================

def build_tab6_ablation(exact_sds: dict[str, float]) -> list[str]:
    p1_abl = {
        r["method"]: r
        for r in read_csv(P1_TABLES / "p1_ablation.csv")
        if r["scope"] == "MACRO_6"
    }
    v23_paper = {
        r["method"]: r
        for r in read_csv(V23_DIR / "tables/ch3_paper.csv")
        if r["scope"] == "MACRO_6"
    }

    fp_00 = int(p1_abl["U2 (00)"]["cum_FP"])
    fp_01 = int(p1_abl["01"]["cum_FP"])
    fp_10 = int(v23_paper["10_sh"]["cum_FP"])
    fp_11 = int(p1_abl["11_sh"]["cum_FP"])
    fp_final = int(p1_abl["11_k8"]["cum_FP"])
    assert (fp_00, fp_01, fp_10, fp_11, fp_final) == (1033, 877, 910, 741, 693)
    assert fp_11 - fp_01 - fp_10 + fp_00 == -13
    assert fp_final - fp_11 == -48

    def _norm_row(src: dict[str, Any], key: str, disp: str) -> dict[str, Any]:
        cum_tp = int(src["cum_TP"])
        cum_fp = int(src["cum_FP"])
        cum_p = float(src.get("cum_P", src.get("cum_Precision"))) * 100.0
        cum_r = float(src.get("cum_R", src.get("cum_Recall"))) * 100.0
        cum_f1 = float(src["cum_F1"]) * 100.0
        cum_mcc = float(src["cum_MCC"])
        hits = int(src["Hits_sum"]) if "Hits_sum" in src else int(round(float(src["scen_mean"]) * 5))
        mmcc_sd = exact_sds["Base-C"] if key == "Base-C" else (exact_sds["11_k8"] if key == "final" else float(src["MCC_sd"]))
        return dict(
            key=key, disp=disp,
            cum_tp=cum_tp, cum_fp=cum_fp, cum_p=cum_p, cum_r=cum_r, cum_f1=cum_f1, cum_mcc=cum_mcc,
            mf1=float(src["F1_mean"]) * 100.0, mf1_sd=float(src["F1_sd"]) * 100.0,
            mmcc=float(src["MCC_mean"]), mmcc_sd=mmcc_sd,
            adp_q0=float(src["adp_online_queue_q0_mean"]),
            adp_pm=float(src["adp_fixed_bg_pidsmaker_mean"]),
            hits=hits,
        )

    rows = [
        _norm_row(p1_abl["Base-C"], "Base-C", "\\textsc{Base-C} ($C$)"),
        _norm_row(p1_abl["S_sh"], "S_sh", "$S_{\\mathrm{sh}} = C \\cup C_{\\mathrm{res,sh}}$"),
        _norm_row(p1_abl["C_u_J_act_k8"], "C_u_J_act_k8", "$C \\cup J_{\\mathrm{act}}$ (Top-8)"),
        _norm_row(p1_abl["S_u_J_act_k8"], "S_u_J_act_k8", "$S \\cup J_{\\mathrm{act}}$ (Top-8, unshrunk)"),
        _norm_row(p1_abl["S_sh_u_J2_k8"], "S_sh_u_J2_k8", "$S_{\\mathrm{sh}} \\cup J_2$ (Top-8, no $\\Delta$Native)"),
        _norm_row(p1_abl["U2 (00)"], "f00", "$(0,0)$: $S \\cup J_2$ (Width 16)"),
        _norm_row(p1_abl["01"], "f01", "$(0,1)$: $S \\cup J_{\\mathrm{act}}$ (Width 16)"),
        _norm_row(v23_paper["10_sh"], "f10", "$(1,0)$: $S_{\\mathrm{sh}} \\cup J_2$ (Width 16)"),
        _norm_row(p1_abl["11_sh"], "f11", "$(1,1)$: $S_{\\mathrm{sh}} \\cup J_{\\mathrm{act}}$ (Width 16)"),
        _norm_row(p1_abl["11_k8"], "final", "\\textbf{\\textsc{CausaLite}} ($S_{\\mathrm{sh}} \\cup J_{\\mathrm{act}}$, Width 8)"),
    ]

    b_pf1, s_pf1 = rank_top2([(r["key"], r["cum_f1"]) for r in rows], higher_better=True)
    b_pmcc, s_pmcc = rank_top2([(r["key"], r["cum_mcc"]) for r in rows], higher_better=True)
    b_mf1, s_mf1 = rank_top2([(r["key"], r["mf1"]) for r in rows], higher_better=True)
    b_mmcc, s_mmcc = rank_top2([(r["key"], r["mmcc"]) for r in rows], higher_better=True)
    b_q0, s_q0 = rank_top2([(r["key"], r["adp_q0"]) for r in rows], higher_better=True)
    b_pm, s_pm = rank_top2([(r["key"], r["adp_pm"]) for r in rows], higher_better=True)
    b_fp, s_fp = rank_top2([(r["key"], float(r["cum_fp"])) for r in rows], higher_better=False)

    lines = [
        "% Table 6: Incremental module ablation and complete width-16 2x2 factorial interaction study.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Incremental module ablation and complete width-16 $2\\times 2$ factorial interaction study of \\textsc{CausaLite} across six DARPA TC datasets $\\times$ five seeds (zero Relation-MLP retraining). Top rows evaluate single-module controls; middle rows cross residual shrinkage ($n_0=1000$, recalibrated VAL thresholds) against cross-window active confirmation ($\\Delta\\mathrm{Native\\ Events}\\ge 1$) at width 16, yielding a synergistic false-positive interaction $I_{\\mathrm{FP}} = 741 - 877 - 910 + 1033 = -13$\\,FP; narrowing candidate width from 16 to 8 removes an additional $-48$\\,FP ($741 \\to 693$) at zero TP loss ($634 \\to 634$). \\textsc{Base-C} Macro MCC SD is $0.0171$ ($\\mathrm{ddof}=1$), consistent with Table~\\ref{tab:overall}. $^{\\dagger}\\mathrm{ADP}_{c}$ uses alert-promoted fixed \\textsc{Base-C} background scoring. Earlier co-source damping, familiarity, and POT ablations belong to the \\textsc{Base-C} foundation. Best values are \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:ablation_incremental}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.4pt}",
        "\\renewcommand{\\arraystretch}{1.07}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Ablation Variant} & \\textbf{Cum TP} & \\textbf{Cum FP}$\\downarrow$ & \\textbf{Pooled P/R (\\%)} & \\textbf{Pooled F1 (\\%)}$\\uparrow$ & \\textbf{Pooled MCC}$\\uparrow$ & \\textbf{Macro F1 (\\%)}$\\uparrow$ & \\textbf{Macro MCC ($\\pm$SD)}$\\uparrow$ & $\\mathbf{ADP}_{Q0}\\uparrow$ & $\\mathbf{ADP}_{c}^{\\dagger}\\uparrow$ & \\textbf{Hits (/60)} \\\\",
        "\\midrule",
    ]
    for r in rows:
        if r["key"] in ("f00", "final"):
            lines.append("\\midrule")
        k = r["key"]
        fp_s = decorate(f"{r['cum_fp']:,}", k, b_fp, s_fp)
        pf1_s = decorate(fhu(r["cum_f1"], 2), k, b_pf1, s_pf1)
        pmcc_s = decorate(fhu(r["cum_mcc"], 4), k, b_pmcc, s_pmcc)
        mf1_core = f"{fhu(r['mf1'], 2)}$\\pm${fhu(r['mf1_sd'], 2)}"
        mf1_s = decorate(mf1_core, k, b_mf1, s_mf1)
        mmcc_core = f"{fhu(r['mmcc'], 4)}$\\pm${fhu(r['mmcc_sd'], 4)}"
        mmcc_s = decorate(mmcc_core, k, b_mmcc, s_mmcc)
        q0_s = decorate(fhu(r["adp_q0"], 4), k, b_q0, s_q0)
        pm_s = decorate(fhu(r["adp_pm"], 4), k, b_pm, s_pm)
        lines.append(
            f"{r['disp']} & {r['cum_tp']:,} & {fp_s} & {fhu(r['cum_p'], 1)} / {fhu(r['cum_r'], 1)} "
            f"& {pf1_s} & {pmcc_s} & {mf1_s} & {mmcc_s} & {q0_s} & {pm_s} & {r['hits']}/60 \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    write_tex("tab6_ablation.tex", lines)
    return lines


# =============================================================================
# 6. Combined Standalone TeX (`tab_CausaLite_final.tex`), 2-Pass PDF, 450-DPI PNGs
# =============================================================================

def build_combined_and_render(
    t2: list[str],
    t3a: list[str],
    t3b: list[str],
    t4: list[str],
    t5a: list[str],
    t5b: list[str],
    t6: list[str],
    ta1: list[str],
) -> None:
    comb = [
        "% Standalone Final Publication Tables Bundle for CausaLite Paper 1 (8 tables, 1 table per page).",
        "\\documentclass[10pt]{article}",
        "\\usepackage[letterpaper,margin=0.55in]{geometry}",
        "\\usepackage{booktabs}",
        "\\usepackage{amsmath,amssymb}",
        "\\usepackage{graphicx}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{lmodern}",
        "\\usepackage{caption}",
        "\\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false}",
        "\\pagestyle{empty}",
        "\\begin{document}",
        "",
        "% --- Table 2 ---",
        "\\setcounter{table}{1}",
        "\\renewcommand{\\thetable}{\\arabic{table}}",
        *t2,
        "\\clearpage",
        "",
        "% --- Table 3(a) ---",
        "\\renewcommand{\\thetable}{\\arabic{table}(a)}",
        *t3a,
        "\\clearpage",
        "",
        "% --- Table 3(b) ---",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{\\arabic{table}(b)}",
        *t3b,
        "\\clearpage",
        "",
        "% --- Table 4 ---",
        "\\renewcommand{\\thetable}{\\arabic{table}}",
        *t4,
        "\\clearpage",
        "",
        "% --- Table 5(a) ---",
        "\\renewcommand{\\thetable}{\\arabic{table}(a)}",
        *t5a,
        "\\clearpage",
        "",
        "% --- Table 5(b) ---",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{\\arabic{table}(b)}",
        *t5b,
        "\\clearpage",
        "",
        "% --- Table 6 ---",
        "\\renewcommand{\\thetable}{\\arabic{table}}",
        *t6,
        "\\clearpage",
        "",
        "% --- Appendix Table A1 ---",
        "\\setcounter{table}{0}",
        "\\renewcommand{\\thetable}{A\\arabic{table}}",
        *ta1,
        "\\clearpage",
        "",
        "\\end{document}",
    ]
    comb_tex = write_tex("tab_CausaLite_final.tex", comb)

    # Compile with 2-pass pdflatex in temporary scratch folder inside R5/code/_tex_build
    build_dir = R5_DIR / "code/_tex_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(comb_tex, build_dir / "CausaLite_Tables_Final.tex")

    for pass_i in range(2):
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "CausaLite_Tables_Final.tex"],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stdout[-3000:], file=sys.stderr)
            raise RuntimeError(f"pdflatex failed on pass {pass_i + 1} (rc={proc.returncode})")

    pdf_built = build_dir / "CausaLite_Tables_Final.pdf"
    pdf_dst = OUT_TABLES / "CausaLite_Tables_Final.pdf"
    shutil.copy2(pdf_built, pdf_dst)
    print(f"[R5-PDF] Compiled {pdf_dst} ({pdf_dst.stat().st_size:,} bytes)", flush=True)

    # Render all 8 pages to 450-DPI PNGs in $R5/table_pngs/ using pdftoppm
    OUT_PNGS.mkdir(parents=True, exist_ok=True)
    for old_png in OUT_PNGS.glob("*.png"):
        old_png.unlink()

    raw_prefix = build_dir / "page"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "450", str(pdf_dst), str(raw_prefix)],
        check=True,
    )
    rendered = sorted(build_dir.glob("page-*.png"))
    expected_names = [
        "table2_overall.png",
        "table3a_per_dataset_e3.png",
        "table3b_per_dataset_e5.png",
        "table4_review_cost.png",
        "table5a_eff_breakdown.png",
        "table5b_eff_cross.png",
        "table6_ablation.png",
        "tableA1_pair_full.png",
    ]
    assert len(rendered) == len(expected_names), f"Expected {len(expected_names)} PDF pages, got {len(rendered)}"
    # Crop generous blank bottom margin cleanly while preserving crisp 450-DPI white border for Word insertion!
    from PIL import Image, ImageChops

    for src_p, dst_name in zip(rendered, expected_names):
        with Image.open(src_p) as im:
            rgb = im.convert("RGB")
            bg = Image.new("RGB", rgb.size, (255, 255, 255))
            diff = ImageChops.difference(rgb, bg)
            bbox = diff.getbbox()
            if bbox:
                pad = 75  # ~0.17 in crisp white border at 450 DPI
                x0 = max(0, bbox[0] - pad)
                y0 = max(0, bbox[1] - pad)
                x1 = min(rgb.width, bbox[2] + pad)
                y1 = min(rgb.height, bbox[3] + pad)
                cropped = rgb.crop((x0, y0, x1, y1))
            else:
                cropped = rgb
            out_p = OUT_PNGS / dst_name
            cropped.save(out_p, dpi=(450, 450))
            print(f"[R5-TBL-PNG] {dst_name:28s} -> {cropped.width}x{cropped.height} px @ 450 DPI", flush=True)

    # Clean up temporary build dir
    shutil.rmtree(build_dir)


def main() -> None:
    exact_sds = compute_exact_basec_and_ours_sd()
    t2 = build_tab2_overall(exact_sds)
    t3a, t3b = build_tab3_per_dataset()
    t4, ta1 = build_tab4_and_appendix()
    t5a, t5b = build_tab5_efficiency()
    t6 = build_tab6_ablation(exact_sds)
    build_combined_and_render(t2, t3a, t3b, t4, t5a, t5b, t6, ta1)
    print("[R5-FINAL-TABLES ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
