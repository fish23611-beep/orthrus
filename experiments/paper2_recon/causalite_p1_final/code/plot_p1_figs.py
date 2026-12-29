#!/usr/bin/env python3
"""Publication-Grade Vector Figures for CausaLite (11_k8) Paper 1 Final Submission (`figs/`).

Font & Format Hard Requirements:
  - System sans-serif font priority: Arial -> Liberation Sans -> Helvetica -> DejaVu Sans
    (logs actual matched font path into `figs/font_manifest.json`).
  - Every figure exported simultaneously to ALL 4 formats:
      1) `.pdf` (`pdf.fonttype = 42`, TrueType embedded)
      2) `.svg` (`svg.fonttype = 'none'`, editable text)
      3) `_path.svg` (`svg.fonttype = 'path'`, 100% glyph-proof paths!)
      4) `.png` (300 DPI)
  - ZERO internal `MSTC` in any submission main figure!

Generates:
  - Fig 1: `fig_p1_review_cost_untuned` & `fig_p1_review_cost_tuned`
           (Left: queue_offline log-K vs Scenario Coverage % exact step curves + 80%/90% refs & inverse points;
            Right: Calibrated operating-point Pareto bubble chart — log mean alerts vs SC %, area = TP/Hit, zero-alert marked)
  - Fig 2: `fig_p1_datasets_untuned` & `fig_p1_datasets_tuned`
           (3-panel heatmaps: a MCC, b F1 %, c Mean alerts; shared exact per-metric color range across both groups;
            preserves negative MCC values; footer notes linear vs log10(1+alerts))
  - Fig 3a: `fig_p1_basec_delta` (`11_k8 - Base-C` per-dataset 5-seed TP/FP delta bar chart, drawn ONCE)
  - Fig 3b: `fig_p1_full_ranking` (Supplementary full-node continuous ranking curves: `full_combo` & `full_native`)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import p1_common as pc  # noqa: E402

PALETTE = {
    "11_k8": "#004488",
    "Base-C": "#333333",
    "THREATRACE": "#E69F00",
    "NODLINK": "#56B4E9",
    "MAGIC": "#009E73",
    "FLASH": "#CC79A7",
    "KAIROS": "#D55E00",
    "ORTHRUS": "#882255",
    "VELOX": "#999933",
}
MARKERS = {
    "11_k8": "*",
    "Base-C": "D",
    "THREATRACE": "o",
    "NODLINK": "s",
    "MAGIC": "^",
    "FLASH": "v",
    "KAIROS": "P",
    "ORTHRUS": "X",
    "VELOX": "h",
}


def _color_of(m: str) -> str:
    if m in PALETTE:
        return PALETTE[m]
    return PALETTE.get(m.split("_", 1)[1], "#555555")


def _marker_of(m: str) -> str:
    if m in MARKERS:
        return MARKERS[m]
    return MARKERS.get(m.split("_", 1)[1], "o")


def configure_fonts() -> dict[str, str]:
    avail = {f.name: f.fname for f in fm.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for cand in ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"):
        if cand in avail:
            chosen = cand
            break
    matched_path = fm.findfont(fm.FontProperties(family=chosen))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "Liberation Sans", "DejaVu Sans"],
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.8,
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    info = {"chosen_family": chosen, "matched_font_path": matched_path}
    pc.atomic_write_json(pc.FIGS_DIR / "font_manifest.json", info, indent=2)
    print(f"[PLOT-FONT] Chosen sans-serif: {chosen} ({matched_path})", flush=True)
    return info


def save_all_4(fig: plt.Figure, stem: str) -> None:
    out_base = pc.FIGS_DIR / stem
    plt.rcParams["pdf.fonttype"] = 42
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(pc.FIGS_DIR / f"{stem}_path.svg", bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Exported {stem}.{{pdf,svg,_path.svg,png}}", flush=True)


# =============================================================================
# Fig 1: Review Cost Step Curves + Operating-Point Pareto Bubble Chart
# =============================================================================

def plot_fig1_review_cost(group_tag: str, ext_methods: tuple[str, ...]) -> None:
    curves = pc.read_csv(pc.D_REVIEW / "out/curves.csv")
    inv = pc.read_csv(pc.D_REVIEW / "out/inverse.csv")
    pooled = {r["method"]: r for r in pc.read_csv(pc.TABLES_DIR / "p1_pooled_table.csv")}

    methods = ("11_k8", "Base-C") + ext_methods
    assert all(not m.startswith("MSTC") for m in methods)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True)

    # Left panel: queue_offline exact step curve (expected mode; K >= 1 on log scale)
    for m in methods:
        pts = [
            (int(r["K"]), float(r["SC"]) * 100.0)
            for r in curves
            if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "expected" and int(r["K"]) >= 1
        ]
        pts.sort(key=lambda x: x[0])
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        # Extend step flat to right visual edge (1e5) so plateau is crystal clear!
        if xs[-1] < 100000:
            xs = np.append(xs, 100000.0)
            ys = np.append(ys, ys[-1])
        lw = 2.6 if m == "11_k8" else (2.0 if m == "Base-C" else 1.4)
        ls = "-" if m in ("11_k8", "Base-C") else ("--" if m.endswith(("MAGIC", "NODLINK", "FLASH")) else "-.")
        z = 5 if m == "11_k8" else (4 if m == "Base-C" else 2)
        ax_l.step(xs, ys, where="post", color=_color_of(m), linewidth=lw, linestyle=ls, label=pc.METHOD_DISPLAY[m], zorder=z)

        # Annotate exact K80 / K90 inverse points for 11_k8 and reachable baselines
        for goal, glbl, dx_a, dy_a in ((48, "K80", -68, 12), (54, "K90", 14, 10)):
            ri = next((r for r in inv if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "expected" and int(r["goal"]) == goal), None)
            if ri and ri["K"] not in ("", "NA"):
                kv = int(ri["K"])
                yv = goal / 60.0 * 100.0
                ax_l.scatter([kv], [yv], s=42 if m == "11_k8" else 24, color=_color_of(m), edgecolors="#111111", linewidths=0.6, zorder=6)
                if m == "11_k8":
                    ax_l.annotate(
                        f"11_k8 {glbl}={kv}",
                        xy=(kv, yv), xytext=(dx_a, dy_a), textcoords="offset points",
                        fontsize=7.6, fontweight="bold", color=_color_of(m),
                        arrowprops=dict(arrowstyle="-", color=_color_of(m), lw=0.7),
                    )

    ax_l.axhline(80.0, color="#666666", linestyle=":", linewidth=0.95)
    ax_l.axhline(90.0, color="#444444", linestyle=":", linewidth=0.95)
    ax_l.text(1.2, 81.2, "80% (48/60)", fontsize=7.5, color="#555555")
    ax_l.text(1.2, 91.2, "90% (54/60)", fontsize=7.5, color="#333333")
    ax_l.set_xscale("log")
    ax_l.set_xlim(1, 120000)
    ax_l.set_ylim(-5, 104)
    ax_l.set_xlabel("Offline Alert-Queue Inspection Budget K per Cell (log scale)")
    ax_l.set_ylabel("Scenario Coverage across 60 Opportunities (%)")
    ax_l.set_title(f"(a) Queue-Offline Review Cost ({group_tag.title()} Baselines)", loc="left")
    ax_l.grid(True, which="major", linestyle="--", alpha=0.35)
    ax_l.legend(loc="lower right", ncol=3, fontsize=6.9, labelspacing=0.25, borderpad=0.3, handlelength=1.6, columnspacing=0.85, frameon=True)

    # Right panel: Real Calibrated Operating-Point Pareto Bubble Chart
    # x = log10(1 + Mean Alerts per Cell), y = Real Scenario Coverage (Hits_60 / 60 * 100%), bubble area ~ TP/Hit
    zero_alert_lbls = []
    for idx_m, m in enumerate(methods):
        pr = pooled[m]
        ma = float(pr["Mean_Alerts_per_cell"])
        sc_pct = int(pr["Hits_60"]) / 60.0 * 100.0
        tph = float(pr["TP_per_Hit"]) if pr["TP_per_Hit"] not in ("", "NA") else 0.0
        x_val = max(0.3, ma) if ma > 0 else 0.15
        if ma == 0:
            zero_alert_lbls.append(pc.METHOD_DISPLAY[m])
        sz = max(55.0, min(520.0, 55.0 + tph * 26.0))
        mk = _marker_of(m)
        ax_r.scatter(
            [x_val], [sc_pct], s=sz, c=_color_of(m), marker=mk,
            edgecolors="#111111", linewidths=0.9 if m == "11_k8" else 0.7, alpha=0.88, zorder=5 if m == "11_k8" else 3,
        )
        # Non-overlapping coordinate-aware text offsets
        _OFFSETS = {
            "11_k8": (12, 8, "left"),
            "Base-C": (12, -16, "left"),
            "U_MAGIC": (-14, -6, "right"),
            "U_NODLINK": (-14, -20, "right"),
            "U_FLASH": (-10, -26, "right"),
            "U_THREATRACE": (-12, 16, "right"),
            "U_KAIROS": (12, -14, "left"),
            "U_ORTHRUS": (-10, 10, "right"),
            "U_VELOX": (-10, -16, "right"),
            "T_MAGIC": (-14, -4, "right"),
            "T_NODLINK": (-14, -6, "right"),
            "T_VELOX": (12, 4, "left"),
            "T_KAIROS": (12, 12, "left"),
            "T_THREATRACE": (12, -16, "left"),
            "T_ORTHRUS": (-10, 12, "right"),
            "T_FLASH": (12, 14, "left"),
        }
        dx, dy, ha = _OFFSETS.get(m, (10, 8, "left"))
        lbl = f"{pc.METHOD_DISPLAY[m]}\n({ma:,.1f} al, {int(pr['Hits_60'])}/60)"
        ax_r.annotate(
            lbl, xy=(x_val, sc_pct), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold" if m == "11_k8" else "normal",
            ha=ha, color="#111111",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

    ax_r.set_xscale("log")
    ax_r.set_xlim(0.1, 400000)
    ax_r.set_ylim(-6, 106)
    ax_r.axhline(80.0, color="#666666", linestyle=":", linewidth=0.8)
    ax_r.axhline(90.0, color="#444444", linestyle=":", linewidth=0.8)
    ax_r.axvline(0.22, color="#AAAAAA", linestyle="--", linewidth=0.7)
    ax_r.text(
        0.15, 98, "Zero-alert\nzone", fontsize=6.9, color="#555555", ha="center", va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2),
    )
    if zero_alert_lbls:
        ax_r.text(0.98, 0.03, f"Zero-alert: {', '.join(zero_alert_lbls)}", transform=ax_r.transAxes, ha="right", va="bottom", fontsize=7.2, color="#555555")
    ax_r.set_xlabel("Mean Alerts per Cell TP+FP (log scale; lower is better)")
    ax_r.set_ylabel("Calibrated Scenario Coverage (%)")
    ax_r.set_title("(b) Operating-Point Pareto (Bubble Area scaled by TP/Hit)", loc="left")
    ax_r.grid(True, which="major", linestyle="--", alpha=0.35)

    save_all_4(fig, f"fig_p1_review_cost_{group_tag}")


# =============================================================================
# Fig 2: Per-Dataset 3-Panel Heatmaps (Shared Color Ranges Across Untuned & Tuned!)
# =============================================================================

def plot_fig2_heatmaps() -> None:
    pds = pc.read_csv(pc.TABLES_DIR / "p1_per_dataset.csv")
    by_md = {(r["method"], r["dataset"]): r for r in pds}

    # Compute SHARED exact per-metric color bounds across ALL 16 Paper 1 methods (both groups!)
    all_mcc = [float(by_md[(m, ds)]["MCC_mean"]) for m in pc.PAPER_METHODS_16 for ds in pc.ALL_DATASETS]
    all_f1 = [float(by_md[(m, ds)]["F1_mean"]) * 100.0 for m in pc.PAPER_METHODS_16 for ds in pc.ALL_DATASETS]
    all_log_al = [math.log10(1.0 + float(by_md[(m, ds)]["Mean_Alerts"])) for m in pc.PAPER_METHODS_16 for ds in pc.ALL_DATASETS]

    mcc_min = min(-0.02, min(all_mcc))
    mcc_max = max(0.75, max(all_mcc))
    f1_max = max(75.0, max(all_f1))
    al_max = max(5.5, max(all_log_al))

    for group_tag, ext_methods in (("untuned", pc.UNTUNED_METHODS_7), ("tuned", pc.TUNED_METHODS_7)):
        methods = ("11_k8", "Base-C") + ext_methods
        n_m = len(methods)
        n_d = len(pc.ALL_DATASETS)

        mat_mcc = np.zeros((n_m, n_d), dtype=np.float64)
        mat_f1 = np.zeros((n_m, n_d), dtype=np.float64)
        mat_al = np.zeros((n_m, n_d), dtype=np.float64)
        raw_al = np.zeros((n_m, n_d), dtype=np.float64)

        for i, m in enumerate(methods):
            for j, ds in enumerate(pc.ALL_DATASETS):
                r = by_md[(m, ds)]
                mat_mcc[i, j] = float(r["MCC_mean"])
                mat_f1[i, j] = float(r["F1_mean"]) * 100.0
                raw_al[i, j] = float(r["Mean_Alerts"])
                mat_al[i, j] = math.log10(1.0 + raw_al[i, j])

        fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), sharey=True, constrained_layout=True)
        ds_lbls = [pc.DS_SHORT[ds] for ds in pc.ALL_DATASETS]
        m_lbls = [pc.METHOD_DISPLAY[m] for m in methods]

        # Panel a: MCC (linear diverging around 0, preserving negative MCC!)
        norm_mcc = TwoSlopeNorm(vmin=mcc_min, vcenter=0.0, vmax=mcc_max)
        im0 = axes[0].imshow(mat_mcc, cmap="RdYlBu", norm=norm_mcc, aspect="auto")
        axes[0].set_title("(a) MCC", loc="left")
        for i in range(n_m):
            for j in range(n_d):
                v = mat_mcc[i, j]
                txt = "0.000" if abs(v) < 5e-4 else (f"{v:+.3f}" if v < 0 else f"{v:.3f}")
                col = "white" if v > 0.45 * mcc_max else "#111111"
                axes[0].text(j, i, txt, ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if i == 0 else "normal")
        cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
        pos_ticks = [t for t in (0.0, 0.2, 0.4, 0.6, 0.75) if t <= mcc_max + 1e-6]
        cb0.set_ticks([mcc_min] + pos_ticks)
        cb0.set_ticklabels([f"{mcc_min:.2f}"] + [f"{t:.1f}" if t != 0.75 else "0.75" for t in pos_ticks])

        # Panel b: F1 (%) (linear)
        im1 = axes[1].imshow(mat_f1, cmap="YlGnBu", vmin=0.0, vmax=f1_max, aspect="auto")
        axes[1].set_title("(b) F1 (%)", loc="left")
        for i in range(n_m):
            for j in range(n_d):
                v = mat_f1[i, j]
                col = "white" if v > 0.55 * f1_max else "#111111"
                axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.3, color=col, fontweight="bold" if i == 0 else "normal")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

        # Panel c: Mean Alerts (log10(1+alerts), lower is better!)
        im2 = axes[2].imshow(mat_al, cmap="YlOrRd", vmin=0.0, vmax=al_max, aspect="auto")
        axes[2].set_title("(c) Mean Alerts / Cell", loc="left")
        for i in range(n_m):
            for j in range(n_d):
                rv = raw_al[i, j]
                lv = mat_al[i, j]
                txt = "0" if rv == 0 else (f"{rv:.1f}" if rv < 100 else (f"{rv:,.0f}" if rv < 10000 else f"{rv/1000:.0f}k"))
                col = "white" if lv > 0.62 * al_max else "#111111"
                axes[2].text(j, i, txt, ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if i == 0 else "normal")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03, label="log10(1 + alerts)")

        for ax in axes:
            ax.set_xticks(np.arange(n_d))
            ax.set_xticklabels(ds_lbls, rotation=22, ha="right")
        axes[0].set_yticks(np.arange(n_m))
        axes[0].set_yticklabels(m_lbls)

        fig.suptitle(f"Per-Dataset 5-Seed Mean Comparison ({group_tag.title()} External Baselines, Shared Color Scales)", fontweight="bold", fontsize=11.0)
        fig.text(
            0.5, -0.04,
            "a,b: linear scale (higher is better; negative MCC preserved); c: log10(1+alerts) (lower is better).",
            ha="center", va="top", fontsize=8.3, color="#333333", style="italic",
        )
        save_all_4(fig, f"fig_p1_datasets_{group_tag}")


# =============================================================================
# Fig 3a: `11_k8 - Base-C` Per-Dataset 5-Seed TP/FP Delta Bar Chart (Drawn ONCE!)
# =============================================================================

def plot_fig3a_basec_delta() -> None:
    pds = pc.read_csv(pc.TABLES_DIR / "p1_per_dataset.csv")
    by_md = {(r["method"], r["dataset"]): r for r in pds}

    dtp = [int(by_md[("11_k8", ds)]["TP_sum"]) - int(by_md[("Base-C", ds)]["TP_sum"]) for ds in pc.ALL_DATASETS]
    dfp = [int(by_md[("11_k8", ds)]["FP_sum"]) - int(by_md[("Base-C", ds)]["FP_sum"]) for ds in pc.ALL_DATASETS]
    dmcc = [(float(by_md[("11_k8", ds)]["MCC_mean"]) - float(by_md[("Base-C", ds)]["MCC_mean"])) for ds in pc.ALL_DATASETS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]}, constrained_layout=True)
    x = np.arange(len(pc.ALL_DATASETS))
    w = 0.36
    b1 = ax1.bar(x - w / 2, dtp, width=w, color="#0072B2", edgecolor="#222222", linewidth=0.6, label="5-Seed ΔTP (higher is better)")
    b2 = ax1.bar(x + w / 2, dfp, width=w, color="#D55E00", edgecolor="#222222", linewidth=0.6, label="5-Seed ΔFP (lower is better)")
    for bars in (b1, b2):
        for rect in bars:
            v = int(round(rect.get_height()))
            y = v + (2.5 if v >= 0 else -2.5)
            ax1.text(rect.get_x() + rect.get_width() / 2, y, f"{v:+d}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0)
    ax1.axhline(0.0, color="#222222", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([pc.DS_SHORT[ds] for ds in pc.ALL_DATASETS])
    ax1.set_ylabel("5-Seed Cumulative Entity Count Delta")
    ax1.set_title("(a) 11_k8 − Base-C: 5-Seed Cum ΔTP and ΔFP", loc="left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True)
    ymin, ymax = ax1.get_ylim()
    ax1.set_ylim(min(ymin - 10, -15), ymax + 20)

    cols = ["#009E73" if v >= 0 else "#CC3311" for v in dmcc]
    b3 = ax2.bar(x, dmcc, width=0.52, color=cols, edgecolor="#222222", linewidth=0.6)
    for rect, v in zip(b3, dmcc):
        y = v + (0.004 if v >= 0 else -0.004)
        ax2.text(rect.get_x() + rect.get_width() / 2, y, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8)
    ax2.axhline(0.0, color="#222222", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([pc.DS_SHORT[ds] for ds in pc.ALL_DATASETS])
    ax2.set_ylabel("Per-Dataset 5-Seed Mean ΔMCC")
    ax2.set_title("(b) 11_k8 − Base-C: Per-Dataset ΔMCC", loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(min(y2_lo - 0.015, -0.03), max(y2_hi + 0.025, 0.12))

    save_all_4(fig, "fig_p1_basec_delta")


# =============================================================================
# Fig 3b: Full-Node Continuous Ranking Supplementary Curves (`full_combo` & `full_native`)
# =============================================================================

def plot_fig3b_full_ranking() -> None:
    curves = pc.read_csv(pc.D_REVIEW / "out/curves.csv")
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True, constrained_layout=True)

    panels = [
        (ax_l, "full_combo", ("11_k8", "Base-C") + pc.UNTUNED_METHODS_7, "(a) Full-Node Combo (Alerts Promoted + Background): Untuned"),
        (ax_r, "full_combo", ("11_k8", "Base-C") + pc.TUNED_METHODS_7, "(b) Full-Node Combo (Alerts Promoted + Background): Tuned"),
    ]
    for ax, trk, mlist, title in panels:
        for m in mlist:
            pts = [
                (int(r["K"]), float(r["SC"]) * 100.0)
                for r in curves
                if r["method"] == m and r["track"] == trk and r["mode"] == "expected" and int(r["K"]) >= 1
            ]
            pts.sort(key=lambda x: x[0])
            if not pts:
                continue
            xs = np.array([p[0] for p in pts], dtype=np.float64)
            ys = np.array([p[1] for p in pts], dtype=np.float64)
            lw = 2.5 if m == "11_k8" else (1.9 if m == "Base-C" else 1.3)
            ls = "-" if m in ("11_k8", "Base-C") else "--"
            ax.step(xs, ys, where="post", color=_color_of(m), linewidth=lw, linestyle=ls, label=pc.METHOD_DISPLAY[m], zorder=5 if m == "11_k8" else 2)
        ax.axhline(80.0, color="#666666", linestyle=":", linewidth=0.9)
        ax.axhline(90.0, color="#444444", linestyle=":", linewidth=0.9)
        ax.set_xscale("log")
        ax.set_xlim(1, 200000)
        ax.set_ylim(-2, 104)
        ax.set_xlabel("Full-Node Retrieval Budget K per Cell (log scale)")
        ax.set_title(title, loc="left")
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", ncol=2, frameon=True)
    ax_l.set_ylabel("Scenario Coverage across 60 Opportunities (%)")
    save_all_4(fig, "fig_p1_full_ranking")


def main() -> None:
    pc.ensure_dirs()
    configure_fonts()
    plot_fig1_review_cost("untuned", pc.UNTUNED_METHODS_7)
    plot_fig1_review_cost("tuned", pc.TUNED_METHODS_7)
    plot_fig2_heatmaps()
    plot_fig3a_basec_delta()
    plot_fig3b_full_ranking()
    print("[PLOT-P1 ALL DONE] Exported all 6 publication figure sets in PDF, SVG, _path.svg, and 300-DPI PNG.", flush=True)


if __name__ == "__main__":
    main()
