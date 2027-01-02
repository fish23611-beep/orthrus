#!/usr/bin/env python3
"""Render 6 Publication-Grade V2 Tuned-Only Paper Figures (PNG 300 DPI + Pure-Vector PDF)
into `experiments/v2_netflow_ab/v18_posthoc/figures/`.

Strictly pure CPU, strictly Tuned-Only (ZERO Default/Untuned), strictly unified single-seed
mean reporting convention:
  1. `fig3_macro_v2`             — 6-DS Macro-MCC & Macro-ADP bar chart (7 Tuned + CausaLite)
  2. `fig4_heatmap_v2`           — 6 DS x 8 methods pure-vector heatmap (MCC / F1% / Mean FP/Seed)
  3. `fig5_pr_tradeoff_v2`       — 3-panel: (a) Alert-Prefix PR, (b) Recall vs Mean FP/Cell, (c) MCC vs Mean FP/Cell
  4. `fig6_overhead_v2`          — CausaLite V2 throughput & stage share + 8-method Peak GPU VRAM
  5. `fig7_ablation_v2`          — V2 ablation: (a) Base foundation, (b) Incremental FP-suppression, (c) C-Prop-D1 cluster m
  6. `fig8a_oracle_and_budget_v2`— Left: Val-Calibrated vs Test-Oracle MCC; Right: Same-FP (FP<=B) per-seed TP paired dots + means
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd

REPO_NEXT = Path(__file__).resolve().parents[3]
AB_ROOT = REPO_NEXT / "experiments/v2_netflow_ab"
BATCH1_TABLES = AB_ROOT / "batch1_causalite_full/tables"
OUT_ROOT = AB_ROOT / "v18_posthoc"
CACHE_DIR = OUT_ROOT / "cache"
FIGS_DIR = OUT_ROOT / "figures"

# Locked colorblind-safe academic palette
SYS_COLORS = {
    "CausaLite": "#1B4F72",
    "11_k8": "#1B4F72",
    "Base-C": "#5D7A93",
    "VELOX": "#D55E00",
    "ORTHRUS": "#009E73",
    "MAGIC": "#CC79A7",
    "NODLINK": "#E69F00",
    "KAIROS": "#7F7F7F",
    "FLASH": "#56B4E9",
    "THREATRACE": "#8C564B",
}
C_HERO = SYS_COLORS["CausaLite"]
C_BASEC = SYS_COLORS["Base-C"]
C_HERO_LIGHT = "#7FB3D5"
C_VERMILION = "#C92A2A"
C_AMBER = "#D4882A"
C_TEAL = "#2A8C82"
C_EDGE = "#222222"
C_GRID = "#CCCCCC"

PUBLISHED_BASELINES = ("THREATRACE", "FLASH", "KAIROS", "NODLINK", "MAGIC", "ORTHRUS", "VELOX")
EXT_HEATMAP_ORDER = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
BASELINE_DISP = {
    "THREATRACE": "ThreaTrace",
    "FLASH": "FLASH",
    "KAIROS": "KAIROS",
    "NODLINK": "NODLINK",
    "MAGIC": "MAGIC",
    "ORTHRUS": "ORTHRUS",
    "VELOX": "VELOX",
}
CANONICAL_DS = (
    "THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3",
    "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5",
)
DS_LABEL = {
    "THEIA_E3": "THEIA-E3",
    "CADETS_E3": "CADETS-E3",
    "CLEARSCOPE_E3": "CLEAR-E3",
    "THEIA_E5": "THEIA-E5",
    "CADETS_E5": "CADETS-E5",
    "CLEARSCOPE_E5": "CLEAR-E5",
}


def _base_key(m: str) -> str:
    if m in ("11_k8", "CausaLite"):
        return "CausaLite"
    if m == "Base-C":
        return "Base-C"
    return m.split("_", 1)[1] if "_" in m else m


def _color_of(m: str) -> str:
    return SYS_COLORS[_base_key(m)]


def _display_clean(m: str) -> str:
    if m == "11_k8":
        return "CausaLite"
    if m == "Base-C":
        return "Base-C"
    pref, name = m.split("_", 1)
    return f"{pref}-{BASELINE_DISP.get(name, name)}"


def lighten_hex(hex_col: str, amount: float = 0.54) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_col)
    return (r + (1.0 - r) * amount, g + (1.0 - g) * amount, b + (1.0 - b) * amount)


def apply_style(*, box_spines: bool = True) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "text.color": "#1A1A1A",
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#1A1A1A",
        "axes.labelsize": 9.2,
        "axes.labelcolor": "#1A1A1A",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.color": "#1A1A1A",
        "ytick.color": "#1A1A1A",
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "axes.spines.top": box_spines,
        "axes.spines.right": box_spines,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.80,
        "axes.edgecolor": C_EDGE,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.55,
    })


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=C_GRID, linestyle="--", linewidth=0.55, alpha=0.55, zorder=0)


def save_png_pdf(fig: plt.Figure, stem: str) -> None:
    base = FIGS_DIR / stem
    mpl.rcParams["pdf.fonttype"] = 42
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.{{png,pdf}}", flush=True)


def read_png_info(path: Path) -> tuple[int, int, float]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    dpi = 0.0
    idx = 8
    while idx + 8 <= len(data):
        ln, ctype = struct.unpack(">I4s", data[idx : idx + 8])
        if ctype == b"pHYs" and ln == 9:
            ppux, _, unit = struct.unpack(">IIB", data[idx + 8 : idx + 17])
            if unit == 1:
                dpi = ppux * 0.0254
            break
        idx += 12 + ln
    return w, h, dpi


# =============================================================================
# 1. fig3_macro_v2: 6-DS Macro-MCC & Macro-ADP (7 Tuned + CausaLite, Tuned-Only)
# =============================================================================

def plot_fig3_macro_v2() -> None:
    apply_style(box_spines=True)
    df = pd.read_csv(OUT_ROOT / "table2_main_tuned_v2_means.csv")
    m6 = df[df["scope"] == "MACRO_6"].set_index("method")

    rows = []
    for bl in PUBLISHED_BASELINES:
        mk = f"T_{bl}"
        r = m6.loc[mk]
        rows.append({
            "key": bl,
            "label": f"T-{BASELINE_DISP[bl]}",
            "color": SYS_COLORS[bl],
            "mcc": float(r["MCC_mean"]),
            "mcc_sd": float(r["MCC_sd"]),
            "adp": float(r["ADP_mean"]),
            "adp_sd": float(r["ADP_sd"]),
        })
    rows.sort(key=lambda d: (d["mcc"], d["adp"]))

    r_cl = m6.loc["11_k8"]
    cl_mcc, cl_mcc_sd = float(r_cl["MCC_mean"]), float(r_cl["MCC_sd"])
    cl_adp, cl_adp_sd = float(r_cl["ADP_mean"]), float(r_cl["ADP_sd"])

    fig = plt.figure(figsize=(8.2, 5.5), facecolor="white")
    ax_top = fig.add_axes([0.110, 0.560, 0.860, 0.340])
    ax_bot = fig.add_axes([0.110, 0.165, 0.860, 0.340], sharex=ax_top)

    x = np.arange(len(rows) + 1, dtype=float)
    bw = 0.56

    for _ax in (ax_top, ax_bot):
        style_grid(_ax, axis="y")
        _ax.axvline(len(rows) - 0.5, color="#AAAAAA", linestyle=":", linewidth=0.90, zorder=2)

    for i, r in enumerate(rows):
        ax_top.bar(x[i], r["mcc"], width=bw, color=r["color"], edgecolor=C_EDGE, lw=0.70, zorder=3)
        if r["mcc_sd"] > 0:
            ax_top.errorbar(x[i], r["mcc"], yerr=r["mcc_sd"], fmt="none", ecolor="#1A1A1A", elinewidth=0.9, capsize=2.5, zorder=4)
        ax_top.text(x[i], r["mcc"] + r["mcc_sd"] + 0.008, f"{r['mcc']:.3f}",
                    ha="center", va="bottom", fontsize=7.8, color="#1A1A1A", zorder=5)

        ax_bot.bar(x[i], r["adp"], width=bw, color=r["color"], edgecolor=C_EDGE, lw=0.70, zorder=3)
        if r["adp_sd"] > 0:
            ax_bot.errorbar(x[i], r["adp"], yerr=r["adp_sd"], fmt="none", ecolor="#1A1A1A", elinewidth=0.9, capsize=2.5, zorder=4)
        ax_bot.text(x[i], r["adp"] + r["adp_sd"] + 0.020, f"{r['adp']:.3f}",
                    ha="center", va="bottom", fontsize=7.8, color="#1A1A1A", zorder=5)

    # CausaLite hero bar
    ax_top.bar(x[-1], cl_mcc, width=0.60, color=C_HERO, edgecolor="#0B2239", lw=1.30, zorder=4)
    ax_top.errorbar(x[-1], cl_mcc, yerr=cl_mcc_sd, fmt="none", ecolor="#0B2239", elinewidth=1.05, capsize=3.0, zorder=5)
    ax_top.text(x[-1], cl_mcc + cl_mcc_sd + 0.010, f"{cl_mcc:.3f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_HERO, zorder=6)

    ax_bot.bar(x[-1], cl_adp, width=0.60, color=C_HERO, edgecolor="#0B2239", lw=1.30, zorder=4)
    ax_bot.errorbar(x[-1], cl_adp, yerr=cl_adp_sd, fmt="none", ecolor="#0B2239", elinewidth=1.05, capsize=3.0, zorder=5)
    ax_bot.text(x[-1], cl_adp + cl_adp_sd + 0.022, f"{cl_adp:.3f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_HERO, zorder=6)

    ax_top.set_ylim(0.0, 0.375)
    ax_top.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_top.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax_top.set_ylabel("Macro MCC")
    ax_top.set_title("(a) Validation-Calibrated Macro MCC (6 Datasets × 5 Seeds, Tuned-Only)", loc="left", fontsize=9.5, pad=5)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.tick_params(axis="x", length=0)

    ax_bot.set_ylim(0.0, 0.92)
    ax_bot.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_bot.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax_bot.set_ylabel("Macro ADP")
    ax_bot.set_title("(b) Macro ADP (PIDSMaker Protocol, Tuned-Only)", loc="left", fontsize=9.5, pad=5)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([r["label"] for r in rows] + ["CausaLite"],
                           rotation=22, ha="right", rotation_mode="anchor", fontsize=8.6)
    ax_bot.get_xticklabels()[-1].set_fontweight("bold")
    ax_bot.get_xticklabels()[-1].set_color(C_HERO)
    ax_bot.set_xlim(-0.62, len(rows) + 0.62)
    fig.align_ylabels([ax_top, ax_bot])

    leg_handles = [
        Patch(facecolor=C_HERO, edgecolor="#0B2239", lw=1.1, label="CausaLite (Full, Val-Calibrated, ±1 SD)"),
        Patch(facecolor="#C5CCD3", edgecolor=C_EDGE, lw=0.70, label="External Baselines (Tuned, ±1 SD across 5 seeds)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.54, 0.985),
               ncol=2, fontsize=8.3, columnspacing=1.4, handlelength=1.4, handletextpad=0.4, frameon=False)

    save_png_pdf(fig, "fig3_macro_v2")


# =============================================================================
# 2. fig4_heatmap_v2: 6 Datasets x 8 Methods Pure-Vector Heatmap
# =============================================================================

def _draw_vector_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    cmap_name: str,
    norm: Normalize,
    cell_texts: list[list[str]],
    text_colors: list[list[str]],
    title: str,
    *,
    cbar_ticks: list[float],
    cbar_ticklabels: list[str],
    cbar_label: str = "",
) -> None:
    n_m, n_d = mat.shape
    cmap = mpl.colormaps[cmap_name]
    for i in range(n_m):
        for j in range(n_d):
            rgba = cmap(norm(float(mat[i, j])))
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5), 1.0, 1.0,
                    facecolor=rgba, edgecolor=rgba, linewidth=0.15,
                    antialiased=False, rasterized=False, zorder=1,
                )
            )
            ax.text(
                j, i, cell_texts[i][j],
                ha="center", va="center", fontsize=7.7,
                color=text_colors[i][j],
                fontweight="bold" if i == 0 else "normal",
                zorder=3,
            )
    ax.set_xlim(-0.5, n_d - 0.5)
    ax.set_ylim(n_m - 0.5, -0.5)
    ax.set_title(title, loc="left", fontsize=9.8, pad=5)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.2%", pad=0.07)
    n_steps = 256
    edges = np.linspace(0.0, 1.0, n_steps + 1)
    for k in range(n_steps):
        y0, y1 = float(edges[k]), float(edges[k + 1])
        rgba = cmap(0.5 * (y0 + y1))
        cax.add_patch(
            Rectangle(
                (0.0, y0), 1.0, (y1 - y0) * 1.01,
                facecolor=rgba, edgecolor="none", linewidth=0.0,
                antialiased=False, rasterized=False,
            )
        )
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, 1.0)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks([float(norm(t)) for t in cbar_ticks])
    cax.set_yticklabels(cbar_ticklabels, fontsize=8.0)
    if cbar_label:
        cax.set_ylabel(cbar_label, fontsize=8.4)
    for sp in cax.spines.values():
        sp.set_linewidth(0.75)
        sp.set_edgecolor("#333333")


def _fmt_fp(rv: float) -> str:
    if rv == 0.0:
        return "0"
    if rv < 100.0:
        return f"{rv:.1f}"
    if rv < 10_000.0:
        return f"{rv:,.0f}"
    return f"{rv / 1000.0:.0f}k"


def plot_fig4_heatmap_v2() -> None:
    apply_style(box_spines=True)
    df = pd.read_csv(OUT_ROOT / "table2_main_tuned_v2_means.csv")
    by_md = {(r["method"], r["scope"]): r for _, r in df.iterrows() if r["scope"] != "MACRO_6"}

    methods = ["11_k8"] + [f"T_{m}" for m in EXT_HEATMAP_ORDER]
    n_m, n_d = len(methods), len(CANONICAL_DS)

    all_mcc = [float(by_md[(m, ds)]["MCC_mean"]) for m in methods for ds in CANONICAL_DS]
    all_f1 = [float(by_md[(m, ds)]["F1_mean"]) * 100.0 for m in methods for ds in CANONICAL_DS]
    all_log_fp = [math.log10(1.0 + float(by_md[(m, ds)]["FP_per_seed_mean"])) for m in methods for ds in CANONICAL_DS]

    mcc_min = min(-0.02, min(all_mcc))
    mcc_max = max(0.75, max(all_mcc))
    f1_max = max(75.0, max(all_f1))
    fp_max = max(6.0, max(all_log_fp))

    norm_mcc = TwoSlopeNorm(vmin=mcc_min, vcenter=0.0, vmax=mcc_max)
    norm_f1 = Normalize(vmin=0.0, vmax=f1_max)
    norm_fp = Normalize(vmin=0.0, vmax=fp_max)

    pos_ticks = [t for t in (0.0, 0.2, 0.4, 0.6, 0.75) if t <= mcc_max + 1e-6]
    mcc_ticks = [mcc_min] + pos_ticks
    mcc_tlbls = [f"{mcc_min:.2f}"] + [f"{t:.1f}" if t != 0.75 else "0.75" for t in pos_ticks]
    f1_ticks = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0]
    fp_ticks = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    mat_mcc = np.zeros((n_m, n_d))
    mat_f1 = np.zeros((n_m, n_d))
    mat_fp = np.zeros((n_m, n_d))
    txt_mcc, col_mcc, txt_f1, col_f1, txt_fp, col_fp = [], [], [], [], [], []

    for i, m in enumerate(methods):
        rm_t, rm_c, rf_t, rf_c, rp_t, rp_c = [], [], [], [], [], []
        for j, ds in enumerate(CANONICAL_DS):
            r = by_md[(m, ds)]
            vm = float(r["MCC_mean"])
            vf = float(r["F1_mean"]) * 100.0
            rv = float(r["FP_per_seed_mean"])
            vp = math.log10(1.0 + rv)

            mat_mcc[i, j] = vm
            mat_f1[i, j] = vf
            mat_fp[i, j] = vp

            rm_t.append("0.000" if abs(vm) < 5e-4 else (f"{vm:+.3f}" if vm < 0 else f"{vm:.3f}"))
            rm_c.append("white" if vm > 0.45 * mcc_max else "#111111")

            rf_t.append(f"{vf:.1f}")
            rf_c.append("white" if vf > 0.55 * f1_max else "#111111")

            rp_t.append(_fmt_fp(rv))
            rp_c.append("white" if vp > 3.60 else "#111111")

        txt_mcc.append(rm_t); col_mcc.append(rm_c)
        txt_f1.append(rf_t); col_f1.append(rf_c)
        txt_fp.append(rp_t); col_fp.append(rp_c)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.955, top=0.85, bottom=0.17, wspace=0.22)
    ds_lbls = [DS_LABEL[ds] for ds in CANONICAL_DS]
    m_lbls = [_display_clean(m) for m in methods]

    _draw_vector_heatmap(
        axes[0], mat_mcc, "RdYlBu", norm_mcc, txt_mcc, col_mcc, "(a) MCC",
        cbar_ticks=mcc_ticks, cbar_ticklabels=mcc_tlbls,
    )
    _draw_vector_heatmap(
        axes[1], mat_f1, "YlGnBu", norm_f1, txt_f1, col_f1, "(b) F1 (%)",
        cbar_ticks=f1_ticks, cbar_ticklabels=[f"{int(t)}" for t in f1_ticks],
    )
    _draw_vector_heatmap(
        axes[2], mat_fp, "YlOrRd", norm_fp, txt_fp, col_fp, "(c) Mean FP / Seed",
        cbar_ticks=fp_ticks, cbar_ticklabels=[f"{int(t)}" for t in fp_ticks],
        cbar_label=r"$\log_{10}(1 + \mathrm{Mean\ FP})$",
    )

    for ax in axes:
        ax.set_xticks(np.arange(n_d))
        ax.set_xticklabels(ds_lbls, rotation=22, ha="right", fontsize=8.4)
        ax.axhline(0.5, color="#1A1A1A", linewidth=1.15, linestyle="-", zorder=4)
    axes[0].set_yticks(np.arange(n_m))
    axes[0].set_yticklabels(m_lbls, fontsize=8.6)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].get_yticklabels()[0].set_color(C_HERO)

    fig.suptitle(
        "Per-Dataset 5-Seed Mean Comparison (V2 Tuned-Only, 6 Datasets × 8 Methods)",
        fontweight="bold", fontsize=11.0, y=0.96,
    )
    fig.text(
        0.52, 0.02,
        r"Panel (a): piecewise-linear diverging scale centered at 0; Panel (b): linear F1 (%) (higher is better); Panel (c): $\log_{10}(1 + \mathrm{Mean\ FP/Seed})$ with single-seed means annotated (lower is better).",
        ha="center", va="bottom", fontsize=8.2, color="#333333", style="italic",
    )
    save_png_pdf(fig, "fig4_heatmap_v2")


# =============================================================================
# 3. fig5_pr_tradeoff_v2: Alert-Prefix PR, Recall vs Mean FP/Cell, MCC vs Mean FP/Cell
# =============================================================================

def plot_fig5_pr_tradeoff_v2() -> None:
    apply_style(box_spines=True)
    q_off = pd.read_csv(CACHE_DIR / "curves_v2_queue_offline.csv")
    m6 = pd.read_csv(OUT_ROOT / "table2_main_tuned_v2_means.csv")
    m6 = m6[m6["scope"] == "MACRO_6"].set_index("method")

    methods = ["11_k8"] + [f"T_{m}" for m in EXT_HEATMAP_ORDER]

    fig = plt.figure(figsize=(14.6, 4.45), facecolor="white")
    ax_pr = fig.add_axes([0.052, 0.165, 0.268, 0.665])
    ax_fr = fig.add_axes([0.388, 0.165, 0.268, 0.665])
    ax_mc = fig.add_axes([0.726, 0.165, 0.256, 0.665])

    # Panel (a): Background standard F1 isolines
    style_grid(ax_pr, axis="both")
    for f1_v in (10.0, 20.0, 30.0):
        r_min = (100.0 * f1_v) / (200.0 - f1_v)
        r_iso = np.linspace(r_min, 75.5, 400)
        p_iso = (f1_v * r_iso) / (2.0 * r_iso - f1_v)
        ax_pr.plot(r_iso, p_iso, color="#9AA5B1", linestyle="--", linewidth=0.80, alpha=0.65, zorder=1)
        r_lbl = 74.6
        p_lbl = (f1_v * r_lbl) / (2.0 * r_lbl - f1_v)
        ax_pr.text(
            r_lbl, p_lbl + 1.2, f"F1={int(f1_v)}%",
            ha="right", va="bottom", fontsize=6.9, color="#6C7A89",
            bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.80),
            zorder=2,
        )

    style_grid(ax_fr, axis="both")
    legend_handles = []
    low_fp_recall: dict[str, float] = {}

    for m in methods:
        col = _color_of(m)
        lbl = _display_clean(m)
        lw = 2.45 if m == "11_k8" else 1.35
        ls = "-" if m == "11_k8" else ("--" if m.endswith(("MAGIC", "NODLINK", "FLASH")) else "-.")
        z = 6 if m == "11_k8" else 3

        sub = q_off[q_off["method"] == m].sort_values("K")
        if len(sub) > 0:
            rs = sub["recall_pct"].to_numpy(dtype=float)
            ps = sub["precision_pct"].to_numpy(dtype=float)
            fps = sub["FP_per_cell"].to_numpy(dtype=float)

            low_mask = fps <= 30.0
            low_fp_recall[m] = float(rs[low_mask].max()) if np.any(low_mask) else 0.0

            ax_pr.plot(rs, ps, color=col, lw=lw, ls=ls, zorder=z)
            if m == "11_k8":
                ax_pr.scatter([rs[-1]], [ps[-1]], s=115, facecolors="none", edgecolors=C_HERO,
                              marker="o", linewidths=1.15, zorder=z + 2)
                ax_pr.scatter([rs[-1]], [ps[-1]], s=60, facecolor=C_HERO, edgecolor="white",
                              marker="o", linewidths=1.25, zorder=z + 3)
                f1_cl = 2.0 * rs[-1] * ps[-1] / (rs[-1] + ps[-1])
                ax_pr.annotate(
                    f"CausaLite\nR={rs[-1]:.1f}%, P={ps[-1]:.1f}%\nF1={f1_cl:.1f}%",
                    xy=(rs[-1], ps[-1]), xytext=(16, 15), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=C_HERO, linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FC", edgecolor=C_HERO, lw=0.80, alpha=0.96),
                    arrowprops=dict(arrowstyle="-|>", color=C_HERO, lw=1.0, mutation_scale=9.0, shrinkA=0, shrinkB=5),
                    zorder=9,
                )
            else:
                ax_pr.scatter([rs[-1]], [ps[-1]], s=34, facecolor=col, edgecolor="#111111",
                              marker="o", linewidths=0.65, zorder=z + 2)

            pos_mask = fps > 0.0
            if np.any(pos_mask):
                ax_fr.plot(fps[pos_mask], rs[pos_mask], color=col, lw=lw, ls=ls, zorder=z)
                if fps[-1] >= 1.0:
                    if m == "11_k8":
                        ax_fr.scatter([fps[-1]], [rs[-1]], s=115, facecolors="none", edgecolors=C_HERO,
                                      marker="o", linewidths=1.15, zorder=z + 2)
                        ax_fr.scatter([fps[-1]], [rs[-1]], s=60, facecolor=C_HERO, edgecolor="white",
                                      marker="o", linewidths=1.25, zorder=z + 3)
                    else:
                        ax_fr.scatter([fps[-1]], [rs[-1]], s=34, facecolor=col, edgecolor="#111111",
                                      marker="o", linewidths=0.65, zorder=z + 2)
        else:
            low_fp_recall[m] = 0.0

        legend_handles.append(
            Line2D([0], [0], color=col, lw=lw, ls=ls, marker="o" if m == "11_k8" else None,
                   markersize=4.5, markeredgecolor="#111111", markeredgewidth=0.5, label=lbl)
        )

    ax_pr.set_xlim(-1.0, 77.0)
    ax_pr.set_xticks([0, 15, 30, 45, 60, 75])
    ax_pr.set_ylim(-2.0, 102.0)
    ax_pr.set_yticks([0, 20, 40, 60, 80, 100])
    ax_pr.set_xlabel("Pooled Recall (%) [Emitted Alert Prefix]")
    ax_pr.set_ylabel("Precision (%)")
    ax_pr.set_title("(a) Alert-Prefix Precision–Recall (Emitted)", loc="left", fontsize=9.3, pad=5)

    ax_fr.axvline(30.0, color="#7F8C8D", linestyle="--", linewidth=1.05, alpha=0.85, zorder=2)
    ax_fr.text(
        25.5, 74.2, "Mean FP = 30", ha="right", va="top", fontsize=7.5, fontweight="bold", color="#4A5568",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90), zorder=7,
    )
    froc_txt = (
        "Alert-Prefix Recall (Mean FP ≤ 30):\n"
        f"CausaLite: {low_fp_recall['11_k8']:.1f}%\n"
        f"T-VELOX: {low_fp_recall['T_VELOX']:.1f}%  |  T-MAGIC: {low_fp_recall['T_MAGIC']:.1f}%\n"
        f"T-ORTHRUS: {low_fp_recall['T_ORTHRUS']:.1f}% | T-NODLINK: {low_fp_recall['T_NODLINK']:.1f}%"
    )
    ax_fr.text(
        0.295, 0.96, froc_txt, transform=ax_fr.transAxes,
        ha="left", va="top", fontsize=6.9, color="#1A2430", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor="#C6D0DC", lw=0.75, alpha=0.96),
        zorder=8,
    )
    ax_fr.set_xscale("log")
    ax_fr.set_xlim(1.0, 350_000.0)
    ax_fr.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax_fr.set_ylim(-1.5, 78.0)
    ax_fr.set_yticks([0, 15, 30, 45, 60, 75])
    ax_fr.set_xlabel("Mean FP per Cell (log scale)")
    ax_fr.set_ylabel("Pooled Recall (%)")
    ax_fr.set_title("(b) Recall vs. Mean FP per Cell", loc="left", fontsize=9.3, pad=5)

    # Panel (c): Macro MCC vs Mean FP per Cell Pareto
    style_grid(ax_mc, axis="both")
    offsets_v2 = {
        "11_k8": (10, 2, "left", "center"),
        "T_VELOX": (9, 7, "left", "bottom"),
        "T_ORTHRUS": (-6, 18, "center", "bottom"),
        "T_KAIROS": (8, 16, "left", "bottom"),
        "T_THREATRACE": (12, -13, "left", "top"),
        "T_MAGIC": (-10, 18, "right", "bottom"),
        "T_NODLINK": (-4, -18, "right", "top"),
        "T_FLASH": (18, 18, "left", "bottom"),
    }

    has_zero_fp = False
    for m in methods:
        col = _color_of(m)
        lbl = _display_clean(m)
        mcc_v = float(m6.loc[m, "MCC_mean"])
        fp_mean = float(m6.loc[m, "Mean_FP_per_cell"])
        tp_mean = float(m6.loc[m, "TP_per_seed_mean"])
        is_zero = (fp_mean == 0.0 and tp_mean == 0.0)
        xv = 0.16 if is_zero else fp_mean

        if is_zero:
            has_zero_fp = True
            ax_mc.scatter([xv], [mcc_v], s=58, facecolors="none", edgecolors=col,
                          marker="o", linewidths=1.8, zorder=5)
            ann_txt = f"{lbl}\n(0 TP / 0 FP)"
        elif m == "11_k8":
            ax_mc.scatter([xv], [mcc_v], s=140, facecolors="none", edgecolors=C_HERO,
                          marker="o", linewidths=1.25, zorder=6)
            ax_mc.scatter([xv], [mcc_v], s=76, facecolor=C_HERO, edgecolor="white",
                          marker="o", linewidths=1.4, zorder=7)
            ann_txt = f"CausaLite\n({fp_mean:.1f} FP, {mcc_v:.3f})"
        else:
            ax_mc.scatter([xv], [mcc_v], s=48, facecolor=col, edgecolor="#111111",
                          marker="o", linewidths=0.75, zorder=4)
            ann_txt = lbl

        dx, dy, ha, va = offsets_v2.get(m, (8, 6, "left", "bottom"))
        ax_mc.annotate(
            ann_txt, xy=(xv, mcc_v), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va,
            fontsize=7.5 if m == "11_k8" else 7.0,
            fontweight="bold" if m == "11_k8" else "normal",
            color=C_HERO if m == "11_k8" else "#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88) if is_zero else None,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6) if abs(dx) > 9 or abs(dy) > 9 else None,
            zorder=8,
        )

    ax_mc.set_xscale("log")
    ax_mc.set_xlim(0.075, 600_000.0)
    ax_mc.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax_mc.set_ylim(-0.045, 0.340)
    ax_mc.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax_mc.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if has_zero_fp:
        ax_mc.axvline(0.32, color="#AAAAAA", linestyle="--", linewidth=0.8, zorder=2)
        ax_mc.text(0.155, 0.325, "Zero-FP\nzone", ha="center", va="top", fontsize=6.8, color="#555555",
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
    ax_mc.set_xlabel("Mean FP per Cell (log scale; lower is better)")
    ax_mc.set_ylabel("Macro MCC (higher is better)")
    ax_mc.set_title("(c) Macro MCC vs. Mean FP per Cell", loc="left", fontsize=9.3, pad=5)

    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.515, 0.990),
        ncol=8, fontsize=7.8, columnspacing=1.0, handlelength=1.7, handletextpad=0.35, frameon=False,
    )
    fig.text(
        0.515, 0.015,
        "Note: Panels (a–b) sweep emitted-alert offline priority prefixes across 30 runs (T-FLASH emits 0 alerts); circle markers indicate full emitted operating points.",
        ha="center", va="bottom", fontsize=7.6, style="italic", color="#4A5568",
    )
    save_png_pdf(fig, "fig5_pr_tradeoff_v2")


# =============================================================================
# 4. fig6_overhead_v2: CausaLite V2 Throughput & Stage Share + 8-Method Peak VRAM
# =============================================================================

def plot_fig6_overhead_v2() -> None:
    apply_style(box_spines=True)
    df_b = pd.read_csv(BATCH1_TABLES / "speed_v1_bench_runs_v2.csv")
    cl = df_b[df_b["mode"] == "Deploy"].set_index("dataset").loc[list(CANONICAL_DS)]
    t4b = pd.read_csv(OUT_ROOT / "table4b_overhead_v2.csv").set_index("method")

    tp_m = cl["throughput_raw_ev_per_sec"].to_numpy(dtype=float) / 1e6
    agg_tp_m = float(cl["test_raw_events"].sum()) / float(cl["stream_infer_sec"].sum()) / 1e6

    e2e = cl["total_e2e_sec"].to_numpy(dtype=float)
    s_load = (cl["cold_start_sec"] + cl["data_load_sec"]).to_numpy(dtype=float)
    s_hist = cl["hist_scan_sec"].to_numpy(dtype=float)
    s_gpu = (cl["f2_feat_gpu_sec"] + cl["trans_gpu_sec"]).to_numpy(dtype=float)
    s_back = (cl["residual_shrink_sec"] + cl["pot_stream_agg_sec"] + cl["j_act_k8_confirm_sec"]).to_numpy(dtype=float)
    assert np.allclose(s_load + s_hist + s_gpu + s_back, e2e, atol=0.12), "V2 stage sum mismatch!"

    p_load = 100.0 * s_load / e2e
    p_hist = 100.0 * s_hist / e2e
    p_gpu = 100.0 * s_gpu / e2e
    p_back = 100.0 * s_back / e2e

    vram_items = [("CausaLite", float(t4b.loc["11_k8", "Peak_VRAM_MiB"]), C_HERO)]
    for bl in PUBLISHED_BASELINES:
        mk = f"T_{bl}"
        vram_items.append((f"T-{BASELINE_DISP[bl]}", float(t4b.loc[mk, "Peak_VRAM_MiB"]), SYS_COLORS[bl]))
    vram_items.sort(key=lambda t: t[1])

    fig = plt.figure(figsize=(12.6, 5.05), facecolor="white")
    ax_tp = fig.add_axes([0.075, 0.560, 0.435, 0.305])
    ax_sh = fig.add_axes([0.075, 0.165, 0.435, 0.340], sharex=ax_tp)
    ax_vr = fig.add_axes([0.625, 0.165, 0.350, 0.700])

    x = np.arange(len(CANONICAL_DS), dtype=float)
    style_grid(ax_tp, axis="y")
    bars = ax_tp.bar(x, tp_m, width=0.56, color=C_HERO, edgecolor=C_EDGE, lw=0.65, zorder=3)
    ax_tp.axhline(agg_tp_m, color=C_VERMILION, linestyle="--", linewidth=1.25, zorder=4)

    ymax_raw = max(float(tp_m.max()), agg_tp_m)
    ylim_top = 4.6
    yticks = [0.0, 1.0, 2.0, 3.0, 4.0]
    ax_tp.text(
        2.35, agg_tp_m + 0.18, f"Aggregate: {agg_tp_m:.2f}M ev/s",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=6,
    )
    for rect, val in zip(bars, tp_m):
        cx = rect.get_x() + rect.get_width() / 2
        if abs(val - agg_tp_m) < 0.45 and val < agg_tp_m:
            ax_tp.text(cx, val - 0.15, f"{val:.2f}M", ha="center", va="top",
                       fontsize=7.4, fontweight="bold", color="white", zorder=6)
        else:
            ax_tp.text(cx, val + 0.11, f"{val:.2f}M", ha="center", va="bottom",
                       fontsize=7.4, color="#1A1A1A",
                       bbox=dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.90), zorder=6)

    ax_tp.set_ylim(0.0, ylim_top)
    ax_tp.set_yticks(yticks)
    ax_tp.set_ylabel("Throughput\n(M events/s)")
    ax_tp.set_title("(a) CausaLite V2 Streaming Throughput & Stage Share (Seed 0)", loc="left", fontsize=9.4, pad=18)
    plt.setp(ax_tp.get_xticklabels(), visible=False)
    ax_tp.tick_params(axis="x", length=0)

    C_LOAD = "#C5D1DD"
    C_HIST = "#6FA3D6"
    C_GPU = C_AMBER
    C_BACK = C_TEAL
    ax_sh.bar(x, p_load, width=0.56, color=C_LOAD, edgecolor=C_EDGE, lw=0.45, hatch="///", label="Load", zorder=3)
    ax_sh.bar(x, p_hist, width=0.56, bottom=p_load, color=C_HIST, edgecolor=C_EDGE, lw=0.45, label="History Scan", zorder=3)
    ax_sh.bar(x, p_gpu, width=0.56, bottom=p_load + p_hist, color=C_GPU, edgecolor=C_EDGE, lw=0.45, label="GPU Inference", zorder=3)
    ax_sh.bar(x, p_back, width=0.56, bottom=p_load + p_hist + p_gpu, color=C_BACK, edgecolor=C_EDGE, lw=0.45, label="Backend", zorder=3)
    ax_sh.set_ylim(0.0, 106.0)
    ax_sh.set_yticks([0, 25, 50, 75, 100])
    ax_sh.set_ylabel("Runtime Share (%)")
    ax_sh.set_xticks(x)
    ax_sh.set_xticklabels([DS_LABEL[ds] for ds in CANONICAL_DS], rotation=22, ha="right", fontsize=8.3)
    ax_sh.set_xlim(-0.55, len(CANONICAL_DS) - 0.45)
    fig.align_ylabels([ax_tp, ax_sh])

    leg_a = [
        Patch(facecolor=C_LOAD, edgecolor=C_EDGE, lw=0.5, hatch="///", label="Load"),
        Patch(facecolor=C_HIST, edgecolor=C_EDGE, lw=0.5, label="History Scan"),
        Patch(facecolor=C_GPU, edgecolor=C_EDGE, lw=0.5, label="GPU Inference"),
        Patch(facecolor=C_BACK, edgecolor=C_EDGE, lw=0.5, label="Backend"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.295, 0.915),
               ncol=4, fontsize=7.6, columnspacing=0.9, handlelength=1.25, handletextpad=0.32, frameon=False)

    # Panel (b): Peak GPU VRAM (MiB, log scale)
    cl_vram_smi = float(t4b.loc["11_k8", "Peak_VRAM_smi_MiB"])
    y_pos = np.arange(len(vram_items), dtype=float)
    lbls = [t[0] for t in vram_items]
    style_grid(ax_vr, axis="x")
    for yi, (lbl, v, col) in enumerate(vram_items):
        is_cl = lbl == "CausaLite"
        if is_cl and cl_vram_smi > v:
            ax_vr.barh(yi, cl_vram_smi - v, left=v, height=0.60,
                       color=lighten_hex(C_HERO, 0.62), edgecolor=C_HERO,
                       lw=0.85, hatch="///", zorder=2)
        ax_vr.barh(yi, v, height=0.60, color=col, edgecolor="#0B2239" if is_cl else C_EDGE,
                   lw=1.2 if is_cl else 0.65, zorder=3)
        if is_cl and cl_vram_smi > v:
            ax_vr.text(cl_vram_smi * 1.12, yi, f"{v:,.0f} MiB (smi: {cl_vram_smi:,.0f})",
                       ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_HERO, zorder=5)
        else:
            ax_vr.text(v * 1.12, yi, f"{v:,.0f} MiB", ha="left", va="center",
                       fontsize=8.0 if is_cl else 7.6,
                       fontweight="bold" if is_cl else "normal",
                       color=C_HERO if is_cl else "#1A1A1A", zorder=5)

    ax_vr.set_xscale("log")
    ax_vr.set_xlim(100.0, 80_000.0)
    ax_vr.set_xticks([100, 1000, 10000])
    ax_vr.set_xticklabels(["100", "1,000", "10,000"])
    ax_vr.set_yticks(y_pos)
    ax_vr.set_yticklabels(lbls, fontsize=8.4)
    for tl in ax_vr.get_yticklabels():
        if tl.get_text() == "CausaLite":
            tl.set_fontweight("bold")
            tl.set_color(C_HERO)
    ax_vr.invert_yaxis()
    ax_vr.set_xlabel("Peak GPU VRAM (MiB, log scale)")
    ax_vr.set_title("(b) Peak GPU VRAM Across 6 Datasets (V2 Tuned-Only)", loc="left", fontsize=9.4, pad=18)

    fig.text(
        0.79, 0.025,
        "VRAM note: CausaLite solid bar = PyTorch peak allocated (407 MiB), hatched = nvidia-smi peak (904 MiB); baselines = nvidia-smi peak.",
        ha="center", va="bottom", fontsize=7.1, style="italic", color="#4A5568",
    )
    save_png_pdf(fig, "fig6_overhead_v2")


# =============================================================================
# 5. fig7_ablation_v2: V2 Ablations (Base Foundation, Incremental FP, C-Prop-D1 Cluster m)
# =============================================================================

def _parse_mcc_sd(s: str) -> tuple[float, float]:
    a, b = s.split("±")
    return float(a), float(b)


def _parse_prec_pct(s: str) -> float:
    return float(s.split("/")[0].rstrip("%"))


def plot_fig7_ablation_v2() -> None:
    apply_style(box_spines=True)
    t4_be = pd.read_csv(BATCH1_TABLES / "t4_backend_ablation_v2.csv").set_index("方法")
    t5_fe = pd.read_csv(BATCH1_TABLES / "t5a_frontend_overall_v2.csv").set_index("方法")
    ch3 = pd.read_csv(BATCH1_TABLES / "ch3_ablation_v2.csv")
    ca = json.loads((CACHE_DIR / "fig7c_prop_d1_v2.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.2, 5.0), facecolor="white")
    ax_a = fig.add_axes([0.048, 0.215, 0.365, 0.565])
    ax_b = fig.add_axes([0.482, 0.215, 0.255, 0.565])
    ax_c = fig.add_axes([0.808, 0.215, 0.178, 0.565])

    # ---------- Panel (a): Base Foundation Ablation (V2) ----------
    a_specs = [
        ("Base-C", t4_be.loc["C"]),
        ("-Corrob.", t4_be.loc["C - M1b"]),
        ("-Edge", t4_be.loc["C - Edge Gamma"]),
        ("-Node", t4_be.loc["C - Node Gamma"]),
        ("-Direct", t4_be.loc["C - Direct-D1"]),
        ("-Prop.", t4_be.loc["C - Prop-D1"]),
        ("-Anchor", t4_be.loc["C - H-floor"]),
        ("-Fallback", t4_be.loc["C - Tier-2"]),
        ("-W2V", t5_fe.loc["A1"]),
        ("-Hist.", t5_fe.loc["A2"]),
        ("CE Loss", t5_fe.loc["A4"]),
        ("-Debias", t5_fe.loc["A6"]),
    ]
    xs_a = np.arange(len(a_specs), dtype=float)
    m_a, s_a, p_a, l_a = [], [], [], []
    for lbl, r in a_specs:
        mv, sv = _parse_mcc_sd(str(r["MCC±std"]))
        pv = _parse_prec_pct(str(r["Prec/Rec"]))
        l_a.append(lbl); m_a.append(mv); s_a.append(sv); p_a.append(pv)

    cols_a = [C_BASEC if i == 0 else (C_HERO_LIGHT if i < 8 else "#A9CCE3") for i in range(len(a_specs))]
    style_grid(ax_a, axis="y")
    ax_a.axhline(m_a[0], color="#8C96A0", linestyle="--", linewidth=0.75, zorder=1)
    ax_a.axvline(7.5, color="#888888", linestyle=":", linewidth=0.85, zorder=2)
    ax_a.bar(xs_a, m_a, width=0.60, color=cols_a, edgecolor=C_EDGE, lw=0.60, zorder=3)
    ax_a.errorbar(xs_a, m_a, yerr=s_a, fmt="none", ecolor="#1A1A1A", elinewidth=0.85, capsize=2.0, zorder=4)

    ax_a2 = ax_a.twinx()
    ax_a2.plot(xs_a, p_a, color=C_VERMILION, linestyle="none", marker="D",
               markersize=4.8, markerfacecolor="white", markeredgecolor=C_VERMILION, markeredgewidth=1.2, zorder=6)
    ax_a2.set_ylim(0.0, 68.0)
    ax_a2.set_yticks([0, 20, 40, 60])
    ax_a2.spines["right"].set_color(C_VERMILION)
    ax_a2.tick_params(axis="y", colors=C_VERMILION, labelsize=7.8)
    ax_a2.set_ylabel("Pooled Precision (%)", fontsize=8.4, color=C_VERMILION, labelpad=3)

    ax_a.text(3.8, 0.343, "Backend", ha="center", va="top", fontsize=7.6, style="italic", color="#445566")
    ax_a.text(9.5, 0.343, "Frontend", ha="center", va="top", fontsize=7.6, style="italic", color="#445566")
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels(l_a, rotation=32, ha="right", rotation_mode="anchor", fontsize=7.6)
    ax_a.get_xticklabels()[0].set_fontweight("bold")
    ax_a.set_xlim(-0.62, len(a_specs) - 0.38)
    ax_a.set_ylim(0.0, 0.355)
    ax_a.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax_a.set_ylabel("Macro MCC")
    ax_a.set_title("(a) Base Foundation Ablation (V2)", loc="left", fontsize=9.5, pad=26)

    leg_a = [
        Patch(facecolor=C_BASEC, edgecolor=C_EDGE, lw=0.6, label="Base-C"),
        Patch(facecolor=C_HERO_LIGHT, edgecolor=C_EDGE, lw=0.6, label="Ablated MCC"),
        Line2D([0], [0], color="none", marker="D", markersize=4.8,
               markerfacecolor="white", markeredgecolor=C_VERMILION, markeredgewidth=1.2, label="Pooled Precision (%)"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.23, 0.848),
               ncol=3, fontsize=7.6, columnspacing=0.9, handlelength=1.2, handletextpad=0.32, frameon=False)

    # ---------- Panel (b): Incremental FP-Suppression Ablation (V2, Mean FP / Seed!) ----------
    def _ch3_stats(m_key: str) -> tuple[float, float]:
        sub = ch3[ch3["method"] == m_key]
        fp_seed = float(sub["FP"].sum()) / 5.0
        seed_mccs = [float(sub[sub["seed"] == s]["MCC"].mean()) for s in range(5)]
        return fp_seed, sum(seed_mccs) / 5.0

    inc_spec = [
        ("Base-C", *_ch3_stats("C"), C_BASEC),
        ("Unshrunk (16)", *_ch3_stats("00"), "#C95B48"),
        ("+Active (16)", *_ch3_stats("01"), "#4A7BA3"),
        ("+Shrinkage (16)", *_ch3_stats("10_sh"), "#4A7BA3"),
        ("+Both (16)", *_ch3_stats("11_sh"), "#31658F"),
        ("CausaLite (8)", *_ch3_stats("11_k8"), C_HERO),
    ]

    xs_b = np.arange(len(inc_spec), dtype=float)
    fps_b = [t[1] for t in inc_spec]
    mccs_b = [t[2] for t in inc_spec]
    cols_b = [t[3] for t in inc_spec]
    lbls_b = [t[0] for t in inc_spec]

    style_grid(ax_b, axis="y")
    bars_b = ax_b.bar(xs_b, fps_b, width=0.58, color=cols_b, edgecolor=C_EDGE, lw=0.65, zorder=3)
    bars_b[-1].set_edgecolor("#0B2239")
    bars_b[-1].set_linewidth(1.2)
    for rect, fpv in zip(bars_b, fps_b):
        ax_b.text(rect.get_x() + rect.get_width() / 2, fpv - 8.5, f"{fpv:.1f}",
                  ha="center", va="top", fontsize=7.3, fontweight="bold", color="white", zorder=5)

    ax_b.set_ylim(0, 310)
    ax_b.set_yticks([0, 60, 120, 180, 240, 300])
    ax_b.set_ylabel("Mean FP / Seed (6-DS Sum)")
    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(lbls_b, rotation=28, ha="right", rotation_mode="anchor", fontsize=7.6)
    ax_b.get_xticklabels()[-1].set_fontweight("bold")
    ax_b.get_xticklabels()[-1].set_color(C_HERO)
    ax_b.set_title("(b) Incremental FP-Suppression (V2)", loc="left", fontsize=9.5, pad=26)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(xs_b, mccs_b, color=C_VERMILION, linestyle="none", marker="D", markersize=5.4,
               markerfacecolor="white", markeredgecolor=C_VERMILION, markeredgewidth=1.35, zorder=6)
    mcc_dy = [7, 7, 7, 7, 7, 7]
    for xi, mv, dy in zip(xs_b, mccs_b, mcc_dy):
        ax_b2.annotate(
            f"{mv:.4f}", (xi, mv), xytext=(0, dy), textcoords="offset points",
            ha="center", va="bottom" if dy > 0 else "top", fontsize=6.9,
            fontweight="bold" if xi == len(inc_spec) - 1 else "normal", color=C_VERMILION,
            bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="none", alpha=0.88), zorder=7,
        )
    ax_b2.set_ylim(0.240, 0.315)
    ax_b2.set_yticks([0.24, 0.26, 0.28, 0.30])
    ax_b2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_b2.spines["right"].set_color(C_VERMILION)
    ax_b2.tick_params(axis="y", colors=C_VERMILION, labelsize=7.8)
    ax_b2.set_ylabel("Macro MCC", fontsize=8.4, color=C_VERMILION, labelpad=3)

    leg_b = [
        Patch(facecolor="#4A7BA3", edgecolor=C_EDGE, lw=0.6, label="Mean FP / Seed"),
        Line2D([0], [0], color="none", linestyle="none", marker="D", markersize=5.0,
               markerfacecolor="white", markeredgecolor=C_VERMILION, markeredgewidth=1.3, label="Macro MCC"),
    ]
    fig.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.61, 0.848),
               ncol=2, fontsize=7.6, columnspacing=1.0, handlelength=1.4, handletextpad=0.35, frameon=False)

    # ---------- Panel (c): Co-Source Cluster Size Distribution (C - Prop-D1, V2, Mean Added FP / Seed) ----------
    bins = ca["bins"]
    xc = np.arange(len(bins), dtype=float)
    style_grid(ax_c, axis="y")
    seed_styles = [
        ("#7F7F7F", ""),
        (C_HERO, ""),
        ("#2A8C82", "///"),
        ("#D4882A", "..."),
        ("#C44536", "\\\\\\"),
    ]
    bottom = np.zeros(len(bins), dtype=float)
    for s_rec, (scol, shatch) in zip(ca["per_seed_all"], seed_styles):
        # Single-seed mean contribution (count / 5.0) so stacked total equals Mean Added FP / Seed!
        vals = np.array([s_rec["counts"][b] / 5.0 for b in bins], dtype=float)
        ax_c.bar(xc, vals, bottom=bottom, width=0.58, color=scol, edgecolor=C_EDGE,
                 lw=0.50, hatch=shatch, label=s_rec["seed_label"], zorder=3)
        bottom += vals

    gt50_share = float(ca["gt50_share_pct"])
    ymax_c = max(float(bottom.max()) * 1.24, 100.0)
    for xi, tot in zip(xc, bottom):
        if xi == 4:
            lbl = f"{tot:.1f}\n({gt50_share:.1f}%)"
        elif tot == 0.0:
            lbl = "0"
        else:
            lbl = f"{tot:.1f}"
        ax_c.text(xi, tot + ymax_c * 0.025, lbl, ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold" if xi == 4 else "normal",
                  color=C_HERO if xi == 4 else "#1A1A1A", zorder=5)

    ax_c.set_title("(c) C - Prop-D1 Cluster Size (V2)", loc="left", fontsize=9.5, pad=26)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(bins, fontsize=8.0)
    ax_c.set_xlabel("Cluster Size m")
    ax_c.set_ylabel("Mean Added FPs / Seed")
    ax_c.set_ylim(0, ymax_c)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), ncol=1,
                fontsize=7.1, handlelength=1.15, handletextpad=0.35, labelspacing=0.22, frameon=False)

    save_png_pdf(fig, "fig7_ablation_v2")


# =============================================================================
# 6. fig8a_oracle_and_budget_v2: Left = Val vs Oracle MCC; Right = FP<=B Paired Per-Seed TP
# =============================================================================

def audit_figures() -> None:
    stems = (
        "fig3_macro_v2",
        "fig4_heatmap_v2",
        "fig5_pr_tradeoff_v2",
        "fig6_overhead_v2",
        "fig7_ablation_v2",
        "fig8a_oracle_and_budget_v2",
    )
    banned = ("Default", "Untuned", "U-VELOX", "U-MAGIC", "11_k8", "MSTC")
    print("\n[FIGURE AUDIT]", flush=True)
    for st in stems:
        png_p = FIGS_DIR / f"{st}.png"
        pdf_p = FIGS_DIR / f"{st}.pdf"
        assert png_p.exists() and pdf_p.exists(), f"Missing {st}"
        w, h, dpi = read_png_info(png_p)
        assert abs(dpi - 300.0) < 2.0, f"{st}.png DPI != 300: {dpi}"
        img_out = subprocess.check_output(["pdfimages", "-list", str(pdf_p)], text=True)
        img_rows = [ln for ln in img_out.splitlines()[2:] if ln.strip()]
        assert len(img_rows) == 0, f"Raster images found in {st}.pdf: {img_rows}"
        pdf_txt = subprocess.check_output(["pdftotext", str(pdf_p), "-"], text=True)
        for bad in banned:
            assert bad not in pdf_txt, f"Banned token {bad!r} found in {st}.pdf!"
        print(f"  PASS {st:28s} | PNG {w}x{h} @ {dpi:.0f}dpi | PDF 0 raster | 0 banned tokens", flush=True)


def main() -> None:
    plot_fig3_macro_v2()
    plot_fig4_heatmap_v2()
    plot_fig5_pr_tradeoff_v2()
    plot_fig6_overhead_v2()
    plot_fig7_ablation_v2()
    from final_check.render_fig8a_final_check import render_fig8a_fc
    render_fig8a_fc()
    audit_figures()
    print("[ALL 6 V2 FIGURES DONE & AUDITED]", flush=True)


if __name__ == "__main__":
    main()
