#!/usr/bin/env python3
"""Publication-Grade Purified Vector Figures (r4) for CausaLite Paper 1.

Reads strictly from frozen `$P1/tables/` and `$DP1/review/out/` CSVs (ZERO recomputation).
Writes strictly to `$P1/publication_r5/figs/`.

Hard Guarantees:
  - Font: `Liberation Sans`, `mathtext.fontset = 'dejavusans'`.
  - Four simultaneous formats per figure:
      1) `.pdf` (`pdf.fonttype = 42`, ZERO embedded raster images)
      2) `.svg` (`svg.fonttype = 'none'`, editable text)
      3) `_path.svg` (`svg.fonttype = 'path'`, glyph-proof paths)
      4) `.png` (300 DPI, white background, `bbox_inches='tight'`)
  - Display-layer purification: data keys (`11_k8`) unchanged internally, ALL reader-facing
    labels rendered as `CausaLite`; ZERO `11_k8` and ZERO `MSTC` anywhere in outputs.
  - Both `datasets` heatmaps & colorbars constructed with 100% pure vector rectangles/polygons
    (ZERO raster `AxesImage` / rasterized colorbar strips in PDF).
"""
from __future__ import annotations

import csv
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
import matplotlib.cm as cm
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

REPO = (Path(__file__).resolve().parents[5])
P1_DIR = REPO / "experiments/paper2_recon/causalite_p1_final"
TABLES_DIR = P1_DIR / "tables"
DP1_REVIEW_OUT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[5] / "paper/P1/results"))) / "causalite_p1_final/review/out")
OUT_DIR = P1_DIR / "publication_r5"
FIGS_DIR = OUT_DIR / "figs"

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
EXT_BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
UNTUNED_METHODS_7 = tuple(f"U_{m}" for m in EXT_BASELINES_7)
TUNED_METHODS_7 = tuple(f"T_{m}" for m in EXT_BASELINES_7)
PAPER_METHODS_16 = ("11_k8", "Base-C") + UNTUNED_METHODS_7 + TUNED_METHODS_7

# Purified reader-facing display names (ZERO `11_k8`, ZERO `MSTC`)
DISPLAY_CLEAN = {
    "11_k8": "CausaLite",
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
}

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


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _color_of(m: str) -> str:
    if m in PALETTE:
        return PALETTE[m]
    return PALETTE.get(m.split("_", 1)[1], "#555555")


def _marker_of(m: str) -> str:
    if m in MARKERS:
        return MARKERS[m]
    return MARKERS.get(m.split("_", 1)[1], "o")


def configure_fonts() -> dict[str, str]:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    chosen = "Liberation Sans"
    matched_path = fm.findfont(fm.FontProperties(family=chosen))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.8,
        "legend.framealpha": 0.94,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    info = {
        "chosen_family": chosen,
        "mathtext_fontset": "dejavusans",
        "matched_font_path": matched_path,
    }
    (FIGS_DIR / "font_manifest.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[R4-FONT] {chosen} -> {matched_path}", flush=True)
    return info


def save_all_4(fig: plt.Figure, stem: str) -> None:
    out_base = FIGS_DIR / stem
    plt.rcParams["pdf.fonttype"] = 42
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(FIGS_DIR / f"{stem}_path.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[R4-PLOT] Exported {stem}.{{pdf,svg,_path.svg,png}}", flush=True)


# =============================================================================
# Pure-Vector Heatmap & Pure-Vector Colorbar Helper (ZERO raster images in PDF!)
# =============================================================================

def draw_vector_heatmap_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    mat: np.ndarray,
    cmap_name: str,
    norm: Normalize,
    cell_texts: list[list[str]],
    text_colors: list[list[str]],
    title: str,
    *,
    cbar_ticks: list[float] | None = None,
    cbar_ticklabels: list[str] | None = None,
    cbar_label: str = "",
) -> None:
    n_m, n_d = mat.shape
    cmap = matplotlib.colormaps[cmap_name]

    # Draw every cell as an explicit pure-vector Rectangle (rasterized=False)
    for i in range(n_m):
        for j in range(n_d):
            rgba = cmap(norm(float(mat[i, j])))
            rect = Rectangle(
                (j - 0.5, i - 0.5),
                1.0,
                1.0,
                facecolor=rgba,
                edgecolor=rgba,
                linewidth=0.15,
                antialiased=False,
                rasterized=False,
                zorder=1,
            )
            ax.add_patch(rect)
            ax.text(
                j,
                i,
                cell_texts[i][j],
                ha="center",
                va="center",
                fontsize=7.25,
                color=text_colors[i][j],
                fontweight="bold" if i == 0 else "normal",
                zorder=3,
            )

    ax.set_xlim(-0.5, n_d - 0.5)
    ax.set_ylim(n_m - 0.5, -0.5)  # row 0 at top, matching original imshow layout
    ax.set_title(title, loc="left")

    # Build a 100% pure-vector colorbar using explicit thin Rectangle strips!
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.2%", pad=0.07)
    n_steps = 256
    # Map uniformly in normalized [0, 1] display coordinates so TwoSlopeNorm matches
    # matplotlib's native colorbar visual spacing identically!
    edges_norm = np.linspace(0.0, 1.0, n_steps + 1)
    for k in range(n_steps):
        y0 = float(edges_norm[k])
        y1 = float(edges_norm[k + 1])
        ymid = 0.5 * (y0 + y1)
        rgba = cmap(ymid)
        cax.add_patch(
            Rectangle(
                (0.0, y0),
                1.0,
                (y1 - y0) * 1.01,  # tiny overlap avoids hairlines in PDF viewers
                facecolor=rgba,
                edgecolor="none",
                linewidth=0.0,
                antialiased=False,
                rasterized=False,
            )
        )
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, 1.0)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    if cbar_ticks is not None:
        tick_pos = [float(norm(t)) for t in cbar_ticks]
        cax.set_yticks(tick_pos)
        if cbar_ticklabels is not None:
            cax.set_yticklabels(cbar_ticklabels, fontsize=8.0)
        else:
            cax.set_yticklabels([f"{t:g}" for t in cbar_ticks], fontsize=8.0)
    if cbar_label:
        cax.set_ylabel(cbar_label, fontsize=8.4)
    for sp in cax.spines.values():
        sp.set_linewidth(0.7)
        sp.set_edgecolor("#333333")


# =============================================================================
# 1 & 2: Review Cost Step Curves + Operating-Point Pareto (`untuned` & `tuned`)
# =============================================================================

def plot_fig1_review_cost(group_tag: str, ext_methods: tuple[str, ...]) -> None:
    curves = read_csv(DP1_REVIEW_OUT / "curves.csv")
    inv = read_csv(DP1_REVIEW_OUT / "inverse.csv")
    pooled = {r["method"]: r for r in read_csv(TABLES_DIR / "p1_pooled_table.csv")}

    methods = ("11_k8", "Base-C") + ext_methods
    assert all(not m.startswith("MSTC") for m in methods)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True
    )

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
        if xs[-1] < 100000:
            xs = np.append(xs, 100000.0)
            ys = np.append(ys, ys[-1])
        lw = 2.6 if m == "11_k8" else (2.0 if m == "Base-C" else 1.4)
        ls = "-" if m in ("11_k8", "Base-C") else ("--" if m.endswith(("MAGIC", "NODLINK", "FLASH")) else "-.")
        z = 5 if m == "11_k8" else (4 if m == "Base-C" else 2)
        ax_l.step(
            xs, ys, where="post", color=_color_of(m), linewidth=lw, linestyle=ls,
            label=DISPLAY_CLEAN[m], zorder=z,
        )

        # Annotate exact K80 / K90 inverse points for CausaLite and reachable baselines
        for goal, glbl, dx_a, dy_a in ((48, "K80", -82, 12), (54, "K90", 14, 10)):
            ri = next(
                (r for r in inv if r["method"] == m and r["track"] == "queue_offline"
                 and r["mode"] == "expected" and int(r["goal"]) == goal),
                None,
            )
            if ri and ri["K"] not in ("", "NA"):
                kv = int(ri["K"])
                yv = goal / 60.0 * 100.0
                ax_l.scatter(
                    [kv], [yv], s=42 if m == "11_k8" else 24,
                    color=_color_of(m), edgecolors="#111111", linewidths=0.6, zorder=6,
                )
                if m == "11_k8":
                    ax_l.annotate(
                        f"CausaLite {glbl}={kv}",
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
    ax_l.legend(
        loc="lower right", ncol=3, fontsize=7.1, labelspacing=0.28,
        borderpad=0.35, handlelength=1.6, columnspacing=0.9, frameon=True,
    )

    zero_alert_lbls = []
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
    for m in methods:
        pr = pooled[m]
        ma = float(pr["Mean_Alerts_per_cell"])
        sc_pct = int(pr["Hits_60"]) / 60.0 * 100.0
        tph = float(pr["TP_per_Hit"]) if pr["TP_per_Hit"] not in ("", "NA") else 0.0
        x_val = max(0.3, ma) if ma > 0 else 0.15
        if ma == 0:
            zero_alert_lbls.append(DISPLAY_CLEAN[m])
        sz = max(55.0, min(520.0, 55.0 + tph * 26.0))
        ax_r.scatter(
            [x_val], [sc_pct], s=sz, c=_color_of(m), marker=_marker_of(m),
            edgecolors="#111111", linewidths=0.9 if m == "11_k8" else 0.7,
            alpha=0.88, zorder=5 if m == "11_k8" else 3,
        )
        dx, dy, ha = _OFFSETS.get(m, (10, 8, "left"))
        lbl = f"{DISPLAY_CLEAN[m]}\n({ma:,.1f} al, {int(pr['Hits_60'])}/60)"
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
        ax_r.text(
            0.98, 0.03, f"Zero-alert: {', '.join(zero_alert_lbls)}",
            transform=ax_r.transAxes, ha="right", va="bottom", fontsize=7.2, color="#555555",
        )
    ax_r.set_xlabel("Mean Alerts per Cell TP+FP (log scale; lower is better)")
    ax_r.set_ylabel("Calibrated Scenario Coverage (%)")
    ax_r.set_title("(b) Operating-Point Pareto (Bubble Area scaled by TP/Hit)", loc="left")
    ax_r.grid(True, which="major", linestyle="--", alpha=0.35)

    save_all_4(fig, f"fig_p1_review_cost_{group_tag}")


# =============================================================================
# 3 & 4: Per-Dataset 3-Panel Pure-Vector Heatmaps (`untuned` & `tuned`)
# =============================================================================

def plot_fig2_heatmaps() -> None:
    pds = read_csv(TABLES_DIR / "p1_per_dataset.csv")
    by_md = {(r["method"], r["dataset"]): r for r in pds}

    # Exact SHARED color bounds across all 16 Paper 1 methods (identical to original)
    all_mcc = [float(by_md[(m, ds)]["MCC_mean"]) for m in PAPER_METHODS_16 for ds in ALL_DATASETS]
    all_f1 = [float(by_md[(m, ds)]["F1_mean"]) * 100.0 for m in PAPER_METHODS_16 for ds in ALL_DATASETS]
    all_log_al = [math.log10(1.0 + float(by_md[(m, ds)]["Mean_Alerts"])) for m in PAPER_METHODS_16 for ds in ALL_DATASETS]

    mcc_min = min(-0.02, min(all_mcc))
    mcc_max = max(0.75, max(all_mcc))
    f1_max = max(75.0, max(all_f1))
    al_max = max(5.5, max(all_log_al))

    norm_mcc = TwoSlopeNorm(vmin=mcc_min, vcenter=0.0, vmax=mcc_max)
    norm_f1 = Normalize(vmin=0.0, vmax=f1_max)
    norm_al = Normalize(vmin=0.0, vmax=al_max)

    pos_ticks = [t for t in (0.0, 0.2, 0.4, 0.6, 0.75) if t <= mcc_max + 1e-6]
    mcc_ticks = [mcc_min] + pos_ticks
    mcc_tick_lbls = [f"{mcc_min:.2f}"] + [f"{t:.1f}" if t != 0.75 else "0.75" for t in pos_ticks]
    f1_ticks = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0]
    al_ticks = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    for group_tag, ext_methods in (("untuned", UNTUNED_METHODS_7), ("tuned", TUNED_METHODS_7)):
        methods = ("11_k8", "Base-C") + ext_methods
        n_m = len(methods)
        n_d = len(ALL_DATASETS)

        mat_mcc = np.zeros((n_m, n_d), dtype=np.float64)
        mat_f1 = np.zeros((n_m, n_d), dtype=np.float64)
        mat_al = np.zeros((n_m, n_d), dtype=np.float64)
        raw_al = np.zeros((n_m, n_d), dtype=np.float64)

        txt_mcc: list[list[str]] = []
        col_mcc: list[list[str]] = []
        txt_f1: list[list[str]] = []
        col_f1: list[list[str]] = []
        txt_al: list[list[str]] = []
        col_al: list[list[str]] = []

        for i, m in enumerate(methods):
            rm_t, rm_c, rf_t, rf_c, ra_t, ra_c = [], [], [], [], [], []
            for j, ds in enumerate(ALL_DATASETS):
                r = by_md[(m, ds)]
                vm = float(r["MCC_mean"])
                vf = float(r["F1_mean"]) * 100.0
                rv = float(r["Mean_Alerts"])
                va = math.log10(1.0 + rv)

                mat_mcc[i, j] = vm
                mat_f1[i, j] = vf
                raw_al[i, j] = rv
                mat_al[i, j] = va

                rm_t.append("0.000" if abs(vm) < 5e-4 else (f"{vm:+.3f}" if vm < 0 else f"{vm:.3f}"))
                rm_c.append("white" if vm > 0.45 * mcc_max else "#111111")

                rf_t.append(f"{vf:.1f}")
                rf_c.append("white" if vf > 0.55 * f1_max else "#111111")

                ra_t.append("0" if rv == 0 else (f"{rv:.1f}" if rv < 100 else (f"{rv:,.0f}" if rv < 10000 else f"{rv/1000:.0f}k")))
                ra_c.append("white" if va > 0.62 * al_max else "#111111")
            txt_mcc.append(rm_t); col_mcc.append(rm_c)
            txt_f1.append(rf_t); col_f1.append(rf_c)
            txt_al.append(ra_t); col_al.append(ra_c)

        fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), sharey=True)
        fig.subplots_adjust(left=0.10, right=0.96, top=0.86, bottom=0.16, wspace=0.22)
        ds_lbls = [DS_SHORT[ds] for ds in ALL_DATASETS]
        m_lbls = [DISPLAY_CLEAN[m] for m in methods]

        draw_vector_heatmap_panel(
            fig, axes[0], mat_mcc, "RdYlBu", norm_mcc, txt_mcc, col_mcc, "(a) MCC",
            cbar_ticks=mcc_ticks, cbar_ticklabels=mcc_tick_lbls,
        )
        draw_vector_heatmap_panel(
            fig, axes[1], mat_f1, "YlGnBu", norm_f1, txt_f1, col_f1, "(b) F1 (%)",
            cbar_ticks=f1_ticks, cbar_ticklabels=[f"{int(t)}" for t in f1_ticks],
        )
        draw_vector_heatmap_panel(
            fig, axes[2], mat_al, "YlOrRd", norm_al, txt_al, col_al, "(c) Mean Alerts / Cell",
            cbar_ticks=al_ticks, cbar_ticklabels=[f"{int(t)}" for t in al_ticks],
            cbar_label="log10(1 + alerts)",
        )

        for ax in axes:
            ax.set_xticks(np.arange(n_d))
            ax.set_xticklabels(ds_lbls, rotation=22, ha="right")
        axes[0].set_yticks(np.arange(n_m))
        axes[0].set_yticklabels(m_lbls)
        # Bold CausaLite y-tick label
        axes[0].get_yticklabels()[0].set_fontweight("bold")

        fig.suptitle(
            f"Per-Dataset 5-Seed Mean Comparison ({group_tag.title()} External Baselines, Shared Color Scales)",
            fontweight="bold", fontsize=11.0, y=0.96,
        )
        fig.text(
            0.52, 0.02,
            "a,b: linear scale (higher is better; negative MCC preserved); c: log10(1+alerts) (lower is better).",
            ha="center", va="bottom", fontsize=8.3, color="#333333", style="italic",
        )
        save_all_4(fig, f"fig_p1_datasets_{group_tag}")


# =============================================================================
# 5: `CausaLite − Base-C` Per-Dataset 5-Seed TP/FP & MCC Delta Bar Chart
# =============================================================================

def plot_fig3a_basec_delta() -> None:
    pds = read_csv(TABLES_DIR / "p1_per_dataset.csv")
    by_md = {(r["method"], r["dataset"]): r for r in pds}

    dtp = [int(by_md[("11_k8", ds)]["TP_sum"]) - int(by_md[("Base-C", ds)]["TP_sum"]) for ds in ALL_DATASETS]
    dfp = [int(by_md[("11_k8", ds)]["FP_sum"]) - int(by_md[("Base-C", ds)]["FP_sum"]) for ds in ALL_DATASETS]
    dmcc = [float(by_md[("11_k8", ds)]["MCC_mean"]) - float(by_md[("Base-C", ds)]["MCC_mean"]) for ds in ALL_DATASETS]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]}, constrained_layout=True
    )
    x = np.arange(len(ALL_DATASETS))
    w = 0.36
    b1 = ax1.bar(x - w / 2, dtp, width=w, color="#0072B2", edgecolor="#222222", linewidth=0.6, label="5-Seed ΔTP (higher is better)")
    b2 = ax1.bar(x + w / 2, dfp, width=w, color="#D55E00", edgecolor="#222222", linewidth=0.6, label="5-Seed ΔFP (lower is better)")
    for bars in (b1, b2):
        for rect in bars:
            v = int(round(rect.get_height()))
            y = v + (2.5 if v >= 0 else -2.5)
            ax1.text(
                rect.get_x() + rect.get_width() / 2, y, f"{v:+d}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0,
            )
    ax1.axhline(0.0, color="#222222", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([DS_SHORT[ds] for ds in ALL_DATASETS])
    ax1.set_ylabel("5-Seed Cumulative Entity Count Delta")
    ax1.set_title("(a) CausaLite − Base-C: 5-Seed Cum ΔTP and ΔFP", loc="left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True)
    ymin, ymax = ax1.get_ylim()
    ax1.set_ylim(min(ymin - 10, -15), ymax + 20)

    cols = ["#009E73" if v >= 0 else "#CC3311" for v in dmcc]
    b3 = ax2.bar(x, dmcc, width=0.52, color=cols, edgecolor="#222222", linewidth=0.6)
    for rect, v in zip(b3, dmcc):
        y = v + (0.004 if v >= 0 else -0.004)
        ax2.text(
            rect.get_x() + rect.get_width() / 2, y, f"{v:+.4f}",
            ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8,
        )
    ax2.axhline(0.0, color="#222222", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([DS_SHORT[ds] for ds in ALL_DATASETS])
    ax2.set_ylabel("Per-Dataset 5-Seed Mean ΔMCC")
    ax2.set_title("(b) CausaLite − Base-C: Per-Dataset ΔMCC", loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(min(y2_lo - 0.015, -0.03), max(y2_hi + 0.025, 0.12))

    save_all_4(fig, "fig_p1_basec_delta")


# =============================================================================
# 6: Full-Node Continuous Ranking Supplementary Curves (`full_combo`)
# =============================================================================

def plot_fig3b_full_ranking() -> None:
    curves = read_csv(DP1_REVIEW_OUT / "curves.csv")
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True, constrained_layout=True)

    panels = [
        (ax_l, "full_combo", ("11_k8", "Base-C") + UNTUNED_METHODS_7, "(a) Full-Node Combo (Alerts Promoted + Background): Untuned"),
        (ax_r, "full_combo", ("11_k8", "Base-C") + TUNED_METHODS_7, "(b) Full-Node Combo (Alerts Promoted + Background): Tuned"),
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
            ax.step(
                xs, ys, where="post", color=_color_of(m), linewidth=lw, linestyle=ls,
                label=DISPLAY_CLEAN[m], zorder=5 if m == "11_k8" else 2,
            )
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
    configure_fonts()
    plot_fig1_review_cost("untuned", UNTUNED_METHODS_7)
    plot_fig1_review_cost("tuned", TUNED_METHODS_7)
    plot_fig2_heatmaps()
    plot_fig3a_basec_delta()
    plot_fig3b_full_ranking()
    print("[R4-CLEAN-FIGS DONE] Exported 6 purified figure sets to", FIGS_DIR, flush=True)


if __name__ == "__main__":
    main()
