#!/usr/bin/env python3
"""Publication-Grade Review-Cost Figures (`fig_p1_review_cost_{tuned,untuned}`, r5) for CausaLite Paper 1.

Reads strictly from frozen `$P1/tables/` and `$DP1/review/out/` CSVs (ZERO recomputation).
Writes strictly to `$P1/publication_r5/figs/`.

Precision R5 Enhancements (Section 2.2):
  1. Left panel log x-axis unified to `[1, 3e5]` (ticks `10^0 .. 10^5` with right margin covering
     `124,934` and `199,779`) so `U-NODLINK` K90=124,934 sits cleanly inside canvas without clipping;
     uses conservative worst-case tie handling (`guaranteed`, matching Table 4 Panel B) and explicitly
     states conservative tie protocol & per-dataset, per-run review cap K.
  2. Right panel (Operating-Point Pareto) unifies ALL non-zero-alert methods to circle markers
     (eliminating shape-induced area illusion), highlights `CausaLite` as a deep-navy solid circle
     with bold white edge + subtle navy outer ring, scales bubble area strictly linearly with `TP/Hit`
     (`s = 16.0 * TP/Hit`, zero additive bias), adds a clean 3-level circle-area legend (`TP/Hit = 5, 15, 30`),
     and places zero-alert `T-FLASH` separately in the left `Zero-alert` zone as a hollow square (`TP/Hit N/A`).
  3. Exports all 4 formats (`.pdf` [`pdf.fonttype=42`, 0 raster], `.svg`, `_path.svg`, 300-DPI `.png`)
     with `Liberation Sans`, `mathtext.fontset='dejavusans'`, ZERO `11_k8`, ZERO `MSTC`.
"""
from __future__ import annotations

import csv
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
from matplotlib.lines import Line2D
import numpy as np

REPO = (Path(__file__).resolve().parents[5])
P1_DIR = REPO / "experiments/paper2_recon/causalite_p1_final"
TABLES_DIR = P1_DIR / "tables"
DP1_REVIEW_OUT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[5] / "paper/P1/results"))) / "causalite_p1_final/review/out")
OUT_DIR = P1_DIR / "publication_r5"
FIGS_DIR = OUT_DIR / "figs"

EXT_BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
UNTUNED_METHODS_7 = tuple(f"U_{m}" for m in EXT_BASELINES_7)
TUNED_METHODS_7 = tuple(f"T_{m}" for m in EXT_BASELINES_7)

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
    "11_k8": "#0B3B70",      # Deep academic navy
    "Base-C": "#333333",
    "THREATRACE": "#E69F00",
    "NODLINK": "#2C95C9",
    "MAGIC": "#009E73",
    "FLASH": "#CC79A7",
    "KAIROS": "#D55E00",
    "ORTHRUS": "#882255",
    "VELOX": "#8E8E28",
}

# Strict linear bubble-area scale: area (pt^2) = AREA_PER_TPH * (TP/Hit)
AREA_PER_TPH = 12.0


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _color_of(m: str) -> str:
    if m in PALETTE:
        return PALETTE[m]
    return PALETTE.get(m.split("_", 1)[1], "#555555")


def configure_fonts() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    chosen = "Liberation Sans"
    matched_path = fm.findfont(fm.FontProperties(family=chosen))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.2,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.6,
        "legend.framealpha": 0.95,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    print(f"[R5-FONT] {chosen} -> {matched_path}", flush=True)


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
    print(f"[R5-PLOT] Exported {stem}.{{pdf,svg,_path.svg,png}}", flush=True)


def plot_review_cost(group_tag: str, ext_methods: tuple[str, ...]) -> None:
    curves = read_csv(DP1_REVIEW_OUT / "curves.csv")
    inv = read_csv(DP1_REVIEW_OUT / "inverse.csv")
    pooled = {r["method"]: r for r in read_csv(TABLES_DIR / "p1_pooled_table.csv")}

    methods = ("11_k8", "Base-C") + ext_methods

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(14.0, 5.25), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True
    )

    # =========================================================================
    # LEFT PANEL: Queue-Offline Review Cost (Conservative `guaranteed` tie handling)
    # =========================================================================
    X_MAX_L = 300_000.0
    for m in methods:
        pts = [
            (int(r["K"]), float(r["SC"]) * 100.0)
            for r in curves
            if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "guaranteed" and int(r["K"]) >= 1
        ]
        # Also inject exact inverse K points so step jumps at K80/K90 (e.g., U-NODLINK 124,934) appear precisely!
        inv_pts = []
        for r in inv:
            if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "guaranteed" and r["K"] not in ("", "NA"):
                inv_pts.append((int(r["K"]), float(r["achieved"]) * 100.0))
        by_k = {k: y for k, y in pts}
        for k, y in inv_pts:
            if k not in by_k or y > by_k[k]:
                by_k[k] = y
        pts_all = sorted(by_k.items(), key=lambda x: x[0])
        if not pts_all:
            continue
        xs = np.array([p[0] for p in pts_all], dtype=np.float64)
        ys = np.array([p[1] for p in pts_all], dtype=np.float64)
        if xs[-1] < X_MAX_L:
            xs = np.append(xs, X_MAX_L)
            ys = np.append(ys, ys[-1])

        lw = 2.65 if m == "11_k8" else (2.0 if m == "Base-C" else 1.4)
        ls = "-" if m in ("11_k8", "Base-C") else ("--" if m.endswith(("MAGIC", "NODLINK", "FLASH")) else "-.")
        z = 5 if m == "11_k8" else (4 if m == "Base-C" else 2)
        ax_l.step(
            xs, ys, where="post", color=_color_of(m), linewidth=lw, linestyle=ls,
            label=DISPLAY_CLEAN[m], zorder=z,
        )

        # Annotate K80 & K90 markers cleanly inside [1, 3e5]
        for goal, glbl, dx_a, dy_a in ((48, "K80", -82, 12), (54, "K90", 14, 10)):
            ri = next(
                (r for r in inv if r["method"] == m and r["track"] == "queue_offline"
                 and r["mode"] == "guaranteed" and int(r["goal"]) == goal),
                None,
            )
            if ri and ri["K"] not in ("", "NA"):
                kv = int(ri["K"])
                yv = goal / 60.0 * 100.0
                ax_l.scatter(
                    [kv], [yv], s=44 if m == "11_k8" else 28,
                    color=_color_of(m), edgecolors="#111111", linewidths=0.65, zorder=6,
                )
                if m == "11_k8":
                    ax_l.annotate(
                        f"CausaLite {glbl}={kv}",
                        xy=(kv, yv), xytext=(dx_a, dy_a), textcoords="offset points",
                        fontsize=7.6, fontweight="bold", color=_color_of(m),
                        arrowprops=dict(arrowstyle="-", color=_color_of(m), lw=0.75),
                    )
                elif m == "U_NODLINK" and goal == 54:
                    ax_l.annotate(
                        f"U-NODLINK K90={kv:,}",
                        xy=(kv, yv), xytext=(-108, -22), textcoords="offset points",
                        fontsize=7.25, fontweight="bold", color=_color_of(m),
                        arrowprops=dict(arrowstyle="-", color=_color_of(m), lw=0.7),
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.8),
                    )

    ax_l.axhline(80.0, color="#666666", linestyle=":", linewidth=0.95)
    ax_l.axhline(90.0, color="#444444", linestyle=":", linewidth=0.95)
    ax_l.text(1.25, 81.3, "80% (48/60)", fontsize=7.4, color="#555555")
    ax_l.text(1.25, 91.3, "90% (54/60)", fontsize=7.4, color="#333333")
    ax_l.set_xscale("log")
    ax_l.set_xlim(1.0, X_MAX_L)
    ax_l.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax_l.set_ylim(-5, 105)
    ax_l.set_xlabel("Review Cap K per Dataset per Run (log scale; conservative tie handling)")
    ax_l.set_ylabel("Scenario Coverage across 60 Opportunities (%)")
    ax_l.set_title(
        f"(a) Queue-Offline Review Cost — {group_tag.title()} Baselines (Conservative Ties)",
        loc="left",
    )
    ax_l.grid(True, which="major", linestyle="--", alpha=0.35)
    ax_l.legend(
        loc="lower right", ncol=3, fontsize=7.05, labelspacing=0.28,
        borderpad=0.35, handlelength=1.6, columnspacing=0.85, frameon=True,
    )

    # =========================================================================
    # RIGHT PANEL: Operating-Point Pareto (Unified Circle Markers, Area ~ TP/Hit)
    # =========================================================================
    _OFFSETS = {
        "11_k8": (14, 9, "left"),
        "Base-C": (14, -18, "left"),
        "U_MAGIC": (-16, -2, "right"),
        "U_NODLINK": (-15, -21, "right"),
        "U_FLASH": (-11, -25, "right"),
        "U_THREATRACE": (-12, 16, "right"),
        "U_KAIROS": (12, -14, "left"),
        "U_ORTHRUS": (-11, 11, "right"),
        "U_VELOX": (-11, -17, "right"),
        "T_MAGIC": (-16, -2, "right"),
        "T_NODLINK": (-15, -14, "right"),
        "T_VELOX": (12, 6, "left"),
        "T_KAIROS": (12, 13, "left"),
        "T_THREATRACE": (12, -16, "left"),
        "T_ORTHRUS": (-11, 12, "right"),
        "T_FLASH": (14, 16, "left"),
    }

    has_zero_alert = False
    for m in methods:
        pr = pooled[m]
        ma = float(pr["Mean_Alerts_per_cell"])
        sc_pct = int(pr["Hits_60"]) / 60.0 * 100.0
        tph_raw = pr["TP_per_Hit"]
        is_zero = (ma == 0.0) or (tph_raw in ("", "NA"))
        x_val = max(0.3, ma) if not is_zero else 0.15

        if is_zero:
            has_zero_alert = True
            # Hollow square for zero-alert operating point (TP/Hit undefined)
            ax_r.scatter(
                [x_val], [sc_pct], s=60.0, facecolors="none", edgecolors=_color_of(m),
                marker="s", linewidths=1.7, zorder=4,
            )
        else:
            tph = float(tph_raw)
            sz = AREA_PER_TPH * tph
            if m == "11_k8":
                # Subtle deep-navy outer halo + deep-navy solid circle with bold white edge
                ax_r.scatter(
                    [x_val], [sc_pct], s=sz * 1.48, facecolors="none",
                    edgecolors="#082447", marker="o", linewidths=1.15, zorder=5,
                )
                ax_r.scatter(
                    [x_val], [sc_pct], s=sz, c=_color_of(m), marker="o",
                    edgecolors="white", linewidths=1.9, alpha=1.0, zorder=6,
                )
            else:
                ax_r.scatter(
                    [x_val], [sc_pct], s=sz, c=_color_of(m), marker="o",
                    edgecolors="#1B1B1B", linewidths=0.75, alpha=0.86,
                    zorder=4 if m == "Base-C" else 3,
                )

        dx, dy, ha = _OFFSETS.get(m, (10, 8, "left"))
        lbl = f"{DISPLAY_CLEAN[m]}\n({ma:,.1f} al, {int(pr['Hits_60'])}/60)"
        ax_r.annotate(
            lbl, xy=(x_val, sc_pct), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.15, fontweight="bold" if m == "11_k8" else "normal",
            ha=ha, color="#111111",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

    ax_r.set_xscale("log")
    ax_r.set_xlim(0.1, 450_000)
    ax_r.set_ylim(-6, 107)
    ax_r.axhline(80.0, color="#666666", linestyle=":", linewidth=0.8)
    ax_r.axhline(90.0, color="#444444", linestyle=":", linewidth=0.8)
    ax_r.axvline(0.22, color="#AAAAAA", linestyle="--", linewidth=0.75)
    ax_r.text(
        0.15, 99.0, "Zero-alert\nzone", fontsize=6.9, color="#555555", ha="center", va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2),
    )

    # Clean 3-tier circle-area legend strictly matching AREA_PER_TPH (plus hollow square for zero-alert if present)
    size_handles = []
    for v_tph in (5, 15, 30):
        # Line2D markersize is diameter in points; scatter s is area in pt^2 => d = 2 * sqrt(s / pi)
        ms_d = 2.0 * np.sqrt((AREA_PER_TPH * v_tph) / np.pi)
        size_handles.append(
            Line2D(
                [0], [0], marker="o", linestyle="none",
                markerfacecolor="#B8C4D0", markeredgecolor="#333333", markeredgewidth=0.75,
                markersize=ms_d, label=f"TP/Hit = {v_tph}",
            )
        )
    if has_zero_alert:
        size_handles.append(
            Line2D(
                [0], [0], marker="s", linestyle="none",
                markerfacecolor="none", markeredgecolor=PALETTE["FLASH"], markeredgewidth=1.6,
                markersize=6.8, label="Zero-alert (N/A)",
            )
        )
    leg_sz = ax_r.legend(
        handles=size_handles,
        title=r"Bubble Area $\propto$ TP/Hit",
        title_fontsize=7.4,
        loc="lower right",
        ncol=2 if has_zero_alert else 3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=7.1,
        labelspacing=2.15 if has_zero_alert else 1.25,
        columnspacing=1.25,
        handletextpad=0.80,
        handlelength=1.55,
        borderpad=1.05,
    )
    leg_sz.get_title().set_fontweight("bold")

    ax_r.set_xlabel("Mean Alerts per Cell TP+FP (log scale; lower is better)")
    ax_r.set_ylabel("Calibrated Scenario Coverage (%)")
    ax_r.set_title(r"(b) Operating-Point Pareto (Uniform Circles, Area $\propto$ TP/Hit)", loc="left")
    ax_r.grid(True, which="major", linestyle="--", alpha=0.35)

    save_all_4(fig, f"fig_p1_review_cost_{group_tag}")


def main() -> None:
    configure_fonts()
    plot_review_cost("untuned", UNTUNED_METHODS_7)
    plot_review_cost("tuned", TUNED_METHODS_7)
    print("[R5-REVIEW-COST DONE] Exported tuned & untuned review-cost figures to", FIGS_DIR, flush=True)


if __name__ == "__main__":
    main()
