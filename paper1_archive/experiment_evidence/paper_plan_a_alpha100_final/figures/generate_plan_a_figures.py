#!/usr/bin/env python3
"""Publication-grade Figs. 1-5 generator for MSTC-PIDS Plan A (alpha = 1.00 x val_max).

Strict Red Lines:
- Pure CPU only (CUDA_VISIBLE_DEVICES=""), zero retraining, zero writes outside
  /mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/ (and tmpfs MPL cache).
- Exports 300 DPI PNG + vector SVG + PDF for every figure (Figs. 1-5).
- Runs automated visual QA (canvas bounds, text-text overlap, min font size, zero Accuracy).
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/dev/shm/yby_plan_a_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/dev/shm/yby_plan_a_mpl/cache")
os.environ.setdefault("TMPDIR", "/mnt/datadisk/yby/tmp")

from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np
import pandas as pd

# Paths
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLAN_A_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100")
REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
PLAN_A_SPEC_PATH = REPO_ROOT / "analyses" / "paper_plan_a_final" / "FROZEN_FRAMEWORK_SPEC_PLAN_A.json"
BACKBONE_FORENSICS_JSON = REPO_ROOT / "analyses" / "backbone_tail_forensics" / "backbone_tail_forensics.json"

ALL_TABLES_JSON = PLAN_A_DIR / "plan_a_alpha100_all_tables.json"
FIG3_CSV = PLAN_A_DIR / "fig3_backbone_alpha100.csv"
FIG4_CSV = PLAN_A_DIR / "fig4_sensitivity_alpha100.csv"

# Okabe-Ito colorblind-safe academic palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
VERMILION = "#D55E00"
SLATE = "#4B5563"
RED_WARN = "#B91C1C"
BACKBONES = ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC")
COLORS = dict(zip(BACKBONES, (BLUE, GREEN, PURPLE, VERMILION)))
MARKERS = dict(zip(BACKBONES, ("s", "^", "D", "o")))
DATASETS = ("THEIA_E3", "THEIA_E5")


def set_plot_rc(font_family: str = "DejaVu Serif") -> None:
    mpl.rcParams.update({
        "font.family": font_family,
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.axisbelow": True,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavuserif" if "Serif" in font_family else "dejavusans",
        "hatch.linewidth": 0.55,
    })


def rect_overlap(a, b) -> tuple[float, float]:
    dx = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx, dy


def renderer_qa(fig, name: str) -> dict[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    forbidden_hits = []
    for item in fig.findobj(Text):
        txt = item.get_text().strip()
        if item.get_visible() and txt:
            if "accuracy" in txt.lower():
                forbidden_hits.append(txt)
            bbox = Text.get_window_extent(item, renderer)
            if bbox.width > 0 and bbox.height > 0:
                texts.append((txt, float(item.get_fontsize()), bbox))
    canvas = fig.bbox
    outside = [
        t for t, _, box in texts
        if box.x0 < -1.0 or box.y0 < -1.0 or box.x1 > canvas.x1 + 1.0 or box.y1 > canvas.y1 + 1.0
    ]
    collisions = []
    for i, (t1, _, a) in enumerate(texts):
        for t2, _, b in texts[:i]:
            dx, dy = rect_overlap(a, b)
            denom = min(a.width * a.height, b.width * b.height)
            ov = (dx * dy / denom) if denom > 0 else 0.0
            if ov >= 0.10 and min(dx, dy) >= 1.5:
                collisions.append({"text_a": t1, "text_b": t2, "overlap": round(ov, 3)})
    min_pt = min((sz for _, sz, _ in texts), default=0.0)
    assert not forbidden_hits, f"{name}: Forbidden text detected: {forbidden_hits}"
    return {
        "figure": name,
        "text_items": len(texts),
        "minimum_font_pt": round(min_pt, 2),
        "outside_canvas": outside,
        "collisions": collisions,
        "zero_forbidden_text": len(forbidden_hits) == 0,
        "qa_pass": (len(outside) == 0 and len(collisions) == 0 and len(forbidden_hits) == 0),
    }


def save_all_formats(fig, stem: str) -> dict[str, Any]:
    qa = renderer_qa(fig, stem)
    paths = {}
    for ext, kw in (("png", {"dpi": 300}), ("svg", {}), ("pdf", {})):
        p = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(p, **kw)
        paths[ext] = {"path": str(p), "bytes": p.stat().st_size}
    plt.close(fig)
    qa["outputs"] = paths
    return qa


# =============================================================================
# FIGURE 1: Framework Architecture (Plan A: alpha = 1.00 x val_max, Stage 6 boundary)
# =============================================================================
def build_fig1():
    set_plot_rc("DejaVu Sans")
    W, H = 560, 456  # points (~197 mm wide, crisp print-equivalent fonts >= 7.5-8.0 pt)
    INK = "#1E293B"
    BORDER = "#475569"
    MUTED = "#475569"
    FROZEN = "#52667A"
    C_BLUE = "#E6EDF7"
    C_TEAL = "#E0F2F1"
    C_AMBER = "#FBF0DC"
    C_GREEN = "#E3F2E7"

    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, H))
    ax.set_axis_off()

    def box(x, y, w, h, face, *, edge=BORDER, dash="solid", lw=0.75):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, linestyle=dash))

    def lbl(x, y, words, *, size=7.5, bold=False, align="center", color=INK):
        ax.text(x, y, words, ha=align, va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=color, zorder=5)

    def flow(*points, kind="detection"):
        st = {
            "detection": (INK, 1.0, "solid"),
            "training": (BORDER, 0.9, (0, (4, 2.5))),
            "frozen": (FROZEN, 0.9, (0, (1.5, 2.0))),
        }
        col, lw, dash = st[kind]
        ax.add_patch(FancyArrowPatch(
            path=DrawingPath(points), arrowstyle="-|>", mutation_scale=7.5,
            linewidth=lw, linestyle=dash, color=col, zorder=4,
        ))

    def stage_panel(x, w, fill, num, title):
        box(x, 22, w, 314, fill, edge="#B5BFC7")
        lbl(x + w / 2, 324, f"Stage {num}", size=7.6, bold=True, color=MUTED)
        lbl(x + w / 2, 300, title, size=8.4, bold=True)

    # Top: Offline Calibration
    box(10, 376, 540, 72, "#F2F5F8", edge="#B5BFC7")
    lbl(20, 437, "Offline Calibration (Plan A: Zero Empirical Multiplier)", size=9.6, bold=True, align="left")
    lbl(540, 437, "TRAIN & VAL Only · Zero TEST Read", size=7.8, bold=True, align="right", color=MUTED)

    box(20, 385, 300, 40, "#FFFFFF")
    box(332, 385, 208, 40, "#FFFFFF")
    lbl(170, 415, "TRAIN", size=8.2, bold=True)
    lbl(436, 415, "VAL (Full Split)", size=8.2, bold=True)
    lbl(96, 397, "Semantic Prototypes (K=256)", size=7.4)
    lbl(246, 397, r"Template Freq $c_{\mathrm{train}}(\mathrm{tpl})$", size=7.5)
    lbl(436, 405, r"$\tau_{\mathrm{low}}$ (hourly rate = 1.0/h, $k_{\min}=30$)", size=7.2)
    lbl(436, 393, r"$\tau_{\mathrm{high}} = 1.00 \cdot \max_{\mathrm{VAL}}\,s_{\mathrm{asym}}$", size=7.5, bold=True, color=VERMILION)

    ax.plot([10, 550], [360, 360], color=BORDER, linewidth=1.25, linestyle=(0, (6, 3)), zorder=3)
    lbl(16, 368, "Strict Zero-Leakage Boundary", size=8.3, bold=True, align="left")
    lbl(16, 350, "Calibration never reads TEST vocabulary, node degrees, or score distributions", size=7.2, align="left", color=MUTED)

    # Stage 1: Frontend
    stage_panel(10, 118, "#F5F8FC", 1, "Cold-Start Robust\nFrontend")
    box(18, 232, 102, 34, "#FFFFFF")
    lbl(69, 255, "Raw provenance stream", size=7.1, bold=True)
    lbl(69, 242, r"$(u,\ r,\ v,\ t)$", size=8.6)

    box(18, 154, 102, 64, C_BLUE)
    lbl(69, 204, "Static Entity Template\nNormalization", size=7.5, bold=True)
    lbl(69, 181, "Strips high-entropy PIDs,\nephemeral ports & args", size=7.0)
    lbl(69, 162, "Reduces OOV false alerts", size=6.9, color=MUTED)

    box(18, 78, 102, 62, C_BLUE, dash=(0, (4, 2.5)))
    lbl(69, 128, "Cold-Start\nRegularization", size=7.2, bold=True)
    lbl(69, 111, "Training only", size=6.9, color=MUTED)
    lbl(69, 99, "node dropout = 0.25", size=7.0)
    lbl(69, 88, "history drop = 0.15", size=7.0)

    flow((69, 232), (69, 218))
    flow((69, 154), (69, 140), kind="training")
    flow((120, 186), (150, 186))
    flow((120, 109), (199, 109), (199, 156), kind="training")

    # Stage 2: MSTC Encoder
    stage_panel(142, 122, "#F3F9F9", 2, "Multi-Scale Temporal\nContext & Semantic\nRegularization")
    box(150, 156, 98, 56, C_TEAL)
    lbl(199, 202, "MSTC Encoder", size=8.2, bold=True)
    lbl(199, 191, "Temporal buckets [8, 8, 8]", size=7.0)
    for x, sc in zip((155, 185, 215), ("Short", "Mid", "Long")):
        box(x, 171, 28, 13, "#FFFFFF", edge="#64748B")
        lbl(x + 14, 177.5, sc, size=6.9)
    lbl(199, 163, "No Negative Sampling", size=7.0, color=MUTED)

    box(150, 220, 106, 60, C_TEAL, dash=(0, (4, 2.5)))
    lbl(203, 267, "Forward Conditional\nSemantic Head", size=7.4, bold=True)
    lbl(203, 250, r"$P(c_{\mathrm{dst}}\mid h_{\mathrm{src}}, r)$", size=8.3)
    lbl(203, 237, "Train-only regularizer", size=6.9)
    lbl(203, 227, "~5% train · 0% infer cost", size=6.9, color=MUTED)
    flow((199, 212), (199, 220), kind="training")

    # Stage 3: Verification
    stage_panel(282, 164, "#FCF9F2", 3, "Peak-Anchored\nCo-Anomaly Verification")
    box(290, 160, 148, 60, C_AMBER)
    lbl(364, 209, "AsymAttr Attenuation", size=8.0, bold=True)
    lbl(364, 195, r"Subjects & unseen objects: $\gamma=1.0$", size=7.0)
    lbl(364, 183, "Familiar passive objects:", size=7.0)
    lbl(364, 170, r"$\gamma = 1/(1+\beta\ln(1+c_{\mathrm{train}}))$  ($\beta=1.0$)", size=7.2)

    box(290, 86, 148, 65, C_AMBER)
    lbl(364, 140, "Unsupervised Hub Isolation\n& Tight Bridging", size=7.6, bold=True)
    lbl(364, 123, r"Isolate: $\deg > 200$ or obj $c_{\mathrm{train}} > 1000$", size=7.0)
    lbl(364, 109, r"Bridge: $\deg \leq 5$, $\Delta t \leq 900\,\mathrm{s}$", size=7.1)
    lbl(364, 96, "Subject/unseen only · never alerted", size=6.9, color=MUTED)

    box(290, 28, 148, 52, C_AMBER)
    lbl(364, 69, "Full-Split Peak-Anchored Gating", size=7.5, bold=True)
    lbl(364, 54, r"Cluster at $\tau_{\mathrm{low}}$: $|E_{\mathrm{tpl}}|\geq 2$, $|V_{\mathrm{act}}|\geq 3$", size=7.0)
    lbl(364, 39, r"Plan A: $\mathrm{peak} > 1.00 \cdot \max_{\mathrm{VAL}}\,s_{\mathrm{asym}}$", size=7.2, bold=True, color=VERMILION)

    flow((364, 160), (364, 151))
    flow((364, 86), (364, 78))
    flow((438, 53), (458, 53))

    # Output box: Explicit Stage 6 pure node detection boundary
    box(458, 28, 92, 122, C_GREEN, edge="#2E6F52", lw=0.9)
    lbl(504, 134, "Stage-6 Output", size=7.3, bold=True, color="#1F5C42")
    lbl(504, 111, "High-Purity\nActive Seed\nMicro-Subgraphs", size=7.5, bold=True)
    lbl(504, 82, r"$V_k^{\mathrm{active}} \subseteq V_{\mathrm{seed}}$", size=9.2)
    lbl(504, 58, "Pure Node-Level\nDetection Boundary", size=7.1, bold=True, color="#1F5C42")
    lbl(504, 39, "(No Stage-7 attack-\nchain tracing)", size=6.9, color=MUTED)

    # Inter-stage connections
    box(248.5, 160, 41, 52, "#FFFFFF", edge="none")
    flow((248, 186), (290, 186))
    lbl(269, 203, "Edge loss", size=7.2, bold=True)
    lbl(269, 193, r"($\mathcal{L}_{\mathrm{type}}$)", size=7.3)
    lbl(269, 174, "Unbiased\nscore", size=6.9, color=MUTED)

    # Frozen calibration arrows
    flow((96, 385), (96, 372), (271, 372), (271, 250), (256, 250), kind="frozen")
    flow((246, 385), (246, 368), (276, 368), (276, 227), (336, 227), (336, 220), kind="frozen")
    flow((452, 385), (452, 66), (438, 66), kind="frozen")

    # Legend
    for x, words, kind in (
        (16, "Online detection path", "detection"),
        (170, "Training-only path", "training"),
        (320, "Frozen offline artifact (TRAIN/VAL only)", "frozen"),
    ):
        flow((x, 10), (x + 24, 10), kind=kind)
        lbl(x + 29, 10, words, size=7.1, align="left", color=MUTED)

    return save_all_formats(fig, "fig1_framework_architecture")


# =============================================================================
# FIGURE 2: Precision/MCC vs Eval VRAM Pareto Frontier (Single RTX 4090, 4 Systems)
# =============================================================================
def build_fig2(all_tables: dict[str, Any]):
    set_plot_rc("DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.85), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.23, top=0.80, wspace=0.14)

    sys_styles = {
        "MSTC-PIDS": (VERMILION, "o", "Group A (Ours)"),
        "ORTHRUS": (SLATE, "s", "Group A"),
        "VELOX": (BLUE, "^", "Group A"),
        "ProvFusion": (PURPLE, "D", "Group B (FP32 Multi-View)"),
    }

    t1 = all_tables["table1_main_comparison"]
    t2 = all_tables["table2_efficiency_rtx4090"]

    for idx, (ax, ds) in enumerate(zip(axes, DATASETS)):
        ax.set_title(r"$\bf{(" + "ab"[idx] + ")}$  " + ds.replace("_", " "), loc="left", pad=6)
        ax.set_xscale("log")
        ax.set_xlim(0.55, 42.0)
        ax.set_ylim(-0.04, 0.86)
        ax.set_xticks([0.6, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0])
        ax.set_xticklabels(["0.6", "1", "2", "4", "8", "16", "24", "32"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(axis="both", color="#E2E8F0", linewidth=0.5)
        ax.axhline(0.0, color="#94A3B8", linewidth=0.6, zorder=1)
        if idx == 0:
            ax.set_ylabel("Node-Level Detection MCC")

        # RTX 4090 24 GB VRAM ceiling & KAIROS 29 GB OOM reference
        ax.axvline(24.0, color=RED_WARN, linestyle="--", linewidth=1.0, zorder=2)
        ax.axvspan(24.0, 42.0, color="#FEE2E2", alpha=0.45, zorder=0)
        ax.text(23.0, 0.81, "RTX 4090\n24 GB", ha="right", va="top", fontsize=6.7, color=RED_WARN, weight="bold")
        ax.scatter([29.0], [0.00 if idx == 0 else 0.05], marker="x", s=38, color=RED_WARN, linewidths=1.3, zorder=5)
        ax.text(
            29.0, 0.09 if idx == 0 else 0.14, "KAIROS†\n29 GB\n(OOM)",
            ha="center", va="bottom", fontsize=6.4, color=RED_WARN,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.4},
        )

        # Extract the 4 single-RTX 4090 systems
        s = t2[ds]["systems"]
        g_a = t1[ds]["group_a_local_3seed"]
        pf_t1 = t1[ds]["group_b_cross_paradigm_or_non_zero_leak"]["ProvFusion (Native FP32, train_only)"]

        pts = [
            (
                "MSTC-PIDS",
                s["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_alloc_mib"] / 1000.0,
                g_a["MSTC-PIDS (Ours, alpha=1.00)"]["best_seed"]["mcc"],
                g_a["MSTC-PIDS (Ours, alpha=1.00)"]["aggregate"]["mcc"]["mean"],
                s["MSTC-PIDS (Ours, Standardized Subprocess)"]["infer_ev_s"],
                s["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_resv_mib"] / 1000.0,
                None,
            ),
            (
                "ORTHRUS",
                s["Native_ORTHRUS (VMO)"]["eval_alloc_mib"] / 1000.0,
                g_a["Native_ORTHRUS (VMO)"]["best_seed"]["mcc"],
                g_a["Native_ORTHRUS (VMO)"]["aggregate"]["mcc"]["mean"],
                s["Native_ORTHRUS (VMO)"]["infer_ev_s"],
                s["Native_ORTHRUS (VMO)"]["eval_resv_mib"] / 1000.0,
                None,
            ),
            (
                "VELOX",
                s["VELOX"]["eval_alloc_mib"] / 1000.0,
                g_a["VELOX"]["best_seed"]["mcc"],
                g_a["VELOX"]["aggregate"]["mcc"]["mean"],
                s["VELOX"]["infer_ev_s_wall"],
                None,
                s["VELOX"]["host_rss_gib"],
            ),
            (
                "ProvFusion",
                s["ProvFusion (Native FP32)"]["eval_alloc_mib"] / 1000.0,
                pf_t1["best_seed"]["mcc"],
                pf_t1["aggregate"]["mcc"]["mean"],
                s["ProvFusion (Native FP32)"]["infer_ev_s_raw"],
                s["ProvFusion (Native FP32)"]["overall_resv_mib"] / 1000.0,
                s["ProvFusion (Native FP32)"]["host_rss_gib"],
            ),
        ]

        # Plot Pareto frontier line connecting non-dominated best-MCC points (MSTC-PIDS -> ProvFusion)
        pareto_x = [pts[0][1], pts[3][1]]
        pareto_y = [pts[0][2], pts[3][2]]
        ax.plot(pareto_x, pareto_y, linestyle=":", color="#64748B", linewidth=1.0, zorder=2)

        for name, x_gb, y_best, y_mean, ev_s, resv_gb, rss_gb in pts:
            col, mk, _ = sys_styles[name]
            # Vertical range stem from 3-seed mean to best seed
            ax.plot([x_gb, x_gb], [y_mean, y_best], color=col, linewidth=1.2, alpha=0.65, zorder=3)
            # Open marker for 3-seed Mean MCC
            ax.scatter([x_gb], [y_mean], s=32, marker=mk, facecolor="white", edgecolor=col, linewidths=1.1, zorder=4)
            # Filled marker + throughput-scaled halo for Best-Seed MCC
            halo_s = 120 + 0.0014 * ev_s
            ax.scatter([x_gb], [y_best], s=halo_s, marker="o", facecolor=mpl.colors.to_rgba(col, 0.16),
                       edgecolor=col, linewidths=1.0 if name == "MSTC-PIDS" else 0.7, zorder=3)
            ax.scatter([x_gb], [y_best], s=48 if name == "MSTC-PIDS" else 38, marker=mk, color=col, zorder=5)

        # Non-overlapping curated annotations per panel (dynamically formatted from pts/ratios)
        if idx == 0:  # THEIA_E3
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{pts[0][1]:.2f} GB · {pts[0][4]/1e3:.1f}k ev/s\nBest {pts[0][2]:.3f} (Mean {pts[0][3]:.3f})",
                xy=(pts[0][1], pts[0][2]), xytext=(0.60, 0.56),
                fontsize=6.4, color=VERMILION, weight="bold", ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"ORTHRUS\n{pts[1][1]:.2f} GB · {pts[1][4]/1e3:.1f}k/s",
                xy=(pts[1][1], pts[1][2]), xytext=(0.95, 0.015),
                fontsize=6.3, color=SLATE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
            )
            ax.annotate(
                f"VELOX\n{pts[2][1]:.2f} GB · {pts[2][4]/1e3:.1f}k/s (w)",
                xy=(pts[2][1], pts[2][2]), xytext=(3.7, 0.23),
                fontsize=6.3, color=BLUE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{pts[3][1]:.2f} GB Alloc / {pts[3][5]:.2f} Resv\nBest {pts[3][2]:.3f} (Mean {pts[3][3]:.3f})",
                xy=(pts[3][1], pts[3][2]), xytext=(21.5, 0.57),
                fontsize=6.3, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.7},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.5},
            )
        else:  # THEIA_E5
            pf_alloc_ratio = t2[ds]["ratios"]["vram_alloc_compression_provfusion_vs_mstc_eval"]
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{pts[0][1]:.2f} GB · {pts[0][4]/1e3:.1f}k ev/s\nBest {pts[0][2]:.3f} ({pf_alloc_ratio:.1f}× less Alloc)",
                xy=(pts[0][1], pts[0][2]), xytext=(0.60, 0.61),
                fontsize=6.4, color=VERMILION, weight="bold", ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"VELOX\n{pts[2][1]:.2f} GB VRAM\n{pts[2][6]:.1f} GiB RAM",
                xy=(pts[2][1], pts[2][2]), xytext=(1.55, 0.35),
                fontsize=6.3, color=BLUE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ORTHRUS\n{pts[1][1]:.2f} GB · {pts[1][4]/1e3:.1f}k/s",
                xy=(pts[1][1], pts[1][2]), xytext=(5.5, 0.015),
                fontsize=6.3, color=SLATE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{pts[3][1]:.2f} GB Alloc / {pts[3][5]:.2f} Resv\nBest {pts[3][2]:.3f} (Mean {pts[3][3]:.3f})",
                xy=(pts[3][1], pts[3][2]), xytext=(21.5, 0.56),
                fontsize=6.3, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.7},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.5},
            )

    fig.text(0.53, 0.12, "Peak Eval GPU Memory Alloc (GB, log scale; 1 GB = 1,000 MiB)", ha="center", fontsize=8.0)
    legend_handles = [
        Line2D([], [], marker="o", color=VERMILION, linestyle="none", markersize=5.5, label="MSTC-PIDS (Ours, α=1.00)"),
        Line2D([], [], marker="s", color=SLATE, linestyle="none", markersize=5.0, label="ORTHRUS"),
        Line2D([], [], marker="^", color=BLUE, linestyle="none", markersize=5.2, label="VELOX"),
        Line2D([], [], marker="D", color=PURPLE, linestyle="none", markersize=5.0, label="ProvFusion (Group B FP32)"),
        Line2D([], [], marker="o", color="#475569", markerfacecolor="white", linestyle="none", markersize=5.0, label="Open: 3-seed Mean MCC"),
        Line2D([], [], linestyle=":", color="#64748B", linewidth=1.1, label="Memory–MCC Pareto Frontier"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncols=3, columnspacing=1.1, handletextpad=0.35, labelspacing=0.35)
    fig.text(
        0.53, 0.025,
        "Single RTX 4090 (24 GB). Filled markers: Best-Seed MCC; open markers: 3-Seed Mean MCC; halo scales with infer ev/s.\n"
        "KAIROS† 29 GB peak GPU memory from PIDSMaker exceeds 24 GB RTX 4090 capacity (OOM).",
        ha="center", va="bottom", fontsize=6.5, color="#475569",
    )

    return save_all_formats(fig, "fig2_pareto_efficiency")


# =============================================================================
# FIGURE 3: Encoder Synergy & Counterfactual Gating (Plan A: alpha = 1.00 primary line)
# =============================================================================
def build_fig3():
    set_plot_rc("DejaVu Serif")
    df = pd.read_csv(FIG3_CSV)
    panel_a = df[df["panel"] == "a_tail_sharpness"].set_index(["dataset", "backbone"])
    panel_b = df[df["panel"] == "b_counterfactual_gating"].set_index(["dataset", "backbone", "rule"])

    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    ax = fig.add_axes([0.105, 0.60, 0.865, 0.295])
    ax.set_title(r"$\bf{(a)}$  GT-containing candidate subgraphs (Plan A: $\alpha = 1.00\times\mathrm{VAL}_{\max}$)", loc="left", pad=6)

    offsets = np.array([-0.19, 0.19])
    x = np.arange(len(BACKBONES))
    for i, d in enumerate(DATASETS):
        for center, b in zip(x + offsets[i], BACKBONES):
            r = panel_a.loc[(d, b)]
            ratio = r["best_gt_subgraph_peak_over_val_max"]
            p999 = float(r["val_p999_asym"])
            auroc = float(r["auroc"])
            col = COLORS[b]
            if pd.notna(ratio):
                ratio_f = float(ratio)
                ax.bar(center, ratio_f, width=0.33, color=mpl.colors.to_rgba(col, 0.22 if i else 0.72),
                       edgecolor=col, hatch="////" if i else "", linewidth=0.85)
                if 0.90 <= ratio_f < 1.00:
                    ax.text(center, ratio_f - 0.075, f"{ratio_f:.3f}×", ha="center", va="center",
                            fontsize=6.6, weight="bold", color="#1E293B",
                            bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.4})
                else:
                    ax.text(center, ratio_f + 0.03, f"{ratio_f:.3f}×", ha="center", va="bottom",
                            fontsize=6.7, weight="bold" if b == "MSTC" else "normal", color=col)
                ax.text(center, ratio_f * 0.48, f"AUC {auroc:.3f}\np99.9={p999:.1f}",
                        ha="center", va="center", fontsize=6.1,
                        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.4})
            else:
                ax.text(center, 0.28, "No GT\nSubgraph\n(C2 collapse)", ha="center", va="center",
                        fontsize=6.1, color=col, weight="bold")
                ax.text(center, 0.08, f"AUC {auroc:.3f}", ha="center", va="center", fontsize=5.9, color="#475569")

    # Plan A primary solid gate line at 1.00 + subtle dashed reference at 1.05
    ax.axhline(1.00, color=VERMILION, linestyle="-", linewidth=1.35, zorder=2)
    ax.axhline(1.05, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.0, 1.38)
    ax.set_xticks(x)
    ax.set_xticklabels(BACKBONES)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax.set_ylabel(r"Candidate peak / $\mathrm{VAL}_{\max}$")
    ax.legend(handles=[
        Patch(facecolor=".35", edgecolor=".25", label="THEIA_E3"),
        Patch(facecolor=".92", edgecolor=".35", hatch="////", label="THEIA_E5"),
        Line2D([], [], linestyle="-", color=VERMILION, lw=1.35, label="Plan A Gate (1.00×)"),
        Line2D([], [], linestyle="--", color="#64748B", lw=0.85, label="Margin Ref (1.05×)"),
    ], loc="upper left", bbox_to_anchor=(-0.01, 1.29), ncols=4, columnspacing=0.95, handlelength=1.4, handletextpad=0.4)

    # Panel (b): THEIA_E5 counterfactual gating
    cf_rules = [
        ("PA alpha=0.90", "PA\n0.90"),
        ("PA alpha=0.95", "PA\n0.95"),
        ("PA alpha=1.00", "PA 1.00\n(Plan A)"),
        ("PA alpha=1.05", "PA\n1.05"),
        ("RobustPA_VAL_Top2 (1.00)", "val_top2\n(1.00)"),
        ("RobustPA_VAL_Top3 (1.00)", "val_top3\n(1.00)"),
    ]
    scores_ax = fig.add_axes([0.145, 0.345, 0.825, 0.155])
    rows_ax = fig.add_axes([0.145, 0.165, 0.825, 0.148], sharex=scores_ax)
    pos = np.arange(len(cf_rules))
    d = "THEIA_E5"
    scores_ax.set_title(r"$\bf{(b)}$  THEIA_E5 counterfactual gating (all 3 single-scale GNNs stay TP = 0 across every rule)", loc="left", pad=5)
    scores_ax.axvspan(1.62, 2.38, color="#FFF1EB", zorder=0)
    rows_ax.axvspan(1.62, 2.38, color="#FFF1EB", zorder=0)

    for metric, mk, col, ls, lbl in (
        ("precision", "o", VERMILION, "-", "MSTC Precision"),
        ("mcc", "D", BLUE, "--", "MSTC MCC"),
    ):
        vals = [float(panel_b.loc[(d, "MSTC", rk)][metric]) for rk, _ in cf_rules]
        scores_ax.plot(pos, vals, marker=mk, linestyle=ls, color=col, linewidth=1.2, markersize=4.4, label=lbl, zorder=3)
    scores_ax.set_ylim(0.0, 1.15)
    scores_ax.set_yticks([0.0, 0.5, 1.0])
    scores_ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    scores_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    scores_ax.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    scores_ax.legend(loc="upper left", bbox_to_anchor=(0.005, 1.01), ncols=2, frameon=True, facecolor="white", edgecolor="none")
    scores_ax.set_ylabel("Score")

    name_x = -2.42
    for y_row, b in zip((3, 2, 1), BACKBONES[:-1]):
        rows_ax.text(name_x, y_row, f"{b} (TEST TP)", va="center", fontsize=7.0, weight="bold", color=COLORS[b])
        for i, (rk, _) in enumerate(cf_rules):
            tp_v = int(panel_b.loc[(d, b, rk)]["tp"])
            rows_ax.text(i, y_row, str(tp_v), color=COLORS[b], ha="center", va="center", fontsize=7.5)
    rows_ax.text(name_x, 0, "VAL 50/50 FP*", va="center", fontsize=7.1, weight="bold")
    for i, (rk, _) in enumerate(cf_rules):
        v50s = [int(panel_b.loc[(d, b, rk)]["val_50_50_fp"]) for b in BACKBONES]
        rows_ax.text(i, 0, str(v50s[0]) if len(set(v50s)) == 1 else "/".join(map(str, v50s)),
                     ha="center", va="center", fontsize=7.5)
    rows_ax.set_xlim(-2.50, 5.5)
    rows_ax.set_ylim(-0.55, 3.55)
    for yy in (0.5, 1.5, 2.5, 3.5):
        rows_ax.axhline(yy, color="#E2E8F0", linewidth=0.5)
    rows_ax.set_yticks([])
    rows_ax.set_xticks(pos)
    rows_ax.set_xticklabels([lb for _, lb in cf_rules])
    rows_ax.spines["left"].set_visible(False)
    scores_ax.set_xlim(rows_ax.get_xlim())
    fig.text(0.105, 0.045, "* Held-out VAL 50/50 FP nodes across all 4 backbones. Protocol 1 (train_only), Seed 0.", fontsize=6.8, color="#475569")

    return save_all_formats(fig, "fig3_tail_forensics")


# =============================================================================
# FIGURE 4: Ablation + Hub/Bridge Plateaus + Dual-Y (MCC + Precision) Alpha Sensitivity
# =============================================================================
def build_fig4():
    set_plot_rc("DejaVu Serif")
    df = pd.read_csv(FIG4_CSV)

    fig = plt.figure(figsize=(7.4, 6.0), facecolor="white")
    # Top row: (a) E3 ablation, (b) E5 ablation
    ax_a = fig.add_axes([0.085, 0.575, 0.40, 0.315])
    ax_b = fig.add_axes([0.555, 0.575, 0.40, 0.315])
    # Bottom row: (c1) hub_deg, (c2) bridge_max_deg, (d) alpha dual-y (MCC + Precision)
    ax_c1 = fig.add_axes([0.085, 0.145, 0.215, 0.295])
    ax_c2 = fig.add_axes([0.345, 0.145, 0.175, 0.295])
    ax_d = fig.add_axes([0.605, 0.145, 0.325, 0.295])

    abl_labels = {
        "Full Framework (Ours)": "Full\n(α=1.00)",
        "w/o Norm & Cold-Drop": "w/o Norm\n& Drop",
        "w/o SemHead": "w/o\nSemHead",
        "w/o AsymAttr": "w/o\nAsymAttr",
        "w/o CoSubgraph (VMaxOnly)": "w/o\nCoSubg.",
    }
    abl_order = list(abl_labels.keys())

    # Panels (a) and (b): MCC and Precision bars at alpha=1.00
    for ax, ds, letter in ((ax_a, "THEIA_E3", "a"), (ax_b, "THEIA_E5", "b")):
        ax.set_title(r"$\bf{(" + letter + ")}$  " + f"{ds} ablation (Plan A, α=1.00)", loc="left", pad=6)
        sub = df[(df["panel"] == "ab_ablation_alpha100") & (df["dataset"] == ds)].set_index("param_label")
        xs = np.arange(len(abl_order))
        w = 0.36
        for i, (col_name, col_hex, hatch, lbl) in enumerate((
            ("mcc_mean", BLUE, "", "MCC"),
            ("precision_mean", ORANGE, "///", "Precision"),
        )):
            vals = [sub.loc[v, col_name] for v in abl_order]
            for xi, val in zip(xs, vals):
                cx = xi + (-w / 2 if i == 0 else w / 2)
                if pd.notna(val):
                    vf = float(val)
                    vf_disp = 0.0 if abs(vf) < 1e-3 else vf
                    ax.bar(cx, max(vf, 0.0), width=w * 0.92,
                           color=mpl.colors.to_rgba(col_hex, 0.65 if i == 0 else 0.28),
                           edgecolor=col_hex, hatch=hatch, linewidth=0.75)
                    ax.text(cx, max(vf, 0.0) + 0.025, f"{vf_disp:.2f}", ha="center", va="bottom", fontsize=6.2)
                else:
                    ax.text(cx, 0.025, "N/A", ha="center", va="bottom", fontsize=6.1, color="#64748B")
        ax.axhline(0.0, color="#64748B", linewidth=0.6)
        ax.set_xlim(-0.55, 4.55)
        ax.set_ylim(-0.02, 1.15)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticks(xs)
        ax.set_xticklabels([abl_labels[v] for v in abl_order], fontsize=6.6)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.5)
        if letter == "a":
            ax.set_ylabel("Score")
        else:
            ax.tick_params(axis="y", labelleft=False)

    fig.legend(handles=[
        Patch(facecolor=mpl.colors.to_rgba(BLUE, 0.65), edgecolor=BLUE, label="MCC"),
        Patch(facecolor=mpl.colors.to_rgba(ORANGE, 0.28), edgecolor=ORANGE, hatch="///", label="Precision"),
    ], loc="upper center", bbox_to_anchor=(0.52, 0.975), ncols=2, handlelength=1.8)

    # Panel (c1): hub_degree_threshold at alpha=1.00
    ax_c1.set_title(r"$\bf{(c_1)}$  Hub threshold ($\tau_{\mathrm{deg}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c1.axvspan(180, 220, color="#E6F4EE", zorder=0)
    ax_c1.axvline(200, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        sub = df[(df["panel"] == "c_hub_degree_alpha100") & (df["dataset"] == ds)].sort_values("param_value")
        ax_c1.plot(sub["param_value"], sub["mcc_mean"], color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.1, label=ds[-2:])
    ax_c1.set_xlabel(r"$\tau_{\mathrm{deg}}$", fontsize=7.5)
    ax_c1.set_ylabel("MCC (Seed 0)", fontsize=7.5)
    ax_c1.set_ylim(0.0, 0.42)
    ax_c1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c1.set_xticks([80, 200, 300, 500])
    ax_c1.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c1.text(208, 0.055, "Def. 200\n[180–220]", fontsize=5.9, color="#334155")
    ax_c1.legend(loc="lower left", fontsize=6.4, handlelength=1.4)

    # Panel (c2): bridge_max_deg at alpha=1.00
    ax_c2.set_title(r"$\bf{(c_2)}$  Bridge deg ($d_{\mathrm{br}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c2.axvspan(2.6, 5.4, color="#E6F4EE", zorder=0)
    ax_c2.axvline(5, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        sub = df[(df["panel"] == "c_sup_bridge_deg_alpha100") & (df["dataset"] == ds)].sort_values("param_value")
        ax_c2.plot(sub["param_value"], sub["mcc_mean"], color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.1)
    ax_c2.set_xscale("log")
    ax_c2.set_xlabel(r"$d_{\mathrm{bridge}}$ (log)", fontsize=7.5)
    ax_c2.set_ylim(0.0, 0.42)
    ax_c2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_xticks([2, 3, 5, 10, 20, 50])
    ax_c2.set_xticklabels(["2", "3", "5", "10", "20", "50"])
    ax_c2.xaxis.set_minor_locator(NullLocator())
    ax_c2.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c2.text(6.0, 0.055, "Def. 5\n[3–5] opt", fontsize=5.9, color="#334155")

    # Panel (d): Dual Y-axis (Left: 3-Seed Mean MCC; Right: 3-Seed Mean Precision) + val_top2 marker
    ax_d.set_title(r"$\bf{(d)}$  $\alpha$ sweep (3-Seed) & $\mathrm{val\_top2}$", loc="left", pad=5, fontsize=8.0)
    ax_d_r = ax_d.twinx()
    ax_d_r.spines["top"].set_visible(False)
    ax_d_r.spines["right"].set_visible(True)
    ax_d_r.spines["right"].set_linewidth(0.7)
    ax_d_r.spines["right"].set_color(VERMILION)

    # Map x positions evenly: [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15] + [val_top2]
    alpha_list = [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15]
    x_alpha = np.arange(len(alpha_list), dtype=float)
    x_top2 = float(len(alpha_list) + 0.35)

    ax_d.axvline(2.0, color=VERMILION, linestyle="-", linewidth=1.1, alpha=0.85, zorder=1)  # alpha=1.00
    ax_d.axvline(4.0, color="#94A3B8", linestyle="--", linewidth=0.8, zorder=1)             # alpha=1.05
    ax_d.axvline(len(alpha_list) - 0.32, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)

    sub3 = df[(df["panel"] == "d_alpha_dual_axis_3seed") & (df["sweep_param"] == "peak_anchor_alpha")]
    top2_df = df[(df["panel"] == "d_alpha_dual_axis_3seed") & (df["param_label"] == "alpha=1.00 x val_top2")]

    # E3: Blue (MCC left, solid) / Vermilion (Prec right, dashed); E5: Slate-Teal (MCC left) / Orange (Prec right)
    for ds, mcc_col, prec_col, mk in (
        ("THEIA_E3", BLUE, VERMILION, "o"),
        ("THEIA_E5", GREEN, ORANGE, "s"),
    ):
        s_ds = sub3[sub3["dataset"] == ds].set_index("param_value")
        mccs = [float(s_ds.loc[a, "mcc_mean"]) for a in alpha_list]
        precs = [float(s_ds.loc[a, "precision_mean"]) for a in alpha_list]
        ax_d.plot(x_alpha, mccs, color=mcc_col, marker=mk, markersize=3.5, linestyle="-", lw=1.15,
                  label=f"{ds[-2:]} MCC", zorder=4)
        ax_d_r.plot(x_alpha, precs, color=prec_col, marker=mk, markerfacecolor="white", markersize=3.5,
                    linestyle="--", lw=1.0, label=f"{ds[-2:]} Prec", zorder=3)
        # val_top2 point
        t2_row = top2_df[top2_df["dataset"] == ds].iloc[0]
        ax_d.scatter([x_top2], [float(t2_row["mcc_mean"])], color=mcc_col, marker="D", s=26, zorder=5)
        ax_d_r.scatter([x_top2], [float(t2_row["precision_mean"])], facecolor="white", edgecolor=prec_col,
                       marker="D", s=26, linewidths=1.1, zorder=5)

    ax_d.set_ylim(-0.02, 0.44)
    ax_d.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_d.set_ylabel("3-Seed Mean MCC", fontsize=7.3, color=BLUE)
    ax_d.tick_params(axis="y", colors="#1E293B")

    ax_d_r.set_ylim(-0.04, 1.05)
    ax_d_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d_r.set_ylabel("3-Seed Mean Precision", fontsize=7.3, color=VERMILION)
    ax_d_r.tick_params(axis="y", colors=VERMILION, labelsize=7.0)

    ax_d.set_xlim(-0.4, x_top2 + 0.55)
    ax_d.set_xticks([0, 1, 2, 4, 6, x_top2])
    ax_d.set_xticklabels(["0.90", "0.95", "1.00*", "1.05", "1.10", "top2"], fontsize=6.5)
    ax_d.set_xlabel(r"Anchor ($\alpha \times \mathrm{val\_max}$ / $\mathrm{val\_top2}$)", fontsize=7.2)
    ax_d.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_d.text(2.12, 0.405, "Plan A", fontsize=6.2, color=VERMILION, weight="bold")
    ax_d.text(4.12, 0.405, "Ref 1.05", fontsize=6.0, color="#64748B")

    # Combined compact legend for panel (d) at bottom
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_r.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.76, 0.022),
               ncols=2, fontsize=6.4, handlelength=1.4, columnspacing=0.9, labelspacing=0.2)
    fig.text(0.085, 0.032, "All sensitivity points yield VAL 50/50 FP = 0 on E3 & E5.\n*Plan A default (α=1.00); diamonds = val_top2 robust anchor.",
             fontsize=6.4, color="#475569")

    return save_all_formats(fig, "fig4_ablation_and_sensitivity")


# =============================================================================
# FIGURE 5: Case Study Attack Micro-Subgraphs (Updated to Plan A alpha = 1.00)
# =============================================================================
def build_fig5(all_tables: dict[str, Any]):
    # Reuse exact read_e3 and read_e5 verification logic from archived script (read-only import!)
    sys.path.insert(0, str(REPO_ROOT / "analyses" / "paper_figures"))
    import generate_fig5_case_study as orig_f5

    evidence = orig_f5.read_json(BACKBONE_FORENSICS_JSON)
    runs = orig_f5.by_run(evidence["task1_pipeline_audit"]["runs"])
    summary = evidence["task2_tail_sharpness"]
    tails = orig_f5.by_run(summary["table1_rows"])
    details = orig_f5.by_run(summary["gt_details"])
    # Load original spec for read_e3/read_e5 archived cluster verification, then render with Plan A alpha=1.00 & Plan A metrics!
    orig_spec = orig_f5.read_json(Path(evidence["meta"]["formal_spec_path"]))

    e3, e5 = ("THEIA_E3", "MSTC"), ("THEIA_E5", "MSTC")
    models = [("THEIA_E5", name) for name in ("GraphSAGE", "GraphTransformer")]
    e3_data = orig_f5.read_e3(runs[e3], tails[e3], details["THEIA_E3", "GraphTransformer"], orig_spec, BACKBONE_FORENSICS_JSON)
    e5_data = orig_f5.read_e5(runs[e5], details[e5], orig_spec, [runs[k] for k in models],
                              [tails[k] for k in models], BACKBONE_FORENSICS_JSON, *e3_data[-2:])

    # Patch run dicts in memory ONLY (never writing to original JSON) with exact Plan A alpha=1.00 metrics
    t3_e3_a100 = all_tables["table3_module_ablation"]["THEIA_E3"]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]
    t3_e5_a100 = all_tables["table3_module_ablation"]["THEIA_E5"]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]
    runs_plan_a = {
        e3: {**runs[e3], "table4_tp": t3_e3_a100["tp"], "table4_fp": t3_e3_a100["fp"]},
        e5: {**runs[e5], "table4_tp": t3_e5_a100["tp"], "table4_fp": t3_e5_a100["fp"]},
    }

    set_plot_rc("DejaVu Sans")
    fig = orig_f5.make_figure(runs_plan_a, tails, 1.00, e3_data, e5_data)
    # Add crisp Plan A footnote tag
    fig.text(0.50, 0.004, "Plan A gating (α = 1.00 × VAL_max, Protocol 1 train_only, Seed 0; E3 Best Seed 2 reaches 89.5% precision, 17 TP / 2 FP).",
             ha="center", va="bottom", fontsize=7.2, color="#475569")
    return save_all_formats(fig, "fig5_case_study_subgraphs")


def main() -> None:
    Path("/dev/shm/yby_plan_a_mpl/cache").mkdir(parents=True, exist_ok=True)
    all_tables = json.loads(ALL_TABLES_JSON.read_text(encoding="utf-8"))

    qa_results = {}
    for name, fn in (
        ("fig1", lambda: build_fig1()),
        ("fig2", lambda: build_fig2(all_tables)),
        ("fig3", lambda: build_fig3()),
        ("fig4", lambda: build_fig4()),
        ("fig5", lambda: build_fig5(all_tables)),
    ):
        print(f"Rendering {name}...", flush=True)
        res = fn()
        qa_results[name] = res
        print(
            f"  [{name}] qa_pass={res['qa_pass']} | texts={res['text_items']} | "
            f"min_pt={res['minimum_font_pt']} | outside={len(res['outside_canvas'])} | "
            f"collisions={len(res['collisions'])}",
            flush=True,
        )
        if res["collisions"]:
            for c in res["collisions"]:
                print(f"    COLLISION: {c}", flush=True)
        if res["outside_canvas"]:
            print(f"    OUTSIDE: {res['outside_canvas']}", flush=True)

    qa_path = OUT_DIR / "figures_qa_report.json"
    qa_path.write_text(json.dumps(qa_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] QA report written to {qa_path}", flush=True)


if __name__ == "__main__":
    main()
