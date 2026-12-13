#!/usr/bin/env python3
"""Publication-grade Figs. 1-5 generator for MSTC-PIDS (Seed 0 @ alpha = 1.05 x VAL_max).

Strict Red Lines:
- Pure CPU only (CUDA_VISIBLE_DEVICES=""), PYTHONDONTWRITEBYTECODE=1, zero retraining.
- Strictly read-only on ../orthrus-next and all archived experiment/figure directories.
- Writes ONLY under analyses/paper_single_seed0_alpha105/ (plus tmpfs MPL cache).
- Single source of truth: analyses/single_seed0_audit/single_seed0_audit_results.json
  (plus read-only forensics/npz caches solely for Fig. 5 topology & Fig. 3b single-scale V50/TP check).
- Exports vector .pdf and 400 DPI .png for all 5 figures, plus automated QA & annotation manifest.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/dev/shm/yby_seed0_a105_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/dev/shm/yby_seed0_a105_mpl/cache")
sys.dont_write_bytecode = True

from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import re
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
from PIL import Image

WORKSPACE_ROOT = Path("/home/yby/mstc/code/orthrus")
ORTHRUS_NEXT_ROOT = Path("/home/yby/mstc/code/orthrus-next")
OUT_DIR = WORKSPACE_ROOT / "analyses" / "paper_single_seed0_alpha105"
OUT_DIR.mkdir(parents=True, exist_ok=True)
Path("/dev/shm/yby_seed0_a105_mpl/cache").mkdir(parents=True, exist_ok=True)

AUDIT_JSON = WORKSPACE_ROOT / "analyses" / "single_seed0_audit" / "single_seed0_audit_results.json"
PLAN_A_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
BACKBONE_FORENSICS_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "backbone_tail_forensics" / "backbone_tail_forensics.json"
STEP1C_BOUNDARY_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "step1c_boundary_forensics" / "step1c_boundary_stats.json"
FORMAL_SPEC_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
SENSITIVITY_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "sensitivity_curves.json"

P21_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")
META_E3_DIR = Path(
    "/mnt/datadisk/yby/mstc/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
    "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
)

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
DATASETS = ("THEIA_E3", "THEIA_E5")
MIB_PER_GIB = 1024.0
PNG_DPI = 400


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
        "mathtext.fontset": "dejavuserif" if "Serif" in font_family else "dejavusans",
        "hatch.linewidth": 0.55,
    })


def rect_overlap(a, b) -> tuple[float, float]:
    dx = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx, dy


def renderer_qa(fig, name: str, *, forbid_gb: bool = False) -> dict[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    forbidden_hits = []
    gb_hits = []
    for item in fig.findobj(Text):
        txt = item.get_text().strip()
        if item.get_visible() and txt:
            if "accuracy" in txt.lower():
                forbidden_hits.append(txt)
            if forbid_gb and (" GB" in txt or "(GB" in txt or "GB)" in txt or txt.endswith("GB")):
                gb_hits.append(txt)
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
            if ov >= 0.08 and min(dx, dy) >= 1.5:
                collisions.append({"text_a": t1, "text_b": t2, "overlap": round(ov, 3)})
    min_pt = min((sz for _, sz, _ in texts), default=0.0)
    assert not forbidden_hits, f"{name}: Forbidden text detected: {forbidden_hits}"
    assert not gb_hits, f"{name}: Forbidden standalone GB detected: {gb_hits}"
    return {
        "figure": name,
        "text_items": len(texts),
        "minimum_font_pt": round(min_pt, 2),
        "outside_canvas": outside,
        "collisions": collisions,
        "zero_forbidden_text": len(forbidden_hits) == 0,
        "zero_standalone_gb": len(gb_hits) == 0,
        "qa_pass": (len(outside) == 0 and len(collisions) == 0 and len(forbidden_hits) == 0 and len(gb_hits) == 0),
    }


def save_figure(fig, stem: str, *, forbid_gb: bool = False) -> dict[str, Any]:
    qa = renderer_qa(fig, stem, forbid_gb=forbid_gb)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=PNG_DPI)
    plt.close(fig)
    with Image.open(png_path) as im:
        dpi_info = im.info.get("dpi", (0, 0))
        png_size = im.size
    qa["outputs"] = {
        "pdf": {"path": str(pdf_path), "bytes": pdf_path.stat().st_size},
        "png": {
            "path": str(png_path),
            "bytes": png_path.stat().st_size,
            "width_px": png_size[0],
            "height_px": png_size[1],
            "dpi": [round(float(dpi_info[0]), 2), round(float(dpi_info[1]), 2)],
        },
    }
    return qa


# =============================================================================
# FIGURE 1: Framework Architecture (Module 6 PEAK GATING: Strictly > 1.05 x VAL_max (5% margin))
# =============================================================================
def build_fig1(manifest: dict[str, Any]) -> dict[str, Any]:
    set_plot_rc("DejaVu Sans")
    W, H = 560, 456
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
    lbl(20, 437, "Offline Calibration (Fixed 5% Validation Safety Margin)", size=9.6, bold=True, align="left")
    lbl(540, 437, "TRAIN & VAL Only · Zero TEST Read", size=7.8, bold=True, align="right", color=MUTED)

    box(20, 385, 290, 40, "#FFFFFF")
    box(322, 385, 218, 40, "#FFFFFF")
    lbl(165, 415, "TRAIN", size=8.2, bold=True)
    lbl(431, 415, "VAL (Full Split)", size=8.2, bold=True)
    lbl(92, 397, "Semantic Prototypes (K=256)", size=7.3)
    lbl(238, 397, r"Template Freq $c_{\mathrm{train}}(\mathrm{tpl})$", size=7.4)
    lbl(431, 405, r"$\tau_{\mathrm{low}}$ (hourly rate = 1.0/h, $k_{\min}=30$)", size=7.1)
    lbl(431, 393, r"$\tau_{\mathrm{high}} = 1.05 \times \mathrm{VAL}_{\max}$ (5% margin)", size=7.4, bold=True, color=VERMILION)

    ax.plot([10, 550], [360, 360], color=BORDER, linewidth=1.25, linestyle=(0, (6, 3)), zorder=3)
    lbl(16, 368, "Strict Zero-Leakage Boundary", size=8.3, bold=True, align="left")
    lbl(16, 350, "Calibration never reads TEST vocabulary, node degrees, or score distributions", size=7.2, align="left", color=MUTED)

    # Stage 1: Frontend (Modules 1 & 2)
    stage_panel(10, 118, "#F5F8FC", 1, "Cold-Start Robust\nFrontend")
    box(18, 232, 102, 34, "#FFFFFF")
    lbl(69, 255, "Raw provenance stream", size=7.1, bold=True)
    lbl(69, 242, r"$(u,\ r,\ v,\ t)$", size=8.6)

    box(18, 154, 102, 64, C_BLUE)
    lbl(69, 204, "1. Static Entity Template\nNormalization", size=6.7, bold=True)
    lbl(69, 181, "Strips high-entropy PIDs,\nephemeral ports & args", size=6.8)
    lbl(69, 162, "Reduces OOV false alerts", size=6.7, color=MUTED)

    box(18, 78, 102, 62, C_BLUE, dash=(0, (4, 2.5)))
    lbl(69, 128, "2. Cold-Start\nRegularization", size=7.2, bold=True)
    lbl(69, 111, "Training only", size=6.8, color=MUTED)
    lbl(69, 99, "node dropout = 0.25", size=6.9)
    lbl(69, 88, "history drop = 0.15", size=6.9)

    flow((69, 232), (69, 218))
    flow((69, 154), (69, 140), kind="training")
    flow((120, 186), (150, 186))
    flow((120, 109), (199, 109), (199, 156), kind="training")

    # Stage 2: MSTC Encoder (Module 3 & Auxiliary Semantic Head)
    stage_panel(142, 122, "#F3F9F9", 2, "Multi-Scale Temporal\nContext & Semantic\nRegularization")
    box(150, 156, 98, 56, C_TEAL)
    lbl(199, 202, "3. MSTC Encoder", size=8.0, bold=True)
    lbl(199, 191, "Temporal buckets [8, 8, 8]", size=6.9)
    for x, sc in zip((155, 185, 215), ("Short", "Mid", "Long")):
        box(x, 171, 28, 13, "#FFFFFF", edge="#64748B")
        lbl(x + 14, 177.5, sc, size=6.8)
    lbl(199, 163, "No Negative Sampling", size=6.9, color=MUTED)

    box(150, 220, 106, 60, C_TEAL, dash=(0, (4, 2.5)))
    lbl(203, 267, "Forward Conditional\nSemantic Head", size=7.3, bold=True)
    lbl(203, 250, r"$P(c_{\mathrm{dst}}\mid h_{\mathrm{src}}, r)$", size=8.2)
    lbl(203, 237, "Train-only regularizer", size=6.8)
    lbl(203, 227, "~5% train · 0% infer cost", size=6.8, color=MUTED)
    flow((199, 212), (199, 220), kind="training")

    # Stage 3: Verification (Modules 4, 5, 6)
    stage_panel(282, 164, "#FCF9F2", 3, "Peak-Anchored\nCo-Anomaly Verification")
    box(290, 160, 148, 60, C_AMBER)
    lbl(364, 209, "4. AsymAttr Attenuation", size=7.8, bold=True)
    lbl(364, 195, r"Subjects & unseen objects: $\gamma=1.0$", size=6.9)
    lbl(364, 183, "Familiar passive objects:", size=6.9)
    lbl(364, 170, r"$\gamma = 1/(1+\beta\ln(1+c_{\mathrm{train}}))$  ($\beta=1.0$)", size=7.1)

    box(290, 86, 148, 65, C_AMBER)
    lbl(364, 140, "5. Unsupervised Hub Isolation\n& Tight Bridging", size=7.4, bold=True)
    lbl(364, 123, r"Isolate: $\deg > 200$ or obj $c_{\mathrm{train}} > 1000$", size=6.9)
    lbl(364, 109, r"Bridge: $\deg \leq 5$, $\Delta t \leq 900\,\mathrm{s}$", size=7.0)
    lbl(364, 96, "Subject/unseen only · never alerted", size=6.8, color=MUTED)

    box(290, 28, 148, 52, C_AMBER)
    lbl(364, 69, "6. PEAK GATING", size=7.7, bold=True)
    lbl(364, 54, r"Cluster at $\tau_{\mathrm{low}}$: $|E_{\mathrm{tpl}}|\geq 2$, $|V_{\mathrm{act}}|\geq 3$", size=6.9)
    lbl(364, 39, r"Strictly $> 1.05 \times \mathrm{VAL}_{\max}$ (5% margin)", size=7.0, bold=True, color=VERMILION)

    flow((364, 160), (364, 151))
    flow((364, 86), (364, 78))
    flow((438, 53), (458, 53))

    # Output box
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

    # Frozen calibration arrows (routed cleanly inside top band above the boundary label)
    flow((92, 385), (92, 379), (271, 379), (271, 250), (256, 250), kind="frozen")
    flow((238, 385), (238, 374), (276, 374), (276, 227), (336, 227), (336, 220), kind="frozen")
    flow((452, 385), (452, 66), (438, 66), kind="frozen")

    # Legend
    for x, words, kind in (
        (16, "Online detection path", "detection"),
        (170, "Training-only path", "training"),
        (320, "Frozen offline artifact (TRAIN/VAL only)", "frozen"),
    ):
        flow((x, 10), (x + 24, 10), kind=kind)
        lbl(x + 29, 10, words, size=7.1, align="left", color=MUTED)

    manifest["fig1"] = {
        "alpha": 1.05,
        "module6_rule": "Strictly > 1.05 x VAL_max (5% margin)",
        "hub_degree_threshold": 200,
        "hub_train_count_threshold": 1000,
        "bridge_max_deg": 5,
        "window_seconds": 900,
    }
    return save_figure(fig, "fig1_framework_architecture")


# =============================================================================
# FIGURE 2: Seed 0 All-Method Symmetric Pareto Frontier (Single RTX 4090, GiB)
# =============================================================================
def build_fig2(audit: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.18), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.978, bottom=0.268, top=0.825, wspace=0.13)

    sys_styles = {
        "MSTC-PIDS": (VERMILION, "o"),
        "ORTHRUS": (SLATE, "s"),
        "VELOX": (BLUE, "^"),
        "ProvFusion": (PURPLE, "D"),
    }

    manifest["fig2"] = {}
    det_t2 = audit["baselines_seed0"]["detection_table2"]
    eff_t3 = audit["baselines_seed0"]["efficiency_table3"]
    mstc_main = audit["mstc_main_seed0"]

    for idx, (ax, ds) in enumerate(zip(axes, DATASETS)):
        m_det = mstc_main[ds]["alpha_1.05"]
        m_eff = eff_t3[ds]["MSTC_PIDS"]["standardized_gpu0_exclusive_seed0"]
        o_det = det_t2[ds]["ORTHRUS_VMO"]
        o_eff = eff_t3[ds]["ORTHRUS_VMO"]["seed0"]
        v_det = det_t2[ds]["VELOX"]
        v_eff = eff_t3[ds]["VELOX"]["seed0"]
        p_det = det_t2[ds]["ProvFusion_FP32"]
        p_eff = eff_t3[ds]["ProvFusion_FP32"]["seed0"]

        rows = [
            {
                "method": "MSTC-PIDS",
                "alloc_mib": float(m_eff["eval_alloc_mib"]),
                "resv_mib": float(m_eff["eval_resv_mib"]),
                "alloc_gib": float(m_eff["eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(m_eff["eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(m_det["mcc"]),
                "prec": float(m_det["precision"]),
                "tp": int(m_det["tp"]),
                "fp": int(m_det["fp"]),
            },
            {
                "method": "ORTHRUS",
                "alloc_mib": float(o_eff["eval_alloc_mib"]),
                "resv_mib": float(o_eff["eval_resv_mib"]),
                "alloc_gib": float(o_eff["eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(o_eff["eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(o_det["mcc"]),
                "prec": float(o_det["precision"]),
                "tp": int(o_det["tp"]),
                "fp": int(o_det["fp"]),
            },
            {
                "method": "VELOX",
                "alloc_mib": float(v_eff["eval_alloc_mib"]),
                "resv_mib": float(v_eff["eval_resv_mib"]),
                "alloc_gib": float(v_eff["eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(v_eff["eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(v_det["mcc"]),
                "prec": float(v_det["precision"]),
                "tp": int(v_det["tp"]),
                "fp": int(v_det["fp"]),
            },
            {
                "method": "ProvFusion",
                "alloc_mib": float(p_eff["overall_eval_alloc_mib"]),
                "resv_mib": float(p_eff["overall_eval_resv_mib"]),
                "alloc_gib": float(p_eff["overall_eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(p_eff["overall_eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(p_det["mcc"]),
                "prec": float(p_det["precision"]),
                "tp": int(p_det["tp"]),
                "fp": int(p_det["fp"]),
            },
        ]
        by_name = {r["method"]: r for r in rows}

        # Compute exact nondominated Pareto frontier (min Alloc GiB, max MCC)
        def dominates(a, b):
            return a["alloc_gib"] <= b["alloc_gib"] and a["mcc"] >= b["mcc"] and (a["alloc_gib"] < b["alloc_gib"] or a["mcc"] > b["mcc"])

        frontier = sorted([r for r in rows if not any(dominates(o, r) for o in rows)], key=lambda x: x["alloc_gib"])
        assert [r["method"] for r in frontier] == ["MSTC-PIDS", "ProvFusion"], f"Unexpected frontier on {ds}: {frontier}"

        manifest["fig2"][ds] = {
            "frontier": [r["method"] for r in frontier],
            "points": {
                r["method"]: {
                    "alloc_gib_2dp": f"{r['alloc_gib']:.2f}",
                    "resv_gib_2dp": f"{r['resv_gib']:.2f}",
                    "mcc_4dp": f"{0.0 if abs(r['mcc']) < 5e-5 else r['mcc']:.4f}",
                    "prec_pct_1dp": f"{r['prec']*100:.1f}%",
                    "mcc_exact": r["mcc"],
                }
                for r in rows
            },
        }

        ax.set_title(r"$\bf{(" + "ab"[idx] + ")}$  " + ds.replace("_", " "), loc="left", pad=6)
        ax.set_xscale("log")
        ax.set_xlim(0.55, 29.0)
        ax.set_ylim(-0.04, 0.86)
        ax.set_xticks([0.6, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0])
        ax.set_xticklabels(["0.6", "1", "2", "4", "8", "16", "24"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(axis="both", color="#E2E8F0", linewidth=0.5)
        ax.axhline(0.0, color="#94A3B8", linewidth=0.6, zorder=1)
        if idx == 0:
            ax.set_ylabel("Node-Level Detection MCC (Seed 0)")

        # RTX 4090 24 GiB ceiling
        ax.axvline(24.0, color=RED_WARN, linestyle="--", linewidth=1.0, zorder=2)
        ax.axvspan(24.0, 29.0, color="#FEE2E2", alpha=0.42, zorder=0)
        ax.text(22.6, 0.825, "RTX 4090\n24 GiB", ha="right", va="top", fontsize=6.7, color=RED_WARN, weight="bold")

        # Pareto frontier dotted line
        ax.plot(
            [r["alloc_gib"] for r in frontier],
            [r["mcc"] for r in frontier],
            linestyle=":", color="#64748B", linewidth=1.2, zorder=2,
        )

        # Single solid Seed 0 marker per system (no open markers, no Best/Mean stems)
        for r in rows:
            name = r["method"]
            col, mk = sys_styles[name]
            x_gib, y_mcc = r["alloc_gib"], r["mcc"]
            if name == "MSTC-PIDS":
                ax.scatter(
                    [x_gib], [y_mcc], s=135, marker=mk,
                    facecolor=mpl.colors.to_rgba(col, 0.16), edgecolor=col,
                    linewidths=0.95, zorder=3,
                )
            ax.scatter([x_gib], [y_mcc], s=54 if name == "MSTC-PIDS" else 44, marker=mk, color=col, zorder=5)

        m, o, v, p = by_name["MSTC-PIDS"], by_name["ORTHRUS"], by_name["VELOX"], by_name["ProvFusion"]
        v_mcc_str = "0.0000" if abs(v["mcc"]) < 5e-5 else f"{v['mcc']:.4f}"

        if idx == 0:  # THEIA_E3
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['alloc_gib']:.2f} GiB Alloc ({m['resv_gib']:.2f} Resv)\n"
                f"MCC {m['mcc']:.4f} · Prec {m['prec']*100:.1f}%",
                xy=(m["alloc_gib"], m["mcc"]), xytext=(0.59, 0.665),
                fontsize=6.2, color=VERMILION, weight="bold", ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.78},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"ORTHRUS\n{o['alloc_gib']:.2f} GiB ({o['resv_gib']:.2f} Resv)\nMCC {o['mcc']:.4f}",
                xy=(o["alloc_gib"], o["mcc"]), xytext=(1.22, 0.235),
                fontsize=6.15, color=SLATE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"VELOX\n{v['alloc_gib']:.2f} GiB ({v['resv_gib']:.2f} Resv)\nMCC {v_mcc_str}",
                xy=(v["alloc_gib"], v["mcc"]), xytext=(21.5, 0.135),
                fontsize=6.15, color=BLUE, ha="right", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{p['alloc_gib']:.2f} GiB Alloc ({p['resv_gib']:.2f} Resv)\n"
                f"MCC {p['mcc']:.4f} · Prec {p['prec']*100:.1f}%",
                xy=(p["alloc_gib"], p["mcc"]), xytext=(21.5, 0.560),
                fontsize=6.15, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
        else:  # THEIA_E5
            pct_lower = (1.0 - m["alloc_mib"] / p["alloc_mib"]) * 100.0
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['alloc_gib']:.2f} GiB Alloc ({m['resv_gib']:.2f} Resv)\n"
                f"MCC {m['mcc']:.4f} · Prec {m['prec']*100:.1f}%\n"
                f"{pct_lower:.1f}% lower Alloc vs. ProvFusion",
                xy=(m["alloc_gib"], m["mcc"]), xytext=(0.59, 0.615),
                fontsize=6.05, color=VERMILION, weight="bold", ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.78},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"VELOX\n{v['alloc_gib']:.2f} GiB ({v['resv_gib']:.2f} Resv)\nMCC {v_mcc_str}",
                xy=(v["alloc_gib"], v["mcc"]), xytext=(1.65, 0.365),
                fontsize=6.1, color=BLUE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65, "relpos": (0.18, 0.0)},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ORTHRUS\n{o['alloc_gib']:.2f} GiB ({o['resv_gib']:.2f} Resv)\nMCC {o['mcc']:.4f}",
                xy=(o["alloc_gib"], o["mcc"]), xytext=(19.0, 0.160),
                fontsize=6.1, color=SLATE, ha="right", va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{p['alloc_gib']:.2f} GiB Alloc ({p['resv_gib']:.2f} Resv)\n"
                f"MCC {p['mcc']:.4f} · Prec {p['prec']*100:.1f}%",
                xy=(p["alloc_gib"], p["mcc"]), xytext=(21.8, 0.615),
                fontsize=6.1, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70,
                            "relpos": (0.95, 0.0), "connectionstyle": "arc3,rad=-0.22"},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )

    fig.text(0.53, 0.168, "Reported Peak GPU Memory Allocated (GiB, log scale; 1 GiB = 1,024 MiB)", ha="center", fontsize=8.0)
    legend_handles = [
        Line2D([], [], marker="o", color=VERMILION, linestyle="none", markersize=5.5, label=r"MSTC-PIDS (Ours, $\alpha=1.05$)"),
        Line2D([], [], marker="s", color=SLATE, linestyle="none", markersize=5.0, label="ORTHRUS"),
        Line2D([], [], marker="^", color=BLUE, linestyle="none", markersize=5.2, label="VELOX"),
        Line2D([], [], marker="D", color=PURPLE, linestyle="none", markersize=5.0, label="ProvFusion (Group B FP32)"),
        Line2D([], [], linestyle=":", color="#64748B", linewidth=1.2, label="Seed 0 Pareto Frontier"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
               ncols=3, columnspacing=1.1, handletextpad=0.35, labelspacing=0.35)
    fig.text(
        0.51, 0.014,
        "Single NVIDIA RTX 4090 (24 GiB); all systems evaluated symmetrically under fixed Seed 0 (Protocol 1 train_only).\n"
        "Dotted lines connect nondominated configurations by Seed 0 MCC and reported peak Allocated GPU memory.\n"
        "MSTC-PIDS, ORTHRUS, and VELOX report post-reset evaluation-stage peaks; ProvFusion reports its post-MAE-reset window peak\n"
        "(embedding extraction, LP train/infer, kNN, and aggregation), which also equals its overall peak.",
        ha="center", va="bottom", fontsize=5.85, color="#475569", linespacing=1.30,
    )
    return save_figure(fig, "fig2_pareto_efficiency", forbid_gb=True)


# =============================================================================
# FIGURE 3: Encoder Synergy & Counterfactual Gating (Primary 1.05x solid, 1.00x dashed)
# =============================================================================
def build_fig3(audit: dict[str, Any], plan_a_tables: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    t5 = audit["table5_backbones_seed0"]
    e5_mstc_sweep = audit["mstc_main_seed0"]["THEIA_E5"]["alpha_sweep"]
    e5_cf_pa = plan_a_tables["table4_encoder_synergy"]["THEIA_E5"]

    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    ax = fig.add_axes([0.105, 0.60, 0.865, 0.295])
    ax.set_title(r"$\bf{(a)}$  GT-containing candidate subgraphs (Seed 0, primary gate $\alpha = 1.05\times\mathrm{VAL}_{\max}$)", loc="left", pad=6)

    manifest["fig3"] = {"panel_a": {}, "panel_b_e5": {}}
    offsets = np.array([-0.19, 0.19])
    x = np.arange(len(BACKBONES))

    for i, d in enumerate(DATASETS):
        manifest["fig3"]["panel_a"][d] = {}
        for center, b in zip(x + offsets[i], BACKBONES):
            row = t5[d][b]
            diag = row["tail_diagnostics"]
            ratio = diag["best_gt_subgraph_peak_over_val_max"]
            p999 = float(diag["val_p999"])
            auroc = float(row["ours_alpha_1.05"]["auroc"])
            col = COLORS[b]
            manifest["fig3"]["panel_a"][d][b] = {
                "ratio_3dp": f"{ratio:.3f}" if ratio is not None else None,
                "auroc_3dp": f"{auroc:.3f}",
                "val_p999_1dp": f"{p999:.1f}",
                "tp_105": row["ours_alpha_1.05"]["tp"],
                "fp_105": row["ours_alpha_1.05"]["fp"],
            }
            if ratio is not None:
                ratio_f = float(ratio)
                ax.bar(center, ratio_f, width=0.33, color=mpl.colors.to_rgba(col, 0.22 if i else 0.72),
                       edgecolor=col, hatch="////" if i else "", linewidth=0.85)
                if 0.90 <= ratio_f < 1.00:
                    ax.text(center, ratio_f - 0.075, f"{ratio_f:.3f}×", ha="center", va="center",
                            fontsize=6.6, weight="bold", color="#1E293B",
                            bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.4})
                else:
                    ax.text(center, ratio_f + 0.035, f"{ratio_f:.3f}×", ha="center", va="bottom",
                            fontsize=6.7, weight="bold" if b == "MSTC" else "normal", color=col)
                ax.text(center, ratio_f * 0.48, f"AUC {auroc:.3f}\np99.9={p999:.1f}",
                        ha="center", va="center", fontsize=6.1,
                        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.4})
            else:
                ax.text(center, 0.28, "No GT\nSubgraph\n(C2 collapse)", ha="center", va="center",
                        fontsize=6.1, color=col, weight="bold")
                ax.text(center, 0.08, f"AUC {auroc:.3f}", ha="center", va="center", fontsize=5.9, color="#475569")

    # 1.05x solid primary gate + 1.00x dashed zero-margin reference
    ax.axhline(1.05, color=VERMILION, linestyle="-", linewidth=1.35, zorder=2)
    ax.axhline(1.00, color="#64748B", linestyle="--", linewidth=0.90, zorder=1)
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
        Line2D([], [], linestyle="-", color=VERMILION, lw=1.35, label="Primary Gate (1.05×)"),
        Line2D([], [], linestyle="--", color="#64748B", lw=0.90, label="Zero-Margin Ref (1.00×)"),
    ], loc="upper left", bbox_to_anchor=(-0.01, 1.29), ncols=4, columnspacing=0.80, handlelength=1.35, handletextpad=0.35, fontsize=7.0)

    # Panel (b): THEIA_E5 counterfactual gating (highlight moved to PA 1.05 Primary!)
    cf_rules = [
        ("alpha_0.90", "PA alpha=0.90", "PA\n0.90"),
        ("alpha_0.95", "PA alpha=0.95", "PA\n0.95"),
        ("alpha_1.00", "PA alpha=1.00", "PA\n1.00"),
        ("alpha_1.05", "PA alpha=1.05", "PA 1.05\n(Primary)"),
        ("val_top2_1.00", "RobustPA_VAL_Top2 (1.00)", "val_top2\n(1.00)"),
        ("val_top3_1.00", "RobustPA_VAL_Top3 (1.00)", "val_top3\n(1.00)"),
    ]
    scores_ax = fig.add_axes([0.145, 0.345, 0.825, 0.155])
    rows_ax = fig.add_axes([0.145, 0.165, 0.825, 0.148], sharex=scores_ax)
    pos = np.arange(len(cf_rules))
    scores_ax.set_title(r"$\bf{(b)}$  THEIA_E5 counterfactual gating (all 3 single-scale GNNs stay TP = 0 across every rule)", loc="left", pad=5)

    # Highlight PA 1.05 (Primary) at x = 3
    scores_ax.axvspan(2.62, 3.38, color="#FFF1EB", zorder=0)
    rows_ax.axvspan(2.62, 3.38, color="#FFF1EB", zorder=0)

    mstc_precs = [float(e5_mstc_sweep[ak]["precision"]) for ak, _, _ in cf_rules]
    mstc_mccs = [float(e5_mstc_sweep[ak]["mcc"]) for ak, _, _ in cf_rules]
    scores_ax.plot(pos, mstc_precs, marker="o", linestyle="-", color=VERMILION, linewidth=1.2, markersize=4.4, label="MSTC Precision", zorder=3)
    scores_ax.plot(pos, mstc_mccs, marker="D", linestyle="--", color=BLUE, linewidth=1.2, markersize=4.4, label="MSTC MCC", zorder=3)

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
        for i, (_, pa_key, _) in enumerate(cf_rules):
            tp_v = int(e5_cf_pa[b]["counterfactual_gating"][pa_key]["tp"])
            assert tp_v == 0
            rows_ax.text(i, y_row, str(tp_v), color=COLORS[b], ha="center", va="center", fontsize=7.5)
    rows_ax.text(name_x, 0, "VAL 50/50 FP*", va="center", fontsize=7.1, weight="bold")
    for i, (ak, pa_key, lbl_txt) in enumerate(cf_rules):
        v50_mstc = int(e5_mstc_sweep[ak]["val_50_50_fp"])
        v50_ss = [int(e5_cf_pa[b]["counterfactual_gating"][pa_key]["val_50_50_fp"]) for b in BACKBONES[:-1]]
        all_v50 = v50_ss + [v50_mstc]
        assert all(v == 0 for v in all_v50)
        rows_ax.text(i, 0, "0", ha="center", va="center", fontsize=7.5)
        manifest["fig3"]["panel_b_e5"][ak] = {
            "mstc_prec": round(mstc_precs[i], 6),
            "mstc_mcc": round(mstc_mccs[i], 6),
            "single_scale_tps": [0, 0, 0],
            "val_50_50_fp": 0,
        }

    rows_ax.set_xlim(-2.50, 5.5)
    rows_ax.set_ylim(-0.55, 3.55)
    for yy in (0.5, 1.5, 2.5, 3.5):
        rows_ax.axhline(yy, color="#E2E8F0", linewidth=0.5)
    rows_ax.set_yticks([])
    rows_ax.set_xticks(pos)
    rows_ax.set_xticklabels([lb for _, _, lb in cf_rules])
    rows_ax.spines["left"].set_visible(False)
    scores_ax.set_xlim(rows_ax.get_xlim())
    fig.text(0.105, 0.045, "* Held-out VAL 50/50 FP nodes across all 4 backbones. Protocol 1 (train_only), Seed 0.", fontsize=6.8, color="#475569")

    return save_figure(fig, "fig3_tail_forensics")


# =============================================================================
# FIGURE 4: Ablation + Hub/Bridge Plateaus + Seed 0 Dual-Y Alpha Sensitivity
# =============================================================================
def build_fig4(audit: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    t4 = audit["table4_ablation_seed0"]
    t6 = audit["table6_sensitivity_seed0"]
    mstc_main = audit["mstc_main_seed0"]

    fig = plt.figure(figsize=(7.4, 6.05), facecolor="white")
    ax_a = fig.add_axes([0.085, 0.580, 0.40, 0.310])
    ax_b = fig.add_axes([0.555, 0.580, 0.40, 0.310])
    ax_c1 = fig.add_axes([0.085, 0.148, 0.215, 0.295])
    ax_c2 = fig.add_axes([0.345, 0.148, 0.175, 0.295])
    ax_d = fig.add_axes([0.605, 0.148, 0.325, 0.295])

    abl_labels = {
        "Full Framework (Ours)": "Full\n(α=1.05)",
        "w/o Norm & Cold-Drop": "w/o Norm\n& Drop",
        "w/o SemHead": "w/o\nSemHead",
        "w/o AsymAttr": "w/o\nAsymAttr",
        "w/o CoSubgraph (VMaxOnly)": "w/o\nCoSubg.",
    }
    abl_order = list(abl_labels.keys())
    manifest["fig4"] = {"ablation_a105": {}, "hub_a105": {}, "bridge_a105": {}, "alpha_seed0": {}}

    # Panels (a) and (b): Seed 0, alpha = 1.05 LOO ablation
    for ax, ds, letter in ((ax_a, "THEIA_E3", "a"), (ax_b, "THEIA_E5", "b")):
        ax.set_title(r"$\bf{(" + letter + ")}$  " + f"{ds} ablation (Seed 0, α=1.05)", loc="left", pad=6)
        loo = t4[ds]["leave_one_out"]
        manifest["fig4"]["ablation_a105"][ds] = {}
        xs = np.arange(len(abl_order))
        w = 0.36
        for xi, vkey in enumerate(abl_order):
            m = loo[vkey]["alpha_1.05"]
            manifest["fig4"]["ablation_a105"][ds][vkey] = {
                "mcc_2dp": f"{0.0 if (m['mcc'] is not None and abs(m['mcc']) < 1e-3) else m['mcc']:.2f}" if m["mcc"] is not None else "N/A",
                "prec_2dp": f"{m['precision']:.2f}" if m["precision"] is not None else "N/A",
                "tp": m["tp"], "fp": m["fp"],
            }
            for i, (mfield, col_hex, hatch) in enumerate((
                ("mcc", BLUE, ""),
                ("precision", ORANGE, "///"),
            )):
                val = m[mfield]
                cx = xi + (-w / 2 if i == 0 else w / 2)
                if val is not None:
                    vf = float(val)
                    vf_disp = 0.0 if abs(vf) < 1e-3 else vf
                    ax.bar(cx, max(vf, 0.0), width=w * 0.92,
                           color=mpl.colors.to_rgba(col_hex, 0.65 if i == 0 else 0.28),
                           edgecolor=col_hex, hatch=hatch, linewidth=0.75)
                    ax.text(cx, max(vf, 0.0) + 0.025, f"{vf_disp:.2f}", ha="center", va="bottom",
                            fontsize=6.2, weight="bold" if (vkey == "Full Framework (Ours)") else "normal")
                else:
                    ax.text(cx, 0.025, "N/A", ha="center", va="bottom", fontsize=6.0, color="#64748B")
        ax.axhline(0.0, color="#64748B", linewidth=0.6)
        ax.set_xlim(-0.55, 4.55)
        ax.set_ylim(-0.02, 1.16)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticks(xs)
        ax.set_xticklabels([abl_labels[v] for v in abl_order], fontsize=6.6)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.5)
        if letter == "a":
            ax.set_ylabel("Score (Seed 0)")
        else:
            ax.tick_params(axis="y", labelleft=False)

    fig.legend(handles=[
        Patch(facecolor=mpl.colors.to_rgba(BLUE, 0.65), edgecolor=BLUE, label="MCC"),
        Patch(facecolor=mpl.colors.to_rgba(ORANGE, 0.28), edgecolor=ORANGE, hatch="///", label="Precision"),
    ], loc="upper center", bbox_to_anchor=(0.52, 0.976), ncols=2, handlelength=1.8)

    # Panel (c1): hub_degree_threshold at Seed 0, alpha=1.05
    ax_c1.set_title(r"$\bf{(c_1)}$  Hub threshold ($\tau_{\mathrm{deg}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c1.axvspan(180, 220, color="#E6F4EE", zorder=0)
    ax_c1.axvline(200, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        hrows = t6["hub_sweep"][ds]
        xs_h = [r["hub_degree_threshold"] for r in hrows]
        ys_h = [float(r["alpha_1.05"]["mcc"]) for r in hrows]
        manifest["fig4"]["hub_a105"][ds] = dict(zip(xs_h, [round(y, 6) for y in ys_h]))
        ax_c1.plot(xs_h, ys_h, color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.15, label=ds[-2:])
    ax_c1.set_xlabel(r"$\tau_{\mathrm{deg}}$", fontsize=7.5)
    ax_c1.set_ylabel("MCC (Seed 0, α=1.05)", fontsize=7.3)
    ax_c1.set_ylim(0.0, 0.44)
    ax_c1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c1.set_xticks([80, 200, 300, 500])
    ax_c1.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c1.text(208, 0.045, "Def. 200\n[180–220]", fontsize=5.9, color="#334155")
    ax_c1.legend(loc="lower left", fontsize=6.4, handlelength=1.4)

    # Panel (c2): bridge_max_deg at Seed 0, alpha=1.05
    ax_c2.set_title(r"$\bf{(c_2)}$  Bridge deg ($d_{\mathrm{br}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c2.axvspan(2.7, 53.0, color="#E6F4EE", zorder=0)
    ax_c2.axvline(5, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        brows = t6["bridge_sweep"][ds]
        xs_b = [r["bridge_max_deg"] for r in brows]
        ys_b = [float(r["alpha_1.05"]["mcc"]) for r in brows]
        manifest["fig4"]["bridge_a105"][ds] = dict(zip(xs_b, [round(y, 6) for y in ys_b]))
        ax_c2.plot(xs_b, ys_b, color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.15)
    ax_c2.set_xscale("log")
    ax_c2.set_xlabel(r"$d_{\mathrm{bridge}}$ (log)", fontsize=7.5)
    ax_c2.set_ylim(0.0, 0.44)
    ax_c2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_xticks([2, 3, 5, 10, 20, 50])
    ax_c2.set_xticklabels(["2", "3", "5", "10", "20", "50"])
    ax_c2.xaxis.set_minor_locator(NullLocator())
    ax_c2.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c2.text(5.8, 0.045, "Def. 5\n[3–50] flat", fontsize=5.9, color="#334155")

    # Panel (d): Seed 0 alpha sweep [0.90..1.15] & val_top2 (Dual-Y: MCC & Precision)
    ax_d.set_title(r"$\bf{(d)}$  $\alpha$ sweep (Seed 0) & $\mathrm{val\_top2}$", loc="left", pad=5, fontsize=8.0)
    ax_d_r = ax_d.twinx()
    ax_d_r.spines["top"].set_visible(False)
    ax_d_r.spines["right"].set_visible(True)
    ax_d_r.spines["right"].set_linewidth(0.7)
    ax_d_r.spines["right"].set_color(VERMILION)

    alpha_list = [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15]
    x_alpha = np.arange(len(alpha_list), dtype=float)
    x_top2 = float(len(alpha_list) + 0.35)

    # Primary solid line at alpha = 1.05 (index 4); zero-margin dashed ref at alpha = 1.00 (index 2)
    ax_d.axvline(4.0, color=VERMILION, linestyle="-", linewidth=1.2, alpha=0.90, zorder=1)
    ax_d.axvline(2.0, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)
    ax_d.axvline(len(alpha_list) - 0.32, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)

    for ds, mcc_col, prec_col, mk in (
        ("THEIA_E3", BLUE, VERMILION, "o"),
        ("THEIA_E5", GREEN, ORANGE, "s"),
    ):
        sw = mstc_main[ds]["alpha_sweep"]
        mccs = [0.0 if sw[f"alpha_{a:.2f}"]["mcc"] is None else float(sw[f"alpha_{a:.2f}"]["mcc"]) for a in alpha_list]
        precs = [0.0 if sw[f"alpha_{a:.2f}"]["precision"] is None else float(sw[f"alpha_{a:.2f}"]["precision"]) for a in alpha_list]
        t2 = sw["val_top2_1.05"]
        t2_mcc = float(t2["mcc"])
        t2_prec = float(t2["precision"])
        manifest["fig4"]["alpha_seed0"][ds] = {
            **{f"{a:.2f}": {"mcc": round(m, 6), "prec": round(p, 6)} for a, m, p in zip(alpha_list, mccs, precs)},
            "val_top2_1.05": {"mcc": round(t2_mcc, 6), "prec": round(t2_prec, 6)},
        }
        ax_d.plot(x_alpha, mccs, color=mcc_col, marker=mk, markersize=3.4, linestyle="-", lw=1.15,
                  label=f"{ds[-2:]} MCC", zorder=4)
        ax_d_r.plot(x_alpha, precs, color=prec_col, marker=mk, markerfacecolor="white", markersize=3.4,
                    linestyle="--", lw=1.0, label=f"{ds[-2:]} Prec", zorder=3)
        ax_d.scatter([x_top2], [t2_mcc], color=mcc_col, marker="D", s=26, zorder=5)
        ax_d_r.scatter([x_top2], [t2_prec], facecolor="white", edgecolor=prec_col,
                       marker="D", s=26, linewidths=1.1, zorder=5)

    ax_d.set_ylim(-0.02, 0.455)
    ax_d.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_d.set_ylabel("Seed 0 MCC", fontsize=7.3, color=BLUE)
    ax_d.tick_params(axis="y", colors="#1E293B")

    ax_d_r.set_ylim(-0.04, 1.12)
    ax_d_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d_r.set_ylabel("Seed 0 Precision", fontsize=7.3, color=VERMILION)
    ax_d_r.tick_params(axis="y", colors=VERMILION, labelsize=7.0)

    ax_d.set_xlim(-0.4, x_top2 + 0.55)
    ax_d.set_xticks([0, 1, 2, 4, 6, x_top2])
    ax_d.set_xticklabels(["0.90", "0.95", "1.00", "1.05*", "1.10", "top2"], fontsize=6.4)
    ax_d.set_xlabel(r"Anchor ($\alpha \times \mathrm{VAL}_{\max}$ / $1.05\times\mathrm{val\_top2}$)", fontsize=7.0)
    ax_d.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_d.text(1.88, 0.425, "Ref 1.00", fontsize=5.8, color="#64748B", ha="right")
    ax_d.text(4.15, 0.425, "Primary", fontsize=6.1, color=VERMILION, weight="bold", ha="left")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_r.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.76, 0.022),
               ncols=2, fontsize=6.4, handlelength=1.4, columnspacing=0.9, labelspacing=0.2)
    fig.text(0.085, 0.030, "All sensitivity points yield VAL 50/50 FP = 0 on E3 & E5 (Seed 0).\n*Primary (α=1.05, 5% margin); dashed = Zero-Margin Ref (1.00); diamonds = 1.05×val_top2.",
             fontsize=6.2, color="#475569")

    return save_figure(fig, "fig4_ablation_and_sensitivity")


# =============================================================================
# FIGURE 5: Case Study Attack Micro-Subgraphs (Seed 0 @ alpha = 1.05)
# =============================================================================
@dataclass(frozen=True)
class F5Node:
    nid: int
    template: str
    gt: bool
    asym: float
    gamma: float

    @property
    def kind(self):
        return self.template.split(":", 1)[0]

    @property
    def body(self):
        return self.template.split(":", 1)[1]

    @property
    def label(self):
        if self.kind == "subject":
            parts = self.body.split()
            if "-c" in parts:
                index = parts.index("-c")
                return f"{PurePosixPath(parts[index - 1]).name} -c {parts[index + 1]}"
            return PurePosixPath(parts[0]).name
        if self.kind == "netflow":
            host, port = re.fullmatch(r"ip_pub_(\d+_\d+):port_(\d+)", self.body.split("->")[-1]).groups()
            return f"{host.replace('_', '.')}:{port}"
        path = PurePosixPath(self.body)
        if path.parent.name == "native-messaging-hosts":
            return f"file:…/{path.name}"
        return self.template


@dataclass(frozen=True)
class F5Event:
    src: int
    dst: int
    relation: str
    raw: float
    index: int

    @property
    def pair(self):
        return frozenset((self.src, self.dst))


def build_fig5(audit: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    # Read-only import from orthrus-next/src (bytecode disabled) for config rel2id/edge_reversed & CoAnomalyDetector
    if str(ORTHRUS_NEXT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ORTHRUS_NEXT_ROOT / "src"))
    from config import edge_reversed, rel2id

    evidence = json.loads(BACKBONE_FORENSICS_JSON.read_text(encoding="utf-8"))
    runs_by = {(r["dataset"], r["backbone"]): r for r in evidence["task1_pipeline_audit"]["runs"]}
    tails_by = {(r["dataset"], r["backbone"]): r for r in evidence["task2_tail_sharpness"]["table1_rows"]}
    details_by = {(r["dataset"], r["backbone"]): r for r in evidence["task2_tail_sharpness"]["gt_details"]}
    spec = json.loads(FORMAL_SPEC_JSON.read_text(encoding="utf-8"))
    boundary = json.loads(STEP1C_BOUNDARY_JSON.read_text(encoding="utf-8"))

    def make_event(src, dst, idx, rel_idx, raw):
        relation = rel2id[int(rel_idx) + 1]
        if relation in edge_reversed:
            src, dst = dst, src
        return F5Event(int(src), int(dst), relation.removeprefix("EVENT_"), float(raw), int(idx))

    # --- E3 gtcache cluster directly from audit JSON + E3 test_event_scores.npz ---
    e3_case = audit["fig5_case_study_seed0"]["THEIA_E3"]
    e3_main = audit["mstc_main_seed0"]["THEIA_E3"]["alpha_1.05"]
    e3_val_max = float(e3_case["val_max_asym"])
    # Rank 2 in alerted_subgraphs_alpha_1.05 is the 12 GT / 2 benign gtcache cluster
    gtcache_sg = [sg for sg in e3_case["alerted_subgraphs_alpha_1.05"] if sg["n_gt"] == 12 and sg["n_benign_fp"] == 2][0]
    e3_nodes = {
        int(n["node_id"]): F5Node(int(n["node_id"]), n["template"], bool(n["is_gt"]), float(n["asym_max"]), float(n["gamma"]))
        for n in gtcache_sg["nodes"]
    }
    e3_run_dir = P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122"
    with np.load(P21_ROOT / "features_cache" / "THEIA_E3" / "compact_test.npz") as tcmp:
        e3_src = tcmp["src"].astype(np.int64)
        e3_dst = tcmp["dst"].astype(np.int64)
        e3_t = tcmp["t"].astype(np.int64)
    rows = np.flatnonzero(
        (e3_t >= int(gtcache_sg["start_ts"])) & (e3_t <= int(gtcache_sg["end_ts"]))
        & np.isin(e3_src, tuple(e3_nodes)) & np.isin(e3_dst, tuple(e3_nodes))
    )
    with np.load(e3_run_dir / "test_eval" / "test_event_scores.npz") as raw:
        e3_rels = raw["edge_type_index"][rows]
        e3_lt = raw["loss_type"][rows].astype(np.float64)

    events_by_pair: dict[frozenset[int], list[F5Event]] = {}
    events_by_time: dict[tuple[int, int, int], F5Event] = {}
    for row_i, rel_i, score_i in zip(rows.tolist(), e3_rels.tolist(), e3_lt.tolist()):
        rec = make_event(e3_src[row_i], e3_dst[row_i], row_i, rel_i, score_i)
        events_by_pair.setdefault(rec.pair, []).append(rec)
        events_by_time[(int(e3_src[row_i]), int(e3_dst[row_i]), int(e3_t[row_i]))] = rec

    seeds = {}
    for edge in gtcache_sg["top_unique_edges"]:
        pair = frozenset(edge["pair"])
        if pair <= e3_nodes.keys():
            rec = events_by_time[(int(edge["src"]), int(edge["dst"]), int(edge["t"]))]
            assert math.isclose(rec.raw, float(edge["max_raw_score"]), abs_tol=1e-5)
            seeds[pair] = rec

    peak = max(e3_nodes.values(), key=lambda n: n.asym)
    group = next(n for n in e3_nodes.values() if not n.gt and n.kind == "file" and frozenset((peak.nid, n.nid)) in seeds)
    entry = next(n for n in e3_nodes.values() if n.kind == "file" and n.label.endswith("/pass_mgr"))
    shell = next(n for n in e3_nodes.values() if n.kind == "subject" and "-c" in n.label)
    binary = next(n for n in e3_nodes.values() if n.kind == "file" and frozenset((n.nid, shell.nid)) in seeds)
    peers = [n for n in e3_nodes.values() if n.kind == "subject" and frozenset((n.nid, entry.nid)) in seeds]
    firefox = next(n for n in peers if n.gt)
    benign = next(n for n in peers if not n.gt)
    relay = next(
        n for n in e3_nodes.values()
        if n.template == firefox.template
        and frozenset((entry.nid, n.nid)) in events_by_pair
        and frozenset((binary.nid, n.nid)) in events_by_pair
    )
    flow = next(n for n in e3_nodes.values() if n.kind == "netflow" and frozenset((relay.nid, n.nid)) in seeds)

    e3_positions = [
        (firefox, 13, 68), (entry, 50, 68), (benign, 87, 68),
        (flow, 13, 49), (relay, 50, 49), (binary, 87, 49),
        (group, 13, 30), (peak, 50, 30), (shell, 87, 30),
    ]
    e3_solid = [
        seeds[frozenset((firefox.nid, entry.nid))],
        seeds[frozenset((benign.nid, entry.nid))],
        seeds[frozenset((relay.nid, flow.nid))],
        seeds[frozenset((shell.nid, binary.nid))],
        seeds[frozenset((peak.nid, group.nid))],
    ]
    e3_bridges = [
        max(events_by_pair[frozenset((relay.nid, entry.nid))], key=lambda x: x.raw),
        max(events_by_pair[frozenset((relay.nid, binary.nid))], key=lambda x: x.raw),
        max(events_by_pair[frozenset((shell.nid, peak.nid))], key=lambda x: x.raw),
    ]
    gt_comp = next(
        r for r in details_by[("THEIA_E3", "GraphTransformer")]["best_gt_subgraph"]["all_gt_active_nodes"]
        if r["node_id"] == peak.nid and r["template"] == peak.template
    )

    # --- E5 cluster directly from audit JSON + E5 test_event_scores.npz ---
    e5_case = audit["fig5_case_study_seed0"]["THEIA_E5"]
    e5_main = audit["mstc_main_seed0"]["THEIA_E5"]["alpha_1.05"]
    e5_val_max = float(e5_case["val_max_asym"])
    e5_tau_ev = float(e5_case["tau_ev"])
    e5_sg = e5_case["alerted_subgraphs_alpha_1.05"][0]
    e5_nodes = {
        int(n["node_id"]): F5Node(int(n["node_id"]), n["template"], bool(n["is_gt"]), float(n["asym_max"]), float(n["gamma"]))
        for n in e5_sg["nodes"]
    }
    head = spec["shared_co_anomaly_head_v2_2"]

    def read_case_events(run_dir: Path, score_ch: str, node_map: dict[int, F5Node]) -> list[F5Event]:
        with np.load(run_dir / "test_eval" / "test_event_scores.npz") as sc:
            src, dst = sc["srcnode"], sc["dstnode"]
            r_idx = np.flatnonzero(np.isin(src, tuple(node_map)) & np.isin(dst, tuple(node_map)))
            return [
                make_event(s, d, ei, eti, lv)
                for s, d, ei, eti, lv in zip(
                    src[r_idx], dst[r_idx], sc["event_index"][r_idx], sc["edge_type_index"][r_idx], sc[score_ch][r_idx]
                )
            ]

    def eff_score(ev: F5Event) -> float:
        if not head["edge_familiarity_damping"]:
            return ev.raw
        return ev.raw * math.sqrt(e5_nodes[ev.src].gamma * e5_nodes[ev.dst].gamma)

    def tpl_pair(ev: F5Event):
        return frozenset((e5_nodes[ev.src].template, e5_nodes[ev.dst].template))

    e5_events = read_case_events(P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122", "loss_type", e5_nodes)
    reps: dict[Any, list[F5Event]] = {}
    for edge in boundary["task_b_e5_ladder"]["sim_attack"]["node_pair_edges"]:
        pair = frozenset((int(edge["u"]), int(edge["v"])))
        best_ev = max((e for e in e5_events if e.pair == pair), key=eff_score)
        assert math.isclose(eff_score(best_ev), float(edge["max_edge_eff"]), abs_tol=5e-6)
        reps.setdefault(tpl_pair(best_ev), []).append(best_ev)
    payload_ev, download_ev = (max(rep_list, key=eff_score) for rep_list in reps.values())
    if e5_nodes[payload_ev.dst].kind != "file":
        payload_ev, download_ev = download_ev, payload_ev
    support_ev = next(e for e in reps[tpl_pair(download_ev)] if e != download_ev)
    payload_sc, c2_sc, support_sc = eff_score(payload_ev), eff_score(download_ev), eff_score(support_ev)

    e5_comparisons = []
    for bname in ("GraphSAGE", "GraphTransformer"):
        brun = runs_by[("THEIA_E5", bname)]
        btail = tails_by[("THEIA_E5", bname)]
        b_ev = read_case_events(Path(brun["run_dir"]), brun["score_channel"], e5_nodes)
        c2_b = next(e for e in b_ev if (e.index, e.src, e.dst, e.relation) == (download_ev.index, download_ev.src, download_ev.dst, download_ev.relation))
        surv = [e for e in b_ev if eff_score(e) > float(brun["tau_ev"])]
        s_nodes = {nid for e in surv for nid in e.pair}
        s_tpls = {tpl_pair(e) for e in surv}
        e5_comparisons.append((bname, eff_score(c2_b), float(brun["tau_ev"]), len(s_nodes), len(s_tpls), int(btail["n_gt_candidate_subgraphs"])))

    # --- Render Fig. 5 in crisp DejaVu Sans matching generate_fig5_case_study.py ---
    set_plot_rc("DejaVu Sans")
    INK = "#19262B"
    MUTED = "#536369"
    GREEN_C = "#276A50"
    RED_C = "#A24448"
    RULE = "#D5DEDB"
    VAL = r"$\mathrm{VAL}_{\max}$"
    ASYM = r"$s_{\mathrm{asym}}$"
    TAU = r"$\tau_{\mathrm{ev}}$"

    def f5_lbl(ax, x, y, value, size=10, *, color=INK, align="center", weight="normal"):
        ax.text(x, y, value, ha=align, va="center", color=color, fontsize=size, weight=weight, zorder=5)

    def f5_shape(ax, kind, x, y, gt, w=23, h=10):
        edge, fill = (GREEN_C, "#EFF7F2") if gt else (RED_C, "#FCF1F1")
        left, right, bottom, top = x - w / 2, x + w / 2, y - h / 2, y + h / 2
        style = dict(facecolor=fill, edgecolor=edge, linewidth=1.2, zorder=3)
        if kind == "netflow":
            patch = Polygon([(left, y), (x, top), (right, y), (x, bottom)], **style)
        elif kind == "file":
            fold = min(w, h) * 0.26
            patch = Polygon([(left, bottom), (right, bottom), (right, top - fold), (right - fold, top), (left, top)], **style)
            ax.plot([right - fold, right - fold, right], [top, top - fold, top - fold], color=edge, lw=0.85, zorder=4)
        else:
            patch = FancyBboxPatch((left, bottom), w, h, boxstyle=f"round,pad=0,rounding_size={min(w, h) * 0.24}", **style)
        ax.add_patch(patch)

    def f5_draw_node(ax, node: F5Node, x, y, size):
        w, h = size
        f5_shape(ax, node.kind, x, y, node.gt, w, h)
        name_size = {"file": 8.8, "netflow": 9.0, "subject": 9.5}[node.kind]
        f5_lbl(ax, x - (0.35 if node.kind == "file" else 0), y + (1.35 if node.kind == "file" else 1.25), node.label, name_size, weight="semibold")
        f5_lbl(ax, x, y - (2.30 if node.kind == "file" else 1.85), str(node.nid), 9, color=MUTED)

    def f5_arrow(ax, p, q, *, dashed=False):
        ax.add_patch(FancyArrowPatch(
            p, q, arrowstyle="-|>", mutation_scale=10, shrinkA=0, shrinkB=0,
            color="#74847D" if dashed else GREEN_C, linewidth=1.05,
            linestyle=(0, (2.5, 2.1)) if dashed else "solid", zorder=2,
        ))

    def f5_draw_event(ax, ev: F5Event, layout, dashed=False):
        x0, y0, w0, h0 = layout[ev.src]
        x1, y1, w1, h1 = layout[ev.dst]
        if y0 == y1:
            sign = 1 if x1 > x0 else -1
            f5_arrow(ax, (x0 + sign * (w0 / 2 + 0.65), y0), (x1 - sign * (w1 / 2 + 0.65), y1), dashed=dashed)
            f5_lbl(ax, (x0 + x1) / 2, y0 + 3.15, ev.relation, 7.1, color=MUTED)
        else:
            sign = 1 if y1 > y0 else -1
            f5_arrow(ax, (x0, y0 + sign * (h0 / 2 + 0.65)), (x1, y1 - sign * (h1 / 2 + 0.65)), dashed=dashed)
            f5_lbl(ax, x0 + 2, (y0 + y1) / 2, ev.relation, 7.1, color=MUTED, align="left")

    def f5_heading(ax, panel, ds_name, title, tp, fp):
        f5_lbl(ax, 0, 100, f"({panel})  {ds_name}", 14, align="left", weight="bold")
        f5_lbl(ax, 0, 91.5, title, 12.6, align="left", weight="semibold")
        f5_lbl(ax, 0, 83.3, f"MSTC precision = {tp / (tp + fp):.1%}   ·   {tp} TP / {fp} FP", 10.7, align="left", color=GREEN_C, weight="semibold")
        ax.plot([0, 100], [78.3, 78.3], color=RULE, lw=0.8)

    fig = plt.figure(figsize=(11.9, 5.45), facecolor="white")
    left = fig.add_axes([0.036, 0.145, 0.444, 0.800], xlim=(0, 100), ylim=(0, 103))
    right = fig.add_axes([0.520, 0.145, 0.444, 0.800], xlim=(0, 100), ylim=(0, 103))
    for ax in (left, right):
        ax.axis("off")

    # Panel (a) THEIA_E3
    e3_tp, e3_fp = int(e3_main["tp"]), int(e3_main["fp"])
    f5_heading(left, "a", "THEIA_E3", "Attack Micro-Subgraph Attribution", e3_tp, e3_fp)
    layout = {n.nid: (x, y, 24 if n.kind == "netflow" else 23, 15.5 if n.kind == "netflow" else 10.8) for n, x, y in e3_positions}
    for rec in e3_solid:
        f5_draw_event(left, rec, layout)
    for rec in e3_bridges:
        f5_draw_event(left, rec, layout, dashed=True)
    for node, x, y in e3_positions:
        f5_draw_node(left, node, x, y, layout[node.nid][2:])
    e3_peak_ratio = peak.asym / e3_val_max
    f5_lbl(left, 50, 19.5, f"{ASYM} = {peak.asym:.2f}  ({e3_peak_ratio:.3f}× {VAL} > 1.05× {VAL})", 11, color=GREEN_C, weight="semibold")
    f5_lbl(left, 0, 10, f"Excerpt from the gtcache alert ({gtcache_sg['n_gt']} GT / {gtcache_sg['n_benign_fp']} benign active nodes)", 9.1, color=MUTED, align="left")
    f5_lbl(left, 0, 4.3, f"GraphTransformer at the same node: {gt_comp['asym_max']:.2f}  ({gt_comp['ratio_to_val_max']:.3f}× {VAL})", 9.1, color=MUTED, align="left")

    # Panel (b) THEIA_E5
    e5_tp, e5_fp = int(e5_main["tp"]), int(e5_main["fp"])
    f5_heading(right, "b", "THEIA_E5", "Attack Micro-Subgraph & Multi-Scale Advantage", e5_tp, e5_fp)
    payload_y, c2_y = 68, 42.2
    pos_e5 = {}
    for rec, title, score_txt, y in [
        (payload_ev, f"Payload execution  ·  {payload_ev.relation}", f"{payload_sc:.2f} = {payload_sc / e5_val_max:.3f}× {VAL}", payload_y),
        (download_ev, f"Secondary C2  ·  {download_ev.relation}", f"{c2_sc:.2f} > {TAU} = {e5_tau_ev:.2f}", c2_y),
    ]:
        pos_e5[rec.src], pos_e5[rec.dst] = (14, y), (86, y)
        f5_draw_node(right, e5_nodes[rec.src], 14, y, (24, 10.8))
        tgt = e5_nodes[rec.dst]
        f5_draw_node(right, tgt, 86, y, (26, 15.5 if tgt.kind == "netflow" else 10.8))
        f5_arrow(right, (27, y), (72, y))
        f5_lbl(right, 49.5, y + 4.15, title, 9.2, weight="semibold")
        f5_lbl(right, 49.5, y - 4.65, score_txt, 10.8, color=GREEN_C, weight="semibold")

    x0, y0 = pos_e5[support_ev.src]
    x1, y1 = pos_e5[support_ev.dst]
    start, end = (x0 + 10.4, y0 - 5.7), (x1 - 7.1, y1 + 4.45)
    f5_arrow(right, start, end)
    angle = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    right.text(43.5, 53.4, f"{support_ev.relation}  ·  {support_sc:.2f} > {TAU}",
               ha="center", va="center", fontsize=8, color=GREEN_C, zorder=5,
               rotation=angle, rotation_mode="anchor", transform_rotates_text=True)
    right.add_patch(FancyBboxPatch(
        (5, 2.2), 90, 23.7, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#F5F7F7", edgecolor="#AEBAB8", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1,
    ))
    f5_lbl(right, 50, 20.5, f"Single-scale GNNs smooth the C2 event below {TAU}", 10.3, weight="semibold")
    comp_strs = [f"{bn}  {sc:.2f} < {th:.2f}" for bn, sc, th, _, _, _ in e5_comparisons]
    f5_lbl(right, 50, 13.8, "   ·   ".join(comp_strs), 9.7, color=MUTED)
    _, _, _, n_sn, n_se, n_sg = e5_comparisons[0]
    f5_lbl(right, 50, 7.4, f"{n_sn} GT seed nodes / {n_se} template edge  →  {n_sg} GT subgraphs", 10, color=INK)

    # Legend bar
    leg_ax = fig.add_axes([0.036, 0.045, 0.928, 0.082], xlim=(0, 100), ylim=(0, 10))
    leg_ax.axis("off")
    leg_ax.plot([0, 100], [9.8, 9.8], color=RULE, lw=0.8)
    for x, kind, gt, name in [
        (1.4, "subject", True, "Process / subject"), (18.7, "file", True, "File"),
        (27.6, "netflow", True, "Netflow"), (39.4, "subject", False, "Benign neighbor"),
    ]:
        f5_shape(leg_ax, kind, x, 4.8, gt, 2.5, 3.5)
        f5_lbl(leg_ax, x + 2.2, 4.8, name, 9.2, align="left")
    f5_lbl(leg_ax, 57.3, 4.8, "Green = GT", 9.2, color=GREEN_C, align="left")
    f5_arrow(leg_ax, (68.1, 4.8), (71.5, 4.8))
    f5_lbl(leg_ax, 72.5, 4.8, "Seed event", 9.2, align="left")
    f5_arrow(leg_ax, (83.0, 4.8), (86.4, 4.8), dashed=True)
    f5_lbl(leg_ax, 87.4, 4.8, "Bridge event", 9.2, align="left")

    # Clean bottom footnote (zero Best Seed 2 mention!)
    fig.text(
        0.50, 0.012,
        r"Primary gating ($\alpha = 1.05 \times \mathrm{VAL}_{\max}$, Protocol 1 train_only, Seed 0).",
        ha="center", va="bottom", fontsize=8.0, color="#475569",
    )

    manifest["fig5"] = {
        "THEIA_E3": {
            "tp": e3_tp, "fp": e3_fp, "prec_pct": f"{e3_tp / (e3_tp + e3_fp):.1%}",
            "gtcache_gt": int(gtcache_sg["n_gt"]), "gtcache_fp": int(gtcache_sg["n_benign_fp"]),
            "peak_node_id": peak.nid, "peak_asym_2dp": f"{peak.asym:.2f}",
            "peak_ratio_3dp": f"{e3_peak_ratio:.3f}", "alpha": 1.05,
        },
        "THEIA_E5": {
            "tp": e5_tp, "fp": e5_fp, "prec_pct": f"{e5_tp / (e5_tp + e5_fp):.1%}",
            "payload_score_2dp": f"{payload_sc:.2f}", "payload_ratio_3dp": f"{payload_sc / e5_val_max:.3f}",
            "c2_score_2dp": f"{c2_sc:.2f}", "tau_ev_2dp": f"{e5_tau_ev:.2f}",
        },
        "footnote": "Primary gating (alpha = 1.05 x VAL_max, Protocol 1 train_only, Seed 0).",
    }
    return save_figure(fig, "fig5_case_study_subgraphs")


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    plan_a_tables = json.loads(PLAN_A_TABLES_JSON.read_text(encoding="utf-8"))
    manifest: dict[str, Any] = {}
    qa_results: dict[str, Any] = {}

    for name, fn in (
        ("fig1", lambda: build_fig1(manifest)),
        ("fig2", lambda: build_fig2(audit, manifest)),
        ("fig3", lambda: build_fig3(audit, plan_a_tables, manifest)),
        ("fig4", lambda: build_fig4(audit, manifest)),
        ("fig5", lambda: build_fig5(audit, manifest)),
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
        for c in res["collisions"]:
            print(f"    COLLISION: {c}", flush=True)
        for o in res["outside_canvas"]:
            print(f"    OUTSIDE: {o}", flush=True)

    (OUT_DIR / "figures_qa_report.json").write_text(json.dumps(qa_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "figure_annotations_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Generated Figs. 1-5 in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
