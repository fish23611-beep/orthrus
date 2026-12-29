#!/usr/bin/env python3
"""Publication-Grade Source-Aligned Overall Architecture Figure (`fig_p1_arch`, r5) for CausaLite Paper 1.

Strictly aligned with the audited source code of CausaLite (`publication_r5` Step 1.1 verified):
  - Top validation bar splits two distinct leakage-free OOF calibration protocols:
      (1) `5-Block Temporal OOF` -> Stage 1 residual reference-group fitting
      (2) `2-Fold Diurnal OOF`   -> Stage 2 dual independent POT tail anchoring & Stage 3 node thresholds
  - Stage 1 (`120k-313k total params`): `Relation MLP (63k params)` + `4-Head Context Model (Heads 2-4 -> Residual)`
    & `Residual Shrinkage` with exact formula `s_sh = s_0 + (1/2) * (n / (n + 1000)) * d`.
  - Stage 2: Shared `Familiarity Weighting`, **two independent edge-level POT calibrations**
    (frozen base `q_e` & independently recalibrated residual `q_e^sh`), shared `3-Hop Cross-Stage Corroboration`,
    and `Orthogonal Co-Source Damping` (`1/sqrt(m_d) _|_ 1/sqrt(m_p)`).
  - Stage 3: `Base Alerts C`, `Residual Alerts C_res` with recalibrated dual thresholds `(theta_sh, eta_sh)`,
    and Order-A `Gated Context Candidates (Top-8 / Window)` (`T(<=w) cap Top-8(G(<=w) \ C(<=w))`, fed from
    context trigger + base gated pool with causal exclusion of `C(<=w)`, completely independent of residual
    shrinkage) -> `Cross-Window Active Confirmation (Delta Native Events >= 1)` -> `J_act`.
  - Single convergence into `Deduplicated Union` (`Prioritized Alert Queue`, keep first detection time) +
    decoupled bottom `Offline Evaluation` gray band.

Hard Guarantees:
  - True 13.5 x 6.2 in full-bleed canvas, white background, `Liberation Sans`, `mathtext.fontset='dejavusans'`.
  - Exports `.pdf` (`pdf.fonttype=42`, ZERO embedded raster images), `.svg` (`none`), `_path.svg` (`path`),
    and 300-DPI `.png` (`bbox_inches='tight'`).
  - ZERO internal code names (`11_k8`, `F2`, `U2`, `MSTC`), ZERO arrow crossings, ZERO broken lines.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = (Path(__file__).resolve().parents[5])
OUT_DIR = REPO / "experiments/paper2_recon/causalite_p1_final/publication_r5"
FIGS_DIR = OUT_DIR / "figs"


def configure_fonts() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#2B5B84",
    lw: float = 1.15,
    ls: str = "-",
    r: float = 0.08,
    zorder: int = 3,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_orth_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = "#1B4F8A",
    lw: float = 1.45,
    ls: str = "-",
    zorder: int = 6,
    head_scale: float = 12.0,
    arrow_end: bool = True,
) -> None:
    """Draw a crisp orthogonal polyline with bold, cleanly aligned arrowhead."""
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(
            xs, ys, color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder,
        )
    p0, p1 = pts[-2], pts[-1]
    if arrow_end:
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.55,head_width=0.30",
                color=color,
                lw=lw,
                ls=ls,
                shrinkA=0.0,
                shrinkB=0.0,
                mutation_scale=head_scale,
            ),
            zorder=zorder + 1,
        )
    else:
        ax.plot(
            [p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="round", zorder=zorder,
        )


def add_pill_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str = "#1C3F60",
    fontsize: float = 7.8,
    weight: str = "normal",
    fc: str = "white",
    ec: str = "none",
    pad: float = 0.16,
    ha: str = "center",
    va: str = "center",
    zorder: int = 9,
) -> None:
    ax.text(
        x, y, text,
        fontsize=fontsize, fontweight=weight, color=color,
        ha=ha, va=va, zorder=zorder,
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor=fc, edgecolor=ec, lw=0.7, alpha=0.98),
    )


def draw_arch() -> plt.Figure:
    W, H = 13.5, 6.2
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    NAVY = "#102A4C"
    BLUE_DARK = "#1B4F8A"
    BLUE_MID = "#2E6DA4"
    BLUE_BG = "#F4F8FC"
    BLUE_CARD = "#FFFFFF"
    BLUE_HDR = "#DCE9F6"

    TEAL_DARK = "#146B6E"
    TEAL_BG = "#EEF8F7"
    TEAL_SOFT = "#E4F4F2"
    GREEN_SOFT = "#E6F4EC"
    GREEN_DARK = "#1E7854"

    GOLD_DARK = "#B37A12"
    GOLD_BG = "#FEF8EB"
    GOLD_CARD = "#FFFDF7"
    GOLD_TEXT = "#7D5206"

    GRAY_DARK = "#4A5568"
    GRAY_BORDER = "#8D99A6"
    GRAY_BG = "#F3F5F8"

    TEXT_MAIN = "#142233"
    TEXT_SUB = "#465566"

    # =========================================================================
    # TOP ENTRY BAR & DUAL OOF VALIDATION CALIBRATION (y = 5.44 .. 6.10)
    # =========================================================================
    # 1) Audit Stream
    add_box(ax, 0.14, 5.48, 1.12, 0.60, fc="#EDF3F9", ec=BLUE_MID, lw=1.2, r=0.08)
    ax.text(0.70, 5.86, "Audit", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_MAIN, zorder=5)
    ax.text(0.70, 5.66, "Stream", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_MAIN, zorder=5)

    add_orth_arrow(ax, [(1.26, 5.78), (1.48, 5.78)], color=BLUE_DARK, lw=1.55)

    # 2) 900 s Causal Windows
    add_box(ax, 1.48, 5.48, 2.34, 0.60, fc="#E4EFFA", ec=BLUE_DARK, lw=1.25, r=0.08)
    ax.text(2.65, 5.88, "900 s Causal Windows", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY, zorder=5)
    ax.text(2.65, 5.65, "(Proc / File / Net · Agg. Edges)", ha="center", va="center", fontsize=7.3, color=TEXT_SUB, zorder=5)

    # 3) Benign Validation Data: explicitly separates 5-Block Temporal OOF vs 2-Fold Diurnal OOF
    add_box(ax, 4.00, 5.44, 9.36, 0.66, fc=GOLD_BG, ec=GOLD_DARK, lw=1.45, ls="--", r=0.09, zorder=2)
    ax.text(
        8.68, 5.98,
        "Benign Validation Data  (Frozen at Test Time · Zero Label Leakage)",
        ha="center", va="center", fontsize=8.7, fontweight="bold", color=GOLD_TEXT, zorder=5,
    )
    # Sub-box A: 5-Block Temporal OOF (Stage 1 residual ref-group fitting)
    add_box(ax, 4.12, 5.50, 2.26, 0.35, fc=GOLD_CARD, ec=GOLD_DARK, lw=1.0, ls="-", r=0.06, zorder=3)
    ax.text(5.25, 5.74, "5-Block Temporal OOF", ha="center", va="center", fontsize=7.65, fontweight="bold", color=GOLD_TEXT, zorder=5)
    ax.text(5.25, 5.58, "Stage 1 Residual Ref-Group Fit", ha="center", va="center", fontsize=6.65, color="#8A5F12", zorder=5)

    # Sub-box B: 2-Fold Diurnal OOF (Stage 2 dual POT & Stage 3 node thresholds)
    add_box(ax, 6.52, 5.50, 6.72, 0.35, fc=GOLD_CARD, ec=GOLD_DARK, lw=1.0, ls="-", r=0.06, zorder=3)
    ax.text(9.88, 5.74, "2-Fold Diurnal OOF", ha="center", va="center", fontsize=7.75, fontweight="bold", color=GOLD_TEXT, zorder=5)
    ax.text(
        9.88, 5.58,
        "Stage 2 Dual Edge POT Tail Anchoring  &  Stage 3 Base / Residual Node Thresholds",
        ha="center", va="center", fontsize=6.85, color="#8A5F12", zorder=5,
    )

    # =========================================================================
    # STAGE 1: 1. Graph-Free Edge Scoring (x = 0.14 .. 3.58, y = 1.46 .. 4.94)
    # =========================================================================
    add_box(ax, 0.14, 1.46, 3.44, 3.48, fc=BLUE_BG, ec=BLUE_MID, lw=1.25, r=0.10, zorder=1)
    add_box(ax, 0.14, 4.58, 3.44, 0.36, fc=BLUE_HDR, ec=BLUE_MID, lw=1.15, r=0.08, zorder=2)
    ax.text(0.24, 4.76, "1. Graph-Free Edge Scoring", ha="left", va="center", fontsize=8.35, fontweight="bold", color=NAVY, zorder=5)
    add_pill_label(
        ax, 3.50, 4.76, "120k–313k params",
        color=BLUE_DARK, fontsize=6.4, weight="bold", fc="white", ec=BLUE_MID, pad=0.12, ha="right",
    )

    # Downward blue arrow from 900 s Causal Windows -> Stage 1 top
    add_orth_arrow(ax, [(1.86, 5.48), (1.86, 4.94)], color=BLUE_DARK, lw=1.6)

    # Gold Dashed Arrow 1: 5-Block Temporal OOF -> Stage 1 (planar, zero crossing!)
    add_orth_arrow(
        ax, [(5.12, 5.44), (5.12, 5.21), (3.26, 5.21), (3.26, 4.94)],
        color=GOLD_DARK, lw=1.5, ls="--", head_scale=11.8,
    )
    add_pill_label(
        ax, 4.30, 5.21, r"Ref-group $(n, Q_{0.95}, Q_{0.99})$",
        color=GOLD_TEXT, fontsize=6.9, weight="bold", fc=GOLD_BG, ec=GOLD_DARK, pad=0.14,
    )

    # Stage 1 Upper Card: Relation MLP (63k params)
    add_box(ax, 0.28, 3.46, 3.16, 1.00, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.25, r=0.08, zorder=3)
    ax.text(1.86, 4.24, "Relation MLP (63k params)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=NAVY, zorder=5)
    ax.text(1.86, 3.95, "Static W2V + Node History", ha="center", va="center", fontsize=7.8, color=TEXT_SUB, zorder=5)
    ax.text(1.86, 3.68, "Inference Prior Debiasing", ha="center", va="center", fontsize=7.8, color=TEXT_SUB, zorder=5)

    # Internal vertical arrow s_0 from Upper Card to Lower Card
    add_orth_arrow(ax, [(1.86, 3.46), (1.86, 3.04)], color=BLUE_DARK, lw=1.5)
    add_pill_label(ax, 2.15, 3.25, r"$s_0$", color=BLUE_DARK, fontsize=8.7, weight="bold", fc=BLUE_BG, pad=0.05)

    # Stage 1 Lower Card: 4-Head Context Model (Heads 2-4 -> Residual) & Shrinkage
    add_box(ax, 0.28, 1.58, 3.16, 1.46, fc=BLUE_CARD, ec=TEAL_DARK, lw=1.25, r=0.08, zorder=3)
    ax.text(1.86, 2.86, "4-Head Context Model", ha="center", va="center", fontsize=8.75, fontweight="bold", color=TEAL_DARK, zorder=5)
    ax.text(1.86, 2.65, r"(Heads 2–4 $\rightarrow$ Residual) & Shrinkage", ha="center", va="center", fontsize=7.65, fontweight="bold", color=TEAL_DARK, zorder=5)
    add_box(ax, 0.40, 2.02, 2.92, 0.46, fc=TEAL_BG, ec="#84BDB8", lw=0.9, r=0.06, zorder=4)
    ax.text(
        1.86, 2.25, r"$s_{\mathrm{sh}} = s_0 + \frac{1}{2}\cdot\frac{n}{n+1000}\,d$",
        ha="center", va="center", fontsize=8.85, color=NAVY, zorder=5,
    )
    ax.text(1.86, 1.78, "Ref-group size n suppresses small-val noise", ha="center", va="center", fontsize=7.25, color=TEXT_SUB, zorder=5)

    # =========================================================================
    # STAGE 2: 2. Dual-Source Node Attribution (x = 3.98 .. 7.14, y = 1.46 .. 4.94)
    # =========================================================================
    add_box(ax, 3.98, 1.46, 3.16, 3.48, fc=BLUE_BG, ec=BLUE_MID, lw=1.25, r=0.10, zorder=1)
    add_box(ax, 3.98, 4.58, 3.16, 0.36, fc=BLUE_HDR, ec=BLUE_MID, lw=1.15, r=0.08, zorder=2)
    # Left-aligned header leaves right corridor (x = 6.56..7.14) 100% open for Gold Arrow 2!
    ax.text(4.08, 4.76, "2. Dual-Source Node Attribution", ha="left", va="center", fontsize=8.45, fontweight="bold", color=NAVY, zorder=5)

    # Box 2.1: Familiarity Weighting (x = 4.10 .. 6.56 so Gold Arrow 2 drops cleanly at x = 6.86)
    add_box(ax, 4.10, 4.00, 2.46, 0.48, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.2, r=0.07, zorder=3)
    ax.text(5.33, 4.32, "Familiarity Weighting", ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY, zorder=5)
    ax.text(5.33, 4.12, r"Shared edge $\gamma_e$ & node $\gamma_v$", ha="center", va="center", fontsize=7.45, color=TEXT_SUB, zorder=5)

    # Stage 1 -> Stage 2 parallel non-crossing arrows
    add_orth_arrow(ax, [(3.44, 4.32), (4.10, 4.32)], color=BLUE_DARK, lw=1.5)
    add_pill_label(ax, 3.77, 4.47, r"$s_0$", color=BLUE_DARK, fontsize=8.5, weight="bold", fc="white", pad=0.05)
    add_orth_arrow(ax, [(3.44, 2.24), (3.78, 2.24), (3.78, 4.12), (4.10, 4.12)], color=TEAL_DARK, lw=1.5)
    add_pill_label(ax, 3.78, 3.16, r"$s_{\mathrm{sh}}$", color=TEAL_DARK, fontsize=8.5, weight="bold", fc="white", pad=0.07)

    # Box 2.2: Dual Independent Frozen POT Edge Calib. (exposed right shoulder receives Gold Arrow 2!)
    add_box(ax, 4.10, 3.22, 2.92, 0.54, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.2, r=0.07, zorder=3)
    ax.text(5.46, 3.59, "Dual Frozen POT Edge Calib.", ha="center", va="center", fontsize=8.45, fontweight="bold", color=NAVY, zorder=5)
    ax.text(5.46, 3.36, r"Base $q_e$ & indep. recalib. $q_e^{\mathrm{sh}}$ ($p_0{=}0.999$)", ha="center", va="center", fontsize=7.1, color=TEXT_SUB, zorder=5)

    # Bold downward arrow 2.1 -> 2.2
    add_orth_arrow(ax, [(5.33, 4.00), (5.33, 3.76)], color=BLUE_DARK, lw=1.65, head_scale=12.5)

    # Gold Dashed Arrow 2: 2-Fold Diurnal OOF -> Dual Frozen POT Edge Calib.
    add_orth_arrow(ax, [(6.86, 5.44), (6.86, 3.76)], color=GOLD_DARK, lw=1.55, ls="--", head_scale=12.0)
    add_pill_label(
        ax, 6.76, 5.21, r"Dual POT $(x_0, \sigma_{\mathrm{deploy}})$",
        color=GOLD_TEXT, fontsize=7.15, weight="bold", fc=GOLD_BG, ec=GOLD_DARK, pad=0.14,
    )

    # Box 2.3: 3-Hop Cross-Stage Corroboration
    add_box(ax, 4.10, 2.48, 2.92, 0.48, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.2, r=0.07, zorder=3)
    ax.text(5.56, 2.80, "3-Hop Cross-Stage Corroboration", ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY, zorder=5)
    ax.text(5.56, 2.60, "Shared causal merge & stage diversity", ha="center", va="center", fontsize=7.3, color=TEXT_SUB, zorder=5)

    # Bold downward arrow 2.2 -> 2.3 with dual q_e, q_e^sh label
    add_orth_arrow(ax, [(5.33, 3.22), (5.33, 2.96)], color=BLUE_DARK, lw=1.65, head_scale=12.5)
    add_pill_label(ax, 5.84, 3.09, r"$q_e,\;q_e^{\mathrm{sh}}$", color=BLUE_DARK, fontsize=7.9, weight="bold", fc=BLUE_BG, pad=0.04)

    # Box 2.4: Orthogonal Co-Source Damping (Direct _|_ Propagated side-by-side mini-cards)
    add_box(ax, 4.10, 1.56, 2.92, 0.70, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.2, r=0.07, zorder=3)
    ax.text(5.56, 2.13, "Orthogonal Co-Source Damping", ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY, zorder=5)
    add_box(ax, 4.21, 1.63, 1.22, 0.36, fc=GREEN_SOFT, ec=GREEN_DARK, lw=1.0, r=0.06, zorder=4)
    ax.text(4.82, 1.81, r"Direct $1/\sqrt{m_d}$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=GREEN_DARK, zorder=5)
    ax.text(5.56, 1.81, r"$\perp$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY, zorder=5)
    add_box(ax, 5.69, 1.63, 1.22, 0.36, fc=TEAL_SOFT, ec=TEAL_DARK, lw=1.0, r=0.06, zorder=4)
    ax.text(6.30, 1.81, r"Propag. $1/\sqrt{m_p}$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=TEAL_DARK, zorder=5)

    # Bold downward arrow 2.3 -> 2.4
    add_orth_arrow(ax, [(5.33, 2.48), (5.33, 2.26)], color=BLUE_DARK, lw=1.65, head_scale=12.5)

    # =========================================================================
    # STAGE 3: 3. Calibrated & Active Alert Decisions (x = 8.28 .. 13.36, y = 1.46 .. 4.94)
    # =========================================================================
    add_box(ax, 8.28, 1.46, 5.08, 3.48, fc=BLUE_BG, ec=BLUE_MID, lw=1.25, r=0.10, zorder=1)
    add_box(ax, 8.28, 4.58, 5.08, 0.36, fc=BLUE_HDR, ec=BLUE_MID, lw=1.15, r=0.08, zorder=2)
    # Header text starts at x = 9.04, leaving x = 8.28..9.04 100% OPEN for Gold Arrow 3!
    ax.text(9.06, 4.76, "3. Calibrated & Active Alert Decisions", ha="left", va="center", fontsize=8.55, fontweight="bold", color=NAVY, zorder=5)

    # Threshold Decisions Sub-group (dotted gold frame enclosing Base Alerts C & Residual Alerts C_res)
    add_box(ax, 8.38, 2.60, 2.86, 1.90, fc="#FAFBFD", ec=GOLD_DARK, lw=1.1, ls=":", r=0.08, zorder=2)

    # Gold Dashed Arrow 3: 2-Fold Diurnal OOF -> Stage 3 Threshold Decisions (all 4 thresholds!)
    add_orth_arrow(ax, [(8.68, 5.44), (8.68, 4.50)], color=GOLD_DARK, lw=1.55, ls="--", head_scale=12.0)
    add_pill_label(
        ax, 8.88, 5.21, r"$\theta,\;\eta,\;\theta_{\mathrm{sh}},\;\eta_{\mathrm{sh}}$",
        color=GOLD_TEXT, fontsize=7.8, weight="bold", fc=GOLD_BG, ec=GOLD_DARK, pad=0.15,
    )

    # Upper branch: Base Alerts C
    add_box(ax, 8.48, 3.68, 2.66, 0.72, fc=BLUE_CARD, ec=BLUE_DARK, lw=1.25, r=0.07, zorder=3)
    ax.text(9.81, 4.22, r"Base Alerts $C$", ha="center", va="center", fontsize=8.75, fontweight="bold", color=NAVY, zorder=5)
    ax.text(
        9.81, 3.89, r"$S_v > \theta \;\vee\; (v \in U_{\mathrm{cold}} \wedge A_v > \eta)$",
        ha="center", va="center", fontsize=7.55, color=TEXT_MAIN, zorder=5,
    )

    # Middle branch: Residual Alerts C_res (explicit dual recalibrated thresholds theta_sh, eta_sh)
    add_box(ax, 8.48, 2.71, 2.66, 0.72, fc=BLUE_CARD, ec=TEAL_DARK, lw=1.25, r=0.07, zorder=3)
    ax.text(9.81, 3.24, r"Residual Alerts $C_{\mathrm{res}}$", ha="center", va="center", fontsize=8.75, fontweight="bold", color=TEAL_DARK, zorder=5)
    ax.text(
        9.81, 2.91,
        r"$S_v^{\mathrm{sh}} > \theta_{\mathrm{sh}} \;\vee\; (v \in U_{\mathrm{cold}} \wedge A_v^{\mathrm{sh}} > \eta_{\mathrm{sh}})$",
        ha="center", va="center", fontsize=7.15, color=TEXT_MAIN, zorder=5,
    )

    # Lower branch sub-lane: Gated Context Candidates (Order A) -> Cross-Window Active Confirmation -> J_act
    add_box(ax, 8.38, 1.54, 2.86, 0.92, fc=TEAL_BG, ec=TEAL_DARK, lw=1.0, ls="--", r=0.08, zorder=2)

    # Card 3.3a: Gated Context Candidates (Top-8 / Window), Order A: T(<=w) cap Top-8(G(<=w) \ C(<=w))
    add_box(ax, 8.45, 1.61, 1.44, 0.78, fc=BLUE_CARD, ec=TEAL_DARK, lw=1.15, r=0.06, zorder=3)
    ax.text(9.17, 2.24, "Gated Context", ha="center", va="center", fontsize=7.35, fontweight="bold", color=NAVY, zorder=5)
    ax.text(9.17, 2.05, "Candidates (Top-8)", ha="center", va="center", fontsize=7.15, fontweight="bold", color=NAVY, zorder=5)
    ax.text(9.17, 1.78, r"$T(\leq w) \cap \mathrm{Top}\!-\!8(G \setminus C)$", ha="center", va="center", fontsize=6.5, color=TEAL_DARK, fontweight="bold", zorder=5)

    add_orth_arrow(ax, [(9.89, 2.00), (10.05, 2.00)], color=TEAL_DARK, lw=1.45, head_scale=10.0)

    # Card 3.3b: Cross-Window Active Confirmation
    add_box(ax, 10.05, 1.61, 1.12, 0.78, fc=BLUE_CARD, ec=TEAL_DARK, lw=1.15, r=0.06, zorder=3)
    ax.text(10.61, 2.24, "Cross-Window", ha="center", va="center", fontsize=7.15, fontweight="bold", color=TEAL_DARK, zorder=5)
    ax.text(10.61, 2.05, "Active Confirm.", ha="center", va="center", fontsize=7.15, fontweight="bold", color=TEAL_DARK, zorder=5)
    ax.text(10.61, 1.78, r"$\Delta\mathrm{Native} \geq 1$", ha="center", va="center", fontsize=6.9, color=TEXT_SUB, fontweight="bold", zorder=5)

    # Right Solid Deep-Navy Main Card: Deduplicated Union
    add_box(ax, 11.86, 1.56, 1.38, 2.94, fc=NAVY, ec="#091B33", lw=1.45, r=0.10, zorder=4)
    ax.text(12.55, 3.96, "Deduplicated", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white", zorder=6)
    ax.text(12.55, 3.70, "Union", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white", zorder=6)
    add_box(ax, 11.95, 2.94, 1.20, 0.48, fc="#1D416E", ec="#6FA3D6", lw=0.95, r=0.07, zorder=5)
    ax.text(
        12.55, 3.18, r"$C \cup C_{\mathrm{res}} \cup J_{\mathrm{act}}$",
        ha="center", va="center", fontsize=8.35, fontweight="bold", color="white", zorder=6,
    )
    ax.text(12.55, 2.48, "Keep First", ha="center", va="center", fontsize=7.45, color="#D8E6F5", zorder=6)
    ax.text(12.55, 2.26, "Detection Time", ha="center", va="center", fontsize=7.45, color="#D8E6F5", zorder=6)
    ax.text(12.55, 1.93, "Prioritized", ha="center", va="center", fontsize=7.45, fontweight="bold", color="#F7D58B", zorder=6)
    ax.text(12.55, 1.72, "Alert Queue", ha="center", va="center", fontsize=7.45, fontweight="bold", color="#F7D58B", zorder=6)

    # Single clean convergence collector bus into Deduplicated Union (ZERO crossings!)
    BUS_X = 11.65
    ax.plot([11.14, BUS_X], [4.04, 4.04], color=BLUE_DARK, lw=1.5, solid_capstyle="round", zorder=6)
    ax.plot([11.14, BUS_X], [3.07, 3.07], color=TEAL_DARK, lw=1.5, solid_capstyle="round", zorder=6)
    ax.plot([11.17, BUS_X], [2.00, 2.00], color=TEAL_DARK, lw=1.5, solid_capstyle="round", zorder=6)
    add_pill_label(ax, 11.46, 2.00, r"$J_{\mathrm{act}}$", color=TEAL_DARK, fontsize=7.6, weight="bold", fc="white", ec="#89C4BE", pad=0.08)
    ax.plot([BUS_X, BUS_X], [2.00, 4.04], color=NAVY, lw=1.75, solid_capstyle="round", zorder=6)
    add_orth_arrow(ax, [(BUS_X, 3.07), (11.86, 3.07)], color=NAVY, lw=1.85, head_scale=12.5)

    # =========================================================================
    # STAGE 2 -> STAGE 3 PLANAR ROUTING (wide 1.14 in gutter: x = 7.14 .. 8.28)
    # =========================================================================
    # Channel 1 (x = 7.36): Cold-start dashed bypass from Dual POT -> Base C (and dual A_v^sh for C_res)
    add_orth_arrow(
        ax, [(7.02, 3.49), (7.36, 3.49), (7.36, 4.22), (8.48, 4.22)],
        color=BLUE_MID, lw=1.45, ls="--",
    )
    add_pill_label(
        ax, 7.71, 4.53, r"$A_v,\;A_v^{\mathrm{sh}} = \max_{e\ni v}\,\gamma_v q$",
        color=BLUE_DARK, fontsize=6.2, weight="bold", fc="white", ec=BLUE_MID, pad=0.14,
    )

    # Channel 2 (x = 7.68): Base node score S_v -> Base Alerts C
    add_orth_arrow(
        ax, [(7.02, 2.06), (7.68, 2.06), (7.68, 3.87), (8.48, 3.87)],
        color=BLUE_DARK, lw=1.5,
    )
    add_pill_label(ax, 7.68, 3.09, r"$S_v$", color=BLUE_DARK, fontsize=8.3, weight="bold", fc="white", pad=0.07)

    # Channel 3 (x = 8.00): Residual node score S_v^sh -> Residual Alerts C_res
    add_orth_arrow(
        ax, [(7.02, 1.76), (8.00, 1.76), (8.00, 3.07), (8.48, 3.07)],
        color=TEAL_DARK, lw=1.5,
    )
    add_pill_label(ax, 8.00, 2.43, r"$S_v^{\mathrm{sh}}$", color=TEAL_DARK, fontsize=8.3, weight="bold", fc="white", pad=0.07)

    # =========================================================================
    # CLEAN OUTER BOTTOM CHANNEL -> Gated Context Candidates (ZERO crossings!)
    # =========================================================================
    OUTER_Y = 1.18
    # Context trigger T(<=w) from Stage 1 4-Head Context (x = 1.86) + Base gated pool G(<=w) from Stage 2 (x = 5.33)
    ax.plot([1.86, 1.86], [1.58, OUTER_Y], color=TEAL_DARK, lw=1.5, solid_capstyle="round", zorder=6)
    ax.plot([5.33, 5.33], [1.56, OUTER_Y], color=BLUE_DARK, lw=1.5, solid_capstyle="round", zorder=6)
    ax.scatter([5.33], [OUTER_Y], s=26, color=TEAL_DARK, zorder=8)
    add_orth_arrow(
        ax, [(1.86, OUTER_Y), (9.17, OUTER_Y), (9.17, 1.61)],
        color=TEAL_DARK, lw=1.5,
    )
    # Left pill (between 1.86 and 5.33): Context trigger T(<=w)
    add_pill_label(
        ax, 3.58, OUTER_Y, r"Context Trigger $T(\leq w)$",
        color=TEAL_DARK, fontsize=7.0, weight="bold", fc="white", ec="#89C4BE", pad=0.13,
    )
    # Right pill (between exposed T-junction 5.33 and upward bend 9.17): Base gated pool & C(<=w) exclusion
    add_pill_label(
        ax, 7.28, OUTER_Y, r"Base $G(\leq w)$ & Excl. $C(\leq w)$ (indep. of $C_{\mathrm{res}}$)",
        color=BLUE_DARK, fontsize=6.95, weight="bold", fc="white", ec=BLUE_MID, pad=0.13,
    )

    # =========================================================================
    # BOTTOM INDEPENDENT OFFLINE EVALUATION BAND (y = 0.14 .. 0.80)
    # =========================================================================
    add_box(ax, 0.14, 0.14, 13.22, 0.66, fc=GRAY_BG, ec=GRAY_BORDER, lw=1.2, ls="--", r=0.09, zorder=1)
    ax.text(0.34, 0.56, "Offline Evaluation", ha="left", va="center", fontsize=8.85, fontweight="bold", color=GRAY_DARK, zorder=5)
    ax.text(0.34, 0.34, "(Decoupled from Detector)", ha="left", va="center", fontsize=7.65, color="#5F6C7B", zorder=5)

    add_box(ax, 3.16, 0.24, 2.62, 0.46, fc="white", ec=GRAY_BORDER, lw=1.1, r=0.07, zorder=3)
    ax.text(4.47, 0.47, "Rank Alerts per Dataset", ha="center", va="center", fontsize=8.35, fontweight="bold", color=TEXT_MAIN, zorder=5)

    add_orth_arrow(ax, [(5.78, 0.47), (6.32, 0.47)], color=GRAY_DARK, lw=1.45)

    add_box(ax, 6.32, 0.24, 2.22, 0.46, fc="white", ec=GRAY_BORDER, lw=1.1, r=0.07, zorder=3)
    ax.text(7.43, 0.47, "Review Cap K", ha="center", va="center", fontsize=8.35, fontweight="bold", color=TEXT_MAIN, zorder=5)

    add_orth_arrow(ax, [(8.54, 0.47), (9.08, 0.47)], color=GRAY_DARK, lw=1.45)

    add_box(ax, 9.08, 0.24, 4.08, 0.46, fc="white", ec=GRAY_BORDER, lw=1.1, r=0.07, zorder=3)
    ax.text(11.12, 0.47, "Coverage & Investigation Workload", ha="center", va="center", fontsize=8.35, fontweight="bold", color=TEXT_MAIN, zorder=5)

    # Dashed downward connection from Deduplicated Union -> Offline Evaluation
    add_orth_arrow(
        ax, [(12.55, 1.56), (12.55, 0.96), (4.47, 0.96), (4.47, 0.70)],
        color=GRAY_DARK, lw=1.35, ls="--",
    )
    add_pill_label(
        ax, 10.62, 0.96, "Frozen Prioritized Alert Queue (Offline Evaluation Only)",
        color=GRAY_DARK, fontsize=7.25, fc="white", ec="none", pad=0.15,
    )

    return fig


def save_all_4(fig: plt.Figure, stem: str) -> None:
    out_base = FIGS_DIR / stem
    plt.rcParams["pdf.fonttype"] = 42
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(FIGS_DIR / f"{stem}_path.svg", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"[R5-ARCH] Exported {stem}.{{pdf,svg,_path.svg,png}}", flush=True)


def main() -> None:
    configure_fonts()
    fig = draw_arch()
    save_all_4(fig, "fig_p1_arch")


if __name__ == "__main__":
    main()
