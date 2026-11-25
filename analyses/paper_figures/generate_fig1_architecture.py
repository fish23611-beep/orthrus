#!/usr/bin/env python3
"""Draw the frozen MSTC architecture with CPU-only Matplotlib.

The diagram records FROZEN_FRAMEWORK_SPEC.json v2.2 (2026-11-24).
Run with Python and Matplotlib. Both exports go beside this script.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as DrawingPath


WIDTH, HEIGHT = 516, 441  # points, approximately 182 mm wide
OUTPUT_STEM = "fig1_framework_architecture"

INK = "#212A32"
BORDER = "#49545D"
MUTED = "#414F5A"
FROZEN = "#5A6D7C"

BLUE = "#E6EDF5"
TEAL = "#E0F0F0"
AMBER = "#F7EDD8"
GREEN = "#E5F1E5"


def box(ax, x, y, width, height, face, *, edge=BORDER, dash="solid"):
    ax.add_patch(Rectangle(
        (x, y), width, height, facecolor=face, edgecolor=edge,
        linewidth=0.65, linestyle=dash,
    ))


def label(ax, x, y, words, *, size=7, bold=False, align="center", color=INK):
    ax.text(
        x, y, words, ha=align, va="center", fontsize=size,
        fontweight="bold" if bold else "normal", color=color, zorder=5,
    )


def flow(ax, *points, kind="detection"):
    style = {
        "detection": (INK, 0.95, "solid"),
        "training": (BORDER, 0.85, (0, (4, 2.5))),
        "frozen": (FROZEN, 0.85, (0, (1.4, 2.1))),
    }
    color, width, dash = style[kind]
    ax.add_patch(FancyArrowPatch(
        path=DrawingPath(points), arrowstyle="-|>", mutation_scale=7,
        linewidth=width, linestyle=dash, color=color, zorder=4,
    ))


def stage(ax, x, width, fill, number, title):
    box(ax, x, 18, width, 308, fill, edge="#B5BFC7")
    label(ax, x + width / 2, 315, f"Stage {number}", size=7.3, bold=True, color=MUTED)
    label(ax, x + width / 2, 293, title, size=8.2, bold=True)


def draw_calibration(ax):
    box(ax, 11, 364, 494, 71, "#F2F5F8", edge="#B5BFC7")
    label(ax, 21, 424, "Offline Calibration", size=10.2, bold=True, align="left")
    label(ax, 495, 424, "TRAIN & VAL Only · Zero TEST Read",
          size=7.7, bold=True, align="right", color=MUTED)

    box(ax, 21, 374, 302, 39, "#FFFFFF")
    box(ax, 333, 374, 162, 39, "#FFFFFF")
    label(ax, 172, 403, "TRAIN", size=8.2, bold=True)
    label(ax, 414, 403, "VAL", size=8.2, bold=True)
    label(ax, 100, 387, "Semantic Prototypes", size=7.8)
    label(ax, 257, 387, r"Template Freq  $c_{\mathrm{train}}(\mathrm{tpl})$", size=7.8)
    label(ax, 414, 392, r"$\tau_{\mathrm{low}}$ (hourly rate = 1.0/h, $k_{\min}=30$)", size=7.4)
    label(ax, 414, 381, r"$\tau_{\mathrm{high}} = 1.05\,\cdot\,\mathrm{max}_{\mathrm{VAL}}\,s_{\mathrm{asym}}$", size=7.7)

    ax.plot([11, 505], [349, 349], color=BORDER, linewidth=1.25,
            linestyle=(0, (6, 3)), zorder=3)
    label(ax, 16, 357, "Strict Zero-Leakage Boundary", size=8.6, bold=True, align="left")
    label(ax, 16, 339, "Calibration never reads TEST vocabulary or statistics",
          size=7, align="left", color=MUTED)


def draw_frontend(ax):
    stage(ax, 11, 112, "#F5F8FC", 1, "Cold-Start Robust\nFrontend")
    box(ax, 19, 228, 96, 33, "#FFFFFF")
    label(ax, 67, 250, "Raw provenance stream", size=6.7, bold=True)
    label(ax, 67, 238, r"$(u,\ r,\ v,\ t)$", size=8.5)

    box(ax, 19, 153, 96, 62, BLUE)
    label(ax, 67, 201, "Static Entity Template\nNormalization", size=7.4, bold=True)
    label(ax, 67, 179, "Strips high-entropy PIDs,\nephemeral ports and\ndynamic parameters", size=6.7)
    label(ax, 67, 160, "Reduces OOV false alerts", size=6.5, color=MUTED)

    box(ax, 19, 84, 96, 57, BLUE, dash=(0, (4, 2.5)))
    label(ax, 67, 128, "Cold-Start\nRegularization", size=7.3, bold=True)
    label(ax, 67, 113, "Training only", size=6.5, color=MUTED)
    label(ax, 67, 103, "node dropout = 0.25", size=6.8)
    label(ax, 67, 93, "history drop = 0.15", size=6.8)

    flow(ax, (67, 228), (67, 215))
    flow(ax, (67, 153), (67, 141), kind="training")
    flow(ax, (115, 185), (145, 185))
    flow(ax, (115, 112), (189, 112), (189, 157), kind="training")


def draw_encoder(ax):
    stage(ax, 137, 117, "#F3F9F9", 2,
          "Multi-Scale Temporal\nContext & Semantic\nRegularization")
    box(ax, 145, 157, 88, 52, TEAL)
    label(ax, 189, 200, "MSTC Encoder", size=8.2, bold=True)
    label(ax, 189, 190, "Temporal buckets [8, 8, 8]", size=6.5)
    for x, scale in zip((150, 177, 204), ("Short", "Mid", "Long")):
        box(ax, x, 170, 24, 13, "#FFFFFF", edge="#71868A")
        label(ax, x + 12, 176.5, scale, size=6.5)
    label(ax, 189, 163.5, "No Negative Sampling", size=6.7, color=MUTED)

    box(ax, 145, 216, 101, 58, TEAL, dash=(0, (4, 2.5)))
    label(ax, 195.5, 262, "Forward Conditional\nSemantic Head", size=7.3, bold=True)
    label(ax, 195.5, 247, r"$P(c_{\mathrm{dst}}\mid h_{\mathrm{src}},r)$", size=8.2)
    label(ax, 195.5, 236, "Train-only regularizer", size=6.5)
    label(ax, 195.5, 228, "~5% overhead", size=6.4)
    label(ax, 195.5, 220, "Zero inference cost", size=6.4, color=MUTED)
    flow(ax, (189, 209), (189, 216), kind="training")



def draw_verification(ax):
    stage(ax, 270, 148, "#FCF9F2", 3, "Peak-Anchored\nCo-Anomaly Verification")
    box(ax, 278, 157, 132, 58, AMBER)
    label(ax, 344, 204, "AsymAttr Attenuation", size=8, bold=True)
    label(ax, 344, 190, r"Subjects and unseen objects: $\gamma=1.0$", size=6.7)
    label(ax, 344, 178, "Familiar objects", size=6.8)
    label(ax, 344, 166, r"$\gamma = 1/(1+\beta\,\ln(1+c_{\mathrm{train}}))$   ($\beta=1.0$)", size=7.3)

    box(ax, 278, 82, 132, 66, AMBER)
    label(ax, 344, 137, "Unsupervised Hub Isolation\n& Tight Bridging", size=7.8, bold=True)
    label(ax, 344, 122, r"Isolate: degree $>200$ or file/flow", size=6.9)
    label(ax, 344, 111, r"TRAIN count $>1000$", size=6.9)
    label(ax, 344, 101, r"Bridge: degree $\leq 5$, $\Delta t\leq 900\,\mathrm{s}$", size=7.1)
    label(ax, 344, 91, "Subject or unseen only · never alerted", size=6.5)

    box(ax, 278, 24, 132, 51, AMBER)
    label(ax, 344, 63, "Peak-Anchored\nHysteresis Gating", size=7.7, bold=True)
    label(ax, 344, 44,
          r"Cluster at $\tau_{\mathrm{low}}$: $|E_{\mathrm{tpl}}|\geq 2$, $|V_{\mathrm{active}}|\geq 3$",
          size=7.0)
    label(ax, 344, 32,
          r"Anchor: $\mathrm{peak}>1.05\,\cdot\,\mathrm{max}_{\mathrm{VAL}}\,s_{\mathrm{asym}}$", size=7.3)

    flow(ax, (344, 157), (344, 148))
    flow(ax, (344, 82), (344, 75))
    flow(ax, (410, 44), (432, 44))


def draw_output(ax):
    box(ax, 432, 24, 73, 94, GREEN)
    label(ax, 468.5, 92, "High-Purity\nActive Seed\nMicro-Subgraphs", size=7.3, bold=True)
    label(ax, 468.5, 63, r"$V_k^{\mathrm{active}}\subseteq V_{\mathrm{seed}}$", size=9.4)
    label(ax, 468.5, 41, "Entry point for\ndownstream\ncausal tracing", size=6.7, color=MUTED)


def draw_connections(ax):
    # Give the inter-stage score a white lane across the two panel borders.
    box(ax, 233.5, 157, 44, 52, "#FFFFFF", edge="none")
    flow(ax, (233, 185), (278, 185))
    label(ax, 255.5, 202, "Edge loss", size=7.3, bold=True)
    label(ax, 255.5, 192.5, r"($\mathcal{L}_{\mathrm{type}}$)", size=7.3)
    label(ax, 255.5, 174, "Unbiased\nedge score", size=6.1, color=MUTED)

    flow(ax, (100, 374), (100, 367), (259, 367), (259, 246), (246, 246), kind="frozen")
    flow(ax, (276, 374), (276, 370), (265, 370), (265, 222), (320, 222), (320, 215),
         kind="frozen")
    flow(ax, (425, 374), (425, 63), (410, 63), kind="frozen")


def draw_legend(ax):
    for x, words, kind in (
        (19, "Detection path", "detection"),
        (135, "Training-only path", "training"),
        (270, "Frozen offline artifact", "frozen"),
    ):
        flow(ax, (x, 9), (x + 22, 9), kind=kind)
        label(ax, x + 27, 9, words, size=6.7, align="left", color=MUTED)


def make_figure():
    """Build the figure on a point-based canvas with no external assets."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()

    draw_calibration(ax)
    draw_frontend(ax)
    draw_encoder(ax)
    draw_verification(ax)
    draw_output(ax)
    draw_connections(ax)
    draw_legend(ax)
    return fig


def main():
    out = Path(__file__).resolve().parent
    with mpl.rc_context({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }):
        figure = make_figure()
        figure.savefig(out / f"{OUTPUT_STEM}.pdf")
        figure.savefig(out / f"{OUTPUT_STEM}.png", dpi=300)
        plt.close(figure)


if __name__ == "__main__":
    main()
