#!/usr/bin/env python3
"""Final Revision (Rev 2) Figure 2 generator for MSTC-PIDS Plan A (alpha = 1.00, Protocol 1, type_ls = 0.0).

Revisions applied on top of verified Figure 2 (Rev 1):
1. X-axis label updated to: "Reported Peak GPU Memory Allocated (GiB, log scale)".
2. THEIA_E5 MSTC-PIDS callout updated from "11.2x less Alloc" to:
   "91.1% lower reported Alloc vs. ProvFusion" (exact: (1 - 1166.60 / 13051.82) * 100 = 91.06%).
3. Removes ALL Host RSS annotations and Host RSS footnotes from Figure 2 (reported in Table 3 by scope).
4. Footnote explicitly states the exact VRAM measurement boundaries for all 4 systems.
5. Preserves ALL verified Plan A (alpha=1.00) binary GiB VRAM coordinates, MCC values,
   Best-Seed / 3-Seed Mean markers, Best-Seed Pareto Frontier, dual-panel layout, palette, and shapes.

Pure CPU read-only execution: does NOT modify any official repo, config, or prior archive.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/dev/shm/yby_plan_a_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/dev/shm/yby_plan_a_mpl/cache")
os.environ.setdefault("TMPDIR", "/mnt/datadisk/yby/tmp")

import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, NullLocator
from PIL import Image

# Read-only authoritative sources (Plan A alpha=1.00 final archive)
ALL_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
VELOX_EXPORTS_DIR = Path("/mnt/datadisk/yby/baselines/velox_artifacts/exports")

# Independent output directory (does not overwrite prior archives)
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_rev2_20261206")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "Figure2_Pareto_PlanA_Final.pdf"
OUT_SVG = OUT_DIR / "Figure2_Pareto_PlanA_Final.svg"
OUT_PNG = OUT_DIR / "Figure2_Pareto_PlanA_Final.png"
OUT_CSV = OUT_DIR / "figure2_verified_source_data.csv"

# Okabe-Ito colorblind-safe academic palette (preserved)
BLUE = "#0072B2"
PURPLE = "#CC79A7"
VERMILION = "#D55E00"
SLATE = "#4B5563"
RED_WARN = "#B91C1C"
DATASETS = ("THEIA_E3", "THEIA_E5")
MIB_PER_GIB = 1024.0


def set_plot_rc(font_family: str = "DejaVu Serif") -> None:
    mpl.rcParams.update(
        {
            "font.family": font_family,
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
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
            "mathtext.fontset": "dejavuserif",
        }
    )


def compute_pareto_frontier(points: list[tuple[str, float, float]]) -> list[str]:
    """Return non-dominated method names for minimizing memory x and maximizing MCC y."""
    ordered = sorted(points, key=lambda item: (item[1], -item[2]))
    frontier: list[str] = []
    best_y = -math.inf
    for name, _, y in ordered:
        if y > best_y + 1e-12:
            frontier.append(name)
            best_y = y
    return frontier


def load_verified_source_data() -> list[dict[str, Any]]:
    all_tables = json.loads(ALL_TABLES_JSON.read_text(encoding="utf-8"))

    expected_vram_mib = {
        ("THEIA_E3", "MSTC-PIDS"): (866.55, 902.0),
        ("THEIA_E3", "ORTHRUS"): (2674.39, 7918.0),
        ("THEIA_E3", "VELOX"): (5078.61, 5120.0),
        ("THEIA_E3", "ProvFusion"): (4128.19, 6294.0),
        ("THEIA_E5", "MSTC-PIDS"): (1166.60, 1182.0),
        ("THEIA_E5", "ORTHRUS"): (4033.33, 11640.0),
        ("THEIA_E5", "VELOX"): (2838.47, 2892.0),
        ("THEIA_E5", "ProvFusion"): (13051.82, 20376.0),
    }

    t1 = all_tables["table1_main_comparison"]
    t2 = all_tables["table2_efficiency_rtx4090"]

    records: list[dict[str, Any]] = []
    for ds in DATASETS:
        s = t2[ds]["systems"]
        g_a = t1[ds]["group_a_local_3seed"]
        pf_t1 = t1[ds]["group_b_cross_paradigm_or_non_zero_leak"]["ProvFusion (Native FP32, train_only)"]

        velox_resvs = [
            float(json.loads((VELOX_EXPORTS_DIR / f"{ds}_seed{seed}_timing.json").read_text())["peak_infer_gpu_resv_mib"])
            for seed in (0, 1, 2)
        ]
        assert len(set(velox_resvs)) == 1
        velox_resv_mib = velox_resvs[0]

        specs = [
            (
                "MSTC-PIDS",
                "Group A (Ours, Plan A alpha=1.00)",
                float(s["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_alloc_mib"]),
                float(s["MSTC-PIDS (Ours, Standardized Subprocess)"]["eval_resv_mib"]),
                g_a["MSTC-PIDS (Ours, alpha=1.00)"],
                "post_reset_evaluation_stage_peak",
            ),
            (
                "ORTHRUS",
                "Group A (Local 3-Seed)",
                float(s["Native_ORTHRUS (VMO)"]["eval_alloc_mib"]),
                float(s["Native_ORTHRUS (VMO)"]["eval_resv_mib"]),
                g_a["Native_ORTHRUS (VMO)"],
                "post_reset_evaluation_stage_peak",
            ),
            (
                "VELOX",
                "Group A (Local 3-Seed)",
                float(s["VELOX"]["eval_alloc_mib"]),
                velox_resv_mib,
                g_a["VELOX"],
                "post_reset_evaluation_stage_peak",
            ),
            (
                "ProvFusion",
                "Group B (Native FP32, train_only)",
                float(s["ProvFusion (Native FP32)"]["eval_alloc_mib"]),
                float(s["ProvFusion (Native FP32)"]["overall_resv_mib"]),
                pf_t1,
                "post_mae_reset_window_peak_embed_lp_train_infer_knn_agg_equals_overall",
            ),
        ]

        ds_rows: list[dict[str, Any]] = []
        for method, group_label, alloc_mib, resv_mib, t1_entry, vram_scope in specs:
            exp_alloc, exp_resv = expected_vram_mib[(ds, method)]
            assert abs(alloc_mib - exp_alloc) < 1e-6
            assert abs(resv_mib - exp_resv) < 1e-6

            ds_rows.append(
                {
                    "dataset": ds,
                    "method": method,
                    "group": group_label,
                    "reported_alloc_mib": alloc_mib,
                    "reported_resv_mib": resv_mib,
                    "reported_alloc_gib": alloc_mib / MIB_PER_GIB,
                    "reported_resv_gib": resv_mib / MIB_PER_GIB,
                    "best_seed": int(t1_entry["best_seed"]["seed"]),
                    "best_mcc": float(t1_entry["best_seed"]["mcc"]),
                    "mean_mcc": float(t1_entry["aggregate"]["mcc"]["mean"]),
                    "std_mcc": float(t1_entry["aggregate"]["mcc"]["std"]),
                    "vram_measurement_scope": vram_scope,
                }
            )

        # Verify Plan A MSTC-PIDS anchor values
        mstc_row = next(r for r in ds_rows if r["method"] == "MSTC-PIDS")
        if ds == "THEIA_E3":
            assert abs(mstc_row["best_mcc"] - 0.3590) < 5e-4
            assert abs(mstc_row["mean_mcc"] - 0.2301) < 5e-4
        else:
            assert abs(mstc_row["best_mcc"] - 0.2408) < 5e-4
            assert abs(mstc_row["mean_mcc"] - 0.0802) < 5e-4

        best_pareto = set(compute_pareto_frontier([(r["method"], r["reported_alloc_gib"], r["best_mcc"]) for r in ds_rows]))
        mean_pareto = set(compute_pareto_frontier([(r["method"], r["reported_alloc_gib"], r["mean_mcc"]) for r in ds_rows]))
        for r in ds_rows:
            r["on_pareto_best_seed"] = r["method"] in best_pareto
            r["on_pareto_mean_3seed"] = r["method"] in mean_pareto
        records.extend(ds_rows)

    return records


def write_source_csv(records: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "method",
        "group",
        "reported_alloc_mib",
        "reported_resv_mib",
        "reported_alloc_gib",
        "reported_resv_gib",
        "reported_alloc_gib_2dp",
        "reported_resv_gib_2dp",
        "best_seed",
        "best_mcc",
        "mean_mcc",
        "std_mcc",
        "on_pareto_best_seed",
        "on_pareto_mean_3seed",
        "vram_measurement_scope",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    "dataset": r["dataset"],
                    "method": r["method"],
                    "group": r["group"],
                    "reported_alloc_mib": f"{r['reported_alloc_mib']:.2f}",
                    "reported_resv_mib": f"{r['reported_resv_mib']:.2f}",
                    "reported_alloc_gib": f"{r['reported_alloc_gib']:.6f}",
                    "reported_resv_gib": f"{r['reported_resv_gib']:.6f}",
                    "reported_alloc_gib_2dp": f"{r['reported_alloc_gib']:.2f}",
                    "reported_resv_gib_2dp": f"{r['reported_resv_gib']:.2f}",
                    "best_seed": r["best_seed"],
                    "best_mcc": f"{r['best_mcc']:.4f}",
                    "mean_mcc": f"{r['mean_mcc']:.4f}",
                    "std_mcc": f"{r['std_mcc']:.4f}",
                    "on_pareto_best_seed": r["on_pareto_best_seed"],
                    "on_pareto_mean_3seed": r["on_pareto_mean_3seed"],
                    "vram_measurement_scope": r["vram_measurement_scope"],
                }
            )


def rect_overlap(a, b) -> tuple[float, float]:
    dx = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx, dy


def renderer_qa(fig) -> dict[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    forbidden_hits = []
    gb_hits = []
    rss_hits = []
    for item in fig.findobj(Text):
        txt = item.get_text().strip()
        if item.get_visible() and txt:
            low = txt.lower()
            if "accuracy" in low:
                forbidden_hits.append(txt)
            if " GB" in txt or "(GB" in txt or "GB)" in txt or txt.endswith("GB"):
                gb_hits.append(txt)
            if "rss" in low or "ram" in low:
                rss_hits.append(txt)
            bbox = Text.get_window_extent(item, renderer)
            if bbox.width > 0 and bbox.height > 0:
                texts.append((txt, float(item.get_fontsize()), bbox))

    canvas = fig.bbox
    margin_px = 4.0
    outside = [
        t
        for t, _, box in texts
        if box.x0 < margin_px or box.y0 < margin_px or box.x1 > canvas.x1 - margin_px or box.y1 > canvas.y1 - margin_px
    ]
    collisions = []
    for i, (t1, _, a) in enumerate(texts):
        for t2, _, b in texts[:i]:
            dx, dy = rect_overlap(a, b)
            denom = min(a.width * a.height, b.width * b.height)
            ov = (dx * dy / denom) if denom > 0 else 0.0
            if ov >= 0.05 and min(dx, dy) >= 1.0:
                collisions.append({"text_a": t1, "text_b": t2, "overlap": round(ov, 3)})

    min_pt = min((sz for _, sz, _ in texts), default=0.0)
    return {
        "text_items": len(texts),
        "minimum_font_pt": round(min_pt, 2),
        "outside_canvas": outside,
        "collisions": collisions,
        "forbidden_accuracy_hits": forbidden_hits,
        "forbidden_gb_hits": gb_hits,
        "forbidden_rss_hits": rss_hits,
        "qa_pass": (
            len(outside) == 0
            and len(collisions) == 0
            and len(forbidden_hits) == 0
            and len(gb_hits) == 0
            and len(rss_hits) == 0
        ),
    }


def build_and_export_figure2(records: list[dict[str, Any]]) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.18), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.978, bottom=0.265, top=0.815, wspace=0.13)

    sys_styles = {
        "MSTC-PIDS": (VERMILION, "o"),
        "ORTHRUS": (SLATE, "s"),
        "VELOX": (BLUE, "^"),
        "ProvFusion": (PURPLE, "D"),
    }

    for idx, (ax, ds) in enumerate(zip(axes, DATASETS)):
        ds_rows = [r for r in records if r["dataset"] == ds]
        by_name = {r["method"]: r for r in ds_rows}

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
            ax.set_ylabel("Node-Level Detection MCC")

        # RTX 4090 nominal 24 GiB VRAM ceiling reference line
        ax.axvline(24.0, color=RED_WARN, linestyle="--", linewidth=1.0, zorder=2)
        ax.axvspan(24.0, 29.0, color="#FEE2E2", alpha=0.42, zorder=0)
        ax.text(
            22.6,
            0.825,
            "RTX 4090\n24 GiB",
            ha="right",
            va="top",
            fontsize=6.7,
            color=RED_WARN,
            weight="bold",
        )

        # Best-Seed Pareto Frontier (strictly Best-Seed MCC only)
        best_frontier_rows = sorted(
            [r for r in ds_rows if r["on_pareto_best_seed"]],
            key=lambda r: r["reported_alloc_gib"],
        )
        ax.plot(
            [r["reported_alloc_gib"] for r in best_frontier_rows],
            [r["best_mcc"] for r in best_frontier_rows],
            linestyle=":",
            color="#64748B",
            linewidth=1.15,
            zorder=2,
        )

        # Plot all 4 locally measured RTX 4090 systems
        for r in ds_rows:
            name = r["method"]
            col, mk = sys_styles[name]
            x_gib = r["reported_alloc_gib"]
            y_best = r["best_mcc"]
            y_mean = r["mean_mcc"]

            ax.plot([x_gib, x_gib], [y_mean, y_best], color=col, linewidth=1.25, alpha=0.68, zorder=3)
            ax.scatter(
                [x_gib],
                [y_mean],
                s=34,
                marker=mk,
                facecolor="white",
                edgecolor=col,
                linewidths=1.15,
                zorder=4,
            )
            if name == "MSTC-PIDS":
                ax.scatter(
                    [x_gib],
                    [y_best],
                    s=115,
                    marker="o",
                    facecolor=mpl.colors.to_rgba(col, 0.14),
                    edgecolor=col,
                    linewidths=0.9,
                    zorder=3,
                )
            ax.scatter(
                [x_gib],
                [y_best],
                s=50 if name == "MSTC-PIDS" else 40,
                marker=mk,
                color=col,
                zorder=5,
            )

        m = by_name["MSTC-PIDS"]
        o = by_name["ORTHRUS"]
        v = by_name["VELOX"]
        p = by_name["ProvFusion"]

        if idx == 0:  # THEIA_E3
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['reported_alloc_gib']:.2f} GiB Alloc ({m['reported_resv_gib']:.2f} Resv)\n"
                f"Best {m['best_mcc']:.3f} (Mean {m['mean_mcc']:.3f})",
                xy=(m["reported_alloc_gib"], m["best_mcc"]),
                xytext=(0.59, 0.655),
                fontsize=6.2,
                color=VERMILION,
                weight="bold",
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"ORTHRUS\n{o['reported_alloc_gib']:.2f} GiB ({o['reported_resv_gib']:.2f} Resv)\n"
                f"Best {o['best_mcc']:.3f} (Mean {o['mean_mcc']:.3f})",
                xy=(o["reported_alloc_gib"], o["best_mcc"]),
                xytext=(1.10, 0.255),
                fontsize=6.15,
                color=SLATE,
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"VELOX\n{v['reported_alloc_gib']:.2f} GiB ({v['reported_resv_gib']:.2f} Resv)\n"
                f"Best {v['best_mcc']:.3f} (Mean {v['mean_mcc']:.3f})",
                xy=(v["reported_alloc_gib"], v["best_mcc"]),
                xytext=(21.5, 0.145),
                fontsize=6.15,
                color=BLUE,
                ha="right",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{p['reported_alloc_gib']:.2f} GiB Alloc ({p['reported_resv_gib']:.2f} Resv)\n"
                f"Best {p['best_mcc']:.3f} (Mean {p['mean_mcc']:.3f})",
                xy=(p["reported_alloc_gib"], p["best_mcc"]),
                xytext=(21.5, 0.565),
                fontsize=6.15,
                color=PURPLE,
                ha="right",
                va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
        else:  # THEIA_E5
            pct_lower = (1.0 - m["reported_alloc_mib"] / p["reported_alloc_mib"]) * 100.0
            assert f"{pct_lower:.1f}" == "91.1", f"Unexpected pct_lower: {pct_lower:.4f}"
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['reported_alloc_gib']:.2f} GiB Alloc ({m['reported_resv_gib']:.2f} Resv)\n"
                f"Best {m['best_mcc']:.3f} (Mean {m['mean_mcc']:.3f})\n"
                f"{pct_lower:.1f}% lower reported Alloc vs. ProvFusion",
                xy=(m["reported_alloc_gib"], m["best_mcc"]),
                xytext=(0.59, 0.615),
                fontsize=6.05,
                color=VERMILION,
                weight="bold",
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"VELOX\n{v['reported_alloc_gib']:.2f} GiB ({v['reported_resv_gib']:.2f} Resv)\n"
                f"Best {v['best_mcc']:.3f} (Mean {v['mean_mcc']:.3f})",
                xy=(v["reported_alloc_gib"], v["best_mcc"]),
                xytext=(1.70, 0.365),
                fontsize=6.1,
                color=BLUE,
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ORTHRUS\n{o['reported_alloc_gib']:.2f} GiB ({o['reported_resv_gib']:.2f} Resv)\n"
                f"Best {o['best_mcc']:.3f} (Mean {o['mean_mcc']:.3f})",
                xy=(o["reported_alloc_gib"], o["best_mcc"]),
                xytext=(11.3, 0.135),
                fontsize=6.1,
                color=SLATE,
                ha="right",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{p['reported_alloc_gib']:.2f} GiB Alloc ({p['reported_resv_gib']:.2f} Resv)\n"
                f"Best {p['best_mcc']:.3f} (Mean {p['mean_mcc']:.3f})",
                xy=(p["reported_alloc_gib"], p["best_mcc"]),
                xytext=(21.8, 0.585),
                fontsize=6.1,
                color=PURPLE,
                ha="right",
                va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )

    fig.text(
        0.53,
        0.165,
        "Reported Peak GPU Memory Allocated (GiB, log scale)",
        ha="center",
        fontsize=8.0,
    )

    legend_handles = [
        Line2D([], [], marker="o", color=VERMILION, linestyle="none", markersize=5.5, label="MSTC-PIDS (Ours, α=1.00)"),
        Line2D([], [], marker="s", color=SLATE, linestyle="none", markersize=5.0, label="ORTHRUS"),
        Line2D([], [], marker="^", color=BLUE, linestyle="none", markersize=5.2, label="VELOX"),
        Line2D([], [], marker="D", color=PURPLE, linestyle="none", markersize=5.0, label="ProvFusion (Group B FP32)"),
        Line2D(
            [],
            [],
            marker="o",
            color="#475569",
            markerfacecolor="white",
            linestyle="none",
            markersize=5.0,
            label="Filled: Best Seed / Open: 3-Seed Mean",
        ),
        Line2D([], [], linestyle=":", color="#64748B", linewidth=1.2, label="Best-Seed Pareto Frontier"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.992),
        ncols=3,
        columnspacing=1.0,
        handletextpad=0.35,
        labelspacing=0.35,
    )

    fig.text(
        0.50,
        0.015,
        "Single RTX 4090 (24 GiB; 1 GiB = 1,024 MiB). Dotted line: Best-Seed Pareto frontier (E5 3-Seed Mean: MSTC-PIDS → VELOX); throughput halo omitted.\n"
        "MSTC-PIDS, ORTHRUS, and VELOX report post-reset evaluation-stage peaks. ProvFusion reports its post-MAE-reset window peak,\n"
        "including embedding extraction, link-prediction training/inference, kNN, and aggregation, which also equals its overall peak.",
        ha="center",
        va="bottom",
        fontsize=5.9,
        color="#475569",
        linespacing=1.32,
    )

    qa = renderer_qa(fig)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_SVG)
    fig.savefig(OUT_PNG, dpi=600)
    plt.close(fig)

    with Image.open(OUT_PNG) as im:
        dpi_info = im.info.get("dpi", (0, 0))
        png_size = im.size

    svg_root = ET.parse(OUT_SVG).getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    svg_texts = svg_root.findall(".//svg:text", ns)
    svg_text_str = "\n".join("".join(el.itertext()) for el in svg_texts)

    qa["outputs"] = {
        "pdf": {"path": str(OUT_PDF), "bytes": OUT_PDF.stat().st_size},
        "svg": {"path": str(OUT_SVG), "bytes": OUT_SVG.stat().st_size, "editable_text_elements": len(svg_texts)},
        "png": {
            "path": str(OUT_PNG),
            "bytes": OUT_PNG.stat().st_size,
            "width_px": png_size[0],
            "height_px": png_size[1],
            "dpi": [round(float(dpi_info[0]), 2), round(float(dpi_info[1]), 2)],
        },
        "csv": {"path": str(OUT_CSV), "bytes": OUT_CSV.stat().st_size},
    }
    qa["svg_contains_standalone_GB"] = (" GB" in svg_text_str) or ("(GB" in svg_text_str)
    qa["svg_contains_RSS_or_RAM"] = ("rss" in svg_text_str.lower()) or ("ram" in svg_text_str.lower())
    qa["svg_contains_OOM"] = "OOM" in svg_text_str
    assert qa["qa_pass"], f"Figure 2 renderer QA failed: {qa}"
    assert len(svg_texts) > 20
    assert abs(qa["outputs"]["png"]["dpi"][0] - 600.0) < 1.0
    assert not qa["svg_contains_standalone_GB"]
    assert not qa["svg_contains_RSS_or_RAM"]
    assert not qa["svg_contains_OOM"]
    return qa


def main() -> None:
    records = load_verified_source_data()
    write_source_csv(records)
    qa = build_and_export_figure2(records)
    print(json.dumps(qa, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
