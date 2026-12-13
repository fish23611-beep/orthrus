#!/usr/bin/env python3
"""Figure 2 Rev 3 for Plan A, derived from the accepted Rev 2 layout."""

from __future__ import annotations

import os
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".cache/mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(OUT_DIR / ".cache"))

import csv
import json
import xml.etree.ElementTree as ET
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, NullLocator
from PIL import Image

REV2_CSV = OUT_DIR.parent / "figure2_rev2_20261206/figure2_verified_source_data.csv"
OUT_PDF = OUT_DIR / "Figure2_Pareto_Mean_First_Rev3.pdf"
OUT_SVG = OUT_DIR / "Figure2_Pareto_Mean_First_Rev3.svg"
OUT_PNG = OUT_DIR / "Figure2_Pareto_Mean_First_Rev3.png"
OUT_CSV = OUT_DIR / "figure2_mean_first_source_data.csv"
TABLE_NAMES = {"MSTC-PIDS": "MSTC-PIDS (Ours)", "ProvFusion": "ProvFusion (Group B FP32)"}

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


def compute_pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort the nondominated rows by reported Allocated memory."""
    def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
        lx, rx = left["reported_alloc_gib"], right["reported_alloc_gib"]
        ly, ry = left["mean_mcc"], right["mean_mcc"]
        return lx <= rx and ly >= ry and (lx < rx or ly > ry)

    frontier = [row for row in rows if not any(dominates(other, row) for other in rows)]
    return sorted(frontier, key=lambda row: (row["reported_alloc_gib"], row["method"]))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_verified_source_data() -> list[dict[str, Any]]:
    main = {
        (r["Dataset"], r["Method"]): r for r in read_csv(OUT_DIR / "Table2_Main_Mean_SD.csv")
        if r["Data Origin"] == "Local"
    }
    best = {
        (r["Dataset"], r["Method"]): r for r in read_csv(OUT_DIR / "TableS2_Best_Seed_Results.csv")
    }
    records = []
    for prior in read_csv(REV2_CSV):
        dataset, method = prior["dataset"], prior["method"]
        key = (dataset, TABLE_NAMES.get(method, method))
        allocated = float(prior["reported_alloc_mib"])
        reserved = float(prior["reported_resv_mib"])
        records.append({
            "dataset": dataset,
            "method": method,
            "group": prior["group"],
            "reported_alloc_mib": allocated,
            "reported_resv_mib": reserved,
            "reported_alloc_gib": allocated / MIB_PER_GIB,
            "reported_resv_gib": reserved / MIB_PER_GIB,
            "best_seed": int(best[key]["Seed"]),
            "best_mcc": float(best[key]["MCC"]),
            "mean_mcc": float(main[key]["MCC Mean"]),
            "std_mcc": float(main[key]["MCC SD"]),
            "vram_measurement_scope": prior["vram_measurement_scope"],
        })
    for dataset in DATASETS:
        rows = [row for row in records if row["dataset"] == dataset]
        frontier = compute_pareto_frontier(rows)
        for row in rows:
            row["on_pareto_mean_3seed"] = row in frontier
    return records


def write_source_csv(records: list[dict[str, Any]]) -> None:
    with OUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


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

        # Nondominated configurations by full-precision three-seed mean MCC.
        frontier = compute_pareto_frontier(ds_rows)
        ax.plot(
            [r["reported_alloc_gib"] for r in frontier],
            [r["mean_mcc"] for r in frontier],
            linestyle=":",
            color="#64748B",
            linewidth=1.15,
            zorder=2,
        )

        for r in ds_rows:
            name = r["method"]
            col, mk = sys_styles[name]
            x_gib, y_mean, y_best = r["reported_alloc_gib"], r["mean_mcc"], r["best_mcc"]
            ax.plot([x_gib, x_gib], [y_mean, y_best], color=col, linewidth=0.75, alpha=0.32, zorder=3)
            # In E3 the two ORTHRUS points are less than one marker apart.
            # A larger transparent outline keeps both exact coordinates visible.
            nearby_orthrus = ds == "THEIA_E3" and name == "ORTHRUS"
            ax.scatter(
                [x_gib], [y_best], s=88 if nearby_orthrus else 34, marker=mk,
                facecolor="none" if nearby_orthrus else "white", edgecolor=col,
                linewidths=0.95 if nearby_orthrus else 1.15, zorder=6 if nearby_orthrus else 4,
            )
            if name == "MSTC-PIDS":
                ax.scatter(
                    [x_gib], [y_mean], s=115, marker=mk,
                    facecolor=mpl.colors.to_rgba(col, 0.14), edgecolor=col,
                    linewidths=0.9, zorder=3,
                )
            ax.scatter(
                [x_gib], [y_mean], s=50 if name == "MSTC-PIDS" else 40,
                marker=mk, color=col, zorder=5,
            )

        m = by_name["MSTC-PIDS"]
        o = by_name["ORTHRUS"]
        v = by_name["VELOX"]
        p = by_name["ProvFusion"]

        if idx == 0:  # THEIA_E3
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['reported_alloc_gib']:.2f} GiB Alloc ({m['reported_resv_gib']:.2f} Resv)\n"
                f"Mean MCC {m['mean_mcc']:.3f} (Best {m['best_mcc']:.3f})",
                xy=(m["reported_alloc_gib"], m["mean_mcc"]),
                xytext=(0.59, 0.685),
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
                f"Mean MCC {o['mean_mcc']:.3f} (Best {o['best_mcc']:.3f})",
                xy=(o["reported_alloc_gib"], o["mean_mcc"]),
                xytext=(1.30, 0.255),
                fontsize=6.15,
                color=SLATE,
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"VELOX\n{v['reported_alloc_gib']:.2f} GiB ({v['reported_resv_gib']:.2f} Resv)\n"
                f"Mean MCC {v['mean_mcc']:.3f} (Best {v['best_mcc']:.3f})",
                xy=(v["reported_alloc_gib"], v["mean_mcc"]),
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
                f"Mean MCC {p['mean_mcc']:.3f} (Best {p['best_mcc']:.3f})",
                xy=(p["reported_alloc_gib"], p["mean_mcc"]),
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
            ax.annotate(
                f"MSTC-PIDS (Ours)\n{m['reported_alloc_gib']:.2f} GiB Alloc ({m['reported_resv_gib']:.2f} Resv)\n"
                f"Mean MCC {m['mean_mcc']:.3f} (Best {m['best_mcc']:.3f})\n"
                f"{pct_lower:.1f}% lower reported Alloc vs. ProvFusion",
                xy=(m["reported_alloc_gib"], m["mean_mcc"]),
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
                f"Mean MCC {v['mean_mcc']:.3f} (Best {v['best_mcc']:.3f})",
                xy=(v["reported_alloc_gib"], v["mean_mcc"]),
                xytext=(1.70, 0.365),
                fontsize=6.1,
                color=BLUE,
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65, "relpos": (0.14, 0.0)},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ORTHRUS\n{o['reported_alloc_gib']:.2f} GiB ({o['reported_resv_gib']:.2f} Resv)\n"
                f"Mean MCC {o['mean_mcc']:.3f} (Best {o['best_mcc']:.3f})",
                xy=(o["reported_alloc_gib"], o["mean_mcc"]),
                xytext=(16.0, 0.193),
                fontsize=6.1,
                color=SLATE,
                ha="right",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B)\n{p['reported_alloc_gib']:.2f} GiB Alloc ({p['reported_resv_gib']:.2f} Resv)\n"
                f"Mean MCC {p['mean_mcc']:.3f} (Best {p['best_mcc']:.3f})",
                xy=(p["reported_alloc_gib"], p["mean_mcc"]),
                xytext=(21.8, 0.585),
                fontsize=6.1,
                color=PURPLE,
                ha="right",
                va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70,
                            "relpos": (0.95, 0.0), "connectionstyle": "arc3,rad=-0.25"},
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
            label="Filled: 3-Seed Mean / Open: Best Seed",
        ),
        Line2D([], [], linestyle=":", color="#64748B", linewidth=1.2, label="Pareto Frontier (3-Seed Mean MCC)"),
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
        "Dotted lines connect nondominated configurations by three-seed mean MCC and reported peak Allocated memory.\n"
        "MSTC-PIDS, ORTHRUS, and VELOX report post-reset evaluation-stage peaks. ProvFusion reports its post-MAE-reset window peak,\n"
        "including embedding extraction, link-prediction training/inference, kNN, and aggregation, which also equals its overall peak.\n"
        "The E5 percentage compares reported peaks across these measurement windows.",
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
    return qa


def main() -> None:
    records = load_verified_source_data()
    write_source_csv(records)
    qa = build_and_export_figure2(records)
    print(json.dumps(qa, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
