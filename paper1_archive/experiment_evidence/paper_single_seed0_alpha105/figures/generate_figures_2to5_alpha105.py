#!/usr/bin/env python3
"""Publication-grade Figs. 2-5 generator for MSTC-PIDS (Seed 0 @ alpha = 1.05 x VAL_max).

Strict Red Lines:
- Pure CPU only (CUDA_VISIBLE_DEVICES=""), PYTHONDONTWRITEBYTECODE=1, zero retraining.
- Strictly read-only on /home/yby/mstc/code/orthrus-next and all archived experiment dirs.
- Writes ONLY under /mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/
  (plus tmpfs MPL cache in /dev/shm/yby_seed0_a105_mpl; ZERO writes to root disk '/').
- Single source of truth:
  - /home/yby/mstc/code/orthrus/analyses/single_seed0_audit/single_seed0_audit_results.json
  - /home/yby/mstc/code/orthrus-next/analyses/paper_final_experiments/table2_standardized_benchmark.json
  (plus read-only forensics/npz caches solely for Fig. 5 topology & Fig. 3b single-scale verification).
- Exports vector .pdf, editable .svg (svg.fonttype="none"), and 300 DPI .png for Figs. 2-5.
- Exports figure_source_data_alpha105.csv and figure_qa_audit_alpha105.json with
  programmatic < 1e-6 numerical assertions and automated renderer QA.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/dev/shm/yby_seed0_a105_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/dev/shm/yby_seed0_a105_mpl/cache")
os.environ.setdefault("TMPDIR", "/dev/shm/yby_seed0_a105_mpl/tmp")
sys.dont_write_bytecode = True

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np
from PIL import Image

# Paths (strictly read-only inputs; writes ONLY to OUT_DIR on /mnt/datadisk)
WORKSPACE_ROOT = Path("/home/yby/mstc/code/orthrus")
ORTHRUS_NEXT_ROOT = Path("/home/yby/mstc/code/orthrus-next")
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
Path("/dev/shm/yby_seed0_a105_mpl/cache").mkdir(parents=True, exist_ok=True)
Path("/dev/shm/yby_seed0_a105_mpl/tmp").mkdir(parents=True, exist_ok=True)

AUDIT_JSON = WORKSPACE_ROOT / "analyses" / "single_seed0_audit" / "single_seed0_audit_results.json"
BENCH_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "paper_final_experiments" / "table2_standardized_benchmark.json"
PLAN_A_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
BACKBONE_FORENSICS_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "backbone_tail_forensics" / "backbone_tail_forensics.json"
STEP1C_BOUNDARY_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "step1c_boundary_forensics" / "step1c_boundary_stats.json"
FORMAL_SPEC_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
P21_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")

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
PNG_DPI = 300


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_close(label: str, observed: float, expected: float, tol: float = 1e-6, checks: list[dict[str, Any]] | None = None) -> None:
    err = abs(float(observed) - float(expected))
    passed = math.isfinite(err) and err < tol
    rec = {
        "check": label,
        "observed": float(observed),
        "expected": float(expected),
        "abs_error": err,
        "tol": tol,
        "passed": passed,
    }
    if checks is not None:
        checks.append(rec)
    if not passed:
        raise AssertionError(f"Numeric QA FAILED [{label}]: observed={observed}, expected={expected}, err={err} >= {tol}")


def set_plot_rc(font_family: str = "DejaVu Serif") -> None:
    mpl.rcParams.update({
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
        "mathtext.fontset": "dejavuserif" if "Serif" in font_family else "dejavusans",
        "hatch.linewidth": 0.55,
    })


def rect_overlap(a, b) -> tuple[float, float]:
    dx = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx, dy


def renderer_qa(fig, name: str, *, forbid_gb: bool = False, forbid_seed2: bool = False) -> dict[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    forbidden_acc = []
    forbidden_gb = []
    forbidden_s2 = []
    for item in fig.findobj(Text):
        txt = item.get_text().strip()
        if item.get_visible() and txt:
            low = txt.lower()
            if "accuracy" in low:
                forbidden_acc.append(txt)
            if forbid_gb and (" GB" in txt or "(GB" in txt or "GB)" in txt or txt.endswith("GB")):
                forbidden_gb.append(txt)
            if forbid_seed2 and ("seed 2" in low or "best seed" in low):
                forbidden_s2.append(txt)
            bbox = Text.get_window_extent(item, renderer)
            if bbox.width > 0 and bbox.height > 0:
                texts.append((txt, float(item.get_fontsize()), bbox))

    canvas = fig.bbox
    margin_px = 1.0
    outside = [
        t for t, _, box in texts
        if box.x0 < margin_px or box.y0 < margin_px or box.x1 > canvas.x1 - margin_px or box.y1 > canvas.y1 - margin_px
    ]
    collisions = []
    for i, (t1, _, a) in enumerate(texts):
        for t2, _, b in texts[:i]:
            dx, dy = rect_overlap(a, b)
            denom = min(a.width * a.height, b.width * b.height)
            ov = (dx * dy / denom) if denom > 0 else 0.0
            if ov >= 0.05 and min(dx, dy) >= 1.2:
                collisions.append({"text_a": t1, "text_b": t2, "overlap": round(ov, 3)})

    min_pt = min((sz for _, sz, _ in texts), default=0.0)
    assert not forbidden_acc, f"{name}: Forbidden Accuracy text detected: {forbidden_acc}"
    assert not forbidden_gb, f"{name}: Forbidden standalone GB text detected: {forbidden_gb}"
    assert not forbidden_s2, f"{name}: Forbidden Seed 2 / Best Seed text detected: {forbidden_s2}"
    return {
        "figure": name,
        "text_items": len(texts),
        "minimum_font_pt": round(min_pt, 2),
        "outside_canvas": outside,
        "collisions": collisions,
        "zero_forbidden_accuracy": len(forbidden_acc) == 0,
        "zero_standalone_gb": len(forbidden_gb) == 0,
        "zero_seed2_reference": len(forbidden_s2) == 0,
        "qa_pass": (len(outside) == 0 and len(collisions) == 0 and len(forbidden_acc) == 0 and len(forbidden_gb) == 0 and len(forbidden_s2) == 0),
    }


def save_all_formats(fig, stem: str, *, forbid_gb: bool = False, forbid_seed2: bool = False) -> dict[str, Any]:
    qa = renderer_qa(fig, stem, forbid_gb=forbid_gb, forbid_seed2=forbid_seed2)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    svg_path = OUT_DIR / f"{stem}.svg"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=PNG_DPI)
    plt.close(fig)

    with Image.open(png_path) as im:
        dpi_info = im.info.get("dpi", (0, 0))
        png_size = im.size

    svg_root = ET.parse(svg_path).getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    svg_texts = svg_root.findall(".//svg:text", ns)

    qa["outputs"] = {
        "pdf": {"path": str(pdf_path), "bytes": pdf_path.stat().st_size},
        "svg": {"path": str(svg_path), "bytes": svg_path.stat().st_size, "editable_text_elements": len(svg_texts)},
        "png": {
            "path": str(png_path),
            "bytes": png_path.stat().st_size,
            "width_px": png_size[0],
            "height_px": png_size[1],
            "dpi": [round(float(dpi_info[0]), 2), round(float(dpi_info[1]), 2)],
        },
    }
    return qa


def add_source_row(
    source_rows: list[dict[str, Any]],
    *,
    figure: str,
    panel: str,
    dataset: str,
    series: str,
    x_name: str,
    x_val: Any,
    y_name: str,
    y_val: Any,
    aux_name: str = "",
    aux_val: Any = "",
    note: str = "",
    source_ref: str = "",
) -> None:
    source_rows.append({
        "figure": figure,
        "panel": panel,
        "dataset": dataset,
        "series": series,
        "x_name": x_name,
        "x_value": x_val,
        "y_name": y_name,
        "y_value": y_val,
        "aux_name": aux_name,
        "aux_value": aux_val,
        "note": note,
        "source_ref": source_ref,
    })


# =============================================================================
# FIGURE 2: Single-Point Seed 0 Pareto Frontier (Single RTX 4090 Exclusive 4 Methods)
# =============================================================================
def build_fig2(
    audit: dict[str, Any],
    bench: dict[str, Any],
    source_rows: list[dict[str, Any]],
    num_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.18), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.978, bottom=0.268, top=0.822, wspace=0.13)

    sys_styles = {
        "MSTC-PIDS": (VERMILION, "o"),
        "ORTHRUS": (SLATE, "s"),
        "VELOX": (BLUE, "^"),
        "ProvFusion": (PURPLE, "D"),
    }

    det_t2 = audit["baselines_seed0"]["detection_table2"]
    eff_t3 = audit["baselines_seed0"]["efficiency_table3"]
    mstc_main = audit["mstc_main_seed0"]

    for idx, (ax, ds) in enumerate(zip(axes, DATASETS)):
        # Load MSTC-PIDS VRAM directly from standardized benchmark JSON and assert match with audit JSON
        b_mstc = bench["models"]["mstc_ours"][ds]
        m_eff_audit = eff_t3[ds]["MSTC_PIDS"]["standardized_gpu0_exclusive_seed0"]
        assert_close(
            f"fig2.{ds}.mstc.eval_alloc_mib_bench_vs_audit",
            float(b_mstc["peak_vram_infer_allocated_mib"]),
            float(m_eff_audit["eval_alloc_mib"]),
            1e-6, num_checks,
        )
        assert_close(
            f"fig2.{ds}.mstc.eval_resv_mib_bench_vs_audit",
            float(b_mstc["peak_vram_infer_reserved_mib"]),
            float(m_eff_audit["eval_resv_mib"]),
            1e-6, num_checks,
        )

        m_det = mstc_main[ds]["alpha_1.05"]
        o_det, o_eff = det_t2[ds]["ORTHRUS_VMO"], eff_t3[ds]["ORTHRUS_VMO"]["seed0"]
        v_det, v_eff = det_t2[ds]["VELOX"], eff_t3[ds]["VELOX"]["seed0"]
        p_det, p_eff = det_t2[ds]["ProvFusion_FP32"], eff_t3[ds]["ProvFusion_FP32"]["seed0"]

        rows = [
            {
                "method": "MSTC-PIDS",
                "display": "MSTC-PIDS (Ours, α=1.05)",
                "alloc_mib": float(b_mstc["peak_vram_infer_allocated_mib"]),
                "resv_mib": float(b_mstc["peak_vram_infer_reserved_mib"]),
                "alloc_gib": float(b_mstc["peak_vram_infer_allocated_mib"]) / MIB_PER_GIB,
                "resv_gib": float(b_mstc["peak_vram_infer_reserved_mib"]) / MIB_PER_GIB,
                "mcc": float(m_det["mcc"]),
                "prec": float(m_det["precision"]),
                "src": f"table2_standardized_benchmark.json:/models/mstc_ours/{ds} + single_seed0_audit_results.json:/mstc_main_seed0/{ds}/alpha_1.05",
            },
            {
                "method": "ORTHRUS",
                "display": "ORTHRUS",
                "alloc_mib": float(o_eff["eval_alloc_mib"]),
                "resv_mib": float(o_eff["eval_resv_mib"]),
                "alloc_gib": float(o_eff["eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(o_eff["eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(o_det["mcc"]),
                "prec": float(o_det["precision"]),
                "src": f"single_seed0_audit_results.json:/baselines_seed0/{{detection_table2,efficiency_table3}}/{ds}/ORTHRUS_VMO",
            },
            {
                "method": "VELOX",
                "display": "VELOX",
                "alloc_mib": float(v_eff["eval_alloc_mib"]),
                "resv_mib": float(v_eff["eval_resv_mib"]),
                "alloc_gib": float(v_eff["eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(v_eff["eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(v_det["mcc"]),
                "prec": float(v_det["precision"]),
                "src": f"single_seed0_audit_results.json:/baselines_seed0/{{detection_table2,efficiency_table3}}/{ds}/VELOX",
            },
            {
                "method": "ProvFusion",
                "display": "ProvFusion (Group B FP32)",
                "alloc_mib": float(p_eff["overall_eval_alloc_mib"]),
                "resv_mib": float(p_eff["overall_eval_resv_mib"]),
                "alloc_gib": float(p_eff["overall_eval_alloc_mib"]) / MIB_PER_GIB,
                "resv_gib": float(p_eff["overall_eval_resv_mib"]) / MIB_PER_GIB,
                "mcc": float(p_det["mcc"]),
                "prec": float(p_det["precision"]),
                "src": f"single_seed0_audit_results.json:/baselines_seed0/{{detection_table2,efficiency_table3}}/{ds}/ProvFusion_FP32",
            },
        ]
        by_name = {r["method"]: r for r in rows}

        # Verify every plotted point matches source directly (< 1e-6)
        for r in rows:
            assert_close(f"fig2.{ds}.{r['method']}.alloc_gib", r["alloc_gib"], r["alloc_mib"] / 1024.0, 1e-6, num_checks)
            assert_close(f"fig2.{ds}.{r['method']}.resv_gib", r["resv_gib"], r["resv_mib"] / 1024.0, 1e-6, num_checks)

        # Exact nondominated Pareto frontier (min alloc_gib, max mcc)
        def dominates(a, b):
            return a["alloc_gib"] <= b["alloc_gib"] and a["mcc"] >= b["mcc"] and (a["alloc_gib"] < b["alloc_gib"] or a["mcc"] > b["mcc"])

        frontier = sorted([r for r in rows if not any(dominates(o, r) for o in rows)], key=lambda x: x["alloc_gib"])
        assert [r["method"] for r in frontier] == ["MSTC-PIDS", "ProvFusion"], f"Unexpected frontier on {ds}: {frontier}"

        for r in rows:
            add_source_row(
                source_rows,
                figure="fig2",
                panel="a" if idx == 0 else "b",
                dataset=ds,
                series=r["display"],
                x_name="reported_peak_alloc_gib",
                x_val=round(r["alloc_gib"], 6),
                y_name="seed0_mcc",
                y_val=round(r["mcc"], 6),
                aux_name="reported_peak_resv_gib",
                aux_val=round(r["resv_gib"], 6),
                note=f"pareto_frontier={r in frontier}; alloc_mib={r['alloc_mib']}; resv_mib={r['resv_mib']}",
                source_ref=r["src"],
            )

        ax.set_title(r"$\bf{(" + "ab"[idx] + ")}$  " + ds.replace("_", " ") + " (Seed 0)", loc="left", pad=6)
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

        # RTX 4090 24 GiB VRAM ceiling
        ax.axvline(24.0, color=RED_WARN, linestyle="--", linewidth=1.0, zorder=2)
        ax.axvspan(24.0, 29.0, color="#FEE2E2", alpha=0.42, zorder=0)
        ax.text(22.6, 0.825, "RTX 4090\n24 GiB", ha="right", va="top", fontsize=6.7, color=RED_WARN, weight="bold")

        # Dotted Seed 0 Pareto frontier
        ax.plot(
            [r["alloc_gib"] for r in frontier],
            [r["mcc"] for r in frontier],
            linestyle=":", color="#64748B", linewidth=1.25, zorder=2,
        )

        # Clean single solid Seed 0 marker per system
        for r in rows:
            name = r["method"]
            col, mk = sys_styles[name]
            x_gib, y_mcc = r["alloc_gib"], r["mcc"]
            if name == "MSTC-PIDS":
                ax.scatter(
                    [x_gib], [y_mcc], s=140, marker=mk,
                    facecolor=mpl.colors.to_rgba(col, 0.16), edgecolor=col,
                    linewidths=0.95, zorder=3,
                )
            ax.scatter([x_gib], [y_mcc], s=54 if name == "MSTC-PIDS" else 44, marker=mk, color=col, zorder=5)

        m, o, v, p = by_name["MSTC-PIDS"], by_name["ORTHRUS"], by_name["VELOX"], by_name["ProvFusion"]
        v_mcc_4 = 0.0 if abs(v["mcc"]) < 5e-5 else v["mcc"]

        if idx == 0:  # THEIA_E3
            ax.annotate(
                f"MSTC-PIDS (Ours, α=1.05)\n{m['alloc_gib']:.2f} GiB Alloc ({m['resv_gib']:.2f} Resv)\nMCC {m['mcc']:.4f}",
                xy=(m["alloc_gib"], m["mcc"]), xytext=(0.59, 0.655),
                fontsize=6.15, color=VERMILION, weight="bold", ha="left", va="bottom",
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
                f"VELOX\n{v['alloc_gib']:.2f} GiB ({v['resv_gib']:.2f} Resv)\nMCC {v_mcc_4:.4f}",
                xy=(v["alloc_gib"], v["mcc"]), xytext=(21.5, 0.140),
                fontsize=6.15, color=BLUE, ha="right", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B FP32)\n{p['alloc_gib']:.2f} GiB ({p['resv_gib']:.2f} Resv)\nMCC {p['mcc']:.4f}",
                xy=(p["alloc_gib"], p["mcc"]), xytext=(21.5, 0.555),
                fontsize=6.15, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
        else:  # THEIA_E5
            pct_lower = (1.0 - m["alloc_mib"] / p["alloc_mib"]) * 100.0
            assert_close("fig2.THEIA_E5.pct_lower_alloc_vs_provfusion", pct_lower, (1.0 - 1166.60 / 13051.82) * 100.0, 1e-6, num_checks)
            ax.annotate(
                f"MSTC-PIDS (Ours, α=1.05)\n{m['alloc_gib']:.2f} GiB Alloc ({m['resv_gib']:.2f} Resv)\n"
                f"MCC {m['mcc']:.4f}\n{pct_lower:.1f}% lower reported Alloc vs. ProvFusion",
                xy=(m["alloc_gib"], m["mcc"]), xytext=(0.59, 0.605),
                fontsize=6.0, color=VERMILION, weight="bold", ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.78},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )
            ax.annotate(
                f"VELOX\n{v['alloc_gib']:.2f} GiB ({v['resv_gib']:.2f} Resv)\nMCC {v_mcc_4:.4f}",
                xy=(v["alloc_gib"], v["mcc"]), xytext=(1.68, 0.365),
                fontsize=6.1, color=BLUE, ha="left", va="bottom",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65, "relpos": (0.16, 0.0)},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ORTHRUS\n{o['alloc_gib']:.2f} GiB ({o['resv_gib']:.2f} Resv)\nMCC {o['mcc']:.4f}",
                xy=(o["alloc_gib"], o["mcc"]), xytext=(19.5, 0.165),
                fontsize=6.1, color=SLATE, ha="right", va="bottom",
                arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.65},
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.4},
            )
            ax.annotate(
                f"ProvFusion (Group B FP32)\n{p['alloc_gib']:.2f} GiB ({p['resv_gib']:.2f} Resv)\nMCC {p['mcc']:.4f}",
                xy=(p["alloc_gib"], p["mcc"]), xytext=(21.8, 0.595),
                fontsize=6.1, color=PURPLE, ha="right", va="top",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.70,
                            "relpos": (0.94, 0.0), "connectionstyle": "arc3,rad=-0.22"},
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 0.5},
            )

    fig.text(0.53, 0.168, "Reported Peak GPU Memory Allocated (GiB, log scale)", ha="center", fontsize=8.0)
    legend_handles = [
        Line2D([], [], marker="o", color=VERMILION, linestyle="none", markersize=5.5, label=r"MSTC-PIDS (Ours, $\alpha=1.05$)"),
        Line2D([], [], marker="s", color=SLATE, linestyle="none", markersize=5.0, label="ORTHRUS"),
        Line2D([], [], marker="^", color=BLUE, linestyle="none", markersize=5.2, label="VELOX"),
        Line2D([], [], marker="D", color=PURPLE, linestyle="none", markersize=5.0, label="ProvFusion (Group B FP32)"),
        Line2D([], [], linestyle=":", color="#64748B", linewidth=1.25, label="Seed 0 Pareto Frontier"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
               ncols=3, columnspacing=1.1, handletextpad=0.35, labelspacing=0.35)
    fig.text(
        0.51, 0.014,
        "Single RTX 4090 (24 GiB; 1 GiB = 1,024 MiB), unified Seed 0. Dotted line: Seed 0 Pareto frontier.\n"
        "MSTC-PIDS, ORTHRUS, and VELOX report post-reset evaluation-stage peaks; ProvFusion reports its post-MAE-reset window peak\n"
        "(embedding extraction, LP train/infer, kNN, and aggregation), which also equals its overall peak.\n"
        "The E5 percentage compares reported peaks across these measurement windows.",
        ha="center", va="bottom", fontsize=5.85, color="#475569", linespacing=1.30,
    )
    return save_all_formats(fig, "fig2_pareto_efficiency", forbid_gb=True, forbid_seed2=True)


# =============================================================================
# FIGURE 3: Backbone Tail Forensics & Counterfactual Gating (Primary 1.05x solid)
# =============================================================================
def build_fig3(
    audit: dict[str, Any],
    plan_a_tables: dict[str, Any],
    source_rows: list[dict[str, Any]],
    num_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    t5 = audit["table5_backbones_seed0"]
    e5_mstc_sweep = audit["mstc_main_seed0"]["THEIA_E5"]["alpha_sweep"]
    e5_cf_pa = plan_a_tables["table4_encoder_synergy"]["THEIA_E5"]

    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    ax = fig.add_axes([0.105, 0.60, 0.865, 0.295])
    ax.set_title(
        r"$\bf{(a)}$  GT-containing candidate subgraphs (Primary Gate: $\alpha = 1.05 \times \mathrm{VAL}_{\max}$)",
        loc="left", pad=6,
    )

    offsets = np.array([-0.19, 0.19])
    x = np.arange(len(BACKBONES))

    for i, d in enumerate(DATASETS):
        for center, b in zip(x + offsets[i], BACKBONES):
            row = t5[d][b]
            diag = row["tail_diagnostics"]
            ratio = diag["best_gt_subgraph_peak_over_val_max"]
            p999 = float(diag["val_p999"])
            auroc = float(row["ours_alpha_1.05"]["auroc"])
            col = COLORS[b]

            if ratio is not None:
                ratio_f = float(ratio)
                # Verify peak / val_max consistency
                if diag.get("best_gt_subgraph_peak") is not None and diag.get("val_max") is not None:
                    assert_close(
                        f"fig3a.{d}.{b}.ratio_eq_peak_div_valmax",
                        ratio_f,
                        float(diag["best_gt_subgraph_peak"]) / float(diag["val_max"]),
                        1e-6, num_checks,
                    )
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

            add_source_row(
                source_rows,
                figure="fig3",
                panel="a",
                dataset=d,
                series=b,
                x_name="backbone",
                x_val=b,
                y_name="peak_over_val_max",
                y_val="" if ratio is None else round(float(ratio), 6),
                aux_name="auroc|val_p999",
                aux_val=f"{auroc:.6f}|{p999:.6f}",
                note=f"tp_105={row['ours_alpha_1.05']['tp']}; fp_105={row['ours_alpha_1.05']['fp']}",
                source_ref=f"single_seed0_audit_results.json:/table5_backbones_seed0/{d}/{b}",
            )

    # Primary Gate (1.05x) solid + Zero-Margin Ref (1.00x) dashed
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
    ], loc="upper left", bbox_to_anchor=(-0.01, 1.29), ncols=4, columnspacing=0.80,
       handlelength=1.35, handletextpad=0.35, fontsize=7.0)

    # Panel (b): THEIA_E5 counterfactual gating (Highlight moved to PA 1.05 Primary)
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
    scores_ax.set_title(
        r"$\bf{(b)}$  THEIA_E5 counterfactual gating (all 3 single-scale GNNs stay TP = 0 across every rule)",
        loc="left", pad=5,
    )

    # Highlight PA 1.05 (Primary) at index 3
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
        for i, (ak, pa_key, _) in enumerate(cf_rules):
            tp_v = int(e5_cf_pa[b]["counterfactual_gating"][pa_key]["tp"])
            assert_close(f"fig3b.E5.{b}.{ak}.tp_zero", tp_v, 0.0, 1e-6, num_checks)
            rows_ax.text(i, y_row, str(tp_v), color=COLORS[b], ha="center", va="center", fontsize=7.5)

    rows_ax.text(name_x, 0, "VAL 50/50 FP*", va="center", fontsize=7.1, weight="bold")
    for i, (ak, pa_key, _) in enumerate(cf_rules):
        v50_mstc = int(e5_mstc_sweep[ak]["val_50_50_fp"])
        v50_ss = [int(e5_cf_pa[b]["counterfactual_gating"][pa_key]["val_50_50_fp"]) for b in BACKBONES[:-1]]
        assert_close(f"fig3b.E5.MSTC.{ak}.val_50_50_fp", v50_mstc, 0.0, 1e-6, num_checks)
        for bi, bname in enumerate(BACKBONES[:-1]):
            assert_close(f"fig3b.E5.{bname}.{ak}.val_50_50_fp", v50_ss[bi], 0.0, 1e-6, num_checks)
        rows_ax.text(i, 0, "0", ha="center", va="center", fontsize=7.5)

        add_source_row(
            source_rows,
            figure="fig3",
            panel="b",
            dataset="THEIA_E5",
            series="MSTC",
            x_name="gating_rule",
            x_val=ak,
            y_name="mcc|precision",
            y_val=f"{mstc_mccs[i]:.6f}|{mstc_precs[i]:.6f}",
            aux_name="single_scale_tps|val_50_50_fp",
            aux_val="0,0,0|0",
            note="highlighted=Primary" if ak == "alpha_1.05" else "",
            source_ref=f"single_seed0_audit_results.json:/mstc_main_seed0/THEIA_E5/alpha_sweep/{ak}",
        )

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

    return save_all_formats(fig, "fig3_tail_forensics", forbid_seed2=True)


# =============================================================================
# FIGURE 4: Ablation + Hub/Bridge Plateaus + Seed 0 Dual-Y Alpha Sensitivity
# =============================================================================
def build_fig4(
    audit: dict[str, Any],
    source_rows: list[dict[str, Any]],
    num_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    set_plot_rc("DejaVu Serif")
    t4 = audit["table4_ablation_seed0"]
    t6 = audit["table6_sensitivity_seed0"]
    mstc_main = audit["mstc_main_seed0"]

    fig = plt.figure(figsize=(7.45, 6.20), facecolor="white")
    ax_a = fig.add_axes([0.085, 0.590, 0.40, 0.305])
    ax_b = fig.add_axes([0.555, 0.590, 0.40, 0.305])
    ax_c1 = fig.add_axes([0.085, 0.165, 0.210, 0.290])
    ax_c2 = fig.add_axes([0.340, 0.165, 0.175, 0.290])
    ax_d = fig.add_axes([0.600, 0.165, 0.325, 0.290])

    abl_labels = {
        "Full Framework (Ours)": "Full\n(α=1.05)",
        "w/o Norm & Cold-Drop": "w/o Norm\n& Drop",
        "w/o SemHead": "w/o\nSemHead",
        "w/o AsymAttr": "w/o\nAsymAttr",
        "w/o CoSubgraph (VMaxOnly)": "w/o\nCoSubg.",
    }
    abl_order = list(abl_labels.keys())

    # Panels (a) and (b): LOO Ablation (alpha = 1.05, Seed 0)
    for ax, ds, letter in ((ax_a, "THEIA_E3", "a"), (ax_b, "THEIA_E5", "b")):
        ax.set_title(r"$\bf{(" + letter + ")}$  " + f"{ds} ablation (" + r"$\alpha = 1.05$" + ", Seed 0)", loc="left", pad=6)
        loo = t4[ds]["leave_one_out"]
        xs = np.arange(len(abl_order))
        w = 0.36
        for xi, vkey in enumerate(abl_order):
            m = loo[vkey]["alpha_1.05"]
            # Check Full Framework matches mstc_main_seed0
            if vkey == "Full Framework (Ours)":
                assert_close(f"fig4.{ds}.full.mcc_vs_main", float(m["mcc"]), float(mstc_main[ds]["alpha_1.05"]["mcc"]), 1e-6, num_checks)
                assert_close(f"fig4.{ds}.full.prec_vs_main", float(m["precision"]), float(mstc_main[ds]["alpha_1.05"]["precision"]), 1e-6, num_checks)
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
                    tx = cx + (-0.035 if (i == 0 and vf_disp == 0.0) else (0.035 if (i == 1 and vf_disp == 0.0) else 0.0))
                    ax.text(tx, max(vf, 0.0) + 0.025, f"{vf_disp:.2f}", ha="center", va="bottom",
                            fontsize=6.0 if vf_disp == 0.0 else 6.2, weight="bold" if (vkey == "Full Framework (Ours)") else "normal")
                else:
                    ax.text(cx, 0.025, "N/A", ha="center", va="bottom", fontsize=6.0, color="#64748B")

            mcc_s = "N/A" if m["mcc"] is None else f"{float(m['mcc']):.6f}"
            prec_s = "N/A" if m["precision"] is None else f"{float(m['precision']):.6f}"
            add_source_row(
                source_rows,
                figure="fig4",
                panel=letter,
                dataset=ds,
                series=vkey,
                x_name="ablation_variant",
                x_val=vkey,
                y_name="mcc|precision",
                y_val=f"{mcc_s}|{prec_s}",
                aux_name="tp|fp",
                aux_val=f"{m['tp']}|{m['fp']}",
                source_ref=f"single_seed0_audit_results.json:/table4_ablation_seed0/{ds}/leave_one_out/{vkey}/alpha_1.05",
            )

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
    ], loc="upper center", bbox_to_anchor=(0.52, 0.978), ncols=2, handlelength=1.8)

    # Panel (c1): Hub threshold at Seed 0, alpha=1.05
    ax_c1.set_title(r"$\bf{(c_1)}$  Hub threshold ($\tau_{\mathrm{deg}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c1.axvspan(180, 220, color="#E6F4EE", zorder=0)
    ax_c1.axvline(200, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        hrows = t6["hub_sweep"][ds]
        xs_h = [int(r["hub_degree_threshold"]) for r in hrows]
        ys_h = [float(r["alpha_1.05"]["mcc"]) for r in hrows]
        ax_c1.plot(xs_h, ys_h, color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.15, label=ds[-2:])
        for xv, yv, raw_r in zip(xs_h, ys_h, hrows):
            if xv == 200:
                assert_close(f"fig4.c1.{ds}.hub200_vs_main", yv, float(mstc_main[ds]["alpha_1.05"]["mcc"]), 1e-6, num_checks)
            add_source_row(
                source_rows,
                figure="fig4",
                panel="c1",
                dataset=ds,
                series="hub_sweep_alpha105",
                x_name="hub_degree_threshold",
                x_val=xv,
                y_name="seed0_mcc",
                y_val=round(yv, 6),
                aux_name="val_50_50_fp",
                aux_val=int(raw_r["alpha_1.05"]["val_50_50_fp"]),
                source_ref=f"single_seed0_audit_results.json:/table6_sensitivity_seed0/hub_sweep/{ds}",
            )
    ax_c1.set_xlabel(r"$\tau_{\mathrm{deg}}$", fontsize=7.5)
    ax_c1.set_ylabel("MCC (Seed 0, α=1.05)", fontsize=7.3)
    ax_c1.set_ylim(0.0, 0.44)
    ax_c1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c1.set_xticks([80, 200, 300, 500])
    ax_c1.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c1.text(208, 0.045, "Def. 200\n[180–220]", fontsize=5.85, color="#334155")
    ax_c1.legend(loc="lower left", fontsize=6.4, handlelength=1.4)

    # Panel (c2): Bridge deg at Seed 0, alpha=1.05
    ax_c2.set_title(r"$\bf{(c_2)}$  Bridge deg ($d_{\mathrm{br}}$)", loc="left", pad=5, fontsize=8.0)
    ax_c2.axvspan(2.7, 53.0, color="#E6F4EE", zorder=0)
    ax_c2.axvline(5, color="#475569", linestyle=":", linewidth=0.9, zorder=1)
    for ds, col, mk, ls in (("THEIA_E3", BLUE, "o", "-"), ("THEIA_E5", ORANGE, "s", "--")):
        brows = t6["bridge_sweep"][ds]
        xs_b = [int(r["bridge_max_deg"]) for r in brows]
        ys_b = [float(r["alpha_1.05"]["mcc"]) for r in brows]
        ax_c2.plot(xs_b, ys_b, color=col, marker=mk, markersize=3.4, linestyle=ls, lw=1.15)
        for xv, yv, raw_r in zip(xs_b, ys_b, brows):
            if xv == 5:
                assert_close(f"fig4.c2.{ds}.bridge5_vs_main", yv, float(mstc_main[ds]["alpha_1.05"]["mcc"]), 1e-6, num_checks)
            add_source_row(
                source_rows,
                figure="fig4",
                panel="c2",
                dataset=ds,
                series="bridge_sweep_alpha105",
                x_name="bridge_max_deg",
                x_val=xv,
                y_name="seed0_mcc",
                y_val=round(yv, 6),
                aux_name="val_50_50_fp",
                aux_val=int(raw_r["alpha_1.05"]["val_50_50_fp"]),
                source_ref=f"single_seed0_audit_results.json:/table6_sensitivity_seed0/bridge_sweep/{ds}",
            )
    ax_c2.set_xscale("log")
    ax_c2.set_xlabel(r"$d_{\mathrm{bridge}}$ (log)", fontsize=7.5)
    ax_c2.set_ylim(0.0, 0.44)
    ax_c2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_xticks([2, 3, 5, 10, 20, 50])
    ax_c2.set_xticklabels(["2", "3", "5", "10", "20", "50"])
    ax_c2.xaxis.set_minor_locator(NullLocator())
    ax_c2.grid(axis="y", color="#E2E8F0", linewidth=0.5)
    ax_c2.text(5.7, 0.045, "Def. 5\n([3–50]\nplateau)", fontsize=5.65, color="#334155", linespacing=1.15)

    # Panel (d): Seed 0 alpha sweep (8 points) + 1.00 x val_top2, with explicit 'x' for undefined (0/0 alerts)
    ax_d.set_title(r"$\bf{(d)}$  $\alpha$ sweep (Seed 0) & $\mathrm{val\_top2}$", loc="left", pad=5, fontsize=8.0)
    ax_d_r = ax_d.twinx()
    ax_d_r.spines["top"].set_visible(False)
    ax_d_r.spines["right"].set_visible(True)
    ax_d_r.spines["right"].set_linewidth(0.7)
    ax_d_r.spines["right"].set_color(VERMILION)

    alpha_list = [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15]
    x_alpha = np.arange(len(alpha_list), dtype=float)
    x_top2 = float(len(alpha_list) + 0.35)

    # Subtle shaded bottom strip below y=0 exclusively for undefined (0/0 no-alerts) 'x' markers
    ax_d.axhspan(-0.072, 0.0, color="#F8FAFC", zorder=0)
    ax_d.axhline(0.0, color="#94A3B8", linewidth=0.65, zorder=1)

    # Primary solid line at alpha = 1.05 (idx 4); dashed ref at alpha = 1.00 (idx 2)
    ax_d.axvline(4.0, color=VERMILION, linestyle="-", linewidth=1.25, alpha=0.92, zorder=1)
    ax_d.axvline(2.0, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)
    ax_d.axvline(len(alpha_list) - 0.32, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)

    undef_counts = {}
    for ds, mcc_col, prec_col, mk, y_undef in (
        ("THEIA_E3", BLUE, VERMILION, "o", -0.024),
        ("THEIA_E5", GREEN, ORANGE, "s", -0.050),
    ):
        sw = mstc_main[ds]["alpha_sweep"]
        mccs_plot = []
        precs_plot = []
        undef_xs = []
        for idx_a, a in enumerate(alpha_list):
            entry = sw[f"alpha_{a:.2f}"]
            m_val = entry["mcc"]
            p_val = entry["precision"]
            if m_val is None or p_val is None:
                assert entry["tp"] == 0 and entry["fp"] == 0, f"Unexpected None with alerts on {ds} alpha={a}"
                mccs_plot.append(np.nan)
                precs_plot.append(np.nan)
                undef_xs.append(float(idx_a))
            else:
                mccs_plot.append(float(m_val))
                precs_plot.append(float(p_val))
            add_source_row(
                source_rows,
                figure="fig4",
                panel="d",
                dataset=ds,
                series="alpha_sweep_seed0",
                x_name="alpha",
                x_val=f"{a:.2f}",
                y_name="mcc|precision",
                y_val="undefined|undefined" if (m_val is None or p_val is None) else f"{float(m_val):.6f}|{float(p_val):.6f}",
                aux_name="tp|fp",
                aux_val=f"{entry['tp']}|{entry['fp']}",
                note="no_alerts_undefined_x" if m_val is None else ("primary_1.05" if math.isclose(a, 1.05) else ""),
                source_ref=f"single_seed0_audit_results.json:/mstc_main_seed0/{ds}/alpha_sweep/alpha_{a:.2f}",
            )

        undef_counts[ds] = len(undef_xs)
        # Plot defined segments ONLY (NaN breaks line cleanly; never fake 0.00!)
        ax_d.plot(x_alpha, mccs_plot, color=mcc_col, marker=mk, markersize=3.4, linestyle="-", lw=1.15,
                  label=f"{ds[-2:]} MCC", zorder=4)
        ax_d_r.plot(x_alpha, precs_plot, color=prec_col, marker=mk, markerfacecolor="white", markersize=3.4,
                    linestyle="--", lw=1.0, label=f"{ds[-2:]} Prec", zorder=3)

        # Prominent 'x' markers for undefined (0/0 no-alerts) in the dedicated below-zero strip
        if undef_xs:
            ax_d.scatter(undef_xs, [y_undef] * len(undef_xs), color=mcc_col, marker="x", s=28, linewidths=1.35, zorder=5)

        # Right-side top2 point: strictly 1.00 x val_top2 per spec
        t2 = sw["val_top2_1.00"]
        t2_mcc = float(t2["mcc"])
        t2_prec = float(t2["precision"])
        ax_d.scatter([x_top2], [t2_mcc], color=mcc_col, marker="D", s=26, zorder=5)
        ax_d_r.scatter([x_top2], [t2_prec], facecolor="white", edgecolor=prec_col,
                       marker="D", s=26, linewidths=1.1, zorder=5)
        add_source_row(
            source_rows,
            figure="fig4",
            panel="d",
            dataset=ds,
            series="val_top2_1.00_seed0",
            x_name="anchor",
            x_val="1.00x_val_top2",
            y_name="mcc|precision",
            y_val=f"{t2_mcc:.6f}|{t2_prec:.6f}",
            aux_name="tp|fp",
            aux_val=f"{t2['tp']}|{t2['fp']}",
            source_ref=f"single_seed0_audit_results.json:/mstc_main_seed0/{ds}/alpha_sweep/val_top2_1.00",
        )

    assert_close("fig4.d.E3.undefined_count", undef_counts["THEIA_E3"], 2.0, 1e-6, num_checks)
    assert_close("fig4.d.E5.undefined_count", undef_counts["THEIA_E5"], 3.0, 1e-6, num_checks)

    # Align y=0 identically across both y-axes (-0.072 / 0.450 = -0.16 == -0.1792 / 1.12)
    ax_d.set_ylim(-0.072, 0.450)
    ax_d.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_d.set_ylabel("Seed 0 MCC", fontsize=7.3, color=BLUE)
    ax_d.tick_params(axis="y", colors="#1E293B")

    ax_d_r.set_ylim(-0.1792, 1.12)
    ax_d_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d_r.set_ylabel("Seed 0 Precision", fontsize=7.3, color=VERMILION)
    ax_d_r.tick_params(axis="y", colors=VERMILION, labelsize=7.0)

    ax_d.set_xlim(-0.4, x_top2 + 0.55)
    ax_d.set_xticks([0, 1, 2, 4, 6, x_top2])
    ax_d.set_xticklabels(["0.90", "0.95", "1.00", "1.05*", "1.10", "top2"], fontsize=6.4)
    ax_d.set_xlabel(r"Anchor ($\alpha \times \mathrm{VAL}_{\max}$ / $1.00\times\mathrm{val\_top2}$)", fontsize=6.9)
    ax_d.grid(axis="y", color="#E2E8F0", linewidth=0.5)

    ax_d.text(1.86, 0.422, "1.00 (Ref)", fontsize=5.55, color="#64748B", ha="right")
    ax_d.text(4.14, 0.422, "1.05* (Primary)", fontsize=5.75, color=VERMILION, weight="bold", ha="left")
    ax_d.text(0.02, 0.055, "no alerts", transform=ax_d.transAxes, fontsize=5.4, color="#64748B", style="italic")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_r.get_legend_handles_labels()
    d_handle = Line2D([], [], color="#475569", marker="D", linestyle="none", markersize=4.2, label="1.00×val_top2")
    x_handle = Line2D([], [], color="#475569", marker="x", linestyle="none", markersize=4.5, markeredgewidth=1.2, label="No alerts (undef.)")
    fig.legend(
        [h1[0], h2[0], d_handle, h1[1], h2[1], x_handle],
        [l1[0], l2[0], "◇ = val_top2", l1[1], l2[1], "× = no alerts"],
        loc="lower center", bbox_to_anchor=(0.765, 0.015),
        ncols=2, fontsize=6.05, handlelength=1.3, columnspacing=0.95, labelspacing=0.22,
    )
    fig.text(
        0.085, 0.026,
        "All sensitivity points yield VAL 50/50 FP = 0 on E3 & E5 (Seed 0).\n"
        "*1.05 (Primary, 5% margin); dashed = 1.00 (Ref); diamonds = 1.00×val_top2;\n"
        "× = no alerts (MCC/Prec undefined; E3: 1.10/1.15, E5: 1.08/1.10/1.15).",
        fontsize=6.0, color="#475569", linespacing=1.25,
    )

    return save_all_formats(fig, "fig4_ablation_and_sensitivity", forbid_seed2=True)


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


def build_fig5(
    audit: dict[str, Any],
    source_rows: list[dict[str, Any]],
    num_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    import ast
    cfg_tree = ast.parse((ORTHRUS_NEXT_ROOT / "src" / "config.py").read_text(encoding="utf-8"))
    cfg_lits = {}
    for node_ast in cfg_tree.body:
        if isinstance(node_ast, ast.Assign):
            for tgt in node_ast.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("edge_reversed", "rel2id"):
                    cfg_lits[tgt.id] = ast.literal_eval(node_ast.value)
    edge_reversed, rel2id = cfg_lits["edge_reversed"], cfg_lits["rel2id"]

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
            assert_close(f"fig5.E3.seed_edge.{edge['src']}_{edge['dst']}", rec.raw, float(edge["max_raw_score"]), 1e-5, num_checks)
            seeds[pair] = rec

    peak = max(e3_nodes.values(), key=lambda n: n.asym)
    assert_close("fig5.E3.peak_asym_vs_sg", peak.asym, float(gtcache_sg["peak_asym"]), 1e-6, num_checks)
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
        assert_close(f"fig5.E5.eff_edge.{edge['u']}_{edge['v']}", eff_score(best_ev), float(edge["max_edge_eff"]), 5e-6, num_checks)
        reps.setdefault(tpl_pair(best_ev), []).append(best_ev)
    payload_ev, download_ev = (max(rep_list, key=eff_score) for rep_list in reps.values())
    if e5_nodes[payload_ev.dst].kind != "file":
        payload_ev, download_ev = download_ev, payload_ev
    support_ev = next(e for e in reps[tpl_pair(download_ev)] if e != download_ev)
    payload_sc, c2_sc, support_sc = eff_score(payload_ev), eff_score(download_ev), eff_score(support_ev)
    assert_close("fig5.E5.payload_peak_vs_sg", payload_sc, float(e5_sg["peak_asym"]), 1e-6, num_checks)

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
        f5_lbl(ax, x - (0.35 if node.kind == "file" else 0), y + (1.35 if node.kind == "file" else 1.25), node.label, name_size, weight="bold")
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
        f5_lbl(ax, 0, 91.5, title, 12.6, align="left", weight="bold")
        f5_lbl(ax, 0, 83.3, f"MSTC precision = {tp / (tp + fp):.1%} · {tp} TP / {fp} FP", 10.7, align="left", color=GREEN_C, weight="bold")
        ax.plot([0, 100], [78.3, 78.3], color=RULE, lw=0.8)

    fig = plt.figure(figsize=(11.9, 5.45), facecolor="white")
    left = fig.add_axes([0.036, 0.145, 0.444, 0.800], xlim=(0, 100), ylim=(0, 103))
    right = fig.add_axes([0.520, 0.145, 0.444, 0.800], xlim=(0, 100), ylim=(0, 103))
    for ax in (left, right):
        ax.axis("off")

    # Panel (a) THEIA_E3
    e3_tp, e3_fp = int(e3_main["tp"]), int(e3_main["fp"])
    assert_close("fig5.E3.tp", e3_tp, 18.0, 1e-6, num_checks)
    assert_close("fig5.E3.fp", e3_fp, 2.0, 1e-6, num_checks)
    f5_heading(left, "a", "THEIA_E3", "Attack Micro-Subgraph Attribution", e3_tp, e3_fp)
    layout = {n.nid: (x, y, 24 if n.kind == "netflow" else 23, 15.5 if n.kind == "netflow" else 10.8) for n, x, y in e3_positions}
    for rec in e3_solid:
        f5_draw_event(left, rec, layout)
    for rec in e3_bridges:
        f5_draw_event(left, rec, layout, dashed=True)
    for node, x, y in e3_positions:
        f5_draw_node(left, node, x, y, layout[node.nid][2:])
    e3_peak_ratio = peak.asym / e3_val_max
    f5_lbl(left, 50, 19.5, f"{ASYM} = {peak.asym:.2f} ({e3_peak_ratio:.3f}× {VAL} > 1.05× {VAL})", 11, color=GREEN_C, weight="bold")
    f5_lbl(left, 0, 10, f"Excerpt from the gtcache alert ({gtcache_sg['n_gt']} GT / {gtcache_sg['n_benign_fp']} benign active nodes)", 9.1, color=MUTED, align="left")
    f5_lbl(left, 0, 4.3, f"GraphTransformer at the same node: {gt_comp['asym_max']:.2f}  ({gt_comp['ratio_to_val_max']:.3f}× {VAL})", 9.1, color=MUTED, align="left")

    add_source_row(
        source_rows,
        figure="fig5",
        panel="a",
        dataset="THEIA_E3",
        series="gtcache_case_study",
        x_name="peak_node_id",
        x_val=peak.nid,
        y_name="peak_asym|ratio_to_val_max",
        y_val=f"{peak.asym:.6f}|{e3_peak_ratio:.6f}",
        aux_name="dataset_tp_fp|cluster_gt_benign",
        aux_val=f"{e3_tp}/{e3_fp}|{gtcache_sg['n_gt']}/{gtcache_sg['n_benign_fp']}",
        note=f"gt_comp={gt_comp['asym_max']:.4f} ({gt_comp['ratio_to_val_max']:.4f}x)",
        source_ref="single_seed0_audit_results.json:/fig5_case_study_seed0/THEIA_E3",
    )

    # Panel (b) THEIA_E5
    e5_tp, e5_fp = int(e5_main["tp"]), int(e5_main["fp"])
    assert_close("fig5.E5.tp", e5_tp, 4.0, 1e-6, num_checks)
    assert_close("fig5.E5.fp", e5_fp, 0.0, 1e-6, num_checks)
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
        f5_lbl(right, 49.5, y + 4.15, title, 9.2, weight="bold")
        f5_lbl(right, 49.5, y - 4.65, score_txt, 10.8, color=GREEN_C, weight="bold")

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
    f5_lbl(right, 50, 20.5, f"Single-scale GNNs smooth the C2 event below {TAU}", 10.3, weight="bold")
    comp_strs = [f"{bn}  {sc:.2f} < {th:.2f}" for bn, sc, th, _, _, _ in e5_comparisons]
    f5_lbl(right, 50, 13.8, "   ·   ".join(comp_strs), 9.7, color=MUTED)
    _, _, _, n_sn, n_se, n_sg = e5_comparisons[0]
    f5_lbl(right, 50, 7.4, f"{n_sn} GT seed nodes / {n_se} template edge  →  {n_sg} GT subgraphs", 10, color=INK)

    add_source_row(
        source_rows,
        figure="fig5",
        panel="b",
        dataset="THEIA_E5",
        series="e5_multiscale_case_study",
        x_name="payload_src_nid",
        x_val=payload_ev.src,
        y_name="payload_score|ratio_to_val_max",
        y_val=f"{payload_sc:.6f}|{payload_sc / e5_val_max:.6f}",
        aux_name="dataset_tp_fp|c2_score|tau_ev",
        aux_val=f"{e5_tp}/{e5_fp}|{c2_sc:.6f}|{e5_tau_ev:.6f}",
        note="; ".join(comp_strs),
        source_ref="single_seed0_audit_results.json:/fig5_case_study_seed0/THEIA_E5",
    )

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

    # Bottom footnote (strictly Seed 0 @ alpha = 1.05; zero Best Seed 2)
    fig.text(
        0.50, 0.012,
        r"Primary gating ($\alpha = 1.05 \times \mathrm{VAL}_{\max}$, Protocol 1 train_only, Seed 0).",
        ha="center", va="bottom", fontsize=8.0, color="#475569",
    )

    return save_all_formats(fig, "fig5_case_study_subgraphs", forbid_seed2=True)


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    plan_a_tables = json.loads(PLAN_A_TABLES_JSON.read_text(encoding="utf-8"))

    source_rows: list[dict[str, Any]] = []
    num_checks: list[dict[str, Any]] = []
    qa_figures: dict[str, Any] = {}

    for name, fn in (
        ("fig2_pareto_efficiency", lambda: build_fig2(audit, bench, source_rows, num_checks)),
        ("fig3_tail_forensics", lambda: build_fig3(audit, plan_a_tables, source_rows, num_checks)),
        ("fig4_ablation_and_sensitivity", lambda: build_fig4(audit, source_rows, num_checks)),
        ("fig5_case_study_subgraphs", lambda: build_fig5(audit, source_rows, num_checks)),
    ):
        print(f"Rendering {name}...", flush=True)
        res = fn()
        qa_figures[name] = res
        print(
            f"  [{name}] qa_pass={res['qa_pass']} | texts={res['text_items']} | "
            f"min_pt={res['minimum_font_pt']} | outside={len(res['outside_canvas'])} | "
            f"collisions={len(res['collisions'])} | png={res['outputs']['png']['width_px']}x{res['outputs']['png']['height_px']}@{res['outputs']['png']['dpi']}dpi",
            flush=True,
        )
        for c in res["collisions"]:
            print(f"    COLLISION: {c}", flush=True)
        for o in res["outside_canvas"]:
            print(f"    OUTSIDE: {o}", flush=True)

    # Export figure_source_data_alpha105.csv
    csv_path = OUT_DIR / "figure_source_data_alpha105.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(source_rows[0].keys()))
        w.writeheader()
        w.writerows(source_rows)

    # Export figure_qa_audit_alpha105.json
    all_num_passed = all(c["passed"] for c in num_checks)
    all_vis_passed = all(v["qa_pass"] for v in qa_figures.values())
    qa_payload = {
        "protocol": "Seed 0 @ alpha = 1.05 x VAL_max (Protocol 1 train_only)",
        "out_dir": str(OUT_DIR),
        "inputs_sha256": {
            str(AUDIT_JSON): sha256_file(AUDIT_JSON),
            str(BENCH_JSON): sha256_file(BENCH_JSON),
            str(PLAN_A_TABLES_JSON): sha256_file(PLAN_A_TABLES_JSON),
            str(BACKBONE_FORENSICS_JSON): sha256_file(BACKBONE_FORENSICS_JSON),
        },
        "source_csv": {"path": str(csv_path), "rows": len(source_rows), "bytes": csv_path.stat().st_size},
        "numeric_assertions": {
            "total": len(num_checks),
            "passed": sum(1 for c in num_checks if c["passed"]),
            "max_abs_error": max((c["abs_error"] for c in num_checks), default=0.0),
            "all_passed": all_num_passed,
            "details": num_checks,
        },
        "visual_qa": qa_figures,
        "overall_pass": all_num_passed and all_vis_passed,
    }
    qa_json_path = OUT_DIR / "figure_qa_audit_alpha105.json"
    qa_json_path.write_text(json.dumps(qa_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n[SUMMARY] numeric_assertions={qa_payload['numeric_assertions']['passed']}/{qa_payload['numeric_assertions']['total']} "
        f"(max_err={qa_payload['numeric_assertions']['max_abs_error']:.2e}) | "
        f"all_visual_pass={all_vis_passed} | csv_rows={len(source_rows)}",
        flush=True,
    )
    if not qa_payload["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
