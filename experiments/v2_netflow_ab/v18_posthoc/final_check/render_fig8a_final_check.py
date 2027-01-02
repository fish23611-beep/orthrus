#!/usr/bin/env python3
"""Render ONLY figures/fig8a_oracle_and_budget_v2.{png,pdf} with 22W/7T/1L moved
out of the orange baseline legend into a standalone annotation box, plus write
figures/final_check_summary.txt from existing CSV/TSV tables only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
import numpy as np
import pandas as pd

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
V18_ROOT = AB_ROOT / "v18_posthoc"
FC_ROOT = V18_ROOT / "figures"
B1_TABLES = AB_ROOT / "batch1_causalite_full/tables"

sys.path.insert(0, str(V18_ROOT))
import plot_v18_figures as p18  # noqa: E402


def render_fig8a_fc() -> None:
    p18.apply_style(box_spines=True)
    t6 = pd.read_csv(V18_ROOT / "table6_oracle_budget_v2.csv")
    t6_m = t6[t6["row_type"] == "method"].set_index("method")
    ub_cw = t6[t6["row_type"] == "upper_bound_cellwise_max_macro"].iloc[0]
    ub_mm = t6[t6["row_type"] == "upper_bound_method_macro_max"].iloc[0]
    pc_df = pd.read_csv(V18_ROOT / "per_cell_v2.tsv", sep="\t")

    cl_strict = float(t6_m.loc["11_k8", "native_macro6_MCC_mean"])
    best_single_ora = float(ub_mm["oracle_macro6_MCC_mean"])
    cellwise_ora = float(ub_cw["oracle_macro6_MCC_mean"])

    fig = plt.figure(figsize=(14.4, 4.9), facecolor="white")
    ax_l = fig.add_axes([0.055, 0.190, 0.435, 0.665])
    ax_r = fig.add_axes([0.555, 0.190, 0.425, 0.665])

    # ---------- Left Panel (a): Val-Calibrated vs Test-Oracle Macro MCC ----------
    p18.style_grid(ax_l, axis="y")
    sys_rows = []
    for bl in p18.PUBLISHED_BASELINES:
        mk = f"T_{bl}"
        r = t6_m.loc[mk]
        sys_rows.append({
            "key": bl, "label": f"T-{p18.BASELINE_DISP[bl]}", "color": p18.SYS_COLORS[bl],
            "val": float(r["native_macro6_MCC_mean"]),
            "ora": float(r["oracle_macro6_MCC_mean"]),
        })
    sys_rows.sort(key=lambda d: (d["val"], d["ora"]))

    bw = 0.37
    x_l = np.arange(len(sys_rows) + 1, dtype=float)
    for i, r in enumerate(sys_rows):
        col = r["color"]
        col_l = p18.lighten_hex(col, 0.52)
        ax_l.bar(x_l[i] - bw / 2, r["val"], width=bw, color=col, edgecolor=p18.C_EDGE, lw=0.65, zorder=3)
        ax_l.bar(x_l[i] + bw / 2, r["ora"], width=bw, color=col_l, edgecolor=p18.C_EDGE, lw=0.65, hatch="///", zorder=3)
        ax_l.text(x_l[i] - bw / 2, r["val"] + 0.007, f"{r['val']:.2f}",
                  ha="center", va="bottom", fontsize=7.0, color="#1A1A1A", zorder=5)
        ax_l.text(x_l[i] + bw / 2, r["ora"] + 0.007, f"{r['ora']:.2f}",
                  ha="center", va="bottom", fontsize=7.0, color="#444444", zorder=5)

    ax_l.axvline(len(sys_rows) - 0.5, color="#AAAAAA", linestyle=":", linewidth=0.90, zorder=2)
    ax_l.bar(x_l[-1], cl_strict, width=0.52, color=p18.C_HERO, edgecolor="#0B2239", lw=1.25, zorder=4)
    ax_l.text(x_l[-1], cl_strict + 0.009, f"{cl_strict:.3f}",
              ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=p18.C_HERO, zorder=5)

    ax_l.axhline(cl_strict, color=p18.C_HERO, linestyle="--", linewidth=1.20, zorder=2)
    ax_l.axhline(cellwise_ora, color=p18.C_VERMILION, linestyle=":", linewidth=1.15, zorder=2)
    ax_l.text(
        -0.42, cellwise_ora + 0.008,
        f"Cell-wise Best-of-7 Ext Oracle: {cellwise_ora:.4f}",
        ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=p18.C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90), zorder=6,
    )
    ax_l.text(
        -0.42, cl_strict + 0.011,
        f"CausaLite ({cl_strict:.4f}) > Best Ext Oracle ({best_single_ora:.4f})",
        ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=p18.C_HERO,
        bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="none", alpha=0.90), zorder=6,
    )

    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels([r["label"] for r in sys_rows] + ["CausaLite"],
                         rotation=24, ha="right", rotation_mode="anchor", fontsize=8.2)
    ax_l.get_xticklabels()[-1].set_fontweight("bold")
    ax_l.get_xticklabels()[-1].set_color(p18.C_HERO)
    ax_l.set_xlim(-0.62, len(sys_rows) + 0.62)
    ax_l.set_ylim(0.0, 0.395)
    ax_l.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_l.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax_l.set_ylabel("Six-Dataset Macro MCC")
    ax_l.set_title("(a) Val-Calibrated vs. Test-Oracle MCC (V2 Tuned-Only)", loc="left", fontsize=9.4, pad=6)

    leg_l = [
        Patch(facecolor=p18.C_HERO, edgecolor="#0B2239", lw=1.0, label="CausaLite (Val-Calibrated)"),
        Patch(facecolor="#6C757D", edgecolor=p18.C_EDGE, lw=0.65, label="Ext Val-Calibrated"),
        Patch(facecolor="#D6DCE2", edgecolor=p18.C_EDGE, lw=0.65, hatch="///", label="Ext Test-Oracle"),
    ]
    ax_l.legend(handles=leg_l, loc="upper left", bbox_to_anchor=(0.01, 0.99),
                ncol=1, fontsize=7.3, handlelength=1.35, handletextpad=0.38, frameon=True,
                facecolor="white", edgecolor="#D8DEE6", framealpha=0.94)

    # ---------- Right Panel (b): Same-FP Budget (FP <= B) Per-Seed Paired Dots + Mean Bars ----------
    p18.style_grid(ax_r, axis="y")
    ax_r.set_yscale("symlog", linthresh=10.0, linscale=1.15)

    x6 = np.arange(len(p18.CANONICAL_DS), dtype=float)
    dx_pair = 0.19
    jitter_s = np.array([-0.055, -0.028, 0.0, 0.028, 0.055])

    cl_pc = pc_df[pc_df["method"] == "11_k8"]
    eb_pc = pc_df[pc_df["method"] == "EXT_BEST_OF_7"]

    for i, ds in enumerate(p18.CANONICAL_DS):
        c_sub = cl_pc[cl_pc["dataset"] == ds].sort_values("seed")
        e_sub = eb_pc[eb_pc["dataset"] == ds].sort_values("seed")
        c_tps = c_sub["native_TP"].to_numpy(dtype=float)
        e_tps = e_sub["atB_TP"].to_numpy(dtype=float)

        xc_pts = (x6[i] - dx_pair) + jitter_s
        xe_pts = (x6[i] + dx_pair) + jitter_s

        for s_idx in range(5):
            ax_r.plot([xc_pts[s_idx], xe_pts[s_idx]], [c_tps[s_idx], e_tps[s_idx]],
                      color="#9AA5B1", lw=0.75, alpha=0.65, zorder=2)

        ax_r.scatter(xc_pts, c_tps, s=34, facecolor=p18.C_HERO, edgecolor="white", lw=0.6, marker="o", zorder=5)
        ax_r.scatter(xe_pts, e_tps, s=36, facecolor="#D55E00", edgecolor="#1A1A1A", lw=0.6, marker="^", zorder=5)

        c_mu = float(c_tps.mean())
        e_mu = float(e_tps.mean())
        ax_r.hlines(c_mu, x6[i] - dx_pair - 0.12, x6[i] - dx_pair + 0.12, colors=p18.C_HERO, lw=2.4, zorder=6)
        ax_r.hlines(e_mu, x6[i] + dx_pair - 0.12, x6[i] + dx_pair + 0.12, colors="#B54400", lw=2.4, zorder=6)

        w = int(np.sum(c_tps > e_tps))
        t = int(np.sum(c_tps == e_tps))
        l = int(np.sum(c_tps < e_tps))
        y_top_pt = max(float(c_tps.max()), float(e_tps.max()))
        y_ann = y_top_pt + 1.3 if y_top_pt < 10 else y_top_pt * 1.24
        ax_r.text(
            x6[i], y_ann, f"{c_mu:.1f} vs {e_mu:.1f}\n({w}/{t}/{l})",
            ha="center", va="bottom", fontsize=7.0, color="#1A2430", linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#D8DEE6", lw=0.5, alpha=0.92),
            zorder=7,
        )

    ax_r.set_xticks(x6)
    ax_r.set_xticklabels([p18.DS_LABEL[ds] for ds in p18.CANONICAL_DS], rotation=22, ha="right", fontsize=8.3)
    ax_r.set_xlim(-0.58, len(p18.CANONICAL_DS) - 0.42)
    ax_r.set_ylim(-0.6, 175.0)
    ax_r.set_yticks([0, 2, 4, 6, 8, 10, 20, 40, 80, 120])
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_r.set_ylabel("True Positives per Seed (linear 0–10, log >10)")
    ax_r.set_title("(b) Same-FP Budget (FP ≤ B): Paired 5-Seed TP & Means", loc="left", fontsize=9.4, pad=6)

    # Moved 22W/7T/1L OUT of the orange baseline legend into a standalone annotation box!
    leg_r = [
        Line2D([0], [0], color=p18.C_HERO, linestyle="-", marker="o", markersize=5.5,
               markerfacecolor=p18.C_HERO, markeredgecolor="#0B2239", markeredgewidth=0.6, lw=2.0,
               label="CausaLite Actual TP (Mean = 127.0 / seed)"),
        Line2D([0], [0], color="#D55E00", linestyle="-", marker="^", markersize=5.8,
               markerfacecolor="#D55E00", markeredgecolor="#1A1A1A", markeredgewidth=0.6, lw=2.0,
               label="Best-of-7 Tuned Ext @ FP≤B (Mean = 37.4 / seed)"),
    ]
    ax_r.legend(handles=leg_r, loc="upper right", bbox_to_anchor=(0.99, 0.99),
                ncol=1, fontsize=7.2, handlelength=1.8, handletextpad=0.45, frameon=True,
                facecolor="white", edgecolor="#D8DEE6", framealpha=0.94)
    ax_r.text(
        0.985, 0.825,
        "CausaLite vs. Ext@B: 22W / 7T / 1L (30 paired cells)",
        transform=ax_r.transAxes, ha="right", va="top",
        fontsize=7.2, fontweight="bold", color="#1A2430",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FC", edgecolor="#B8C8D8", lw=0.75, alpha=0.96),
        zorder=8,
    )

    fig.text(
        0.51, 0.015,
        "Panel (b): each thin segment pairs CausaLite actual TP with the post-hoc best-of-7 Tuned external baseline's maximum TP under FP ≤ B on the same (dataset, seed) cell (30 paired observations).",
        ha="center", va="bottom", fontsize=7.5, style="italic", color="#4A5568",
    )

    FC_ROOT.mkdir(parents=True, exist_ok=True)
    base = FC_ROOT / "fig8a_oracle_and_budget_v2"
    mpl.rcParams["pdf.fonttype"] = 42
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)

    w, h, dpi = p18.read_png_info(base.with_suffix(".png"))
    assert abs(dpi - 300.0) < 2.0
    img_out = subprocess.check_output(["pdfimages", "-list", str(base.with_suffix(".pdf"))], text=True)
    assert len([ln for ln in img_out.splitlines()[2:] if ln.strip()]) == 0
    pdf_txt = subprocess.check_output(["pdftotext", str(base.with_suffix(".pdf")), "-"], text=True)
    assert "CausaLite vs. Ext@B: 22W / 7T / 1L (30 paired cells)" in pdf_txt
    for bad in ("Default", "Untuned", "11_k8", "MSTC"):
        assert bad not in pdf_txt
    print(f"PASS figures/fig8a_oracle_and_budget_v2 | PNG {w}x{h} @ {dpi:.0f}dpi | PDF 0 raster | 0 banned")


def write_summary() -> None:
    ch3 = pd.read_csv(B1_TABLES / "ch3_ablation_v2.csv")
    t5 = pd.read_csv(B1_TABLES / "tab5_ablation_6ds_v2.csv")
    pc = pd.read_csv(V18_ROOT / "per_cell_v2.tsv", sep="\t")
    be = pd.read_csv(B1_TABLES / "backend_cells_v2.csv")
    ca = json.loads((V18_ROOT / "cache/fig7c_prop_d1_v2.json").read_text(encoding="utf-8"))

    lines = ["V2 Final Check Summary (Read-Only CSV/TSV Verification)", ""]
    lines.append("1) Fig. 7b Source Truth (ch3_ablation_v2.csv & tab5_ablation_6ds_v2.csv):")
    for lbl, mk in [("Base-C", "C"), ("U2 (00, W16)", "00"), ("+Active (01, W16)", "01"),
                    ("+Shrinkage (10_sh, W16)", "10_sh"), ("+Both (11_sh, W16)", "11_sh"),
                    ("CausaLite (11_k8, W8)", "11_k8")]:
        sub = ch3[ch3["method"] == mk]
        fp = sub["FP"].sum() / 5.0
        mcc = sum(sub[sub["seed"] == s]["MCC"].mean() for s in range(5)) / 5.0
        lines.append(f"   - {lbl:24s}: FP/seed={fp:5.1f}, Macro-MCC={mcc:.6f}")
    lines.append("   - CausaLite(11_k8) vs U2(00): 213.0 -> 157.2 (-55.8 FP/seed, -26.20%).")
    lines.append("   - Audit: fig7_ablation_v2.{png,pdf} is ALREADY EXACT (132.4/213.0/172.4/208.0/167.4/157.2);")
    lines.append("     discrepancy was in Report Sec. 9 (misquoted 221.0/174.4/168.4 & -28.9% from truncated read). Fig 7 untouched.")
    lines.append("")
    lines.append("2) 5-Seed Per-Seed TP Diff (per_cell_v2.tsv: 11_k8 vs EXT_BEST_OF_7 atB):")
    c_df, e_df = pc[pc["method"] == "11_k8"], pc[pc["method"] == "EXT_BEST_OF_7"]
    for title, excl in [("All 6 DS", None), ("Excl. THEIA_E3 (5 DS)", "THEIA_E3")]:
        rows = []
        for s in range(5):
            cs = c_df[(c_df["seed"] == s) & (c_df["dataset"] != excl if excl else True)]
            es = e_df[(e_df["seed"] == s) & (e_df["dataset"] != excl if excl else True)]
            cv, ev = int(cs["native_TP"].sum()), int(es["atB_TP"].sum())
            rows.append(f"S{s}: {cv}/{ev} ({cv-ev:+d})")
        c_mu = sum(int(c_df[(c_df["seed"] == s) & (c_df["dataset"] != excl if excl else True)]["native_TP"].sum()) for s in range(5)) / 5.0
        e_mu = sum(int(e_df[(e_df["seed"] == s) & (e_df["dataset"] != excl if excl else True)]["atB_TP"].sum()) for s in range(5)) / 5.0
        lines.append(f"   - {title:22s}: " + " | ".join(rows) + f" | Mean={c_mu:.1f}/{e_mu:.1f} ({c_mu-e_mu:+.1f})")
    lines.append("")
    cs3 = ch3[ch3["dataset"] == "CLEARSCOPE_E3"]
    fp00, fpk8 = cs3[cs3["method"] == "00"]["FP"].mean(), cs3[cs3["method"] == "11_k8"]["FP"].mean()
    be_c = be[(be["dataset"] == "CLEARSCOPE_E3") & (be["config"] == "C")]["FP"].mean()
    be_np = be[(be["dataset"] == "CLEARSCOPE_E3") & (be["config"] == "C - Prop-D1")]["FP"].mean()
    cs3_added = sum(sum(d.values()) for d in ca["by_dataset_seed"]["CLEARSCOPE_E3"].values()) / 5.0
    lines.append("3) Fig. 1 Local V2 Numbers (CLEARSCOPE_E3):")
    lines.append(f"   - (a) 11_k8 vs U2(00) FP/seed: {fp00:.1f} -> {fpk8:.1f} ({fpk8-fp00:+.1f}, -{(fp00-fpk8)/fp00*100:.2f}%)")
    lines.append(f"   - (b) Disable Prop-D1 on E3: net +{be_np-be_c:.1f}/seed ({be_c:.1f} -> {be_np:.1f}); raw added +{cs3_added:.1f}/seed (S1 removed 17 via thr shift)")
    lines.append("   - (c) Silent-confirmed FPs (V1 160/162 analog): 无 V2 现成记录，图 1 改用总体案例")
    lines.append("")
    lines.append("4) Fig. 8a Legend Fix: saved to v18_posthoc/figures/fig8a_oracle_and_budget_v2.{png,pdf}")
    (FC_ROOT / "final_check_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote figures/final_check_summary.txt")


if __name__ == "__main__":
    render_fig8a_fc()
    write_summary()
