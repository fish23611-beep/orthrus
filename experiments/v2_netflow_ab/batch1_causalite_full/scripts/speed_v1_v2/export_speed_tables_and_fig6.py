#!/usr/bin/env python3
"""Regenerate Updated Table 4(a)/(b) and Fig. 6 for CausaLite P1 `speed_v1`.

Strictly pure CPU, strictly read-only on historical directories (`publication_tables_final`,
`publication_ccfa_final`, `p1_efficiency.csv`, `external data`), writing ONLY under
`$S/{tables,figs}/`.

Conforms 100% to `publication_tables_final` & `publication_ccfa_final` standards:
  - Single-line concise captions (<= 90 chars), booktabs with 0 vertical rules
  - ZERO `Base-C`, ZERO `MSTC`, ZERO internal codenames (`11_k8`/`F2`/`S_sh`/`J_act`), ZERO custom metrics
  - Table 4(a): `Dataset, Train (s), Val (s), Infer (s), RAM (MiB), VRAM (MiB)`
    where `Val (s)` includes one-time post-validation offline snapshot prep so `Train + Val + Infer = Total`
    with zero omission and zero double-counting.
  - Table 4(b): REMOVES all 7 `U-*` default baseline rows with `---`, keeping ONLY `CausaLite` +
    7 tuned external baselines (`T-*`), ZERO blanks, ZERO `---`!
  - Compiles 2-pass PDF via `/usr/bin/pdflatex` (0 Overfull warnings) & renders 450-DPI cropped PNGs
  - Fig. 6: Updated per-dataset streaming throughput, 4-stage runtime share (%), and Peak GPU VRAM
    (omitting `Base-C`) exported in 4 formats (`.pdf` [fonttype=42, 0 raster], `.svg`, `_path.svg`,
    300-DPI `.png`) + automated typography, arithmetic, DPI, and 0-raster audit!
"""
from __future__ import annotations

import os, sys
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

DEFAULT_REPO = Path(__file__).resolve().parents[5]
R3_DIR = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("phase2b_tc6_p1/20261223_p1_round3_C")
TR_DIR = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("thesis_clear_trans_run")
S9_TUNED_DIR = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed")

CANONICAL_DS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
DS_PAPER = {
    "CADETS_E3": "E3-CADETS",
    "CLEARSCOPE_E3": "E3-CLEARSCOPE",
    "THEIA_E3": "E3-THEIA",
    "CADETS_E5": "E5-CADETS",
    "CLEARSCOPE_E5": "E5-CLEARSCOPE",
    "THEIA_E5": "E5-THEIA",
}
DS_LABEL_FIG = {
    "THEIA_E3": "THEIA-E3",
    "CADETS_E3": "CADETS-E3",
    "CLEARSCOPE_E3": "CLEAR-E3",
    "THEIA_E5": "THEIA-E5",
    "CADETS_E5": "CADETS-E5",
    "CLEARSCOPE_E5": "CLEAR-E5",
}
EXT_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
EXT_SC = {
    "THREATRACE": "\\textsc{ThreaTrace}",
    "NODLINK": "\\textsc{NodLink}",
    "MAGIC": "\\textsc{Magic}",
    "FLASH": "\\textsc{Flash}",
    "KAIROS": "\\textsc{Kairos}",
    "ORTHRUS": "\\textsc{Orthrus}",
    "VELOX": "\\textsc{Velox}",
}
PUBLISHED_BASELINES = ("THREATRACE", "FLASH", "KAIROS", "NODLINK", "MAGIC", "ORTHRUS", "VELOX")
BASELINE_DISP = {
    "THREATRACE": "ThreaTrace",
    "FLASH": "FLASH",
    "KAIROS": "KAIROS",
    "NODLINK": "NODLINK",
    "MAGIC": "MAGIC",
    "ORTHRUS": "ORTHRUS",
    "VELOX": "VELOX",
}
SYS_COLORS = {
    "CausaLite": "#1B4F72",
    "VELOX": "#D55E00",
    "ORTHRUS": "#009E73",
    "MAGIC": "#CC79A7",
    "NODLINK": "#E69F00",
    "KAIROS": "#7F7F7F",
    "FLASH": "#56B4E9",
    "THREATRACE": "#8C564B",
}
C_HERO = "#1B4F72"
C_VERMILION = "#C92A2A"
C_AMBER = "#D4882A"
C_TEAL = "#2A8C82"
C_EDGE = "#222222"
C_GRID = "#CCCCCC"

GLOBAL_BANNED: tuple[tuple[str, str, int], ...] = (
    ("MSTC", r"mstc", re.IGNORECASE),
    ("Base-C", r"base-c", re.IGNORECASE),
    ("11_k8", r"11_k8|11\\_k8", re.IGNORECASE),
    ("11_sh", r"11_sh|11\\_sh", re.IGNORECASE),
    ("F2", r"\bF2\b", 0),
    ("U2", r"\bU2\b", 0),
    ("S_sh", r"S_sh|S\\_sh|S_\{\\mathrm\{sh\}\}", 0),
    ("J_act", r"J_act|J\\_act|J_\{\\mathrm\{act\}\}", 0),
    ("J2", r"\bJ2\b|\bJ_2\b", 0),
    ("C_res", r"C_res|C\\_res|C_\{\\mathrm\{res\}\}", 0),
    ("Hits", r"\bHits\b", re.IGNORECASE),
    ("ADP_Q0", r"ADP_\{?Q0\}?|ADP_Q0", re.IGNORECASE),
    ("Throughput", r"\bThroughput\b", re.IGNORECASE),
    ("ev/s", r"ev/s", re.IGNORECASE),
    ("Params", r"\bParams\b", re.IGNORECASE),
    ("Test Events", r"Test\s+Events", re.IGNORECASE),
    ("Cold+Load", r"Cold\+Load", re.IGNORECASE),
    ("Hist Scan", r"Hist\s+Scan", re.IGNORECASE),
    ("Backend", r"\bBackend\b", re.IGNORECASE),
    ("MCC", r"\bMCC\b", 0),
)


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def dhu(val: float | Decimal | str, dec: int) -> Decimal:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    d = val if isinstance(val, Decimal) else Decimal(f"{float(val):.12f}")
    return d.quantize(q, rounding=ROUND_HALF_UP)


def fhu(val: float | Decimal | str, dec: int, *, comma: bool = False) -> str:
    d = dhu(val, dec)
    if comma:
        return f"{d:,.{dec}f}" if dec > 0 else f"{int(d):,}"
    return f"{d:.{dec}f}" if dec > 0 else str(int(d))


def rank_top2(vals: list[tuple[str, float | None]], *, higher_better: bool = False, tol: float = 1e-12):
    valid = [(k, v) for k, v in vals if v is not None and math.isfinite(v)]
    if not valid:
        return set(), set()
    uniq = sorted({v for _, v in valid}, reverse=higher_better)
    dedup: list[float] = []
    for u in uniq:
        if not dedup or abs(u - dedup[-1]) > tol:
            dedup.append(u)
    best_k = {k for k, v in valid if abs(v - dedup[0]) <= tol}
    sec_k = {k for k, v in valid if abs(v - dedup[1]) <= tol} if len(dedup) >= 2 else set()
    return best_k, sec_k


def decorate(s: str, key: str, best_k: set[str], sec_k: set[str]) -> str:
    if key in best_k:
        return f"\\textbf{{{s}}}"
    if key in sec_k:
        return f"\\underline{{{s}}}"
    return s


def note_block(note_tex: str) -> list[str]:
    return [
        "\\par\\vspace{2.5pt}",
        f"\\noindent\\parbox{{\\textwidth}}{{\\footnotesize\\raggedright {note_tex}}}",
    ]


def read_png_info(path: Path) -> tuple[int, int, float]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG: {path}"
    w, h = struct.unpack(">II", data[16:24])
    dpi = 0.0
    idx = 8
    while idx + 8 <= len(data):
        ln, ctype = struct.unpack(">I4s", data[idx : idx + 8])
        if ctype == b"pHYs" and ln == 9:
            ppux, _, unit = struct.unpack(">IIB", data[idx + 8 : idx + 17])
            if unit == 1:
                dpi = ppux * 0.0254
            break
        idx += 12 + ln
    return w, h, dpi


def strip_tex_num(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\underline\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\phantom\{[^}]*\}", "", s)
    s = re.sub(r"\\rlap\{\$\^\\dagger\$\}|\$\^\\dagger\$", "", s)
    return s.replace(",", "").strip()


# =============================================================================
# 1. Build & Compile Table 4(a) and Table 4(b) (ZERO U-* rows, ZERO `---`!)
# =============================================================================

def build_and_render_table4(repo_root: Path, bench_csv: Path, out_tables: Path) -> dict[str, Any]:
    out_tables.mkdir(parents=True, exist_ok=True)
    p1_tables = repo_root / "experiments/paper2_recon/causalite_p1_final/tables"
    eff_r3 = {r["dataset"]: r for r in read_csv(R3_DIR / "efficiency_s0.csv")}
    eff_p1 = read_csv(DEFAULT_REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/p1_efficiency_v2.csv")
    dep_rows = {
        r["dataset"]: r
        for r in read_csv(bench_csv)
        if r["mode"] == "Deploy"
    }
    assert set(dep_rows.keys()) == set(CANONICAL_DS), f"Missing Deploy datasets in {bench_csv}"

    # Table 4(a): Per-dataset Seed 0 overhead of CausaLite
    # Train = frozen Relation MLP + 4-Head Context train logs
    # Val   = original Val logs + one-time Post-VAL Offline Prep (zero omission, zero double-count!)
    # Infer = Deploy TEST inference end-to-end time
    sum_tr = sum_va = sum_inf = sum_prep = 0.0
    max_ram = max_vram = 0.0
    body_4a: list[str] = []

    for ds in CANONICAL_DS:
        tsum = json.loads((TR_DIR / "models" / ds / "s0" / "trans_train_summary.json").read_text(encoding="utf-8"))
        tr = float(eff_r3[ds]["training_s"]) + float(tsum["train_sec"])
        va_orig = float(eff_r3[ds]["val_fit_s"]) + float(tsum["val_cal_sec"])
        prep = float(dep_rows[ds]["offline_prep_sec"])
        va = va_orig + prep
        inf = float(dep_rows[ds]["total_e2e_sec"])
        ram = float(dep_rows[ds]["peak_rss_mb"])
        vram = float(dep_rows[ds]["peak_vram_alloc_mb"])

        sum_tr += tr
        sum_va += va
        sum_prep += prep
        sum_inf += inf
        max_ram = max(max_ram, ram)
        max_vram = max(max_vram, vram)

        body_4a.append(
            f"{DS_PAPER[ds]} & {fhu(tr, 1, comma=True)} & {fhu(va, 1, comma=True)} & {fhu(inf, 1, comma=True)} "
            f"& {fhu(ram, 1, comma=True)} & {fhu(vram, 1)}\\phantom{{$^\\dagger$}} \\\\"
        )

    cl_tot = sum_tr + sum_va + sum_inf

    lines_4a = [
        "% Table 4(a): Per-dataset runtime and memory overhead of CausaLite (Seed 0).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-dataset runtime and memory overhead of CausaLite (Seed 0).}",
        "\\label{tab:overhead_per_dataset}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{0pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Train (s)} & \\textbf{Val (s)} & \\textbf{Infer (s)} & \\textbf{RAM (MiB)} & \\textbf{VRAM (MiB)}\\phantom{$^\\dagger$} \\\\",
        "\\midrule",
    ] + body_4a + [
        "\\midrule",
        f"\\textbf{{Total / Peak}} & \\textbf{{{fhu(sum_tr, 1, comma=True)}}} & \\textbf{{{fhu(sum_va, 1, comma=True)}}} "
        f"& \\textbf{{{fhu(sum_inf, 1, comma=True)}}} "
        f"& \\textbf{{{fhu(max_ram, 1, comma=True)}}}\\rlap{{$^\\dagger$}} & \\textbf{{{fhu(max_vram, 1)}}}$^\\dagger$ \\\\",
        "\\bottomrule",
        "\\end{tabular*}",
        *note_block(
            "Val includes calibration and one-time post-validation state preparation. "
            "$^{\\dagger}$Six-dataset peak; PyTorch allocated VRAM."
        ),
        "\\end{table*}",
    ]

    # Table 4(b): Cross-system runtime & memory overhead across six datasets
    # ONLY CausaLite + 7 Tuned baselines (T-*) -> ZERO `---`, ZERO gaps!
    tun_eff = read_csv(S9_TUNED_DIR / "all8_tuned_efficiency_5seed.csv")
    tun_by_md: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in tun_eff:
        if r["method"] in EXT_7 and r["seed"] in ("0", "1", "2", "3", "4"):
            tun_by_md[(f"T_{r['method']}", r["dataset"])].append(r)

    ext_p1_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eff_p1:
        if r["row_type"] == "ext_tuned_hist":
            ext_p1_by_m[r["method"]].append(r)

    ext_order = [(f"T_{bl}", f"T-{EXT_SC[bl]}") for bl in EXT_7]
    ext_stats: dict[str, dict[str, float]] = {}
    for m, _ in ext_order:
        sub_p1 = ext_p1_by_m[m]
        assert len(sub_p1) == 6
        tot_w = sum(float(r["total_e2e_sec"]) for r in sub_p1)
        mx_ram = max(float(r["peak_rss_mb"]) for r in sub_p1)
        mx_vram = max(float(r["peak_vram_alloc_mb"]) for r in sub_p1)
        tr_s = va_s = te_s = 0.0
        for ds in CANONICAL_DS:
            rs = tun_by_md[(m, ds)]
            assert len(rs) == 5
            tr_s += sum(float(x["train_sec"]) for x in rs) / 5.0
            va_s += sum(float(x["val_sec"]) for x in rs) / 5.0
            te_s += sum(float(x["test_infer_sec"]) for x in rs) / 5.0
        ext_stats[m] = dict(tr=tr_s, va=va_s, inf=te_s, tot=tot_w, ram=mx_ram, vram=mx_vram)

    b_tr, s_tr = rank_top2([(m, ext_stats[m]["tr"]) for m, _ in ext_order], higher_better=False)
    b_va, s_va = rank_top2([(m, ext_stats[m]["va"]) for m, _ in ext_order], higher_better=False)
    b_in, s_in = rank_top2([(m, ext_stats[m]["inf"]) for m, _ in ext_order], higher_better=False)
    b_to, s_to = rank_top2([(m, ext_stats[m]["tot"]) for m, _ in ext_order], higher_better=False)
    b_rm, s_rm = rank_top2([(m, ext_stats[m]["ram"]) for m, _ in ext_order], higher_better=False)
    b_vr, s_vr = rank_top2([(m, ext_stats[m]["vram"]) for m, _ in ext_order], higher_better=False)

    lines_4b = [
        "% Table 4(b): Cross-system runtime and memory overhead across six datasets.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-system runtime and memory overhead across six datasets.}",
        "\\label{tab:overhead_cross}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{0pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Train (s)}$\\downarrow$ & \\textbf{Val (s)}$\\downarrow$ & \\textbf{Infer (s)}$\\downarrow$ & \\textbf{Total (s)}$\\downarrow$ & \\textbf{RAM (MiB)}$\\downarrow$ & \\textbf{VRAM (MiB)}$\\downarrow$\\phantom{$^\\dagger$} \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textbf{Seed 0 isolated measurement}} \\\\",
        "\\midrule",
        f"\\textbf{{\\textsc{{CausaLite}}}} & {fhu(sum_tr, 1, comma=True)} & {fhu(sum_va, 1, comma=True)} "
        f"& {fhu(sum_inf, 1, comma=True)} & {fhu(cl_tot, 1, comma=True)} "
        f"& {fhu(max_ram, 1, comma=True)} & {fhu(max_vram, 1)}$^\\dagger$ \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textbf{Five-seed historical means of tuned baselines across six datasets}} \\\\",
        "\\midrule",
    ]
    for m, disp in ext_order:
        st = ext_stats[m]
        tr_s = decorate(fhu(st["tr"], 1, comma=True), m, b_tr, s_tr)
        va_s = decorate(fhu(st["va"], 1, comma=True), m, b_va, s_va)
        in_s = decorate(fhu(st["inf"], 1, comma=True), m, b_in, s_in)
        to_s = decorate(fhu(st["tot"], 1, comma=True), m, b_to, s_to)
        rm_s = decorate(fhu(st["ram"], 1, comma=True), m, b_rm, s_rm)
        vr_s = decorate(fhu(st["vram"], 1, comma=True), m, b_vr, s_vr) + "\\phantom{$^\\dagger$}"
        lines_4b.append(f"{disp} & {tr_s} & {va_s} & {in_s} & {to_s} & {rm_s} & {vr_s} \\\\")

    lines_4b.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        *note_block(
            "Bold/underline: best/second-best tuned baseline. "
            "Total includes preprocessing/export. "
            "$^{\\dagger}$PyTorch VRAM (others: \\texttt{nvidia-smi})."
        ),
        "\\end{table*}",
    ])

    tex_path = out_tables / "tab4_overhead.tex"
    tex_text = "\n".join(lines_4a + [""] + lines_4b).rstrip() + "\n"
    tex_path.write_text(tex_text, encoding="utf-8")

    # Standalone 2-page bundle -> 2-pass pdflatex -> 450-DPI cropped PNGs
    standalone = [
        "% Standalone Table 4(a) & 4(b) Bundle for CausaLite Paper 1 (speed_v1).",
        "\\documentclass[10pt]{article}",
        "\\usepackage[letterpaper,margin=0.65in]{geometry}",
        "\\usepackage{booktabs}",
        "\\usepackage{amsmath,amssymb}",
        "\\usepackage{graphicx}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{lmodern}",
        "\\usepackage{caption}",
        "\\captionsetup{font=small,labelfont=bf,justification=centering,singlelinecheck=true,skip=6pt}",
        "\\pagenumbering{gobble}",
        "\\begin{document}",
        "",
        "\\setcounter{table}{3}",
        "\\renewcommand{\\thetable}{\\arabic{table}(a)}",
        *lines_4a,
        "\\clearpage",
        "",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{\\arabic{table}(b)}",
        *lines_4b,
        "\\clearpage",
        "\\end{document}",
    ]
    st_tex = out_tables / "tab4_overhead_standalone.tex"
    st_tex.write_text("\n".join(standalone).rstrip() + "\n", encoding="utf-8")

    build_dir = out_tables / "_tex_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(st_tex, build_dir / "tab4_overhead.tex")

    last_log = ""
    for pass_i in range(2):
        proc = subprocess.run(
            ["/usr/bin/pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tab4_overhead.tex"],
            cwd=str(build_dir), capture_output=True, text=True, check=False,
        )
        last_log = proc.stdout
        if proc.returncode != 0:
            raise RuntimeError(f"pdflatex pass {pass_i+1} failed:\n{proc.stdout[-2500:]}")
    overfull = [ln for ln in last_log.splitlines() if "Overfull" in ln]
    assert not overfull, f"Overfull warnings in Table 4 PDF:\n{overfull}"

    pdf_dst = out_tables / "tab4_overhead.pdf"
    shutil.copy2(build_dir / "tab4_overhead.pdf", pdf_dst)

    subprocess.run(["pdftoppm", "-png", "-r", "450", str(pdf_dst), str(build_dir / "page")], check=True)
    rendered = sorted(build_dir.glob("page-*.png"))
    assert len(rendered) == 2, f"Expected 2 PDF pages, got {len(rendered)}"
    png_names = ("table4a_overhead_per_dataset.png", "table4b_overhead_cross.png")
    png_info = {}
    for src_p, dst_name in zip(rendered, png_names):
        dst_p = out_tables / dst_name
        subprocess.run(
            [
                "/usr/bin/convert", str(src_p),
                "-trim", "+repage", "-bordercolor", "white", "-border", "75",
                "-units", "PixelsPerInch", "-density", "450", str(dst_p),
            ],
            check=True,
        )
        w, h, dpi = read_png_info(dst_p)
        assert abs(dpi - 450.0) < 2.0 and w >= 2000, f"Bad PNG {dst_name}: {w}x{h} @ {dpi}"
        png_info[dst_name] = f"{w}x{h}@{dpi:.0f}dpi"
    shutil.rmtree(build_dir)

    # Strict Automated Audit on TeX + PDF
    for label, pat, flags in GLOBAL_BANNED:
        assert not re.findall(pat, tex_text, flags=flags), f"BANNED {label} in tab4_overhead.tex"
    assert "---" not in tex_text, "Found '---' in tab4_overhead.tex (Table 4b must have ZERO blanks!)"
    for m in re.finditer(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{([^}]*)\}", tex_text):
        assert "|" not in m.group(1), f"Vertical rule in tab4_overhead.tex: {m.group(1)}"

    pdf_txt = subprocess.check_output(["pdftotext", str(pdf_dst), "-"], text=True)
    for label, pat, flags in GLOBAL_BANNED:
        assert not re.findall(pat, pdf_txt, flags=flags), f"BANNED {label} in tab4_overhead.pdf"
    assert "—" not in pdf_txt and "---" not in pdf_txt, "Found dash placeholder in tab4_overhead.pdf!"

    pages = pdf_txt.split("\x0c")
    for pi, lbl in enumerate(("Table 4(a):", "Table 4(b):")):
        assert lbl in pages[pi], f"Missing {lbl} on page {pi+1}"
        layout = subprocess.check_output(
            ["pdftotext", "-f", str(pi + 1), "-l", str(pi + 1), "-layout", str(pdf_dst), "-"],
            text=True,
        )
        ll = [ln.strip() for ln in layout.splitlines() if ln.strip()]
        cap_ln = next(ln for ln in ll if ln.startswith(lbl))
        assert cap_ln.endswith("."), f"Wrapped caption on page {pi+1}: {cap_ln}"
        note_start = next((i for i, ln in enumerate(ll) if ln.startswith(("Val includes", "Bold/underline"))), None)
        assert note_start is not None and len(ll[note_start:]) == 1, f"Note > 1 line on page {pi+1}: {ll[note_start:] if note_start else None}"

    # Arithmetic identity between Table 4(a) and Table 4(b)
    t4a_s, t4b_s = tex_text.split("\\end{table*}")[:2]
    t4a_tot = [strip_tex_num(c) for c in next(ln for ln in t4a_s.splitlines() if "Total / Peak" in ln).rstrip("\\").split("&")][1:6]
    t4b_cl_cells = [strip_tex_num(c) for c in next(ln for ln in t4b_s.splitlines() if "CausaLite" in ln).rstrip("\\").split("&")]
    t4b_cl = [t4b_cl_cells[1], t4b_cl_cells[2], t4b_cl_cells[3], t4b_cl_cells[5], t4b_cl_cells[6]]
    assert t4a_tot == t4b_cl, f"Table 4(a) vs 4(b) mismatch: {t4a_tot} vs {t4b_cl}"
    t4b_data_rows = [ln for ln in t4b_s.splitlines() if "&" in ln and "\\textbf{Method}" not in ln and "multicolumn" not in ln]
    assert len(t4b_data_rows) == 8, f"Expected 8 rows in Table 4(b) (CausaLite + 7 T-*), got {len(t4b_data_rows)}"

    print(
        f"[TABLE 4 PASS] 4(a)={t4a_tot} | 4(b) 8 rows (0 '---', 0 vrules, 0 Overfull) | PNGs={png_info}",
        flush=True,
    )
    return {
        "train_s": round(sum_tr, 3),
        "val_s": round(sum_va, 3),
        "offline_prep_s": round(sum_prep, 3),
        "infer_s": round(sum_inf, 3),
        "total_s": round(cl_tot, 3),
        "ram_mib": round(max_ram, 2),
        "vram_mib": round(max_vram, 2),
        "table4b_rows": len(t4b_data_rows),
        "pngs": png_info,
    }


# =============================================================================
# 2. Plot & Audit Updated Fig. 6 (0 Raster, ZERO Base-C!)
# =============================================================================

def plot_and_audit_fig6(repo_root: Path, bench_csv: Path, out_figs: Path) -> dict[str, Any]:
    out_figs.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "text.color": "#1A1A1A",
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#1A1A1A",
        "axes.labelsize": 9.2,
        "axes.labelcolor": "#1A1A1A",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.color": "#1A1A1A",
        "ytick.color": "#1A1A1A",
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.80,
        "axes.edgecolor": C_EDGE,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.55,
    })

    def _grid(ax, axis="y"):
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color=C_GRID, linestyle="--", linewidth=0.55, alpha=0.55, zorder=0)

    df_b = pd.read_csv(bench_csv)
    cl = df_b[df_b["mode"] == "Deploy"].set_index("dataset").loc[list(CANONICAL_DS)]

    p1_tables = repo_root / "experiments/paper2_recon/causalite_p1_final/tables"
    df_p1 = pd.read_csv(DEFAULT_REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/p1_efficiency_v2.csv")

    # Throughput in M events/s (since optimized streaming reaches ~0.5M - 4M+ ev/s!)
    tp_m = cl["throughput_raw_ev_per_sec"].to_numpy(dtype=float) / 1e6
    agg_tp_m = float(cl["test_raw_events"].sum()) / float(cl["stream_infer_sec"].sum()) / 1e6

    # 4-stage runtime shares summing to 100% of total_e2e_sec
    e2e = cl["total_e2e_sec"].to_numpy(dtype=float)
    s_load = (cl["cold_start_sec"] + cl["data_load_sec"]).to_numpy(dtype=float)
    s_hist = cl["hist_scan_sec"].to_numpy(dtype=float)
    s_gpu = (cl["f2_feat_gpu_sec"] + cl["trans_gpu_sec"]).to_numpy(dtype=float)
    s_back = (cl["residual_shrink_sec"] + cl["pot_stream_agg_sec"] + cl["j_act_k8_confirm_sec"]).to_numpy(dtype=float)
    assert np.allclose(s_load + s_hist + s_gpu + s_back, e2e, atol=0.10), "Stage timing sum mismatch!"

    p_load = 100.0 * s_load / e2e
    p_hist = 100.0 * s_hist / e2e
    p_gpu = 100.0 * s_gpu / e2e
    p_back = 100.0 * s_back / e2e

    # Peak GPU VRAM across 6 datasets (MiB) — STRICTLY ZERO Base-C!
    vram_items = [("CausaLite", float(cl["peak_vram_alloc_mb"].max()), C_HERO)]
    ext_t = df_p1[df_p1["row_type"] == "ext_tuned_hist"]
    for m in PUBLISHED_BASELINES:
        sub = ext_t[ext_t["method"] == f"T_{m}"]
        vram_items.append((f"T-{BASELINE_DISP[m]}", float(sub["peak_vram_alloc_mb"].max()), SYS_COLORS[m]))
    vram_items.sort(key=lambda t: t[1])

    fig = plt.figure(figsize=(12.6, 5.0), facecolor="white")
    ax_tp = fig.add_axes([0.075, 0.560, 0.435, 0.305])
    ax_sh = fig.add_axes([0.075, 0.165, 0.435, 0.340], sharex=ax_tp)
    ax_vr = fig.add_axes([0.625, 0.165, 0.350, 0.700])

    x = np.arange(len(CANONICAL_DS), dtype=float)
    _grid(ax_tp, axis="y")
    bars = ax_tp.bar(x, tp_m, width=0.56, color=C_HERO, edgecolor=C_EDGE, lw=0.65, zorder=3)
    ax_tp.axhline(agg_tp_m, color=C_VERMILION, linestyle="--", linewidth=1.25, zorder=4)

    ymax_raw = max(float(tp_m.max()), agg_tp_m)
    step = 1.0 if ymax_raw > 2.2 else 0.5
    ylim_top = math.ceil((ymax_raw * 1.24) / step) * step
    yticks = np.arange(0.0, ylim_top + 1e-6, step)
    if len(yticks) > 6:
        step *= 2.0
        ylim_top = math.ceil((ymax_raw * 1.24) / step) * step
        yticks = np.arange(0.0, ylim_top + 1e-6, step)

    # Pick open x-slot for aggregate callout (above shortest neighboring bar near center-left!)
    lbl_x = 1.85
    ax_tp.text(
        lbl_x, agg_tp_m + 0.04 * ylim_top, f"Aggregate: {agg_tp_m:.2f}M ev/s",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90), zorder=6,
    )

    for rect, val in zip(bars, tp_m):
        cx = rect.get_x() + rect.get_width() / 2
        if abs(val - agg_tp_m) < 0.11 * ylim_top and val < agg_tp_m:
            ax_tp.text(
                cx, val - 0.03 * ylim_top, f"{val:.2f}M",
                ha="center", va="top", fontsize=7.5, fontweight="bold", color="white", zorder=6,
            )
        else:
            ax_tp.text(
                cx, val + 0.025 * ylim_top, f"{val:.2f}M",
                ha="center", va="bottom", fontsize=7.5, color="#1A1A1A",
                bbox=dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.90), zorder=6,
            )

    ax_tp.set_ylim(0.0, ylim_top)
    ax_tp.set_yticks(yticks)
    ax_tp.set_ylabel("Throughput\n(M events/s)")
    ax_tp.set_title("(a) Per-Dataset Streaming Throughput & Stage Runtime Share (Seed 0)", loc="left", fontsize=9.6, pad=18)
    plt.setp(ax_tp.get_xticklabels(), visible=False)
    ax_tp.tick_params(axis="x", length=0)

    # Stacked 100% Runtime Share (%)
    C_LOAD = "#C5D1DD"
    C_HIST = "#6FA3D6"
    C_GPU = C_AMBER
    C_BACK = C_TEAL
    ax_sh.bar(x, p_load, width=0.56, color=C_LOAD, edgecolor=C_EDGE, lw=0.45, hatch="///", label="Load", zorder=3)
    ax_sh.bar(x, p_hist, width=0.56, bottom=p_load, color=C_HIST, edgecolor=C_EDGE, lw=0.45, label="History Scan", zorder=3)
    ax_sh.bar(x, p_gpu, width=0.56, bottom=p_load + p_hist, color=C_GPU, edgecolor=C_EDGE, lw=0.45, label="GPU Inference", zorder=3)
    ax_sh.bar(x, p_back, width=0.56, bottom=p_load + p_hist + p_gpu, color=C_BACK, edgecolor=C_EDGE, lw=0.45, label="Backend", zorder=3)
    ax_sh.set_ylim(0.0, 106.0)
    ax_sh.set_yticks([0, 25, 50, 75, 100])
    ax_sh.set_ylabel("Runtime Share (%)")
    ax_sh.set_xticks(x)
    ax_sh.set_xticklabels([DS_LABEL_FIG[ds] for ds in CANONICAL_DS], rotation=22, ha="right", fontsize=8.3)
    ax_sh.set_xlim(-0.55, len(CANONICAL_DS) - 0.45)
    fig.align_ylabels([ax_tp, ax_sh])

    leg_a = [
        Patch(facecolor=C_LOAD, edgecolor=C_EDGE, lw=0.5, hatch="///", label="Load"),
        Patch(facecolor=C_HIST, edgecolor=C_EDGE, lw=0.5, label="History Scan"),
        Patch(facecolor=C_GPU, edgecolor=C_EDGE, lw=0.5, label="GPU Inference"),
        Patch(facecolor=C_BACK, edgecolor=C_EDGE, lw=0.5, label="Backend"),
    ]
    fig.legend(
        handles=leg_a, loc="upper center", bbox_to_anchor=(0.295, 0.915),
        ncol=4, fontsize=7.6, columnspacing=0.9, handlelength=1.25, handletextpad=0.32, frameon=False,
    )

    # Panel (b): Peak GPU VRAM (MiB, log scale)
    y_pos = np.arange(len(vram_items), dtype=float)
    lbls = [t[0] for t in vram_items]
    _grid(ax_vr, axis="x")
    for yi, (lbl, v, col) in enumerate(vram_items):
        is_cl = lbl == "CausaLite"
        ax_vr.barh(
            yi, v, height=0.60, color=col,
            edgecolor="#0B2239" if is_cl else C_EDGE,
            lw=1.2 if is_cl else 0.65, zorder=3,
        )
        ax_vr.text(
            v * 1.12, yi, f"{v:,.0f} MiB", ha="left", va="center",
            fontsize=8.0 if is_cl else 7.6,
            fontweight="bold" if is_cl else "normal",
            color=C_HERO if is_cl else "#1A1A1A", zorder=5,
        )

    ax_vr.set_xscale("log")
    ax_vr.set_xlim(100.0, 75_000.0)
    ax_vr.set_xticks([100, 1000, 10000])
    ax_vr.set_xticklabels(["100", "1,000", "10,000"])
    ax_vr.set_yticks(y_pos)
    ax_vr.set_yticklabels(lbls, fontsize=8.4)
    for tl in ax_vr.get_yticklabels():
        if tl.get_text() == "CausaLite":
            tl.set_fontweight("bold")
            tl.set_color(C_HERO)
    ax_vr.invert_yaxis()
    ax_vr.set_xlabel("Peak GPU VRAM (MiB, log scale)")
    ax_vr.set_title("(b) Peak GPU VRAM Across 6 Datasets", loc="left", fontsize=9.6, pad=18)

    fig.text(
        0.80, 0.03,
        "VRAM protocol note: PyTorch peak allocated for CausaLite vs. nvidia-smi peak for baselines.",
        ha="center", va="bottom", fontsize=7.4, style="italic", color="#4A5568",
    )

    stem = "fig6_efficiency_breakdown"
    base = out_figs / stem
    mpl.rcParams["pdf.fonttype"] = 42
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    mpl.rcParams["svg.fonttype"] = "none"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    mpl.rcParams["svg.fonttype"] = "path"
    fig.savefig(out_figs / f"{stem}_path.svg", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)

    # Audit: 0 raster images in PDF, 0 Base-C / MSTC in PDF/SVG, 300-DPI PNG
    pdf_p = base.with_suffix(".pdf")
    img_out = subprocess.check_output(["pdfimages", "-list", str(pdf_p)], text=True)
    img_rows = [ln for ln in img_out.splitlines()[2:] if ln.strip()]
    assert len(img_rows) == 0, f"Raster images found in Fig 6 PDF: {img_rows}"
    pdf_txt = subprocess.check_output(["pdftotext", str(pdf_p), "-"], text=True)
    for bad in ("Base-C", "MSTC", "11_k8"):
        assert bad.lower() not in pdf_txt.lower(), f"Banned token {bad} in Fig 6 PDF!"
    w, h, dpi = read_png_info(base.with_suffix(".png"))
    assert abs(dpi - 300.0) < 2.0, f"Fig 6 PNG DPI != 300: {dpi}"

    print(
        f"[FIG 6 PASS] agg_tp={agg_tp_m:.2f}M ev/s | 0 raster in PDF | 0 Base-C/MSTC | PNG={w}x{h}@{dpi:.0f}dpi",
        flush=True,
    )
    return {
        "agg_throughput_m_ev_per_sec": round(agg_tp_m, 3),
        "per_ds_m_ev_per_sec": {ds: round(float(v), 3) for ds, v in zip(CANONICAL_DS, tp_m)},
        "pdf_raster_images": 0,
        "png_px": f"{w}x{h}@{dpi:.0f}dpi",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--bench-csv", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    repo_root = Path(args.repo_root)
    bench_csv = Path(args.bench_csv)
    out_root = Path(args.out_root)
    t4 = build_and_render_table4(repo_root, bench_csv, out_root / "tables")
    f6 = plot_and_audit_fig6(repo_root, bench_csv, out_root / "figs")
    summary = {"status": "ALL_PASS", "elapsed_sec": round(time.perf_counter() - t0, 2), "table4": t4, "fig6": f6}
    (out_root / "tables/export_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[EXPORT SPEED TABLES & FIG 6 ALL PASS] in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
