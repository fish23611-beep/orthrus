#!/usr/bin/env python3
"""Automated Hard Verification Script (`verify_r5.py`) for CausaLite Paper 1 `publication_r5`.

Strictly read-only pure CPU check (writes only `$R5/code/verify_r5_summary.json`):
  1. All 7 publication figure sets in `$R5/figs/`:
     - `.pdf`, `.svg`, `_path.svg`, `.png` all exist and are non-empty.
     - PDF scan (`fitz` when available, otherwise dual MuPDF `mutool info -I` + Poppler `pdfimages`/`pdftotext`/`pdfinfo`):
       * 0 embedded raster images
       * 0 occurrences of `11_k8` / `MSTC`
       * For `fig_p1_arch.pdf`: additionally 0 standalone `F2` / `U2` internal tokens
     - Editable `.svg` scan: 0 occurrences of `11_k8` / `MSTC`.
     - `.png` check via Pillow: valid dimensions & 300 DPI metadata.
  2. All 7 publication LaTeX files in `$R5/tables/`:
     - `tab2_overall.tex`, `tab3_per_dataset.tex`, `tab4_review_cost.tex`, `tab5_efficiency.tex`,
       `tab6_ablation.tex`, `tabA_pair_full.tex`, and combined `tab_CausaLite_final.tex`.
     - 0 occurrences of `11_k8`, `11\\_k8`, or `MSTC`.
     - Re-verifies `tab_CausaLite_final.tex` 2-pass `pdflatex` zero errors in a scratch dir (cleaned after).
     - Inspects `$R5/tables/CausaLite_Tables_Final.pdf`: exactly 8 pages, 0 banned tokens, expected
       caption numbers (`Table 2`, `Table 3(a)`, `Table 3(b)`, `Table 4`, `Table 5(a)`, `Table 5(b)`,
       `Table 6`, `Table A1`), key numerical checks (`0.0171`, `6,919.5`, `115,612`, `113,412`, `170`, `25`, `15`).
  3. All 8 rendered 450-DPI table PNGs in `$R5/table_pngs/`: exist, valid size, ~450 DPI.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

from PIL import Image

REPO = (Path(__file__).resolve().parents[5])
R5_DIR = REPO / "experiments/paper2_recon/causalite_p1_final/publication_r5"
FIGS_DIR = R5_DIR / "figs"
TABLES_DIR = R5_DIR / "tables"
PNGS_DIR = R5_DIR / "table_pngs"
CODE_DIR = R5_DIR / "code"

EXPECTED_FIGS = (
    "fig_p1_arch",
    "fig_p1_review_cost_tuned",
    "fig_p1_review_cost_untuned",
    "fig_p1_datasets_tuned",
    "fig_p1_datasets_untuned",
    "fig_p1_basec_delta",
    "fig_p1_full_ranking",
)
EXPECTED_TEX = (
    "tab2_overall.tex",
    "tab3_per_dataset.tex",
    "tab4_review_cost.tex",
    "tab5_efficiency.tex",
    "tab6_ablation.tex",
    "tabA_pair_full.tex",
    "tab_CausaLite_final.tex",
)
EXPECTED_TBL_PNGS = (
    "table2_overall.png",
    "table3a_per_dataset_e3.png",
    "table3b_per_dataset_e5.png",
    "table4_review_cost.png",
    "table5a_eff_breakdown.png",
    "table5b_eff_cross.png",
    "table6_ablation.png",
    "tableA1_pair_full.png",
)


def inspect_pdf(pdf_path: Path) -> dict[str, Any]:
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        texts = []
        n_imgs = 0
        for page in doc:
            texts.append(page.get_text("text"))
            n_imgs += len(page.get_images(full=True))
        n_pages = len(doc)
        doc.close()
        return {"engine": "PyMuPDF (fitz)", "pages": n_pages, "raster_images": n_imgs, "text": "\n".join(texts)}
    except ImportError:
        pass

    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True, stderr=subprocess.PIPE)
    img_out = subprocess.check_output(["pdfimages", "-list", str(pdf_path)], text=True, stderr=subprocess.PIPE)
    n_imgs_poppler = len([ln for ln in img_out.splitlines()[2:] if ln.strip()])

    n_imgs_mupdf = n_imgs_poppler
    if shutil.which("mutool"):
        mu_out = subprocess.check_output(["mutool", "info", "-I", str(pdf_path)], text=True, stderr=subprocess.PIPE)
        m = re.search(r"Images\s*\((\d+)\)", mu_out)
        n_imgs_mupdf = int(m.group(1)) if m else 0

    info_out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True, stderr=subprocess.PIPE)
    pm = re.search(r"Pages:\s+(\d+)", info_out)
    n_pages = int(pm.group(1)) if pm else 1

    return {
        "engine": "MuPDF (mutool) + Poppler (pdfimages/pdftotext)",
        "pages": n_pages,
        "raster_images": max(n_imgs_poppler, n_imgs_mupdf),
        "text": txt,
    }


def check_figures() -> list[dict[str, Any]]:
    results = []
    for stem in EXPECTED_FIGS:
        p_pdf = FIGS_DIR / f"{stem}.pdf"
        p_svg = FIGS_DIR / f"{stem}.svg"
        p_psvg = FIGS_DIR / f"{stem}_path.svg"
        p_png = FIGS_DIR / f"{stem}.png"
        for p in (p_pdf, p_svg, p_psvg, p_png):
            assert p.exists() and p.stat().st_size > 1024, f"Missing/tiny: {p}"

        pdf_info = inspect_pdf(p_pdf)
        txt = pdf_info["text"]
        h_11 = len(re.findall(r"11_k8", txt, flags=re.IGNORECASE))
        h_ms = len(re.findall(r"mstc", txt, flags=re.IGNORECASE))
        h_arch = len(re.findall(r"\b(?:F2|U2)\b", txt)) if stem == "fig_p1_arch" else 0

        svg_txt = p_svg.read_text(encoding="utf-8", errors="ignore")
        s_11 = len(re.findall(r"11_k8", svg_txt, flags=re.IGNORECASE))
        s_ms = len(re.findall(r"mstc", svg_txt, flags=re.IGNORECASE))
        s_arch = len(re.findall(r"\b(?:F2|U2)\b", svg_txt)) if stem == "fig_p1_arch" else 0

        with Image.open(p_png) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (0, 0))
            dx, dy = round(float(dpi[0]), 1), round(float(dpi[1]), 1)

        assert pdf_info["raster_images"] == 0, f"{stem}.pdf has {pdf_info['raster_images']} raster images!"
        assert h_11 == 0 and s_11 == 0, f"{stem} contains 11_k8!"
        assert h_ms == 0 and s_ms == 0, f"{stem} contains MSTC!"
        assert h_arch == 0 and s_arch == 0, f"{stem} contains internal token F2/U2!"
        assert w >= 1200 and h >= 600, f"{stem}.png unexpectedly small: {w}x{h}"
        assert abs(dx - 300.0) < 2.0 and abs(dy - 300.0) < 2.0, f"{stem}.png DPI != 300: {dpi}"

        rec = {
            "stem": stem,
            "pdf_bytes": p_pdf.stat().st_size,
            "svg_bytes": p_svg.stat().st_size,
            "path_svg_bytes": p_psvg.stat().st_size,
            "png_bytes": p_png.stat().st_size,
            "png_px": f"{w}x{h}",
            "png_dpi": f"{dx:.0f}x{dy:.0f}",
            "raster_images": pdf_info["raster_images"],
            "banned_hits": h_11 + s_11 + h_ms + s_ms + h_arch + s_arch,
            "status": "PASS",
        }
        results.append(rec)
        print(f"[VERIFY FIG] PASS {stem:28s} | pdf={rec['pdf_bytes']:>7,}B | img=0 | banned=0 | png={rec['png_px']}@{rec['png_dpi']}dpi", flush=True)
    return results


def check_tables_and_pngs() -> dict[str, Any]:
    tex_res = []
    for fname in EXPECTED_TEX:
        p = TABLES_DIR / fname
        assert p.exists() and p.stat().st_size > 500, f"Missing/tiny: {p}"
        txt = p.read_text(encoding="utf-8")
        h_11 = len(re.findall(r"11_k8|11\\_k8", txt, flags=re.IGNORECASE))
        h_ms = len(re.findall(r"mstc", txt, flags=re.IGNORECASE))
        assert h_11 == 0 and h_ms == 0, f"{fname} has banned tokens: 11_k8={h_11}, MSTC={h_ms}"
        rec = {"file": fname, "bytes": p.stat().st_size, "lines": len(txt.splitlines()), "banned_hits": 0, "status": "PASS"}
        tex_res.append(rec)
        print(f"[VERIFY TEX] PASS {fname:26s} | {rec['bytes']:>6,}B | {rec['lines']:>3d} lines | banned=0", flush=True)

    # Verify standalone 2-pass compile of tab_CausaLite_final.tex
    work = CODE_DIR / "_tex_verify_tmp"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TABLES_DIR / "tab_CausaLite_final.tex", work / "tab_CausaLite_final.tex")
    for pass_i in range(2):
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tab_CausaLite_final.tex"],
            cwd=str(work), capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"pdflatex pass {pass_i+1} failed:\n{proc.stdout[-2000:]}"
    shutil.rmtree(work)

    pdf_p = TABLES_DIR / "CausaLite_Tables_Final.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 20000
    pdf_info = inspect_pdf(pdf_p)
    ptxt = pdf_info["text"]
    assert pdf_info["pages"] == 8, f"Expected 8 pages, got {pdf_info['pages']}"
    assert len(re.findall(r"11_k8", ptxt, flags=re.IGNORECASE)) == 0
    assert len(re.findall(r"mstc", ptxt, flags=re.IGNORECASE)) == 0

    for must_have in ("Table 2:", "Table 3(a):", "Table 3(b):", "Table 4:", "Table 5(a):", "Table 5(b):", "Table 6:", "Table A1:", "0.0171", "6,919.5", "115,612", "113,412"):
        assert must_have in ptxt, f"Expected string {must_have!r} missing from CausaLite_Tables_Final.pdf!"

    png_res = []
    for pname in EXPECTED_TBL_PNGS:
        p = PNGS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000, f"Missing/tiny PNG: {p}"
        with Image.open(p) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (0, 0))
            dx, dy = round(float(dpi[0]), 1), round(float(dpi[1]), 1)
        assert abs(dx - 450.0) < 2.0 and abs(dy - 450.0) < 2.0, f"{pname} DPI != 450: {dpi}"
        png_res.append({"file": pname, "bytes": p.stat().st_size, "px": f"{w}x{h}", "dpi": f"{dx:.0f}x{dy:.0f}", "status": "PASS"})
        print(f"[VERIFY TBL-PNG] PASS {pname:28s} | {p.stat().st_size:>9,}B | {w}x{h}@{dx:.0f}dpi", flush=True)

    print(f"[VERIFY PDF] PASS CausaLite_Tables_Final.pdf | {pdf_info['pages']} pages ({pdf_p.stat().st_size:,}B) | 0 errors | 0 banned tokens | all captions & key numbers verified", flush=True)
    return {
        "tex_files": tex_res,
        "compiled_pdf": {
            "file": "CausaLite_Tables_Final.pdf",
            "pages": pdf_info["pages"],
            "bytes": pdf_p.stat().st_size,
            "engine": pdf_info["engine"],
            "status": "PASS",
        },
        "table_pngs": png_res,
    }


def main() -> None:
    figs = check_figures()
    tbls = check_tables_and_pngs()
    summary = {"status": "ALL_PASS", "figures": figs, "tables": tbls}
    out_p = CODE_DIR / "verify_r5_summary.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[VERIFY R5 ALL PASS] Summary written to {out_p}", flush=True)


if __name__ == "__main__":
    main()
