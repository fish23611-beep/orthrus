#!/usr/bin/env python3
"""Master Orchestrator for CausaLite (`11_k8`) Paper 1 Final Experiments.

Supports:
  --resume       : Idempotently execute any unfinished stages and reuse all completed caches (default).
  --compile-only : Recompile all CSV/LaTeX tables, review_tc6/check_k50 outputs, publication figures, and reports.
  --fast         : Run Stage 1 self-tests + Stage 2 CPU extraction & fast report (`P1_FAST_ZH.md`) only.
  --efficiency   : Run Stage 3.1 exact parameter audit + clean isolated single-process Seed-0 timing only.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

W_DIR = Path(__file__).resolve().parent
CODE_DIR = W_DIR / "code"
REPO = (Path(__file__).resolve().parents[3])
D_DIR = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "causalite_p1_final")
PY = sys.executable
GPY = sys.executable
ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")


def _run(cmd: list[str], *, cpu_only: bool = True) -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(D_DIR / "tmp")
    env["XDG_CACHE_HOME"] = str(D_DIR / "cache")
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO), env=env, check=True)


def run_self_tests() -> None:
    _run([PY, str(CODE_DIR / "review_tc6.py"), "--self-test"], cpu_only=True)
    _run([PY, str(CODE_DIR / "check_k50.py")], cpu_only=True)


def ensure_stage2_inputs(*, force: bool = False) -> None:
    # 1. Verify replayable 11_k8 entrypoint across all 30 cells
    _run([PY, "-u", str(CODE_DIR / "replay_11k8.py"), "--dataset", "ALL"], cpu_only=True)

    # 2. Ensure C-background full ranking & 4 extra ablation rows (30/30)
    for ds in ALL_DATASETS:
        need = force or any(not (D_DIR / f"cache/cbg_abl_{ds}_s{sd}.json").exists() for sd in range(5))
        if need:
            cmd = [GPY, "-u", str(CODE_DIR / "p1_build_c_bg_and_ablation.py"), "--dataset", ds]
            if force:
                cmd.append("--force")
            _run(cmd, cpu_only=True)

    # 3. Ensure 18-method review JSONs + alert root shards (6/6 datasets)
    for ds in ALL_DATASETS:
        need = force or not (D_DIR / f"cache/cell_stats_{ds}.json").exists() or not (D_DIR / f"inputs/shards/roots_{ds}.parquet").exists()
        if need:
            cmd = [PY, "-u", str(CODE_DIR / "p1_extract_reviews.py"), "--dataset", ds]
            if force:
                cmd.append("--force")
            _run(cmd, cpu_only=True)


def run_stage2_compile() -> None:
    _run([PY, "-u", str(CODE_DIR / "p1_compile_stage2.py")], cpu_only=True)


def run_stage3_efficiency(*, compile_only: bool = False, force: bool = False) -> None:
    cmd = [PY, "-u", str(CODE_DIR / "p1_efficiency_s0.py")]
    if compile_only:
        cmd.append("--compile-only")
    elif force:
        cmd.append("--force")
    _run(cmd, cpu_only=False)


def run_stage3_plots() -> None:
    _run([GPY, "-u", str(CODE_DIR / "plot_p1_figs.py")], cpu_only=True)


def run_stage4_report() -> None:
    _run([PY, "-u", str(CODE_DIR / "p1_final_report.py")], cpu_only=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CausaLite (11_k8) Paper 1 Final Experiment Orchestrator")
    ap.add_argument("--resume", action="store_true", help="Resume idempotently (skip completed cells)")
    ap.add_argument("--compile-only", action="store_true", help="Recompile tables, review outputs, figs & report only")
    ap.add_argument("--fast", action="store_true", help="Run Stage 1 + Stage 2 CPU fast report only")
    ap.add_argument("--efficiency", action="store_true", help="Run Stage 3.1 isolated S0 efficiency & params only")
    ap.add_argument("--force", action="store_true", help="Force recompute selected stages")
    args = ap.parse_args()

    if args.compile_only:
        run_self_tests()
        run_stage2_compile()
        if (D_DIR / "bench/params_audit.json").exists():
            run_stage3_efficiency(compile_only=True)
        run_stage3_plots()
        run_stage4_report()
        return

    if args.efficiency:
        run_stage3_efficiency(compile_only=False, force=args.force)
        if (D_DIR / "cache/stage2_summary.json").exists():
            run_stage4_report()
        return

    if args.fast:
        run_self_tests()
        ensure_stage2_inputs(force=args.force)
        run_stage2_compile()
        return

    # Full pipeline (--resume or default)
    run_self_tests()
    ensure_stage2_inputs(force=args.force)
    run_stage2_compile()
    run_stage3_efficiency(compile_only=False, force=args.force)
    run_stage3_plots()
    run_stage4_report()


if __name__ == "__main__":
    main()
