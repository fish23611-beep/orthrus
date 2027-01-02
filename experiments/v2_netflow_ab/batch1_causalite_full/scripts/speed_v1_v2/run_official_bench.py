#!/usr/bin/env python3
"""Official Isolated Seed 0 Benchmark Launcher for CausaLite P1 `speed_v1`.

Runs clean sequential cold-start subprocesses on GPU 0 (zero `--save-dump`, zero GT evaluation
in timed processes, explicit CUDA sync, all C++ `.so` precompiled beforehand) across all 6 DARPA TC
datasets (`THEIA_E3`, `CADETS_E3`, `CLEARSCOPE_E3`, `THEIA_E5`, `CADETS_E5`, `CLEARSCOPE_E5`):
  1. Rebuilds Post-VAL snapshot (`build_deploy_snapshot.py --force`) to capture clean `offline_prep_sec`
  2. Runs `Deploy` (`run_deploy_infer.py`) — primary deployment-phase TEST inference timing
  3. Runs `Full` (`run_fast_infer.py`) — apples-to-apples same-input-origin pure-engineering timing

Writes `$S/bench_runs.csv` and automatically calls `export_speed_tables_and_fig6.py` to regenerate
and audit Table 4(a)/(b) and Fig. 6 under `$S/{tables,figs}/`.
"""
from __future__ import annotations

import os, sys
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

DEFAULT_REPO = Path(__file__).resolve().parents[5]
DEFAULT_P1_DATA = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("phase2b_tc6_p1/20261222_p1_vs_9g")
DEFAULT_GPY = os.environ.get("GPY", sys.executable)
DEFAULT_PY = os.environ.get("AUDIT_PY", sys.executable)
CANONICAL_DS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")


def check_idle_or_die(force: bool, gpu_arg: str = "auto") -> dict[str, Any]:
    out_ps = subprocess.run(
        ["bash", "-lc", 'ps -ef | grep -E "sprint2|v24|chain_thesis" | grep -v grep || true'],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    out_gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    gpus: dict[int, tuple[int, int]] = {}
    for ln in out_gpu.splitlines():
        ps = [x.strip() for x in ln.split(",")]
        if len(ps) == 3 and ps[0].isdigit():
            gpus[int(ps[0])] = (int(ps[1]), int(ps[2]))
    load1, load5, load15 = os.getloadavg()

    chosen_gpu: int | None = None
    if gpu_arg == "auto":
        for gi in sorted(gpus):
            u, m = gpus[gi]
            if u <= 20 and m <= 2500:
                chosen_gpu = gi
                break
        if chosen_gpu is None and force:
            chosen_gpu = sorted(gpus, key=lambda g: (gpus[g][0], gpus[g][1]))[0]
    else:
        gi = int(gpu_arg)
        u, m = gpus[gi]
        if force or (u <= 20 and m <= 2500):
            chosen_gpu = gi

    info = {
        "sprint2_procs": out_ps,
        "gpus": {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in gpus.items()},
        "chosen_gpu": chosen_gpu,
        "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
    }
    print(f"[IDLE CHECK] {json.dumps(info)}", flush=True)
    if not force:
        if out_ps:
            raise RuntimeError(f"Sprint2/chain_thesis background process active:\n{out_ps}")
        if chosen_gpu is None:
            raise RuntimeError(f"No idle GPU available (requested={gpu_arg}): {gpus}")
    return info


def precompile_all_libs(gpy: str, code_dir: Path) -> None:
    snippet = (
        "import sys; sys.path.insert(0, %r); "
        "import p1_backend_fast, p1_struct_hist_fast, p1_trans_fast; "
        "p1_backend_fast.get_backend_fast_lib(); "
        "p1_struct_hist_fast.get_win_pair_fast_lib(); "
        "p1_struct_hist_fast.get_she_fast_lib(); "
        "p1_trans_fast.get_trans_fast_lib(); "
        "print('[PRECOMPILE] All 4 C/C++ shared libraries ready.', flush=True)"
    ) % str(code_dir)
    subprocess.run([gpy, "-c", snippet], check=True)


def run_bench(
    *,
    repo_root: Path,
    p1_data_root: Path,
    s_root: Path,
    gpy: str,
    py_exe: str,
    seed: int,
    skip_snap_rebuild: bool,
    force_idle: bool,
    pot_threads: int,
    gpu_arg: str = "auto",
) -> Path:
    t0 = perf_counter()
    idle_info = check_idle_or_die(force_idle, gpu_arg=gpu_arg)
    chosen_gpu = idle_info["chosen_gpu"]
    sub_env = dict(os.environ)
    if chosen_gpu is not None:
        sub_env["CUDA_VISIBLE_DEVICES"] = str(chosen_gpu)
    code_dir = s_root / "code"
    snap_root = s_root / "snapshots"
    run_out = s_root / "cache/official_runs"
    run_out.mkdir(parents=True, exist_ok=True)

    precompile_all_libs(gpy, code_dir)

    # Load baseline anchors from read-only p1_efficiency.csv
    base_csv = repo_root / "experiments/paper2_recon/causalite_p1_final/tables/p1_efficiency.csv"
    base_map: dict[str, dict[str, Any]] = {}
    with base_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "ours_s0_clean" and r["method"] == "11_k8":
                base_map[r["dataset"]] = r

    rows: list[dict[str, Any]] = []
    for ds in CANONICAL_DS:
        print(f"\n==================== [{ds} S{seed}] ====================", flush=True)
        if not skip_snap_rebuild:
            subprocess.run(
                [
                    gpy, str(code_dir / "build_deploy_snapshot.py"),
                    "--dataset", ds, "--seed", str(seed),
                    "--repo-root", str(repo_root),
                    "--p1-data-root", str(p1_data_root),
                    "--snap-root", str(snap_root),
                    "--py-exe", py_exe,
                    "--force",
                ],
                env=sub_env,
                check=True,
            )

        # Clean isolated Deploy run (NO --save-dump, NO GT eval!)
        subprocess.run(
            [
                gpy, str(code_dir / "run_deploy_infer.py"),
                "--dataset", ds, "--seed", str(seed),
                "--repo-root", str(repo_root),
                "--p1-data-root", str(p1_data_root),
                "--snap-root", str(snap_root),
                "--out-dir", str(run_out),
                "--py-exe", py_exe,
                "--pot-threads", str(pot_threads),
            ],
            env=sub_env,
            check=True,
        )
        dep = json.loads((run_out / f"deploy_{ds}_s{seed}.json").read_text(encoding="utf-8"))

        # Clean isolated Full run (same-input-origin apples-to-apples, NO --save-dump!)
        subprocess.run(
            [
                gpy, str(code_dir / "run_fast_infer.py"),
                "--dataset", ds, "--seed", str(seed),
                "--repo-root", str(repo_root),
                "--p1-data-root", str(p1_data_root),
                "--out-dir", str(run_out),
                "--py-exe", py_exe,
                "--pot-threads", str(pot_threads),
            ],
            env=sub_env,
            check=True,
        )
        ful = json.loads((run_out / f"full_{ds}_s{seed}.json").read_text(encoding="utf-8"))

        b = base_map[ds]
        b_tot = float(b["total_e2e_sec"])
        b_rss = float(b["peak_rss_mb"])
        b_vram = float(b["peak_vram_alloc_mb"])

        for mode_d, prep_v in ((dep, dep["offline_prep_sec"]), (ful, 0.0)):
            tot = float(mode_d["total_e2e_sec"])
            rss = float(mode_d["peak_rss_mb"])
            rows.append({
                "mode": mode_d["mode"],
                "dataset": ds,
                "seed": seed,
                "test_raw_events": mode_d["test_raw_events"],
                "test_agg_edges": mode_d["test_agg_edges"],
                "offline_prep_sec": round(float(prep_v), 3),
                "cold_start_sec": mode_d["cold_start_sec"],
                "data_load_sec": mode_d["data_load_sec"],
                "hist_scan_sec": mode_d["hist_scan_sec"],
                "worker_total_sec": mode_d["worker_total_sec"],
                "f2_feat_gpu_sec": mode_d["f2_feat_gpu_sec"],
                "trans_gpu_sec": mode_d["trans_gpu_sec"],
                "frontend_stream_wall_sec": mode_d["frontend_stream_wall_sec"],
                "residual_shrink_sec": mode_d["residual_shrink_sec"],
                "pot_stream_agg_sec": mode_d["pot_stream_agg_sec"],
                "j_act_k8_confirm_sec": mode_d["j_act_k8_confirm_sec"],
                "stream_infer_sec": mode_d["stream_infer_sec"],
                "total_e2e_sec": tot,
                "throughput_raw_ev_per_sec": mode_d["throughput_raw_ev_per_sec"],
                "throughput_e2e_raw_ev_per_sec": mode_d["throughput_e2e_raw_ev_per_sec"],
                "peak_vram_alloc_mb": mode_d["peak_vram_alloc_mb"],
                "peak_vram_res_mb": mode_d["peak_vram_res_mb"],
                "peak_vram_smi_mb": mode_d["peak_vram_smi_mb"],
                "peak_rss_gpy_mb": mode_d["peak_rss_gpy_mb"],
                "peak_rss_py_mb": mode_d["peak_rss_py_mb"],
                "peak_rss_mb": rss,
                "baseline_infer_sec": round(b_tot, 3),
                "baseline_rss_mb": round(b_rss, 2),
                "baseline_vram_alloc_mb": round(b_vram, 2),
                "speedup_vs_baseline": round(b_tot / max(tot, 1e-6), 2),
                "ram_reduction_x": round(b_rss / max(rss, 1e-6), 2),
            })

    # Write $S/bench_runs.csv cleanly (Deploy rows first, then Full rows)
    rows.sort(key=lambda r: (0 if r["mode"] == "Deploy" else 1, CANONICAL_DS.index(r["dataset"])))
    csv_path = s_root / "bench_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    dep_tot = sum(r["total_e2e_sec"] for r in rows if r["mode"] == "Deploy")
    dep_prep = sum(r["offline_prep_sec"] for r in rows if r["mode"] == "Deploy")
    dep_rss = max(r["peak_rss_mb"] for r in rows if r["mode"] == "Deploy")
    dep_vram = max(r["peak_vram_alloc_mb"] for r in rows if r["mode"] == "Deploy")
    ful_tot = sum(r["total_e2e_sec"] for r in rows if r["mode"] == "Full")
    ful_rss = max(r["peak_rss_mb"] for r in rows if r["mode"] == "Full")
    base_tot = sum(float(base_map[ds]["total_e2e_sec"]) for ds in CANONICAL_DS)
    base_rss = max(float(base_map[ds]["peak_rss_mb"]) for ds in CANONICAL_DS)

    print(
        f"\n[OFFICIAL BENCH DONE in {perf_counter() - t0:.1f}s] -> {csv_path}\n"
        f"  Baseline : Infer={base_tot:7.2f}s | Peak RAM={base_rss:8.1f} MiB\n"
        f"  Full     : Infer={ful_tot:7.2f}s ({base_tot/ful_tot:5.2f}x) | Peak RAM={ful_rss:8.1f} MiB ({base_rss/ful_rss:.2f}x down)\n"
        f"  Deploy   : Infer={dep_tot:7.2f}s ({base_tot/dep_tot:5.2f}x) | Offline Prep={dep_prep:6.2f}s | "
        f"Peak RAM={dep_rss:8.1f} MiB ({base_rss/dep_rss:.2f}x down) | Peak VRAM={dep_vram:.1f} MiB",
        flush=True,
    )

    # Automatically export & audit Table 4(a)/(b) + Fig. 6!
    export_py = code_dir / "export_speed_tables_and_fig6.py"
    if export_py.exists():
        subprocess.run(
            [
                gpy, str(export_py),
                "--repo-root", str(repo_root),
                "--bench-csv", str(csv_path),
                "--out-root", str(s_root),
            ],
            check=True,
        )
    return csv_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--p1-data-root", default=str(DEFAULT_P1_DATA))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--gpy", default=DEFAULT_GPY)
    ap.add_argument("--py-exe", default=DEFAULT_PY)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-snap-rebuild", action="store_true")
    ap.add_argument("--force-idle", action="store_true")
    ap.add_argument("--pot-threads", type=int, default=4)
    ap.add_argument("--gpu", default="auto", help="GPU index (0/1) or 'auto'")
    args = ap.parse_args()

    s_root = Path(args.out_root) if args.out_root else Path(__file__).resolve().parent.parent
    run_bench(
        repo_root=Path(args.repo_root),
        p1_data_root=Path(args.p1_data_root),
        s_root=s_root,
        gpy=args.gpy,
        py_exe=args.py_exe,
        seed=args.seed,
        skip_snap_rebuild=args.skip_snap_rebuild,
        force_idle=args.force_idle,
        pot_threads=args.pot_threads,
        gpu_arg=args.gpu,
    )


if __name__ == "__main__":
    main()
