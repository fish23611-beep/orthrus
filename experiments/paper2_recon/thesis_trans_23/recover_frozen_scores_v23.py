#!/usr/bin/env python3
"""Zero-Retrain Frozen Forward Score Recovery for CausaLite-Trans v2.3.

Strictly read-only on `$D0`, `$D1`, `$D22`, `$DB`, and `P1_*` caches.
Writes ONLY into `$D = /mnt/datadisk/yby/mstc/thesis_trans_23/cache/fwd_cache/`.
Supports selective per-seed recovery (`--seeds`) so datasets/seeds that 100% reuse
historical v2.2b deliveries skip GPU forward work completely!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO = (Path(__file__).resolve().parents[3])
V22B_DIR = REPO / "experiments/paper2_recon/thesis_trans_22b"
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_23")
FWD_ROOT = D / "cache/fwd_cache"
TMP_DIR = D / "tmp"
for _p in (FWD_ROOT, TMP_DIR):
    _p.mkdir(parents=True, exist_ok=True)

if str(V22B_DIR) not in sys.path:
    sys.path.insert(0, str(V22B_DIR))

import recover_frozen_scores_v22b as _rec  # noqa: E402

# Redirect all output paths cleanly to v2.3's `$D` (leaving `$DB` 100% untouched/read-only!)
_rec.D = D
_rec.FWD_ROOT = FWD_ROOT
_rec.TMP_DIR = TMP_DIR


def build_hist_v23(ds: str, *, force: bool = False) -> dict[str, Any]:
    return _rec.build_hist_for_fwd(ds, force=force)


def run_fwd_seed_v23(ds: str, seed: int, *, eval_batch_size: int = 32768, force: bool = False) -> dict[str, Any]:
    return _rec.run_frozen_forward_seed(ds, seed, eval_batch_size=eval_batch_size, force=force)


def cleanup_fwd_dataset_v23(ds: str) -> None:
    p = FWD_ROOT / ds.upper()
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
        print(f"[V23-FWD CLEANUP] Released temporary fwd_cache: {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hist", "fwd", "cleanup"), required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds = args.dataset.upper()
    if args.mode == "hist":
        build_hist_v23(ds, force=args.force)
    elif args.mode == "cleanup":
        cleanup_fwd_dataset_v23(ds)
    else:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        t0 = perf_counter()
        infos = []
        for sd in seeds:
            infos.append(run_fwd_seed_v23(ds, sd, force=args.force))
        out_p = D / f"cells/fwd_summary_{ds}.json"
        old = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
        for inf in infos:
            old[str(inf["seed"])] = inf
        tmp = out_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
        print(f"[V23-FWD {ds}] Recovered seeds {seeds} in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
