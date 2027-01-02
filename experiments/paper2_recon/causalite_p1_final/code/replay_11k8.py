#!/usr/bin/env python3
"""Replayable Standalone Inference Entrypoint for CausaLite (11_k8 = S_sh U J_act_k8).

Replays the exact locked 11_k8 detector on any `(dataset, seed)` strictly from frozen F2 + Trans
artifacts (zero retraining, zero GT usage in decision path) and emits sorted `(entity_key, emit_time_ns,
aq_score, source)` alerts, verifying bit-exact `alerts_sha256` against v2.3 frozen reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import p1_common as pc  # noqa: E402


def replay_11k8(ds: str, seed: int, *, verify: bool = True) -> dict[str, Any]:
    ds_u = ds.upper()
    tr = json.loads((pc.REPO / f"paper/P1/results/truth/truth_{ds_u}.json").read_text())
    eval_u = set(tr["eligible_candidates"])
    types = tr["alert_types"]

    alerts, confs, srcs = pc.load_11k8_cell(ds_u, int(seed), eval_u)
    ordered = sorted(alerts.keys(), key=lambda u: (-float(confs[u]), u))
    sha = hashlib.sha256("\n".join(sorted(alerts.keys())).encode("utf-8")).hexdigest()

    records = [
        {
            "rank": rk + 1,
            "entity_key": f"{types[u]}:{u}",
            "entity_type": types[u],
            "emit_time_ns": int(alerts[u]),
            "aq_score": round(float(confs[u]), 6),
            "first_emit_source": srcs[u],
        }
        for rk, u in enumerate(ordered)
    ]

    if verify:
        assert sha == tr["alert_hashes"][str(seed)]
        v23_r = next(
            r for r in pc.read_csv(pc.REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/ch3_ablation_v2.csv")
            if r["method"] == "11_k8" and r["dataset"] == ds_u and int(r["seed"]) == int(seed)
        )
        assert len(records) == int(v23_r["TP"]) + int(v23_r["FP"]), (
            f"{ds_u} S{seed}: count mismatch {len(records)} vs {int(v23_r['TP'])+int(v23_r['FP'])}"
        )

    return {
        "model": "CausaLite (11_k8 = S_sh U J_act_k8)",
        "dataset": ds_u,
        "seed": int(seed),
        "n_alerts": len(records),
        "alerts_sha256": sha,
        "alerts": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay frozen CausaLite (11_k8) alert queue")
    ap.add_argument("--dataset", default="ALL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.dataset.upper() == "ALL":
        tot = 0
        for ds in pc.ALL_DATASETS:
            for sd in pc.SEEDS:
                res = replay_11k8(ds, sd, verify=True)
                tot += res["n_alerts"]
        print(f"[REPLAY 11_k8] Verified 30/30 cells bit-exact (total alerts={tot}, expected 1327=634+693).", flush=True)
        assert tot == 1327
    else:
        res = replay_11k8(args.dataset, args.seed, verify=True)
        if args.out:
            pc.atomic_write_json(Path(args.out), res, indent=2)
        print(json.dumps({k: v for k, v in res.items() if k != "alerts"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
