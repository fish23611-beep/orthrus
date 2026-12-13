#!/usr/bin/env python3
"""Exact VAL (batch_size=1024) tail verification for multi-epoch checkpoints & offline SWA.

Strictly read-only `model.eval()` + `torch.no_grad()`, ZERO retraining.
Matches `run_mstc_phase2_semantic.py:L593` (`val_bs=1024`) to ~3e-6.
"""

from __future__ import annotations

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

AUDIT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from phase1_3_checkpoint_audit import (
    MSTC_3SEED_DIRS,
    OVERLAY_PATH,
    P21_ROOT,
    avg_state_dicts,
    load_eval_context,
    load_plan_a_kwargs,
    load_runner_module,
)
from mstc.co_anomaly_head import CoAnomalyDetector, aggregate_attributed_node_scores
from mstc.phase2_semantic import Phase2FastHistory, SemanticPrototypeClusterer


def main() -> None:
    device = torch.device("cuda:0")
    runner = load_runner_module()
    det_kwargs = load_plan_a_kwargs()
    out_path = AUDIT_DIR / "ckpt_val1024_tails.json"
    results: dict[str, Any] = {}

    plan = [
        ("THEIA_E3", [0, 1, 2], [6, 8, 10, 12], [(9, 12), (7, 12)]),
        ("THEIA_E5", [0, 1, 2], [2, 4, 6, 8, 10, 11, 12], [(9, 12)]),
    ]

    for dataset, seeds, epochs, swa_ranges in plan:
        ds = load_eval_context(dataset)
        cache_dir = P21_ROOT / "features_cache" / dataset
        nf = np.load(cache_dir / "node_features.npy")
        nt = np.load(cache_dir / "node_types.npy")
        results[dataset] = {}

        for seed in seeds:
            run_dir = MSTC_3SEED_DIRS[dataset][seed]
            manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            best_ep = int(manifest["best_epoch"])
            cfg = runner.load_phase2_cfg(dataset, AUDIT_DIR / "_tmp_cfg_unused", overlay_path=OVERLAY_PATH)
            clusterer = SemanticPrototypeClusterer.from_dict(
                json.loads((run_dir / "clusterer.json").read_text(encoding="utf-8"))
            )
            history = Phase2FastHistory(cache_dir, clusterer.assign(nf, nt), device)
            model = runner.build_phase2_model_from_cache(
                cfg, history, clusterer, np.load(run_dir / "triplet_weights.npy"), device
            )
            ref_val = np.load(run_dir / "frozen" / "normal_val_raw.npz")["loss_type"].astype(np.float64)

            targets: list[tuple[str, list[Path]]] = []
            for ep in epochs:
                p = run_dir / "checkpoints" / f"epoch_{ep:03d}.pt"
                if p.exists():
                    targets.append((f"ep{ep:02d}", [p]))
            for a, b in swa_ranges:
                ps = [run_dir / "checkpoints" / f"epoch_{ep:03d}.pt" for ep in range(a, b + 1)]
                if all(p.exists() for p in ps):
                    targets.append((f"swa_{a:02d}_{b:02d}", ps))

            entries = []
            for label, paths in targets:
                t0 = perf_counter()
                sd = torch.load(paths[0], map_location="cpu", weights_only=False)["model_state_dict"] if len(paths) == 1 else avg_state_dicts(paths)
                model.load_state_dict(sd)
                model.eval()
                model.reset_state()
                with torch.no_grad():
                    runner._replay_commit_only(model, history, ("train",), batch_size=1024)
                    val_raw = runner._run_split_inference(model, history, "val", batch_size=1024, allow_test=False)
                torch.cuda.synchronize(device)
                v_lt = val_raw["loss_type"].astype(np.float64)
                diff = float(np.max(np.abs(v_lt - ref_val))) if label == f"ep{best_ep:02d}" else None

                det = CoAnomalyDetector(**det_kwargs)
                det.train_template_counts_ = ds["train_template_counts"]
                det.train_events_count_ = ds["train_events_count"]
                det.train_fitted_ = True
                vsum = det.fit_val(
                    ds["val_src"], ds["val_dst"], ds["val_t"], v_lt,
                    ds["node_types"], ds["val_tpls"],
                    split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
                )
                vg, _ = det.compute_node_gamma_and_train_counts(ds["val_uniq"], ds["node_types"], ds["val_tpls"])
                vgs, vgd = det._map_per_node_to_endpoints(ds["val_src"], ds["val_dst"], ds["val_uniq"], vg)
                na = np.sort(
                    aggregate_attributed_node_scores(ds["val_src"], ds["val_dst"], v_lt, vgs, vgd, topk=5, decay_positive_only=True)["node_max"]
                )[::-1]
                rec = {
                    "label": label,
                    "is_best_epoch": (label == f"ep{best_ep:02d}"),
                    "elapsed_sec": round(perf_counter() - t0, 2),
                    "max_diff_vs_saved_val": diff,
                    "val_lt_mean": float(np.mean(v_lt)),
                    "tau_ev": float(vsum["tau_ev"]),
                    "val_max": float(na[0]),
                    "val_top2": float(na[1]),
                    "val_top3": float(na[2]),
                    "val_top5": float(na[4]),
                    "val_q99_9": float(np.quantile(na, 0.999)),
                    "val_q99_99": float(np.quantile(na, 0.9999)),
                    "val_max_over_top2": float(na[0] / na[1]),
                }
                entries.append(rec)
                print(
                    f"[VAL1024 {dataset} S{seed} {label:<10s}] ({rec['elapsed_sec']:5.1f}s) "
                    f"val_lt={rec['val_lt_mean']:.5f} val_max={rec['val_max']:.2f} top2={rec['val_top2']:.2f} "
                    f"top3={rec['val_top3']:.2f} max/top2={rec['val_max_over_top2']:.2f}"
                    + (f" diff={diff:.2e}" if diff is not None else ""),
                    flush=True,
                )
                results[dataset][str(seed)] = {"best_epoch": best_ep, "entries": entries}
                out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            del history, model
            torch.cuda.empty_cache()
            gc.collect()
        del ds
        gc.collect()

    print(f"[DONE] Saved exact VAL(bs=1024) checkpoint tails to {out_path}", flush=True)


if __name__ == "__main__":
    main()

