#!/usr/bin/env python3
"""Non-invasive Stage 8B launcher for PIDSMaker 6.0.0 baselines (THREATRACE, NODLINK, MAGIC, FLASH, KAIROS, VELOX).

Runs under /mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/envs/pidsmaker6/bin/python.
Applies in-memory monkey patches ONLY (zero edits to upstream PIDSMaker-6.0.0 source tree):
  1. Overrides DATASET_DEFAULT_CONFIG[dataset] train/val/test/unused dates strictly from benchmark_manifest.json.
  2. Includes val_dates + test_dates in construction task hash so split overrides never collide.
  3. Uncomments CLEARSCOPE_E5 lockwatch GT path for clean internal logging (does not affect Scheme B1 training/export).
  4. Patches MAGIC's fit_magic_detector / MagicKNNDetector.fit to deduplicate train embeddings on CPU before moving
     the compact unique reference tensor to GPU, preventing 24GB VRAM OOM on CADETS_E5 with zero mathematical drift.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

PM6_SRC = Path(__import__("os").environ.get("PM6_SRC","experiments/p1/pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0"))
if str(PM6_SRC) not in sys.path:
    sys.path.insert(0, str(PM6_SRC))


def _all_dates_inclusive(start_s: str, end_s: str) -> list[str]:
    d0 = date.fromisoformat(start_s)
    d1 = date.fromisoformat(end_s)
    return [str(d0 + timedelta(days=i)) for i in range((d1 - d0).days + 1)]


def apply_runtime_patches(manifest_path: Path, dataset: str) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_mf = manifest["datasets"][dataset]
    splits = ds_mf["splits"]

    # 1. Override DATASET_DEFAULT_CONFIG splits strictly from benchmark_manifest.json
    import pidsmaker.config.config as pm_cfg

    if dataset not in pm_cfg.DATASET_DEFAULT_CONFIG:
        raise KeyError(f"Unknown dataset in PIDSMaker: {dataset}")
    dc = pm_cfg.DATASET_DEFAULT_CONFIG[dataset]
    tr_d = list(splits["train_dates"])
    va_d = list(splits["val_dates"])
    te_d = list(splits["test_dates"])
    used_set = set(tr_d) | set(va_d) | set(te_d)
    all_d = _all_dates_inclusive(dc["start_date"], dc["end_date"])
    unused_d = [d for d in all_d if d not in used_set]

    dc["train_dates"] = tr_d
    dc["val_dates"] = va_d
    dc["test_dates"] = te_d
    dc["unused_dates"] = unused_d

    if dataset == "CLEARSCOPE_E5":
        lw = "E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv"
        if lw not in dc["ground_truth_relative_path"]:
            dc["ground_truth_relative_path"] = list(dc["ground_truth_relative_path"]) + [lw]

    # 2. Ensure construction hash encodes train_dates + val_dates + test_dates
    import pidsmaker.config.pipeline as pm_pipe

    _orig_get_hashed = pm_pipe.get_hashed_construction_cfg

    def _patched_get_hashed(cfg):
        h = _orig_get_hashed(cfg)
        h["_stage8_splits_sig"] = {
            "train": list(cfg.dataset.train_dates),
            "val": list(cfg.dataset.val_dates),
            "test": list(cfg.dataset.test_dates),
        }
        return h

    pm_pipe.get_hashed_construction_cfg = _patched_get_hashed

    # 3. CPU-dedup patch for MAGIC k-NN (100% mathematically identical, zero OOM on CADETS_E5)
    import time
    import torch
    import pidsmaker.detection.magic_knn as pm_magic

    def _cpu_safe_fit(self, x_train: torch.Tensor, target_device=None):
        x_cpu = x_train.detach().float().cpu()
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        if self.max_reference_size and x_cpu.shape[0] > self.max_reference_size:
            idx = torch.randperm(x_cpu.shape[0], generator=gen)[: self.max_reference_size]
            x_cpu = x_cpu[idx]

        mean_cpu = x_cpu.mean(dim=0)
        std_cpu = x_cpu.std(dim=0, unbiased=False).clamp_min(1e-6)
        x_cpu = (x_cpu - mean_cpu) / std_cpu
        self.num_reference_nodes = int(x_cpu.shape[0])

        ref_cpu, inverse_cpu, counts_cpu = torch.unique(
            x_cpu, dim=0, return_inverse=True, return_counts=True
        )
        del x_cpu

        dev = target_device if target_device is not None else x_train.device
        # Keep reference on GPU if it fits comfortably (< 2 GiB); otherwise keep on CPU for safe scoring
        ref_bytes = ref_cpu.numel() * 4
        if dev.type == "cuda" and ref_bytes > 2 * (1024**3):
            dev = torch.device("cpu")
            pm_magic.log(f"[Stage8B MAGIC] Large unique reference ({ref_bytes / 1e9:.2f} GB) -> running k-NN on CPU")

        self.mean = mean_cpu.to(dev)
        self.std = std_cpu.to(dev)
        self.reference = ref_cpu.to(dev)
        self.counts = counts_cpu.to(dev)
        # Bound distance matrix workspace to <= 256 MiB float32
        self.chunk_elems = min(int(self.chunk_elems), 2**26)

        n = self.num_reference_nodes
        sample = torch.randperm(n, generator=gen)[: min(pm_magic.MEAN_DISTANCE_SAMPLE, n)]
        q_sample = self.reference[inverse_cpu[sample].to(dev)]
        del inverse_cpu
        dists = self._knn_mean_distance(q_sample)
        mean_distance = float(dists.mean().item())
        self.mean_distance = mean_distance if mean_distance > 0 else 1e-9
        return self

    @torch.no_grad()
    def _cpu_safe_fit_magic_detector(cfg, model, train_data, device):
        from pidsmaker.detection.training_methods.training_loop import to_device_without_attacks

        model.eval()
        s = time.time()
        embs = []
        for dataset_it in train_data:
            for g in dataset_it:
                g = to_device_without_attacks(g, cfg, device)
                h, *_ = model.embed(g, inference=True)
                embs.append(pm_magic.magic_detection_embedding(model, h, cfg).detach().float().cpu())
                del g, h
        x_train_cpu = torch.cat(embs, dim=0)
        del embs
        if device.type == "cuda":
            torch.cuda.empty_cache()
        node_eval = cfg.evaluation.node_evaluation
        detector = pm_magic.MagicKNNDetector(
            k=node_eval.magic_knn_k or 10,
            max_reference_size=node_eval.magic_max_reference_size or None,
            chunk_elems=2**26,
            seed=cfg.training.seed or 0,
        )
        detector.fit(x_train_cpu, target_device=device)
        pm_magic.log(
            f"[Stage8B CPU-dedup MAGIC] fitted on {detector.num_reference_nodes:,} of {x_train_cpu.shape[0]:,} "
            f"benign training node embeddings ({detector.reference.shape[0]:,} distinct, "
            f"device={detector.reference.device}, k={detector.k}, mean_dist={detector.mean_distance:.4f}) "
            f"in {time.time() - s:.1f}s"
        )
        del x_train_cpu
        return detector

    pm_magic.MagicKNNDetector.fit = _cpu_safe_fit
    pm_magic.fit_magic_detector = _cpu_safe_fit_magic_detector

    return {
        "dataset": dataset,
        "train_dates": tr_d,
        "val_dates": va_d,
        "test_dates": te_d,
        "unused_dates": unused_d,
        "manifest_path": str(manifest_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split-record-json", default="")
    args, pm_argv = ap.parse_known_args()

    # Strip leading "--" separator if present
    if pm_argv and pm_argv[0] == "--":
        pm_argv = pm_argv[1:]

    applied = apply_runtime_patches(Path(args.manifest), args.dataset)
    print(f"[Stage8B PM6 Launcher] Applied manifest splits: {json.dumps(applied)}", flush=True)
    if args.split_record_json:
        p = Path(args.split_record_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(applied, indent=2) + "\n", encoding="utf-8")

    # Import and invoke pidsmaker.main.cli AFTER patching!
    import pidsmaker.main as pm_main

    import pidsmaker.config.pipeline as pipeline
    original = pipeline.overwrite_cfg_with_args
    def final_override(cfg, args):
        result = original(cfg,args)
        for k in ("train_dates","val_dates","test_dates","unused_dates"):
            setattr(cfg.dataset,k,applied[k])
        if args_dataset=="CLEARSCOPE_E5":
            cfg.dataset.ground_truth_relative_path=list(dict.fromkeys(list(cfg.dataset.ground_truth_relative_path)+["E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv"]))
        return result
    args_dataset=args.dataset
    pipeline.overwrite_cfg_with_args=final_override
    pm_main.cli(pm_argv)


def legacy_entry():
    # Only the original, already-loaded GPU 1 scheduler lacks cell locks.
    import fcntl
    root = Path(__file__).resolve().parent
    locks = root / "locks"
    cid = Path(sys.argv[sys.argv.index("--split-record-json") + 1]).parent.name
    jobs = json.loads((root / "dispatch.json").read_text())
    pos = next(i for i, x in enumerate(jobs) if x["cell_id"] == cid)
    with (locks / f"cell_{cid}.lock").open("a+") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        own.seek(0)
        own.truncate()
        own.write(f"gpu1 {os.getpid()} {cid}")
        own.flush()
        try:
            main()
        finally:
            # Before the old parent can call valid() and clean the next
            # work_art, let any in-flight steal finish its verification.
            for x in jobs[pos + 1:]:
                if x["gpu"] != 1 or x["source"] == "reused_b1_identical":
                    continue
                name = x["cell_id"]
                status = root / "cells" / name / "STATUS.json"
                def finished():
                    try:
                        a = json.loads(status.read_text())
                        return a.get("status") == "DONE" and bool(a.get("hashes"))
                    except (FileNotFoundError, ValueError):
                        return False
                if finished():
                    continue
                with (locks / f"cell_{name}.lock").open("a+") as following:
                    fcntl.flock(following, fcntl.LOCK_SH)
                    if not finished():
                        break


if __name__ == "__main__":
    if os.getppid() == 848177 and Path("/proc/848177/stat").read_text().split()[21] == "127035525":
        legacy_entry()
    else:
        main()
