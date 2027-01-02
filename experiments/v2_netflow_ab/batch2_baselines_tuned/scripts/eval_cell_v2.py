#!/usr/bin/env python3
"""Zero-leakage local entity-level evaluator for Batch 2 V2 Tuned baselines.

Strictly mirrors `${MSTC_ROOT}/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/evaluate.py`
and `stage9b_eval_and_adp.py`:
  - Applies exact post-export VAL threshold rule for `FLASH` (`anomaly_score > max(val_anomaly_score)`).
  - Evaluates on frozen local canonical `eval_universe` (CLEARSCOPE_E3: 111,394 / 41 GT / 1 scen;
    CLEARSCOPE_E5: 150,725 / 51 GT / 3 scens) via SHA256-verified `nodes_meta.tsv.gz` & `gt_neutral.json`.
  - Computes exact `TP, FP, FN, TN, Precision, Recall, F1, MCC, n_scenarios_detected,
    adp_pidsmaker, adp_tie_safe, ap_full, oracle_mcc, tp20, tp50, tp100, tie20, tie50, tie100`.
  - Runs strict post-run verification (`run_config.yml`, `phase_telemetry.json`, `node_preds.npz` zip & finite checks).
"""
from __future__ import annotations

import os, sys
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import yaml

STAGE9_SCRIPTS = Path(__file__).resolve().parents[4] / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"
MANIFEST_PATH = Path(__file__).resolve().parents[4] / "experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json"
P3_V2_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1")

sys.path.insert(0, str(STAGE9_SCRIPTS))
import stage9b_eval_and_adp as ev9  # noqa: E402

ev9.STAGE7_DIR = MANIFEST_PATH.parent
ev9.P3_ROOT = P3_V2_ROOT

_LAST_DETAIL: dict = {}
_ORIG_RANK = ev9.rank_report


def _capture_rank(*args, **kwargs):
    global _LAST_DETAIL
    _LAST_DETAIL = _ORIG_RANK(*args, **kwargs)
    return _LAST_DETAIL


ev9.rank_report = _capture_rank


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _flat_dict(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict):
            out.update(_flat_dict(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def post_export_threshold_if_needed(method: str, export_npz: Path) -> None:
    """Exact mirror of V1 `evaluate.py:post_export` for FLASH (max benign VAL node score)."""
    if method != "FLASH":
        return
    with np.load(export_npz) as a:
        if "pred_pm6_original" in a:
            # Already post-exported (idempotent on re-eval)
            return
        b = {k: a[k] for k in a.files}
    threshold = float(np.max(b["val_anomaly_score"]))
    assert math.isfinite(threshold), f"Non-finite FLASH val_anomaly_score max: {threshold}"
    b["pred_pm6_original"] = b["pred_binary"]
    b["threshold_pm6_original"] = b["threshold_native"]
    b["pred_binary"] = (b["anomaly_score"] > threshold).astype("int8")
    b["threshold_native"] = np.array([threshold])
    b["threshold_method"] = np.array(["max_benign_val_node_score"])
    tmp = export_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **b)
    os.replace(tmp, export_npz)


def evaluate_and_verify_cell(
    *,
    cell_dir: Path,
    method: str,
    dataset: str,
    seed: int,
    overrides: dict,
    threshold_policy: str,
) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_mf = manifest["datasets"][dataset]
    export_npz = cell_dir / "node_preds.npz"
    assert export_npz.exists(), f"Missing {export_npz}"

    # 1. Apply exact post-export rule (FLASH)
    post_export_threshold_if_needed(method, export_npz)

    # 2. Evaluate on exact canonical frozen local GT & eval_universe
    proto_note = f"batch2_v2_tuned strict manifest; {threshold_policy}"
    ev = ev9.evaluate_export_npz(
        dataset=dataset,
        baseline=method,
        seed=seed,
        export_npz=export_npz,
        protocol_note=proto_note,
        manifest=manifest,
    )
    for k in (20, 50, 100):
        ev[f"tp{k}"] = float(_LAST_DETAIL[f"tp{k}"])
        ev[f"tie{k}"] = int(_LAST_DETAIL[f"tie{k}"])
    _atomic_write_json(cell_dir / "unified_eval.json", ev)

    # 3. Strict integrity & config verification (mirrors V1 `protocol.py:verify`)
    tel = json.loads((cell_dir / "phase_telemetry.json").read_text(encoding="utf-8"))
    tr = tel["training"]
    n_ep = len(tr.get("train_epoch_times_s", []))
    assert n_ep == int(overrides["training.num_epochs"]) == 12, f"Epoch mismatch: {n_ep}"
    losses = {int(k): v for k, v in tr.get("val_loss_history", {}).items() if v is not None and math.isfinite(v)}
    ep = min(losses, key=lambda i: (losses[i], i)) if losses else (n_ep - 1)
    assert ep == int(ev["selected_epoch"]) == int(tr["selected_epoch"]) == int(tel["export"]["selected_epoch"]), (
        f"Selected epoch mismatch: ep={ep} ev={ev['selected_epoch']} tr={tr['selected_epoch']}"
    )
    assert int(ev["eval_universe"]) == int(ds_mf["eval_universe"]) == (ev["TP"] + ev["FP"] + ev["TN"] + ev["FN"])
    assert int(ev["n_gt_active"]) == int(ds_mf["n_gt_active"]) == (ev["TP"] + ev["FN"])
    for k in ("MCC", "ap_full", "adp_pidsmaker", "adp_tie_safe"):
        assert math.isfinite(float(ev[k])), f"Non-finite {k}: {ev[k]}"

    # Zip & array integrity
    with zipfile.ZipFile(export_npz) as zh:
        assert zh.testzip() is None, f"Corrupt zip: {export_npz}"
    with np.load(export_npz, allow_pickle=False) as arr:
        assert (
            arr["method"].item().upper(),
            arr["dataset"].item(),
            int(arr["seed"].item()),
            int(arr["selected_epoch"].item()),
        ) == (method, dataset, seed, ep)
        assert len(arr["node_uuid"]) == len(arr["pred_binary"]) == len(arr["anomaly_score"]) == int(ev["exported_test_nodes"]) > 0
        assert np.isfinite(arr["anomaly_score"]).all()
        if method == "FLASH":
            assert np.array_equal(arr["pred_binary"].astype(bool), arr["anomaly_score"] > arr["val_anomaly_score"].max())

    # Verify run_config.yml matches V2 datasets_dir + exact splits + exact overrides!
    cfg_p = cell_dir / "run_config.yml"
    assert cfg_p.exists(), f"Missing {cfg_p}"
    cfg_flat = _flat_dict(yaml.safe_load(cfg_p.read_text(encoding="utf-8")))
    for k in ("train_dates", "val_dates", "test_dates"):
        v = ds_mf["splits"][k]
        assert cfg_flat.get(f"dataset.{k}") == v, f"Split mismatch {k}: {cfg_flat.get(f'dataset.{k}')} vs {v}"
    for k, v in overrides.items():
        assert cfg_flat.get(k) == v, f"Override mismatch {k}: {cfg_flat.get(k)} vs {v}"
    ds_dir_cfg = str(cfg_flat.get("database.datasets_dir", ""))
    assert "datasets_v2" in ds_dir_cfg, f"ISOLATION FAIL in run_config.yml: database.datasets_dir={ds_dir_cfg}"

    req_files = [
        "run_config.yml",
        "phase_telemetry.json",
        "node_preds.npz",
        "unified_eval.json",
        "resources.json",
        "applied_splits.json",
        "config_and_threshold.json",
    ]
    hashes = {fn: _sha256_file(cell_dir / fn) for fn in req_files if (cell_dir / fn).exists()}
    return {
        "ev": ev,
        "selected_epoch": ep,
        "total_epochs": n_ep,
        "selection_mode": "min_val_loss" if losses else "last_epoch",
        "hashes": hashes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-dir", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--overrides-json", required=True)
    ap.add_argument("--threshold-policy", required=True)
    ap.add_argument("--verify-out", type=Path, required=True)
    args = ap.parse_args()

    out = evaluate_and_verify_cell(
        cell_dir=args.cell_dir,
        method=args.baseline.upper(),
        dataset=args.dataset.upper(),
        seed=int(args.seed),
        overrides=json.loads(args.overrides_json),
        threshold_policy=args.threshold_policy,
    )
    _atomic_write_json(args.verify_out, out)
    ev = out["ev"]
    print(
        f"[EVAL-V2 PASS] {args.baseline}_{args.dataset}_S{args.seed} | "
        f"TP={ev['TP']} FP={ev['FP']} MCC={ev['MCC']:.6f} ADP={ev['adp_pidsmaker']:.6f} "
        f"Hits={ev['n_scenarios_detected']}/{ev['n_scenarios_total']} ep={out['selected_epoch']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
