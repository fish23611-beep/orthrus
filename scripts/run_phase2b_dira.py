#!/usr/bin/env python3
"""Phase 2B Direction A Unified Pipeline:
Residual-LN Encoder + Biased Linear EdgeTypeDecoder + Static-KL (0.10) + Mild Head L2 (1e-3) + Monotonic C1f-max.

Strict zero-leakage, subprocess-isolation & reproducibility contract:
  - Stage 1 (`train`):
      * Strictly ZERO TEST split access (`assert not history.test_opened`).
      * Deterministic TRAIN-only SemanticPrototypeClusterer (random_state=0, n_init=10).
      * Residual-LN encoder (`history_drop_prob=0.20`, `node_dropout=0.10`, mutually exclusive per endpoint).
      * Standard biased linear EdgeTypeDecoder `nn.Linear(128, C, bias=True)` (no Cosine norm, no s=16).
      * AdamW + CosineAnnealingLR + grad clip 5.0 with refined parameter-group weight_decay:
          - final_linear.weight: 1e-3
          - final_linear.bias & all nn.LayerNorm weight/bias: 0.0
          - all remaining trainable parameters: 1e-5
      * Unsmoothed EdgeType CE (`type_label_smoothing=0.0`) + conditional semantic head (`lambda_sem=0.25`,
        unused at inference) + asymmetric Static-KL (`lambda_cons=0.10`, training only, teacher in no_grad & eval).
      * Online EMA (`decay=0.995`) evaluated on VAL at `val_batch_size == 2048`.
      * Model selection: pure `argmin val_loss_type_ema` over `ep in [2..8]`.
      * Logs full per-epoch monitoring telemetry (asym_mask ratio, losses, ||W_r||_2 & bias, per-sample ReLU nnz,
        whole-epoch dead neuron ratio, logit_span, predictive entropy).
  - Stage 2 (`evaluate`):
      * MUST run in a fresh Python interpreter subprocess AFTER training process has exited and released GPU.
      * Explicitly disables deterministic algorithms (`torch.use_deterministic_algorithms(False)`) to match
        baseline evaluation protocol (~1.14 GiB <= 1.5 GiB target).
      * Verifies ALL Stage-1 SHA-256 hashes before touching TEST.
      * Runs TEST inference at `test_batch_size == val_batch_size == 2048`.
      * Runs dual-gate replay on the EXACT same frozen scores: primary `C1f-max` (`val_comp_max_or_win1h_top2`)
        and baseline `C1f` (`val_comp_or_win1h_top2`), including `VAL 50/50 FP` for both.
      * Freezes all scores, predictions, subgraphs & SHA-256 BEFORE opening GT; scores read-only GT strictly post-freeze.
  - Orchestrator (`run_all`):
      * Spawns Stage 1 (`train`) as subprocess #1 and waits for full process exit (complete GPU context release).
      * Spawns Stage 2 (`evaluate`) as a brand-new Python interpreter subprocess #2.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import defaultdict
import gc
import hashlib
import importlib.util
import json
import math
import pickle
import random
import subprocess
import time
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as orthrus_config

# Resolve read-only ground truth directory (never opened during Stage 1 or prediction freezing)
DEFAULT_GT_ROOT = "./Ground_Truth/darpa/"
if Path(DEFAULT_GT_ROOT).is_dir():
    orthrus_config.ROOT_GROUND_TRUTH_DIR = DEFAULT_GT_ROOT

# Load helper utilities from run_mstc_phase2_semantic.py
_runner_spec = importlib.util.spec_from_file_location(
    "mstc_phase2_runner_base",
    ROOT / "scripts" / "run_mstc_phase2_semantic.py",
)
assert _runner_spec is not None and _runner_spec.loader is not None
_base = importlib.util.module_from_spec(_runner_spec)
_runner_spec.loader.exec_module(_base)

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.phase2_semantic import (
    Phase2FastHistory,
    SemanticPrototypeClusterer,
    compute_smoothed_triplet_weights,
)
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

DEFAULT_OVERLAY = ROOT / "config/experiments/mstc_phase2b_dira_resln_linear_statickl_v1.yml"
DEFAULT_OUTPUT_ROOT = Path("experiments/stage9g/phase2b_dira_resln_linear_statickl_v1").resolve()
DEFAULT_FEATURES_CACHE_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_1_v1/features_cache").resolve()

META_DIRS = {
    "THEIA_E3": Path(
        "experiments/stage9g/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
    "THEIA_E5": Path(
        "experiments/stage9g/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _git_rev_parse(ref: str = "HEAD") -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", ref],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _software_versions() -> dict[str, Any]:
    pyg_ver = None
    try:
        import torch_geometric

        pyg_ver = str(torch_geometric.__version__)
    except Exception:
        pass
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "torch_geometric": pyg_ver,
        "numpy": str(np.__version__),
    }


def _configure_train_determinism(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _configure_eval_nondeterministic() -> None:
    """Match original baseline evaluation protocol (deterministic_algorithms=False, <=1.5 GiB VRAM)."""
    torch.use_deterministic_algorithms(False)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Failed to disable torch deterministic algorithms for isolated evaluation")


def _reset_cuda_peak_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)


def _device_memory_stats(device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if device.type == "cuda":
        alloc_b = int(torch.cuda.max_memory_allocated(device))
        res_b = int(torch.cuda.max_memory_reserved(device))
        out["peak_cuda_allocated_mib"] = round(alloc_b / (1024.0 * 1024.0), 2)
        out["peak_cuda_allocated_gib"] = round(alloc_b / (1024.0 ** 3), 4)
        out["peak_cuda_reserved_mib"] = round(res_b / (1024.0 * 1024.0), 2)
        out["peak_cuda_reserved_gib"] = round(res_b / (1024.0 ** 3), 4)
        out["cuda_device"] = torch.cuda.get_device_name(device)
    else:
        out["peak_cuda_allocated_mib"] = None
        out["peak_cuda_allocated_gib"] = None
        out["peak_cuda_reserved_mib"] = None
        out["peak_cuda_reserved_gib"] = None
        out["cuda_device"] = "cpu"
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["peak_rss_mib"] = round(rss_kb / 1024.0, 2)
    except Exception:
        out["peak_rss_mib"] = None
    return out


def _assert_safe_output_dir(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    forbidden = (
        Path("experiments/stage9g/artifacts").resolve(),
        Path("experiments/stage9g/main_comparison").resolve(),
        Path("experiments/stage9g/probe_stability_v1").resolve(),
        Path("experiments/stage9g/paper_plan_a_alpha100").resolve(),
        Path("experiments/stage9g/paper_plan_a_alpha100_final").resolve(),
        Path("experiments/stage9g/paper_plan_a_submission_audit_20261206").resolve(),
        Path("experiments/stage9g/paper_single_seed0_alpha105").resolve(),
        Path("experiments/stage9g/phase2b_resln_cosine_v1").resolve(),
        Path("experiments/stage9g/pidsmaker_5baselines_repro").resolve(),
        Path("experiments/stage9g/pidsmaker_5_datasets").resolve(),
    )
    for froot in forbidden:
        if resolved == froot or resolved.is_relative_to(froot):
            raise ValueError(f"Refusing to write inside frozen historical artifact root: {resolved}")
    return resolved


def build_dira_optimizer_and_audit(
    model: nn.Module,
    *,
    lr: float,
    classifier_weight_decay: float = 1e-3,
    default_weight_decay: float = 1e-5,
) -> tuple[torch.optim.AdamW, dict[str, Any]]:
    """Build AdamW with Direction A refined weight_decay parameter groups and run exhaustive audit.

    Groups:
      1. final_linear.weight                        -> weight_decay = 1e-3 (classifier_weight_decay)
      2. final_linear.bias & all nn.LayerNorm w/b   -> weight_decay = 0.0
      3. all remaining requires_grad=True params    -> weight_decay = 1e-5 (default_weight_decay)
    """
    final_linear = model.edge_decoder.final_linear_layer()
    if final_linear.bias is None:
        raise RuntimeError("Direction A requires biased final_linear (bias=True)")
    final_w_id = id(final_linear.weight)
    final_b_id = id(final_linear.bias)

    ln_param_ids: set[int] = set()
    for _, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    ln_param_ids.add(id(p))

    final_w_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    rest_params: list[nn.Parameter] = []

    seen_ids: set[int] = set()
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if pid == final_w_id:
            final_w_params.append(p)
        elif pid == final_b_id or pid in ln_param_ids:
            no_decay_params.append(p)
        else:
            rest_params.append(p)

    param_groups = [
        {
            "name": "final_linear_weight",
            "params": final_w_params,
            "weight_decay": float(classifier_weight_decay),
        },
        {
            "name": "no_decay_head_bias_and_ln",
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
        {
            "name": "rest",
            "params": rest_params,
            "weight_decay": float(default_weight_decay),
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=float(lr))
    audit = audit_optimizer_param_groups(
        model,
        optimizer,
        expected_classifier_wd=float(classifier_weight_decay),
        expected_default_wd=float(default_weight_decay),
    )
    return optimizer, audit


def audit_optimizer_param_groups(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    expected_classifier_wd: float = 1e-3,
    expected_default_wd: float = 1e-5,
) -> dict[str, Any]:
    """Strictly verify every requires_grad=True parameter appears in exactly one group with expected WD."""
    final_linear = model.edge_decoder.final_linear_layer()
    final_w_id = id(final_linear.weight)
    final_b_id = id(final_linear.bias)

    ln_param_ids: set[int] = set()
    for _, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    ln_param_ids.add(id(p))

    trainable_by_id: dict[int, tuple[str, int]] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable_by_id[id(p)] = (name, int(p.numel()))

    opt_seen: set[int] = set()
    groups_report: list[dict[str, Any]] = []
    for idx, g in enumerate(optimizer.param_groups):
        gname = str(g.get("name", f"group_{idx}"))
        wd = float(g["weight_decay"])
        g_names: list[str] = []
        g_numel = 0
        for p in g["params"]:
            pid = id(p)
            if not p.requires_grad:
                raise AssertionError(f"Non-trainable parameter found in optimizer group {gname}")
            if pid in opt_seen:
                raise AssertionError(f"Duplicate parameter in optimizer groups: {trainable_by_id.get(pid)}")
            if pid not in trainable_by_id:
                raise AssertionError(f"Unknown parameter in optimizer group {gname}")
            opt_seen.add(pid)
            pname, pnum = trainable_by_id[pid]
            g_names.append(pname)
            g_numel += pnum

            # Verify exact weight_decay assignment rule
            if pid == final_w_id:
                if not math.isclose(wd, expected_classifier_wd, rel_tol=0.0, abs_tol=1e-12):
                    raise AssertionError(
                        f"final_linear.weight ({pname}) has wd={wd}, expected {expected_classifier_wd}"
                    )
            elif pid == final_b_id or pid in ln_param_ids:
                if wd != 0.0:
                    raise AssertionError(f"head bias / LayerNorm param ({pname}) has wd={wd}, expected 0.0")
            else:
                if not math.isclose(wd, expected_default_wd, rel_tol=0.0, abs_tol=1e-12):
                    raise AssertionError(f"rest param ({pname}) has wd={wd}, expected {expected_default_wd}")

        groups_report.append(
            {
                "name": gname,
                "weight_decay": wd,
                "lr": float(g["lr"]),
                "num_tensors": len(g_names),
                "num_elements": g_numel,
                "param_names": g_names,
            }
        )

    missing = set(trainable_by_id.keys()) - opt_seen
    extra = opt_seen - set(trainable_by_id.keys())
    if missing or extra:
        missing_names = [trainable_by_id[pid][0] for pid in missing]
        raise AssertionError(
            f"Optimizer param group mismatch! missing={missing_names}, extra_count={len(extra)}"
        )

    total_tensors = len(trainable_by_id)
    total_elements = sum(num for _, num in trainable_by_id.values())
    return {
        "passed": True,
        "total_trainable_tensors": total_tensors,
        "total_trainable_elements": total_elements,
        "assigned_tensors": len(opt_seen),
        "assigned_elements": sum(gr["num_elements"] for gr in groups_report),
        "duplicate_count": 0,
        "missing_count": 0,
        "groups": groups_report,
    }


def _classifier_weight_bias_stats(state_or_model: Any, final_linear_prefix: str = "edge_decoder.lin_seq.3") -> dict[str, Any]:
    """Compute per-relation ||W_r||_2 and bias vector from either a live model or a state_dict."""
    if isinstance(state_or_model, nn.Module):
        fl = state_or_model.edge_decoder.final_linear_layer()
        w = fl.weight.detach().float().cpu()
        b = fl.bias.detach().float().cpu()
    else:
        w = state_or_model[f"{final_linear_prefix}.weight"].detach().float().cpu()
        b = state_or_model[f"{final_linear_prefix}.bias"].detach().float().cpu()
    norms = w.norm(p=2, dim=-1).tolist()
    biases = b.tolist()
    min_n = min(norms)
    max_n = max(norms)
    return {
        "row_norms": [round(float(x), 6) for x in norms],
        "row_norm_min": round(float(min_n), 6),
        "row_norm_max": round(float(max_n), 6),
        "row_norm_mean": round(float(sum(norms) / max(len(norms), 1)), 6),
        "row_norm_max_over_min": round(float(max_n / max(min_n, 1e-12)), 6),
        "biases": [round(float(x), 6) for x in biases],
        "bias_min": round(float(min(biases)), 6),
        "bias_max": round(float(max(biases)), 6),
    }


def _clone_ema_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


@torch.no_grad()
def _update_ema_params(
    model: nn.Module,
    ema_params: dict[str, torch.Tensor],
    decay: float,
) -> None:
    one_minus = 1.0 - float(decay)
    for name, p in model.named_parameters():
        ema_params[name].mul_(float(decay)).add_(p.detach(), alpha=one_minus)


def _build_ema_state_dict(
    model: nn.Module,
    ema_params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for name, p in ema_params.items():
        sd[name] = p.detach().cpu().clone()
    return sd


def _verify_dira_contract(model: nn.Module, history: Phase2FastHistory) -> dict[str, Any]:
    """Assert Direction A contracts: Residual-LN, biased linear head, exact unsmoothed eval NLL, Static-KL off in eval."""
    fl = model.edge_decoder.final_linear_layer()
    if fl.bias is None:
        raise AssertionError("EdgeTypeDecoder final layer must have bias=True")
    if not getattr(model.encoder, "residual_ln_align", False):
        raise AssertionError("Direction A requires encoder.residual_ln_align == True")
    if float(getattr(model, "type_label_smoothing", -1.0)) != 0.0:
        raise AssertionError("Direction A requires type_label_smoothing == 0.0")

    model.eval()
    model.reset_state()
    batch = next(history.batches("val", batch_size=min(256, history.split_size("val")), allow_test=False))
    with torch.no_grad():
        out = model(batch, history, inference=True, update_history=False)
        device = next(model.edge_decoder.parameters()).device
        src_d = batch.src.to(device)
        dst_d = batch.dst.to(device)
        edge_index = torch.stack((src_d, dst_d), dim=0)
        h_src, h_dst = model.encoder(
            edge_index=edge_index,
            t=batch.t,
            msg=None,
            x=(batch.node_features[src_d], batch.node_features[dst_d]),
            full_data=history,
            inference=True,
            global_event_index=batch.global_event_index,
            update_history=False,
        )
        logits = model.edge_decoder.logits(h_src, h_dst)
        exact_nll = F.cross_entropy(logits, batch.edge_type_index.to(device), reduction="none", label_smoothing=0.0)
        max_diff = float(torch.max(torch.abs(out["loss_type"] - exact_nll)).item())
        eval_loss_cons = float(out["loss_cons"].item())
    model.reset_state()
    if max_diff > 1e-5:
        raise AssertionError(f"Eval loss_type != exact unsmoothed NLL: max_diff={max_diff}")
    if eval_loss_cons != 0.0:
        raise AssertionError(f"Static-KL must be 0.0 during eval/inference, got {eval_loss_cons}")
    return {
        "max_nll_diff": max_diff,
        "eval_loss_cons": eval_loss_cons,
        "final_linear_shape": list(fl.weight.shape),
        "final_linear_has_bias": True,
        "decoder_has_dropout_or_bn": bool(model.edge_decoder.has_dropout_or_batchnorm()),
        "static_kl_weight": float(model.static_kl_weight),
    }


def _run_split_inference_with_telemetry(
    model: nn.Module,
    history: Phase2FastHistory,
    split: str,
    batch_size: int,
    *,
    allow_test: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run causal split inference and collect penultimate ReLU & logit/entropy diagnostics."""
    n = history.split_size(split, allow_test=allow_test)
    buf = {
        "event_index": np.empty(n, dtype=np.int64),
        "srcnode": np.empty(n, dtype=np.int64),
        "dstnode": np.empty(n, dtype=np.int64),
        "src_type": np.empty(n, dtype=np.int16),
        "dst_type": np.empty(n, dtype=np.int16),
        "edge_type_index": np.empty(n, dtype=np.int16),
        "score_phase2": np.empty(n, dtype=np.float32),
        "loss_type": np.empty(n, dtype=np.float32),
        "loss_semantic": np.empty(n, dtype=np.float32),
        "loss_fwd": np.empty(n, dtype=np.float32),
        "loss_bwd": np.empty(n, dtype=np.float32),
        "fwd_rank": np.empty(n, dtype=np.int32),
        "bwd_rank": np.empty(n, dtype=np.int32),
    }

    device = next(model.edge_decoder.parameters()).device
    hidden_dim = int(model.edge_decoder.final_linear_layer().in_features)
    relu_nnz_sum = torch.zeros((), dtype=torch.float64, device=device)
    z_norm_sum = torch.zeros((), dtype=torch.float64, device=device)
    neuron_active_counts = torch.zeros(hidden_dim, dtype=torch.int64, device=device)
    logit_span_sample_sum = torch.zeros((), dtype=torch.float64, device=device)
    logit_span_batch_sum = torch.zeros((), dtype=torch.float64, device=device)
    logit_min_g = float("inf")
    logit_max_g = float("-inf")
    pred_entropy_sum = torch.zeros((), dtype=torch.float64, device=device)
    n_batches = 0

    model.eval()
    offset = 0
    with torch.no_grad():
        for batch in history.batches(split, batch_size=batch_size, allow_test=allow_test):
            out = model(batch, history, inference=True, update_history=True, return_diagnostics=True)
            k = batch.num_events
            end = offset + k
            buf["event_index"][offset:end] = batch.global_event_index.numpy()
            buf["srcnode"][offset:end] = batch.src.numpy()
            buf["dstnode"][offset:end] = batch.dst.numpy()
            buf["src_type"][offset:end] = batch.src_type.numpy()
            buf["dst_type"][offset:end] = batch.dst_type.numpy()
            buf["edge_type_index"][offset:end] = batch.edge_type_index.numpy()
            buf["score_phase2"][offset:end] = out["score_phase2"].detach().cpu().numpy()
            buf["loss_type"][offset:end] = out["loss_type"].detach().cpu().numpy()
            buf["loss_semantic"][offset:end] = out["loss_semantic"].detach().cpu().numpy()
            buf["loss_fwd"][offset:end] = out["loss_fwd"].detach().cpu().numpy()
            buf["loss_bwd"][offset:end] = out["loss_bwd"].detach().cpu().numpy()
            buf["fwd_rank"][offset:end] = out["fwd_rank"].detach().cpu().numpy()
            buf["bwd_rank"][offset:end] = out["bwd_rank"].detach().cpu().numpy()

            z = out["z_hid"].float()
            pos_mask = z > 0
            relu_nnz_sum += pos_mask.float().mean(dim=-1).sum(dtype=torch.float64)
            z_norm_sum += z.norm(p=2, dim=-1).sum(dtype=torch.float64)
            neuron_active_counts += pos_mask.sum(dim=0, dtype=torch.int64)

            lg = out["edge_logits"].float()
            lg_max_s = lg.max(dim=-1).values
            lg_min_s = lg.min(dim=-1).values
            logit_span_sample_sum += (lg_max_s - lg_min_s).sum(dtype=torch.float64)
            b_max = float(lg_max_s.max().item())
            b_min = float(lg_min_s.min().item())
            logit_span_batch_sum += (b_max - b_min)
            if b_min < logit_min_g:
                logit_min_g = b_min
            if b_max > logit_max_g:
                logit_max_g = b_max
            log_p = F.log_softmax(lg, dim=-1)
            p = log_p.exp()
            pred_entropy_sum += (-(p * log_p).sum(dim=-1)).sum(dtype=torch.float64)

            n_batches += 1
            offset = end

    if offset != n:
        raise RuntimeError(f"Incomplete {split} inference stream: {offset} != {n}")

    dead_mask = neuron_active_counts == 0
    low_act_mask = neuron_active_counts.float() < (0.001 * max(n, 1))
    telemetry = {
        "relu_sample_nnz_rate": round(float(relu_nnz_sum.item() / max(n, 1)), 6),
        "relu_dead_neuron_count": int(dead_mask.sum().item()),
        "relu_dead_neuron_ratio": round(float(dead_mask.float().mean().item()), 6),
        "relu_low_act_lt_0_1pct_count": int(low_act_mask.sum().item()),
        "z_norm_mean": round(float(z_norm_sum.item() / max(n, 1)), 6),
        "logit_span_sample_mean": round(float(logit_span_sample_sum.item() / max(n, 1)), 6),
        "logit_span_batch_mean": round(float(logit_span_batch_sum.item() / max(n_batches, 1)), 6),
        "logit_min": round(float(logit_min_g), 4) if n > 0 else None,
        "logit_max": round(float(logit_max_g), 4) if n > 0 else None,
        "pred_entropy_mean": round(float(pred_entropy_sum.item() / max(n, 1)), 6),
    }
    return buf, telemetry


def make_phase2b_detector(cfg: Any, *, gating_mode_override: str | None = None) -> CoAnomalyDetector:
    h = cfg.co_anomaly_head
    mode = str(gating_mode_override if gating_mode_override is not None else h.subgraph_gating_mode)
    return CoAnomalyDetector(
        use_asym_attr=bool(h.use_asym_attr),
        use_co_subgraph=bool(h.use_co_subgraph),
        decay_positive_only=bool(h.decay_positive_only),
        edge_familiarity_damping=bool(h.edge_familiarity_damping),
        use_template_dedup=bool(h.use_template_dedup),
        energy_mode=str(h.energy_mode),
        energy_top_m=int(h.energy_top_m),
        energy_eta=float(h.energy_eta),
        energy_c_max=int(h.energy_c_max),
        enable_causal_bridge=bool(h.enable_causal_bridge),
        bridge_max_deg=int(h.bridge_max_deg),
        bridge_subject_or_unseen_only=bool(h.bridge_subject_or_unseen_only),
        window_seconds=float(h.window_seconds),
        max_component_span_sec=float(h.max_component_span_sec),
        time_unit=str(h.time_unit),
        beta=float(h.beta),
        threshold_mode=str(h.threshold_mode),
        val_events_per_hour=float(h.val_events_per_hour),
        q_ev=float(h.q_ev),
        hub_train_count_threshold=int(h.hub_train_count_threshold),
        hub_degree_threshold=int(h.hub_degree_threshold),
        min_unique_edges=int(h.min_unique_edges),
        min_active_nodes=int(h.min_active_nodes),
        topk=int(h.topk),
        subgraph_gating_mode=mode,
        peak_anchor_alpha=float(h.peak_anchor_alpha),
        random_state=int(h.random_state),
    )


def compute_adp_label_free(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tie_rank: np.ndarray,
    tier: np.ndarray | None = None,
) -> float:
    n = len(node_ids)
    if n == 0 or not node2attacks:
        return float("nan")
    if tier is not None:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64), -tier.astype(np.int64)))
    else:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64)))
    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in node2attacks.values() for a in aset})
    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    prec_arr = tp_cum / np.arange(1, n + 1, dtype=np.float64)

    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    atk_node_set = set(node2attacks.keys())
    cur_pct = 0.0
    prev_i = 0
    for i in np.flatnonzero(sorted_labels).tolist():
        nid = int(sorted_nodes[i])
        if nid in atk_node_set:
            if cur_pct > 0.0 and i > prev_i:
                det_pct[prev_i:i] = cur_pct
            detected_attacks.update(node2attacks[nid])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            prev_i = i
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                prev_i = n
                break
    if cur_pct > 0.0 and prev_i < n:
        det_pct[prev_i:] = cur_pct

    prec_all = np.empty(n + 1, dtype=np.float64)
    pct_all = np.empty(n + 1, dtype=np.float64)
    prec_all[0] = 0.0
    pct_all[0] = 0.0
    prec_all[1:] = prec_arr
    pct_all[1:] = det_pct

    p_order = np.argsort(prec_all, kind="mergesort")
    p_sorted = prec_all[p_order]
    y_sorted = pct_all[p_order]
    change = np.empty(len(p_sorted), dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    seg_starts = np.nonzero(change)[0]
    unique_precisions = p_sorted[seg_starts]
    max_pcts = np.maximum.reduceat(y_sorted, seg_starts)
    return float(np.trapz(max_pcts, unique_precisions) / 100.0)


def _finite_or_zero(v: Any) -> float:
    fv = float(v)
    return fv if math.isfinite(fv) else 0.0


def run_stage1_train(
    *,
    dataset: str,
    seed: int,
    out_dir: Path,
    device: torch.device,
    overlay_path: Path = DEFAULT_OVERLAY,
    cache_root: Path = DEFAULT_FEATURES_CACHE_ROOT,
    epochs_override: int | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
) -> dict[str, Any]:
    t0 = perf_counter()
    train_start_wall = time.time()
    out_dir = _assert_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _configure_train_determinism(seed)
    _reset_cuda_peak_stats(device)

    cfg = _base.load_phase2_cfg(
        dataset, out_dir / "_cfg_unused", overlay_path=overlay_path, epochs=epochs_override
    )
    p2 = cfg.phase2_semantic
    eff_epochs = int(cfg.detection.gnn_training.num_epochs)
    train_bs = int(cfg.detection.gnn_training.encoder.batch_size)
    val_bs = int(getattr(p2, "val_batch_size", 2048))
    test_bs = int(getattr(p2, "test_batch_size", 2048))
    if val_bs != test_bs:
        raise ValueError(f"val_batch_size ({val_bs}) MUST equal test_batch_size ({test_bs})")
    ema_decay = float(getattr(p2, "ema_decay", 0.995))
    sel_min_ep = min(int(getattr(p2, "selection_min_epoch", 2)), eff_epochs)
    lambda_cons = float(getattr(p2, "static_kl_weight", 0.10))
    cls_wd = float(getattr(cfg.detection.gnn_training, "classifier_weight_decay", 1e-3))
    default_wd = float(cfg.detection.gnn_training.weight_decay)

    cache_dir = Path(cache_root) / dataset
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"][:train_limit] if train_limit is not None else tr["src"]
        tr_dst = tr["dst"][:train_limit] if train_limit is not None else tr["dst"]
        tr_st = tr["src_type"][:train_limit] if train_limit is not None else tr["src_type"]
        tr_rel = tr["edge_type_index"][:train_limit] if train_limit is not None else tr["edge_type_index"]
        tr_dt = tr["dst_type"][:train_limit] if train_limit is not None else tr["dst_type"]

    # Deterministic TRAIN-only triplet weights & prototype clusterer (random_state=0, n_init=10)
    triplet_weights, triplet_counts = compute_smoothed_triplet_weights(
        tr_st,
        tr_rel,
        tr_dt,
        power=float(p2.triplet_weight_power),
        clip_min=float(p2.triplet_weight_clip_min),
        clip_max=float(p2.triplet_weight_clip_max),
        smoothing=float(p2.triplet_weight_smoothing),
    )
    train_unique_nodes = np.unique(np.concatenate((tr_src, tr_dst)))
    clusterer = SemanticPrototypeClusterer(
        clusters_per_type={
            0: int(p2.clusters_per_type.subject),
            1: int(p2.clusters_per_type.file),
            2: int(p2.clusters_per_type.netflow),
        },
        batch_size=int(p2.cluster_batch_size),
        random_state=int(getattr(p2, "cluster_random_state", 0)),
        n_init=int(getattr(p2, "cluster_n_init", 10)),
        use_w2v_slice_only=True,
    ).fit(train_unique_nodes, node_features, node_types)
    clusters = clusterer.assign(node_features, node_types)

    clusterer_path = out_dir / "clusterer.json"
    _write_json(clusterer_path, clusterer.to_dict())
    weights_path = out_dir / "triplet_weights.npy"
    np.save(weights_path, triplet_weights)
    np.save(out_dir / "triplet_counts.npy", triplet_counts)

    # Re-seed right before model init so model initialization depends solely on `seed`
    _configure_train_determinism(seed)
    history = Phase2FastHistory(
        cache_dir,
        clusters,
        device,
        train_limit=train_limit,
        val_limit=val_limit,
    )
    model = _base.build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)
    contract_check = _verify_dira_contract(model, history)

    optimizer, opt_audit = build_dira_optimizer_and_audit(
        model,
        lr=float(cfg.detection.gnn_training.lr),
        classifier_weight_decay=cls_wd,
        default_weight_decay=default_wd,
    )
    print(
        "[DirA Optimizer Audit] "
        f"trainable={opt_audit['total_trainable_tensors']} tensors ({opt_audit['total_trainable_elements']:,} params), "
        f"dup={opt_audit['duplicate_count']}, missing={opt_audit['missing_count']} | "
        + " | ".join(
            f"{g['name']}: wd={g['weight_decay']:.1e} ({g['num_tensors']} tensors, {g['num_elements']:,} params)"
            for g in opt_audit["groups"]
        ),
        flush=True,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, eff_epochs),
        eta_min=float(getattr(cfg.detection.gnn_training, "lr_min", 1e-5)),
    )
    ema_params = _clone_ema_params(model)

    train_n = history.split_size("train")
    hidden_dim = int(model.edge_decoder.final_linear_layer().in_features)
    best_val_lt = float("inf")
    best_epoch = -1
    best_val_raw: dict[str, np.ndarray] | None = None
    best_ckpt_path = out_dir / "best_checkpoint_ema.pt"
    epochs_history: list[dict[str, Any]] = []

    print(
        f"[DirA Train] {dataset} seed={seed} pid={os.getpid()} device={device} epochs={eff_epochs} "
        f"train_bs={train_bs} val_bs={val_bs} ema={ema_decay} resLN={p2.residual_ln_align} "
        f"static_kl={lambda_cons} wd=(head:{cls_wd},bias/LN:0.0,rest:{default_wd}) "
        f"drop=(h:{p2.history_drop_prob},n:{p2.node_dropout})",
        flush=True,
    )

    for ep in range(1, eff_epochs + 1):
        model.reset_state()
        model.train()
        ep_t0 = perf_counter()
        ep_lr = float(optimizer.param_groups[0]["lr"])

        # GPU-resident accumulators to avoid per-step host sync stalls
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        type_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        sem_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        cons_ev_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        cons_asym_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        asym_cnt_t = torch.zeros((), dtype=torch.int64, device=device)
        asym_nz_batches_t = torch.zeros((), dtype=torch.int64, device=device)

        relu_nnz_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        z_norm_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        neuron_active_counts_t = torch.zeros(hidden_dim, dtype=torch.int64, device=device)

        logit_span_sample_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        logit_span_batch_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        logit_min_t = torch.tensor(float("inf"), dtype=torch.float32, device=device)
        logit_max_t = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
        pred_entropy_sum_t = torch.zeros((), dtype=torch.float64, device=device)

        seen = 0
        n_batches = 0

        for batch_idx, batch in enumerate(history.batches("train", batch_size=train_bs, allow_test=False), 1):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch, history, inference=False, update_history=True, return_diagnostics=True)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            _update_ema_params(model, ema_params, ema_decay)

            k = batch.num_events
            seen += k
            n_batches += 1
            with torch.no_grad():
                loss_d = loss.detach().to(torch.float64)
                if not torch.isfinite(loss_d):
                    raise FloatingPointError(f"Non-finite training loss at epoch {ep} step {batch_idx}")
                loss_sum_t += loss_d * k
                type_sum_t += out["loss_type"].detach().to(torch.float64) * k
                sem_sum_t += out["loss_semantic"].detach().to(torch.float64) * k
                c_d = out["loss_cons"].detach().to(torch.float64)
                a_cnt = out["asym_mask_count"].detach().to(torch.int64)
                cons_ev_sum_t += c_d * k
                cons_asym_sum_t += c_d * a_cnt.to(torch.float64)
                asym_cnt_t += a_cnt
                asym_nz_batches_t += (a_cnt > 0).to(torch.int64)

                z = out["z_hid"].float()
                pos_mask = z > 0
                relu_nnz_sum_t += pos_mask.float().mean(dim=-1).sum(dtype=torch.float64)
                z_norm_sum_t += z.norm(p=2, dim=-1).sum(dtype=torch.float64)
                neuron_active_counts_t += pos_mask.sum(dim=0, dtype=torch.int64)

                lg = out["edge_logits"].float()
                lg_max_s = lg.max(dim=-1).values
                lg_min_s = lg.min(dim=-1).values
                logit_span_sample_sum_t += (lg_max_s - lg_min_s).sum(dtype=torch.float64)
                b_max = lg_max_s.max()
                b_min = lg_min_s.min()
                logit_span_batch_sum_t += (b_max - b_min).to(torch.float64)
                logit_min_t = torch.minimum(logit_min_t, b_min)
                logit_max_t = torch.maximum(logit_max_t, b_max)
                log_p = F.log_softmax(lg, dim=-1)
                p = log_p.exp()
                pred_entropy_sum_t += (-(p * log_p).sum(dim=-1)).sum(dtype=torch.float64)

            if batch_idx % 2000 == 0:
                el = max(perf_counter() - ep_t0, 1e-6)
                avg_lt = float(type_sum_t.item() / seen)
                avg_sem = float(sem_sum_t.item() / seen)
                avg_cons = float(cons_ev_sum_t.item() / seen)
                asym_r = float(asym_cnt_t.item() / seen)
                print(
                    f"  [{dataset} S{seed} Ep {ep}/{eff_epochs} step {batch_idx}] "
                    f"seen={seen:,}/{train_n:,} ({100.0*seen/max(train_n,1):.1f}%) "
                    f"ev/s={seen/el:.0f} lt={avg_lt:.4f} sem={avg_sem:.4f} "
                    f"cons={avg_cons:.4f} asym={100.0*asym_r:.1f}%",
                    flush=True,
                )

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = perf_counter() - ep_t0

        # Finalize epoch training telemetry
        train_weighted_loss = float(loss_sum_t.item() / max(seen, 1))
        train_lt = float(type_sum_t.item() / max(seen, 1))
        train_sem = float(sem_sum_t.item() / max(seen, 1))
        train_cons = float(cons_ev_sum_t.item() / max(seen, 1))
        asym_cnt_val = int(asym_cnt_t.item())
        train_cons_asym_w = float(cons_asym_sum_t.item() / max(asym_cnt_val, 1)) if asym_cnt_val > 0 else 0.0
        train_asym_ratio = float(asym_cnt_val / max(seen, 1))
        train_asym_nz_frac = float(asym_nz_batches_t.item() / max(n_batches, 1))
        cons_to_type_ratio = float((lambda_cons * train_cons) / max(train_lt, 1e-12))

        dead_mask_tr = neuron_active_counts_t == 0
        low_act_tr = neuron_active_counts_t.float() < (0.001 * max(seen, 1))
        train_relu_sample_nnz = float(relu_nnz_sum_t.item() / max(seen, 1))
        train_dead_cnt = int(dead_mask_tr.sum().item())
        train_dead_ratio = float(dead_mask_tr.float().mean().item())
        train_low_act_cnt = int(low_act_tr.sum().item())
        train_z_norm = float(z_norm_sum_t.item() / max(seen, 1))
        train_span_sample = float(logit_span_sample_sum_t.item() / max(seen, 1))
        train_span_batch = float(logit_span_batch_sum_t.item() / max(n_batches, 1))
        train_lg_min = float(logit_min_t.item())
        train_lg_max = float(logit_max_t.item())
        train_pred_ent = float(pred_entropy_sum_t.item() / max(seen, 1))

        # Save raw & EMA checkpoints
        raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema_sd = _build_ema_state_dict(model, ema_params)
        cls_raw_stats = _classifier_weight_bias_stats(raw_sd)
        cls_ema_stats = _classifier_weight_bias_stats(ema_sd)

        # Evaluate EMA weights on VAL at strict val_bs=2048 after TRAIN commit-only replay
        model.load_state_dict(ema_sd)
        model.eval()
        model.reset_state()
        val_t0 = perf_counter()
        with torch.no_grad():
            _base._replay_commit_only(model, history, ("train",), batch_size=8192)
            val_raw, val_tel = _run_split_inference_with_telemetry(
                model, history, "val", batch_size=val_bs, allow_test=False
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_sec = perf_counter() - val_t0

        # Restore live raw weights immediately for next epoch
        model.load_state_dict(raw_sd)

        val_lt = float(val_raw["loss_type"].astype(np.float64).mean())
        val_sem = float(val_raw["loss_semantic"].astype(np.float64).mean())
        val_lt_max = float(val_raw["loss_type"].max())
        if not math.isfinite(val_lt):
            raise FloatingPointError(f"Non-finite VAL loss_type at epoch {ep}")

        ep_raw_ckpt = ckpt_dir / f"epoch_{ep:03d}_raw.pt"
        ep_ema_ckpt = ckpt_dir / f"epoch_{ep:03d}_ema.pt"
        torch.save(
            {"epoch": ep, "weight_source": "raw", "model_state_dict": raw_sd, "val_loss_type_ema": val_lt},
            ep_raw_ckpt,
        )
        torch.save(
            {
                "epoch": ep,
                "weight_source": "ema",
                "ema_decay": ema_decay,
                "model_state_dict": ema_sd,
                "val_loss_type": val_lt,
                "val_loss_semantic": val_sem,
            },
            ep_ema_ckpt,
        )

        selected_now = False
        if ep >= sel_min_ep and (
            val_lt < best_val_lt - 1e-12 or (abs(val_lt - best_val_lt) <= 1e-12 and ep > best_epoch)
        ):
            best_val_lt = val_lt
            best_epoch = ep
            best_val_raw = val_raw
            selected_now = True
            torch.save(
                {
                    "epoch": ep,
                    "weight_source": "ema",
                    "ema_decay": ema_decay,
                    "model_state_dict": ema_sd,
                    "val_loss_type": val_lt,
                    "val_loss_semantic": val_sem,
                },
                best_ckpt_path,
            )

        mem = _device_memory_stats(device)
        rec = {
            "epoch": ep,
            "lr": ep_lr,
            "train_events": seen,
            "train_seconds": round(train_sec, 3),
            "train_events_per_sec": round(seen / max(train_sec, 1e-6), 2),
            "val_events": int(len(val_raw["loss_type"])),
            "val_seconds": round(val_sec, 3),
            "val_events_per_sec": round(len(val_raw["loss_type"]) / max(val_sec, 1e-6), 2),
            "train_weighted_loss": train_weighted_loss,
            "train_loss_type": train_lt,
            "train_loss_semantic": train_sem,
            "train_loss_cons": train_cons,
            "train_loss_cons_asym_weighted": train_cons_asym_w,
            "train_cons_to_type_ratio": round(cons_to_type_ratio, 6),
            "train_asym_mask_count": asym_cnt_val,
            "train_asym_mask_ratio": round(train_asym_ratio, 6),
            "train_asym_batches_nonzero_frac": round(train_asym_nz_frac, 6),
            "train_relu_sample_nnz_rate": round(train_relu_sample_nnz, 6),
            "train_relu_epoch_dead_neuron_count": train_dead_cnt,
            "train_relu_epoch_dead_neuron_ratio": round(train_dead_ratio, 6),
            "train_relu_low_act_lt_0_1pct_count": train_low_act_cnt,
            "train_z_norm_mean": round(train_z_norm, 6),
            "train_logit_span_sample_mean": round(train_span_sample, 6),
            "train_logit_span_batch_mean": round(train_span_batch, 6),
            "train_logit_min": round(train_lg_min, 4),
            "train_logit_max": round(train_lg_max, 4),
            "train_pred_entropy_mean": round(train_pred_ent, 6),
            "val_loss_type_ema": val_lt,
            "val_loss_semantic_ema": val_sem,
            "val_loss_type_max_ema": val_lt_max,
            "val_ema_telemetry": val_tel,
            "classifier_raw": cls_raw_stats,
            "classifier_ema": cls_ema_stats,
            "selected_as_best": selected_now,
            **mem,
        }
        epochs_history.append(rec)
        print(
            f"[{dataset} S{seed} Ep {ep}/{eff_epochs} lr={ep_lr:.2e}] "
            f"train={rec['train_events_per_sec']:.0f}ev/s ({train_sec:.1f}s) | "
            f"lt={train_lt:.4f} sem={train_sem:.4f} cons={train_cons:.4f} (c/t={cons_to_type_ratio:.4f}, asym={100.0*train_asym_ratio:.1f}%) | "
            f"relu(nnz={100.0*train_relu_sample_nnz:.1f}%, dead={train_dead_cnt}/{hidden_dim}) "
            f"span={train_span_batch:.1f} [{train_lg_min:.1f},{train_lg_max:.1f}] ent={train_pred_ent:.3f} "
            f"||W||=[{cls_ema_stats['row_norm_min']:.2f},{cls_ema_stats['row_norm_max']:.2f}] | "
            f"val_ema(bs={val_bs})={val_sec:.1f}s lt={val_lt:.6f} (max={val_lt_max:.2f}, v_nnz={100.0*val_tel['relu_sample_nnz_rate']:.1f}%, v_span={val_tel['logit_span_batch_mean']:.1f})"
            + (" *BEST*" if selected_now else ""),
            flush=True,
        )

    assert best_val_raw is not None and best_epoch >= sel_min_ep
    if history.test_opened:
        raise RuntimeError("SECURITY VIOLATION: TEST split opened during Stage 1 training/VAL freeze!")

    frozen_dir = out_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    val_raw_path = frozen_dir / "normal_val_raw.npz"
    np.savez(val_raw_path, **best_val_raw)

    train_end_wall = time.time()
    manifest = {
        "stage": "FROZEN_NORMAL_VAL_PHASE2B_DIRA",
        "version": str(cfg.experiment_identity.semantics_version),
        "git_commit_sha": _git_rev_parse("HEAD"),
        "paper_frozen_branch_sha": _git_rev_parse("paper/mstc-pids-final-20261201"),
        "software_versions": _software_versions(),
        "overlay_path": str(overlay_path.resolve()),
        "overlay_sha256": _sha256_file(overlay_path.resolve()),
        "dataset": dataset,
        "seed": int(seed),
        "train_pid": int(os.getpid()),
        "train_ppid": int(os.getppid()),
        "train_start_time": train_start_wall,
        "train_end_time": train_end_wall,
        "train_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cache_dir": str(cache_dir),
        "test_read": False,
        "train_batch_size": train_bs,
        "val_batch_size": val_bs,
        "test_batch_size": test_bs,
        "ema_decay": ema_decay,
        "static_kl_weight": lambda_cons,
        "selection_policy": f"argmin_val_loss_type_ema_ep_{sel_min_ep}_to_{eff_epochs}",
        "best_epoch": int(best_epoch),
        "best_val_loss_type_ema": float(best_val_lt),
        "best_checkpoint": str(best_ckpt_path),
        "clusterer_path": str(clusterer_path),
        "triplet_weights_path": str(weights_path),
        "normal_val_raw_path": str(val_raw_path),
        "contract_check": contract_check,
        "optimizer_param_group_audit": opt_audit,
        "val_events": int(len(best_val_raw["loss_type"])),
        "epochs_history": epochs_history,
        "total_wall_seconds": round(perf_counter() - t0, 3),
        "memory_stats": _device_memory_stats(device),
        "sha256": {
            "best_checkpoint": _sha256_file(best_ckpt_path),
            "clusterer": _sha256_file(clusterer_path),
            "triplet_weights": _sha256_file(weights_path),
            "normal_val_raw": _sha256_file(val_raw_path),
        },
    }
    _write_json(out_dir / "frozen_val_manifest.json", manifest)
    print(
        f"[Stage1 DONE] {dataset} S{seed} pid={os.getpid()} best_ep={best_epoch} val_lt={best_val_lt:.6f} "
        f"wall={manifest['total_wall_seconds']:.1f}s clusterer_sha={manifest['sha256']['clusterer'][:12]} "
        f"ckpt_sha={manifest['sha256']['best_checkpoint'][:12]}",
        flush=True,
    )
    del history, model, optimizer, ema_params
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return manifest


def _evaluate_gate_on_frozen_scores(
    *,
    cfg: Any,
    gating_mode: str,
    train_tpl_counts: dict[Any, int],
    train_ev_cnt: int,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_t: np.ndarray,
    val_lt: np.ndarray,
    val_uniq: np.ndarray,
    val_deg: np.ndarray,
    v1_uniq: np.ndarray,
    v1_deg: np.ndarray,
    v2_uniq: np.ndarray,
    v2_deg: np.ndarray,
    val_tpls: dict[int, str],
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_t: np.ndarray,
    test_lt: np.ndarray,
    te_uniq: np.ndarray,
    te_deg: np.ndarray,
    te_tpls: dict[int, str],
    node_types: np.ndarray,
    return_subgraph_details: bool = True,
) -> dict[str, Any]:
    """Run Stage-3 VAL 50/50 holdout + Full VAL->TEST on frozen scores without touching GT."""
    mid = int(val_src.size // 2)
    det50 = make_phase2b_detector(cfg, gating_mode_override=gating_mode)
    det50.train_template_counts_ = train_tpl_counts
    det50.train_events_count_ = train_ev_cnt
    det50.train_fitted_ = True
    v1_summary = det50.fit_val(
        val_src[:mid], val_dst[:mid], val_t[:mid], val_lt[:mid],
        node_types, val_tpls,
        split_cache={"uniq_nodes": v1_uniq, "degrees": v1_deg},
    )
    out_v2 = det50.detect(
        val_src[mid:], val_dst[mid:], val_t[mid:], val_lt[mid:],
        node_types, val_tpls,
        return_subgraph_details=False,
        split_cache={"uniq_nodes": v2_uniq, "degrees": v2_deg},
    )
    val_50_50_yhat = out_v2["decisions"]["Subgraph_PeakAnchor"]["y_hat"]
    val_50_50_fp = int(np.sum(val_50_50_yhat))
    val_50_50_alert_sg = int(out_v2["decisions"]["Subgraph_PeakAnchor"]["n_alerted_subgraphs"])

    det_full = make_phase2b_detector(cfg, gating_mode_override=gating_mode)
    det_full.train_template_counts_ = train_tpl_counts
    det_full.train_events_count_ = train_ev_cnt
    det_full.train_fitted_ = True
    val_summary = det_full.fit_val(
        val_src, val_dst, val_t, val_lt,
        node_types, val_tpls,
        split_cache={"uniq_nodes": val_uniq, "degrees": val_deg},
    )
    out_test = det_full.detect(
        te_src, te_dst, te_t, test_lt,
        node_types, te_tpls,
        return_subgraph_details=return_subgraph_details,
        split_cache={"uniq_nodes": te_uniq, "degrees": te_deg},
    )
    return {
        "det_full": det_full,
        "v1_summary": v1_summary,
        "val_50_50_yhat": val_50_50_yhat,
        "val_50_50_fp": val_50_50_fp,
        "val_50_50_alert_sg": val_50_50_alert_sg,
        "val_summary": val_summary,
        "out_test": out_test,
    }


def _score_gate_against_gt(
    *,
    gate_label: str,
    gate_res: dict[str, Any],
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tie_rank: np.ndarray,
    gt_nodes: set[int],
) -> dict[str, Any]:
    out_test = gate_res["out_test"]
    val_summary = gate_res["val_summary"]
    pa_dec = out_test["decisions"]["Subgraph_PeakAnchor"]
    y_hat = pa_dec["y_hat"]
    node_ids = out_test["node_ids"]
    node_scores = out_test["node_scores"]
    node_asym_max = out_test["node_asym_max"]

    cm = compute_classification_metrics(y_true, y_hat, node_scores)
    adp_tiered = compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=y_hat)
    adp_cont = compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=None)

    subgraphs_sorted = sorted(
        out_test["subgraphs"],
        key=lambda r: (-float(r["max_active_node_score"]), -float(r["energy"])),
    )
    n_benign_above_tau_high = 0
    for sg in subgraphs_sorted:
        act = [int(w) for w in sg["active_nodes"]]
        n_gt_in = sum(1 for w in act if w in gt_nodes)
        if n_gt_in == 0 and int(sg["alert_peak_anchor"]) == 1:
            n_benign_above_tau_high += 1

    return {
        "gate_label": gate_label,
        "gating_mode": str(pa_dec["gating_mode"]),
        "tau_ev": float(val_summary["tau_ev"]),
        "tau_high": float(pa_dec["tau_high"]),
        "val_max_node_ref": float(pa_dec["val_max_node_ref"]),
        "val_qualifying_subgraphs": int(val_summary["val_qualifying_subgraphs"]),
        "val_comp_max_peak_asym": val_summary["val_comp_max_peak_asym"],
        "val_win1h_top1_asym": float(val_summary["val_win1h_top1_asym"]),
        "val_win1h_top2_asym": float(val_summary["val_win1h_top2_asym"]),
        "val_c1f_fallback_used": bool(val_summary["val_c1f_fallback_used"]),
        "val_c1f_max_floor_used": bool(val_summary["val_c1f_max_floor_used"]),
        "val_50_50_fp": int(gate_res["val_50_50_fp"]),
        "val_50_50_alert_sg": int(gate_res["val_50_50_alert_sg"]),
        "n_qualifying_subgraphs": len(subgraphs_sorted),
        "n_alerted_subgraphs": int(pa_dec["n_alerted_subgraphs"]),
        "n_benign_subgraphs_above_tau_high": int(n_benign_above_tau_high),
        "tp": int(cm["tp"]),
        "fp": int(cm["fp"]),
        "tn": int(cm["tn"]),
        "fn": int(cm["fn"]),
        "precision": round(_finite_or_zero(cm["precision"]), 6),
        "recall": round(_finite_or_zero(cm["recall"]), 6),
        "f1": round(_finite_or_zero(cm["f1"]), 6),
        "mcc": round(_finite_or_zero(cm["mcc"]), 6),
        "fpr": round(float(cm["fp"]) / max(1.0, float(cm["fp"] + cm["tn"])), 8),
        "adp": round(float(adp_tiered), 6),
        "adp_cont": round(float(adp_cont), 6),
    }


def run_stage2_evaluate(
    *,
    dataset: str,
    run_dir: Path,
    device: torch.device,
    test_limit: int | None = None,
    meta_dir_override: Path | None = None,
    nodeid2msg_override: Path | None = None,
) -> dict[str, Any]:
    eval_start_wall = time.time()
    t0 = perf_counter()

    # Strictly enforce non-deterministic evaluation protocol in fresh subprocess
    _configure_eval_nondeterministic()
    det_flag = bool(torch.are_deterministic_algorithms_enabled())
    if det_flag:
        raise RuntimeError("Isolated evaluation subprocess must keep deterministic_algorithms=False")

    run_dir = _assert_safe_output_dir(run_dir)
    manifest_path = run_dir / "frozen_val_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != dataset or manifest.get("test_read") is not False:
        raise ValueError(f"Invalid frozen_val_manifest.json contract in {manifest_path}")

    # Strict SHA-256 verification of Stage 1 artifacts BEFORE opening TEST
    sha_map = manifest["sha256"]
    for key, pkey in (
        ("best_checkpoint", "best_checkpoint"),
        ("clusterer", "clusterer_path"),
        ("triplet_weights", "triplet_weights_path"),
        ("normal_val_raw", "normal_val_raw_path"),
    ):
        actual = _sha256_file(Path(manifest[pkey]))
        if actual != sha_map[key]:
            raise ValueError(f"SHA-256 mismatch for {key}: {actual} != {sha_map[key]}")

    overlay_path = Path(manifest["overlay_path"])
    cache_dir = Path(manifest["cache_dir"])
    val_bs = int(manifest["val_batch_size"])
    test_bs = int(manifest["test_batch_size"])
    if val_bs != test_bs:
        raise ValueError(f"val_bs ({val_bs}) != test_bs ({test_bs})")

    cfg = _base.load_phase2_cfg(dataset, run_dir / "_eval_cfg_unused", overlay_path=overlay_path)
    clusterer = SemanticPrototypeClusterer.from_dict(
        json.loads(Path(manifest["clusterer_path"]).read_text(encoding="utf-8"))
    )
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    clusters = clusterer.assign(node_features, node_types)
    triplet_weights = np.load(manifest["triplet_weights_path"])

    if device.type == "cuda":
        torch.cuda.empty_cache()
    _reset_cuda_peak_stats(device)

    history = Phase2FastHistory(cache_dir, clusters, device, test_limit=test_limit)
    model = _base.build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)
    ckpt = torch.load(manifest["best_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.reset_state()

    # Replay TRAIN + VAL causal history strictly before opening TEST
    t_rep = perf_counter()
    replay_counts = _base._replay_commit_only(model, history, ("train", "val"), batch_size=8192)
    replay_sec = perf_counter() - t_rep
    assert not history.test_opened

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    _reset_cuda_peak_stats(device)
    t_test = perf_counter()
    test_raw = _base._run_split_inference(model, history, "test", batch_size=test_bs, allow_test=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_sec = perf_counter() - t_test
    eval_gpu_mem = _device_memory_stats(device)
    assert history.test_opened

    # Release GPU model/history immediately before CPU Stage-3 co-occurrence detection
    del history, model, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    test_events_n = int(len(test_raw["loss_type"]))
    test_ev_per_sec = round(test_events_n / max(test_sec, 1e-6), 2)

    # --- CPU Stage-3 CoAnomalyDetector (Primary C1f-max + Replay C1f) BEFORE opening GT ---
    t_s3 = perf_counter()
    with np.load(manifest["normal_val_raw_path"]) as vnpz:
        val_lt = vnpz["loss_type"].astype(np.float64)
    test_lt = test_raw["loss_type"].astype(np.float64)

    if nodeid2msg_override is not None:
        with Path(nodeid2msg_override).open("rb") as fh:
            nodeid2msg = pickle.load(fh)
    else:
        src_root = DEFAULT_SOURCE_ROOTS[dataset]
        with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
            nodeid2msg = pickle.load(fh)

    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)

    n_val = int(val_lt.size)
    with np.load(cache_dir / "compact_val.npz") as vc:
        val_src = vc["src"][:n_val].astype(np.int64)
        val_dst = vc["dst"][:n_val].astype(np.int64)
        val_t = vc["t"][:n_val].astype(np.int64)
    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src, val_dst)
    val_tpls = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)
    mid = int(val_src.size // 2)
    v1_uniq, v1_deg = compute_unique_neighbor_degrees(val_src[:mid], val_dst[:mid])
    v2_uniq, v2_deg = compute_unique_neighbor_degrees(val_src[mid:], val_dst[mid:])

    with np.load(cache_dir / "compact_test.npz") as tc:
        te_src = tc["src"][:test_limit].astype(np.int64) if test_limit is not None else tc["src"].astype(np.int64)
        te_dst = tc["dst"][:test_limit].astype(np.int64) if test_limit is not None else tc["dst"].astype(np.int64)
        te_t = tc["t"][:test_limit].astype(np.int64) if test_limit is not None else tc["t"].astype(np.int64)
    te_uniq, te_deg = compute_unique_neighbor_degrees(te_src, te_dst)
    te_tpls = build_node_templates_for_ids(te_uniq, node_types, nodeid2msg)

    # Fit TRAIN familiarity once (shared across C1f-max and C1f replay)
    det_fit = make_phase2b_detector(cfg)
    det_fit.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    train_tpl_counts = dict(det_fit.train_template_counts_)
    train_ev_cnt = int(det_fit.train_events_count_)
    del tr_src, tr_dst, tr_uniq, tr_tpls, det_fit

    # Primary gate: C1f-max (`val_comp_max_or_win1h_top2`)
    res_c1f_max = _evaluate_gate_on_frozen_scores(
        cfg=cfg,
        gating_mode="val_comp_max_or_win1h_top2",
        train_tpl_counts=train_tpl_counts,
        train_ev_cnt=train_ev_cnt,
        val_src=val_src, val_dst=val_dst, val_t=val_t, val_lt=val_lt,
        val_uniq=val_uniq, val_deg=val_deg,
        v1_uniq=v1_uniq, v1_deg=v1_deg, v2_uniq=v2_uniq, v2_deg=v2_deg,
        val_tpls=val_tpls,
        te_src=te_src, te_dst=te_dst, te_t=te_t, test_lt=test_lt,
        te_uniq=te_uniq, te_deg=te_deg, te_tpls=te_tpls,
        node_types=node_types,
        return_subgraph_details=True,
    )
    # Dual-gate replay on exact same frozen scores: original C1f (`val_comp_or_win1h_top2`)
    res_c1f_orig = _evaluate_gate_on_frozen_scores(
        cfg=cfg,
        gating_mode="val_comp_or_win1h_top2",
        train_tpl_counts=train_tpl_counts,
        train_ev_cnt=train_ev_cnt,
        val_src=val_src, val_dst=val_dst, val_t=val_t, val_lt=val_lt,
        val_uniq=val_uniq, val_deg=val_deg,
        v1_uniq=v1_uniq, v1_deg=v1_deg, v2_uniq=v2_uniq, v2_deg=v2_deg,
        val_tpls=val_tpls,
        te_src=te_src, te_dst=te_dst, te_t=te_t, test_lt=test_lt,
        te_uniq=te_uniq, te_deg=te_deg, te_tpls=te_tpls,
        node_types=node_types,
        return_subgraph_details=True,
    )
    stage3_sec = perf_counter() - t_s3
    total_eval_sec = perf_counter() - t0

    det_full = res_c1f_max["det_full"]
    val_summary = res_c1f_max["val_summary"]
    v1_summary = res_c1f_max["v1_summary"]
    out_test = res_c1f_max["out_test"]
    val_50_50_yhat = res_c1f_max["val_50_50_yhat"]
    val_50_50_fp = res_c1f_max["val_50_50_fp"]
    val_50_50_alert_sg = res_c1f_max["val_50_50_alert_sg"]

    # VAL top-5 node_asym_max for diagnostics
    vg, _ = det_full.compute_node_gamma_and_train_counts(val_uniq, node_types, val_tpls)
    vgs, vgd = det_full._map_per_node_to_endpoints(val_src, val_dst, val_uniq, vg)
    val_node_desc = np.sort(
        aggregate_attributed_node_scores(val_src, val_dst, val_lt, vgs, vgd, topk=det_full.topk, decay_positive_only=True)["node_max"]
    )[::-1]

    # Freeze ALL raw TEST scores and dual-gate predictions to disk BEFORE opening GT!
    eval_dir = run_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    test_npz_path = eval_dir / "test_event_scores.npz"
    np.savez(test_npz_path, **test_raw)

    pa_dec = out_test["decisions"]["Subgraph_PeakAnchor"]
    y_hat = pa_dec["y_hat"]
    y_hat_c1f_orig = res_c1f_orig["out_test"]["decisions"]["Subgraph_PeakAnchor"]["y_hat"]
    pred_npz_path = eval_dir / "frozen_predictions.npz"
    np.savez(
        pred_npz_path,
        node_ids=out_test["node_ids"],
        y_hat=y_hat,
        y_hat_c1f_max=y_hat,
        y_hat_c1f_orig=y_hat_c1f_orig,
        node_scores=out_test["node_scores"],
        node_asym_max=out_test["node_asym_max"],
        val2_y_hat=val_50_50_yhat,
        val2_y_hat_c1f_orig=res_c1f_orig["val_50_50_yhat"],
    )

    subgraphs_sorted = sorted(
        out_test["subgraphs"],
        key=lambda r: (-float(r["max_active_node_score"]), -float(r["energy"])),
    )
    sg_json_path = eval_dir / "frozen_subgraphs.json"
    _write_json(
        sg_json_path,
        {
            "ground_truth_opened": False,
            "val_summary": val_summary,
            "val1_summary_50_50": v1_summary,
            "val_50_50_fp": val_50_50_fp,
            "val_50_50_alert_sg": val_50_50_alert_sg,
            "val_50_50_fp_c1f_orig": int(res_c1f_orig["val_50_50_fp"]),
            "n_qualifying_subgraphs": len(subgraphs_sorted),
            "n_alerted_subgraphs": int(pa_dec["n_alerted_subgraphs"]),
            "tau_ev": float(val_summary["tau_ev"]),
            "tau_high": float(pa_dec["tau_high"]),
            "tau_high_c1f_orig": float(res_c1f_orig["out_test"]["decisions"]["Subgraph_PeakAnchor"]["tau_high"]),
            "val_c1f_fallback_used": bool(val_summary["val_c1f_fallback_used"]),
            "val_c1f_max_floor_used": bool(val_summary["val_c1f_max_floor_used"]),
            "subgraphs_sorted_by_peak": [
                {
                    "subgraph_id": int(sg["subgraph_id"]),
                    "peak": float(sg["max_active_node_score"]),
                    "energy": float(sg["energy"]),
                    "alert": int(sg["alert_peak_anchor"]),
                    "n_active_nodes": int(sg["n_active_nodes"]),
                    "n_template_edges": int(sg["n_template_edges"]),
                    "duration_seconds": float(sg["duration_seconds"]),
                    "active_nodes": [int(w) for w in sg["active_nodes"]],
                }
                for sg in subgraphs_sorted
            ],
        },
    )

    pred_manifest = {
        "ground_truth_opened": False,
        "dataset": dataset,
        "seed": int(manifest["seed"]),
        "best_epoch": int(manifest["best_epoch"]),
        "frozen_val_manifest_sha256": _sha256_file(manifest_path),
        "sha256": {
            "test_event_scores": _sha256_file(test_npz_path),
            "frozen_predictions": _sha256_file(pred_npz_path),
            "frozen_subgraphs": _sha256_file(sg_json_path),
        },
    }
    _write_json(eval_dir / "frozen_test_predictions_manifest.json", pred_manifest)

    # --- NOW (strictly post-freeze) open read-only Ground Truth for scoring ---
    meta_dir = Path(meta_dir_override) if meta_dir_override is not None else META_DIRS[dataset]
    with (meta_dir / "ground_truth_nodes.pkl").open("rb") as fh:
        gt_raw = pickle.load(fh)
    with (meta_dir / "node_id_to_uuid.pkl").open("rb") as fh:
        nid2uuid = pickle.load(fh)
    with (meta_dir / "attack_to_nodes.pkl").open("rb") as fh:
        atk_raw = pickle.load(fh)
    gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}

    node_ids = out_test["node_ids"]
    node_scores = out_test["node_scores"]
    node_asym_max = out_test["node_asym_max"]
    y_true = np.array([1 if int(nid) in gt_nodes else 0 for nid in node_ids.tolist()], dtype=np.int8)

    test_uuids = np.array([str(nid2uuid.get(int(nid), f"{int(nid):010d}")) for nid in node_ids.tolist()], dtype=object)
    uuid_order = np.argsort(test_uuids.astype(str))
    tie_rank = np.empty(node_ids.size, dtype=np.int64)
    tie_rank[uuid_order] = np.arange(node_ids.size, dtype=np.int64)

    test_node_set = set(node_ids.tolist())
    node2attacks: dict[int, set[int]] = defaultdict(set)
    for aid, aname in enumerate(sorted(atk_raw.keys())):
        anodes = atk_raw[aname]
        if isinstance(anodes, dict):
            anodes = anodes.get("nids", anodes.keys())
        for n in anodes:
            ni = int(n)
            if ni in gt_nodes and ni in test_node_set:
                node2attacks[ni].add(aid)

    cm = compute_classification_metrics(y_true, y_hat, node_scores)
    cm_asym = compute_classification_metrics(y_true, y_hat, node_asym_max)
    adp_tiered = compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=y_hat)
    adp_cont = compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=None)
    adp_asym_raw = compute_adp_label_free(node_ids, node_asym_max, y_true, node2attacks, tie_rank, tier=None)

    replay_c1f_max = _score_gate_against_gt(
        gate_label="C1f-max",
        gate_res=res_c1f_max,
        y_true=y_true,
        node2attacks=node2attacks,
        tie_rank=tie_rank,
        gt_nodes=gt_nodes,
    )
    replay_c1f_orig = _score_gate_against_gt(
        gate_label="C1f",
        gate_res=res_c1f_orig,
        y_true=y_true,
        node2attacks=node2attacks,
        tie_rank=tie_rank,
        gt_nodes=gt_nodes,
    )

    # Subgraph peak forensics & system margins (strictly None when component missing, never 0!)
    best_gt_sg_peak = None
    best_gt_sg_rank = None
    best_gt_sg_n_gt = None
    best_gt_sg_n_nodes = None
    best_gt_sg_n_fp = None
    best_ben_sg_peak = None
    n_gt_sg = 0
    for rk, sg in enumerate(subgraphs_sorted, start=1):
        act = [int(w) for w in sg["active_nodes"]]
        n_gt_in = sum(1 for w in act if w in gt_nodes)
        pk = float(sg["max_active_node_score"])
        if n_gt_in > 0:
            n_gt_sg += 1
            if best_gt_sg_peak is None:
                best_gt_sg_peak = pk
                best_gt_sg_rank = rk
                best_gt_sg_n_gt = n_gt_in
                best_gt_sg_n_nodes = len(act)
                best_gt_sg_n_fp = len(act) - n_gt_in
        elif best_ben_sg_peak is None:
            best_ben_sg_peak = pk

    m_rank = (
        float(best_gt_sg_peak - best_ben_sg_peak)
        if (best_gt_sg_peak is not None and best_ben_sg_peak is not None)
        else None
    )
    m_alert = (
        float(best_gt_sg_peak - float(pa_dec["tau_high"]))
        if best_gt_sg_peak is not None
        else None
    )

    gt_mask = y_true == 1
    atk_max_asym = float(np.max(node_asym_max[gt_mask])) if np.any(gt_mask) else float("nan")
    atk_top1_rank = int(np.sum(node_asym_max > atk_max_asym) + 1) if np.any(gt_mask) else -1

    eval_end_wall = time.time()
    metrics = {
        "dataset": dataset,
        "seed": int(manifest["seed"]),
        "version": str(cfg.experiment_identity.semantics_version),
        "git_commit_sha": _git_rev_parse("HEAD"),
        "paper_frozen_branch_sha": _git_rev_parse("paper/mstc-pids-final-20261201"),
        "software_versions": _software_versions(),
        "overlay_path": str(overlay_path),
        "best_epoch": int(manifest["best_epoch"]),
        "best_val_loss_type_ema": float(manifest["best_val_loss_type_ema"]),
        "clusterer_sha256": manifest["sha256"]["clusterer"],
        "best_checkpoint_sha256": manifest["sha256"]["best_checkpoint"],
        "test_event_scores_sha256": pred_manifest["sha256"]["test_event_scores"],
        "val_batch_size": val_bs,
        "test_batch_size": test_bs,
        "gate_mode": str(pa_dec["gating_mode"]),
        "peak_anchor_alpha": float(cfg.co_anomaly_head.peak_anchor_alpha),
        "tau_ev": float(val_summary["tau_ev"]),
        "tau_high": float(pa_dec["tau_high"]),
        "val_qualifying_subgraphs": int(val_summary["val_qualifying_subgraphs"]),
        "val_comp_max_peak_asym": val_summary["val_comp_max_peak_asym"],
        "val_win1h_top1_asym": float(val_summary["val_win1h_top1_asym"]),
        "val_win1h_top2_asym": float(val_summary["val_win1h_top2_asym"]),
        "val_c1f_fallback_used": bool(val_summary["val_c1f_fallback_used"]),
        "val_c1f_max_ref_asym": float(val_summary["val_c1f_max_ref_asym"]),
        "val_c1f_max_floor_used": bool(val_summary["val_c1f_max_floor_used"]),
        "val_node_top1": float(val_node_desc[0]),
        "val_node_top2": float(val_node_desc[1]) if val_node_desc.size >= 2 else float(val_node_desc[0]),
        "val_node_top3": float(val_node_desc[2]) if val_node_desc.size >= 3 else float(val_node_desc[0]),
        "val_50_50_fp": val_50_50_fp,
        "val_50_50_alert_sg": val_50_50_alert_sg,
        "n_test_nodes": int(node_ids.size),
        "n_gt_nodes": int(y_true.sum()),
        "n_qualifying_subgraphs": len(subgraphs_sorted),
        "n_gt_subgraphs": n_gt_sg,
        "n_alerted_subgraphs": int(pa_dec["n_alerted_subgraphs"]),
        "n_benign_subgraphs_above_tau_high": replay_c1f_max["n_benign_subgraphs_above_tau_high"],
        "best_gt_sg_rank": best_gt_sg_rank,
        "best_gt_sg_peak": best_gt_sg_peak,
        "best_gt_sg_n_gt": best_gt_sg_n_gt,
        "best_gt_sg_n_nodes": best_gt_sg_n_nodes,
        "best_gt_sg_n_fp": best_gt_sg_n_fp,
        "best_benign_sg_peak": best_ben_sg_peak,
        "M_rank": m_rank,
        "M_alert": m_alert,
        "gt_beats_benign": bool(
            best_gt_sg_peak is not None and (best_ben_sg_peak is None or best_gt_sg_peak > best_ben_sg_peak)
        ),
        "atk_max_asym": atk_max_asym,
        "atk_top1_rank": atk_top1_rank,
        "tp": int(cm["tp"]),
        "fp": int(cm["fp"]),
        "tn": int(cm["tn"]),
        "fn": int(cm["fn"]),
        "precision": round(_finite_or_zero(cm["precision"]), 6),
        "recall": round(_finite_or_zero(cm["recall"]), 6),
        "f1": round(_finite_or_zero(cm["f1"]), 6),
        "mcc": round(_finite_or_zero(cm["mcc"]), 6),
        "fpr": round(float(cm["fp"]) / max(1.0, float(cm["fp"] + cm["tn"])), 8),
        "auroc": round(float(cm["auroc"]), 6),
        "auprc": round(float(cm["auprc"]), 6),
        "auroc_asym_raw": round(float(cm_asym["auroc"]), 6),
        "auprc_asym_raw": round(float(cm_asym["auprc"]), 6),
        "adp": round(float(adp_tiered), 6),
        "adp_cont": round(float(adp_cont), 6),
        "adp_asym_raw": round(float(adp_asym_raw), 6),
        "dual_gate_replay": {
            "c1f_orig": replay_c1f_orig,
            "c1f_max": replay_c1f_max,
        },
        "runtime": {
            "train_pid": manifest.get("train_pid"),
            "train_end_time": manifest.get("train_end_time"),
            "eval_pid": int(os.getpid()),
            "eval_ppid": int(os.getppid()),
            "eval_start_time": eval_start_wall,
            "eval_end_time": eval_end_wall,
            "subprocess_isolated": bool(manifest.get("train_pid") != os.getpid()),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "test_batch_size": test_bs,
            "replay_counts": replay_counts,
            "replay_seconds": round(replay_sec, 3),
            "test_events": test_events_n,
            "test_seconds": round(test_sec, 3),
            "test_events_per_sec": test_ev_per_sec,
            "stage3_cpu_seconds": round(stage3_sec, 3),
            "total_eval_seconds": round(total_eval_sec, 3),
            **eval_gpu_mem,
            "passes_vram_le_1_5_gib": (
                bool(eval_gpu_mem["peak_cuda_allocated_gib"] <= 1.5)
                if eval_gpu_mem["peak_cuda_allocated_gib"] is not None
                else None
            ),
        },
        "frozen_predictions_manifest_sha256": _sha256_file(eval_dir / "frozen_test_predictions_manifest.json"),
    }
    _write_json(eval_dir / "eval_metrics.json", metrics)

    print(
        f"[Stage2 DONE] {dataset} S{manifest['seed']} pid={os.getpid()} det={metrics['runtime']['deterministic_algorithms']} "
        f"(ep{manifest['best_epoch']}, val_lt={manifest['best_val_loss_type_ema']:.5f}) | "
        f"gt_rk=#{best_gt_sg_rank}/{len(subgraphs_sorted)} gt_pk={best_gt_sg_peak} ben_pk={best_ben_sg_peak} "
        f"tau_hi(C1f-max)={pa_dec['tau_high']:.3f} tau_hi(C1f)={replay_c1f_orig['tau_high']:.3f} | "
        f"C1f-max: TP={metrics['tp']} FP={metrics['fp']} Prec={metrics['precision']:.4f} Rec={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f} MCC={metrics['mcc']:.4f} ADP={metrics['adp']:.4f} V50={val_50_50_fp} | "
        f"C1f: TP={replay_c1f_orig['tp']} FP={replay_c1f_orig['fp']} MCC={replay_c1f_orig['mcc']:.4f} V50={replay_c1f_orig['val_50_50_fp']} | "
        f"GPU_Alloc={eval_gpu_mem['peak_cuda_allocated_gib']}GiB Res={eval_gpu_mem['peak_cuda_reserved_gib']}GiB ({test_ev_per_sec:.0f}ev/s)",
        flush=True,
    )
    return metrics


def launch_isolated_subprocess(cmd_args: list[str]) -> None:
    """Spawn a brand-new Python interpreter child process and wait for clean exit."""
    script_path = str(Path(__file__).resolve())
    full_cmd = [sys.executable, script_path, *cmd_args]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(full_cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed (exit={proc.returncode}): {' '.join(full_cmd)}")


def run_all_isolated(args: argparse.Namespace) -> None:
    """Run Stage 1 (train) in child process #1 -> full OS GPU release -> Stage 2 (evaluate) in child process #2."""
    train_cmd = [
        "train",
        "--dataset", str(args.dataset),
        "--seed", str(args.seed),
        "--output", str(args.output),
        "--overlay", str(args.overlay),
        "--cache-root", str(args.cache_root),
        "--device", str(args.device),
    ]
    if args.epochs is not None:
        train_cmd.extend(["--epochs", str(args.epochs)])
    if args.train_limit is not None:
        train_cmd.extend(["--train-limit", str(args.train_limit)])
    if args.val_limit is not None:
        train_cmd.extend(["--val-limit", str(args.val_limit)])

    print(
        f"[Orchestrator pid={os.getpid()}] Launching Stage 1 (train) in isolated Python subprocess...",
        flush=True,
    )
    launch_isolated_subprocess(train_cmd)

    # Confirm Stage 1 manifest exists and training child process has fully exited
    manifest_path = Path(args.output) / "frozen_val_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 1 did not produce {manifest_path}")

    eval_cmd = [
        "evaluate",
        "--dataset", str(args.dataset),
        "--run-dir", str(args.output),
        "--device", str(args.device),
    ]
    if args.test_limit is not None:
        eval_cmd.extend(["--test-limit", str(args.test_limit)])
    if getattr(args, "meta_dir", None) is not None:
        eval_cmd.extend(["--meta-dir", str(args.meta_dir)])
    if getattr(args, "nodeid2msg_path", None) is not None:
        eval_cmd.extend(["--nodeid2msg-path", str(args.nodeid2msg_path)])

    print(
        f"[Orchestrator pid={os.getpid()}] Stage 1 exited (GPU fully released). "
        "Launching Stage 2 (evaluate) in fresh Python interpreter subprocess...",
        flush=True,
    )
    launch_isolated_subprocess(eval_cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for cname in ("train", "run_all"):
        p = sub.add_parser(cname)
        p.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
        p.add_argument("--cache-root", type=Path, default=DEFAULT_FEATURES_CACHE_ROOT)
        p.add_argument("--device", type=str, default="cuda:0")
        p.add_argument("--epochs", type=int, default=None)
        p.add_argument("--train-limit", type=int, default=None)
        p.add_argument("--val-limit", type=int, default=None)
        p.add_argument("--test-limit", type=int, default=None)
        p.add_argument("--meta-dir", type=Path, default=None)
        p.add_argument("--nodeid2msg-path", type=Path, default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    p_eval.add_argument("--run-dir", type=Path, required=True)
    p_eval.add_argument("--device", type=str, default="cuda:0")
    p_eval.add_argument("--test-limit", type=int, default=None)
    p_eval.add_argument("--meta-dir", type=Path, default=None)
    p_eval.add_argument("--nodeid2msg-path", type=Path, default=None)

    args = ap.parse_args()

    if args.cmd == "run_all":
        # Orchestrator never initializes CUDA in parent process
        run_all_isolated(args)
        return

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    if args.cmd == "train":
        run_stage1_train(
            dataset=args.dataset,
            seed=args.seed,
            out_dir=args.output,
            device=device,
            overlay_path=args.overlay,
            cache_root=args.cache_root,
            epochs_override=args.epochs,
            train_limit=args.train_limit,
            val_limit=args.val_limit,
        )
    elif args.cmd == "evaluate":
        run_stage2_evaluate(
            dataset=args.dataset,
            run_dir=args.run_dir,
            device=device,
            test_limit=args.test_limit,
            meta_dir_override=args.meta_dir,
            nodeid2msg_override=args.nodeid2msg_path,
        )


if __name__ == "__main__":
    main()
