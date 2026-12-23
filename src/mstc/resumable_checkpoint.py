"""Lightweight atomic epoch-boundary `last_resumable` checkpointing for Stage 4-5.

Strict invariants (Stage 3.5 Section 5):
1. Saved ONLY at epoch boundaries via atomic temp-file + `os.replace`.
2. Stores model, EMA weights, optimizer, scheduler, completed epoch, best validation metric,
   Python/NumPy/Torch CPU/CUDA RNG states, and lightweight sampler meta-configuration
   (`tau_short_ns`, `tau_medium_ns`, `tau_extreme_ns`, `candidate_capacity`, `scale_mode`).
3. STRICTLY FORBIDS saving `HistoryStore` tensors (e.g., `neighbor_id`, `event_id`,
   `timestamp_ns`, `direction`, `count`), because each epoch begins from `model.reset_state()`
   and saving `HistoryStore` on `CADETS_E5` would dump 22.75 GiB per checkpoint!
"""
from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch

FORBIDDEN_HISTORY_KEYS = frozenset(
    {
        "history_store",
        "history_state",
        "history_state_dict",
        "neighbor_id",
        "_neighbor_id",
        "event_id",
        "_event_id",
        "timestamp_ns",
        "_timestamp_ns",
    }
)


def _assert_no_history_tensors(obj: Any, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in FORBIDDEN_HISTORY_KEYS or "history_store" in ks.lower():
                raise ValueError(
                    f"Forbidden HistoryStore state detected in resumable checkpoint at {prefix}.{ks}"
                )
            _assert_no_history_tensors(v, f"{prefix}.{ks}" if prefix else ks)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda_all" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def save_last_resumable_atomic(
    path: Path | str,
    *,
    epoch: int,
    model_state_dict: Mapping[str, Any],
    ema_state_dict: Mapping[str, Any] | None,
    optimizer_state_dict: Mapping[str, Any],
    scheduler_state_dict: Mapping[str, Any] | None,
    best_val_metric: float,
    best_epoch: int,
    sampler_meta: Mapping[str, Any],
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write lightweight epoch-boundary `last_resumable.pt` without HistoryStore tensors."""
    payload: dict[str, Any] = {
        "schema": "mstc_phase2b_last_resumable_v1",
        "completed_epoch": int(epoch),
        "model_state_dict": dict(model_state_dict),
        "ema_state_dict": dict(ema_state_dict) if ema_state_dict is not None else None,
        "optimizer_state_dict": dict(optimizer_state_dict),
        "scheduler_state_dict": dict(scheduler_state_dict) if scheduler_state_dict is not None else None,
        "best_val_metric": float(best_val_metric),
        "best_epoch": int(best_epoch),
        "rng_state": capture_rng_state(),
        "sampler_meta": dict(sampler_meta),
        "extra_meta": dict(extra_meta) if extra_meta is not None else {},
    }
    _assert_no_history_tensors(payload)

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, dest)
    return dest


def load_last_resumable(path: Path | str, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    dest = Path(path)
    payload = torch.load(dest, map_location=map_location, weights_only=False)
    if payload.get("schema") != "mstc_phase2b_last_resumable_v1":
        raise ValueError(f"Unexpected checkpoint schema: {payload.get('schema')!r}")
    _assert_no_history_tensors(payload)
    return payload
