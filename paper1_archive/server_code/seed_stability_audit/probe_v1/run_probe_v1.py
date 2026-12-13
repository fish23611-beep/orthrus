#!/usr/bin/env python3
"""Isolated Path C Stability Probe Runner (Stages 1 & 2, Strictly Zero GT Access).

Stage 1 (`train`):
  - Strictly ZERO TEST access (`assert not history.test_opened`).
  - Deterministic TRAIN-only SemanticPrototypeClusterer (random_state=0, n_init=10).
  - Training-only type_label_smoothing=1e-4; eval/VAL/TEST strictly unsmoothed (0.0).
  - Online EMA (decay=0.995) updated after every optimizer step on learnable parameters.
  - Saves both raw and EMA checkpoints at every epoch 1..8.
  - Evaluates EMA weights on VAL at batch_size=2048 (unsmoothed loss_type) and selects
    best_checkpoint_ema.pt via pre-registered quantitative tail-aware J_val(ep).
  - Writes SHA-256 frozen_val_manifest.json.

Stage 2 (`freeze_predictions`):
  - Verifies Stage 1 SHA-256 manifest.
  - Runs VAL (bs=2048) & TEST (bs=2048) forward inference (unsmoothed loss_type) for
    best_checkpoint_ema + pre-registered diagnostic controls (ep04/06/08_ema, best_ep_raw, ep08_raw).
  - Fits frozen Plan A CoAnomalyDetector on TRAIN+VAL (and TRAIN+VAL1 for VAL 50/50)
    and freezes ALL continuous scores and binary predictions y_hat across the 4 pre-registered
    gates to disk BEFORE any ground-truth file is ever opened (`ground_truth_opened: false`).

NEVER touches or modifies `/home/yby/mstc/code/orthrus-next/` or any existing frozen artifact.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import importlib.util
import json
import pickle
import random
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch
import torch.nn.functional as F

PROBE_DIR = Path(__file__).resolve().parent
SPEC_PATH = PROBE_DIR / "PROBE_FROZEN_SPEC.json"
ORTHRUS_NEXT = Path("/home/yby/mstc/code/orthrus-next")
AUDIT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")

if str(ORTHRUS_NEXT / "src") not in sys.path:
    sys.path.insert(0, str(ORTHRUS_NEXT / "src"))
if str(ORTHRUS_NEXT) not in sys.path:
    sys.path.insert(0, str(ORTHRUS_NEXT))

# Point ROOT_GROUND_TRUTH_DIR in memory to read-only orthrus checkout so config_for() resolves
# without modifying orthrus-next. Note: Stages 1 & 2 NEVER read any ground-truth label file.
import config as orthrus_config

orthrus_config.ROOT_GROUND_TRUTH_DIR = "/home/yby/mstc/code/orthrus/Ground_Truth/darpa/"

# Load reusable components from orthrus-next runner (note: sets torch num_threads on import)
_runner_spec = importlib.util.spec_from_file_location(
    "orthrus_next_phase2_runner",
    ORTHRUS_NEXT / "scripts" / "run_mstc_phase2_semantic.py",
)
assert _runner_spec is not None and _runner_spec.loader is not None
_runner = importlib.util.module_from_spec(_runner_spec)
_runner_spec.loader.exec_module(_runner)

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
)
from mstc.phase2_semantic import (
    NUM_NODE_TYPES,
    Phase2FastHistory,
    SemanticPrototypeClusterer,
    compute_smoothed_triplet_weights,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def configure_determinism(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def fit_deterministic_clusterer(
    train_node_ids: np.ndarray,
    node_features: np.ndarray,
    node_types: np.ndarray,
    *,
    clusters_per_type: dict[int, int],
    batch_size: int = 4096,
    random_state: int = 0,
    n_init: int = 10,
    use_w2v_slice_only: bool = True,
) -> SemanticPrototypeClusterer:
    """Fit per-type MiniBatchKMeans centroids strictly on TRAIN unique nodes with fixed seed & n_init."""
    uniq_train = np.unique(np.asarray(train_node_ids, dtype=np.int64))
    if uniq_train.size == 0:
        raise ValueError("Empty train_node_ids")

    cl = SemanticPrototypeClusterer(
        clusters_per_type=clusters_per_type,
        batch_size=int(batch_size),
        random_state=int(random_state),
        use_w2v_slice_only=bool(use_w2v_slice_only),
    )
    vecs_all = cl._extract_vectors(node_features)
    train_vecs = vecs_all[uniq_train]
    train_types = np.asarray(node_types, dtype=np.int64)[uniq_train]

    offset = 0
    cl.centers.clear()
    cl.type_offsets.clear()
    cl.type_counts.clear()
    cl.fit_counts.clear()

    for nt in range(NUM_NODE_TYPES):
        requested_k = int(cl.clusters_per_type.get(nt, 64))
        sub = train_vecs[train_types == nt]
        cl.fit_counts[nt] = int(sub.shape[0])
        if sub.shape[0] == 0:
            k = 1
            centers = np.zeros((1, vecs_all.shape[1]), dtype=np.float32)
        else:
            k = max(1, min(requested_k, int(sub.shape[0])))
            if k == int(sub.shape[0]):
                centers = sub.copy()
            else:
                km = MiniBatchKMeans(
                    n_clusters=k,
                    batch_size=max(k, min(cl.batch_size, int(sub.shape[0]))),
                    random_state=int(random_state) + nt,
                    n_init=int(n_init),
                )
                km.fit(sub)
                centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        cl.centers[nt] = centers
        cl.type_offsets[nt] = offset
        cl.type_counts[nt] = k
        offset += k

    cl.total_clusters = offset
    cl.fitted = True
    return cl


def build_probe_cfg(spec: dict[str, Any], out_dir: Path, epochs_override: int | None = None):
    tr = spec["training"]
    ep = int(epochs_override if epochs_override is not None else tr["num_epochs"])
    cfg = _runner.load_phase2_cfg(
        spec["dataset"],
        out_dir,
        overlay_path=Path(tr["base_overlay_read_only"]),
        epochs=ep,
        batch_size=int(tr["train_batch_size"]),
        lr=float(tr["lr"]),
    )
    cfg = cfg.clone()
    cfg.defrost()
    cfg.detection.gnn_training.num_epochs = ep
    cfg.detection.gnn_training.lr = float(tr["lr"])
    cfg.detection.gnn_training.lr_min = float(tr["lr_min"])
    cfg.detection.gnn_training.lr_scheduler = str(tr["lr_scheduler"])
    cfg.detection.gnn_training.weight_decay = float(tr["weight_decay"])
    cfg.phase2_semantic.type_label_smoothing = float(tr["type_label_smoothing_train"])
    cfg.phase2_semantic.semantic_weight = float(tr["semantic_weight"])
    cfg.phase2_semantic.label_smoothing = float(tr["label_smoothing_semantic_train"])
    cfg.experiment_identity.semantics_version = str(spec["spec_version"])
    cfg.freeze()
    return cfg


def make_plan_a_detector(spec: dict[str, Any]) -> CoAnomalyDetector:
    p = spec["co_anomaly_detector_plan_a_params"]
    return CoAnomalyDetector(
        beta=float(p["beta"]),
        window_seconds=float(p["window_seconds"]),
        time_unit=str(p["time_unit"]),
        q_ev=float(p["q_ev"]),
        threshold_mode=str(p["threshold_mode"]),
        val_events_per_hour=float(p["val_events_per_hour"]),
        hub_train_count_threshold=int(p["hub_train_count_threshold"]),
        hub_degree_threshold=int(p["hub_degree_threshold"]),
        min_unique_edges=int(p["min_unique_edges"]),
        min_active_nodes=int(p["min_active_nodes"]),
        topk=int(p["topk"]),
        use_asym_attr=bool(p["use_asym_attr"]),
        use_co_subgraph=bool(p["use_co_subgraph"]),
        decay_positive_only=bool(p["decay_positive_only"]),
        use_template_dedup=bool(p["use_template_dedup"]),
        energy_mode=str(p["energy_mode"]),
        energy_top_m=int(p["energy_top_m"]),
        energy_eta=float(p["energy_eta"]),
        energy_c_max=int(p["energy_c_max"]),
        enable_causal_bridge=bool(p["enable_causal_bridge"]),
        edge_familiarity_damping=bool(p["edge_familiarity_damping"]),
        bridge_max_deg=int(p["bridge_max_deg"]),
        bridge_subject_or_unseen_only=bool(p["bridge_subject_or_unseen_only"]),
        max_component_span_sec=float(p["max_component_span_sec"]),
        subgraph_gating_mode=str(p["subgraph_gating_mode"]),
        peak_anchor_alpha=float(p["peak_anchor_alpha"]),
        random_state=int(p["random_state"]),
    )


def compute_val_asym_node_max(
    det: CoAnomalyDetector,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_scores: np.ndarray,
    val_uniq: np.ndarray,
    node_types: np.ndarray,
    val_node_tpls: dict[int, str],
) -> np.ndarray:
    """Strictly VAL-only AsymAttr node-max scores using TRAIN familiarity already fitted on `det`."""
    val_gamma, _ = det.compute_node_gamma_and_train_counts(val_uniq, node_types, val_node_tpls)
    g_src, g_dst = det._map_per_node_to_endpoints(val_src, val_dst, val_uniq, val_gamma)
    agg = aggregate_attributed_node_scores(
        val_src,
        val_dst,
        val_scores,
        g_src,
        g_dst,
        topk=det.topk,
        decay_positive_only=det.decay_positive_only,
    )
    return agg["node_max"]


def compute_four_gate_thresholds(val_node_max_asym: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """Compute the 4 pre-registered unified thresholds strictly from VAL AsymAttr node-max scores."""
    s_desc = np.sort(np.asarray(val_node_max_asym, dtype=np.float64))[::-1]
    t1 = float(s_desc[0])
    t2 = float(s_desc[1]) if s_desc.size >= 2 else t1
    t3 = float(s_desc[2]) if s_desc.size >= 3 else t2
    mean13 = float(np.mean(s_desc[: min(3, s_desc.size)]))
    tail_stats = {
        "n_val_nodes": int(s_desc.size),
        "val_top1_asym": t1,
        "val_top2_asym": t2,
        "val_top3_asym": t3,
        "val_mean_top1_3_asym": mean13,
        "val_q99_9_asym": float(np.quantile(s_desc, 0.999)),
        "val_q99_99_asym": float(np.quantile(s_desc, 0.9999)),
        "tail_ratio_top1_over_top2": float(t1 / max(t2, 1e-6)),
    }
    thresholds = {
        "G1_val_max_1.00": 1.00 * t1,
        "G2_val_top2_1.00": 1.00 * t2,
        "G3_val_top2_1.05": 1.05 * t2,
        "G4_mean_top1_3_1.05": 1.05 * mean13,
    }
    return thresholds, tail_stats


def apply_peak_threshold_to_subgraphs(
    out_detect: dict[str, Any],
    tau_high: float,
) -> tuple[np.ndarray, int]:
    """Identical peak-anchor gating semantics to CoAnomalyDetector."""
    node_ids = out_detect["node_ids"]
    n_nodes = int(node_ids.size)
    y_hat = np.zeros(n_nodes, dtype=np.int8)
    if n_nodes == 0:
        return y_hat, 0

    min_id = int(node_ids[0])
    max_id = int(node_ids[-1])
    use_dense = min_id >= 0 and max_id < 10_000_000
    if use_dense:
        dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
        dense_pos[node_ids] = np.arange(n_nodes, dtype=np.int64)
    else:
        node_idx_map = {int(nid): i for i, nid in enumerate(node_ids.tolist())}

    n_alert_sg = 0
    for sg in out_detect["subgraphs"]:
        if float(sg["max_active_node_score"]) > float(tau_high):
            n_alert_sg += 1
            act = np.asarray(sg["active_nodes"], dtype=np.int64)
            pos = (
                dense_pos[act]
                if use_dense
                else np.array([node_idx_map[int(w)] for w in sg["active_nodes"]], dtype=np.int64)
            )
            y_hat[pos] = 1
    return y_hat, n_alert_sg


def verify_unsmoothed_eval_contract(model: torch.nn.Module, history: Phase2FastHistory) -> float:
    """Explicitly assert that eval/inference loss_type is strictly unsmoothed exact NLL."""
    model.eval()
    model.reset_state()
    batch = next(history.batches("val", batch_size=256, allow_test=False))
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
    if max_diff > 1e-5:
        raise AssertionError(f"Eval loss_type is NOT unsmoothed NLL! max_diff={max_diff}")
    model.reset_state()
    return max_diff


def run_stage1_train(
    *,
    spec: dict[str, Any],
    seed: int,
    out_dir: Path,
    device: torch.device,
    epochs_override: int | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
) -> dict[str, Any]:
    t0 = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(spec["isolation"]["features_cache_read_only"])
    meta_dir = Path(spec["isolation"]["metadata_dir_read_only"])
    tr_spec = spec["training"]
    cl_spec = spec["deterministic_prototype_clustering"]
    ema_spec = spec["ema"]
    sel_spec = spec["checkpoint_selection_val_only"]

    cfg = build_probe_cfg(spec, out_dir, epochs_override=epochs_override)
    eff_epochs = int(cfg.detection.gnn_training.num_epochs)
    train_bs = int(tr_spec["train_batch_size"])
    val_bs = int(tr_spec["val_infer_batch_size"])
    ema_decay = float(ema_spec["decay"])
    r0 = float(sel_spec["constants"]["r0"])
    lambda_tail = float(sel_spec["constants"]["lambda_tail"])
    cand_epochs = set(int(e) for e in sel_spec["candidate_epochs"] if int(e) <= eff_epochs)
    if not cand_epochs:
        cand_epochs = {eff_epochs}

    # 1. Load TRAIN/VAL static data ONLY (zero TEST access!)
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"][:train_limit] if train_limit is not None else tr["src"]
        tr_dst = tr["dst"][:train_limit] if train_limit is not None else tr["dst"]
        tr_st = tr["src_type"][:train_limit] if train_limit is not None else tr["src_type"]
        tr_rel = tr["edge_type_index"][:train_limit] if train_limit is not None else tr["edge_type_index"]
        tr_dt = tr["dst_type"][:train_limit] if train_limit is not None else tr["dst_type"]
    with np.load(cache_dir / "compact_val.npz") as va:
        va_src = va["src"][:val_limit] if val_limit is not None else va["src"]
        va_dst = va["dst"][:val_limit] if val_limit is not None else va["dst"]

    # 2. Compute TRAIN-only triplet weights & deterministic TRAIN-only prototype clusterer
    p2 = cfg.phase2_semantic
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
    clusterer = fit_deterministic_clusterer(
        train_unique_nodes,
        node_features,
        node_types,
        clusters_per_type={
            0: int(cl_spec["clusters_per_type"]["subject"]),
            1: int(cl_spec["clusters_per_type"]["file"]),
            2: int(cl_spec["clusters_per_type"]["netflow"]),
        },
        batch_size=int(cl_spec["batch_size"]),
        random_state=int(cl_spec["fixed_random_state"]),
        n_init=int(cl_spec["n_init"]),
        use_w2v_slice_only=bool(cl_spec["use_w2v_slice_only"]),
    )
    clusters = clusterer.assign(node_features, node_types)

    clusterer_path = out_dir / "clusterer.json"
    _write_json(clusterer_path, clusterer.to_dict())
    weights_path = out_dir / "triplet_weights.npy"
    np.save(weights_path, triplet_weights)
    np.save(out_dir / "triplet_counts.npy", triplet_counts)

    # 3. Pre-fit TRAIN-only familiarity detector & VAL node templates for pure-VAL J_val(ep)
    with (meta_dir / "nodeid2msg.pkl").open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    val_unique_nodes = np.unique(np.concatenate((va_src, va_dst)))
    tr_val_tpls = build_node_templates_for_ids(
        np.unique(np.concatenate((train_unique_nodes, val_unique_nodes))),
        node_types,
        nodeid2msg,
    )
    del nodeid2msg
    val_det = make_plan_a_detector(spec)
    val_det.fit_train_familiarity(tr_src, tr_dst, node_types, tr_val_tpls)

    # 4. Seed RNG AFTER deterministic preprocessing so model init + dropout depend cleanly on `seed`
    configure_determinism(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    history = Phase2FastHistory(
        cache_dir,
        clusters,
        device,
        train_limit=train_limit,
        val_limit=val_limit,
    )
    model = _runner.build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)
    assert abs(float(model.type_label_smoothing) - float(tr_spec["type_label_smoothing_train"])) < 1e-12

    # Verify eval unsmoothed contract before training starts
    unsmoothed_diff = verify_unsmoothed_eval_contract(model, history)
    print(
        f"[Probe Stage1 seed={seed} dev={device}] Unsmoothed eval NLL verified (max_diff={unsmoothed_diff:.2e}), "
        f"train_ls={model.type_label_smoothing:.1e}, ema_decay={ema_decay}, val_bs={val_bs}",
        flush=True,
    )

    # Initialize EMA parameters immediately prior to Epoch 1 Step 1
    named_params = list(model.named_parameters())
    ema_params: dict[str, torch.Tensor] = {name: p.detach().clone() for name, p in named_params}
    ema_list = [ema_params[name] for name, _ in named_params]
    param_list = [p for _, p in named_params]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.detection.gnn_training.lr),
        weight_decay=float(cfg.detection.gnn_training.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, eff_epochs),
        eta_min=float(cfg.detection.gnn_training.lr_min),
    )

    best_key: tuple[float, float, int] | None = None
    best_epoch = -1
    best_ckpt_path = out_dir / "best_checkpoint_ema.pt"
    best_val_raw: dict[str, np.ndarray] | None = None
    epochs_history: list[dict[str, Any]] = []
    train_n = history.split_size("train")
    ema_steps_total = 0

    for ep in range(1, eff_epochs + 1):
        model.reset_state()
        model.train()
        ep_t0 = perf_counter()
        ep_lr = float(optimizer.param_groups[0]["lr"])
        loss_sum = type_sum = sem_sum = fwd_sum = score_sum = 0.0
        seen = 0

        for batch_idx, batch in enumerate(history.batches("train", batch_size=train_bs, allow_test=False), 1):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch, history, inference=False, update_history=True)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {ep}, seen={seen}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_spec["grad_clip_norm"]))
            optimizer.step()

            # Online EMA update immediately after every optimizer.step()
            with torch.no_grad():
                one_minus = 1.0 - ema_decay
                for ep_t, p_t in zip(ema_list, param_list):
                    ep_t.mul_(ema_decay).add_(p_t.detach(), alpha=one_minus)
            ema_steps_total += 1

            k = batch.num_events
            seen += k
            loss_sum += float(loss.detach()) * k
            type_sum += float(out["loss_type"].detach()) * k
            sem_sum += float(out["loss_semantic"].detach()) * k
            fwd_sum += float(out["loss_fwd"].detach()) * k
            score_sum += float(out["score_phase2"].detach()) * k
            if batch_idx % 2000 == 0:
                elapsed = max(perf_counter() - ep_t0, 1e-6)
                print(
                    f"  [S{seed} Ep {ep}/{eff_epochs} lr={ep_lr:.2e} step {batch_idx}] "
                    f"seen={seen:,}/{train_n:,} ({100.0*seen/max(train_n,1):.1f}%) "
                    f"ev/s={seen/elapsed:.1f} avg_lt={type_sum/seen:.4f} avg_fwd={fwd_sum/seen:.4f}",
                    flush=True,
                )

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = perf_counter() - ep_t0

        # Snapshot live raw weights & build EMA state dict (preserving constant buffers)
        raw_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema_state_cpu = dict(raw_state_cpu)
        for name, ema_t in ema_params.items():
            ema_state_cpu[name] = ema_t.detach().cpu().clone()

        # Save raw checkpoint
        raw_ckpt_path = ckpt_dir / f"epoch_{ep:03d}_raw.pt"
        torch.save(
            {
                "epoch": ep,
                "weight_source": "raw",
                "seed": seed,
                "ema_steps_total": ema_steps_total,
                "model_state_dict": raw_state_cpu,
            },
            raw_ckpt_path,
        )

        # Load EMA weights temporarily for formal VAL inference (post-TRAIN causal history intact)
        model.load_state_dict(ema_state_cpu, strict=True)
        val_t0 = perf_counter()
        val_raw = _runner._run_split_inference(model, history, "val", batch_size=val_bs, allow_test=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_sec = perf_counter() - val_t0

        # Restore live raw weights immediately before next epoch
        model.load_state_dict(raw_state_cpu, strict=True)

        assert not history.test_opened, "SECURITY VIOLATION: TEST opened during Stage 1!"
        val_lt_arr = val_raw["loss_type"]
        if not np.all(np.isfinite(val_lt_arr)):
            raise FloatingPointError(f"Non-finite VAL loss_type at epoch {ep}")

        val_lt = float(val_lt_arr.mean())
        val_sem = float(val_raw["loss_semantic"].mean())
        val_fwd = float(val_raw["loss_fwd"].mean())
        val_p2 = float(val_raw["score_phase2"].mean())

        # Pure-VAL AsymAttr tail stats & quantitative J_val(ep)
        val_node_max = compute_val_asym_node_max(
            val_det,
            val_raw["srcnode"],
            val_raw["dstnode"],
            val_lt_arr.astype(np.float64),
            val_unique_nodes,
            node_types,
            tr_val_tpls,
        )
        val_gates, val_tail = compute_four_gate_thresholds(val_node_max)
        tail_ratio = float(val_tail["tail_ratio_top1_over_top2"])
        tail_excess = max(0.0, tail_ratio - r0)
        j_val = float(val_lt * (1.0 + lambda_tail * tail_excess))

        # Save EMA checkpoint with pure-VAL metrics
        ema_ckpt_path = ckpt_dir / f"epoch_{ep:03d}_ema.pt"
        torch.save(
            {
                "epoch": ep,
                "weight_source": "ema",
                "seed": seed,
                "ema_decay": ema_decay,
                "ema_steps_total": ema_steps_total,
                "model_state_dict": ema_state_cpu,
                "val_loss_type": val_lt,
                "val_loss_semantic": val_sem,
                "val_loss_fwd": val_fwd,
                "val_score_phase2": val_p2,
                "val_tail_stats": val_tail,
                "j_val": j_val,
            },
            ema_ckpt_path,
        )

        rec = {
            "epoch": ep,
            "lr": ep_lr,
            "ema_steps_total": ema_steps_total,
            "train_events": seen,
            "train_seconds": round(train_sec, 3),
            "train_events_per_sec": round(seen / max(train_sec, 1e-6), 2),
            "val_events": int(len(val_lt_arr)),
            "val_seconds": round(val_sec, 3),
            "val_events_per_sec": round(len(val_lt_arr) / max(val_sec, 1e-6), 2),
            "train_weighted_loss": loss_sum / max(seen, 1),
            "train_loss_type": type_sum / max(seen, 1),
            "train_loss_semantic": sem_sum / max(seen, 1),
            "val_loss_type_ema": val_lt,
            "val_loss_semantic_ema": val_sem,
            "val_loss_fwd_ema": val_fwd,
            "val_score_phase2_ema": val_p2,
            "val_tail_stats_ema": val_tail,
            "val_gate_thresholds_ema": val_gates,
            "j_val": j_val,
            "eligible_for_selection": ep in cand_epochs,
            **_runner._device_memory_stats(device),
        }
        epochs_history.append(rec)

        selected_flag = ""
        if ep in cand_epochs:
            # Tie-break: if |J1 - J2| <= 1e-9 prefer smaller tail_ratio, then larger epoch
            is_better = False
            if best_key is None:
                is_better = True
            else:
                prev_j, prev_tr, prev_neg_ep = best_key
                if j_val < prev_j - 1e-9:
                    is_better = True
                elif abs(j_val - prev_j) <= 1e-9 and (tail_ratio, -ep) < (prev_tr, prev_neg_ep):
                    is_better = True
            if is_better:
                best_key = (j_val, tail_ratio, -ep)
                best_epoch = ep
                best_val_raw = val_raw
                torch.save(torch.load(ema_ckpt_path, map_location="cpu", weights_only=False), best_ckpt_path)
                selected_flag = " <-- NEW BEST EMA"

        print(
            f"[S{seed} Ep {ep}/{eff_epochs} lr={ep_lr:.2e}] train={train_sec:.1f}s ({rec['train_events_per_sec']:.0f} ev/s) | "
            f"val_ema={val_sec:.1f}s | val_lt={val_lt:.6f} val_sem={val_sem:.4f} | "
            f"v1={val_tail['val_top1_asym']:.3f} v2={val_tail['val_top2_asym']:.3f} "
            f"ratio={tail_ratio:.4f} J_val={j_val:.6f}{selected_flag}",
            flush=True,
        )

    assert best_val_raw is not None and best_epoch > 0
    assert not history.test_opened, "SECURITY VIOLATION: TEST split opened before VAL freeze!"

    frozen_dir = out_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    val_raw_path = frozen_dir / "normal_val_raw.npz"
    np.savez(val_raw_path, **best_val_raw)

    best_rec = [r for r in epochs_history if r["epoch"] == best_epoch][0]
    manifest = {
        "stage": "STAGE1_FROZEN_NORMAL_VAL",
        "spec_version": spec["spec_version"],
        "spec_sha256": _sha256_file(SPEC_PATH),
        "dataset": spec["dataset"],
        "seed": int(seed),
        "cache_dir": str(cache_dir),
        "test_read": False,
        "ground_truth_opened": False,
        "best_epoch": int(best_epoch),
        "best_weight_source": "ema",
        "best_j_val": float(best_rec["j_val"]),
        "best_val_tail_stats": best_rec["val_tail_stats_ema"],
        "best_val_gate_thresholds": best_rec["val_gate_thresholds_ema"],
        "unsmoothed_eval_check_max_diff": float(unsmoothed_diff),
        "best_checkpoint": str(best_ckpt_path),
        "clusterer_path": str(clusterer_path),
        "triplet_weights_path": str(weights_path),
        "normal_val_raw_path": str(val_raw_path),
        "val_events": int(len(best_val_raw["loss_type"])),
        "epochs_history": epochs_history,
        "total_wall_seconds": round(perf_counter() - t0, 3),
        "memory_stats": _runner._device_memory_stats(device),
        "sha256": {
            "best_checkpoint": _sha256_file(best_ckpt_path),
            "clusterer": _sha256_file(clusterer_path),
            "triplet_weights": _sha256_file(weights_path),
            "normal_val_raw": _sha256_file(val_raw_path),
        },
    }
    _write_json(out_dir / "frozen_val_manifest.json", manifest)
    print(
        f"[Probe Stage1 DONE seed={seed}] best_epoch={best_epoch} (EMA), "
        f"J_val={best_rec['j_val']:.6f}, clusterer_sha256={manifest['sha256']['clusterer'][:12]}, "
        f"wall={manifest['total_wall_seconds']/60:.1f} min",
        flush=True,
    )
    del model, history, best_val_raw
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def run_stage2_freeze_predictions(
    *,
    spec: dict[str, Any],
    seed: int,
    out_dir: Path,
    device: torch.device,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
) -> dict[str, Any]:
    """Stage 2: Freeze VAL/TEST scores & 4-gate binary predictions y_hat with ZERO GT access."""
    t0 = perf_counter()
    mf_path = out_dir / "frozen_val_manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    if manifest.get("test_read") is not False or manifest.get("ground_truth_opened") is not False:
        raise ValueError("Invalid Stage 1 frozen_val_manifest.json contract")

    # Verify Stage 1 SHA-256 checksums before touching TEST
    for key, pkey in (
        ("best_checkpoint", "best_checkpoint"),
        ("clusterer", "clusterer_path"),
        ("triplet_weights", "triplet_weights_path"),
        ("normal_val_raw", "normal_val_raw_path"),
    ):
        actual = _sha256_file(Path(manifest[pkey]))
        if actual != manifest["sha256"][key]:
            raise ValueError(f"SHA-256 mismatch for {key}: {actual} != {manifest['sha256'][key]}")

    cache_dir = Path(manifest["cache_dir"])
    meta_dir = Path(spec["isolation"]["metadata_dir_read_only"])
    tr_spec = spec["training"]
    val_bs = int(tr_spec["val_infer_batch_size"])
    test_bs = int(tr_spec["test_infer_batch_size"])
    replay_bs = int(tr_spec["replay_commit_batch_size"])
    best_ep = int(manifest["best_epoch"])
    eff_epochs = len(manifest["epochs_history"])

    # Load static arrays & timestamps (ZERO ground-truth files!)
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"][:train_limit] if train_limit is not None else tr["src"]
        tr_dst = tr["dst"][:train_limit] if train_limit is not None else tr["dst"]
    with np.load(cache_dir / "compact_val.npz") as va:
        va_src = va["src"][:val_limit] if val_limit is not None else va["src"]
        va_dst = va["dst"][:val_limit] if val_limit is not None else va["dst"]
        va_t = va["t"][:val_limit] if val_limit is not None else va["t"]
    with np.load(cache_dir / "compact_test.npz") as te:
        te_src = te["src"][:test_limit] if test_limit is not None else te["src"]
        te_dst = te["dst"][:test_limit] if test_limit is not None else te["dst"]
        te_t = te["t"][:test_limit] if test_limit is not None else te["t"]

    with (meta_dir / "nodeid2msg.pkl").open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    all_used_nodes = np.unique(np.concatenate((tr_src, tr_dst, va_src, va_dst, te_src, te_dst)))
    node_tpls = build_node_templates_for_ids(all_used_nodes, node_types, nodeid2msg)
    del nodeid2msg

    # Pre-fit TRAIN familiarity once (copied cleanly per detector instance)
    base_det = make_plan_a_detector(spec)
    base_det.fit_train_familiarity(tr_src, tr_dst, node_types, node_tpls)
    train_tpl_counts = dict(base_det.train_template_counts_)
    train_events_count = int(base_det.train_events_count_)

    val_uniq = np.unique(np.concatenate((va_src, va_dst)))
    n_val = int(va_src.size)
    mid = n_val // 2
    v1_src, v1_dst, v1_t = va_src[:mid], va_dst[:mid], va_t[:mid]
    v2_src, v2_dst, v2_t = va_src[mid:], va_dst[mid:], va_t[mid:]
    v1_uniq = np.unique(np.concatenate((v1_src, v1_dst)))

    # Load frozen clusterer & triplet weights
    clusterer = SemanticPrototypeClusterer.from_dict(
        json.loads(Path(manifest["clusterer_path"]).read_text(encoding="utf-8"))
    )
    clusters = clusterer.assign(node_features, node_types)
    triplet_weights = np.load(manifest["triplet_weights_path"])

    cfg = build_probe_cfg(spec, out_dir, epochs_override=eff_epochs)
    history = Phase2FastHistory(
        cache_dir,
        clusters,
        device,
        train_limit=train_limit,
        val_limit=val_limit,
        test_limit=test_limit,
    )
    model = _runner.build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)

    # Assemble pre-registered checkpoints (formal primary + diagnostic controls)
    ckpt_dir = out_dir / "checkpoints"
    targets: list[tuple[str, Path, bool, int, str]] = [
        ("best_ema", Path(manifest["best_checkpoint"]), True, best_ep, "ema"),
    ]
    diag_specs = [
        ("ep04_ema", 4, "ema"),
        ("ep06_ema", 6, "ema"),
        ("ep08_ema", 8, "ema"),
        ("best_ep_raw", best_ep, "raw"),
        ("ep08_raw", 8, "raw"),
    ]
    for label, ep_num, wsrc in diag_specs:
        if ep_num <= eff_epochs:
            p = ckpt_dir / f"epoch_{ep_num:03d}_{wsrc}.pt"
            if p.exists():
                targets.append((label, p, False, ep_num, wsrc))

    pred_dir = out_dir / "frozen_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Cache already-evaluated physical checkpoints to avoid redundant GPU runs when best_ep in {4,6,8}
    computed_by_ckpt_key: dict[tuple[int, str], dict[str, Any]] = {}
    entries: dict[str, Any] = {}
    sha_map: dict[str, str] = {}

    with np.load(manifest["normal_val_raw_path"]) as vnpz:
        saved_best_val_lt = vnpz["loss_type"].copy()

    for label, ckpt_path, is_formal, ep_num, wsrc in targets:
        ck_key = (ep_num, wsrc)
        if ck_key in computed_by_ckpt_key:
            ref = computed_by_ckpt_key[ck_key]
            entries[label] = {
                **ref,
                "label": label,
                "is_formal_primary": is_formal,
                "alias_of": ref["label"],
            }
            print(f"[Probe Stage2 S{seed}] {label} aliases {ref['label']} (ep={ep_num}, {wsrc})", flush=True)
            continue

        ck_t0 = perf_counter()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        # 1. VAL inference at unified bs=2048 on post-TRAIN causal history
        model.reset_state()
        _runner._replay_commit_only(model, history, ("train",), batch_size=replay_bs)
        val_raw = _runner._run_split_inference(model, history, "val", batch_size=val_bs, allow_test=False)

        replay_val_diff = None
        if is_formal:
            replay_val_diff = float(np.max(np.abs(val_raw["loss_type"] - saved_best_val_lt)))
            if replay_val_diff > 1e-4:
                raise RuntimeError(f"Post-TRAIN replay VAL mismatch for best_ema: {replay_val_diff}")

        # 2. TEST inference at unified bs=2048 on post-TRAIN+VAL causal history
        model.reset_state()
        _runner._replay_commit_only(model, history, ("train", "val"), batch_size=replay_bs)
        test_raw = _runner._run_split_inference(model, history, "test", batch_size=test_bs, allow_test=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        val_lt = val_raw["loss_type"].astype(np.float64)
        test_lt = test_raw["loss_type"].astype(np.float64)
        assert np.all(np.isfinite(val_lt)) and np.all(np.isfinite(test_lt)), f"Non-finite scores for {label}"
        assert np.array_equal(val_raw["srcnode"], va_src) and np.array_equal(test_raw["srcnode"], te_src)

        # Save event scores (full archive for best_ema, lightweight loss_type only for diagnostics)
        if is_formal:
            full_test_npz = eval_dir / "test_event_scores.npz"
            np.savez(full_test_npz, **test_raw)
            sha_map["best_ema_test_event_scores"] = _sha256_file(full_test_npz)
        else:
            ev_lt_path = pred_dir / f"{label}_event_loss_type.npz"
            np.savez(ev_lt_path, val_loss_type=val_raw["loss_type"], test_loss_type=test_raw["loss_type"])
            sha_map[f"{label}_event_loss_type"] = _sha256_file(ev_lt_path)

        # 3. Frozen Plan A CoAnomalyDetector on FULL VAL -> TEST (zero GT!)
        det_full = make_plan_a_detector(spec)
        det_full.train_template_counts_ = dict(train_tpl_counts)
        det_full.train_events_count_ = train_events_count
        det_full.train_fitted_ = True
        det_full.fit_val(va_src, va_dst, va_t, val_lt, node_types, node_tpls)
        out_test = det_full.detect(te_src, te_dst, te_t, test_lt, node_types, node_tpls)
        val_node_max_full = compute_val_asym_node_max(det_full, va_src, va_dst, val_lt, val_uniq, node_types, node_tpls)
        gates_full, tail_full = compute_four_gate_thresholds(val_node_max_full)

        # 4. Frozen Plan A CoAnomalyDetector on VAL1 -> VAL2 (VAL 50/50 holdout, zero GT!)
        det_v1 = make_plan_a_detector(spec)
        det_v1.train_template_counts_ = dict(train_tpl_counts)
        det_v1.train_events_count_ = train_events_count
        det_v1.train_fitted_ = True
        det_v1.fit_val(v1_src, v1_dst, v1_t, val_lt[:mid], node_types, node_tpls)
        out_v2 = det_v1.detect(v2_src, v2_dst, v2_t, val_lt[mid:], node_types, node_tpls)
        val_node_max_v1 = compute_val_asym_node_max(det_v1, v1_src, v1_dst, val_lt[:mid], v1_uniq, node_types, node_tpls)
        gates_v1, tail_v1 = compute_four_gate_thresholds(val_node_max_v1)

        # 5. Compute and FREEZE all binary predictions y_hat for all 4 gates before any GT is opened
        npz_payload: dict[str, Any] = {
            "test_node_ids": out_test["node_ids"].astype(np.int64),
            "test_node_scores": out_test["node_scores"].astype(np.float64),
            "test_node_max_asym": out_test["node_asym_max"].astype(np.float64),
            "test_node_topk_asym": out_test["node_top5_mean"].astype(np.float64),
            "val2_node_ids": out_v2["node_ids"].astype(np.int64),
        }
        gate_summary: dict[str, Any] = {}
        for gname in ("G1_val_max_1.00", "G2_val_top2_1.00", "G3_val_top2_1.05", "G4_mean_top1_3_1.05"):
            y_test, n_sg_test = apply_peak_threshold_to_subgraphs(out_test, gates_full[gname])
            y_v2, n_sg_v2 = apply_peak_threshold_to_subgraphs(out_v2, gates_v1[gname])
            if gname == "G1_val_max_1.00":
                assert np.array_equal(y_test, out_test["decisions"]["Subgraph_PeakAnchor"]["y_hat"]), (
                    "G1_val_max_1.00 mismatch vs CoAnomalyDetector native Subgraph_PeakAnchor!"
                )
                assert np.array_equal(y_v2, out_v2["decisions"]["Subgraph_PeakAnchor"]["y_hat"]), (
                    "G1_val_max_1.00 VAL 50/50 mismatch vs CoAnomalyDetector native Subgraph_PeakAnchor!"
                )
            npz_payload[f"test_y_hat_{gname}"] = y_test
            npz_payload[f"val2_y_hat_{gname}"] = y_v2
            gate_summary[gname] = {
                "tau_high_full_val": float(gates_full[gname]),
                "tau_high_val1": float(gates_v1[gname]),
                "test_n_predicted_positive_nodes": int(y_test.sum()),
                "test_n_alerted_subgraphs": int(n_sg_test),
                "val_50_50_fp_nodes": int(y_v2.sum()),
                "val_50_50_alerted_subgraphs": int(n_sg_v2),
            }

        pred_npz_path = pred_dir / f"{label}_predictions.npz"
        np.savez(pred_npz_path, **npz_payload)
        sha_map[f"{label}_predictions_npz"] = _sha256_file(pred_npz_path)

        # Freeze subgraph list (label-free!)
        sg_list = []
        for sg in out_test["subgraphs"]:
            sg_list.append(
                {
                    "max_active_node_score": float(sg["max_active_node_score"]),
                    "energy": float(sg["energy"]),
                    "n_unique_edges": int(sg["n_unique_edges"]),
                    "n_active_nodes": int(len(sg["active_nodes"])),
                    "active_nodes": [int(x) for x in sg["active_nodes"]],
                }
            )
        sg_list.sort(key=lambda d: (-d["max_active_node_score"], -d["energy"], tuple(d["active_nodes"])))
        sg_json_path = pred_dir / f"{label}_subgraphs.json"
        _write_json(
            sg_json_path,
            {
                "label": label,
                "epoch": ep_num,
                "weight_source": wsrc,
                "tau_ev_full_val": float(det_full.tau_ev_),
                "tau_ev_val1": float(det_v1.tau_ev_),
                "n_qualifying_subgraphs_test": len(sg_list),
                "n_qualifying_subgraphs_val2": len(out_v2["subgraphs"]),
                "val_tail_stats_full": tail_full,
                "val_tail_stats_val1": tail_v1,
                "gate_summary_label_free": gate_summary,
                "subgraphs_sorted_by_peak": sg_list,
            },
        )
        sha_map[f"{label}_subgraphs_json"] = _sha256_file(sg_json_path)

        elapsed = perf_counter() - ck_t0
        entry = {
            "label": label,
            "is_formal_primary": is_formal,
            "alias_of": None,
            "epoch": ep_num,
            "weight_source": wsrc,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "predictions_npz_path": str(pred_npz_path),
            "subgraphs_json_path": str(sg_json_path),
            "replay_val_max_diff_vs_stage1": replay_val_diff,
            "val_lt_mean": float(val_lt.mean()),
            "test_lt_mean": float(test_lt.mean()),
            "tau_ev_full_val": float(det_full.tau_ev_),
            "n_qualifying_subgraphs_test": len(sg_list),
            "val_tail_stats_full": tail_full,
            "gate_summary_label_free": gate_summary,
            "elapsed_seconds": round(elapsed, 2),
        }
        computed_by_ckpt_key[ck_key] = entry
        entries[label] = entry
        print(
            f"[Probe Stage2 S{seed}] Froze {label} (ep={ep_num}, {wsrc}) in {elapsed:.1f}s | "
            f"n_sg={len(sg_list)} v1={tail_full['val_top1_asym']:.3f} v2={tail_full['val_top2_asym']:.3f} | "
            f"G2_pred_pos={gate_summary['G2_val_top2_1.00']['test_n_predicted_positive_nodes']} "
            f"VAL50/50_FP(G1/G2/G3/G4)="
            f"{gate_summary['G1_val_max_1.00']['val_50_50_fp_nodes']}/"
            f"{gate_summary['G2_val_top2_1.00']['val_50_50_fp_nodes']}/"
            f"{gate_summary['G3_val_top2_1.05']['val_50_50_fp_nodes']}/"
            f"{gate_summary['G4_mean_top1_3_1.05']['val_50_50_fp_nodes']}",
            flush=True,
        )

    pred_manifest = {
        "stage": "STAGE2_FROZEN_TEST_PREDICTIONS",
        "spec_version": spec["spec_version"],
        "spec_sha256": _sha256_file(SPEC_PATH),
        "dataset": spec["dataset"],
        "seed": int(seed),
        "frozen_val_manifest_sha256": _sha256_file(mf_path),
        "ground_truth_opened": False,
        "best_epoch": best_ep,
        "checkpoints": entries,
        "sha256": sha_map,
        "total_stage2_wall_seconds": round(perf_counter() - t0, 3),
    }
    _write_json(out_dir / "frozen_test_predictions_manifest.json", pred_manifest)
    print(
        f"[Probe Stage2 DONE seed={seed}] All predictions frozen with ground_truth_opened=False "
        f"in {pred_manifest['total_stage2_wall_seconds']/60:.1f} min",
        flush=True,
    )
    return pred_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--stage", choices=("train", "freeze_predictions", "all"), default="all")
    ap.add_argument("--epochs-override", type=int, default=None, help="Smoke test only")
    ap.add_argument("--train-limit", type=int, default=None, help="Smoke test only")
    ap.add_argument("--val-limit", type=int, default=None, help="Smoke test only")
    ap.add_argument("--test-limit", type=int, default=None, help="Smoke test only")
    args = ap.parse_args()

    spec = load_spec()
    out_resolved = args.out_dir.resolve()
    allowed_root = Path(spec["isolation"]["probe_output_root"]).resolve()
    if not out_resolved.is_relative_to(allowed_root):
        raise ValueError(f"Output must live strictly under {allowed_root}, got {out_resolved}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.stage in ("train", "all"):
        run_stage1_train(
            spec=spec,
            seed=args.seed,
            out_dir=out_resolved,
            device=device,
            epochs_override=args.epochs_override,
            train_limit=args.train_limit,
            val_limit=args.val_limit,
        )
    if args.stage in ("freeze_predictions", "all"):
        run_stage2_freeze_predictions(
            spec=spec,
            seed=args.seed,
            out_dir=out_resolved,
            device=device,
            train_limit=args.train_limit,
            val_limit=val_limit if (val_limit := args.val_limit) is not None else None,
            test_limit=args.test_limit,
        )


if __name__ == "__main__":
    main()
