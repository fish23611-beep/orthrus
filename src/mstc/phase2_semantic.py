"""Phase 2 Semantic Modules (Modules 2 & 3).

Includes:
- Canonical triplet indexing (`triplet_id`, `NUM_TRIPLETS = 90`).
- Strictly TRAIN-only smoothed inverse-frequency triplet weights (`compute_smoothed_triplet_weights`).
- Strictly TRAIN-only per-node-type `MiniBatchKMeans` prototype clusterer (`SemanticPrototypeClusterer`).
- Bidirectional conditional semantic interaction novelty head (`BidirectionalSemanticHead`),
  predicting `c_dst | (h_src, r)` and `c_src | (h_dst, r)` with `-1e4` type-masked Softmax CE.
- High-throughput GPU-preloaded event/feature store (`Phase2FastHistory`) enforcing strict split
  isolation (TEST split is never opened during TRAIN/VAL replay or calibration freezing).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch
from torch import Tensor, nn
from torch.nn import functional as F

NUM_NODE_TYPES = 3
NUM_EDGE_TYPES = 10
NUM_TRIPLETS = NUM_NODE_TYPES * NUM_EDGE_TYPES * NUM_NODE_TYPES  # 90

DEFAULT_CLUSTERS_PER_TYPE = {0: 64, 1: 128, 2: 64}


def triplet_id(src_type, edge_type_index, dst_type):
    """Map (src_type in 0..2, edge_type_index in 0..9, dst_type in 0..2) -> 0..89."""
    return src_type * (NUM_NODE_TYPES * NUM_EDGE_TYPES) + dst_type * NUM_EDGE_TYPES + edge_type_index


def compute_smoothed_triplet_weights(
    src_type: np.ndarray | Sequence[int],
    edge_type_index: np.ndarray | Sequence[int],
    dst_type: np.ndarray | Sequence[int],
    *,
    power: float = 0.5,
    clip_min: float = 0.25,
    clip_max: float = 5.0,
    smoothing: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped smoothed inverse-frequency weights from TRAIN events only.

    Returns
    -------
    weights : np.ndarray of shape `(90,)` and dtype `float32`, clipped to `[clip_min, clip_max]`.
    counts : np.ndarray of shape `(90,)` and dtype `int64`, raw TRAIN triplet event counts.
    """
    st = np.asarray(src_type, dtype=np.int64)
    rel = np.asarray(edge_type_index, dtype=np.int64)
    dt = np.asarray(dst_type, dtype=np.int64)
    if st.shape != rel.shape or st.shape != dt.shape:
        raise ValueError("src_type, edge_type_index, and dst_type must have identical shape")
    if st.size == 0:
        raise ValueError("Cannot compute triplet weights on empty TRAIN split")

    tids = triplet_id(st, rel, dt)
    counts = np.bincount(tids, minlength=NUM_TRIPLETS).astype(np.int64)
    positive = counts[counts > 0]
    ref_count = float(np.median(positive)) if positive.size else 1.0

    # Smoothed inverse-frequency weight normalized relative to typical active triplet count.
    raw = np.power((ref_count + float(smoothing)) / (counts.astype(np.float64) + float(smoothing)), float(power))
    weights = np.clip(raw, float(clip_min), float(clip_max)).astype(np.float32)
    return weights, counts


class SemanticPrototypeClusterer:
    """Per-node-type MiniBatchKMeans prototype clusterer fitted strictly on TRAIN nodes."""

    def __init__(
        self,
        clusters_per_type: Mapping[int, int] | None = None,
        *,
        batch_size: int = 4096,
        random_state: int = 0,
        n_init: int = 3,
        use_w2v_slice_only: bool = True,
    ) -> None:
        cfg = dict(DEFAULT_CLUSTERS_PER_TYPE if clusters_per_type is None else clusters_per_type)
        self.clusters_per_type = {int(k): int(v) for k, v in cfg.items()}
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.n_init = int(n_init)
        self.use_w2v_slice_only = bool(use_w2v_slice_only)

        self.centers: dict[int, np.ndarray] = {}
        self.type_offsets: dict[int, int] = {}
        self.type_counts: dict[int, int] = {}
        self.total_clusters: int = 0
        self.fitted: bool = False
        self.fit_counts: dict[int, int] = {}

    def _extract_vectors(self, node_features: np.ndarray) -> np.ndarray:
        arr = np.asarray(node_features, dtype=np.float32)
        if self.use_w2v_slice_only and arr.shape[1] > 3:
            return arr[:, 3:]
        return arr

    def fit(
        self,
        train_node_ids: np.ndarray,
        node_features: np.ndarray,
        node_types: np.ndarray,
    ) -> "SemanticPrototypeClusterer":
        """Fit per-type centroids strictly on unique TRAIN nodes (`split == 0`)."""
        uniq_train = np.unique(np.asarray(train_node_ids, dtype=np.int64))
        if uniq_train.size == 0:
            raise ValueError("Cannot fit SemanticPrototypeClusterer with empty train_node_ids")

        vecs_all = self._extract_vectors(node_features)
        train_vecs = vecs_all[uniq_train]
        train_types = np.asarray(node_types, dtype=np.int64)[uniq_train]

        offset = 0
        self.centers.clear()
        self.type_offsets.clear()
        self.type_counts.clear()
        self.fit_counts.clear()

        for nt in range(NUM_NODE_TYPES):
            requested_k = int(self.clusters_per_type.get(nt, 64))
            sub = train_vecs[train_types == nt]
            self.fit_counts[nt] = int(sub.shape[0])
            if sub.shape[0] == 0:
                # Edge fallback (synthetic tests missing a node type in train): zero centroid
                k = 1
                centers = np.zeros((1, vecs_all.shape[1]), dtype=np.float32)
            else:
                # Deduplicate identical vectors before k-means only if we want, or cap k cleanly
                k = max(1, min(requested_k, int(sub.shape[0])))
                if k == int(sub.shape[0]):
                    centers = sub.copy()
                else:
                    km = MiniBatchKMeans(
                        n_clusters=k,
                        batch_size=max(k, min(self.batch_size, int(sub.shape[0]))),
                        random_state=self.random_state + nt,
                        n_init=self.n_init,
                    )
                    km.fit(sub)
                    centers = np.asarray(km.cluster_centers_, dtype=np.float32)
            self.centers[nt] = centers
            self.type_offsets[nt] = offset
            self.type_counts[nt] = k
            offset += k

        self.total_clusters = offset
        self.fitted = True
        return self

    def build_type_cluster_mask(self, device: torch.device | str = "cpu") -> Tensor:
        """Return bool tensor `[3, total_clusters]` indicating valid clusters per node type."""
        if not self.fitted:
            raise RuntimeError("Clusterer must be fitted first")
        mask = torch.zeros((NUM_NODE_TYPES, self.total_clusters), dtype=torch.bool, device=device)
        for nt in range(NUM_NODE_TYPES):
            start = self.type_offsets[nt]
            cnt = self.type_counts[nt]
            mask[nt, start : start + cnt] = True
        return mask

    def assign(self, node_features: np.ndarray, node_types: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
        """Vectorized nearest-centroid assignment returning global cluster IDs `int64[N]`."""
        if not self.fitted:
            raise RuntimeError("Clusterer must be fitted first")
        vecs = self._extract_vectors(node_features)
        nts = np.asarray(node_types, dtype=np.int64)
        out = np.empty(vecs.shape[0], dtype=np.int64)

        for nt in range(NUM_NODE_TYPES):
            idx = np.flatnonzero(nts == nt)
            if idx.size == 0:
                continue
            centers = self.centers[nt]  # [K, D]
            c_norm_sq = 0.5 * np.sum(centers * centers, axis=1, dtype=np.float32)  # [K]
            offset = self.type_offsets[nt]
            if centers.shape[0] == 1:
                out[idx] = offset
                continue
            c_t = centers.T
            for s in range(0, idx.size, chunk_size):
                sub_idx = idx[s : s + chunk_size]
                # argmin_k ||x - c_k||^2 == argmax_k (x @ c_k - 0.5 ||c_k||^2)
                scores = vecs[sub_idx] @ c_t - c_norm_sq[None, :]
                out[sub_idx] = offset + np.argmax(scores, axis=1)
        return out

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("Clusterer must be fitted before serialization")
        return {
            "version": "semantic_prototype_clusterer_v1",
            "clusters_per_type": self.clusters_per_type,
            "use_w2v_slice_only": self.use_w2v_slice_only,
            "type_offsets": {str(k): v for k, v in self.type_offsets.items()},
            "type_counts": {str(k): v for k, v in self.type_counts.items()},
            "fit_counts": {str(k): v for k, v in self.fit_counts.items()},
            "total_clusters": self.total_clusters,
            "centers": {str(k): v.tolist() for k, v in self.centers.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SemanticPrototypeClusterer":
        obj = cls(
            clusters_per_type={int(k): int(v) for k, v in data["clusters_per_type"].items()},
            use_w2v_slice_only=bool(data.get("use_w2v_slice_only", True)),
        )
        obj.type_offsets = {int(k): int(v) for k, v in data["type_offsets"].items()}
        obj.type_counts = {int(k): int(v) for k, v in data["type_counts"].items()}
        obj.fit_counts = {int(k): int(v) for k, v in data.get("fit_counts", {}).items()}
        obj.total_clusters = int(data["total_clusters"])
        obj.centers = {
            int(k): np.asarray(v, dtype=np.float32) for k, v in data["centers"].items()
        }
        obj.fitted = True
        return obj


def _masked_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    valid_mask: Tensor,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Compute per-sample CE with label smoothing restricted strictly to valid clusters."""
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(1, targets[:, None]).squeeze(1)
    ls = float(label_smoothing)
    if ls > 0.0:
        valid_f = valid_mask.to(log_probs.dtype)
        valid_log_probs = log_probs.masked_fill(~valid_mask, 0.0)
        smooth = -valid_log_probs.sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
        return (1.0 - ls) * nll + ls * smooth
    return nll


class BidirectionalSemanticHead(nn.Module):
    """Conditional semantic interaction novelty head (bidirectional or forward-only).

    Forward branch:  P(c_dst | h_src, edge_type)  over clusters valid for `dst_type`.
    Backward branch: P(c_src | h_dst, edge_type)  over clusters valid for `src_type`
                     (disabled cleanly when `bidirectional=False`).

    Critically, `fwd` logits NEVER access `h_dst` / `x_dst`, and `bwd` logits
    NEVER access `h_src` / `x_src`, preventing any cross-endpoint target shortcut.
    """

    def __init__(
        self,
        node_out_dim: int,
        num_edge_types: int,
        type_cluster_mask: Tensor,
        *,
        hidden_dim: int = 128,
        rel_emb_dim: int = 32,
        dropout: float = 0.1,
        bidirectional: bool = True,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if type_cluster_mask.ndim != 2 or type_cluster_mask.size(0) != NUM_NODE_TYPES:
            raise ValueError("type_cluster_mask must have shape (3, total_clusters)")
        ls = float(label_smoothing)
        if not (0.0 <= ls < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.node_out_dim = int(node_out_dim)
        self.num_edge_types = int(num_edge_types)
        self.total_clusters = int(type_cluster_mask.size(1))
        self.hidden_dim = int(hidden_dim)
        self.rel_emb_dim = int(rel_emb_dim)
        self.bidirectional = bool(bidirectional)
        self.label_smoothing = ls

        self.register_buffer("type_cluster_mask", type_cluster_mask.bool())

        self.fwd_rel_emb = nn.Embedding(self.num_edge_types, self.rel_emb_dim)
        self.fwd_rel_gate = nn.Embedding(self.num_edge_types, self.node_out_dim)
        self.fwd_net = nn.Sequential(
            nn.Linear(2 * self.node_out_dim + self.rel_emb_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.fwd_classifier = nn.Linear(self.hidden_dim, self.total_clusters)

        if self.bidirectional:
            self.bwd_rel_emb = nn.Embedding(self.num_edge_types, self.rel_emb_dim)
            self.bwd_rel_gate = nn.Embedding(self.num_edge_types, self.node_out_dim)
            self.bwd_net = nn.Sequential(
                nn.Linear(2 * self.node_out_dim + self.rel_emb_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
            )
            self.bwd_classifier = nn.Linear(self.hidden_dim, self.total_clusters)
        else:
            self.bwd_rel_emb = None
            self.bwd_rel_gate = None
            self.bwd_net = None
            self.bwd_classifier = None

    def forward_logits(self, h_src: Tensor, edge_type_index: Tensor, dst_type: Tensor) -> Tensor:
        r_emb = self.fwd_rel_emb(edge_type_index)
        r_gate = torch.sigmoid(self.fwd_rel_gate(edge_type_index))
        feat = torch.cat([h_src, h_src * r_gate, r_emb], dim=-1)
        logits = self.fwd_classifier(self.fwd_net(feat))
        valid_mask = self.type_cluster_mask[dst_type]
        return logits.masked_fill(~valid_mask, -1e4)

    def backward_logits(self, h_dst: Tensor, edge_type_index: Tensor, src_type: Tensor) -> Tensor:
        if not self.bidirectional:
            raise RuntimeError("backward_logits called when bidirectional=False")
        assert self.bwd_rel_emb is not None and self.bwd_rel_gate is not None
        assert self.bwd_net is not None and self.bwd_classifier is not None
        r_emb = self.bwd_rel_emb(edge_type_index)
        r_gate = torch.sigmoid(self.bwd_rel_gate(edge_type_index))
        feat = torch.cat([h_dst, h_dst * r_gate, r_emb], dim=-1)
        logits = self.bwd_classifier(self.bwd_net(feat))
        valid_mask = self.type_cluster_mask[src_type]
        return logits.masked_fill(~valid_mask, -1e4)

    def forward(
        self,
        h_src: Tensor,
        h_dst: Tensor,
        edge_type_index: Tensor,
        src_type: Tensor,
        dst_type: Tensor,
        c_src: Tensor,
        c_dst: Tensor,
        *,
        inference: bool = False,
    ) -> dict[str, Tensor]:
        # Smooth only during training; VAL/TEST report unsmoothed surprisal
        active_ls = self.label_smoothing if (self.training and not inference) else 0.0
        fwd_logits = self.forward_logits(h_src, edge_type_index, dst_type)
        fwd_valid_mask = self.type_cluster_mask[dst_type]
        loss_fwd = _masked_cross_entropy(fwd_logits, c_dst, fwd_valid_mask, active_ls)

        if self.bidirectional:
            bwd_logits = self.backward_logits(h_dst, edge_type_index, src_type)
            bwd_valid_mask = self.type_cluster_mask[src_type]
            loss_bwd = _masked_cross_entropy(bwd_logits, c_src, bwd_valid_mask, active_ls)
            loss_semantic = 0.5 * (loss_fwd + loss_bwd)
        else:
            bwd_logits = None
            loss_bwd = torch.zeros_like(loss_fwd)
            loss_semantic = loss_fwd

        out: dict[str, Tensor] = {
            "loss_semantic": loss_semantic,
            "loss_fwd": loss_fwd,
            "loss_bwd": loss_bwd,
        }
        if inference:
            # 1-based rank of true cluster inside valid type slice (1 = rank #1)
            fwd_target_logit = fwd_logits.gather(1, c_dst[:, None])
            fwd_rank = (fwd_logits > fwd_target_logit).sum(dim=1) + 1
            out["fwd_logits"] = fwd_logits
            out["fwd_rank"] = fwd_rank
            if self.bidirectional and bwd_logits is not None:
                bwd_target_logit = bwd_logits.gather(1, c_src[:, None])
                bwd_rank = (bwd_logits > bwd_target_logit).sum(dim=1) + 1
                out["bwd_logits"] = bwd_logits
                out["bwd_rank"] = bwd_rank
            else:
                out["bwd_rank"] = torch.zeros_like(fwd_rank)
        return out


@dataclass
class Phase2Batch:
    """Zero-copy GPU/CPU aligned batch yielded by `Phase2FastHistory`."""

    src: Tensor
    dst: Tensor
    t: Tensor
    src_type: Tensor
    dst_type: Tensor
    edge_type_index: Tensor
    global_event_index: Tensor
    node_features: Tensor  # Shared N x D tensor on target device
    node_clusters: Tensor  # Shared N tensor on target device
    edge_type_eye: Tensor  # Shared 10 x 10 one-hot table on target device

    @property
    def num_events(self) -> int:
        return int(self.src.numel())

    @property
    def edge_index(self) -> Tensor:
        return torch.stack((self.src, self.dst), dim=0)

    @property
    def msg(self) -> Tensor:
        # 10-dim edge type features on device; encoder skips full 272-dim msg lookup
        return self.edge_type_eye[self.edge_type_index]


class Phase2FastHistory:
    """High-throughput tensorized data source for Phase 2 training/val/test.

    Enforces split boundary isolation: `test_opened` stays `False` until
    `batches('test', allow_test=True)` is explicitly invoked.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        clusters: np.ndarray,
        device: torch.device | str,
        *,
        train_limit: int | None = None,
        val_limit: int | None = None,
        test_limit: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.device = torch.device(device)
        self.limits = {"train": train_limit, "val": val_limit, "test": test_limit}

        self.manifest = json.loads((self.cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
        self.num_nodes = int(self.manifest["num_nodes"])
        self.feature_dim = int(self.manifest["feature_dim"])

        # Preload static node tensors to target device once
        nf_np = np.load(self.cache_dir / "node_features.npy")
        nt_np = np.load(self.cache_dir / "node_types.npy")
        cl_np = np.asarray(clusters, dtype=np.int64)
        if cl_np.shape != (self.num_nodes,):
            raise ValueError(f"clusters shape {cl_np.shape} != ({self.num_nodes},)")

        self.node_features_gpu = torch.from_numpy(np.ascontiguousarray(nf_np, dtype=np.float32)).to(self.device)
        self.node_types_gpu = torch.from_numpy(np.ascontiguousarray(nt_np, dtype=np.int64)).to(self.device)
        self.node_clusters_gpu = torch.from_numpy(np.ascontiguousarray(cl_np, dtype=np.int64)).to(self.device)
        self.edge_type_eye_gpu = torch.eye(NUM_EDGE_TYPES, dtype=torch.float32, device=self.device)

        # Aliases expected by MultiScaleOrthrusEncoder._encode_scale_fast(full_data=...)
        self.node_features = self.node_features_gpu
        self.edge_type_eye = self.edge_type_eye_gpu
        self.all_edge_type_idx_gpu = torch.empty(0, dtype=torch.uint8, device=self.device)
        self.all_edge_type_idx = self.all_edge_type_idx_gpu

        self._splits_cpu: dict[str, dict[str, np.ndarray]] = {}
        self.test_opened: bool = False

        # Load only TRAIN and VAL initially; TEST stays untouched on disk during train/freeze
        self._load_split("train")
        self._load_split("val")

    def _extend_edge_type_index_buffer(self, arrays: Mapping[str, np.ndarray]) -> None:
        ev_idx = np.asarray(arrays["event_index"], dtype=np.int64)
        if ev_idx.size == 0:
            return
        max_eid = int(ev_idx.max())
        rel = np.asarray(arrays["edge_type_index"], dtype=np.uint8)
        needed = max_eid + 1
        if needed > self.all_edge_type_idx_gpu.numel():
            expanded = torch.zeros(needed, dtype=torch.uint8, device=self.device)
            if self.all_edge_type_idx_gpu.numel() > 0:
                expanded[: self.all_edge_type_idx_gpu.numel()] = self.all_edge_type_idx_gpu
            self.all_edge_type_idx_gpu = expanded
        ev_t = torch.from_numpy(np.ascontiguousarray(ev_idx, dtype=np.int64)).to(self.device)
        rel_t = torch.from_numpy(np.ascontiguousarray(rel, dtype=np.uint8)).to(self.device)
        self.all_edge_type_idx_gpu[ev_t] = rel_t
        self.all_edge_type_idx = self.all_edge_type_idx_gpu

    def _load_split(self, split: str) -> dict[str, np.ndarray]:
        if split in self._splits_cpu:
            return self._splits_cpu[split]
        if split == "test":
            self.test_opened = True
        npz_path = self.cache_dir / f"compact_{split}.npz"
        with np.load(npz_path) as data:
            arrays = {k: data[k] for k in data.files}
        limit = self.limits.get(split)
        if limit is not None:
            arrays = {k: v[: int(limit)] for k, v in arrays.items()}
        self._splits_cpu[split] = arrays
        self._extend_edge_type_index_buffer(arrays)
        return arrays

    def split_arrays(self, split: str, *, allow_test: bool = False) -> dict[str, np.ndarray]:
        if split == "test" and not allow_test:
            raise PermissionError("TEST split cannot be accessed without allow_test=True")
        return self._load_split(split)

    def split_size(self, split: str, *, allow_test: bool = False) -> int:
        return int(self.split_arrays(split, allow_test=allow_test)["src"].size)

    def batches(self, split: str, batch_size: int = 1024, *, allow_test: bool = False):
        if split == "test" and not allow_test:
            raise PermissionError("TEST split cannot be accessed without allow_test=True")
        arrs = self._load_split(split)
        n = int(arrs["src"].size)
        if n == 0:
            return
        src_t = torch.from_numpy(np.ascontiguousarray(arrs["src"], dtype=np.int64))
        dst_t = torch.from_numpy(np.ascontiguousarray(arrs["dst"], dtype=np.int64))
        t_t = torch.from_numpy(np.ascontiguousarray(arrs["t"], dtype=np.int64))
        st_t = torch.from_numpy(np.ascontiguousarray(arrs["src_type"], dtype=np.int64))
        dt_t = torch.from_numpy(np.ascontiguousarray(arrs["dst_type"], dtype=np.int64))
        rel_t = torch.from_numpy(np.ascontiguousarray(arrs["edge_type_index"], dtype=np.int64))
        gid_t = torch.from_numpy(np.ascontiguousarray(arrs["event_index"], dtype=np.int64))

        for start in range(0, n, int(batch_size)):
            end = min(n, start + int(batch_size))
            yield Phase2Batch(
                src=src_t[start:end],
                dst=dst_t[start:end],
                t=t_t[start:end],
                src_type=st_t[start:end],
                dst_type=dt_t[start:end],
                edge_type_index=rel_t[start:end],
                global_event_index=gid_t[start:end],
                node_features=self.node_features_gpu,
                node_clusters=self.node_clusters_gpu,
                edge_type_eye=self.edge_type_eye_gpu,
            )

    def identity(self) -> dict[str, Any]:
        return {
            "version": self.manifest["version"],
            "dataset": self.manifest["dataset"],
            "num_nodes": self.num_nodes,
            "feature_dim": self.feature_dim,
            "train_events": self.split_size("train"),
            "val_events": self.split_size("val"),
            "sha256_train": self.manifest["sha256"]["compact_train.npz"],
            "sha256_val": self.manifest["sha256"]["compact_val.npz"],
            "sha256_node_features": self.manifest["sha256"]["node_features.npy"],
        }
