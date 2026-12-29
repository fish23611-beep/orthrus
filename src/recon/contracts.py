"""Strictly decoupled, label-free data contracts for `src/recon`.

HARD INVARIANTS:
  - NO ground truth (GT), TP/FP flags, campaign windows, or detector internal scores.
  - NO F2 artifacts (q64, regions, node_corrob, thr, tw, node_gamma, model weights).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

WINDOW_NS_DEFAULT: int = 900_000_000_000  # 15 minutes in nanoseconds

REQUIRED_ANCHOR_COLUMNS: tuple[str, ...] = (
    "dataset",
    "seed",
    "detector",
    "entity_uuid",
    "emit_time_ns",
)
FORBIDDEN_ANCHOR_KEYWORDS: tuple[str, ...] = (
    "gt",
    "label",
    "tp",
    "fp",
    "fn",
    "tn",
    "q64",
    "score",
    "corrob",
    "tier",
    "region",
    "thr",
    "tw",
    "weight",
)


@dataclass(frozen=True)
class Anchor:
    entity_uuid: str
    emit_time_ns: int
    node_id: int


@dataclass(frozen=True)
class Budget:
    max_edges: int  # B_E: maximum deduplicated unique edges
    max_paths: int  # B_P: maximum unique independent multi-hop paths
    label: str = ""

    def __post_init__(self) -> None:
        if self.max_edges < 0 or self.max_paths < 0:
            raise ValueError(f"Budget must be non-negative, got ({self.max_edges}, {self.max_paths})")


@dataclass
class TrainBgStats:
    """Strictly TRAIN-only background frequency statistics & TRAIN Top-1% hub mask.

    Self-information (Laplace smoothing alpha=1):
      I(e) = -log((n(src_role, r, dst_tpl) + 1) / (n(src_role) + |V|))
    where |V| is the count of distinct (r, dst_tpl) outcome pairs observed in TRAIN.
    """

    dataset: str
    num_nodes: int
    num_roles: int
    num_tpls: int
    vocab_size: int  # |V| = distinct (rel, dst_tpl) seen in TRAIN
    src_role_counts: np.ndarray  # int64[num_roles]
    # Sorted packed uint64 keys ((role_id << 36) | (rel << 32) | tpl_id) -> int64 counts
    triple_keys: np.ndarray  # uint64[M]
    triple_counts: np.ndarray  # int64[M]
    train_unique_deg: np.ndarray  # int32[num_nodes]
    train_top1pct_thr: int
    train_hub_mask: np.ndarray  # bool[num_nodes]
    train_active_nodes: int
    train_total_events: int
    # Normalization provenance metadata
    normalization_source: str = "src/paper2/schema.py"

    @staticmethod
    def pack_triple_key(role_id: int | np.ndarray, rel_id: int | np.ndarray, tpl_id: int | np.ndarray) -> Any:
        return (np.asarray(role_id, dtype=np.uint64) << np.uint64(36)) | (
            np.asarray(rel_id, dtype=np.uint64) << np.uint64(32)
        ) | np.asarray(tpl_id, dtype=np.uint64)

    def compute_edge_self_info(
        self,
        src_role_ids: np.ndarray,
        rel_ids: np.ndarray,
        dst_tpl_ids: np.ndarray,
    ) -> np.ndarray:
        """Vectorized exact Laplace-smoothed (alpha=1) TRAIN background self-information I(e) in nats."""
        r_arr = np.asarray(src_role_ids, dtype=np.int64)
        rel_arr = np.asarray(rel_ids, dtype=np.int64)
        t_arr = np.asarray(dst_tpl_ids, dtype=np.int64)

        keys = self.pack_triple_key(r_arr, rel_arr, t_arr)
        n_tri = np.zeros(keys.size, dtype=np.float64)
        if self.triple_keys.size > 0 and keys.size > 0:
            pos = np.searchsorted(self.triple_keys, keys)
            valid = pos < self.triple_keys.size
            if np.any(valid):
                v_idx = np.flatnonzero(valid)
                matched = self.triple_keys[pos[v_idx]] == keys[v_idx]
                if np.any(matched):
                    m_idx = v_idx[matched]
                    n_tri[m_idx] = self.triple_counts[pos[m_idx]].astype(np.float64)

        n_role = np.zeros(r_arr.size, dtype=np.float64)
        in_rng = (r_arr >= 0) & (r_arr < self.src_role_counts.size)
        n_role[in_rng] = self.src_role_counts[r_arr[in_rng]].astype(np.float64)

        v_size = float(max(1, self.vocab_size))
        # I(e) = -log((n(src_role, r, dst_tpl) + 1) / (n(src_role) + |V|))
        prob = (n_tri + 1.0) / (n_role + v_size)
        info = -np.log(prob)
        return np.ascontiguousarray(info, dtype=np.float64)

    def edge_self_info_scalar(self, src_role_id: int, rel_id: int, dst_tpl_id: int) -> float:
        key = np.uint64((int(src_role_id) << 36) | (int(rel_id) << 32) | int(dst_tpl_id))
        n_tri = 0.0
        if self.triple_keys.size > 0:
            pos = int(np.searchsorted(self.triple_keys, key))
            if pos < self.triple_keys.size and self.triple_keys[pos] == key:
                n_tri = float(self.triple_counts[pos])
        n_role = float(self.src_role_counts[src_role_id]) if 0 <= src_role_id < self.src_role_counts.size else 0.0
        return -math.log((n_tri + 1.0) / (n_role + float(max(1, self.vocab_size))))


@dataclass
class TemporalGraph:
    """Label-free interval temporal graph with exact raw discrete nanosecond timestamp CSR."""

    dataset: str
    num_nodes: int
    num_edges: int
    # Interval edge columns (length num_edges, sorted by t_first, t_last, src, dst, rel)
    src: np.ndarray        # int32[E]
    dst: np.ndarray        # int32[E]
    rel: np.ndarray        # int8[E]  (R10-M 0..9)
    t_first: np.ndarray    # int64[E]
    t_last: np.ndarray     # int64[E]
    count: np.ndarray      # int32[E]
    # Exact sorted unique raw discrete timestamps per interval edge eid:
    #   timestamps(eid) = raw_ts_vals[raw_ts_ptr[eid] : raw_ts_ptr[eid+1]]
    raw_ts_ptr: np.ndarray   # int64[E+1]
    raw_ts_vals: np.ndarray  # int64[M_raw_uniq]
    # Node metadata (length num_nodes)
    node_types: np.ndarray     # int8[N] (0=subject, 1=file, 2=netflow)
    node_tpl_id: np.ndarray    # int32[N]
    node_role_id: np.ndarray   # int32[N] (actor role for subject; peer category for file/netflow)
    node_cat_id: np.ndarray    # int32[N]
    node_deg: np.ndarray       # int32[N] undirected unique neighbor degree in this temporal graph
    node_uuids: np.ndarray     # S36[N] ASCII UUID bytes
    uuid_to_nid: dict[str, int]
    # Forward CSR sorted by (src, t_first)
    out_ptr: np.ndarray      # int32[N+1]
    out_eid: np.ndarray      # int32[E]
    out_dst: np.ndarray      # int32[E]
    out_t_first: np.ndarray  # int64[E]
    out_t_last: np.ndarray   # int64[E]
    # Backward CSR sorted by (dst, t_first)
    in_ptr: np.ndarray       # int32[N+1]
    in_eid: np.ndarray       # int32[E]
    in_src: np.ndarray       # int32[E]
    in_t_first: np.ndarray   # int64[E]
    in_t_last: np.ndarray    # int64[E]
    interval_max_span_ns: int = WINDOW_NS_DEFAULT

    def edge_timestamps(self, eid: int) -> np.ndarray:
        ei = int(eid)
        return self.raw_ts_vals[int(self.raw_ts_ptr[ei]) : int(self.raw_ts_ptr[ei + 1])]

    def edge_tie_key(self, eid: int) -> tuple[int, bytes, bytes, int, int]:
        """Canonical ascending tie-break key matching Stage 10C."""
        e = int(eid)
        u = int(self.src[e])
        v = int(self.dst[e])
        return (int(self.t_first[e]), bytes(self.node_uuids[u]), bytes(self.node_uuids[v]), int(self.rel[e]), e)


@dataclass
class ReconResult:
    """Output of a decoupled reconstruction solver (strictly label-free)."""

    method: str
    budget: Budget
    anchor_nodes: list[int]
    selected_edges: list[int]
    delivered_paths: list[tuple[int, ...]]
    # Strictly label-free intermediate sets for post-hoc funnel audit
    pre_prune_edges: set[int] = field(default_factory=set)
    post_prune_edges: set[int] = field(default_factory=set)
    cand_paths_single_sided: list[tuple[int, ...]] = field(default_factory=list)
    cand_paths_anchor_center: list[tuple[int, ...]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def load_anchors_csv(path: str | Path, uuid_to_nid: dict[str, int]) -> list[Anchor]:
    """Load strictly label-free anchors.csv, rejecting any GT/score/detector-internal columns."""
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as fh:
        rdr = csv.DictReader(fh)
        cols = tuple(rdr.fieldnames or ())
        if cols != REQUIRED_ANCHOR_COLUMNS:
            raise ValueError(
                f"Anchor CSV schema violation in {p}: expected strictly {REQUIRED_ANCHOR_COLUMNS}, got {cols}"
            )
        for c in cols:
            cl = c.lower()
            if any(kw in cl for kw in FORBIDDEN_ANCHOR_KEYWORDS):
                raise ValueError(f"Forbidden column {c!r} in anchor file {p}")
        anchors: list[Anchor] = []
        seen_uuids: set[str] = set()
        for row in rdr:
            u = str(row["entity_uuid"]).strip()
            t_ns = int(row["emit_time_ns"])
            if u in seen_uuids:
                continue
            if u not in uuid_to_nid:
                raise KeyError(f"Anchor UUID {u!r} from {p} missing in temporal_graph.uuid_to_nid")
            seen_uuids.add(u)
            anchors.append(Anchor(entity_uuid=u, emit_time_ns=t_ns, node_id=int(uuid_to_nid[u])))
    anchors.sort(key=lambda a: (a.emit_time_ns, a.entity_uuid))
    return anchors
