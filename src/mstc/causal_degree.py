"""Causal streaming degree tracking (`D1_exact`, `D1_capped`) vs `D0` (full-split) and `D2` (TRAIN-frozen).

Decision-time protocol for `D1` (strictly causal, per split starting from 0, excluding self-loops `u == v`):
- Events are processed in chronological microbatches `B_k = [k*bs, min(N, (k+1)*bs))` (for `bs=1`, per-event).
- Within each microbatch `B_k`:
  1. All undirected non-self-loop edges `{u, v}` (`u != v`) in `B_k` are committed to the current-split degree tracker.
  2. Bridge eligibility (`deg <= bridge_max_deg`, default `5`) and degree Hub status (`deg > hub_deg`, default `200`)
     for all events in `B_k` are read immediately after `B_k`'s arrival update (at microbatch close).
  3. Past decisions from `B_0 .. B_{k-1}` are NEVER modified retroactively.
  4. Calling `reset_split()` clears all state cleanly at split boundaries (`TRAIN`, `VAL`, `TEST`).

Capped tracker invariants (`cap = max(bridge_max_deg, hub_deg) + 1 = 201`):
- Valid IF AND ONLY IF degrees are consumed solely for `deg <= bridge_max_deg` and `deg > hub_deg` with no edge deletion
  or sliding expiration.
- Lazy sparse allocation: NO `N x 201` matrix preallocation and NO pre-creating `set` for all `N` nodes.
- Single-endpoint saturation: when node `u` reaches `cap` unique neighbors, `saturated[u] = True` and its neighbor
  set is immediately freed, while an unsaturated peer `v` on future `(u, v)` edges STILL records `u` normally.
- Frequency Hub (`hub_cnt`: passive node with `c_train > 1000`) stays completely independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def compute_d0_full_split_degrees(
    src: np.ndarray,
    dst: np.ndarray,
    num_nodes: int | None = None,
) -> dict[int, int]:
    """D0: full-split undirected unique neighbor degree (self-loops excluded)."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    mask = s != d
    if not np.any(mask):
        uniq = np.unique(np.concatenate([s, d])) if s.size else np.empty(0, dtype=np.int64)
        return {int(u): 0 for u in uniq.tolist()}
    u = np.minimum(s[mask], d[mask])
    v = np.maximum(s[mask], d[mask])
    pairs = np.unique(np.stack([u, v], axis=1), axis=0)
    all_ep = np.concatenate([pairs[:, 0], pairs[:, 1]])
    nodes, counts = np.unique(all_ep, return_counts=True)
    deg = {int(n): int(c) for n, c in zip(nodes.tolist(), counts.tolist())}
    # Include nodes appearing only in self-loops with degree 0
    if not np.all(mask):
        for n in np.unique(s[~mask]).tolist():
            deg.setdefault(int(n), 0)
    return deg


def compute_d2_train_frozen_degrees(
    train_src: np.ndarray,
    train_dst: np.ndarray,
) -> dict[int, int]:
    """D2: TRAIN-frozen undirected unique neighbor degree (unseen nodes in VAL/TEST default to 0)."""
    return compute_d0_full_split_degrees(train_src, train_dst)


class CappedCausalDegreeTracker:
    """Lazy sparse `D1_capped` streaming tracker with immediate set release on saturation."""

    def __init__(self, bridge_max_deg: int = 5, hub_deg: int = 200) -> None:
        if bridge_max_deg < 0 or hub_deg < 0:
            raise ValueError("bridge_max_deg and hub_deg must be non-negative")
        self.bridge_max_deg = int(bridge_max_deg)
        self.hub_deg = int(hub_deg)
        self.cap = max(self.bridge_max_deg, self.hub_deg) + 1
        self._neighbors: dict[int, set[int]] = {}
        self._saturated: set[int] = set()
        self._first_bridge_loss_batch: dict[int, int] = {}
        self._first_bridge_loss_ts: dict[int, int] = {}
        self._first_hub_cross_batch: dict[int, int] = {}
        self._first_hub_cross_ts: dict[int, int] = {}
        self._batch_idx: int = 0

    def reset_split(self) -> None:
        self._neighbors.clear()
        self._saturated.clear()
        self._first_bridge_loss_batch.clear()
        self._first_bridge_loss_ts.clear()
        self._first_hub_cross_batch.clear()
        self._first_hub_cross_ts.clear()
        self._batch_idx = 0

    def clone(self) -> "CappedCausalDegreeTracker":
        """Return an independent deep copy of the current degree state (for D1_cont split handoff)."""
        cpy = CappedCausalDegreeTracker(bridge_max_deg=self.bridge_max_deg, hub_deg=self.hub_deg)
        cpy._neighbors = {int(k): set(v) for k, v in self._neighbors.items()}
        cpy._saturated = set(self._saturated)
        cpy._first_bridge_loss_batch = dict(self._first_bridge_loss_batch)
        cpy._first_bridge_loss_ts = dict(self._first_bridge_loss_ts)
        cpy._first_hub_cross_batch = dict(self._first_hub_cross_batch)
        cpy._first_hub_cross_ts = dict(self._first_hub_cross_ts)
        cpy._batch_idx = int(self._batch_idx)
        return cpy

    def export_state(self) -> dict[str, Any]:
        """Serialize exact unsaturated neighbor sets and saturated flags for deterministic restore."""
        return {
            "bridge_max_deg": int(self.bridge_max_deg),
            "hub_deg": int(self.hub_deg),
            "cap": int(self.cap),
            "neighbors": {int(k): sorted(int(x) for x in v) for k, v in self._neighbors.items()},
            "saturated": sorted(int(x) for x in self._saturated),
            "first_bridge_loss_batch": {int(k): int(v) for k, v in self._first_bridge_loss_batch.items()},
            "first_bridge_loss_ts": {int(k): int(v) for k, v in self._first_bridge_loss_ts.items()},
            "first_hub_cross_batch": {int(k): int(v) for k, v in self._first_hub_cross_batch.items()},
            "first_hub_cross_ts": {int(k): int(v) for k, v in self._first_hub_cross_ts.items()},
            "batch_idx": int(self._batch_idx),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "CappedCausalDegreeTracker":
        """Reconstruct a tracker from an exported state dictionary."""
        tr = cls(bridge_max_deg=int(state["bridge_max_deg"]), hub_deg=int(state["hub_deg"]))
        if int(state.get("cap", tr.cap)) != tr.cap:
            raise ValueError(f"State cap mismatch: {state.get('cap')} vs {tr.cap}")
        tr._neighbors = {int(k): set(int(x) for x in v) for k, v in state["neighbors"].items()}
        tr._saturated = set(int(x) for x in state["saturated"])
        tr._first_bridge_loss_batch = {int(k): int(v) for k, v in state.get("first_bridge_loss_batch", {}).items()}
        tr._first_bridge_loss_ts = {int(k): int(v) for k, v in state.get("first_bridge_loss_ts", {}).items()}
        tr._first_hub_cross_batch = {int(k): int(v) for k, v in state.get("first_hub_cross_batch", {}).items()}
        tr._first_hub_cross_ts = {int(k): int(v) for k, v in state.get("first_hub_cross_ts", {}).items()}
        tr._batch_idx = int(state.get("batch_idx", 0))
        return tr

    def update_split_stream(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        t_ns: np.ndarray | None = None,
        *,
        batch_size: int = 2048,
    ) -> None:
        """Consume one split's events strictly once in chronological microbatches."""
        s = np.asarray(src, dtype=np.int64)
        d = np.asarray(dst, dtype=np.int64)
        t = None if t_ns is None else np.asarray(t_ns, dtype=np.int64)
        n_ev = int(s.size)
        bs = max(1, int(batch_size))
        for b0 in range(0, n_ev, bs):
            b1 = min(n_ev, b0 + bs)
            self.update_batch(s[b0:b1], d[b0:b1], None if t is None else t[b0:b1])

    def _add_one_endpoint(self, node: int, peer: int, batch_id: int, batch_close_ts: int) -> None:
        if node in self._saturated:
            return
        nbrs = self._neighbors.get(node)
        if nbrs is None:
            nbrs = {peer}
            self._neighbors[node] = nbrs
        else:
            if peer in nbrs:
                return
            nbrs.add(peer)
        cnt = len(nbrs)
        if cnt == self.bridge_max_deg + 1 and node not in self._first_bridge_loss_batch:
            self._first_bridge_loss_batch[node] = batch_id
            self._first_bridge_loss_ts[node] = batch_close_ts
        if cnt >= self.cap:
            # Immediately mark saturated and release the neighbor set for this endpoint
            self._saturated.add(node)
            del self._neighbors[node]
            if node not in self._first_hub_cross_batch:
                self._first_hub_cross_batch[node] = batch_id
                self._first_hub_cross_ts[node] = batch_close_ts

    def update_batch(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        t_ns: np.ndarray | None = None,
    ) -> int:
        """Commit one microbatch of edges (excluding self-loops) and return its batch_id."""
        bid = self._batch_idx
        self._batch_idx += 1
        s_list = np.asarray(src, dtype=np.int64).tolist()
        d_list = np.asarray(dst, dtype=np.int64).tolist()
        if not s_list:
            return bid
        batch_close_ts = int(np.max(t_ns)) if t_ns is not None and len(t_ns) > 0 else bid
        for u, v in zip(s_list, d_list):
            if u == v:
                continue
            self._add_one_endpoint(u, v, bid, batch_close_ts)
            self._add_one_endpoint(v, u, bid, batch_close_ts)
        return bid

    def capped_degree(self, node: int) -> int:
        if node in self._saturated:
            return self.cap
        nbrs = self._neighbors.get(node)
        return len(nbrs) if nbrs is not None else 0

    def is_deg_hub(self, node: int) -> bool:
        return self.capped_degree(node) > self.hub_deg

    def is_bridge_deg_ok(self, node: int) -> bool:
        return self.capped_degree(node) <= self.bridge_max_deg

    def is_saturated(self, node: int) -> bool:
        return node in self._saturated

    def active_set_count(self) -> int:
        """Diagnostic: number of currently allocated unsaturated neighbor sets."""
        return len(self._neighbors)

    def saturated_count(self) -> int:
        return len(self._saturated)

    def threshold_crossings(self) -> dict[str, dict[int, int]]:
        return {
            "first_bridge_loss_batch": dict(self._first_bridge_loss_batch),
            "first_bridge_loss_ts": dict(self._first_bridge_loss_ts),
            "first_hub_cross_batch": dict(self._first_hub_cross_batch),
            "first_hub_cross_ts": dict(self._first_hub_cross_ts),
        }


@dataclass
class ExactCausalDegreeResult:
    batch_size: int
    bridge_max_deg: int
    hub_deg: int
    src_is_deg_hub: np.ndarray      # bool[E]
    dst_is_deg_hub: np.ndarray      # bool[E]
    src_bridge_deg_ok: np.ndarray   # bool[E]
    dst_bridge_deg_ok: np.ndarray   # bool[E]
    first_bridge_loss_batch: dict[int, int]
    first_bridge_loss_ts: dict[int, int]
    first_hub_cross_batch: dict[int, int]
    first_hub_cross_ts: dict[int, int]
    final_exact_degrees: dict[int, int]


def compute_d1_exact_reference(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    *,
    batch_size: int = 2048,
    bridge_max_deg: int = 5,
    hub_deg: int = 200,
) -> ExactCausalDegreeResult:
    """Independent exact `D1` reference (Section 6.2).

    Step 1: Compute exact chronological first appearance `(first_batch_id, batch_close_ts)` of every
            undirected unique non-self-loop pair `{min(u,v), max(u,v)}`.
    Step 2: For each node `w`, collect the sorted arrival batch IDs of its unique neighbors; the
            `(bridge_max_deg + 1)`-th arrival gives `first_bridge_loss_batch[w]` and the
            `(hub_deg + 1)`-th arrival gives `first_hub_cross_batch[w]`.
    Step 3: Evaluate exact per-event decision-time predicates `batch_id(e) >= cross_batch[w]` without
            using final degrees as historical state.
    """
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    t = np.asarray(t_ns, dtype=np.int64)
    n_ev = int(s.size)
    bs = max(1, int(batch_size))

    # Step 1: First-appearance batch of each undirected pair {u, v}, u != v
    n_batches = (n_ev + bs - 1) // bs if n_ev > 0 else 0
    batch_close_ts = np.empty(n_batches, dtype=np.int64)
    for b in range(n_batches):
        b0 = b * bs
        b1 = min(n_ev, b0 + bs)
        batch_close_ts[b] = int(np.max(t[b0:b1]))

    pair_first_batch: dict[tuple[int, int], int] = {}
    s_list = s.tolist()
    d_list = d.tolist()
    for i in range(n_ev):
        u = s_list[i]
        v = d_list[i]
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        if key not in pair_first_batch:
            pair_first_batch[key] = i // bs

    # Step 2: Per-node chronological neighbor arrival batch lists
    node_arrivals: dict[int, list[int]] = {}
    for (u, v), bid in pair_first_batch.items():
        node_arrivals.setdefault(u, []).append(bid)
        node_arrivals.setdefault(v, []).append(bid)

    first_bridge_loss_batch: dict[int, int] = {}
    first_bridge_loss_ts: dict[int, int] = {}
    first_hub_cross_batch: dict[int, int] = {}
    first_hub_cross_ts: dict[int, int] = {}
    final_exact_degrees: dict[int, int] = {}

    k_bridge = int(bridge_max_deg) + 1
    k_hub = int(hub_deg) + 1
    for node, bids in node_arrivals.items():
        bids.sort()
        final_exact_degrees[node] = len(bids)
        if len(bids) >= k_bridge:
            b_br = bids[k_bridge - 1]
            first_bridge_loss_batch[node] = b_br
            first_bridge_loss_ts[node] = int(batch_close_ts[b_br])
        if len(bids) >= k_hub:
            b_hb = bids[k_hub - 1]
            first_hub_cross_batch[node] = b_hb
            first_hub_cross_ts[node] = int(batch_close_ts[b_hb])

    # Step 3: Exact decision-time flags per event
    src_is_hub = np.zeros(n_ev, dtype=bool)
    dst_is_hub = np.zeros(n_ev, dtype=bool)
    src_br_ok = np.ones(n_ev, dtype=bool)
    dst_br_ok = np.ones(n_ev, dtype=bool)

    for i in range(n_ev):
        bid = i // bs
        u = s_list[i]
        v = d_list[i]
        hb_u = first_hub_cross_batch.get(u)
        if hb_u is not None and bid >= hb_u:
            src_is_hub[i] = True
        hb_v = first_hub_cross_batch.get(v)
        if hb_v is not None and bid >= hb_v:
            dst_is_hub[i] = True
        br_u = first_bridge_loss_batch.get(u)
        if br_u is not None and bid >= br_u:
            src_br_ok[i] = False
        br_v = first_bridge_loss_batch.get(v)
        if br_v is not None and bid >= br_v:
            dst_br_ok[i] = False

    return ExactCausalDegreeResult(
        batch_size=bs,
        bridge_max_deg=int(bridge_max_deg),
        hub_deg=int(hub_deg),
        src_is_deg_hub=src_is_hub,
        dst_is_deg_hub=dst_is_hub,
        src_bridge_deg_ok=src_br_ok,
        dst_bridge_deg_ok=dst_br_ok,
        first_bridge_loss_batch=first_bridge_loss_batch,
        first_bridge_loss_ts=first_bridge_loss_ts,
        first_hub_cross_batch=first_hub_cross_batch,
        first_hub_cross_ts=first_hub_cross_ts,
        final_exact_degrees=final_exact_degrees,
    )


def run_d1_capped_stream(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    *,
    batch_size: int = 2048,
    bridge_max_deg: int = 5,
    hub_deg: int = 200,
) -> dict[str, Any]:
    """Run `CappedCausalDegreeTracker` across a split and emit per-event decision flags + stats."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    t = np.asarray(t_ns, dtype=np.int64)
    n_ev = int(s.size)
    bs = max(1, int(batch_size))

    tracker = CappedCausalDegreeTracker(bridge_max_deg=bridge_max_deg, hub_deg=hub_deg)
    src_is_hub = np.zeros(n_ev, dtype=bool)
    dst_is_hub = np.zeros(n_ev, dtype=bool)
    src_br_ok = np.ones(n_ev, dtype=bool)
    dst_br_ok = np.ones(n_ev, dtype=bool)

    for b0 in range(0, n_ev, bs):
        b1 = min(n_ev, b0 + bs)
        sb = s[b0:b1]
        db = d[b0:b1]
        tb = t[b0:b1]
        tracker.update_batch(sb, db, tb)
        for off, (u, v) in enumerate(zip(sb.tolist(), db.tolist())):
            idx = b0 + off
            src_is_hub[idx] = tracker.is_deg_hub(u)
            dst_is_hub[idx] = tracker.is_deg_hub(v)
            src_br_ok[idx] = tracker.is_bridge_deg_ok(u)
            dst_br_ok[idx] = tracker.is_bridge_deg_ok(v)

    crossings = tracker.threshold_crossings()
    return {
        "src_is_deg_hub": src_is_hub,
        "dst_is_deg_hub": dst_is_hub,
        "src_bridge_deg_ok": src_br_ok,
        "dst_bridge_deg_ok": dst_br_ok,
        "active_set_count": tracker.active_set_count(),
        "saturated_count": tracker.saturated_count(),
        **crossings,
    }
