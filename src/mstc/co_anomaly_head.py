"""Innovation 3 (v2.1): Familiarity-Decayed Asymmetric Attribution & Causal Co-Occurrence Micro-Subgraph Head.

Backbone-agnostic, pure-CPU vectorized anomaly detection head (`CoAnomalyDetector`)
combining two independently toggleable modules, upgraded to `CoSubgraph v2.1`:

- Module A (`use_asym_attr`): TRAIN-only entity template familiarity decay
  asymmetric attribution, gated by `node_type` (active `subject` vs passive
  `file`/`netflow`) rather than `src`/`dst` edge direction.
  * v2 Fix (`decay_positive_only=True`): decays ONLY positive anomaly scores
    (`s > 0`), leaving `s <= 0` untouched so negative standardized scores
    (e.g., `z_fused`) on normal passive objects are never uplifted toward 0.
  * v2.1 Refinement A (`edge_familiarity_damping=True`): applies dual-endpoint
    geometric familiarity damping `w_edge(u, v) = sqrt(gamma(u) * gamma(v))`
    to positive edge scores when forming template-pair excess energy and
    freezing VAL threshold `tau_ev = quantile(s_edge^val, q_ev)`. Meanwhile,
    active seed node attribution `s_attr(v <- e) = gamma(v) * s(e)` preserves
    100% of signal on unseen payloads / subjects while naturally damping spikes
    between subjects and highly familiar passive files.
- Module B (`use_co_subgraph`): 15-minute causal co-occurrence micro-subgraph
  outlier detector with:
  * Bridge-hub isolation (`unique_deg > 500` or passive object `c_train > 1000`);
  * v2 Template-pair deduplication (`use_template_dedup=True`): collapses same-template
    multi-PID / multi-port fan-out bursts into heterogeneous template pairs `E_k^tpl`;
  * v2 Quality-dominant log-capped energy (`energy_mode="topm_log"`):
    `S(G_k) = mean(top_m(x_p)) * (1 + eta * ln(min(|E_k^tpl|, C_max)))`
    with defaults `m=2, eta=0.25, C_max=10`;
  * v2 Vectorized 1-hop non-Hub causal bridging (`enable_causal_bridge=True`):
    connects fragmented seed edges within `<= 900s` via direct non-Hub seed links
    or shared non-Hub 1-hop neighbors while strictly restricting `V_k^active`
    to active seed nodes (`V_k^active <= V_seed`, zero noise expansion).
  * v2.1 Refinement B (`bridge_max_deg=50`, `bridge_subject_or_unseen_only=True`,
    `max_component_span_sec=900.0`): restricts 1-hop common-neighbor bridges `w` to
    low-degree (`unique_deg <= 50`) `subject` (`node_type == 0`) or unseen
    (`c_train == 0`) nodes, and enforces a non-transitive hard component
    time-span ceiling (`max(t) - min(t) <= 900s`) inside Union-Find so local
    bridges cannot snowball across multi-hour benign activity.

Strict zero-leakage guarantees:
1. `fit_train_familiarity` reads ONLY TRAIN event endpoints (`split == 0`) to count
   normalized template occurrences `c_train(tpl)`.
2. `fit_val` freezes event quantile threshold `tau_ev` and normal VAL maximum
   micro-subgraph energy `S_max_val` (plus VAL node-level maxima for the
   `use_co_subgraph=False` ablation) strictly on normal VAL events.
3. No dataset-specific path, filename, IP, or TEST-label feedback is ever used.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from sklearn.cluster import KMeans

from .orthrus_head import EVIDENCE_TIER, orthrus_detect_topk_kmeans

__all__ = [
    "EVIDENCE_TIER",
    "TIME_UNIT_SCALES",
    "CoAnomalyDetector",
    "aggregate_attributed_node_scores",
    "apply_asymmetric_attribution",
    "build_node_templates_for_ids",
    "compute_unique_neighbor_degrees",
    "detect_1d_val_max_kmeans",
]

TIME_UNIT_SCALES: dict[str, int] = {
    "s": 1,
    "ms": 1_000,
    "us": 1_000_000,
    "ns": 1_000_000_000,
}

PASSIVE_NODE_TYPES = (1, 2)


def apply_asymmetric_attribution(
    scores: np.ndarray,
    gamma: np.ndarray | None,
    *,
    decay_positive_only: bool = True,
) -> np.ndarray:
    """Apply familiarity weight `gamma` to event scores; when `decay_positive_only=True`,
    only positive scores (`s > 0`) are decayed while `s <= 0` remain untouched."""
    sc = np.asarray(scores, dtype=np.float64)
    if gamma is None:
        return sc
    g = np.asarray(gamma, dtype=np.float64)
    if decay_positive_only:
        return np.where(sc > 0.0, g * sc, sc)
    return g * sc


def build_node_templates_for_ids(
    node_ids: np.ndarray | Sequence[int],
    node_types: np.ndarray | Sequence[int],
    nodeid2msg: Mapping[int, Any],
    *,
    normalizer: Callable[[int, Any], str] | None = None,
) -> dict[int, str]:
    """Map unique node IDs to Phase 2.1 normalized static templates with raw-msg memoization."""
    if normalizer is None:
        from .semantic_normalization import normalize_entity_text

        normalizer = normalize_entity_text

    uniq_ids = np.unique(np.asarray(node_ids, dtype=np.int64))
    nt_arr = np.asarray(node_types, dtype=np.int8)
    raw_cache: dict[tuple[int, Any], str] = {}
    out: dict[int, str] = {}

    for nid_raw in uniq_ids.tolist():
        nid = int(nid_raw)
        nt = int(nt_arr[nid])
        msg = nodeid2msg.get(nid, "")
        cache_key = (nt, msg) if isinstance(msg, str) else (nt, None)
        tpl = raw_cache.get(cache_key)
        if tpl is None:
            tpl = normalizer(nt, msg)
            raw_cache[cache_key] = tpl
        out[nid] = tpl
    return out


def compute_unique_neighbor_degrees(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    node_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact undirected unique neighbor degree (excluding self-loops) per node."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    if s.shape != d.shape:
        raise ValueError("src and dst must have identical shapes")

    if node_ids is None:
        if s.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        uniq_nodes = np.unique(np.concatenate((s, d)))
    else:
        uniq_nodes = np.asarray(node_ids, dtype=np.int64)

    n_nodes = int(uniq_nodes.size)
    if n_nodes == 0 or s.size == 0:
        return uniq_nodes, np.zeros(n_nodes, dtype=np.int64)

    non_self = s != d
    if not np.any(non_self):
        return uniq_nodes, np.zeros(n_nodes, dtype=np.int64)

    u = np.minimum(s[non_self], d[non_self])
    v = np.maximum(s[non_self], d[non_self])

    min_id = int(uniq_nodes[0])
    max_id = int(uniq_nodes[-1])
    if min_id >= 0 and max_id < (1 << 31):
        packed = (u << 32) | v
        uniq_packed = np.unique(packed)
        uu = uniq_packed >> 32
        vv = uniq_packed & 0xFFFFFFFF
        dense_deg = np.bincount(uu, minlength=max_id + 1)
        dense_deg += np.bincount(vv, minlength=max_id + 1)
        return uniq_nodes, dense_deg[uniq_nodes].astype(np.int64, copy=False)

    pairs = np.empty(u.size, dtype=[("u", np.int64), ("v", np.int64)])
    pairs["u"] = u
    pairs["v"] = v
    uniq_pairs = np.unique(pairs)
    uu_idx = np.searchsorted(uniq_nodes, uniq_pairs["u"])
    vv_idx = np.searchsorted(uniq_nodes, uniq_pairs["v"])
    deg = np.bincount(uu_idx, minlength=n_nodes)
    deg += np.bincount(vv_idx, minlength=n_nodes)
    return uniq_nodes, deg.astype(np.int64, copy=False)


def aggregate_attributed_node_scores(
    src: np.ndarray,
    dst: np.ndarray,
    event_scores: np.ndarray,
    src_gamma: np.ndarray | None = None,
    dst_gamma: np.ndarray | None = None,
    *,
    topk: int = 5,
    decay_positive_only: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized O(M log M) node aggregation with per-endpoint asymmetric weights."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    sc = np.asarray(event_scores, dtype=np.float64)
    if s.shape != d.shape or s.shape != sc.shape:
        raise ValueError("src, dst, and event_scores must have identical shapes")
    if s.size == 0:
        return {
            "node_ids": np.empty(0, dtype=np.int64),
            "counts": np.empty(0, dtype=np.int64),
            "node_mean": np.empty(0, dtype=np.float64),
            "topk_mean": np.empty(0, dtype=np.float64),
            "node_max": np.empty(0, dtype=np.float64),
        }

    sc_src = apply_asymmetric_attribution(sc, src_gamma, decay_positive_only=decay_positive_only)
    sc_dst = apply_asymmetric_attribution(sc, dst_gamma, decay_positive_only=decay_positive_only)

    all_nodes = np.concatenate((s, d))
    all_scores = np.concatenate((sc_src, sc_dst))

    order = np.lexsort((-all_scores, all_nodes))
    nodes_sorted = all_nodes[order]
    scores_sorted = all_scores[order]

    is_new = np.empty(nodes_sorted.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = nodes_sorted[1:] != nodes_sorted[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = nodes_sorted.size

    uniq_nodes = nodes_sorted[starts]
    counts = ends - starts

    csum = np.empty(scores_sorted.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(scores_sorted, out=csum[1:])

    node_mean = (csum[ends] - csum[starts]) / counts
    k_val = max(1, int(topk))
    top_ends = np.minimum(ends, starts + k_val)
    top_counts = np.minimum(counts, k_val)
    topk_mean = (csum[top_ends] - csum[starts]) / top_counts
    node_max = scores_sorted[starts]

    return {
        "node_ids": uniq_nodes,
        "counts": counts,
        "node_mean": node_mean,
        "topk_mean": topk_mean,
        "node_max": node_max,
    }


def detect_1d_val_max_kmeans(
    val_max: float,
    item_ids: np.ndarray,
    item_scores: np.ndarray,
    *,
    random_state: int = 0,
    energy_transform: Literal["raw", "log1p"] = "raw",
) -> dict[str, Any]:
    """Generic 1D `score > val_max` gate + KMeans(K=2) high-centroid selector.

    When `energy_transform="log1p"`, non-negative candidate scores are damped via
    `np.log1p(cand_vals)` before 1D KMeans(K=2) clustering without altering
    candidate ordering or raw score reporting.
    """
    if energy_transform not in ("raw", "log1p"):
        raise ValueError(
            f"Unsupported energy_transform={energy_transform!r}; expected 'raw' or 'log1p'"
        )
    ids = np.asarray(item_ids, dtype=np.int64)
    scores = np.asarray(item_scores, dtype=np.float64)
    vmax = float(val_max)

    y_hat = np.zeros(ids.size, dtype=np.int8)
    if ids.size == 0:
        return {
            "val_max": vmax,
            "energy_transform": energy_transform,
            "n_candidates": 0,
            "centers": None,
            "high_cluster_threshold": None,
            "edge_case": "empty_inputs",
            "y_hat": y_hat,
            "candidate_ids": np.empty(0, dtype=np.int64),
            "candidate_scores": np.empty(0, dtype=np.float64),
        }

    cand_idx = np.flatnonzero(scores > vmax)
    centers: list[float] | None = None
    high_thr: float | None = None
    edge_case: str | None = None

    if cand_idx.size == 0:
        edge_case = "zero_candidates_above_val_max"
    elif cand_idx.size == 1:
        y_hat[cand_idx[0]] = 1
        edge_case = "single_candidate_above_val_max"
        high_thr = float(scores[cand_idx[0]])
    else:
        cand_vals = scores[cand_idx]
        if energy_transform == "log1p":
            if np.any(cand_vals < 0.0):
                raise ValueError(
                    "detect_1d_val_max_kmeans(..., energy_transform='log1p') requires non-negative candidate scores"
                )
            km_vals = np.log1p(cand_vals)
        else:
            km_vals = cand_vals

        if np.unique(km_vals).size < 2:
            y_hat[cand_idx] = 1
            edge_case = "identical_candidate_scores"
            high_thr = float(cand_vals[0])
        else:
            km = KMeans(n_clusters=2, random_state=int(random_state), n_init=10)
            km.fit(km_vals.reshape(-1, 1))
            raw_centers = km.cluster_centers_.flatten()
            high_cluster = int(np.argmax(raw_centers))
            pos_mask = km.labels_ == high_cluster
            y_hat[cand_idx[pos_mask]] = 1
            centers = sorted(float(c) for c in raw_centers.tolist())
            high_thr = float(np.min(cand_vals[pos_mask]))

    order = cand_idx[np.argsort(-scores[cand_idx], kind="mergesort")]
    return {
        "val_max": vmax,
        "energy_transform": energy_transform,
        "n_candidates": int(cand_idx.size),
        "centers": centers,
        "high_cluster_threshold": high_thr,
        "edge_case": edge_case,
        "y_hat": y_hat,
        "candidate_ids": ids[order],
        "candidate_scores": scores[order],
    }


def _lookup_node_templates(
    node_ids: np.ndarray,
    node_types: np.ndarray,
    node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any],
) -> list[Any]:
    """Resolve template key (str or int) for each node ID in `node_ids`."""
    if isinstance(node_templates, np.ndarray):
        return node_templates[node_ids].tolist()
    if callable(node_templates):
        return [node_templates(int(nid), int(node_types[int(nid)])) for nid in node_ids.tolist()]
    if isinstance(node_templates, Mapping):
        return [node_templates.get(int(nid), f"__missing_{int(nid)}__") for nid in node_ids.tolist()]
    return [node_templates[int(nid)] for nid in node_ids.tolist()]


def _extract_node_types_for_ids(
    node_ids: np.ndarray,
    node_types: np.ndarray | Mapping[int, int],
) -> np.ndarray:
    if isinstance(node_types, Mapping):
        return np.array([int(node_types[int(nid)]) for nid in node_ids.tolist()], dtype=np.int8)
    nt_arr = np.asarray(node_types, dtype=np.int8)
    return nt_arr[node_ids]


class CoAnomalyDetector:
    """Backbone-agnostic Innovation 3 detector (`AsymAttr` + `CoSubgraph v2.1`).

    Parameters
    ----------
    use_asym_attr : bool, default=True
        Enable Module A (TRAIN-familiarity decayed asymmetric attribution).
    use_co_subgraph : bool, default=True
        Enable Module B (15-minute causal co-occurrence micro-subgraph detection).
    decay_positive_only : bool, default=True
        v2 Upgrade 1: decay only positive scores (`s > 0`); leave `s <= 0` untouched.
    edge_familiarity_damping : bool, default=True
        v2.1 Refinement A: compute dual-endpoint geometric familiarity edge scores
        `s_edge(e) = sqrt(gamma(u)*gamma(v)) * s(e)` (on `s(e) > 0`), freeze `tau_ev`
        strictly on VAL `s_edge`, and use `x_p = max(s_edge(e) - tau_ev)_+` for
        template-pair energy, while keeping active node eligibility on `s_attr > tau_ev`.
    use_template_dedup : bool, default=True
        v2 Upgrade 2: deduplicate micro-subgraph seed edges by normalized entity
        template pair `(min(tpl_u, tpl_v), max(tpl_u, tpl_v))` instead of raw node IDs.
    energy_mode : {"topm_log", "sum"}, default="topm_log"
        v2 Upgrade 2: `"topm_log"` computes quality-dominant log-capped energy
        `mean(top_m(x_p)) * (1 + eta * ln(min(|E_k^tpl|, C_max)))`; `"sum"`
        preserves v1 linear excess-energy summation.
    energy_top_m : int, default=2
        Number of strongest heterogeneous template edges averaged in `"topm_log"` mode.
    energy_eta : float, default=0.25
        Log-diversity multiplier `eta` in `"topm_log"` mode.
    energy_c_max : int, default=10
        Cap `C_max` on heterogeneous template edge count inside `ln(min(|E_k^tpl|, C_max))`.
    enable_causal_bridge : bool, default=True
        v2 Upgrade 3: enable vectorized 1-hop non-Hub causal bridging across full-split
        events within `<= window_seconds` (bridge nodes never enter `V_k^active`).
    bridge_max_deg : int | None, default=50
        v2.1 Refinement B: maximum unique neighbor degree in the split for a 1-hop
        common-neighbor bridge node `w` (nodes with `unique_deg > bridge_max_deg`
        are forbidden from acting as 1-hop bridges; `None` disables this cap).
    bridge_subject_or_unseen_only : bool, default=True
        v2.1 Refinement B: restrict 1-hop common-neighbor bridges `w` to `subject`
        (`node_type == 0`) or unseen passive objects (`c_train == 0`), forbidding
        seen benign files/netflows from bridging unrelated processes.
    max_component_span_sec : float | None, default=900.0
        v2.1 Refinement B: non-transitive hard ceiling on component timestamp span
        `max(t) - min(t)` in Union-Find merges (`None` disables span enforcement).
    beta : float, default=1.0
        Familiarity decay slope for seen passive objects (`file` / `netflow`).
    q_ev : float, default=0.9995
        Normal-VAL event quantile used to freeze `tau_ev` when `threshold_mode="quantile"`.
    threshold_mode : {"quantile", "hourly_rate"}, default="quantile"
        Normal-VAL event threshold rule: `"quantile"` freezes `quantile(s_edge^val, q_ev)`;
        `"hourly_rate"` freezes the `k_val`-th largest `s_edge^val` via O(N) `np.partition`
        with `k_val = max(30, min(N-1, round(val_events_per_hour * val_hours)))`.
    val_events_per_hour : float, default=15.0
        Target hourly seed event budget on normal VAL when `threshold_mode="hourly_rate"`.
    window_seconds : float, default=900.0
        Causal co-occurrence merge window in seconds (default 15 minutes = 900s).
    time_unit : str, default="ns"
        Timestamp unit in input `t` arrays: one of `{"s", "ms", "us", "ns"}`.
    hub_train_count_threshold : int, default=1000
        Passive object (`file`/`netflow`) TRAIN template frequency threshold above
        which a node is marked as a non-bridgeable Hub.
    hub_degree_threshold : int, default=500
        Unique undirected neighbor degree threshold (in current split full graph)
        above which any node is marked as a non-bridgeable Hub.
    min_unique_edges : int, default=2
        Minimum heterogeneous template pairs `|E_k^tpl|` (when `use_template_dedup=True`)
        or unique node pairs `|E_k^uniq|` (when `False`) required for a micro-subgraph.
    min_active_nodes : int, default=3
        Minimum active seed nodes `|V_k^active|` required for a micro-subgraph.
    topk : int, default=5
        Top-K events for auxiliary `topk_mean` node aggregation.
    kmeans_top_K : int, default=20
        Top-K pool size for exact ORTHRUS `ExactKM20` rule (when `use_co_subgraph=False`).
    kmeans_energy_transform : {"raw", "log1p"}, default="raw"
        Optional monotonic tail-damping transform applied to candidate subgraph
        energies `S(G_k)` before 1D `KMeans(K=2)` in `Subgraph_VMax+KM` (used
        when `subgraph_gating_mode="kmeans"`).
        `"raw"` clusters `S(G_k)` directly (default, backward-compatible);
        `"log1p"` clusters `log(1 + S(G_k))` without altering subgraph ordering.
    subgraph_gating_mode : {"kmeans", "peak_anchor_asym", "peak_anchor_raw"}, default="kmeans"
        Subgraph-level alerting gate:
        - `"kmeans"` (default, 100% backward-compatible): `S(G_k) > S_max_val`
          followed by 1D `KMeans(K=2)` over candidate subgraph energies.
        - `"peak_anchor_asym"` (v2.2 Peak-Anchored Hysteresis Gating): replaces
          TEST-side 1D KMeans(K=2); alerts a qualifying subgraph `G_k` iff at
          least one active node `v in V_k^active` satisfies
          `s_asym(v) > peak_anchor_alpha * val_max_node_asym_`.
        - `"peak_anchor_raw"`: same hysteresis rule using un-attenuated node
          scores `s_raw(v) > peak_anchor_alpha * val_max_node_raw_`.
    peak_anchor_alpha : float, default=1.05
        Safety margin multiplier `alpha > 0` applied to the frozen VAL maximum
        node score in peak-anchored hysteresis gating (`tau_high = alpha * val_max_node`).
    random_state : int, default=0
        Deterministic seed for 1D K-means (`n_clusters=2, n_init=10`).
    """

    def __init__(
        self,
        *,
        use_asym_attr: bool = True,
        use_co_subgraph: bool = True,
        decay_positive_only: bool = True,
        edge_familiarity_damping: bool = True,
        use_template_dedup: bool = True,
        energy_mode: str = "topm_log",
        energy_top_m: int = 2,
        energy_eta: float = 0.25,
        energy_c_max: int = 10,
        enable_causal_bridge: bool = True,
        bridge_max_deg: int | None = 50,
        bridge_subject_or_unseen_only: bool = True,
        max_component_span_sec: float | None = 900.0,
        beta: float = 1.0,
        q_ev: float = 0.9995,
        threshold_mode: str = "quantile",
        val_events_per_hour: float = 15.0,
        window_seconds: float = 900.0,
        time_unit: str = "ns",
        hub_train_count_threshold: int = 1000,
        hub_degree_threshold: int = 500,
        min_unique_edges: int = 2,
        min_active_nodes: int = 3,
        topk: int = 5,
        kmeans_top_K: int = 20,
        kmeans_energy_transform: Literal["raw", "log1p"] = "raw",
        subgraph_gating_mode: Literal[
            "kmeans",
            "peak_anchor_asym",
            "peak_anchor_raw",
            "val_comp_or_win1h_top2",
            "val_comp_max_or_win1h_top2",
        ] = "kmeans",
        peak_anchor_alpha: float = 1.05,
        random_state: int = 0,
    ) -> None:
        if time_unit not in TIME_UNIT_SCALES:
            raise ValueError(
                f"Unsupported time_unit={time_unit!r}; expected one of {tuple(TIME_UNIT_SCALES)}"
            )
        if energy_mode not in ("topm_log", "sum"):
            raise ValueError(f"Unsupported energy_mode={energy_mode!r}; expected 'topm_log' or 'sum'")
        if kmeans_energy_transform not in ("raw", "log1p"):
            raise ValueError(
                f"Unsupported kmeans_energy_transform={kmeans_energy_transform!r}; expected 'raw' or 'log1p'"
            )
        if subgraph_gating_mode not in (
            "kmeans",
            "peak_anchor_asym",
            "peak_anchor_raw",
            "val_comp_or_win1h_top2",
            "val_comp_max_or_win1h_top2",
        ):
            raise ValueError(
                f"Unsupported subgraph_gating_mode={subgraph_gating_mode!r}; "
                "expected 'kmeans', 'peak_anchor_asym', 'peak_anchor_raw', "
                "'val_comp_or_win1h_top2', or 'val_comp_max_or_win1h_top2'"
            )
        if not np.isfinite(float(peak_anchor_alpha)) or float(peak_anchor_alpha) <= 0.0:
            raise ValueError(f"peak_anchor_alpha must be finite and > 0, got {peak_anchor_alpha}")
        if not (0.0 < float(q_ev) < 1.0):
            raise ValueError(f"q_ev must be in (0, 1), got {q_ev}")
        if threshold_mode not in ("quantile", "hourly_rate"):
            raise ValueError(
                f"Unsupported threshold_mode={threshold_mode!r}; expected 'quantile' or 'hourly_rate'"
            )
        if float(val_events_per_hour) <= 0.0:
            raise ValueError(f"val_events_per_hour must be > 0, got {val_events_per_hour}")
        if float(beta) < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if float(window_seconds) < 0.0:
            raise ValueError(f"window_seconds must be >= 0, got {window_seconds}")
        if int(energy_top_m) < 1:
            raise ValueError(f"energy_top_m must be >= 1, got {energy_top_m}")
        if int(energy_c_max) < 1:
            raise ValueError(f"energy_c_max must be >= 1, got {energy_c_max}")
        if bridge_max_deg is not None and int(bridge_max_deg) < 0:
            raise ValueError(f"bridge_max_deg must be >= 0 or None, got {bridge_max_deg}")
        if max_component_span_sec is not None and float(max_component_span_sec) < 0.0:
            raise ValueError(
                f"max_component_span_sec must be >= 0 or None, got {max_component_span_sec}"
            )

        self.use_asym_attr = bool(use_asym_attr)
        self.use_co_subgraph = bool(use_co_subgraph)
        self.decay_positive_only = bool(decay_positive_only)
        self.edge_familiarity_damping = bool(edge_familiarity_damping)
        self.use_template_dedup = bool(use_template_dedup)
        self.energy_mode = str(energy_mode)
        self.energy_top_m = int(energy_top_m)
        self.energy_eta = float(energy_eta)
        self.energy_c_max = int(energy_c_max)
        self.enable_causal_bridge = bool(enable_causal_bridge)
        self.bridge_max_deg = None if bridge_max_deg is None else int(bridge_max_deg)
        self.bridge_subject_or_unseen_only = bool(bridge_subject_or_unseen_only)
        self.max_component_span_sec = (
            None if max_component_span_sec is None else float(max_component_span_sec)
        )
        self.beta = float(beta)
        self.q_ev = float(q_ev)
        self.threshold_mode = str(threshold_mode)
        self.val_events_per_hour = float(val_events_per_hour)
        self.window_seconds = float(window_seconds)
        self.time_unit = str(time_unit)
        self.time_scale = int(TIME_UNIT_SCALES[self.time_unit])
        self.window_ticks = int(round(self.window_seconds * self.time_scale))
        self.max_component_span_ticks = (
            None
            if self.max_component_span_sec is None
            else int(round(self.max_component_span_sec * self.time_scale))
        )
        self.hub_train_count_threshold = int(hub_train_count_threshold)
        self.hub_degree_threshold = int(hub_degree_threshold)
        self.min_unique_edges = int(min_unique_edges)
        self.min_active_nodes = int(min_active_nodes)
        self.topk = int(topk)
        self.kmeans_top_K = int(kmeans_top_K)
        self.kmeans_energy_transform: Literal["raw", "log1p"] = kmeans_energy_transform
        self.subgraph_gating_mode: Literal[
            "kmeans",
            "peak_anchor_asym",
            "peak_anchor_raw",
            "val_comp_or_win1h_top2",
            "val_comp_max_or_win1h_top2",
        ] = subgraph_gating_mode
        self.peak_anchor_alpha = float(peak_anchor_alpha)
        self.random_state = int(random_state)

        # Strictly TRAIN-only fitted state
        self.train_template_counts_: dict[Any, int] = {}
        self.train_events_count_: int = 0
        self.train_fitted_: bool = False

        # Strictly VAL-only frozen state
        self.tau_ev_: float | None = None
        self.val_max_subgraph_energy_: float = 0.0
        self.val_subgraph_count_: int = 0
        self.val_subgraph_energies_: np.ndarray = np.empty(0, dtype=np.float64)
        self.val_node_max_threshold_: float = float("-inf")
        self.val_max_node_asym_: float = float("-inf")
        self.val_max_node_raw_: float = float("-inf")
        self.val_peak_anchor_threshold_asym_: float = float("-inf")
        self.val_peak_anchor_threshold_raw_: float = float("-inf")
        self.val_comp_max_peak_asym_: float | None = None
        self.val_win1h_top1_asym_: float = float("-inf")
        self.val_win1h_top2_asym_: float = float("-inf")
        self.val_c1f_fallback_used_: bool = False
        self.val_c1f_threshold_asym_: float = float("-inf")
        self.val_c1f_max_ref_asym_: float = float("-inf")
        self.val_c1f_max_threshold_asym_: float = float("-inf")
        self.val_c1f_max_floor_used_: bool = False
        self.val_top5_mean_threshold_: float = float("-inf")
        self.val_node_mean_threshold_: float = float("-inf")
        self.val_summary_: dict[str, Any] = {}
        self.val_fitted_: bool = False

    def fit_train_familiarity(
        self,
        train_src: np.ndarray,
        train_dst: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any],
    ) -> "CoAnomalyDetector":
        """Count normalized entity template occurrences strictly over TRAIN normal events."""
        s = np.asarray(train_src, dtype=np.int64)
        d = np.asarray(train_dst, dtype=np.int64)
        if s.shape != d.shape:
            raise ValueError("train_src and train_dst must have identical shapes")

        counts_map: dict[Any, int] = {}
        if s.size > 0:
            all_nodes = np.concatenate((s, d))
            uniq_nids, node_counts = np.unique(all_nodes, return_counts=True)
            if isinstance(node_templates, np.ndarray) and np.issubdtype(node_templates.dtype, np.integer):
                tpl_ids = node_templates[uniq_nids].astype(np.int64, copy=False)
                uniq_tpls, inv = np.unique(tpl_ids, return_inverse=True)
                tpl_totals = np.bincount(inv, weights=node_counts.astype(np.float64))
                for tid, tot in zip(uniq_tpls.tolist(), tpl_totals.tolist()):
                    counts_map[int(tid)] = int(round(tot))
            else:
                nts_for_lookup = (
                    node_types
                    if isinstance(node_types, np.ndarray)
                    else np.empty(0, dtype=np.int8)
                )
                if callable(node_templates) and isinstance(node_types, Mapping):
                    tpls = [node_templates(int(nid), int(node_types[int(nid)])) for nid in uniq_nids.tolist()]
                else:
                    tpls = _lookup_node_templates(uniq_nids, nts_for_lookup, node_templates)
                for tpl, cnt in zip(tpls, node_counts.tolist()):
                    counts_map[tpl] = counts_map.get(tpl, 0) + int(cnt)

        self.train_template_counts_ = counts_map
        self.train_events_count_ = int(s.size)
        self.train_fitted_ = True
        return self

    def compute_node_gamma_and_train_counts(
        self,
        node_ids: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-node familiarity decay `gamma(v)` and TRAIN template counts `c_train(tpl(v))`."""
        ids = np.asarray(node_ids, dtype=np.int64)
        n = int(ids.size)
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

        nts = _extract_node_types_for_ids(ids, node_types)
        train_counts = np.zeros(n, dtype=np.int64)

        if self.train_fitted_ and self.train_template_counts_ and node_templates is not None:
            nts_for_lookup = (
                node_types if isinstance(node_types, np.ndarray) else np.empty(0, dtype=np.int8)
            )
            if callable(node_templates) and isinstance(node_types, Mapping):
                tpls = [node_templates(int(nid), int(node_types[int(nid)])) for nid in ids.tolist()]
            else:
                tpls = _lookup_node_templates(ids, nts_for_lookup, node_templates)
            tc_map = self.train_template_counts_
            train_counts = np.fromiter(
                (tc_map.get(tpl, 0) for tpl in tpls),
                dtype=np.int64,
                count=n,
            )

        gamma = np.ones(n, dtype=np.float64)
        if self.use_asym_attr:
            passive_seen = ((nts == 1) | (nts == 2)) & (train_counts > 0)
            if np.any(passive_seen):
                gamma[passive_seen] = 1.0 / (
                    1.0 + self.beta * np.log1p(train_counts[passive_seen].astype(np.float64))
                )
        return gamma, train_counts

    def _map_per_node_to_endpoints(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        uniq_nodes: np.ndarray,
        node_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if uniq_nodes.size == 0 or src.size == 0:
            return np.empty(0, dtype=node_values.dtype), np.empty(0, dtype=node_values.dtype)
        min_id = int(uniq_nodes[0])
        max_id = int(uniq_nodes[-1])
        if min_id >= 0 and max_id < 10_000_000:
            lut = np.zeros(max_id + 1, dtype=node_values.dtype)
            lut[uniq_nodes] = node_values
            return lut[src], lut[dst]
        src_idx = np.searchsorted(uniq_nodes, src)
        dst_idx = np.searchsorted(uniq_nodes, dst)
        return node_values[src_idx], node_values[dst_idx]

    def _compute_edge_scores(
        self,
        scores: np.ndarray,
        g_src: np.ndarray,
        g_dst: np.ndarray,
    ) -> np.ndarray:
        """Compute edge-level familiarity-damped scores `sqrt(gamma_u * gamma_v) * s` when enabled."""
        sc = np.asarray(scores, dtype=np.float64)
        if self.use_asym_attr and self.edge_familiarity_damping:
            w_edge = np.sqrt(np.asarray(g_src, dtype=np.float64) * np.asarray(g_dst, dtype=np.float64))
            return apply_asymmetric_attribution(sc, w_edge, decay_positive_only=self.decay_positive_only)
        return sc

    def _compute_val_threshold(
        self,
        scores: np.ndarray,
        timestamps: np.ndarray,
    ) -> tuple[float, dict[str, Any]]:
        """Freeze VAL event threshold via `quantile` or O(N) scale-invariant `hourly_rate`."""
        sc = np.asarray(scores, dtype=np.float64)
        if self.threshold_mode == "quantile":
            return float(np.quantile(sc, self.q_ev)), {"val_hours": None, "val_k_budget": None}

        ts = np.asarray(timestamps, dtype=np.int64)
        span_ticks = int(np.max(ts)) - int(np.min(ts))
        val_hours = max(float(span_ticks) / (3600.0 * float(self.time_scale)), 1.0)
        n = int(sc.size)
        if n <= 1:
            return float(sc[0]), {"val_hours": val_hours, "val_k_budget": 0}
        raw_budget = int(round(self.val_events_per_hour * val_hours))
        k_val = max(1, min(n - 1, max(30, raw_budget)))
        tau = float(np.partition(sc, n - k_val)[n - k_val])
        return tau, {"val_hours": val_hours, "val_k_budget": k_val}

    def _encode_node_templates(
        self,
        node_ids: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any] | None,
    ) -> dict[int, int]:
        """Map a subset of node IDs to compact integer template IDs for O(1) pair deduplication."""
        n = int(node_ids.size)
        if n == 0:
            return {}
        if node_templates is None:
            return {int(nid): int(nid) for nid in node_ids.tolist()}

        nts_for_lookup = (
            node_types if isinstance(node_types, np.ndarray) else np.empty(0, dtype=np.int8)
        )
        if callable(node_templates) and isinstance(node_types, Mapping):
            tpls = [node_templates(int(nid), int(node_types[int(nid)])) for nid in node_ids.tolist()]
        else:
            tpls = _lookup_node_templates(node_ids, nts_for_lookup, node_templates)

        tpl_to_id: dict[Any, int] = {}
        out: dict[int, int] = {}
        for nid, tpl in zip(node_ids.tolist(), tpls):
            tid = tpl_to_id.get(tpl)
            if tid is None:
                tid = len(tpl_to_id)
                tpl_to_id[tpl] = tid
            out[int(nid)] = tid
        return out

    def _apply_1hop_causal_bridge(
        self,
        *,
        full_src: np.ndarray,
        full_dst: np.ndarray,
        full_t: np.ndarray,
        uniq_nodes: np.ndarray,
        node_is_hub: np.ndarray,
        node_can_bridge: np.ndarray,
        seed_events_by_node: dict[int, tuple[list[int], list[int]]],
        union_fn: Callable[[int, int], bool],
    ) -> dict[str, int]:
        """Vectorized 1-hop non-Hub causal bridging across full-split events.

        Strictly enforces:
        - Hub isolation (`~node_is_hub`) on direct links;
        - Bridge eligibility (`node_can_bridge`: `~is_hub`, `unique_deg <= bridge_max_deg`,
          and `subject` or `c_train == 0` when enabled) on 1-hop common neighbors `w`;
        - `V_k^active <= V_seed` (bridge nodes `w` never enter seed edges).
        """
        if not seed_events_by_node or full_src.size == 0:
            return {"direct_bridge_merges": 0, "common_neighbor_bridge_merges": 0}

        win_ticks = self.window_ticks
        min_id = int(uniq_nodes[0])
        max_id = int(uniq_nodes[-1])
        use_dense = min_id >= 0 and max_id < 10_000_000

        if use_dense:
            lut_size = max_id + 1
            hub_lut = np.zeros(lut_size, dtype=bool)
            hub_lut[uniq_nodes] = node_is_hub
            bridge_lut = np.zeros(lut_size, dtype=bool)
            bridge_lut[uniq_nodes] = node_can_bridge
            seed_nonhub_lut = np.zeros(lut_size, dtype=bool)
            tmin_lut = np.zeros(lut_size, dtype=np.int64)
            tmax_lut = np.full(lut_size, -1, dtype=np.int64)
            for nid, (ts_list, _) in seed_events_by_node.items():
                if not hub_lut[nid]:
                    seed_nonhub_lut[nid] = True
                    tmin_lut[nid] = ts_list[0] - win_ticks
                    tmax_lut[nid] = ts_list[-1] + win_ticks
            is_seed_s = seed_nonhub_lut[full_src]
            is_seed_d = seed_nonhub_lut[full_dst]
            can_br_s = bridge_lut[full_src]
            can_br_d = bridge_lut[full_dst]
        else:
            s_idx = np.searchsorted(uniq_nodes, full_src)
            d_idx = np.searchsorted(uniq_nodes, full_dst)
            can_br_s = node_can_bridge[s_idx]
            can_br_d = node_can_bridge[d_idx]
            seed_mask_u = np.zeros(uniq_nodes.size, dtype=bool)
            tmin_u = np.zeros(uniq_nodes.size, dtype=np.int64)
            tmax_u = np.full(uniq_nodes.size, -1, dtype=np.int64)
            for nid, (ts_list, _) in seed_events_by_node.items():
                pos = int(np.searchsorted(uniq_nodes, nid))
                if not node_is_hub[pos]:
                    seed_mask_u[pos] = True
                    tmin_u[pos] = ts_list[0] - win_ticks
                    tmax_u[pos] = ts_list[-1] + win_ticks
            is_seed_s = seed_mask_u[s_idx]
            is_seed_d = seed_mask_u[d_idx]

        def _matched_seed_edges(nid: int, ev_ts: int) -> list[int]:
            ts_list, e_list = seed_events_by_node[nid]
            lo = bisect_left(ts_list, ev_ts - win_ticks)
            hi = bisect_right(ts_list, ev_ts + win_ticks)
            if lo >= hi:
                return []
            return e_list[lo:hi]

        non_self = full_src != full_dst

        # --- Bridge 2a: Direct link between two distinct non-Hub seed nodes ---
        direct_mask = is_seed_s & is_seed_d & non_self
        direct_merges = 0
        if np.any(direct_mask):
            ds = full_src[direct_mask]
            dd = full_dst[direct_mask]
            dt = full_t[direct_mask]
            if use_dense:
                in_win = (
                    (dt >= tmin_lut[ds])
                    & (dt <= tmax_lut[ds])
                    & (dt >= tmin_lut[dd])
                    & (dt <= tmax_lut[dd])
                )
            else:
                ds_pos = np.searchsorted(uniq_nodes, ds)
                dd_pos = np.searchsorted(uniq_nodes, dd)
                in_win = (
                    (dt >= tmin_u[ds_pos])
                    & (dt <= tmax_u[ds_pos])
                    & (dt >= tmin_u[dd_pos])
                    & (dt <= tmax_u[dd_pos])
                )
            if np.any(in_win):
                ds = ds[in_win]
                dd = dd[in_win]
                dt = dt[in_win]
                for u, v, ts in zip(ds.tolist(), dd.tolist(), dt.tolist()):
                    mu = _matched_seed_edges(u, ts)
                    if not mu:
                        continue
                    mv = _matched_seed_edges(v, ts)
                    if not mv:
                        continue
                    anchor_v = mv[0]
                    for eu in mu:
                        if union_fn(eu, anchor_v):
                            direct_merges += 1
                    anchor_u = mu[0]
                    for ev in mv[1:]:
                        if union_fn(anchor_u, ev):
                            direct_merges += 1

        # --- Bridge 2b: Shared 1-hop eligible bridge neighbor `w` within <= window ---
        c1_mask = is_seed_s & can_br_d & non_self
        c2_mask = is_seed_d & can_br_s & non_self
        n1 = int(np.sum(c1_mask))
        n2 = int(np.sum(c2_mask))
        common_merges = 0

        if n1 + n2 > 0:
            if n1 > 0 and n2 > 0:
                seed_arr = np.concatenate((full_src[c1_mask], full_dst[c2_mask]))
                bridge_arr = np.concatenate((full_dst[c1_mask], full_src[c2_mask]))
                time_arr = np.concatenate((full_t[c1_mask], full_t[c2_mask]))
            elif n1 > 0:
                seed_arr = full_src[c1_mask]
                bridge_arr = full_dst[c1_mask]
                time_arr = full_t[c1_mask]
            else:
                seed_arr = full_dst[c2_mask]
                bridge_arr = full_src[c2_mask]
                time_arr = full_t[c2_mask]

            if use_dense:
                in_win_b = (time_arr >= tmin_lut[seed_arr]) & (time_arr <= tmax_lut[seed_arr])
            else:
                sa_pos = np.searchsorted(uniq_nodes, seed_arr)
                in_win_b = (time_arr >= tmin_u[sa_pos]) & (time_arr <= tmax_u[sa_pos])

            if np.any(in_win_b):
                seed_arr = seed_arr[in_win_b]
                bridge_arr = bridge_arr[in_win_b]
                time_arr = time_arr[in_win_b]

                if use_dense and max_id < (1 << 31):
                    wa_packed = (bridge_arr << 32) | seed_arr
                    uniq_wa = np.unique(wa_packed)
                    uniq_w = uniq_wa >> 32
                    w_seed_deg = np.bincount(uniq_w, minlength=max_id + 1)
                    multi_seed_mask = w_seed_deg[bridge_arr] >= 2
                else:
                    wa_pairs = np.empty(seed_arr.size, dtype=[("w", np.int64), ("a", np.int64)])
                    wa_pairs["w"] = bridge_arr
                    wa_pairs["a"] = seed_arr
                    uniq_wa = np.unique(wa_pairs)
                    uw, uc = np.unique(uniq_wa["w"], return_counts=True)
                    valid_w = uw[uc >= 2]
                    multi_seed_mask = np.isin(bridge_arr, valid_w)

                if np.any(multi_seed_mask):
                    seed_arr = seed_arr[multi_seed_mask]
                    bridge_arr = bridge_arr[multi_seed_mask]
                    time_arr = time_arr[multi_seed_mask]

                    order_b = np.lexsort((time_arr, bridge_arr))
                    b_sorted = bridge_arr[order_b].tolist()
                    s_sorted = seed_arr[order_b].tolist()
                    t_sorted = time_arr[order_b].tolist()

                    prev_w = -1
                    prev_ts = 0
                    prev_edge = -1

                    for w, a, ts in zip(b_sorted, s_sorted, t_sorted):
                        matched = _matched_seed_edges(a, ts)
                        if not matched:
                            continue
                        cur_edge = matched[0]
                        if len(matched) > 1:
                            for extra_e in matched[1:]:
                                union_fn(cur_edge, extra_e)

                        if w == prev_w:
                            if (ts - prev_ts) <= win_ticks:
                                if union_fn(prev_edge, cur_edge):
                                    common_merges += 1
                            prev_ts = ts
                            prev_edge = cur_edge
                        else:
                            prev_w = w
                            prev_ts = ts
                            prev_edge = cur_edge

        return {
            "direct_bridge_merges": direct_merges,
            "common_neighbor_bridge_merges": common_merges,
        }

    def _compute_subgraph_energy(self, excess_values: list[float]) -> float:
        if not excess_values:
            return 0.0
        if self.energy_mode == "sum":
            return float(sum(excess_values))
        excess_values.sort(reverse=True)
        m_eff = min(self.energy_top_m, len(excess_values))
        top_m_mean = float(sum(excess_values[:m_eff])) / float(m_eff)
        capped_count = min(len(excess_values), self.energy_c_max)
        diversity = 1.0 + self.energy_eta * float(np.log(float(max(1, capped_count))))
        return top_m_mean * diversity

    def _extract_micro_subgraphs(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        timestamps: np.ndarray,
        event_scores: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any] | None,
        *,
        tau_ev: float,
        uniq_nodes: np.ndarray,
        node_gamma: np.ndarray,
        node_train_counts: np.ndarray,
        return_details: bool = False,
        precomputed_degrees: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Execute seed filtering, Hub/bridge isolation, span-bounded 15-min UF, and v2.1 scoring."""
        s = np.asarray(src, dtype=np.int64)
        d = np.asarray(dst, dtype=np.int64)
        t = np.asarray(timestamps, dtype=np.int64)
        sc = np.asarray(event_scores, dtype=np.float64)

        if s.size == 0 or uniq_nodes.size == 0:
            return {
                "n_candidate_edges": 0,
                "n_seed_nodes": 0,
                "n_raw_components": 0,
                "n_hub_nodes": 0,
                "direct_bridge_merges": 0,
                "common_neighbor_bridge_merges": 0,
                "span_rejected_merges": 0,
                "subgraphs": [],
                "subgraph_energies": np.empty(0, dtype=np.float64),
                "node_degrees": np.zeros(uniq_nodes.size, dtype=np.int64),
                "node_is_hub": np.zeros(uniq_nodes.size, dtype=bool),
            }

        # Step 1: Full-split unique neighbor degrees, Bridge Hub flags, and v2.1 bridge eligibility
        if precomputed_degrees is not None:
            full_deg = precomputed_degrees
        else:
            _, full_deg = compute_unique_neighbor_degrees(s, d, node_ids=uniq_nodes)
        nts = _extract_node_types_for_ids(uniq_nodes, node_types)
        is_train_pub_hub = ((nts == 1) | (nts == 2)) & (node_train_counts > self.hub_train_count_threshold)
        is_deg_hub = full_deg > self.hub_degree_threshold
        node_is_hub = is_train_pub_hub | is_deg_hub

        node_can_bridge = ~node_is_hub
        if self.bridge_max_deg is not None:
            node_can_bridge = node_can_bridge & (full_deg <= self.bridge_max_deg)
        if self.bridge_subject_or_unseen_only:
            node_can_bridge = node_can_bridge & ((nts == 0) | (node_train_counts == 0))

        # Step 2: Filter seed anomalous edges with v2/v2.1 endpoint attribution + edge damping
        g_src, g_dst = self._map_per_node_to_endpoints(s, d, uniq_nodes, node_gamma)
        attr_src = apply_asymmetric_attribution(sc, g_src, decay_positive_only=self.decay_positive_only)
        attr_dst = apply_asymmetric_attribution(sc, g_dst, decay_positive_only=self.decay_positive_only)
        max_attr = np.maximum(attr_src, attr_dst)

        if self.edge_familiarity_damping and self.use_asym_attr:
            edge_eff = self._compute_edge_scores(sc, g_src, g_dst)
            cand_mask = (edge_eff > tau_ev) & (max_attr > tau_ev)
        else:
            edge_eff = max_attr
            cand_mask = (sc > tau_ev) & (max_attr > tau_ev)

        cand_idx = np.flatnonzero(cand_mask)

        if cand_idx.size == 0:
            return {
                "n_candidate_edges": 0,
                "n_seed_nodes": 0,
                "n_raw_components": 0,
                "n_hub_nodes": int(np.sum(node_is_hub)),
                "direct_bridge_merges": 0,
                "common_neighbor_bridge_merges": 0,
                "span_rejected_merges": 0,
                "subgraphs": [],
                "subgraph_energies": np.empty(0, dtype=np.float64),
                "node_degrees": full_deg,
                "node_is_hub": node_is_hub,
            }

        # Step 3a: Sort seed edges ascending & direct Union-Find with hard component span cap
        cand_t = t[cand_idx]
        order = np.argsort(cand_t, kind="mergesort")
        ordered_idx = cand_idx[order]

        c_src = s[ordered_idx]
        c_dst = d[ordered_idx]
        c_t = t[ordered_idx]
        c_sc = sc[ordered_idx]
        c_asrc = attr_src[ordered_idx]
        c_adst = attr_dst[ordered_idx]
        c_eff = edge_eff[ordered_idx]

        hub_src, hub_dst = self._map_per_node_to_endpoints(c_src, c_dst, uniq_nodes, node_is_hub)

        k_edges = int(ordered_idx.size)
        parent = list(range(k_edges))
        rank = [0] * k_edges
        c_t_list = c_t.tolist()
        comp_tmin = list(c_t_list)
        comp_tmax = list(c_t_list)
        max_span_ticks = self.max_component_span_ticks
        span_rejected = [0]

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> bool:
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            new_min = comp_tmin[ra] if comp_tmin[ra] < comp_tmin[rb] else comp_tmin[rb]
            new_max = comp_tmax[ra] if comp_tmax[ra] > comp_tmax[rb] else comp_tmax[rb]
            if max_span_ticks is not None and (new_max - new_min) > max_span_ticks:
                span_rejected[0] += 1
                return False
            if rank[ra] < rank[rb]:
                parent[ra] = rb
                winner = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
                winner = ra
            else:
                parent[rb] = ra
                rank[ra] += 1
                winner = ra
            comp_tmin[winner] = new_min
            comp_tmax[winner] = new_max
            return True

        win_ticks = self.window_ticks
        last_edge: dict[int, tuple[int, int]] = {}
        seed_events_by_node: dict[int, tuple[list[int], list[int]]] = {}

        c_src_list = c_src.tolist()
        c_dst_list = c_dst.tolist()
        c_asrc_list = c_asrc.tolist()
        c_adst_list = c_adst.tolist()
        hub_src_list = hub_src.tolist()
        hub_dst_list = hub_dst.tolist()

        for i in range(k_edges):
            u = c_src_list[i]
            v = c_dst_list[i]
            ts = c_t_list[i]

            if not hub_src_list[i]:
                prev = last_edge.get(u)
                if prev is not None and (ts - prev[1]) <= win_ticks:
                    union(prev[0], i)
                last_edge[u] = (i, ts)

            if v != u and not hub_dst_list[i]:
                prev = last_edge.get(v)
                if prev is not None and (ts - prev[1]) <= win_ticks:
                    union(prev[0], i)
                last_edge[v] = (i, ts)

            if c_asrc_list[i] > tau_ev:
                rec_u = seed_events_by_node.get(u)
                if rec_u is None:
                    seed_events_by_node[u] = ([ts], [i])
                else:
                    rec_u[0].append(ts)
                    rec_u[1].append(i)
            if v != u and c_adst_list[i] > tau_ev:
                rec_v = seed_events_by_node.get(v)
                if rec_v is None:
                    seed_events_by_node[v] = ([ts], [i])
                else:
                    rec_v[0].append(ts)
                    rec_v[1].append(i)

        # Step 3b: Optional vectorized 1-hop gated causal bridging across full-split events
        bridge_stats = {"direct_bridge_merges": 0, "common_neighbor_bridge_merges": 0}
        if self.enable_causal_bridge and k_edges >= 2:
            bridge_stats = self._apply_1hop_causal_bridge(
                full_src=s,
                full_dst=d,
                full_t=t,
                uniq_nodes=uniq_nodes,
                node_is_hub=node_is_hub,
                node_can_bridge=node_can_bridge,
                seed_events_by_node=seed_events_by_node,
                union_fn=union,
            )

        # Group seed edge indices by final component root (bridge nodes NEVER enter comp_edges!)
        comp_edges: dict[int, list[int]] = {}
        for i in range(k_edges):
            r = find(i)
            grp = comp_edges.get(r)
            if grp is None:
                comp_edges[r] = [i]
            else:
                grp.append(i)

        # Encode normalized template IDs ONLY for nodes appearing in seed edges
        cand_nodes = np.unique(np.concatenate((c_src, c_dst)))
        node_to_tpl_id = (
            self._encode_node_templates(cand_nodes, node_types, node_templates)
            if self.use_template_dedup
            else {}
        )

        # Step 4: Template-pair deduplication, co-occurrence filter, & v2/v2.1 energy
        c_sc_list = c_sc.tolist()
        c_eff_list = c_eff.tolist()

        qualifying: list[dict[str, Any]] = []
        for edge_indices in comp_edges.values():
            node_pair_max_excess: dict[tuple[int, int], float] = {}
            tpl_pair_max_excess: dict[tuple[int, int], float] = {}
            pair_best_raw: dict[tuple[int, int], tuple[float, int, int, int]] = {}
            node_max_attr: dict[int, float] = {}

            start_ts = c_t_list[edge_indices[0]]
            end_ts = c_t_list[edge_indices[-1]]

            for ei in edge_indices:
                u = c_src_list[ei]
                v = c_dst_list[ei]
                sc_e = c_sc_list[ei]
                au = c_asrc_list[ei]
                av = c_adst_list[ei]
                exc = c_eff_list[ei] - tau_ev
                if exc < 0.0:
                    exc = 0.0

                npair = (u, v) if u <= v else (v, u)
                prev_np = node_pair_max_excess.get(npair)
                if prev_np is None or exc > prev_np:
                    node_pair_max_excess[npair] = exc
                    if return_details:
                        pair_best_raw[npair] = (sc_e, u, v, c_t_list[ei])

                if self.use_template_dedup:
                    tu = node_to_tpl_id[u]
                    tv = node_to_tpl_id[v]
                    tpair = (tu, tv) if tu <= tv else (tv, tu)
                    prev_tp = tpl_pair_max_excess.get(tpair)
                    if prev_tp is None or exc > prev_tp:
                        tpl_pair_max_excess[tpair] = exc

                prev_au = node_max_attr.get(u)
                if prev_au is None or au > prev_au:
                    node_max_attr[u] = au
                prev_av = node_max_attr.get(v)
                if prev_av is None or av > prev_av:
                    node_max_attr[v] = av

            n_uniq_node_edges = len(node_pair_max_excess)
            n_tpl_edges = len(tpl_pair_max_excess) if self.use_template_dedup else n_uniq_node_edges
            if n_tpl_edges < self.min_unique_edges:
                continue

            # Strictly restrict active nodes to active seed nodes (`max_attr > tau_ev`)
            active_nodes: list[int] = []
            inactive_nodes: list[int] = []
            for w, max_attr_w in node_max_attr.items():
                if max_attr_w > tau_ev:
                    active_nodes.append(w)
                else:
                    inactive_nodes.append(w)

            if len(active_nodes) < self.min_active_nodes:
                continue

            active_nodes.sort()
            inactive_nodes.sort()
            excess_pool = (
                list(tpl_pair_max_excess.values())
                if self.use_template_dedup
                else list(node_pair_max_excess.values())
            )
            energy = self._compute_subgraph_energy(excess_pool)

            rec: dict[str, Any] = {
                "energy": energy,
                "n_raw_edges": len(edge_indices),
                "n_unique_edges": n_uniq_node_edges,
                "n_template_edges": n_tpl_edges,
                "n_active_nodes": len(active_nodes),
                "n_total_nodes": len(node_max_attr),
                "active_nodes": active_nodes,
                "inactive_nodes": inactive_nodes,
                "start_ts": int(start_ts),
                "end_ts": int(end_ts),
                "duration_seconds": float(end_ts - start_ts) / float(self.time_scale),
            }
            if return_details:
                top_pairs = sorted(
                    node_pair_max_excess.items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )[:20]
                rec["top_unique_edges"] = [
                    {
                        "pair": [int(p[0]), int(p[1])],
                        "excess_energy": float(exc_val),
                        "max_raw_score": float(pair_best_raw[p][0]),
                        "src": int(pair_best_raw[p][1]),
                        "dst": int(pair_best_raw[p][2]),
                        "t": int(pair_best_raw[p][3]),
                    }
                    for p, exc_val in top_pairs
                ]
                rec["top_template_excess"] = [
                    round(float(v), 4) for v in sorted(excess_pool, reverse=True)[:10]
                ]
                rec["node_max_attr_scores"] = {int(w): float(val) for w, val in node_max_attr.items()}
            qualifying.append(rec)

        qualifying.sort(key=lambda r: (-r["energy"], r["active_nodes"][0], r["start_ts"]))
        for sg_id, rec in enumerate(qualifying):
            rec["subgraph_id"] = sg_id

        energies = np.array([r["energy"] for r in qualifying], dtype=np.float64)
        return {
            "n_candidate_edges": k_edges,
            "n_seed_nodes": len(seed_events_by_node),
            "n_raw_components": len(comp_edges),
            "n_hub_nodes": int(np.sum(node_is_hub)),
            "direct_bridge_merges": int(bridge_stats["direct_bridge_merges"]),
            "common_neighbor_bridge_merges": int(bridge_stats["common_neighbor_bridge_merges"]),
            "span_rejected_merges": int(span_rejected[0]),
            "subgraphs": qualifying,
            "subgraph_energies": energies,
            "node_degrees": full_deg,
            "node_is_hub": node_is_hub,
        }

    def fit_val(
        self,
        val_src: np.ndarray,
        val_dst: np.ndarray,
        val_t: np.ndarray,
        val_scores: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any] | None = None,
        *,
        split_cache: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Freeze `tau_ev`, `S_max_val`, and VAL node-max thresholds strictly on normal VAL."""
        s = np.asarray(val_src, dtype=np.int64)
        d = np.asarray(val_dst, dtype=np.int64)
        t = np.asarray(val_t, dtype=np.int64)
        sc = np.asarray(val_scores, dtype=np.float64)
        if not (s.shape == d.shape == t.shape == sc.shape):
            raise ValueError("val_src, val_dst, val_t, and val_scores must have identical shapes")
        if s.size == 0:
            raise ValueError("Cannot fit VAL thresholds on empty VAL split")

        if split_cache is not None and "uniq_nodes" in split_cache:
            uniq_val_nodes = split_cache["uniq_nodes"]
            precomp_deg = split_cache.get("degrees")
        else:
            uniq_val_nodes = np.unique(np.concatenate((s, d)))
            precomp_deg = None

        val_gamma, val_train_counts = self.compute_node_gamma_and_train_counts(
            uniq_val_nodes, node_types, node_templates
        )
        g_src, g_dst = self._map_per_node_to_endpoints(s, d, uniq_val_nodes, val_gamma)

        raw_tau_ev, _ = self._compute_val_threshold(sc, t)
        val_edge_sc = self._compute_edge_scores(sc, g_src, g_dst)
        tau_ev, thr_meta = self._compute_val_threshold(val_edge_sc, t)
        self.tau_ev_ = tau_ev

        val_agg = aggregate_attributed_node_scores(
            s,
            d,
            sc,
            g_src,
            g_dst,
            topk=self.topk,
            decay_positive_only=self.decay_positive_only,
        )
        self.val_node_max_threshold_ = float(np.max(val_agg["node_max"]))
        self.val_max_node_asym_ = self.val_node_max_threshold_
        self.val_max_node_raw_ = float(np.max(sc))
        self.val_peak_anchor_threshold_asym_ = float(self.peak_anchor_alpha * self.val_max_node_asym_)
        self.val_peak_anchor_threshold_raw_ = float(self.peak_anchor_alpha * self.val_max_node_raw_)
        self.val_top5_mean_threshold_ = float(np.max(val_agg["topk_mean"]))
        self.val_node_mean_threshold_ = float(np.max(val_agg["node_mean"]))

        # C1f / C1f-max: 1-hour temporally declustered benign VAL max order stats
        val_ev_attr_s = apply_asymmetric_attribution(sc, g_src, decay_positive_only=self.decay_positive_only)
        val_ev_attr_d = apply_asymmetric_attribution(sc, g_dst, decay_positive_only=self.decay_positive_only)
        val_ev_attr = np.maximum(val_ev_attr_s, val_ev_attr_d)
        win1h_ticks = max(1, int(round(3600.0 * float(self.time_scale))))
        t0_val = int(np.min(t))
        val_bins = (t - t0_val) // win1h_ticks
        uniq_b, inv_b = np.unique(val_bins, return_inverse=True)
        w1h_max = np.full(uniq_b.size, float("-inf"), dtype=np.float64)
        np.maximum.at(w1h_max, inv_b, val_ev_attr)
        w1h_desc = np.sort(w1h_max)[::-1]
        self.val_win1h_top1_asym_ = float(w1h_desc[0])
        self.val_win1h_top2_asym_ = float(w1h_desc[1]) if w1h_desc.size >= 2 else float(w1h_desc[0])

        if self.use_co_subgraph:
            sg_res = self._extract_micro_subgraphs(
                s,
                d,
                t,
                sc,
                node_types,
                node_templates,
                tau_ev=tau_ev,
                uniq_nodes=uniq_val_nodes,
                node_gamma=val_gamma,
                node_train_counts=val_train_counts,
                return_details=False,
                precomputed_degrees=precomp_deg,
            )
            energies = sg_res["subgraph_energies"]
            self.val_subgraph_energies_ = energies
            self.val_subgraph_count_ = int(energies.size)
            self.val_max_subgraph_energy_ = float(np.max(energies)) if energies.size > 0 else 0.0
            if sg_res["subgraphs"]:
                val_nids = val_agg["node_ids"]
                val_nmax = val_agg["node_max"]
                val_sg_peaks = []
                for vsg in sg_res["subgraphs"]:
                    act_arr = np.asarray(vsg["active_nodes"], dtype=np.int64)
                    vpos = np.searchsorted(val_nids, act_arr)
                    val_sg_peaks.append(float(np.max(val_nmax[vpos])))
                self.val_comp_max_peak_asym_ = float(max(val_sg_peaks))
                self.val_c1f_fallback_used_ = False
                self.val_c1f_threshold_asym_ = float(self.peak_anchor_alpha * self.val_comp_max_peak_asym_)
            else:
                self.val_comp_max_peak_asym_ = None
                self.val_c1f_fallback_used_ = True
                self.val_c1f_threshold_asym_ = float(self.peak_anchor_alpha * self.val_win1h_top2_asym_)
            n_val_cand_edges = int(sg_res["n_candidate_edges"])
            n_val_raw_comp = int(sg_res["n_raw_components"])
            n_val_hubs = int(sg_res["n_hub_nodes"])
            n_val_dir_br = int(sg_res["direct_bridge_merges"])
            n_val_cn_br = int(sg_res["common_neighbor_bridge_merges"])
            n_val_span_rej = int(sg_res["span_rejected_merges"])
        else:
            self.val_subgraph_energies_ = np.empty(0, dtype=np.float64)
            self.val_subgraph_count_ = 0
            self.val_max_subgraph_energy_ = 0.0
            self.val_comp_max_peak_asym_ = None
            self.val_c1f_fallback_used_ = True
            self.val_c1f_threshold_asym_ = float(self.peak_anchor_alpha * self.val_win1h_top2_asym_)
            n_val_cand_edges = 0
            n_val_raw_comp = 0
            n_val_hubs = 0
            n_val_dir_br = 0
            n_val_cn_br = 0
            n_val_span_rej = 0

        # Monotonic C1f-max: alpha * max(val_comp_max_peak (0.0 if none), val_win1h_top2)
        val_comp_peak_or_zero = 0.0 if self.val_comp_max_peak_asym_ is None else float(self.val_comp_max_peak_asym_)
        self.val_c1f_max_ref_asym_ = float(max(val_comp_peak_or_zero, float(self.val_win1h_top2_asym_)))
        self.val_c1f_max_threshold_asym_ = float(self.peak_anchor_alpha * self.val_c1f_max_ref_asym_)
        self.val_c1f_max_floor_used_ = bool(
            self.val_comp_max_peak_asym_ is None or float(self.val_win1h_top2_asym_) > float(self.val_comp_max_peak_asym_)
        )

        self.val_fitted_ = True
        self.val_summary_ = {
            "use_asym_attr": self.use_asym_attr,
            "use_co_subgraph": self.use_co_subgraph,
            "decay_positive_only": self.decay_positive_only,
            "edge_familiarity_damping": self.edge_familiarity_damping,
            "use_template_dedup": self.use_template_dedup,
            "energy_mode": self.energy_mode,
            "energy_top_m": self.energy_top_m,
            "energy_eta": self.energy_eta,
            "energy_c_max": self.energy_c_max,
            "enable_causal_bridge": self.enable_causal_bridge,
            "bridge_max_deg": self.bridge_max_deg,
            "bridge_subject_or_unseen_only": self.bridge_subject_or_unseen_only,
            "max_component_span_sec": self.max_component_span_sec,
            "beta": self.beta,
            "q_ev": self.q_ev,
            "threshold_mode": self.threshold_mode,
            "val_events_per_hour": self.val_events_per_hour,
            "val_hours": thr_meta["val_hours"],
            "val_k_budget": thr_meta["val_k_budget"],
            "window_seconds": self.window_seconds,
            "time_unit": self.time_unit,
            "hub_train_count_threshold": self.hub_train_count_threshold,
            "hub_degree_threshold": self.hub_degree_threshold,
            "min_unique_edges": self.min_unique_edges,
            "min_active_nodes": self.min_active_nodes,
            "kmeans_energy_transform": self.kmeans_energy_transform,
            "subgraph_gating_mode": self.subgraph_gating_mode,
            "peak_anchor_alpha": self.peak_anchor_alpha,
            "val_events": int(s.size),
            "val_nodes": int(uniq_val_nodes.size),
            "raw_tau_ev": raw_tau_ev,
            "tau_ev": tau_ev,
            "val_max_subgraph_energy": self.val_max_subgraph_energy_,
            "val_qualifying_subgraphs": self.val_subgraph_count_,
            "val_candidate_edges": n_val_cand_edges,
            "val_raw_components": n_val_raw_comp,
            "val_hub_nodes": n_val_hubs,
            "val_direct_bridge_merges": n_val_dir_br,
            "val_common_neighbor_bridge_merges": n_val_cn_br,
            "val_span_rejected_merges": n_val_span_rej,
            "val_node_max_threshold": self.val_node_max_threshold_,
            "val_max_node_asym": self.val_max_node_asym_,
            "val_max_node_raw": self.val_max_node_raw_,
            "val_peak_anchor_threshold_asym": self.val_peak_anchor_threshold_asym_,
            "val_peak_anchor_threshold_raw": self.val_peak_anchor_threshold_raw_,
            "val_comp_max_peak_asym": self.val_comp_max_peak_asym_,
            "val_win1h_top1_asym": self.val_win1h_top1_asym_,
            "val_win1h_top2_asym": self.val_win1h_top2_asym_,
            "val_c1f_fallback_used": self.val_c1f_fallback_used_,
            "val_c1f_threshold_asym": self.val_c1f_threshold_asym_,
            "val_c1f_max_ref_asym": self.val_c1f_max_ref_asym_,
            "val_c1f_max_threshold_asym": self.val_c1f_max_threshold_asym_,
            "val_c1f_max_floor_used": self.val_c1f_max_floor_used_,
            "val_top5_mean_threshold": self.val_top5_mean_threshold_,
            "val_node_mean_threshold": self.val_node_mean_threshold_,
        }
        return dict(self.val_summary_)

    def detect(
        self,
        test_src: np.ndarray,
        test_dst: np.ndarray,
        test_t: np.ndarray,
        test_scores: np.ndarray,
        node_types: np.ndarray | Mapping[int, int],
        node_templates: Mapping[int, Any] | np.ndarray | Sequence[Any] | Callable[[int, int], Any] | None = None,
        *,
        return_subgraph_details: bool = True,
        split_cache: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run frozen zero-leakage detection on an evaluation split (VAL-holdout or TEST)."""
        if not self.val_fitted_ or self.tau_ev_ is None:
            raise RuntimeError("CoAnomalyDetector.fit_val must be called before detect()")

        s = np.asarray(test_src, dtype=np.int64)
        d = np.asarray(test_dst, dtype=np.int64)
        t = np.asarray(test_t, dtype=np.int64)
        sc = np.asarray(test_scores, dtype=np.float64)
        if not (s.shape == d.shape == t.shape == sc.shape):
            raise ValueError("test_src, test_dst, test_t, and test_scores must have identical shapes")

        if split_cache is not None and "uniq_nodes" in split_cache:
            uniq_nodes = split_cache["uniq_nodes"]
            precomp_deg = split_cache.get("degrees")
        else:
            uniq_nodes = np.unique(np.concatenate((s, d))) if s.size > 0 else np.empty(0, dtype=np.int64)
            precomp_deg = None

        node_gamma, node_train_counts = self.compute_node_gamma_and_train_counts(
            uniq_nodes, node_types, node_templates
        )
        g_src, g_dst = self._map_per_node_to_endpoints(s, d, uniq_nodes, node_gamma)
        node_agg = aggregate_attributed_node_scores(
            s,
            d,
            sc,
            g_src,
            g_dst,
            topk=self.topk,
            decay_positive_only=self.decay_positive_only,
        )
        node_ids = node_agg["node_ids"]
        n_nodes = int(node_ids.size)

        if not self.use_co_subgraph:
            scores = node_agg["node_max"]
            det_km20 = orthrus_detect_topk_kmeans(
                node_ids,
                scores,
                topk_K=self.kmeans_top_K,
                random_state=self.random_state,
            )
            det_vmax_km = detect_1d_val_max_kmeans(
                self.val_node_max_threshold_,
                node_ids,
                scores,
                random_state=self.random_state,
            )
            y_hat_vmax_only = (scores > self.val_node_max_threshold_).astype(np.int8)
            return {
                "mode": "node_max_asym" if self.use_asym_attr else "node_max_baseline",
                "node_ids": node_ids,
                "counts": node_agg["counts"],
                "node_gamma": node_gamma,
                "node_train_counts": node_train_counts,
                "node_scores": scores,
                "node_asym_max": scores,
                "node_top5_mean": node_agg["topk_mean"],
                "node_mean": node_agg["node_mean"],
                "node_subgraph_energy": np.zeros(n_nodes, dtype=np.float64),
                "decisions": {
                    "ExactKM20": {
                        "y_hat": det_km20["y_hat"],
                        "k_used": det_km20["k_used"],
                        "centers": det_km20["centers"],
                        "high_cluster_threshold": det_km20["high_cluster_threshold"],
                        "edge_case": det_km20["edge_case"],
                    },
                    "VMax+KM": {
                        "y_hat": det_vmax_km["y_hat"],
                        "val_max": det_vmax_km["val_max"],
                        "n_candidates": det_vmax_km["n_candidates"],
                        "centers": det_vmax_km["centers"],
                        "high_cluster_threshold": det_vmax_km["high_cluster_threshold"],
                        "edge_case": det_vmax_km["edge_case"],
                    },
                    "VMaxOnly": {
                        "y_hat": y_hat_vmax_only,
                        "val_max": self.val_node_max_threshold_,
                        "n_candidates": int(np.sum(y_hat_vmax_only)),
                    },
                },
                "subgraphs": [],
                "subgraph_stats": {
                    "tau_ev": self.tau_ev_,
                    "val_max_subgraph_energy": self.val_max_subgraph_energy_,
                    "n_candidate_edges": 0,
                    "n_seed_nodes": 0,
                    "n_raw_components": 0,
                    "n_qualifying_subgraphs": 0,
                },
            }

        sg_res = self._extract_micro_subgraphs(
            s,
            d,
            t,
            sc,
            node_types,
            node_templates,
            tau_ev=self.tau_ev_,
            uniq_nodes=uniq_nodes,
            node_gamma=node_gamma,
            node_train_counts=node_train_counts,
            return_details=return_subgraph_details,
            precomputed_degrees=precomp_deg,
        )
        subgraphs = sg_res["subgraphs"]
        sg_energies = sg_res["subgraph_energies"]
        sg_ids = np.arange(len(subgraphs), dtype=np.int64)
        asym_max = node_agg["node_max"]

        node_idx_map: dict[int, int] | None = None
        min_id = int(node_ids[0]) if n_nodes > 0 else 0
        max_id = int(node_ids[-1]) if n_nodes > 0 else -1
        use_dense = n_nodes > 0 and min_id >= 0 and max_id < 10_000_000
        if use_dense:
            dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
            dense_pos[node_ids] = np.arange(n_nodes, dtype=np.int64)
        else:
            node_idx_map = {int(nid): idx for idx, nid in enumerate(node_ids.tolist())}

        sg_positions: list[np.ndarray] = []
        for sg in subgraphs:
            act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
            if use_dense:
                pos = dense_pos[act_arr]
            else:
                assert node_idx_map is not None
                pos = np.array([node_idx_map[int(w)] for w in sg["active_nodes"]], dtype=np.int64)
            sg_positions.append(pos)

        sg_yhat_vmo = (sg_energies > self.val_max_subgraph_energy_).astype(np.int8)

        sg_det_km: dict[str, Any] | None = None
        val_max_ref: float | None = None
        tau_high_pa: float | None = None
        pa_edge_case: str | None = None

        if self.subgraph_gating_mode == "kmeans":
            sg_det_km = detect_1d_val_max_kmeans(
                self.val_max_subgraph_energy_,
                sg_ids,
                sg_energies,
                random_state=self.random_state,
                energy_transform=self.kmeans_energy_transform,
            )
            sg_yhat_primary = sg_det_km["y_hat"]
        else:
            if self.subgraph_gating_mode == "peak_anchor_asym":
                anchor_node_scores = asym_max
                val_max_ref = self.val_max_node_asym_
                tau_high_pa = self.val_peak_anchor_threshold_asym_
            elif self.subgraph_gating_mode == "val_comp_or_win1h_top2":
                anchor_node_scores = asym_max
                val_max_ref = (
                    self.val_comp_max_peak_asym_
                    if (not self.val_c1f_fallback_used_ and self.val_comp_max_peak_asym_ is not None)
                    else self.val_win1h_top2_asym_
                )
                tau_high_pa = self.val_c1f_threshold_asym_
            elif self.subgraph_gating_mode == "val_comp_max_or_win1h_top2":
                anchor_node_scores = asym_max
                val_max_ref = self.val_c1f_max_ref_asym_
                tau_high_pa = self.val_c1f_max_threshold_asym_
            else:
                if not self.use_asym_attr:
                    anchor_node_scores = asym_max
                elif n_nodes == 0:
                    anchor_node_scores = np.empty(0, dtype=np.float64)
                else:
                    anchor_node_scores = np.full(n_nodes, float("-inf"), dtype=np.float64)
                    if use_dense:
                        np.maximum.at(anchor_node_scores, dense_pos[s], sc)
                        np.maximum.at(anchor_node_scores, dense_pos[d], sc)
                    else:
                        s_pos = np.searchsorted(node_ids, s)
                        d_pos = np.searchsorted(node_ids, d)
                        np.maximum.at(anchor_node_scores, s_pos, sc)
                        np.maximum.at(anchor_node_scores, d_pos, sc)
                val_max_ref = self.val_max_node_raw_
                tau_high_pa = self.val_peak_anchor_threshold_raw_

            sg_yhat_primary = np.zeros(len(subgraphs), dtype=np.int8)
            for sg_i, (sg, pos) in enumerate(zip(subgraphs, sg_positions)):
                if pos.size > 0:
                    act_scores = anchor_node_scores[pos]
                    sg_peak = float(np.max(act_scores))
                    n_anchors = int(np.sum(act_scores > tau_high_pa))
                else:
                    sg_peak = float("-inf")
                    n_anchors = 0
                alert_pa = 1 if sg_peak > tau_high_pa else 0
                sg_yhat_primary[sg_i] = alert_pa
                sg["max_active_node_score"] = sg_peak
                sg["peak_anchor_ratio"] = (
                    float(sg_peak / val_max_ref) if val_max_ref > 0.0 else float("nan")
                )
                sg["n_peak_anchor_nodes"] = n_anchors
                sg["alert_peak_anchor"] = alert_pa

            if len(subgraphs) == 0:
                pa_edge_case = "zero_qualifying_subgraphs"
            elif int(np.sum(sg_yhat_primary)) == 0:
                pa_edge_case = "zero_subgraphs_above_peak_anchor"

        node_yhat_primary = np.zeros(n_nodes, dtype=np.int8)
        node_yhat_vmo = np.zeros(n_nodes, dtype=np.int8)
        node_sg_energy = np.zeros(n_nodes, dtype=np.float64)

        for sg_i, (sg, pos) in enumerate(zip(subgraphs, sg_positions)):
            alert_primary = int(sg_yhat_primary[sg_i])
            alert_vmo = int(sg_yhat_vmo[sg_i])
            sg["alert_primary"] = alert_primary
            sg["alert_vmax_km"] = alert_primary
            sg["alert_vmax_only"] = alert_vmo
            energy = float(sg["energy"])

            np.maximum.at(node_sg_energy, pos, energy)
            if alert_primary == 1:
                node_yhat_primary[pos] = 1
            if alert_vmo == 1:
                node_yhat_vmo[pos] = 1

        if n_nodes > 0:
            offset = max(0.0, float(np.max(asym_max))) + 1.0
            in_sg_mask = node_sg_energy > 0.0
            cont_scores = asym_max.copy()
            cont_scores[in_sg_mask] = offset + node_sg_energy[in_sg_mask]
        else:
            cont_scores = np.empty(0, dtype=np.float64)

        if self.subgraph_gating_mode == "kmeans":
            assert sg_det_km is not None
            mode_name = "full_innovation3_v2_1" if self.use_asym_attr else "co_subgraph_v2_1_only"
            primary_decision_key = "Subgraph_VMax+KM"
            decisions: dict[str, Any] = {
                "Subgraph_VMax+KM": {
                    "y_hat": node_yhat_primary,
                    "val_max": self.val_max_subgraph_energy_,
                    "kmeans_energy_transform": self.kmeans_energy_transform,
                    "gating_mode": "kmeans",
                    "n_candidate_subgraphs": int(sg_det_km["n_candidates"]),
                    "n_alerted_subgraphs": int(np.sum(sg_yhat_primary)),
                    "centers": sg_det_km["centers"],
                    "high_cluster_threshold": sg_det_km["high_cluster_threshold"],
                    "edge_case": sg_det_km["edge_case"],
                },
                "Subgraph_VMaxOnly": {
                    "y_hat": node_yhat_vmo,
                    "val_max": self.val_max_subgraph_energy_,
                    "n_candidate_subgraphs": int(np.sum(sg_yhat_vmo)),
                    "n_alerted_subgraphs": int(np.sum(sg_yhat_vmo)),
                },
            }
        else:
            assert val_max_ref is not None and tau_high_pa is not None
            mode_name = (
                "full_innovation3_v2_2_peak_anchor"
                if self.use_asym_attr
                else "co_subgraph_v2_2_peak_anchor_only"
            )
            primary_decision_key = "Subgraph_PeakAnchor"
            pa_decision = {
                "y_hat": node_yhat_primary,
                "gating_mode": self.subgraph_gating_mode,
                "peak_anchor_alpha": self.peak_anchor_alpha,
                "val_max_node_ref": val_max_ref,
                "val_max_node_asym": self.val_max_node_asym_,
                "val_max_node_raw": self.val_max_node_raw_,
                "val_comp_max_peak_asym": self.val_comp_max_peak_asym_,
                "val_win1h_top1_asym": self.val_win1h_top1_asym_,
                "val_win1h_top2_asym": self.val_win1h_top2_asym_,
                "val_c1f_fallback_used": self.val_c1f_fallback_used_,
                "val_c1f_max_ref_asym": self.val_c1f_max_ref_asym_,
                "val_c1f_max_floor_used": self.val_c1f_max_floor_used_,
                "tau_high": tau_high_pa,
                "val_max": self.val_max_subgraph_energy_,
                "n_candidate_subgraphs": len(subgraphs),
                "n_alerted_subgraphs": int(np.sum(sg_yhat_primary)),
                "centers": None,
                "high_cluster_threshold": tau_high_pa,
                "edge_case": pa_edge_case,
            }
            decisions = {
                "Subgraph_PeakAnchor": pa_decision,
                "Subgraph_VMax+KM": dict(pa_decision),
                "Subgraph_VMaxOnly": {
                    "y_hat": node_yhat_vmo,
                    "val_max": self.val_max_subgraph_energy_,
                    "n_candidate_subgraphs": int(np.sum(sg_yhat_vmo)),
                    "n_alerted_subgraphs": int(np.sum(sg_yhat_vmo)),
                },
            }

        return {
            "mode": mode_name,
            "subgraph_gating_mode": self.subgraph_gating_mode,
            "primary_decision_key": primary_decision_key,
            "node_ids": node_ids,
            "counts": node_agg["counts"],
            "node_gamma": node_gamma,
            "node_train_counts": node_train_counts,
            "node_scores": cont_scores,
            "node_asym_max": asym_max,
            "node_top5_mean": node_agg["topk_mean"],
            "node_mean": node_agg["node_mean"],
            "node_subgraph_energy": node_sg_energy,
            "decisions": decisions,
            "subgraphs": subgraphs,
            "subgraph_stats": {
                "tau_ev": self.tau_ev_,
                "subgraph_gating_mode": self.subgraph_gating_mode,
                "peak_anchor_alpha": self.peak_anchor_alpha,
                "val_max_node_asym": self.val_max_node_asym_,
                "val_max_node_raw": self.val_max_node_raw_,
                "val_comp_max_peak_asym": self.val_comp_max_peak_asym_,
                "val_win1h_top1_asym": self.val_win1h_top1_asym_,
                "val_win1h_top2_asym": self.val_win1h_top2_asym_,
                "val_c1f_fallback_used": self.val_c1f_fallback_used_,
                "val_c1f_max_ref_asym": self.val_c1f_max_ref_asym_,
                "val_c1f_max_floor_used": self.val_c1f_max_floor_used_,
                "tau_high": tau_high_pa,
                "val_max_subgraph_energy": self.val_max_subgraph_energy_,
                "n_candidate_edges": int(sg_res["n_candidate_edges"]),
                "n_seed_nodes": int(sg_res["n_seed_nodes"]),
                "n_raw_components": int(sg_res["n_raw_components"]),
                "n_hub_nodes": int(sg_res["n_hub_nodes"]),
                "direct_bridge_merges": int(sg_res["direct_bridge_merges"]),
                "common_neighbor_bridge_merges": int(sg_res["common_neighbor_bridge_merges"]),
                "span_rejected_merges": int(sg_res["span_rejected_merges"]),
                "n_qualifying_subgraphs": len(subgraphs),
                "n_alerted_subgraphs": int(np.sum(sg_yhat_primary)),
                "max_test_subgraph_energy": float(np.max(sg_energies)) if sg_energies.size > 0 else 0.0,
            },
        }
