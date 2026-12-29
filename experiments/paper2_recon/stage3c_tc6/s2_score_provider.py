"""Verify event alignment before mapping aggregate scores."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import gc
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from src.recon.contracts import WINDOW_NS_DEFAULT, Anchor, TemporalGraph
P1_VS_9G_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
@dataclass
class DatasetS2Alignment:
    """Per-dataset alignment check between `events_test.npz` and `TemporalGraph` (loaded once/dataset)."""

    dataset: str
    exact_identity_order: bool
    # If exact_identity_order is False, `tg_to_npz_idx[tg_eid] == npz_eid`
    tg_to_npz_idx: np.ndarray | None
    num_edges: int
    alignment_sec: float


def verify_and_build_s2_alignment(
    dataset: str,
    graph: TemporalGraph,
    *,
    p1_root: Path = P1_VS_9G_ROOT,
) -> DatasetS2Alignment:
    """Check `(src, dst, rel, t_first, t_last)` row-order parity between `events_test.npz` and `TemporalGraph`."""
    t0 = perf_counter()
    ds_u = dataset.upper()
    npz_path = p1_root / "cache" / ds_u / "events_test.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing events_test.npz: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        n_src = np.ascontiguousarray(z["src"], dtype=np.int32)
        n_dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        n_rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        n_tf = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        n_tl = np.ascontiguousarray(z["t_last"], dtype=np.int64)

    assert n_src.size == graph.num_edges, (
        f"{ds_u}: events_test.npz len {n_src.size} != TemporalGraph.num_edges {graph.num_edges}"
    )

    exact = (
        np.array_equal(n_src, graph.src)
        and np.array_equal(n_dst, graph.dst)
        and np.array_equal(n_rel, graph.rel)
        and np.array_equal(n_tf, graph.t_first)
        and np.array_equal(n_tl, graph.t_last)
    )
    tg_to_npz: np.ndarray | None = None
    if not exact:
        # Canonical lexsort on (t_first, t_last, src, dst, rel) to build exact 1-to-1 remap!
        ord_tg = np.lexsort((graph.rel, graph.dst, graph.src, graph.t_last, graph.t_first))
        ord_np = np.lexsort((n_rel, n_dst, n_src, n_tl, n_tf))
        assert np.array_equal(graph.src[ord_tg], n_src[ord_np]), f"{ds_u}: src mismatch after remap!"
        assert np.array_equal(graph.dst[ord_tg], n_dst[ord_np]), f"{ds_u}: dst mismatch after remap!"
        assert np.array_equal(graph.rel[ord_tg], n_rel[ord_np]), f"{ds_u}: rel mismatch after remap!"
        assert np.array_equal(graph.t_first[ord_tg], n_tf[ord_np]), f"{ds_u}: t_first mismatch after remap!"
        assert np.array_equal(graph.t_last[ord_tg], n_tl[ord_np]), f"{ds_u}: t_last mismatch after remap!"
        tg_to_npz = np.empty(graph.num_edges, dtype=np.int32)
        tg_to_npz[ord_tg] = ord_np.astype(np.int32)
        del ord_tg, ord_np

    del n_src, n_dst, n_rel, n_tf, n_tl
    gc.collect()
    return DatasetS2Alignment(
        dataset=ds_u,
        exact_identity_order=exact,
        tg_to_npz_idx=tg_to_npz,
        num_edges=graph.num_edges,
        alignment_sec=round(perf_counter() - t0, 4),
    )

