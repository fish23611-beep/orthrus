"""Compiled C++ kernel wrapper & strict parity unit tests vs inv_core.py.

Compiles `inv_kernels.cpp` into `/mnt/datadisk/yby/mstc/thesis_inv_v2/cache/libinv_kernels.so`
(ZERO writes to root filesystem caches).
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import subprocess
from typing import Tuple

import numpy as np

CACHE_DIR = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_inv_v2/cache")
CPP_PATH = Path(__file__).resolve().parent / "inv_kernels.cpp"

_LIB_CACHE: ctypes.CDLL | None = None


def pack_kind(rel: np.ndarray | int, peer_type: np.ndarray | int, fam: np.ndarray | int) -> np.ndarray | int:
    """Pack `(rel in 0..9, peer_type in 0..2, fam >= -1)` bijectively into uint64 (fits in 32 bits!).

    `fam_shifted = fam + 1` so `UNK (-1)` maps cleanly to `0` and TRAIN-seen `tpl_id >= 0` maps to `tpl_id + 1`.
    Bit layout: `(rel << 26) | (peer_type << 24) | (fam + 1)` (supports up to 16,777,215 templates).
    """
    if np.isscalar(rel) and np.isscalar(peer_type) and np.isscalar(fam):
        r_i, p_i, f_i = int(rel), int(peer_type), int(fam) + 1
        assert 0 <= r_i < 16 and 0 <= p_i < 4 and 0 <= f_i < (1 << 24), (r_i, p_i, f_i)
        return (r_i << 26) | (p_i << 24) | f_i
    r = np.asarray(rel, dtype=np.uint64)
    p = np.asarray(peer_type, dtype=np.uint64)
    f = (np.asarray(fam, dtype=np.int64) + 1).astype(np.uint64)
    return (r << np.uint64(26)) | (p << np.uint64(24)) | f


def unpack_kind(packed: int) -> tuple[int, int, int]:
    """Inverse of `pack_kind` -> `(rel, peer_type, fam)` with `UNK = -1`."""
    v = int(packed)
    rel = (v >> 26) & 0xF
    ptype = (v >> 24) & 0x3
    fam = (v & 0xFFFFFF) - 1
    return rel, ptype, fam


def get_kernels_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = CACHE_DIR / f"libinv_kernels_{h}.so"
    if not so_path.exists():
        tmp_so = CACHE_DIR / f"libinv_kernels_{h}.so.tmp"
        cmd = [
            "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
            str(CPP_PATH), "-o", str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        tmp_so.replace(so_path)
    lib = ctypes.CDLL(str(so_path))

    lib.compute_f3_sorted.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.compute_f3_sorted.restype = ctypes.c_int64

    lib.compute_train_transitions.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.compute_train_transitions.restype = ctypes.c_void_p
    lib.train_trans_size.argtypes = [ctypes.c_void_p]
    lib.train_trans_size.restype = ctypes.c_int64
    lib.train_trans_copy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.train_trans_copy.restype = None
    lib.train_trans_free.argtypes = [ctypes.c_void_p]
    lib.train_trans_free.restype = None

    lib.adjacent_by_kind_batch.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.adjacent_by_kind_batch.restype = ctypes.c_void_p
    lib.adj_pairs_size.argtypes = [ctypes.c_void_p]
    lib.adj_pairs_size.restype = ctypes.c_int64
    lib.adj_pairs_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.adj_pairs_copy.restype = None
    lib.adj_pairs_free.argtypes = [ctypes.c_void_p]
    lib.adj_pairs_free.restype = None

    _th_args = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.find_3hop_fwd_batch.argtypes = _th_args
    lib.find_3hop_fwd_batch.restype = ctypes.c_void_p
    lib.find_3hop_bwd_batch.argtypes = _th_args
    lib.find_3hop_bwd_batch.restype = ctypes.c_void_p
    lib.threehop_size.argtypes = [ctypes.c_void_p]
    lib.threehop_size.restype = ctypes.c_int64
    lib.threehop_copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.threehop_copy.restype = None
    lib.threehop_free.argtypes = [ctypes.c_void_p]
    lib.threehop_free.restype = None

    _LIB_CACHE = lib
    return lib


def compute_f3_fast(
    centers: np.ndarray,
    ts: np.ndarray,
    peers: np.ndarray,
    incoming: np.ndarray,
    k30: np.ndarray,
    wins: np.ndarray,
    *,
    span_ns: int = 900_000_000_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact f3 per (center, win) with >0 transitions. Inputs MUST be sorted by (center, t, rid)."""
    n = int(centers.size)
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )
    c_a = np.ascontiguousarray(centers, dtype=np.int32)
    t_a = np.ascontiguousarray(ts, dtype=np.int64)
    p_a = np.ascontiguousarray(peers, dtype=np.int32)
    inc_a = np.ascontiguousarray(incoming, dtype=np.int8)
    k_a = np.ascontiguousarray(k30, dtype=np.int8)
    w_a = np.ascontiguousarray(wins, dtype=np.int64)

    lib = get_kernels_lib()
    # Upper bound on distinct (center, win) pairs with outgoing events
    max_out = max(1024, int(np.sum(inc_a == 0)))
    out_c = np.empty(max_out, dtype=np.int32)
    out_w = np.empty(max_out, dtype=np.int64)
    out_f = np.empty(max_out, dtype=np.int32)
    cnt = int(lib.compute_f3_sorted(
        n, c_a.ctypes.data, t_a.ctypes.data, p_a.ctypes.data,
        inc_a.ctypes.data, k_a.ctypes.data, w_a.ctypes.data,
        int(span_ns), out_c.ctypes.data, out_w.ctypes.data, out_f.ctypes.data, max_out,
    ))
    assert cnt <= max_out, f"compute_f3_sorted overflow: {cnt} > {max_out}"
    return out_c[:cnt].copy(), out_w[:cnt].copy(), out_f[:cnt].copy()


def compute_train_transitions_fast(
    centers: np.ndarray,
    center_roles: np.ndarray,
    ts: np.ndarray,
    peers: np.ndarray,
    incoming: np.ndarray,
    kinds: np.ndarray,
    *,
    span_ns: int = 900_000_000_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact TRAIN count(r, i, o) over center-sorted native events."""
    n = int(centers.size)
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.int64),
        )
    c_a = np.ascontiguousarray(centers, dtype=np.int32)
    r_a = np.ascontiguousarray(center_roles, dtype=np.int32)
    t_a = np.ascontiguousarray(ts, dtype=np.int64)
    p_a = np.ascontiguousarray(peers, dtype=np.int32)
    inc_a = np.ascontiguousarray(incoming, dtype=np.int8)
    k_a = np.ascontiguousarray(kinds, dtype=np.uint64)

    lib = get_kernels_lib()
    h = lib.compute_train_transitions(
        n, c_a.ctypes.data, r_a.ctypes.data, t_a.ctypes.data,
        p_a.ctypes.data, inc_a.ctypes.data, k_a.ctypes.data, int(span_ns),
    )
    try:
        m = int(lib.train_trans_size(h))
        roles = np.empty(m, dtype=np.int32)
        in_k = np.empty(m, dtype=np.uint64)
        out_k = np.empty(m, dtype=np.uint64)
        cnts = np.empty(m, dtype=np.int64)
        if m > 0:
            lib.train_trans_copy(h, roles.ctypes.data, in_k.ctypes.data, out_k.ctypes.data, cnts.ctypes.data)
        return roles, in_k, out_k, cnts
    finally:
        lib.train_trans_free(h)


def adjacent_by_kind_batch_fast(
    centers: np.ndarray,
    ts: np.ndarray,
    rids: np.ndarray,
    incoming: np.ndarray,
    peers: np.ndarray,
    kinds: np.ndarray,
    scores: np.ndarray,
    *,
    span_ns: int = 900_000_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact C++ mirror of inv_core.adjacent_by_kind across sorted centers. Returns (in_row_idx, out_row_idx)."""
    n = int(centers.size)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    c_a = np.ascontiguousarray(centers, dtype=np.int32)
    t_a = np.ascontiguousarray(ts, dtype=np.int64)
    id_a = np.ascontiguousarray(rids, dtype=np.int64)
    inc_a = np.ascontiguousarray(incoming, dtype=np.int8)
    p_a = np.ascontiguousarray(peers, dtype=np.int32)
    k_a = np.ascontiguousarray(kinds, dtype=np.uint64)
    s_a = np.ascontiguousarray(scores, dtype=np.float64)

    lib = get_kernels_lib()
    h = lib.adjacent_by_kind_batch(
        n, c_a.ctypes.data, t_a.ctypes.data, id_a.ctypes.data,
        inc_a.ctypes.data, p_a.ctypes.data, k_a.ctypes.data, s_a.ctypes.data,
        int(span_ns), 0,
    )
    try:
        m = int(lib.adj_pairs_size(h))
        in_i = np.empty(m, dtype=np.int64)
        out_i = np.empty(m, dtype=np.int64)
        if m > 0:
            lib.adj_pairs_copy(h, in_i.ctypes.data, out_i.ctypes.data)
        return in_i, out_i
    finally:
        lib.adj_pairs_free(h)


def find_3hop_batch_fast(
    direction: str,
    pref_e1: np.ndarray,
    pref_e2: np.ndarray,
    graph,
    raw_eid_vals: np.ndarray,
    nonanc_hub_mask: np.ndarray,
    *,
    window_ns: int = 900_000_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact C++ 3-hop witness finder for all fwd or bwd prefixes at once.
    Returns `(pref_idx, ext_eid, r1, r2, r3, t1, t2, t3)`."""
    m_pref = int(pref_e1.size)
    if m_pref == 0:
        e32 = np.empty(0, dtype=np.int32)
        e64 = np.empty(0, dtype=np.int64)
        return e32, e32, e64, e64, e64, e64, e64, e64
    pe1 = np.ascontiguousarray(pref_e1, dtype=np.int32)
    pe2 = np.ascontiguousarray(pref_e2, dtype=np.int32)
    esrc = np.ascontiguousarray(graph.src, dtype=np.int32)
    edst = np.ascontiguousarray(graph.dst, dtype=np.int32)
    rtp = np.ascontiguousarray(graph.raw_ts_ptr, dtype=np.int64)
    rtv = np.ascontiguousarray(graph.raw_ts_vals, dtype=np.int64)
    rev = np.ascontiguousarray(raw_eid_vals, dtype=np.int64)
    nhm = np.ascontiguousarray(nonanc_hub_mask, dtype=np.uint8)
    lib = get_kernels_lib()
    if direction == "fwd":
        ptr = np.ascontiguousarray(graph.out_ptr, dtype=np.int64)
        nbr = np.ascontiguousarray(graph.out_dst, dtype=np.int32)
        eid = np.ascontiguousarray(graph.out_eid, dtype=np.int32)
        tf = np.ascontiguousarray(graph.out_t_first, dtype=np.int64)
        tl = np.ascontiguousarray(graph.out_t_last, dtype=np.int64)
        h = lib.find_3hop_fwd_batch(
            m_pref, pe1.ctypes.data, pe2.ctypes.data,
            esrc.ctypes.data, edst.ctypes.data,
            ptr.ctypes.data, nbr.ctypes.data, eid.ctypes.data, tf.ctypes.data, tl.ctypes.data,
            rtp.ctypes.data, rtv.ctypes.data, rev.ctypes.data, nhm.ctypes.data,
            int(graph.interval_max_span_ns), int(window_ns),
        )
    else:
        ptr = np.ascontiguousarray(graph.in_ptr, dtype=np.int64)
        nbr = np.ascontiguousarray(graph.in_src, dtype=np.int32)
        eid = np.ascontiguousarray(graph.in_eid, dtype=np.int32)
        tf = np.ascontiguousarray(graph.in_t_first, dtype=np.int64)
        tl = np.ascontiguousarray(graph.in_t_last, dtype=np.int64)
        h = lib.find_3hop_bwd_batch(
            m_pref, pe1.ctypes.data, pe2.ctypes.data,
            esrc.ctypes.data, edst.ctypes.data,
            ptr.ctypes.data, nbr.ctypes.data, eid.ctypes.data, tf.ctypes.data, tl.ctypes.data,
            rtp.ctypes.data, rtv.ctypes.data, rev.ctypes.data, nhm.ctypes.data,
            int(graph.interval_max_span_ns), int(window_ns),
        )
    try:
        m = int(lib.threehop_size(h))
        p_i = np.empty(m, dtype=np.int32)
        e_x = np.empty(m, dtype=np.int32)
        r1 = np.empty(m, dtype=np.int64)
        r2 = np.empty(m, dtype=np.int64)
        r3 = np.empty(m, dtype=np.int64)
        t1 = np.empty(m, dtype=np.int64)
        t2 = np.empty(m, dtype=np.int64)
        t3 = np.empty(m, dtype=np.int64)
        if m > 0:
            lib.threehop_copy(
                h, p_i.ctypes.data, e_x.ctypes.data,
                r1.ctypes.data, r2.ctypes.data, r3.ctypes.data,
                t1.ctypes.data, t2.ctypes.data, t3.ctypes.data,
            )
        return p_i, e_x, r1, r2, r3, t1, t2, t3
    finally:
        lib.threehop_free(h)


def _self_test() -> None:
    import random
    from collections import defaultdict
    from inv_core import Event, adjacent_by_kind

    rng = random.Random(360)
    # 1) Test C++ adjacent_by_kind_batch_fast vs inv_core.adjacent_by_kind on 400 random streams!
    for _ in range(400):
        evs = sorted(
            Event(
                rng.randrange(30), i, bool(rng.randrange(2)), rng.randrange(5),
                (rng.randrange(4),), float(rng.randrange(5)),
            )
            for i in range(110)
        )
        span = rng.randrange(13)
        py_pairs = {(x.rid, y.rid) for x, y in adjacent_by_kind(evs, span)}
        n = len(evs)
        c_a = np.zeros(n, dtype=np.int32)
        t_a = np.array([e.t for e in evs], dtype=np.int64)
        id_a = np.array([e.rid for e in evs], dtype=np.int64)
        inc_a = np.array([1 if e.incoming else 0 for e in evs], dtype=np.int8)
        p_a = np.array([e.peer for e in evs], dtype=np.int32)
        k_a = np.array([e.kind[0] for e in evs], dtype=np.uint64)
        s_a = np.array([e.score for e in evs], dtype=np.float64)
        ii, oi = adjacent_by_kind_batch_fast(c_a, t_a, id_a, inc_a, p_a, k_a, s_a, span_ns=span)
        cpp_pairs = [(int(id_a[a]), int(id_a[b])) for a, b in zip(ii.tolist(), oi.tolist())]
        assert len(cpp_pairs) == len(set(cpp_pairs)), "Duplicate pair in C++ adjacent_by_kind!"
        assert set(cpp_pairs) == py_pairs, f"Mismatch: {set(cpp_pairs) ^ py_pairs}"

    # 2) Test compute_f3_fast and compute_train_transitions_fast vs brute force on 100 multi-center streams!
    for _ in range(100):
        rows = []
        rid = 0
        for c in range(4):
            role = c % 2
            for _j in range(60):
                t = rng.randrange(40)
                inc = rng.randrange(2)
                peer = rng.randrange(5)
                rel = rng.randrange(3)
                pt = rng.randrange(3)
                fam = rng.randrange(-1, 3)
                w = t // 10
                rows.append((c, role, t, rid, inc, peer, rel, pt, fam, w))
                rid += 1
        rows.sort(key=lambda x: (x[0], x[2], x[3]))
        span = rng.randrange(15)

        # Brute f3 & train transitions
        bf_f3: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        bf_tr: dict[tuple[int, int, int], int] = defaultdict(int)
        by_c: dict[int, list[tuple]] = defaultdict(list)
        for r in rows:
            by_c[r[0]].append(r)
        for c, evs_c in by_c.items():
            for y in evs_c:
                if y[4] == 1:
                    continue
                ok30 = y[6] * 3 + y[7]
                ok_p = pack_kind(y[6], y[7], y[8])
                in_fams_hit = set()
                for x in evs_c:
                    if x[4] == 1 and 0 < (y[2] - x[2]) <= span and x[5] != y[5]:
                        ik30 = x[6] * 3 + x[7]
                        bf_f3[(c, y[9])].add((ik30, ok30))
                        in_fams_hit.add(pack_kind(x[6], x[7], x[8]))
                for ik_p in in_fams_hit:
                    bf_tr[(y[1], ik_p, ok_p)] += 1

        c_a = np.array([r[0] for r in rows], dtype=np.int32)
        r_a = np.array([r[1] for r in rows], dtype=np.int32)
        t_a = np.array([r[2] for r in rows], dtype=np.int64)
        p_a = np.array([r[5] for r in rows], dtype=np.int32)
        inc_a = np.array([r[4] for r in rows], dtype=np.int8)
        k30_a = np.array([r[6] * 3 + r[7] for r in rows], dtype=np.int8)
        kp_a = np.array([pack_kind(r[6], r[7], r[8]) for r in rows], dtype=np.uint64)
        w_a = np.array([r[9] for r in rows], dtype=np.int64)

        oc, ow, of = compute_f3_fast(c_a, t_a, p_a, inc_a, k30_a, w_a, span_ns=span)
        got_f3 = {(int(a), int(b)): int(v) for a, b, v in zip(oc, ow, of)}
        exp_f3 = {k: len(v) for k, v in bf_f3.items() if len(v) > 0}
        assert got_f3 == exp_f3, f"f3 mismatch: {got_f3} vs {exp_f3}"

        tr_r, tr_i, tr_o, tr_c = compute_train_transitions_fast(c_a, r_a, t_a, p_a, inc_a, kp_a, span_ns=span)
        got_tr = {(int(a), int(b), int(c)): int(v) for a, b, c, v in zip(tr_r, tr_i, tr_o, tr_c)}
        assert got_tr == dict(bf_tr), f"train_trans mismatch: {got_tr} vs {dict(bf_tr)}"

    print("PASS inv_kernels C++ parity: 400 streams vs inv_core.adjacent_by_kind, 100 multi-center streams vs brute f3 & train_trans")


if __name__ == "__main__":
    _self_test()
