#!/usr/bin/env python3
"""Zero-disk-mmap Parquet + C++ StructHist + Fused F3 Streaming Worker (`PY` subprocess).

Runs in `AUDIT_PY` (has pyarrow, zero torch) and communicates with
the `GPY` GPU process over stdout binary framing (1 MB kernel pipe buffer, zero disk mmaps!).

Modes:
  - `test-from-snap`: Load Post-VAL `struct_hist_post_val.bin`, stream TEST Parquet RGs only,
                      emit `(agg_row, pair_row, t_ns, hist)` chunks + fused `(f3, active_sw)`.
  - `build-snap`:     Stream `train` (emit tail20 if needed) -> `val` (emit all), save
                      `struct_hist_post_val.bin` and `node_struct_meta.npz`.
  - `full-all`:       Stream `train` (emit tail20 if needed) -> `val` (emit all) -> `test`
                      (emit all + fused `f3`/`active_sw`) continuously from scratch!
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np


def _try_grow_pipe(fd: int, size: int = 1024 * 1024) -> None:
    try:
        F_SETPIPE_SZ = 1031
        fcntl.fcntl(fd, F_SETPIPE_SZ, size)
    except OSError:
        pass


def _build_window_pairs_chunked(
    a_src: np.ndarray,
    a_dst: np.ndarray,
    a_tf: np.ndarray,
    *,
    tick_ns: int = 900 * 1_000_000_000,
    target_chunk: int = 2_000_000,
) -> tuple[np.ndarray, int]:
    """Low-RAM whole-tick chunked window-pair mapper (100% bit-identical to `build_window_pairs_numpy`)."""
    from build_struct_history import build_window_pairs_numpy

    n = int(a_src.size)
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    ticks = (a_tf // int(tick_ns)).astype(np.int64)
    if n > 1 and np.any(ticks[1:] < ticks[:-1]):
        return build_window_pairs_numpy(a_src, a_dst, a_tf)
    w_ends = np.r_[np.flatnonzero(ticks[1:] != ticks[:-1]) + 1, n]
    n_w = int(w_ends.size)
    out = np.empty(n, dtype=np.int32)
    pair_off = 0
    ev_pos = 0
    wi = 0
    while wi < n_w:
        wj = wi
        while wj + 1 < n_w and (int(w_ends[wj]) - ev_pos) < target_chunk:
            wj += 1
        ev_end = int(w_ends[wj])
        c_src = a_src[ev_pos:ev_end]
        c_dst = a_dst[ev_pos:ev_end]
        c_tk = ticks[ev_pos:ev_end]
        t0 = int(c_tk[0])
        trel = c_tk - t0
        max_n = max(int(c_src.max()), int(c_dst.max()))
        if max_n < (1 << 24) and int(trel.max()) < (1 << 15) and int(trel.min()) >= 0:
            keys = (
                (trel.astype(np.uint64) << np.uint64(48))
                | (c_src.astype(np.uint64) << np.uint64(24))
                | c_dst.astype(np.uint64)
            )
            ord_c = np.argsort(keys, kind="mergesort")
            sk = keys[ord_c]
            is_new = np.empty(c_src.size, dtype=np.bool_)
            is_new[0] = True
            is_new[1:] = sk[1:] != sk[:-1]
            pidx_s = np.cumsum(is_new, dtype=np.int32) - 1
            n_p = int(pidx_s[-1]) + 1
        else:
            ord_c = np.lexsort((c_dst, c_src, c_tk))
            ts_s, ss_s, ds_s = c_tk[ord_c], c_src[ord_c], c_dst[ord_c]
            is_new = np.empty(c_src.size, dtype=np.bool_)
            is_new[0] = True
            is_new[1:] = (ts_s[1:] != ts_s[:-1]) | (ss_s[1:] != ss_s[:-1]) | (ds_s[1:] != ds_s[:-1])
            pidx_s = np.cumsum(is_new, dtype=np.int32) - 1
            n_p = int(pidx_s[-1]) + 1
        e2p_c = np.empty(c_src.size, dtype=np.int32)
        e2p_c[ord_c] = pidx_s
        out[ev_pos:ev_end] = e2p_c + pair_off
        pair_off += n_p
        ev_pos = ev_end
        wi = wj + 1
    del ticks, w_ends
    return out, pair_off


def _load_agg_split(cdir: Path, sp: str):
    with np.load(cdir / f"events_{sp}.npz", allow_pickle=False) as z:
        a_src = np.ascontiguousarray(z["src"], dtype=np.int32)
        a_dst = np.ascontiguousarray(z["dst"], dtype=np.int32)
        a_rel = np.ascontiguousarray(z["rel"], dtype=np.int8)
        a_tf = np.ascontiguousarray(z["t_first"], dtype=np.int64)
        a_tl = np.ascontiguousarray(z["t_last"], dtype=np.int64)
        a_cnt = np.ascontiguousarray(z["count"], dtype=np.int32)
    a2p, n_pairs = _build_window_pairs_chunked(a_src, a_dst, a_tf)
    return a_src, a_dst, a_rel, a_tf, a_tl, a_cnt, a2p, n_pairs


def _stream_one_split(
    she_lib: ctypes.CDLL,
    eng: ctypes.c_void_p,
    cdir: Path,
    pdir: Path,
    ev_files: list[str],
    day_bounds: list[dict[str, Any]],
    sp: str,
    sp_code: int,
    *,
    emit_out: bool,
    track_f3: bool,
    out_fh: Any,
    use_native_id: bool = True,
    t_cut_min: int | None = None,
) -> dict[str, Any]:
    import p1_stream_common as sc
    import p1_struct_hist_fast as shf

    t0 = perf_counter()
    a_src, a_dst, a_rel, a_tf, a_tl, a_cnt, a2p, n_pairs = _load_agg_split(cdir, sp)
    n_agg = int(a_src.size)
    n_raw_exp = int(a_cnt.sum(dtype=np.int64))

    if emit_out and out_fh is not None:
        sc.write_frame(out_fh, sc.TAG_SPLIT_START, sp_code, n_raw_exp, [])
        out_fh.flush()

    she_lib.she_begin_stream(
        eng, n_agg,
        a_src.ctypes.data, a_dst.ctypes.data, a_rel.ctypes.data,
        a_tf.ctypes.data, a_tl.ctypes.data, a_cnt.ctypes.data, a2p.ctypes.data,
        int(emit_out), int(track_f3), int(shf.TICK_NS),
    )

    # Carry-over buffer (< 32768 rows, < 2 MB) so every emitted chunk is a multiple of 32768
    # (exact cuBLAS batch-size alignment with original _eval_surprises_stream!).
    ALIGN_BS = 32768
    carry: list[np.ndarray] | None = None

    def _emit_chunk(n_w: int, *, flush_all: bool = False) -> None:
        nonlocal carry
        if (not emit_out) or out_fh is None:
            return
        if n_w > 0:
            oa = np.empty(n_w, dtype=np.int32)
            op = np.empty(n_w, dtype=np.int32)
            ot = np.empty(n_w, dtype=np.int64)
            oh = np.empty(n_w, dtype=shf.EVENT_HIST_DTYPE)
            she_lib.she_copy_stream_chunk(eng, oa.ctypes.data, op.ctypes.data, ot.ctypes.data, oh.ctypes.data)
            if t_cut_min is not None:
                pos = int(np.searchsorted(ot, t_cut_min, side="left"))
                if pos >= n_w:
                    oa = op = ot = oh = None
                elif pos > 0:
                    oa = np.ascontiguousarray(oa[pos:])
                    op = np.ascontiguousarray(op[pos:])
                    ot = np.ascontiguousarray(ot[pos:])
                    oh = np.ascontiguousarray(oh[pos:])
            if oa is not None:
                if carry is not None:
                    oa = np.concatenate((carry[0], oa))
                    op = np.concatenate((carry[1], op))
                    ot = np.concatenate((carry[2], ot))
                    oh = np.concatenate((carry[3], oh))
                    carry = None
                tot_n = int(oa.size)
                send_n = tot_n if flush_all else (tot_n // ALIGN_BS) * ALIGN_BS
                if send_n > 0:
                    sc.write_frame(out_fh, sc.TAG_CHUNK, sp_code, send_n, [oa[:send_n], op[:send_n], ot[:send_n], oh[:send_n]])
                    out_fh.flush()
                if send_n < tot_n:
                    carry = [
                        np.ascontiguousarray(oa[send_n:]),
                        np.ascontiguousarray(op[send_n:]),
                        np.ascontiguousarray(ot[send_n:]),
                        np.ascontiguousarray(oh[send_n:]),
                    ]
        if flush_all and carry is not None:
            tot_n = int(carry[0].size)
            if tot_n > 0:
                sc.write_frame(out_fh, sc.TAG_CHUNK, sp_code, tot_n, carry)
                out_fh.flush()
            carry = None

    for c_t, c_r, c_s, c_d, c_rel in shf.iter_parquet_raw_chunks(pdir, ev_files, day_bounds, use_native_id=use_native_id):
        n_w = int(she_lib.she_feed_stream_chunk(
            eng, int(c_t.size),
            c_t.ctypes.data, c_r.ctypes.data, c_s.ctypes.data, c_d.ctypes.data, c_rel.ctypes.data,
        ))
        assert n_w >= 0, f"she_feed_stream_chunk error {n_w} on {sp}"
        _emit_chunk(n_w, flush_all=False)

    fin_n = ctypes.c_int64(0)
    tot_w = ctypes.c_int64(0)
    mism = int(she_lib.she_end_stream(eng, ctypes.byref(fin_n), ctypes.byref(tot_w)))
    assert mism == 0 and int(tot_w.value) == n_raw_exp, (
        f"{sp}: she_end_stream mismatch! mism={mism} tot={tot_w.value} exp={n_raw_exp}"
    )
    _emit_chunk(int(fin_n.value), flush_all=True)

    if emit_out and out_fh is not None:
        sc.write_frame(out_fh, sc.TAG_SPLIT_END, sp_code, n_raw_exp, [])
        out_fh.flush()

    if track_f3 and out_fh is not None:
        nf3 = int(she_lib.she_get_f3_size(eng))
        oc = np.empty(nf3, dtype=np.int32)
        ow = np.empty(nf3, dtype=np.int64)
        of = np.empty(nf3, dtype=np.int32)
        she_lib.she_copy_f3(eng, oc.ctypes.data, ow.ctypes.data, of.ctypes.data)
        sc.write_frame(out_fh, sc.TAG_F3_DATA, sp_code, nf3, [oc, ow, of])

        na = int(she_lib.she_get_active_size(eng))
        as_n = np.empty(na, dtype=np.int32)
        as_w = np.empty(na, dtype=np.int64)
        she_lib.she_copy_active(eng, as_n.ctypes.data, as_w.ctypes.data)
        sc.write_frame(out_fh, sc.TAG_ACT_DATA, sp_code, na, [as_n, as_w])
        out_fh.flush()
        del oc, ow, of, as_n, as_w

    del a_src, a_dst, a_rel, a_tf, a_tl, a_cnt, a2p
    gc.collect()
    return {"split": sp, "n_raw": n_raw_exp, "n_agg": n_agg, "n_pairs": n_pairs, "sec": round(perf_counter() - t0, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("test-from-snap", "build-snap", "full-all"), required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--p1-cache-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--emit-train-tail-cut", type=int, default=-1)
    ap.add_argument("--use-native-id", type=int, default=1)
    args = ap.parse_args()

    t_proc0 = perf_counter()
    repo_root = Path(args.repo_root)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(repo_root)
    import p1_struct_hist_fast as shf
    from build_struct_history import build_node_parent_dirs_and_train_vocabs
    from src.recon.data_loader import DEFAULT_RESOLVED_SPLITS

    ds_u = args.dataset.upper()
    cdir = Path(args.p1_cache_root) / ds_u
    proto = json.loads(Path(DEFAULT_RESOLVED_SPLITS).read_text(encoding="utf-8"))
    ds_proto = proto["datasets"][ds_u]["main"]
    pdir = Path(ds_proto["parquet_dir"])
    assert "datasets_v2" in str(pdir.resolve()), f"SAFETY ABORT: non-V2 parquet_dir={pdir.resolve()}"
    ev_files = list(json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))["tables"]["event_table"]["files"])
    use_native = bool(args.use_native_id)

    she_lib = shf.get_she_fast_lib()
    out_fh = sys.stdout.buffer
    _try_grow_pipe(out_fh.fileno(), 1024 * 1024)

    stats: dict[str, Any] = {"dataset": ds_u, "mode": args.mode, "splits": {}}

    if args.mode == "test-from-snap":
        snap_dir = Path(args.snap_dir)
        t_ld0 = perf_counter()
        with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
            node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
            node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        with np.load(snap_dir / "node_struct_meta.npz", allow_pickle=False) as sm:
            node_parent_dir = np.ascontiguousarray(sm["node_parent_dir"], dtype=np.int32)
        num_nodes = int(node_types.size)
        eng = she_lib.she_create(
            num_nodes, node_types.ctypes.data, node_role_id.ctypes.data,
            node_parent_dir.ctypes.data, int(shf.TICK_NS),
        )
        assert eng
        try:
            rc = int(she_lib.she_load_state(eng, str(snap_dir / "struct_hist_post_val.bin").encode("utf-8")))
            assert rc >= 0, f"she_load_state failed: {rc}"
            stats["snap_load_sec"] = round(perf_counter() - t_ld0, 3)
            stats["splits"]["test"] = _stream_one_split(
                she_lib, eng, cdir, pdir, ev_files, ds_proto["day_boundaries_et"]["test"],
                "test", 2, emit_out=True, track_f3=True, out_fh=out_fh, use_native_id=use_native,
            )
        finally:
            she_lib.she_destroy(eng)

    elif args.mode in ("build-snap", "full-all"):
        meta = build_node_parent_dirs_and_train_vocabs(ds_u)
        if args.mode == "build-snap":
            snap_dir = Path(args.snap_dir)
            snap_dir.mkdir(parents=True, exist_ok=True)
            node_role_v = np.ascontiguousarray(meta["role_train_vocab"][meta["node_role_id"]], dtype=np.int32)
            node_dir_v = np.ascontiguousarray(meta["dir_train_vocab"][meta["node_parent_dir"]], dtype=np.int32)
            node_cat_v = np.ascontiguousarray(meta["cat_train_vocab"][meta["node_cat_id"]], dtype=np.int32)
            np.savez(
                snap_dir / "node_struct_meta.npz",
                node_parent_dir=meta["node_parent_dir"],
                dir_train_vocab=meta["dir_train_vocab"],
                role_train_vocab=meta["role_train_vocab"],
                cat_train_vocab=meta["cat_train_vocab"],
                node_role_v=node_role_v,
                node_dir_v=node_dir_v,
                node_cat_v=node_cat_v,
            )
        elif args.snap_dir:
            # In full-all mode, optionally write node_struct_meta to a tiny temp path for GPY
            np.savez(
                Path(args.snap_dir) / "node_struct_meta.npz",
                node_parent_dir=meta["node_parent_dir"],
                dir_train_vocab=meta["dir_train_vocab"],
                role_train_vocab=meta["role_train_vocab"],
                cat_train_vocab=meta["cat_train_vocab"],
            )

        num_nodes = int(meta["node_types"].size)
        eng = she_lib.she_create(
            num_nodes, meta["node_types"].ctypes.data, meta["node_role_id"].ctypes.data,
            meta["node_parent_dir"].ctypes.data, int(shf.TICK_NS),
        )
        assert eng
        try:
            need_tr_emit = args.emit_train_tail_cut >= 0
            t_cut = args.emit_train_tail_cut if need_tr_emit else None
            stats["splits"]["train"] = _stream_one_split(
                she_lib, eng, cdir, pdir, ev_files, ds_proto["day_boundaries_et"]["train"],
                "train", 0, emit_out=need_tr_emit, track_f3=False, out_fh=out_fh,
                use_native_id=use_native, t_cut_min=t_cut,
            )
            stats["splits"]["val"] = _stream_one_split(
                she_lib, eng, cdir, pdir, ev_files, ds_proto["day_boundaries_et"]["val"],
                "val", 1, emit_out=True, track_f3=False, out_fh=out_fh, use_native_id=use_native,
            )
            if args.mode == "build-snap":
                t_sv0 = perf_counter()
                rc = int(she_lib.she_save_state(eng, str(Path(args.snap_dir) / "struct_hist_post_val.bin").encode("utf-8")))
                assert rc >= 0, f"she_save_state failed: {rc}"
                stats["snap_save_sec"] = round(perf_counter() - t_sv0, 3)
                stats["snap_entries"] = rc
            else:
                stats["splits"]["test"] = _stream_one_split(
                    she_lib, eng, cdir, pdir, ev_files, ds_proto["day_boundaries_et"]["test"],
                    "test", 2, emit_out=True, track_f3=True, out_fh=out_fh, use_native_id=use_native,
                )
        finally:
            she_lib.she_destroy(eng)

    stats["worker_wall_sec"] = round(perf_counter() - t_proc0, 3)
    stats["worker_peak_rss_mb"] = sc.peak_rss_mb()
    jb = json.dumps(stats).encode("utf-8")
    sc.write_frame(out_fh, sc.TAG_WORKER_STATS, 0, len(jb), [jb])
    sc.write_frame(out_fh, sc.TAG_DONE, 0, 0, [])
    out_fh.flush()


if __name__ == "__main__":
    main()
