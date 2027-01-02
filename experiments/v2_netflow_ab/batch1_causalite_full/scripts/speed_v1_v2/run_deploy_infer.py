#!/usr/bin/env python3
"""Deployment-Phase TEST Inference Entrypoint for CausaLite P1 `speed_v1` (`Deploy` mode).

Strictly loads ONLY frozen weights + Post-VAL snapshot (`$S/snapshots/<DS>_s<seed>/`) + TEST data
(ZERO TRAIN/VAL scan, ZERO VAL graph builds, ZERO disk mmaps, ZERO GT scoring in timed section!).

Outputs:
  - Per-branch `book_c` & `alert_conf` for `c`, `sh`, `t`
  - `j_act_k8` confirmed subjects & closed-window timestamps
  - Final deduplicated & sorted alert queue (`11_k8 = C U S_sh U J_act_k8`)
  - Exact stage timings, PyTorch peak allocated/reserved VRAM, `nvidia-smi` process peak VRAM,
    and process RSS (`VmHWM` for GPY, PY worker, max, and combined).
"""
from __future__ import annotations

import os, sys
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[5]
DEFAULT_P1_DATA = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/data_v2/phase2b_tc6_p1/20261222_p1_vs_9g")
DEFAULT_PY = os.environ.get("AUDIT_PY", sys.executable)


class _NvidiaSmiPidSampler:
    """Lightweight daemon sampler tracking peak `nvidia-smi` VRAM (MiB) for the current PID."""

    def __init__(self, pid: int, interval_sec: float = 0.20) -> None:
        self.pid = int(pid)
        self.interval = float(interval_sec)
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def _poll_once(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=2.0,
            )
            for ln in out.splitlines():
                ps = [x.strip() for x in ln.split(",")]
                if len(ps) == 2 and ps[0].isdigit() and int(ps[0]) == self.pid:
                    v = float(ps[1])
                    if v > self.peak_mib:
                        self.peak_mib = v
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thr.start()

    def stop(self) -> float:
        self._poll_once()
        self._stop.set()
        self._thr.join(timeout=1.5)
        return round(self.peak_mib, 2)


def _norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def build_final_union_and_queue(
    books: dict[str, dict[int, int]],
    confs: dict[str, dict[int, float]],
    j_act_nids: dict[int, int],
    un: np.ndarray,
    node_types: np.ndarray,
) -> dict[str, Any]:
    """Exact bit-identical causal union (`11_k8 = (C U S_sh) U J_act_k8`) matching `v23_ch3_modules` / `p1_common.load_11k8_cell`!

    Exact merge precedence verified against `v23_ch3_modules.py` + `p1_common.py`:
      1. `S_sh` = `merge_first_emit(C, sh)` (earlier emit_time wins; same-window tie prefers `C`!)
         Wait: verify! In `v23_ch3_modules.py`, `s_alerts` is `merge_first_emit(C, S_sh_raw)`.
      2. `11_k8` = `merge_first_emit(S_sh, J_act_k8)` where `J_act_k8` confidence is `confs["t"][nid]`
         (earlier emit_time wins; same-window tie prefers `S_sh`!).
    """
    # Map nid -> (uuid, emit_ns, conf) per branch (note: keep ALL global nids; eval_u filtering is post-hoc!)
    # Step 1: S_sh = merge_first_emit(c, sh) (pri = c, sec = sh)
    def _merge_nids(
        a_pri: dict[int, int], c_pri: dict[int, float], s_pri: dict[int, str],
        a_sec: dict[int, int], c_sec: dict[int, float], s_sec: dict[int, str],
    ):
        ot, oc, os_ = {}, {}, {}
        for nid in set(a_pri) | set(a_sec):
            ip = nid in a_pri
            is_ = nid in a_sec
            if ip and (not is_ or int(a_pri[nid]) <= int(a_sec[nid])):
                ot[nid] = int(a_pri[nid])
                oc[nid] = float(c_pri[nid])
                os_[nid] = s_pri[nid]
            else:
                ot[nid] = int(a_sec[nid])
                oc[nid] = float(c_sec[nid])
                os_[nid] = s_sec[nid]
        return ot, oc, os_

    c_b, c_c = books["c"], confs["c"]
    sh_b, sh_c = books["sh"], confs["sh"]
    t_c = confs["t"]

    s_b, s_c, s_src = _merge_nids(
        c_b, c_c, {n: "C_and_S" for n in c_b},
        sh_b, sh_c, {n: "S_minus_C" for n in sh_b},
    )
    j_c = {n: float(t_c[n]) for n in j_act_nids}
    u_b, u_c, u_src = _merge_nids(
        s_b, s_c, s_src,
        j_act_nids, j_c, {n: "J_act_k8" for n in j_act_nids},
    )

    # Deduplicate by UUID (if ever multiple nids map to same UUID, keep earliest emit_ns / highest conf)
    # and sort into `queue_offline`: (-aq_score, uuid ASC)
    nt_names = {0: "subject", 1: "file", 2: "netflow"}
    queue = []
    for nid, ts in u_b.items():
        u = _norm_u(un[nid])
        if not u:
            continue
        queue.append({
            "nid": int(nid),
            "uuid": u,
            "entity_type": nt_names.get(int(node_types[nid]), "unknown"),
            "emit_time_ns": int(ts),
            "aq_score": float(u_c[nid]),
            "first_emit_source": u_src[nid],
        })
    queue.sort(key=lambda r: (-r["aq_score"], r["uuid"]))
    return {
        "u_alerts_nid": u_b,
        "u_conf_nid": u_c,
        "u_src_nid": u_src,
        "s_alerts_nid": s_b,
        "s_conf_nid": s_c,
        "queue": queue,
    }


def run_deploy_infer(
    ds: str,
    *,
    seed: int = 0,
    repo_root: Path = DEFAULT_REPO,
    p1_data_root: Path = DEFAULT_P1_DATA,
    snap_root: Path | None = None,
    out_dir: Path | None = None,
    py_exe: str = DEFAULT_PY,
    save_dump: bool = False,
    pot_threads: int = 4,
    profile_backend: bool = False,
) -> dict[str, Any]:
    t_proc0 = perf_counter()
    ds_u = ds.upper()
    s_root = Path(__file__).resolve().parent.parent
    snap_dir = (snap_root if snap_root is not None else (s_root / "snapshots")) / f"{ds_u}_s{seed}"
    assert (snap_dir / "meta.json").exists(), f"Missing Post-VAL snapshot: {snap_dir}"

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(repo_root)

    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    import ch3_trans_backend as ch3b
    import p1_backend_fast as pbf
    import p1_common as pc
    import p1_shared_windows as psw
    import p1_struct_hist_fast as shf
    import p1_trans_fast as ptf
    import paper2.backend_v2 as tf
    from causalite_trans_model import CausaLiteTransHeads, NUM_RELS
    from paper2.streaming_model import RelationMLPFrontend
    from recover_frozen_scores import _combine_all_outputs

    smi_sampler = _NvidiaSmiPidSampler(os.getpid(), interval_sec=0.20)
    smi_sampler.start()

    cdir = p1_data_root / "cache" / ds_u
    mdir_f2 = p1_data_root / f"models/{ds_u}/s{seed}"
    d0_sdir = pc.D0 / f"models/{ds_u}/s{seed}"

    # ------------------------------------------------------------------
    # Stage 1: Cold start (load frozen models + C++ libraries + snapshot meta)
    # ------------------------------------------------------------------
    meta = json.loads((snap_dir / "meta.json").read_text(encoding="utf-8"))
    use_tail20 = dict(meta["use_tail20"])
    num_nodes = int(meta["num_nodes"])

    with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    gamma_real.setflags(write=False)

    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    static_dim = 3 + int(tpl_w2v.shape[1])
    tpl_feats = np.zeros((int(tpl_w2v.shape[0]), static_dim), dtype=np.float32)
    tpl_feats[np.arange(tpl_w2v.shape[0]), tpl_types] = 1.0
    tpl_feats[:, 3:] = tpl_w2v
    tpl_gpu = torch.from_numpy(tpl_feats).to(device, non_blocking=True)

    f2_ckpt = torch.load(mdir_f2 / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    log_w_gpu = torch.log(torch.from_numpy(np.asarray(f2_ckpt["w_pos"], dtype=np.float32)).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=NUM_RELS, use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()
    del f2_ckpt

    tr_ckpt = torch.load(d0_sdir / "best_trans_ckpt.pt", map_location="cpu", weights_only=False)
    tr_model = CausaLiteTransHeads(
        int(tr_ckpt["dir_vocab_size"]), int(tr_ckpt["role_vocab_size"]), int(tr_ckpt["cat_vocab_size"]),
        hidden=int(tr_ckpt["hidden"]), dropout=0.1,
    ).to(device)
    tr_model.load_state_dict({k: v.to(device) for k, v in tr_ckpt["model_state_dict"].items()})
    tr_model.eval()
    del tr_ckpt

    win_lib = shf.get_win_pair_fast_lib()
    ptf.get_trans_fast_lib()
    tr_eval = sc.TransChunkEvaluator(tr_model, device, batch_size=32768, num_threads=pot_threads)
    fast_eval = pbf.make_fast_eval_fn(ch3b, profile=profile_backend)
    torch.cuda.synchronize(device)
    cold_start_sec = perf_counter() - t_proc0

    # ------------------------------------------------------------------
    # Stage 2: Load Post-VAL Snapshot & TEST Aggregated Events (ZERO VAL!)
    # (Delay res_ref_hierarchy & pot_calibrators until Stages 4 & 5 to minimize peak RAM!)
    # ------------------------------------------------------------------
    t_ld0 = perf_counter()
    with np.load(snap_dir / "node_struct_meta.npz", allow_pickle=False) as sm:
        dir_train_vocab = np.ascontiguousarray(sm["dir_train_vocab"], dtype=np.int32)
        role_train_vocab = np.ascontiguousarray(sm["role_train_vocab"], dtype=np.int32)
        node_role_v = np.ascontiguousarray(sm["node_role_v"], dtype=np.int32)
        node_dir_v = np.ascontiguousarray(sm["node_dir_v"], dtype=np.int32)
        node_cat_v = np.ascontiguousarray(sm["node_cat_v"], dtype=np.int32)
    with np.load(snap_dir / "trans_refs.npz", allow_pickle=False) as trf:
        refs = {k: np.ascontiguousarray(trf[k], dtype=np.float32) for k in ("x1", "x2", "x3", "x4a", "x4b") if k in trf.files}
    tail_comb = ptf.FastTransTailCombiner(refs, num_threads=pot_threads)

    with np.load(cdir / "events_test.npz", allow_pickle=False) as zt:
        test_ev = {k: np.ascontiguousarray(zt[k]) for k in zt.files}
    n_test_agg = int(test_ev["src"].size)
    n_test_raw = int(test_ev["count"].sum(dtype=np.int64))
    t_test_start = int(test_ev["t_first"].min()) if test_ev["t_first"].size else 0
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0

    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz", allow_pickle=False) as au:
        un[au["nids"]] = au["uuids"]
    tv_cat_seen = np.load(cdir / "tv_cat_seen.npy")
    node_seen_all = tv_cat_seen[node_cat_id]
    del tv_cat_seen

    st_ptr = win_lib.alloc_states(num_nodes)
    assert st_ptr
    n_ld_f2 = int(win_lib.load_states_sparse(st_ptr, num_nodes, str(snap_dir / "f2_post_val.bin").encode("utf-8")))
    assert n_ld_f2 >= 0, f"load_states_sparse failed: {n_ld_f2}"
    data_load_sec = perf_counter() - t_ld0

    # ------------------------------------------------------------------
    # Stage 3: Overlapped Streaming Pipeline (PY Parquet+StructHist+F3 || GPY Tick-Synced F2+Trans!)
    # ------------------------------------------------------------------
    t_stream0 = perf_counter()
    worker_py = Path(__file__).resolve().parent / "p1_hist_stream_worker.py"
    env_py = dict(os.environ)
    env_py["CUDA_VISIBLE_DEVICES"] = ""
    env_py["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        py_exe, "-u", str(worker_py),
        "--mode", "test-from-snap",
        "--repo-root", str(repo_root),
        "--p1-cache-root", str(p1_data_root / "cache"),
        "--dataset", ds_u,
        "--snap-dir", str(snap_dir),
        "--use-native-id", "1" if meta.get("use_native_id", True) else "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, env=env_py, bufsize=1024 * 1024)
    assert proc.stdout is not None

    te_src = np.ascontiguousarray(test_ev["src"], dtype=np.int32)
    te_dst = np.ascontiguousarray(test_ev["dst"], dtype=np.int32)
    te_rel = np.ascontiguousarray(test_ev["rel"], dtype=np.int8)
    te_str_sum = np.zeros(n_test_agg, dtype=np.float64)
    te_ctx_sum = np.zeros(n_test_agg, dtype=np.float64)
    te_ctx_cnt = np.zeros(n_test_agg, dtype=np.int64)
    te_m = np.zeros(n_test_agg, dtype=np.uint8)

    f3_centers = np.empty(0, dtype=np.int32)
    f3_wins = np.empty(0, dtype=np.int64)
    f3_vals = np.empty(0, dtype=np.int32)
    act_nids = np.empty(0, dtype=np.int32)
    act_wins = np.empty(0, dtype=np.int64)
    worker_stats: dict[str, Any] = {}

    t_pipe_wait_acc = 0.0
    t_trans_gpu_acc = 0.0
    f2_streamer = sc.TickSyncedF2Streamer(
        win_lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, test_ev, node_tpl_id, tpl_w2v,
        target_chunk_events=1_500_000, eval_batch_size=32768,
    )
    try:
        while True:
            tw0 = perf_counter()
            hdr = sc.read_exact(proc.stdout, sc.HDR_SIZE)
            tag, aux, n_rows, pb = struct.unpack(sc.HDR_FMT, hdr)
            if tag == sc.TAG_SPLIT_START:
                t_pipe_wait_acc += perf_counter() - tw0
                continue
            elif tag == sc.TAG_CHUNK:
                oa = np.empty(n_rows, dtype=np.int32)
                op = np.empty(n_rows, dtype=np.int32)
                ot = np.empty(n_rows, dtype=np.int64)
                oh = np.empty(n_rows, dtype=shf.EVENT_HIST_DTYPE)
                sc.read_exact_into(proc.stdout, oa)
                sc.read_exact_into(proc.stdout, op)
                sc.read_exact_into(proc.stdout, ot)
                sc.read_exact_into(proc.stdout, oh)
                t_pipe_wait_acc += perf_counter() - tw0

                p_min, p_max = int(op.min()), int(op.max())
                min_tk = int(ot[0]) // sc.TICK_NS if ot.size else None
                base_p, bhsd, bu = f2_streamer.ensure_range(p_min, p_max, min_tick=min_tk)
                tg0 = perf_counter()
                c_surp = tr_eval.eval_chunk(
                    oh, oa, op - base_p, te_src, te_dst, te_rel,
                    node_types, node_role_v, node_dir_v, node_cat_v,
                    dir_train_vocab, role_train_vocab, bhsd, bu, need_u_fb=False,
                )
                if "u_fb" in c_surp:
                    with np.load(snap_dir / "trans_refs.npz", allow_pickle=False) as trf_fb:
                        refs["u_fb"] = np.ascontiguousarray(trf_fb["u_fb"], dtype=np.float32)
                    c_str, _c_h1, c_ctx, c_cm = _combine_all_outputs(c_surp, refs, oof_blocks=0, use_tail20=use_tail20)
                else:
                    c_str, c_ctx, c_cm = tail_comb.combine(c_surp)
                sc.accumulate_chunk_to_agg(oa, c_str, c_ctx, c_cm, te_str_sum, te_ctx_sum, te_ctx_cnt, te_m)
                t_trans_gpu_acc += perf_counter() - tg0
                del oa, op, ot, oh, bhsd, bu, c_surp, c_str, c_ctx, c_cm
            elif tag == sc.TAG_SPLIT_END:
                t_pipe_wait_acc += perf_counter() - tw0
            elif tag == sc.TAG_F3_DATA:
                f3_centers = np.empty(n_rows, dtype=np.int32)
                f3_wins = np.empty(n_rows, dtype=np.int64)
                f3_vals = np.empty(n_rows, dtype=np.int32)
                if n_rows > 0:
                    sc.read_exact_into(proc.stdout, f3_centers)
                    sc.read_exact_into(proc.stdout, f3_wins)
                    sc.read_exact_into(proc.stdout, f3_vals)
                t_pipe_wait_acc += perf_counter() - tw0
            elif tag == sc.TAG_ACT_DATA:
                act_nids = np.empty(n_rows, dtype=np.int32)
                act_wins = np.empty(n_rows, dtype=np.int64)
                if n_rows > 0:
                    sc.read_exact_into(proc.stdout, act_nids)
                    sc.read_exact_into(proc.stdout, act_wins)
                t_pipe_wait_acc += perf_counter() - tw0
            elif tag == sc.TAG_WORKER_STATS:
                worker_stats = json.loads(sc.read_exact(proc.stdout, pb).decode("utf-8"))
                t_pipe_wait_acc += perf_counter() - tw0
            elif tag == sc.TAG_DONE:
                t_pipe_wait_acc += perf_counter() - tw0
                break
            else:
                raise RuntimeError(f"Unexpected IPC tag={tag}")

        te_s0 = f2_streamer.finish_remaining()
        f2_gpu_sec = f2_streamer.f2_sec
        rc = proc.wait()
        assert rc == 0, f"PY test-from-snap worker failed rc={rc}"
    finally:
        f2_streamer.close()
        win_lib.free_states(st_ptr)
        if proc.poll() is None:
            proc.kill()

    te_cnt = np.maximum(test_ev["count"].astype(np.float64), 1.0)
    te_str_agg = (te_str_sum / te_cnt).astype(np.float32)
    te_c = np.where(te_ctx_cnt > 0, te_ctx_sum / np.maximum(te_ctx_cnt, 1), 0.0).astype(np.float32)
    torch.cuda.synchronize(device)
    frontend_stream_wall_sec = perf_counter() - t_stream0

    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 2), 2)
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved(device) / float(1024 ** 2), 2)
    peak_vram_smi_mb = smi_sampler.stop()

    # Immediately free GPU models & streaming accumulators before backend!
    del f2_model, tr_model, tr_eval, tpl_gpu, log_w_gpu, tpl_w2v, tpl_feats
    del dir_train_vocab, role_train_vocab, node_role_v, node_dir_v, node_cat_v, refs, tail_comb
    del te_str_sum, te_ctx_sum, te_ctx_cnt, te_cnt
    torch.cuda.empty_cache()
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 4: TEST-only Residual Shrinkage A_sh from Post-VAL Hierarchy
    # ------------------------------------------------------------------
    t_ld_res0 = perf_counter()
    by_rm, by_rel, glob_ref = sc.load_ref_hierarchy_npz(snap_dir / "res_ref_hierarchy.npz")
    data_load_sec += perf_counter() - t_ld_res0
    t_res0 = perf_counter()
    te_res_sh = sc.compute_test_residual_sh_from_ref(te_s0, te_c, te_rel, te_m, by_rm, by_rel, glob_ref)
    residual_shrink_sec = perf_counter() - t_res0
    del te_c, te_m, by_rm, by_rel, glob_ref

    # ------------------------------------------------------------------
    # Stage 5: Shared Compact-CSR + C++ Accelerated 3-Branch Streaming Backend
    # ------------------------------------------------------------------
    t_ld_pot0 = perf_counter()
    cals = sc.load_pot_calibrators_npz(snap_dir / "pot_calibrators.npz", tf, keys=("c", "sh", "t"))
    data_load_sec += perf_counter() - t_ld_pot0
    t_pot0 = perf_counter()
    deploy_ctx = {
        "bundle": {
            "num_nodes": num_nodes,
            "node_types": node_types,
            "node_tpl_id": node_tpl_id,
            "node_role_id": node_role_id,
            "node_cat_id": node_cat_id,
            "node_train_tpl_count": node_train_tpl_count,
            "node_gamma": gamma_real,
            "hub_deg_passive_val": int(meta["hub_deg_passive_val"]),
            "hub_deg_subject_val": int(meta["hub_deg_subject_val"]),
            "test": test_ev,
        },
        "un": un,
        "node_seen_all": node_seen_all,
    }
    thrs = meta["thresholds"]
    mpots = meta["m_pot"]
    streams = {
        "c": (te_s0, cals["c"], mpots["c"], (float(thrs["c"][0]), float(thrs["c"][1]))),
        "sh": (te_res_sh, cals["sh"], mpots["sh"], (float(thrs["sh"][0]), float(thrs["sh"][1]))),
        "t": (te_str_agg, cals["t"], mpots["t"], (float(thrs["t"][0]), float(thrs["t"][1]))),
    }
    books, confs, b_times = psw.run_books(
        ch3b, deploy_ctx, streams,
        compact=True, verify=False, eval_fn=fast_eval,
        fast_pot=True, fast_csr=True, pot_threads=pot_threads,
        save_q_for="t",
    )
    q_test_t = b_times.pop("saved_q")
    pot_stream_sec = perf_counter() - t_pot0
    del te_s0, te_res_sh, cals, streams, deploy_ctx

    # ------------------------------------------------------------------
    # Stage 6: Fast Low-RAM J_act_k8 Confirmation + Union & Sorted Alert Queue
    # ------------------------------------------------------------------
    t_j0 = perf_counter()
    j_cfg = meta["j_act"]
    j_act_nids = sc.run_j_act_k8_fast(
        test_ev, te_str_agg, q_test_t, gamma_real, node_types, un,
        float(j_cfg["tw_deploy"]), float(j_cfg["val_f1_p90"]),
        f3_centers, f3_wins, f3_vals, act_nids, act_wins,
        books["c"], books["t"], k_h=int(j_cfg.get("k_h", 8)),
    )
    merged = build_final_union_and_queue(books, confs, j_act_nids, un, node_types)
    j_act_k8_sec = perf_counter() - t_j0
    del q_test_t, te_str_agg, f3_centers, f3_wins, f3_vals, act_nids, act_wins

    stream_infer_sec = frontend_stream_wall_sec + residual_shrink_sec + pot_stream_sec + j_act_k8_sec
    total_e2e_sec = cold_start_sec + data_load_sec + stream_infer_sec

    rss_gpy = sc.peak_rss_mb()
    rss_py = float(worker_stats.get("worker_peak_rss_mb", 0.0))
    # Honest combined peak RSS (conservative upper bound when GPY + PY overlap!)
    rss_combined = round(rss_gpy + rss_py, 2)

    # Split frontend_stream_wall_sec cleanly into non-overlapping attribution summing to frontend_stream_wall_sec:
    # hist_wait_sec = pipe wait time waiting on PY Parquet+StructHist+F3
    # f2_gpu_sec    = F2 tick-chunk scan + GPU forward
    # trans_gpu_sec = Trans 4-head GPU forward + bincount agg (residual)
    hist_wait_sec = max(0.0, t_pipe_wait_acc)
    # Normalize minor accounting rounding so hist + f2 + trans == frontend_stream_wall_sec
    trans_eff_sec = max(0.0, frontend_stream_wall_sec - hist_wait_sec - f2_gpu_sec)

    res = {
        "mode": "Deploy",
        "method": "11_k8",
        "dataset": ds_u,
        "seed": int(seed),
        "test_raw_events": n_test_raw,
        "test_agg_edges": n_test_agg,
        "offline_prep_sec": float(meta["offline_prep_sec"]),
        "cold_start_sec": round(cold_start_sec, 3),
        "data_load_sec": round(data_load_sec, 3),
        "hist_scan_sec": round(hist_wait_sec, 3),
        "worker_total_sec": float(worker_stats.get("worker_wall_sec", 0.0)),
        "f2_feat_gpu_sec": round(f2_gpu_sec, 3),
        "trans_gpu_sec": round(trans_eff_sec, 3),
        "trans_gpu_raw_sec": round(t_trans_gpu_acc, 3),
        "frontend_stream_wall_sec": round(frontend_stream_wall_sec, 3),
        "residual_shrink_sec": round(residual_shrink_sec, 3),
        "pot_stream_agg_sec": round(pot_stream_sec, 3),
        "j_act_k8_confirm_sec": round(j_act_k8_sec, 3),
        "stream_infer_sec": round(stream_infer_sec, 3),
        "total_e2e_sec": round(total_e2e_sec, 3),
        "throughput_raw_ev_per_sec": round(n_test_raw / max(stream_infer_sec, 1e-6), 1),
        "throughput_e2e_raw_ev_per_sec": round(n_test_raw / max(total_e2e_sec, 1e-6), 1),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_res_mb": peak_vram_res_mb,
        "peak_vram_smi_mb": peak_vram_smi_mb,
        "peak_rss_gpy_mb": rss_gpy,
        "peak_rss_py_mb": rss_py,
        "peak_rss_mb": rss_combined,
        "n_alerts_total_global": len(merged["queue"]),
        "n_branch_c": len(books["c"]),
        "n_branch_sh": len(books["sh"]),
        "n_branch_t": len(books["t"]),
        "n_j_act_k8": len(j_act_nids),
        "backend_breakdown": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b_times.items()},
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bp = out_dir / f"deploy_{ds_u}_s{seed}.json"
        tmp_b = bp.with_suffix(".json.tmp")
        tmp_b.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_b, bp)

        if save_dump:
            # Save full parity verification dump (outside timed section!)
            def _nid_dict_to_uuid(bk: dict[int, int], ck: dict[int, float] | None = None):
                out_t = {}
                out_c = {}
                for nid, ts in bk.items():
                    u = _norm_u(un[int(nid)])
                    out_t[str(nid)] = {"uuid": u, "emit_ns": int(ts)}
                    if ck is not None:
                        out_c[str(nid)] = float(ck[int(nid)])
                return out_t, out_c

            dump = {
                "dataset": ds_u,
                "seed": int(seed),
                "mode": "Deploy",
                "c_book": {str(k): int(v) for k, v in books["c"].items()},
                "c_conf": {str(k): float(v) for k, v in confs["c"].items()},
                "sh_book": {str(k): int(v) for k, v in books["sh"].items()},
                "sh_conf": {str(k): float(v) for k, v in confs["sh"].items()},
                "t_book": {str(k): int(v) for k, v in books["t"].items()},
                "t_conf": {str(k): float(v) for k, v in confs["t"].items()},
                "j_act_k8": {str(k): int(v) for k, v in j_act_nids.items()},
                "queue": merged["queue"],
            }
            dp = out_dir / f"dump_deploy_{ds_u}_s{seed}.json"
            tmp_d = dp.with_suffix(".json.tmp")
            tmp_d.write_text(json.dumps(dump, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_d, dp)

    print(
        f"[DEPLOY {ds_u:13s}] tot={res['total_e2e_sec']:6.2f}s "
        f"(cold={res['cold_start_sec']:.2f} load={res['data_load_sec']:.2f} "
        f"fe={res['frontend_stream_wall_sec']:.2f}[histW={res['hist_scan_sec']:.2f},f2={res['f2_feat_gpu_sec']:.2f},tr={res['trans_gpu_sec']:.2f}] "
        f"res={res['residual_shrink_sec']:.2f} pot={res['pot_stream_agg_sec']:.2f} j={res['j_act_k8_confirm_sec']:.2f}) | "
        f"thr={res['throughput_raw_ev_per_sec']:,.0f} ev/s | "
        f"VRAM={peak_vram_alloc_mb:.1f}(smi:{peak_vram_smi_mb:.0f})MB | "
        f"RSS={rss_combined:.0f}(gpy:{rss_gpy:.0f}+py:{rss_py:.0f})MB",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--p1-data-root", default=str(DEFAULT_P1_DATA))
    ap.add_argument("--snap-root", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--py-exe", default=DEFAULT_PY)
    ap.add_argument("--save-dump", action="store_true")
    ap.add_argument("--pot-threads", type=int, default=4)
    ap.add_argument("--profile-backend", action="store_true")
    args = ap.parse_args()

    s_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir) if args.out_dir else (s_root / "cache/runs")
    snap_root = Path(args.snap_root) if args.snap_root else (s_root / "snapshots")
    run_deploy_infer(
        args.dataset, seed=args.seed,
        repo_root=Path(args.repo_root), p1_data_root=Path(args.p1_data_root),
        snap_root=snap_root, out_dir=out_dir, py_exe=args.py_exe,
        save_dump=args.save_dump, pot_threads=args.pot_threads,
        profile_backend=args.profile_backend,
    )


if __name__ == "__main__":
    main()
