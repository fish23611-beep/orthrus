#!/usr/bin/env python3
"""Clean Isolated Seed-0 V2 Efficiency, Parameter Audit, & 4-Level Parity Benchmark
for `CLEARSCOPE_E3` and `CLEARSCOPE_E5` strictly inside `batch1_causalite_full/`.

Must ONLY be run when BOTH GPUs are idle (zero concurrent training/ablation compute).

Executes sequentially on 1 idle RTX 4090 (default GPU 0):
  1. Exact V2 Parameter & Resident State Audit (`params_audit_v2_cs.json`)
  2. Clean Isolated Base-C S0 timing + Base-C VAL OOF `val_fit_s` measurement (matching R3 `efficiency_s0.csv`
     & `p1_efficiency.csv`, asserting 0-diff `alerts_sha256` vs V2 `results_ch3`)
  3. Clean Isolated `speed_v1_v2` Benchmark (`build_deploy_snapshot --force` -> `run_deploy_infer` -> `run_fast_infer`)
     with all 4 C/C++ shared libs precompiled beforehand and ZERO `--save-dump` / ZERO GT eval in timed runs
  4. Separate untimed 4-level parity verification (`Deploy == Full == V2 results_ch3/{DS}_s0`)
"""
from __future__ import annotations

import os, sys
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
REPO_V2 = Path(__file__).resolve().parents[4]
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
DATA_V2 = BATCH_ROOT / "data_v2"
P1_DATA_V2 = DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g"
TRANS_DATA_V2 = DATA_V2 / "thesis_clear_trans_run"
RES_CH3 = BATCH_ROOT / "results_ch3"
EFF_OUT = BATCH_ROOT / "results_efficiency"
SPEED_CODE = BATCH_ROOT / "scripts/speed_v1_v2"
GPY = os.environ.get("GPY", sys.executable)
PY = os.environ.get("AUDIT_PY", sys.executable)
DATASETS = ("CLEARSCOPE_E3", "CLEARSCOPE_E5")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def _norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def check_idle(gpu_idx: int, force: bool = False) -> None:
    out_gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    gpus: dict[int, tuple[int, int]] = {}
    for ln in out_gpu.splitlines():
        ps = [x.strip() for x in ln.split(",")]
        if len(ps) == 3 and ps[0].isdigit():
            gpus[int(ps[0])] = (int(ps[1]), int(ps[2]))
    load1, load5, load15 = os.getloadavg()
    print(f"[IDLE-CHECK] GPUs={gpus} loadavg=({load1:.2f},{load5:.2f},{load15:.2f})", flush=True)
    if not force:
        u, m = gpus[gpu_idx]
        if u > 10 or m > 500:
            raise RuntimeError(f"GPU {gpu_idx} is NOT idle: util={u}% mem={m}MiB")


def audit_params_v2() -> list[dict[str, Any]]:
    import torch

    rows: list[dict[str, Any]] = []
    for ds in DATASETS:
        cdir = P1_DATA_V2 / "cache" / ds
        ck_f2 = torch.load(P1_DATA_V2 / f"models/{ds}/s0/best_checkpoint.pt", map_location="cpu", weights_only=False)
        sd_f2 = ck_f2.get("model_state_dict", ck_f2)
        f2_tot = sum(int(v.numel()) for v in sd_f2.values() if torch.is_tensor(v))
        f2_bytes = sum(int(v.numel()) * v.element_size() for v in sd_f2.values() if torch.is_tensor(v))

        ck_tr = torch.load(TRANS_DATA_V2 / f"models/{ds}/s0/best_trans_ckpt.pt", map_location="cpu", weights_only=False)
        sd_tr = ck_tr.get("model_state_dict", ck_tr)
        h_cnt = {f"head{i}": 0 for i in (1, 2, 3, 4)}
        emb_cnt = 0
        mlp_cnt = 0
        tr_bytes = 0
        for k, v in sd_tr.items():
            if not torch.is_tensor(v):
                continue
            n = int(v.numel())
            tr_bytes += n * v.element_size()
            for i in (1, 2, 3, 4):
                if k.startswith(f"head{i}."):
                    h_cnt[f"head{i}"] += n
            if ".emb_" in k:
                emb_cnt += n
            else:
                mlp_cnt += n
        tr_tot = sum(h_cnt.values())
        assert tr_tot == emb_cnt + mlp_cnt

        with np.load(cdir / "node_meta.npz") as nm:
            num_nodes = int(nm["node_types"].size)
            node_meta_bytes = sum(int(nm[k].nbytes) for k in nm.files)
        tpl_w2v_bytes = int((cdir / "tpl_w2v.npy").stat().st_size)
        with np.load(cdir / "events_val.npz") as zv:
            n_val_agg = int(zv["src"].size)
        with np.load(cdir / "events_test.npz") as zt:
            n_test_agg = int(zt["src"].size)
            n_test_raw = int(zt["count"].sum(dtype=np.int64))
        with np.load(cdir / "events_train.npz") as ztr:
            n_train_agg = int(ztr["src"].size)
            n_train_raw = int(ztr["count"].sum(dtype=np.int64))
        with np.load(cdir / "events_val.npz") as zva:
            n_val_raw = int(zva["count"].sum(dtype=np.int64))

        ref_hier_bytes = 3 * n_val_agg * 8
        c_win_state_bytes = num_nodes * 512
        c_struct_state_bytes = num_nodes * 64
        res_state_base_mb = round((f2_bytes + node_meta_bytes + tpl_w2v_bytes + c_win_state_bytes) / (1024 ** 2), 2)
        res_state_11k8_mb = round(
            (f2_bytes + tr_bytes + node_meta_bytes + tpl_w2v_bytes + c_win_state_bytes + c_struct_state_bytes + ref_hier_bytes)
            / (1024 ** 2),
            2,
        )

        rows.append({
            "dataset": ds,
            "num_nodes": num_nodes,
            "train_agg_edges": n_train_agg,
            "train_raw_events": n_train_raw,
            "val_agg_edges": n_val_agg,
            "val_raw_events": n_val_raw,
            "test_agg_edges": n_test_agg,
            "test_raw_events": n_test_raw,
            "dir_vocab": int(ck_tr["dir_vocab_size"]),
            "role_vocab": int(ck_tr["role_vocab_size"]),
            "cat_vocab": int(ck_tr["cat_vocab_size"]),
            "F2_params": f2_tot,
            "Trans_head1_params": h_cnt["head1"],
            "Trans_head2_params": h_cnt["head2"],
            "Trans_head3_params": h_cnt["head3"],
            "Trans_head4_params": h_cnt["head4"],
            "Trans_emb_params": emb_cnt,
            "Trans_mlp_ln_params": mlp_cnt,
            "Trans_total_params": tr_tot,
            "Total_BaseC_params": f2_tot,
            "Total_11k8_params": f2_tot + tr_tot,
            "Model_weights_BaseC_KB": round(f2_bytes / 1024.0, 2),
            "Model_weights_11k8_KB": round((f2_bytes + tr_bytes) / 1024.0, 2),
            "Ref_hier_cache_MB": round(ref_hier_bytes / (1024 ** 2), 2),
            "Resident_state_BaseC_MB": res_state_base_mb,
            "Resident_state_11k8_MB": res_state_11k8_mb,
        })
        print(
            f"[PARAMS-V2 {ds:13s}] nodes={num_nodes:,} vocab=({ck_tr['dir_vocab_size']},{ck_tr['role_vocab_size']},{ck_tr['cat_vocab_size']}) "
            f"F2={f2_tot:,} Trans={tr_tot:,} Total={f2_tot+tr_tot:,} weights={round((f2_bytes+tr_bytes)/1024,2)}KB",
            flush=True,
        )
    _atomic_write_json(EFF_OUT / "params_audit_v2_cs.json", rows)
    return rows


def worker_basec_and_valfit(ds: str) -> None:
    """Isolated subprocess worker: measures Base-C S0 inference timing + exact Base-C 2-fold VAL OOF `val_fit_s`."""
    t_proc0 = perf_counter()
    os.chdir(REPO_V2)
    os.environ["CAUSALITE_DATA"] = str(DATA_V2)
    for p in (
        str(SPEED_CODE),
        str(REPO_V2 / "experiments/paper2_recon/causalite_p1_final/code"),
        str(REPO_V2),
        str(REPO_V2 / "src"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_23"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22b"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_21"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_clear_trans_run"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_inv_v2"),
        str(REPO_V2 / "experiments/paper2_recon/stage3c_tc6"),
        str(REPO_V2 / "experiments/stage9g"),
        str(REPO_V2 / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
        str(REPO_V2 / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    import ch3_trans_backend as ch3b
    import common_p1_tc6 as cp1
    import p1_common as pc
    import paper2.backend_v2 as tf
    from paper2.streaming_model import RelationMLPFrontend
    from train_f2_cell import _infer_s2_from_pairs, _scan_split_into_ram, _stream_infer_test_s2_chunked

    cp1.CACHE_ROOT = P1_DATA_V2 / "cache"
    cp1.KERNELS_DIR = P1_DATA_V2 / "kernels"
    cp1.MODELS_ROOT = P1_DATA_V2 / "models"

    ds_u = ds.upper()
    cdir = P1_DATA_V2 / "cache" / ds_u
    mdir = P1_DATA_V2 / f"models/{ds_u}/s0"

    # 1. Cold start
    with np.load(cdir / "node_meta.npz") as nm:
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        tpl_types = np.ascontiguousarray(nm["tpl_types"], dtype=np.int8)
    tpl_w2v = np.ascontiguousarray(np.load(cdir / "tpl_w2v.npy"), dtype=np.float32)
    static_dim = 3 + int(tpl_w2v.shape[1])
    tpl_feats = np.zeros((int(tpl_w2v.shape[0]), static_dim), dtype=np.float32)
    tpl_feats[np.arange(tpl_w2v.shape[0]), tpl_types] = 1.0
    tpl_feats[:, 3:] = tpl_w2v
    tpl_gpu = torch.from_numpy(tpl_feats).to(device, non_blocking=True)

    f2_ckpt = torch.load(mdir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    log_w_gpu = torch.log(torch.from_numpy(np.asarray(f2_ckpt["w_pos"], dtype=np.float32)).to(device).clamp_min(1e-12))
    f2_model = RelationMLPFrontend(
        static_dim=static_dim, num_relations=cp1.NUM_RELS_R10M, use_history=True, use_interval_feats=False,
        state_proj_dim=32, hidden1=128, hidden2=64, dropout=0.15, hist_drop=0.35,
    ).to(device)
    f2_model.load_state_dict({k: v.to(device) for k, v in f2_ckpt["model_state_dict"].items()})
    f2_model.eval()
    lib = cp1.get_win_pair_lib_isolated()
    torch.cuda.synchronize(device)
    cold_start_sec = perf_counter() - t_proc0

    # 2. Data load
    t_ld0 = perf_counter()
    ds_ctx = ch3b.load_backend_ds_context(ds_u)
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    n_test_agg = int(test_ev["src"].size)
    n_test_raw = int(test_ev["count"].sum(dtype=np.int64))
    t_test_start = int(test_ev["t_first"].min()) if test_ev["t_first"].size else 0
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    data_load_sec = perf_counter() - t_ld0

    # 3. Feature scan + GPU F2 forward
    t_f0 = perf_counter()
    num_nodes = int(node_tpl_id.size)
    st_ptr = lib.alloc_states(num_nodes)
    assert st_ptr
    try:
        tr_p = _scan_split_into_ram(lib, st_ptr, cdir, "train", node_tpl_id, tpl_w2v)
        del tr_p; gc.collect()
        va_p = _scan_split_into_ram(lib, st_ptr, cdir, "val", node_tpl_id, tpl_w2v)
        va_s2 = _infer_s2_from_pairs(f2_model, tpl_gpu, log_w_gpu, device, va_p)
        del va_p; gc.collect()
        te_s2, *_ = _stream_infer_test_s2_chunked(
            lib, st_ptr, f2_model, tpl_gpu, log_w_gpu, device, cdir, node_tpl_id, tpl_w2v,
        )
        torch.cuda.synchronize(device)
    finally:
        lib.free_states(st_ptr)
    f2_feat_gpu_sec = perf_counter() - t_f0
    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 2), 2)
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved(device) / float(1024 ** 2), 2)

    ref_te_s2 = np.load(mdir / "test_S2_mean.npy")
    f2_max_diff = float(np.max(np.abs(te_s2 - ref_te_s2))) if te_s2.size else 0.0
    assert f2_max_diff < 1e-4, f"Base-C {ds_u} F2 S2 parity fail: {f2_max_diff}"
    del ref_te_s2

    # 4. Online POT + streaming emission
    t_agg0 = perf_counter()
    gamma = bundle["node_gamma"]
    ref_c = json.loads((RES_CH3 / f"{ds_u}_s0/C_s0.json").read_text(encoding="utf-8"))
    x_va = tf.familiarity_edge_score(va_s2, val_full["src"], val_full["dst"], gamma)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va)
    m_full = ch3b._fit_pot_params(cal_full, x_va, ds_ctx["g_val_full"], float(bundle["val_hours"]), node_gamma_use=gamma, lower=None)
    del x_va
    test_out = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_s2,
        ds_ctx=ds_ctx, cal_pot=cal_full, m_pot=m_full,
        collect_null_only=False, thresholds_main=(float(ref_c["thr"]), float(ref_c["tau"])),
        t_test_end_ns=t_test_end,
    )
    pot_stream_sec = perf_counter() - t_agg0

    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    em_u = {_norm_u(un[int(nid)]): int(ts) for nid, ts in test_out["book_c"].items() if _norm_u(un[int(nid)]) in eval_u}
    sha_got = hashlib.sha256("\n".join(sorted(em_u.keys())).encode("utf-8")).hexdigest()
    assert sha_got == ref_c["alerts_sha256"], f"Base-C {ds_u} S0 alerts_sha256 mismatch!"

    # 5. Also measure clean isolated Base-C VAL 2-fold OOF `val_fit_s` (for Table 4a Val column!)
    t_vf0 = perf_counter()
    x_va2 = tf.familiarity_edge_score(va_s2, val_full["src"], val_full["dst"], gamma)
    cal_f2 = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va2)
    _ = ch3b._fit_pot_params(cal_f2, x_va2, ds_ctx["g_val_full"], float(bundle["val_hours"]), node_gamma_use=gamma, lower=None)
    lower_val = float(cal_f2.sigma_tail_)
    del x_va2
    oof_obj = ch3b._OOFTracker(len(bundle["val_uniq"]))
    oof_extra = {
        "co_c": np.zeros(len(bundle["val_uniq"]), dtype=np.float64),
        "si": np.zeros(len(bundle["val_uniq"]), dtype=np.float64),
    }
    for fi in range(2):
        f_fit = ds_ctx["folds2"][fi]
        f_ev = ds_ctx["folds2"][1 - fi]
        x_fit = tf.familiarity_edge_score(va_s2[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = ch3b._fit_pot_params(c_f, x_fit, ds_ctx["g_f2"][fi], f_fit["hours"], node_gamma_use=gamma, lower=lower_val)
        del x_fit
        ch3b._run_stream_c(
            ev_stream=f_ev["split"], raw_edge_scores=va_s2[f_ev["lt"]],
            ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f,
            collect_null_only=True, oof_obj=oof_obj, oof_extra=oof_extra,
        )
    thr_check, tau_check = oof_obj.finish()
    val_fit_s = round(perf_counter() - t_vf0, 4)
    assert abs(thr_check - float(ref_c["thr"])) < 1e-6 and abs(tau_check - float(ref_c["tau"])) < 1e-6, (
        f"Base-C VAL OOF threshold mismatch: ({thr_check},{tau_check}) vs ({ref_c['thr']},{ref_c['tau']})"
    )

    # Read V2 S0 training summaries (F2 + Trans) for exact Table 4(a) Train/Val composition
    f2_tsum = json.loads((mdir / "train_summary.json").read_text(encoding="utf-8"))
    tr_tsum = json.loads((TRANS_DATA_V2 / f"models/{ds_u}/s0/trans_train_summary.json").read_text(encoding="utf-8"))

    first_emit_ns = min(em_u.values()) if em_u else None
    first_stream_lag_sec = round((first_emit_ns - t_test_start) / 1e9, 2) if first_emit_ns is not None else None
    frac_first = ((first_emit_ns - t_test_start) / float(max(1, t_test_end - t_test_start))) if first_emit_ns is not None else 1.0
    frac_first = max(0.0, min(1.0, frac_first))

    tot_infer_sec = cold_start_sec + data_load_sec + f2_feat_gpu_sec + pot_stream_sec
    stream_only_sec = f2_feat_gpu_sec + pot_stream_sec
    res = {
        "method": "Base-C", "dataset": ds_u, "seed": 0,
        "test_raw_events": n_test_raw, "test_agg_edges": n_test_agg,
        "cold_start_sec": round(cold_start_sec, 3),
        "data_load_sec": round(data_load_sec, 3),
        "hist_scan_sec": 0.0,
        "f2_feat_gpu_sec": round(f2_feat_gpu_sec, 3),
        "trans_gpu_sec": 0.0,
        "residual_shrink_sec": 0.0,
        "pot_stream_agg_sec": round(pot_stream_sec, 3),
        "j_act_k8_confirm_sec": 0.0,
        "total_e2e_sec": round(tot_infer_sec, 3),
        "stream_infer_sec": round(stream_only_sec, 3),
        "throughput_raw_ev_per_sec": round(n_test_raw / max(stream_only_sec, 1e-6), 1),
        "throughput_agg_ev_per_sec": round(n_test_agg / max(stream_only_sec, 1e-6), 1),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_res_mb": peak_vram_res_mb,
        "peak_rss_mb": _peak_rss_mb(),
        "first_alert_stream_lag_sec": first_stream_lag_sec,
        "first_alert_wall_est_sec": round(cold_start_sec + data_load_sec + frac_first * stream_only_sec, 2),
        "n_alerts": len(em_u),
        "alerts_sha256": sha_got,
        "f2_max_diff": round(f2_max_diff, 8),
        "f2_train_wall_sec": float(f2_tsum["train_wall_sec"]),
        "f2_val_fit_s": val_fit_s,
        "trans_train_sec": float(tr_tsum["train_sec"]),
        "trans_val_cal_sec": float(tr_tsum["val_cal_sec"]),
        "val_oof_q999_check": round(thr_check, 6),
    }
    _atomic_write_json(EFF_OUT / f"s0_Base-C_{ds_u}.json", res)
    print(
        f"[V2-BENCH Base-C {ds_u:13s}] tot={res['total_e2e_sec']}s (f2={res['f2_feat_gpu_sec']}s pot={res['pot_stream_agg_sec']}s) "
        f"val_fit_s={val_fit_s:.2f}s | f2_tr={res['f2_train_wall_sec']}s tr_tr={res['trans_train_sec']}s tr_va={res['trans_val_cal_sec']}s "
        f"| VRAM={peak_vram_alloc_mb}MB RSS={res['peak_rss_mb']}MB | PARITY PASS",
        flush=True,
    )


def verify_v2_4level_parity(ds: str, parity_dir: Path) -> dict[str, Any]:
    """4-level 0-diff parity check: Deploy dump == Full dump == V2 results_ch3/{ds}_s0."""
    os.chdir(REPO_V2)
    os.environ["CAUSALITE_DATA"] = str(DATA_V2)
    for p in (
        str(REPO_V2 / "experiments/paper2_recon/causalite_p1_final/code"),
        str(REPO_V2),
        str(REPO_V2 / "src"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_23"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22"),
        str(REPO_V2 / "experiments/stage9g"),
        str(REPO_V2 / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import p1_common as pc
    import stage9b_eval_and_adp as ev9
    from ch3_union_adp_v22 import compute_online_queue_adp_exact

    ds_u = ds.upper()
    dep = json.loads((parity_dir / f"dump_deploy_{ds_u}_s0.json").read_text(encoding="utf-8"))
    ful = json.loads((parity_dir / f"dump_full_{ds_u}_s0.json").read_text(encoding="utf-8"))

    cdir = P1_DATA_V2 / "cache" / ds_u
    with np.load(cdir / "node_meta.npz") as nm:
        num_nodes = int(nm["node_types"].size)
    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz") as au:
        un[au["nids"]] = au["uuids"]

    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    gt_u = tr["gt_uuids"]
    manifest = json.loads((pc.STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    tr_ev9 = ev9.load_dataset_truth(ds_u, manifest)

    ch3_dir = RES_CH3 / f"{ds_u}_s0"
    ref_c = json.loads((ch3_dir / "C_s0.json").read_text(encoding="utf-8"))
    ref_sh = json.loads((ch3_dir / "C_res_sh_T_s0.json").read_text(encoding="utf-8"))
    ref_t = json.loads((ch3_dir / "C_trans_s0.json").read_text(encoding="utf-8"))
    ref_jt = json.loads((ch3_dir / "j_traj_s0.json").read_text(encoding="utf-8"))
    ref_11 = json.loads((ch3_dir / "11_k8_alerts_s0.json").read_text(encoding="utf-8"))
    ref_all20 = json.loads((ch3_dir / "all20_summary_s0.json").read_text(encoding="utf-8"))
    ref_m11 = ref_all20["methods"]["11_k8"]

    # Level 1: Deploy vs Full & vs V2 results_ch3 for c, sh, t
    for br in ("c", "sh", "t"):
        assert dep[f"{br}_book"] == ful[f"{br}_book"], f"{ds_u} L1 Deploy vs Full {br}_book mismatch"
        for k in dep[f"{br}_conf"]:
            assert abs(float(dep[f"{br}_conf"][k]) - float(ful[f"{br}_conf"][k])) < 1e-6

    def _to_eval(bk: dict[str, int], ck: dict[str, float]):
        oa, oc = {}, {}
        for nid_s, ts in bk.items():
            u = _norm_u(un[int(nid_s)])
            if u in eval_u:
                oa[u] = int(ts)
                oc[u] = float(ck[nid_s])
        return oa, oc

    max_dc = 0.0
    for br, ref_obj in (("c", ref_c), ("sh", ref_sh), ("t", ref_t)):
        ga, gc_ = _to_eval(dep[f"{br}_book"], dep[f"{br}_conf"])
        ea = {_norm_u(u): int(t) for u, t in ref_obj["alerts"].items() if _norm_u(u) in eval_u}
        ec = {_norm_u(u): float(v) for u, v in ref_obj["alert_conf"].items() if _norm_u(u) in eval_u}
        assert ga == ea, f"{ds_u} L1 {br} alerts mismatch vs V2 results_ch3!"
        dc = max((abs(gc_[u] - ec[u]) for u in ea), default=0.0)
        assert dc < 1e-6, f"{ds_u} L1 {br} conf diff={dc}"
        max_dc = max(max_dc, dc)

    # Level 2: J_act_k8
    assert dep["j_act_k8"] == ful["j_act_k8"], f"{ds_u} L2 Deploy vs Full j_act_k8 mismatch"
    got_j = {_norm_u(un[int(nid_s)]): int(ts) for nid_s, ts in dep["j_act_k8"].items() if _norm_u(un[int(nid_s)]) in eval_u}
    exp_j = {
        _norm_u(u): int(v["j_act_emit_ns"])
        for u, v in ref_jt["k8"]["entities"].items()
        if _norm_u(u) in eval_u and v["j_act_emit_ns"] is not None
    }
    assert got_j == exp_j, f"{ds_u} L2 J_act_k8 mismatch!"

    # Level 3: Final union alerts & sha256
    assert {r["uuid"]: int(r["emit_time_ns"]) for r in dep["queue"]} == {r["uuid"]: int(r["emit_time_ns"]) for r in ful["queue"]}
    got_11_a = {r["uuid"]: int(r["emit_time_ns"]) for r in dep["queue"] if r["uuid"] in eval_u}
    got_11_c = {r["uuid"]: float(r["aq_score"]) for r in dep["queue"] if r["uuid"] in eval_u}
    exp_11_a = {_norm_u(r["uuid"]): int(r["emit_time_ns"]) for r in ref_11 if _norm_u(r["uuid"]) in eval_u}
    exp_11_c = {_norm_u(r["uuid"]): float(r["aq_score"]) for r in ref_11 if _norm_u(r["uuid"]) in eval_u}
    assert got_11_a == exp_11_a, f"{ds_u} L3 11_k8 alerts mismatch!"
    sha_got = hashlib.sha256("\n".join(sorted(got_11_a.keys())).encode("utf-8")).hexdigest()
    assert sha_got == ref_m11["alerts_sha256"], f"{ds_u} L3 sha256 mismatch!"
    max_d11 = max((abs(got_11_c[u] - exp_11_c[u]) for u in exp_11_a), default=0.0)
    assert max_d11 < 1e-6

    # Level 4: Queue order + binary & Q0 ADP metrics
    got_ord = [r["uuid"] for r in dep["queue"] if r["uuid"] in eval_u]
    exp_ord = sorted(exp_11_a.keys(), key=lambda u: (-exp_11_c[u], u))
    assert got_ord == exp_ord, f"{ds_u} L4 queue order mismatch!"
    tp = len(set(got_11_a) & gt_u)
    fp = len(set(got_11_a) - gt_u)
    adp_q0 = compute_online_queue_adp_exact([(u, float(got_11_c[u]), 0) for u in got_11_a], tr_ev9, stratified=False)
    assert tp == int(ref_m11["TP"]) and fp == int(ref_m11["FP"])
    assert abs(adp_q0 - float(ref_m11["adp_online_queue_q0"])) < 1e-9

    rec = {
        "dataset": ds_u, "seed": 0, "status": "PASS",
        "L1_max_conf_diff": max_dc, "L2_n_j_act_k8": len(got_j),
        "L3_n_alerts_eval": len(got_11_a), "L3_alerts_sha256": sha_got,
        "L4_TP": tp, "L4_FP": fp, "L4_ADP_q0": round(adp_q0, 6),
    }
    print(f"[V2 SPEED PARITY 4/4 PASS] {ds_u:13s} | TP={tp} FP={fp} Q0={adp_q0:.6f} sha={sha_got[:12]} max_dconf={max_dc:.2e}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-basec", default="", help="Internal single-dataset Base-C isolated worker")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--pot-threads", type=int, default=4)
    ap.add_argument("--force-idle", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.worker_basec:
        worker_basec_and_valfit(args.worker_basec)
        return

    t0 = perf_counter()
    EFF_OUT.mkdir(parents=True, exist_ok=True)
    check_idle(args.gpu, force=args.force_idle)

    # 1. Exact V2 Params Audit
    audit_params_v2()

    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sub_env["CAUSALITE_DATA"] = str(DATA_V2)

    # 2. Precompile all 4 speed_v1_v2 C/C++ shared libraries beforehand (not in timed section!)
    snippet = (
        f"import sys; sys.path.insert(0, {str(SPEED_CODE)!r}); "
        "import p1_backend_fast, p1_struct_hist_fast, p1_trans_fast; "
        "p1_backend_fast.get_backend_fast_lib(); "
        "p1_struct_hist_fast.get_win_pair_fast_lib(); "
        "p1_struct_hist_fast.get_she_fast_lib(); "
        "p1_trans_fast.get_trans_fast_lib(); "
        "print('[PRECOMPILE-V2] All 4 speed_v1_v2 C/C++ libs ready.', flush=True)"
    )
    subprocess.run([GPY, "-c", snippet], env=sub_env, check=True)

    snap_root = EFF_OUT / "snapshots"
    run_out = EFF_OUT / "official_runs"
    parity_out = EFF_OUT / "parity_runs"
    run_out.mkdir(parents=True, exist_ok=True)
    parity_out.mkdir(parents=True, exist_ok=True)

    parity_rows = []
    for ds in DATASETS:
        done_ds = (
            (not args.force)
            and (EFF_OUT / f"s0_Base-C_{ds}.json").exists()
            and (run_out / f"deploy_{ds}_s0.json").exists()
            and (run_out / f"full_{ds}_s0.json").exists()
            and (parity_out / f"dump_deploy_{ds}_s0.json").exists()
            and (parity_out / f"dump_full_{ds}_s0.json").exists()
        )
        if not done_ds:
            print(f"\n==================== [V2 ISOLATED EFF {ds} S0 on GPU {args.gpu}] ====================", flush=True)
            # 2a. Clean isolated Base-C + val_fit_s
            subprocess.run(
                [GPY, "-u", str(Path(__file__).resolve()), "--worker-basec", ds],
                env=sub_env,
                check=True,
            )
            # 2b. speed_v1_v2 Post-VAL snapshot (Offline Prep)
            subprocess.run(
                [
                    GPY, "-u", str(SPEED_CODE / "build_deploy_snapshot.py"),
                    "--dataset", ds, "--seed", "0",
                    "--repo-root", str(REPO_V2),
                    "--p1-data-root", str(P1_DATA_V2),
                    "--snap-root", str(snap_root),
                    "--py-exe", PY,
                    "--force",
                ],
                env=sub_env,
                check=True,
            )
            # 2c. Clean isolated Deploy run (ZERO --save-dump, ZERO GT!)
            subprocess.run(
                [
                    GPY, "-u", str(SPEED_CODE / "run_deploy_infer.py"),
                    "--dataset", ds, "--seed", "0",
                    "--repo-root", str(REPO_V2),
                    "--p1-data-root", str(P1_DATA_V2),
                    "--snap-root", str(snap_root),
                    "--out-dir", str(run_out),
                    "--py-exe", PY,
                    "--pot-threads", str(args.pot_threads),
                ],
                env=sub_env,
                check=True,
            )
            # 2d. Clean isolated Full run (ZERO --save-dump, ZERO GT!)
            subprocess.run(
                [
                    GPY, "-u", str(SPEED_CODE / "run_fast_infer.py"),
                    "--dataset", ds, "--seed", "0",
                    "--repo-root", str(REPO_V2),
                    "--p1-data-root", str(P1_DATA_V2),
                    "--out-dir", str(run_out),
                    "--py-exe", PY,
                    "--pot-threads", str(args.pot_threads),
                ],
                env=sub_env,
                check=True,
            )
            # 2e. Untimed parity dumps + 4-level exact verification
            subprocess.run(
                [
                    GPY, "-u", str(SPEED_CODE / "run_deploy_infer.py"),
                    "--dataset", ds, "--seed", "0",
                    "--repo-root", str(REPO_V2),
                    "--p1-data-root", str(P1_DATA_V2),
                    "--snap-root", str(snap_root),
                    "--out-dir", str(parity_out),
                    "--py-exe", PY,
                    "--pot-threads", str(args.pot_threads),
                    "--save-dump",
                ],
                env=sub_env,
                check=True,
            )
            subprocess.run(
                [
                    GPY, "-u", str(SPEED_CODE / "run_fast_infer.py"),
                    "--dataset", ds, "--seed", "0",
                    "--repo-root", str(REPO_V2),
                    "--p1-data-root", str(P1_DATA_V2),
                    "--out-dir", str(parity_out),
                    "--py-exe", PY,
                    "--pot-threads", str(args.pot_threads),
                    "--save-dump",
                ],
                env=sub_env,
                check=True,
            )
        parity_rows.append(verify_v2_4level_parity(ds, parity_out))

    _atomic_write_json(EFF_OUT / "speed_parity_v2_cs.json", parity_rows)
    print(f"\n[V2 EFFICIENCY + 4-LEVEL PARITY ALL DONE in {perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
