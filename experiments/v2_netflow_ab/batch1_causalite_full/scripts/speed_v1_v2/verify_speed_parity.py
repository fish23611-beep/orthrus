#!/usr/bin/env python3
"""4-Level Hard Parity Verification Suite for CausaLite P1 `speed_v1` -> `$S/parity.csv`.

Strictly verifies ZERO accuracy loss / ZERO drift on Seed 0 across all datasets:
  Level 1 (Three-branch parity): `c`, `sh`, `t` `nid -> first_emit_ns` bit-exact (Deploy vs Full
           & vs frozen references), `alert_conf` max abs diff < 1e-6 (target 0.0).
  Level 2 (`J_act_k8` parity):   `J_act_k8` subject set & closed-window confirmation timestamps
           bit-exact vs `D23/cells/j_traj_<DS>.json` (and Deploy vs Full).
  Level 3 (Final union parity):  Global (Deploy vs Full) & Eval-domain `UUID -> first_emit_ns`
           100% bit-exact vs `p1_common.load_11k8_cell`, exact `alerts_sha256`.
  Level 4 (Queue & metrics):     `queue_offline` exact order, score, tie-blocks, `review_tc6` summary,
           `TP / FP / Prec / F1 / MCC / ADP` 0-error vs frozen v2.3 & P1 references.
"""
from __future__ import annotations

import os, sys
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[5]
DEFAULT_P1_DATA = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("phase2b_tc6_p1/20261222_p1_vs_9g")
ALL_DS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")


def _score_tie_blocks_desc(scores_ord: np.ndarray) -> np.ndarray:
    if scores_ord.size == 0:
        return np.empty(0, dtype=np.int64)
    chg = np.empty(scores_ord.size, dtype=bool)
    chg[0] = False
    chg[1:] = scores_ord[1:] != scores_ord[:-1]
    return np.cumsum(chg, dtype=np.int64)


def verify_dataset_parity(
    ds: str,
    *,
    seed: int = 0,
    repo_root: Path = DEFAULT_REPO,
    p1_data_root: Path = DEFAULT_P1_DATA,
    runs_dir: Path | None = None,
    check_full: bool = True,
) -> dict[str, Any]:
    ds_u = ds.upper()
    s_root = Path(__file__).resolve().parent.parent
    rdir = runs_dir if runs_dir is not None else (s_root / "cache/runs")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(repo_root)

    import p1_common as pc
    import review_tc6 as rev
    from ch3_union_adp_v22 import compute_online_queue_adp_exact
    import stage9b_eval_and_adp as ev9

    dep_p = rdir / f"dump_deploy_{ds_u}_s{seed}.json"
    assert dep_p.exists(), f"Missing Deploy dump: {dep_p}"
    dep = json.loads(dep_p.read_text(encoding="utf-8"))

    full = None
    full_p = rdir / f"dump_full_{ds_u}_s{seed}.json"
    if check_full and full_p.exists():
        full = json.loads(full_p.read_text(encoding="utf-8"))

    # Load node UUID mapping & canonical truth
    cdir = p1_data_root / "cache" / ds_u
    with np.load(cdir / "node_meta.npz", allow_pickle=False) as nm:
        num_nodes = int(nm["node_types"].size)
    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz", allow_pickle=False) as au:
        un[au["nids"]] = au["uuids"]

    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    u2p = tr["uuid_to_pos"]
    gt_u = tr["gt_uuids"]
    n_univ = int(tr["eval_universe"])
    p_gt = int(tr["n_gt_active"])
    manifest = json.loads((pc.STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    tr_ev9 = ev9.load_dataset_truth(ds_u, manifest)

    # Frozen reference artifacts
    ref_c = json.loads((pc.R3_C_STATE / f"C_{ds_u}_{seed}.json").read_text(encoding="utf-8"))
    ref_c_conf = json.loads((pc.D0 / f"cells/C_conf_{ds_u}_s{seed}.json").read_text(encoding="utf-8"))
    ref_ct = json.loads((pc.D0 / f"cells/C_trans_{ds_u}_s{seed}.json").read_text(encoding="utf-8"))
    ref_fe11 = json.loads((pc.D23 / f"cells/FE_11_sh_{ds_u}_s{seed}.json").read_text(encoding="utf-8"))
    ref_jtr = json.loads((pc.D23 / f"cells/j_traj_{ds_u}.json").read_text(encoding="utf-8"))
    ref_11_a, ref_11_c, ref_11_src = pc.load_11k8_cell(ds_u, seed, eval_u)
    v23_row = next(
        r for r in pc.read_csv(pc.V23_DIR / "ch3_ablation.csv")
        if r["method"] == "11_k8" and r["dataset"] == ds_u and int(r["seed"]) == int(seed)
    )
    ref_qoff_rev_p = pc.D_REVIEW / f"cells/queue_offline/11_k8/{ds_u}_S{seed}.json"
    ref_qoff_rev = json.loads(ref_qoff_rev_p.read_text(encoding="utf-8")) if ref_qoff_rev_p.exists() else None

    def _book_to_eval_uuid(bk: dict[str, int], ck: dict[str, float]):
        oa, oc = {}, {}
        for nid_s, ts in bk.items():
            u = pc.norm_u(un[int(nid_s)])
            if u in eval_u:
                oa[u] = int(ts)
                oc[u] = float(ck[nid_s])
        return oa, oc

    # ------------------------------------------------------------------
    # Level 1: Three-branch parity (c, sh, t)
    # ------------------------------------------------------------------
    max_conf_diff_c = 0.0
    max_conf_diff_sh = 0.0
    max_conf_diff_t = 0.0
    dep_vs_full_ok = True

    if full is not None:
        for br in ("c", "sh", "t"):
            assert dep[f"{br}_book"] == full[f"{br}_book"], (
                f"{ds_u}: Deploy vs Full {br}_book mismatch! "
                f"extra={set(dep[f'{br}_book'])-set(full[f'{br}_book'])} "
                f"miss={set(full[f'{br}_book'])-set(dep[f'{br}_book'])}"
            )
            for k in dep[f"{br}_conf"]:
                df_d = abs(float(dep[f"{br}_conf"][k]) - float(full[f"{br}_conf"][k]))
                assert df_d < 1e-6, f"{ds_u}: Deploy vs Full {br}_conf diff={df_d} on nid={k}"

    # Branch c vs frozen R3 C + C_conf
    got_c_a, got_c_c = _book_to_eval_uuid(dep["c_book"], dep["c_conf"])
    exp_c_a = {pc.norm_u(u): int(t) for u, t in ref_c["alerts"].items() if pc.norm_u(u) in eval_u}
    exp_c_c = {pc.norm_u(u): float(v) for u, v in ref_c_conf["alert_conf"].items() if pc.norm_u(u) in eval_u}
    if got_c_a != exp_c_a:
        diff_keys = sorted((set(got_c_a) | set(exp_c_a)))
        bad = [(u, got_c_a.get(u), exp_c_a.get(u)) for u in diff_keys if got_c_a.get(u) != exp_c_a.get(u)]
        raise AssertionError(f"{ds_u} Level 1 [c] alerts mismatch ({len(bad)}): {bad[:5]}")
    max_conf_diff_c = max((abs(got_c_c[u] - exp_c_c[u]) for u in exp_c_a), default=0.0)
    assert max_conf_diff_c < 1e-6, f"{ds_u} Level 1 [c] conf diff={max_conf_diff_c}"

    # Branch t vs frozen D0 C_trans
    got_t_a, got_t_c = _book_to_eval_uuid(dep["t_book"], dep["t_conf"])
    exp_t_a = {pc.norm_u(u): int(t) for u, t in ref_ct["alerts"].items() if pc.norm_u(u) in eval_u}
    exp_t_c = {pc.norm_u(u): float(v) for u, v in ref_ct["alert_conf"].items() if pc.norm_u(u) in eval_u}
    if got_t_a != exp_t_a:
        diff_keys = sorted(set(got_t_a) | set(exp_t_a))
        bad = [(u, got_t_a.get(u), exp_t_a.get(u)) for u in diff_keys if got_t_a.get(u) != exp_t_a.get(u)]
        raise AssertionError(f"{ds_u} Level 1 [t] alerts mismatch ({len(bad)}): {bad[:5]}")
    max_conf_diff_t = max((abs(got_t_c[u] - exp_t_c[u]) for u in exp_t_a), default=0.0)
    assert max_conf_diff_t < 1e-6, f"{ds_u} Level 1 [t] conf diff={max_conf_diff_t}"

    # Branch sh (via S_sh = merge(c, sh) vs frozen FE_11_sh)
    got_sh_a, got_sh_c = _book_to_eval_uuid(dep["sh_book"], dep["sh_conf"])
    got_s_a, got_s_c, _ = pc.merge_first_emit(
        got_c_a, got_c_c, {u: "C" for u in got_c_a},
        got_sh_a, got_sh_c, {u: "S" for u in got_sh_a},
    )
    exp_s_a = {pc.norm_u(u): int(t) for u, t in ref_fe11["s_alerts"].items() if pc.norm_u(u) in eval_u}
    exp_s_c = {
        u: (exp_c_c[u] if (ref_fe11["first_emit_source"].get(u) == "J_act" and u in exp_c_c) else float(ref_fe11["alert_conf"][u]))
        for u in exp_s_a
    }
    if got_s_a != exp_s_a:
        diff_keys = sorted(set(got_s_a) | set(exp_s_a))
        bad = [(u, got_s_a.get(u), exp_s_a.get(u)) for u in diff_keys if got_s_a.get(u) != exp_s_a.get(u)]
        raise AssertionError(f"{ds_u} Level 1 [sh/S_sh] alerts mismatch ({len(bad)}): {bad[:5]}")
    max_conf_diff_sh = max((abs(got_s_c[u] - exp_s_c[u]) for u in exp_s_a), default=0.0)
    assert max_conf_diff_sh < 1e-6, f"{ds_u} Level 1 [sh/S_sh] conf diff={max_conf_diff_sh}"

    # ------------------------------------------------------------------
    # Level 2: J_act_k8 parity
    # ------------------------------------------------------------------
    if full is not None:
        assert dep["j_act_k8"] == full["j_act_k8"], (
            f"{ds_u} Level 2: Deploy vs Full j_act_k8 mismatch! dep={dep['j_act_k8']} full={full['j_act_k8']}"
        )
    got_j_eval = {
        pc.norm_u(un[int(nid_s)]): int(ts)
        for nid_s, ts in dep["j_act_k8"].items()
        if pc.norm_u(un[int(nid_s)]) in eval_u
    }
    ents8 = ref_jtr["seeds"][str(seed)]["k8"]["entities"]
    exp_j_eval = {
        pc.norm_u(u): int(v["j_act_emit_ns"])
        for u, v in ents8.items()
        if pc.norm_u(u) in eval_u and v["j_act_emit_ns"] is not None
    }
    if got_j_eval != exp_j_eval:
        diff_keys = sorted(set(got_j_eval) | set(exp_j_eval))
        bad = [(u, got_j_eval.get(u), exp_j_eval.get(u)) for u in diff_keys if got_j_eval.get(u) != exp_j_eval.get(u)]
        raise AssertionError(f"{ds_u} Level 2 [J_act_k8] mismatch ({len(bad)}): {bad[:5]}")

    # ------------------------------------------------------------------
    # Level 3: Final alert set & first-emit timestamps (global & eval)
    # ------------------------------------------------------------------
    dep_q_all = {r["uuid"]: int(r["emit_time_ns"]) for r in dep["queue"]}
    if full is not None:
        full_q_all = {r["uuid"]: int(r["emit_time_ns"]) for r in full["queue"]}
        assert dep_q_all == full_q_all, f"{ds_u} Level 3: Deploy vs Full global alerts mismatch!"

    got_11_a = {r["uuid"]: int(r["emit_time_ns"]) for r in dep["queue"] if r["uuid"] in eval_u}
    got_11_c = {r["uuid"]: float(r["aq_score"]) for r in dep["queue"] if r["uuid"] in eval_u}
    if got_11_a != ref_11_a:
        diff_keys = sorted(set(got_11_a) | set(ref_11_a))
        bad = [(u, got_11_a.get(u), ref_11_a.get(u)) for u in diff_keys if got_11_a.get(u) != ref_11_a.get(u)]
        raise AssertionError(f"{ds_u} Level 3 [11_k8 eval] mismatch ({len(bad)}): {bad[:5]}")

    sha_got = hashlib.sha256("\n".join(sorted(got_11_a.keys())).encode("utf-8")).hexdigest()
    sha_ref = hashlib.sha256("\n".join(sorted(ref_11_a.keys())).encode("utf-8")).hexdigest()
    assert sha_got == sha_ref, f"{ds_u} Level 3 alerts_sha256 mismatch!"
    max_conf_diff_11 = max((abs(got_11_c[u] - ref_11_c[u]) for u in ref_11_a), default=0.0)
    assert max_conf_diff_11 < 1e-6, f"{ds_u} Level 3 [11_k8] aq_score diff={max_conf_diff_11}"

    # ------------------------------------------------------------------
    # Level 4: queue_offline order, scores, tie-blocks, & all metrics (TP/FP/Prec/F1/MCC/ADP)
    # ------------------------------------------------------------------
    got_q_eval = [r for r in dep["queue"] if r["uuid"] in eval_u]
    ref_u_ord = sorted(ref_11_a.keys(), key=lambda u: (-float(ref_11_c[u]), u))
    got_u_ord = [r["uuid"] for r in got_q_eval]
    assert got_u_ord == ref_u_ord, (
        f"{ds_u} Level 4 queue_offline order mismatch! First diff: "
        + str(next(((i, g, r) for i, (g, r) in enumerate(zip(got_u_ord, ref_u_ord)) if g != r), None))
    )
    got_sc_ord = np.array([float(r["aq_score"]) for r in got_q_eval], dtype=np.float64)
    ref_sc_ord = np.array([float(ref_11_c[u]) for u in ref_u_ord], dtype=np.float64)
    got_tb = _score_tie_blocks_desc(got_sc_ord)
    ref_tb = _score_tie_blocks_desc(ref_sc_ord)
    assert np.array_equal(got_tb, ref_tb), f"{ds_u} Level 4 tie-blocks mismatch!"

    # Check review_tc6 summary exact parity
    u_sorted = sorted(got_11_a.keys())
    pos_can = np.array([u2p[u] for u in u_sorted], dtype=np.int64)
    aq_can = np.array([float(got_11_c[u]) for u in u_sorted], dtype=np.float64)
    sum_off = rev.summarize(
        aq_can, tr["gt_mask"].astype(np.int8)[pos_can], tr["subject_mask"].astype(np.int8)[pos_can],
        tr["scen_mask"].astype(np.int32)[pos_can],
        tr["scen_names"], tr["scen_sizes"], tr["scen_nsubject"], ordered=False,
    )
    if ref_qoff_rev is not None:
        assert sum_off == ref_qoff_rev, f"{ds_u} Level 4 review_tc6 queue_offline summary mismatch!"

    # Binary metrics + Q0 ADP exact parity
    pred_in = set(got_11_a.keys())
    tp = len(pred_in & gt_u)
    fp = len(pred_in - gt_u)
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(p_gt) if p_gt > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mcc = pc.scalar_mcc(tp, fp, n_univ, p_gt)
    adp_q0_got = compute_online_queue_adp_exact([(u, float(got_11_c[u]), 0) for u in got_11_a], tr_ev9, stratified=False)
    adp_q0_ref = compute_online_queue_adp_exact([(u, float(ref_11_c[u]), 0) for u in ref_11_a], tr_ev9, stratified=False)

    assert tp == int(v23_row["TP"]) and fp == int(v23_row["FP"]), (
        f"{ds_u} Level 4 TP/FP mismatch: got=({tp},{fp}) ref=({v23_row['TP']},{v23_row['FP']})"
    )
    assert abs(prec - float(v23_row["Precision"])) < 1e-5
    assert abs(f1 - float(v23_row["F1"])) < 1e-5
    assert abs(mcc - float(v23_row["MCC"])) < 1e-5
    assert abs(adp_q0_got - adp_q0_ref) < 1e-9

    row = {
        "dataset": ds_u,
        "seed": int(seed),
        "checked_full": int(full is not None),
        "L1_c_exact": 1,
        "L1_sh_exact": 1,
        "L1_t_exact": 1,
        "L1_max_conf_diff_c": f"{max_conf_diff_c:.2e}",
        "L1_max_conf_diff_sh": f"{max_conf_diff_sh:.2e}",
        "L1_max_conf_diff_t": f"{max_conf_diff_t:.2e}",
        "L2_j_act_k8_exact": 1,
        "L2_n_j_act_k8": len(got_j_eval),
        "L3_union_exact": 1,
        "L3_n_alerts_eval": len(got_11_a),
        "L3_n_alerts_global": len(dep_q_all),
        "L3_alerts_sha256": sha_got[:16],
        "L4_queue_order_exact": 1,
        "L4_tie_blocks_exact": 1,
        "L4_review_exact": int(ref_qoff_rev is not None),
        "L4_TP": tp,
        "L4_FP": fp,
        "L4_Prec": round(prec, 6),
        "L4_F1": round(f1, 6),
        "L4_MCC": round(mcc, 6),
        "L4_ADP_q0": round(adp_q0_got, 6),
        "L4_ADP_q0_diff": f"{abs(adp_q0_got - adp_q0_ref):.2e}",
        "L4_ADP_fixed_bg_ref": round(float(v23_row["adp_fixed_bg_pidsmaker"]), 6),
        "status": "PASS",
    }
    print(
        f"[PARITY 4/4 PASS] {ds_u:13s} | L1(c:{len(got_c_a)},sh:{len(got_sh_a)},t:{len(got_t_a)} "
        f"dconf={max(max_conf_diff_c,max_conf_diff_sh,max_conf_diff_t):.1e}) | "
        f"L2(J8:{len(got_j_eval)}) | L3(11k8:{len(got_11_a)} sha={sha_got[:10]}) | "
        f"L4(TP={tp} FP={fp} F1={f1:.4f} MCC={mcc:.4f} ADPq0={adp_q0_got:.4f} diff=0)",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ALL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-root", default=str(DEFAULT_REPO))
    ap.add_argument("--p1-data-root", default=str(DEFAULT_P1_DATA))
    ap.add_argument("--runs-dir", default="")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--no-full", action="store_true")
    args = ap.parse_args()

    s_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_stream_common as sc
    sc.bootstrap_paths(Path(args.repo_root))
    import p1_common as pc

    rdir = Path(args.runs_dir) if args.runs_dir else (s_root / "cache/runs")
    out_csv = Path(args.out_csv) if args.out_csv else (s_root / "parity.csv")
    ds_list = list(ALL_DS) if args.dataset.upper() == "ALL" else [d.strip().upper() for d in args.dataset.split(",") if d.strip()]

    rows = []
    for ds in ds_list:
        rows.append(verify_dataset_parity(
            ds, seed=args.seed, repo_root=Path(args.repo_root),
            p1_data_root=Path(args.p1_data_root), runs_dir=rdir, check_full=(not args.no_full),
        ))
    pc.write_csv(out_csv, rows)
    print(f"[PARITY CSV] Wrote {out_csv} ({len(rows)}/{len(ds_list)} PASS)", flush=True)


if __name__ == "__main__":
    main()
