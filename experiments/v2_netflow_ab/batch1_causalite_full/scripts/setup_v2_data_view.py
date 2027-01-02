#!/usr/bin/env python3
"""Set up strictly isolated CAUSALITE_DATA view inside batch1_causalite_full/data_v2/.

Reuses read-only dataset-level caches and verified Seed 0 models from ../causalite_data_v2
via symlinks, while directing ALL new writes (Seeds 1-4 models, ablations, caches, temp)
strictly inside batch1_causalite_full/. Zero writes outside batch1_causalite_full/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
OLD_DATA = AB_ROOT / "causalite_data_v2"
OLD_RES0 = AB_ROOT / "results_v2"
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
DATA_V2 = BATCH_ROOT / "data_v2"


def _symlink_ro(dst: Path, src: Path) -> None:
    assert src.exists(), f"Missing read-only source: {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        raise RuntimeError(f"Refusing to overwrite non-symlink: {dst}")
    os.symlink(src, dst)


def main() -> None:
    for d in (
        BATCH_ROOT / "scripts",
        BATCH_ROOT / "logs",
        BATCH_ROOT / "results_ch3",
        BATCH_ROOT / "results_core_ablations",
        BATCH_ROOT / "results_efficiency",
        BATCH_ROOT / "tables",
        BATCH_ROOT / "reports",
        DATA_V2 / "tmp",
        DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/models/CLEARSCOPE_E3",
        DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/models/CLEARSCOPE_E5",
        DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/tmp",
        DATA_V2 / "phase2b_tc6_p1/20261223_p1_round3_C/state",
        DATA_V2 / "phase2b_tc6_p1/20261223_p1_round3_C/tmp",
        DATA_V2 / "thesis_clear_trans_run/models/CLEARSCOPE_E3",
        DATA_V2 / "thesis_clear_trans_run/models/CLEARSCOPE_E5",
        DATA_V2 / "thesis_clear_trans_run/tmp",
        DATA_V2 / "thesis_trans_21/agg_heads/CLEARSCOPE_E3",
        DATA_V2 / "thesis_trans_21/agg_heads/CLEARSCOPE_E5",
        DATA_V2 / "thesis_trans_21/fwd_cache/CLEARSCOPE_E3",
        DATA_V2 / "thesis_trans_21/fwd_cache/CLEARSCOPE_E5",
        DATA_V2 / "thesis_trans_21/tmp",
        DATA_V2 / "thesis_trans_23/cells",
        DATA_V2 / "thesis_inv_v2/tmp",
        DATA_V2 / "causalite_p1_final/bench",
        DATA_V2 / "causalite_p1_final/tmp",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Read-only links to stage7/stage9 manifests & scripts
    _symlink_ro(DATA_V2 / "phase2b_tc6_stage7", OLD_DATA / "phase2b_tc6_stage7")
    _symlink_ro(DATA_V2 / "phase2b_tc6_stage9", OLD_DATA / "phase2b_tc6_stage9")

    # Read-only links to dataset-level caches & compiled C kernels
    _symlink_ro(
        DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/cache",
        OLD_DATA / "phase2b_tc6_p1/20261222_p1_vs_9g/cache",
    )
    _symlink_ro(
        DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/kernels",
        OLD_DATA / "phase2b_tc6_p1/20261222_p1_vs_9g/kernels",
    )
    _symlink_ro(
        DATA_V2 / "phase2b_tc6_p1/20261223_p1_round3_C/kernels",
        OLD_DATA / "phase2b_tc6_p1/20261223_p1_round3_C/kernels",
    )
    _symlink_ro(
        DATA_V2 / "thesis_clear_trans_run/cache",
        OLD_DATA / "thesis_clear_trans_run/cache",
    )
    _symlink_ro(
        DATA_V2 / "thesis_clear_trans_run/hist_cache",
        OLD_DATA / "thesis_clear_trans_run/hist_cache",
    )
    _symlink_ro(
        DATA_V2 / "thesis_inv_v2/cache",
        OLD_DATA / "thesis_inv_v2/cache",
    )

    # Read-only links to verified V2 Seed 0 models & per-head outputs
    for ds in ("CLEARSCOPE_E3", "CLEARSCOPE_E5"):
        _symlink_ro(
            DATA_V2 / f"phase2b_tc6_p1/20261222_p1_vs_9g/models/{ds}/s0",
            OLD_DATA / f"phase2b_tc6_p1/20261222_p1_vs_9g/models/{ds}/s0",
        )
        _symlink_ro(
            DATA_V2 / f"thesis_clear_trans_run/models/{ds}/s0",
            OLD_DATA / f"thesis_clear_trans_run/models/{ds}/s0",
        )
        _symlink_ro(
            DATA_V2 / f"thesis_trans_21/agg_heads/{ds}/s0",
            OLD_DATA / f"thesis_trans_21/agg_heads/{ds}/s0",
        )
        # Inside fwd_cache/<DS>, symlink dataset-level splits & s0 (so s1..s4 write locally inside batch1!)
        old_fc = OLD_DATA / f"thesis_trans_21/fwd_cache/{ds}"
        new_fc = DATA_V2 / f"thesis_trans_21/fwd_cache/{ds}"
        for item in ("manifest.json", "node_struct_meta.npz", "train", "val", "test", "s0"):
            if (old_fc / item).exists():
                _symlink_ro(new_fc / item, old_fc / item)

    # Quick sanity verification on Seed 0 references
    check = {}
    for ds in ("CLEARSCOPE_E3", "CLEARSCOPE_E5"):
        s0_sum = json.loads((OLD_RES0 / f"{ds}_s0/summary_11k8_s0.json").read_text(encoding="utf-8"))
        m11 = s0_sum["methods"]["11_k8"]
        mc = s0_sum["methods"]["C"]
        check[ds] = {
            "11_k8": {"TP": m11["TP"], "FP": m11["FP"], "MCC": m11["MCC"], "sha": m11["alerts_sha256"][:16]},
            "C": {"TP": mc["TP"], "FP": mc["FP"], "MCC": mc["MCC"], "sha": mc["alerts_sha256"][:16]},
            "f2_s0_ok": (DATA_V2 / f"phase2b_tc6_p1/20261222_p1_vs_9g/models/{ds}/s0/best_checkpoint.pt").exists(),
            "trans_s0_ok": (DATA_V2 / f"thesis_clear_trans_run/models/{ds}/s0/best_trans_ckpt.pt").exists(),
            "agg_heads_s0_ok": (DATA_V2 / f"thesis_trans_21/agg_heads/{ds}/s0/test_ctx_agg.npy").exists(),
        }
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
