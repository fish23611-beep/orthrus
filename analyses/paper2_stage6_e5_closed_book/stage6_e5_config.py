#!/usr/bin/env python3
"""Stage 6 Frozen Configuration, Thin Wrapper Injection, Resource Budget & Integrity Guards.

Strictly ZERO modification to any frozen `src/paper2/*.py` file or historical artifacts.
Injects `clearscope_e5` and `cadets_e5` into `paper2.schema.DATASET_SPECS` in memory ONLY,
with `closed_book_locked=True` so frozen `cache_builder.py` NEVER touches any E5 GT CSV.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import Any

REPO_ROOT = (Path(__file__).resolve().parents[2] / ".")
STAGE6_DIR = REPO_ROOT / "analyses" / "paper2_stage6_e5_closed_book"
STAGE5_DIR = REPO_ROOT / "analyses" / "paper2_stage5_stability_and_pidsmaker"
STAGE3_DIR = REPO_ROOT / "analyses" / "paper2_stage3_v2_ablation"
STAGE2_DIR = REPO_ROOT / "analyses" / "paper2_stage2_closed_book"

MODELS_DIR = STAGE6_DIR / "models"
BLIND_BACKEND_DIR = STAGE6_DIR / "blind_backend"
SPEC_PATH = STAGE6_DIR / "FROZEN_STAGE6_E5_SPEC.json"
PHASE1_FREEZE_MANIFEST_PATH = STAGE6_DIR / "PHASE1_BLIND_FREEZE_SHA256_MANIFEST.json"
ENGINEERING_LOG_PATH = STAGE6_DIR / "phase1_engineering_log.json"

PYTHON_TORCH_BIN = sys.executable
PYTHON_DUCKDB_BIN = os.environ.get("P1_DUCKDB_PYTHON", sys.executable)

PIDSMAKER_DATASETS_DIR = (Path(__file__).resolve().parents[2] / "experiments/stage9g/pidsmaker/datasets")
PIDSMAKER_LB_CSV = (Path(__file__).resolve().parents[2] / "experiments/stage9g/pidsmaker/archives/PIDSMaker/PIDSMaker-main/docs/docs/assets/leaderboard/v1/leaderboard.csv")
PIDSMAKER_ROOT = (Path(__file__).resolve().parents[2] / "experiments/stage9g/pidsmaker/archives/PIDSMaker/PIDSMaker-main")
ORTHRUS_GT_DIR = (Path(__file__).resolve().parents[2] / "./Ground_Truth/darpa/darpa")
PAPER2_CACHE_ROOT = (Path(__file__).resolve().parents[2] / "experiments/p1/artifacts/paper2_cache")
DUCKDB_TEMP_DIR = (Path(__file__).resolve().parents[2] / "experiments/p1/tmp/duckdb_tmp")

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from paper2.schema import (  # noqa: E402
    BASE_REL_NAMES,
    DATASET_SPECS,
    STAGE_NAMES,
    DatasetSpec,
    day_bounds_ns,
)

# Locked execution order: clearscope_e5 first (pipeline validation), then billion-scale cadets_e5
E5_DATASETS: tuple[str, ...] = ("clearscope_e5", "cadets_e5")
FRONTENDS: tuple[str, ...] = ("streaming_mlp", "static_mlp")
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

# Frozen SHA-256 of ALL 8 src/paper2/*.py files (verified unchanged since Stage 3/5)
FROZEN_SRC_PAPER2_SHA256: dict[str, str] = {
    "src/paper2/__init__.py": "9ff7052362ab297f2d7c114f7b6b4eff052f9d521f39a1b982c8c8075b78142e",
    "src/paper2/backend.py": "a3137cc9282c530ebdf3fd3719127791719faed31e0dbe9f9e8b7c4da265b55a",
    "src/paper2/backend_v2.py": "a2474c73b54843547a381b069fef577e0f9b4e3df11aab502c0ea17ebd2b7caf",
    "src/paper2/cache_builder.py": "7b838cd37d3d25f793f5000061528620961e8d10ebccab82e4c8b2b05999474e",
    "src/paper2/schema.py": "7c41f8e3e7c0f912975d22697e7410c27b4ba3a6ceecd91f3cb5f3a78491c05c",
    "src/paper2/spider_builder.py": "8e7d74e689132f31714ee6dc442831c57043028026c563e3111f3fee00747c73",
    "src/paper2/streaming_model.py": "a8d0ba9ab4ea6e0ce6d4372a7ceb3393640e43320891cd69ac144a9c1ad34e0c",
    "src/paper2/w2v_builder.py": "41bcdce8c28d240d908a47132ef0f2cb7b4141d62e61251c84f1d5fb17bc467e",
}

ADP_BRIDGE_REL = "analyses/paper2_stage5_stability_and_pidsmaker/pidsmaker_adp_bridge.py"

STAGE6_SCRIPT_FILES: tuple[str, ...] = (
    "analyses/paper2_stage6_e5_closed_book/stage6_e5_config.py",
    "analyses/paper2_stage6_e5_closed_book/stage6_phase1_build_and_train.py",
    "analyses/paper2_stage6_e5_closed_book/stage6_phase1_backend_blind.py",
    "analyses/paper2_stage6_e5_closed_book/stage6_phase2_unseal_eval.py",
    "analyses/paper2_stage6_e5_closed_book/stage6_phase3_chain_and_forensics.py",
)

# Strictly locked E5 dataset specifications (injected in-memory ONLY, never editing src/paper2/schema.py)
E5_DATASET_SPECS: dict[str, DatasetSpec] = {
    "clearscope_e5": DatasetSpec(
        name="clearscope_e5",
        parquet_dir_name="clearscope_e5",
        os_family="android",
        timezone="US/Eastern",
        train_dates=("2019-05-08", "2019-05-09", "2019-05-10", "2019-05-11", "2019-05-12"),
        val_dates=("2019-05-13",),
        test_dates=("2019-05-14", "2019-05-15", "2019-05-17"),
        valid_min_date="2019-05-07",
        valid_max_date_excl="2019-05-21",
        gt_subdir="E5-CLEARSCOPE",
        gt_files=(
            "node_clearscope_e5_appstarter_0515.csv",
            "node_clearscope_e5_lockwatch_0517.csv",
            "node_clearscope_e5_tester_0517.csv",
        ),
        closed_book_locked=True,
    ),
    "cadets_e5": DatasetSpec(
        name="cadets_e5",
        parquet_dir_name="cadets_e5",
        os_family="freebsd",
        timezone="US/Eastern",
        train_dates=("2019-05-08", "2019-05-09", "2019-05-11"),
        val_dates=("2019-05-12",),
        test_dates=("2019-05-16", "2019-05-17"),
        valid_min_date="2019-05-07",
        valid_max_date_excl="2019-05-19",
        gt_subdir="E5-CADETS",
        gt_files=(
            "node_Nginx_Drakon_APT.csv",
            "node_Nginx_Drakon_APT_17.csv",
        ),
        closed_book_locked=True,
    ),
}

# Permanently locked S0_Base frontend specification (100% verbatim match to Stage 5 S0_Base)
FROZEN_S0_BASE_FRONTEND_CONFIG: dict[str, Any] = {
    "recipe_name": "S0_Base",
    "w2v_scope": "train_only",
    "w2v_emb_dim": 64,
    "w2v_epochs": 20,
    "w2v_window": 5,
    "w2v_seed": 0,
    "streaming_history_version": "paper2_streaming_hist_v2",
    "streaming_history_dtype": "float16",
    "streaming_history_tick_sec": 900,
    "decay_taus_sec": [60.0, 900.0, 86400.0],
    "peer_w2v_ema_tau_sec": 3600.0,
    "model_class": "paper2.streaming_model.RelationMLPFrontend",
    "expected_num_params_streaming_mlp": 63159,
    "hidden1": 128,
    "hidden2": 64,
    "state_proj_dim": 32,
    "dropout": 0.15,
    "hist_drop": 0.35,
    "use_interval_feats": False,
    "triplet_weight_power": 0.25,
    "logit_l2": 1e-3,
    "label_smoothing": 0.0,
    "ema_decay": 0.0,
    "swa_enabled": False,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "scheduler": "CosineAnnealingLR(T_max=12, eta_min=5e-5)",
    "grad_clip_norm": 5.0,
    "batch_size": 16384,
    "eval_batch_size": 32768,
    "epochs": 12,
    "checkpoint_selection": "min unweighted benign VAL loss_type mean (GPU scalar)",
    "multi_seed_ensembling": False,
}

# Permanently locked V2a_EVT_POT backend specification (100% verbatim match to Stage 3/5)
FROZEN_V2A_BACKEND_CONFIG: dict[str, Any] = {
    "config_name": "V2a_EVT_POT",
    "use_evt_quantile_pot": True,
    "evt_p0": 0.999,
    "evt_min_tail": 50,
    "evt_rank_mode": "orig_upper_rank",
    "pot_slope_mode": "floor_full",
    "enable_proc_bridge": False,
    "max_proc_fanout": 16,
    "use_interval": True,
    "hub_mode": "adaptive_passive",
    "hub_quantile_val": 99.5,
    "hub_passive_floor": 50,
    "hub_subject_floor": 200,
    "top_k_subject_fanout": 16,
    "proto_b_split": "15-min slot DP balanced 2-fold diurnal with 15-min isolation buffer",
    "corroboration_rule": "M1b_CrossStage_Hard",
    "reconstruction": "Decoupled PC-DSF",
    "pcdsf_params": {
        "max_path_hops": 4,
        "max_root_hops": 3,
        "window_ns": 900_000_000_000,
        "lambda_audit": 0.25,
        "lambda_hub": 0.80,
        "lambda_gap": 0.35,
        "lambda_comp": 1.20,
    },
    "fp_budgets": [0, 1, 5],
    "r_weak_primary_per_hour": 30.0,
    "r_pair_dev_per_hour": 2.0,
    "pair_cap_per_hour": 4.0,
    "window_ns": 900_000_000_000,
}


def register_e5_specs_in_memory() -> None:
    """Inject E5 DatasetSpecs into paper2.schema.DATASET_SPECS in-memory (NEVER edits schema.py)."""
    for name, spec in E5_DATASET_SPECS.items():
        DATASET_SPECS[name] = spec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_file_readonly(path: Path) -> None:
    """Lock file permissions to 0444 (read-only for user/group/other)."""
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def is_file_readonly(path: Path) -> bool:
    mode = stat.S_IMODE(path.stat().st_mode)
    return (mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)) == 0


def verify_all_8_frozen_src_hashes() -> dict[str, dict[str, Any]]:
    """Verify all 8 frozen src/paper2/*.py files have 100% unchanged SHA-256 and exact file set."""
    actual_files = sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "src" / "paper2").glob("*.py"))
    expected_files = sorted(FROZEN_SRC_PAPER2_SHA256.keys())
    if actual_files != expected_files:
        raise RuntimeError(f"src/paper2/*.py file list changed! actual={actual_files} expected={expected_files}")
    verified: dict[str, dict[str, Any]] = {}
    for rel, exp_h in FROZEN_SRC_PAPER2_SHA256.items():
        p = REPO_ROOT / rel
        act_h = sha256_file(p)
        if act_h != exp_h:
            raise RuntimeError(f"FROZEN CODE MODIFIED: {rel} actual={act_h} != expected={exp_h}")
        st = p.stat()
        verified[rel] = {
            "sha256": act_h,
            "bytes": st.st_size,
            "mtime_utc": datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    return verified


def verify_frozen_stage6_spec_and_scripts() -> dict[str, Any]:
    """Verify FROZEN_STAGE6_E5_SPEC.json exists, is read-only (0444), and ALL recorded code hashes match."""
    if not SPEC_PATH.exists():
        raise RuntimeError(f"Missing frozen spec: {SPEC_PATH}. Run stage6_e5_config.py --freeze-spec first!")
    if not is_file_readonly(SPEC_PATH):
        raise RuntimeError(f"Frozen spec is NOT read-only (0444): {SPEC_PATH}")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    verify_all_8_frozen_src_hashes()
    # Verify ADP bridge
    adp_p = REPO_ROOT / ADP_BRIDGE_REL
    adp_act = sha256_file(adp_p)
    if adp_act != spec["frozen_adp_bridge_sha256"]["sha256"]:
        raise RuntimeError(f"ADP bridge modified! actual={adp_act}")
    # Verify all Stage 6 scripts
    for rel, info in spec["stage6_scripts_sha256"].items():
        p = REPO_ROOT / rel
        act = sha256_file(p)
        if act != info["sha256"]:
            raise RuntimeError(f"Stage 6 script modified after freeze: {rel} actual={act} != frozen={info['sha256']}")
    return spec


def _get_mount_and_df_info(path: Path) -> dict[str, Any]:
    path_str = str(path)
    out = subprocess.check_output(["df", "-B1", "--output=source,fstype,size,used,avail,target", path_str], text=True)
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    cols = lines[-1].split()
    return {
        "path": path_str,
        "device": cols[0],
        "fstype": cols[1],
        "size_gb": round(int(cols[2]) / (1024**3), 2),
        "used_gb": round(int(cols[3]) / (1024**3), 2),
        "avail_gb": round(int(cols[4]) / (1024**3), 2),
        "mount_point": cols[5],
    }


def _get_host_ram_gib() -> dict[str, float]:
    mem: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                mem[parts[0].rstrip(":")] = int(parts[1])  # KiB
    return {k: round(v / (1024**2), 2) for k, v in mem.items()}


def _get_gpu0_info() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, tot, free = [x.strip() for x in out.split(",")]
    return {"gpu_id": 0, "name": name, "memory_total_mib": int(tot), "memory_free_mib": int(free)}


def compute_exact_resource_budget() -> dict[str, Any]:
    """Compute exact byte-level disk & RAM projections from Parquet manifests & array dtypes (Req #2)."""
    os.makedirs(DUCKDB_TEMP_DIR, exist_ok=True)
    df_datadisk = _get_mount_and_df_info((Path(__file__).resolve().parents[2] / "."))
    df_tmp = _get_mount_and_df_info(Path("/tmp"))
    df_duckdb_tmp = _get_mount_and_df_info(DUCKDB_TEMP_DIR)
    df_repo = _get_mount_and_df_info(REPO_ROOT)
    ram = _get_host_ram_gib()
    gpu0 = _get_gpu0_info()

    # Exact node counts from Parquet manifest.json (NO GT read!) + Stage 3 preflight split edge estimates
    est_edges = {
        "clearscope_e5": {"train": 4_950_000, "val": 863_000, "test": 3_880_000},
        "cadets_e5": {"train": 38_310_000, "val": 14_070_000, "test": 35_640_000},
    }
    per_ds_budget: dict[str, Any] = {}
    tot_datadisk_gib = 0.0
    tot_repo_gib = 0.0

    for ds in E5_DATASETS:
        raw_mf = json.loads((PIDSMAKER_DATASETS_DIR / ds / "manifest.json").read_text(encoding="utf-8"))
        n_subj = int(raw_mf["tables"]["subject_node_table"]["num_rows"])
        n_file = int(raw_mf["tables"]["file_node_table"]["num_rows"])
        n_net = int(raw_mf["tables"]["netflow_node_table"]["num_rows"])
        num_nodes = n_subj + n_file + n_net
        raw_events = int(raw_mf["tables"]["event_table"]["num_rows"])

        e_tr = est_edges[ds]["train"]
        e_va = est_edges[ds]["val"]
        e_te = est_edges[ds]["test"]
        e_tot = e_tr + e_va + e_te

        # Exact byte formulas per dtype/shape
        # events_*.npz (uncompressed savez): src(4)+dst(4)+t_first(8)+t_last(8)+count(4)+5*i8(5)+fday(2)+foff(4)+lday(2)+loff(4) = 45 B/edge
        events_npz_bytes = e_tot * 45
        # locators_*.parquet (zstd compressed): ~55-65 B/edge conservative upper bound (65 B/edge)
        locators_parquet_bytes_est = e_tot * 65
        # node_meta.npz: node_types(1)+tpl(4)+role(4)+cat(4)+train_cnt(8)+gamma(4) = 25 B/node
        node_meta_bytes = num_nodes * 25
        # node_w2v.npy: float32[N, 64] = 256 B/node; node_features.npy: float32[N, 67] = 268 B/node
        w2v_bytes = num_nodes * (256 + 268)
        # streaming_history float16 mmap: hist_cont f16[E,64]=128B + hist_pstage i8[E,2]=2B + hist_ema f16[E,128]=256B = 386 B/edge
        hist_f16_bytes = e_tot * 386
        hist_f32_hypothetical_bytes = e_tot * (64 * 4 + 2 + 128 * 4)  # 770 B/edge (strictly forbidden)

        # 10 single models under STAGE6_DIR (on repo NVMe):
        # val_loss_type + test_loss_type: 10 * (e_va + e_te) * 4 B + 10 * checkpoints (~0.3 MB)
        models_scores_bytes = 10 * (e_va + e_te) * 4 + 10 * 500_000
        # blind_backend compressed arrays (conservative ~20% of raw float64[active_nodes, 3] for 10 models)
        blind_backend_bytes_est = int(10 * min(num_nodes, e_te) * 24 * 0.35)

        ds_datadisk_bytes = events_npz_bytes + locators_parquet_bytes_est + node_meta_bytes + w2v_bytes + hist_f16_bytes
        ds_repo_bytes = models_scores_bytes + blind_backend_bytes_est
        tot_datadisk_gib += ds_datadisk_bytes / (1024**3)
        tot_repo_gib += ds_repo_bytes / (1024**3)

        # Peak RAM projections by stage (GiB):
        # 1. DuckDB cache build: DuckDB memory_limit (48 GiB) + Python Arrow/NumPy peak for largest split (~e_tr * 160 B)
        duckdb_py_peak_gib = (e_tr * 160 + num_nodes * 180) / (1024**3)
        # 2. W2V build: node_w2v + node_features + node_meta in RAM
        w2v_ram_gib = (w2v_bytes + node_meta_bytes + e_tr * 16) / (1024**3)
        # 3. Streaming history C precompute: NodeStateV2 (392 B/node) + largest split arrays (e_tr * 26 B)
        hist_ram_gib = (num_nodes * 392 + e_tr * 26) / (1024**3)
        # 4. Backend CSR (all 4 graphs: g_val_full + g_test + g_f0 + g_f1, ~120 B/edge + 24 B/node)
        backend_csr_ram_gib = ((e_te + 2 * e_va) * 120 + num_nodes * 24 * 4 + (e_te + e_va) * 45) / (1024**3)

        per_ds_budget[ds] = {
            "raw_events": raw_events,
            "num_nodes": num_nodes,
            "node_counts": {"subject": n_subj, "file": n_file, "netflow": n_net},
            "estimated_interval_edges": {"train": e_tr, "val": e_va, "test": e_te, "total": e_tot},
            "disk_datadisk_gib": {
                "events_npz_45B_per_edge": round(events_npz_bytes / (1024**3), 3),
                "locators_parquet_est_65B_per_edge": round(locators_parquet_bytes_est / (1024**3), 3),
                "node_meta_25B_per_node": round(node_meta_bytes / (1024**3), 3),
                "w2v_and_node_features_524B_per_node": round(w2v_bytes / (1024**3), 3),
                "streaming_history_f16_mmap_386B_per_edge": round(hist_f16_bytes / (1024**3), 3),
                "subtotal_datadisk_gib": round(ds_datadisk_bytes / (1024**3), 3),
                "forbidden_f32_mmap_comparison_gib": round(hist_f32_hypothetical_bytes / (1024**3), 3),
            },
            "disk_repo_nvme_gib": {
                "models_10_scores_and_ckpts": round(models_scores_bytes / (1024**3), 3),
                "blind_backend_10_frozen_outputs_est": round(blind_backend_bytes_est / (1024**3), 3),
                "subtotal_repo_nvme_gib": round(ds_repo_bytes / (1024**3), 3),
            },
            "peak_ram_projections_gib": {
                "duckdb_memory_limit_gib": 48.0,
                "duckdb_python_side_est_gib": round(duckdb_py_peak_gib, 2),
                "duckdb_total_est_gib": round(min(48.0, 24.0 + duckdb_py_peak_gib) + duckdb_py_peak_gib * 0.5, 2),
                "w2v_build_est_gib": round(w2v_ram_gib, 2),
                "streaming_hist_precompute_est_gib": round(hist_ram_gib, 2),
                "backend_4graphs_csr_est_gib": round(backend_csr_ram_gib, 2),
            },
        }

    gate_checks = {
        "datadisk_avail_ge_70gb": df_datadisk["avail_gb"] >= 70.0,
        "datadisk_avail_exceeds_projected_with_40gb_headroom": df_datadisk["avail_gb"] >= (tot_datadisk_gib + 40.0),
        "tmp_avail_ge_30gb": df_tmp["avail_gb"] >= 30.0,
        "duckdb_tmp_on_nvme_not_tmpfs": df_duckdb_tmp["fstype"] != "tmpfs",
        "ram_avail_ge_60gib": ram["MemAvailable"] >= 60.0,
        "gpu0_free_ge_4gib": gpu0["memory_free_mib"] >= 4096,
    }
    all_gates_ok = all(gate_checks.values())

    return {
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mounts_and_free_space": {
            "datadisk": df_datadisk,
            "tmp": df_tmp,
            "duckdb_tmp": df_duckdb_tmp,
            "repo_root": df_repo,
        },
        "host_ram_gib": ram,
        "gpu0": gpu0,
        "per_dataset_projections": per_ds_budget,
        "combined_projected_datadisk_gib": round(tot_datadisk_gib, 3),
        "combined_projected_repo_nvme_gib": round(tot_repo_gib, 3),
        "projected_datadisk_remaining_after_both_gib": round(df_datadisk["avail_gb"] - tot_datadisk_gib, 2),
        "gate_checks": gate_checks,
        "all_resource_gates_passed": all_gates_ok,
    }


def _describe_date_bounds(dates: tuple[str, ...], tz_name: str = "US/Eastern") -> list[dict[str, Any]]:
    rows = []
    for d in dates:
        b0, b1 = day_bounds_ns(d, tz_name)
        rows.append(
            {
                "date_et": d,
                "utc_start": datetime.datetime.fromtimestamp(b0 / 1e9, datetime.timezone.utc).isoformat(timespec="seconds"),
                "utc_end_excl": datetime.datetime.fromtimestamp(b1 / 1e9, datetime.timezone.utc).isoformat(timespec="seconds"),
                "t_start_ns": b0,
                "t_end_excl_ns": b1,
            }
        )
    return rows


def build_and_freeze_stage6_spec() -> dict[str, Any]:
    """Verify all frozen code + Stage 6 scripts + resource budget, then write & lock 0444 FROZEN_STAGE6_E5_SPEC.json."""
    if SPEC_PATH.exists():
        raise RuntimeError(f"Refusing to overwrite existing frozen spec: {SPEC_PATH}")

    STAGE6_DIR.mkdir(parents=True, exist_ok=True)
    src_hashes = verify_all_8_frozen_src_hashes()

    adp_p = REPO_ROOT / ADP_BRIDGE_REL
    adp_st = adp_p.stat()
    adp_info = {
        "path": ADP_BRIDGE_REL,
        "sha256": sha256_file(adp_p),
        "bytes": adp_st.st_size,
        "mtime_utc": datetime.datetime.fromtimestamp(adp_st.st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    stage6_script_hashes: dict[str, Any] = {}
    for rel in STAGE6_SCRIPT_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Required Stage 6 script missing before freeze: {p}")
        st = p.stat()
        stage6_script_hashes[rel] = {
            "sha256": sha256_file(p),
            "bytes": st.st_size,
            "mtime_utc": datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"),
        }

    # Verify E5 caches do NOT exist yet (strictly untouched before spec freeze!)
    for ds in E5_DATASETS:
        cdir = PAPER2_CACHE_ROOT / ds
        if cdir.exists() and any(cdir.iterdir()):
            raise RuntimeError(f"Pre-freeze violation: E5 cache dir already populated: {cdir}")

    resource_budget = compute_exact_resource_budget()
    if not resource_budget["all_resource_gates_passed"]:
        raise RuntimeError(f"Resource gate check FAILED: {json.dumps(resource_budget['gate_checks'], indent=2)}")

    git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()

    ds_specs_serialized: dict[str, Any] = {}
    for ds, sp in E5_DATASET_SPECS.items():
        ds_specs_serialized[ds] = {
            "name": sp.name,
            "parquet_dir": str(PIDSMAKER_DATASETS_DIR / sp.parquet_dir_name),
            "os_family": sp.os_family,
            "timezone": sp.timezone,
            "train_dates_et": list(sp.train_dates),
            "val_dates_et": list(sp.val_dates),
            "test_dates_et": list(sp.test_dates),
            "valid_min_date_et": sp.valid_min_date,
            "valid_max_date_excl_et": sp.valid_max_date_excl,
            "exact_utc_ns_bounds": {
                "train": _describe_date_bounds(sp.train_dates, sp.timezone),
                "val": _describe_date_bounds(sp.val_dates, sp.timezone),
                "test": _describe_date_bounds(sp.test_dates, sp.timezone),
            },
            "gt_dir_readonly": str(ORTHRUS_GT_DIR / sp.gt_subdir),
            "gt_files_locked": list(sp.gt_files),
            "closed_book_locked": sp.closed_book_locked,
            "cache_dir_target": str(PAPER2_CACHE_ROOT / sp.name),
        }

    spec = {
        "spec_version": "paper2_stage6_e5_closed_book_frozen_v1",
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "repo_root": str(REPO_ROOT),
        "git_head": git_head,
        "protocol_iron_rules": {
            "one_shot_closed_book": True,
            "pure_single_model_only": True,
            "zero_multi_seed_ensembling": True,
            "zero_cross_closed_book_dataset_feedback": (
                "Both clearscope_e5 and cadets_e5 complete full Phase 1 (cache, W2V, float16 mmap, "
                "10-model training/scoring, blind backend calibration/thresholds/alerts/chains) and freeze "
                "PHASE1_BLIND_FREEZE_SHA256_MANIFEST.json (0444) BEFORE ANY E5 GT CSV is opened."
            ),
            "zero_code_or_hyperparam_edits_after_unseal": True,
            "target_closed_book_datasets_order": list(E5_DATASETS),
            "frontends": list(FRONTENDS),
            "seeds": list(SEEDS_5),
            "gpu_isolation": "CUDA_VISIBLE_DEVICES=0 (single RTX 4090, clean subprocess per run)",
            "python_torch_bin": PYTHON_TORCH_BIN,
            "python_duckdb_bin": PYTHON_DUCKDB_BIN,
            "duckdb_temp_dir": str(DUCKDB_TEMP_DIR),
            "duckdb_memory_limit_gb": 48,
        },
        "non_continuous_date_and_timezone_rules": {
            "timezone_conversion": (
                "pytz.timezone('US/Eastern').localize(YYYY-MM-DD 00:00:00) -> UTC-4 (EDT in May 2019), "
                "exact half-open nanosecond interval [t_start_ns, t_end_excl_ns) via paper2.schema.day_bounds_ns."
            ),
            "skipped_date_exclusion": (
                "DuckDB SQL WHERE predicate explicitly ORs ONLY listed train_dates/val_dates/test_dates. "
                "Skipped dates (clearscope_e5: 05-07, 05-16, 05-18..20; cadets_e5: 05-07, 05-10, 05-13..15) "
                "are 100% excluded from events_{train,val,test}.npz and streaming history scans."
            ),
            "streaming_history_across_gaps": (
                "Identical to Stage 5 frozen scan_split_causal_v2: single persistent NodeStateV2[num_nodes] "
                "scanned chronologically train -> val -> test without hard resets; across any gap dt_sec, "
                "seen=1 and prev_stage are preserved, dt_norm saturates at min(dt_sec, 86400s), decayed stage "
                "counts decay continuously via exp(-dt/tau) for tau in {60s, 900s, 86400s} (zeroed past "
                "{2000s, 30000s, 2500000s}), and peer W2V EMA decays via exp(-dt/3600s) (zeroed past 250000s)."
            ),
            "test_days_definition": (
                "Identical to frozen paper2.backend.load_paper2_cache_bundle: wall-clock span "
                "(t_last.max() - t_first.min()) / 86400e9; active-day count is also reported alongside in docs."
            ),
        },
        "frozen_src_paper2_sha256": src_hashes,
        "frozen_adp_bridge_sha256": adp_info,
        "stage6_scripts_sha256": stage6_script_hashes,
        "active_rel_names_11": list(BASE_REL_NAMES),
        "stage_names": {str(k): v for k, v in STAGE_NAMES.items()},
        "frozen_s0_base_frontend_config": FROZEN_S0_BASE_FRONTEND_CONFIG,
        "frozen_v2a_backend_config": FROZEN_V2A_BACKEND_CONFIG,
        "e5_datasets_locked_specs": ds_specs_serialized,
        "resource_budget_pre_run": resource_budget,
    }

    SPEC_PATH.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    lock_file_readonly(SPEC_PATH)
    print(
        f"[FROZEN-0444] {SPEC_PATH} | 8 src/paper2/*.py + ADP bridge + {len(stage6_script_hashes)} Stage 6 scripts locked | "
        f"projected datadisk={resource_budget['combined_projected_datadisk_gib']} GiB / "
        f"avail={resource_budget['mounts_and_free_space']['datadisk']['avail_gb']} GiB | "
        f"duckdb_tmp={resource_budget['mounts_and_free_space']['duckdb_tmp']['device']} "
        f"({resource_budget['mounts_and_free_space']['duckdb_tmp']['fstype']}, "
        f"{resource_budget['mounts_and_free_space']['duckdb_tmp']['avail_gb']} GiB avail)",
        flush=True,
    )
    return spec


def log_engineering_event(event: dict[str, Any]) -> None:
    """Append an auditable engineering/checkpoint/recovery log entry (Req #8)."""
    entries: list[dict[str, Any]] = []
    if ENGINEERING_LOG_PATH.exists():
        entries = json.loads(ENGINEERING_LOG_PATH.read_text(encoding="utf-8"))
    event_rec = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        **event,
    }
    entries.append(event_rec)
    ENGINEERING_LOG_PATH.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def clean_duckdb_tmp_spills() -> int:
    """Clean temporary DuckDB spill files in experiments/p1/tmp/duckdb_tmp while keeping the directory present."""
    removed = 0
    if DUCKDB_TEMP_DIR.exists():
        for p in list(DUCKDB_TEMP_DIR.iterdir()):
            # Keep compiled C kernel cache if present; remove DuckDB temp/spill files
            if p.name in ("paper2_streaming_hist_v2.c", "paper2_streaming_hist_v2.so"):
                continue
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    p.unlink()
                except OSError:
                    pass
            removed += 1
    os.makedirs(DUCKDB_TEMP_DIR, exist_ok=True)
    return removed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 6 frozen spec, resource budget, and integrity checker.")
    parser.add_argument("--check-budget", action="store_true", help="Print exact resource budget JSON.")
    parser.add_argument("--freeze-spec", action="store_true", help="Write and chmod 0444 FROZEN_STAGE6_E5_SPEC.json.")
    parser.add_argument("--verify-spec", action="store_true", help="Verify FROZEN_STAGE6_E5_SPEC.json and all code hashes.")
    args = parser.parse_args()

    if args.check_budget:
        print(json.dumps(compute_exact_resource_budget(), indent=2, ensure_ascii=False))
    if args.freeze_spec:
        build_and_freeze_stage6_spec()
    if args.verify_spec:
        verify_frozen_stage6_spec_and_scripts()
        print("[PASS] FROZEN_STAGE6_E5_SPEC.json (0444) and all code hashes verified intact.", flush=True)
