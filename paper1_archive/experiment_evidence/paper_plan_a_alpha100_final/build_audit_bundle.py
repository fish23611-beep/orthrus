#!/usr/bin/env python3
"""Build lightweight plain-text source audit bundle (150 KB - 450 KB) for MSTC-PIDS Plan A."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final")
BUNDLE_PATH = OUT_DIR / "audit_bundle.txt"
MANIFEST_PATH = OUT_DIR / "audit_bundle_manifest.json"

# Curated methodology-critical files (ordered by pipeline stage)
# Format: (rel_path, category, line_range_or_None, note)
CURATED_FILES: list[tuple[str, str, tuple[int, int] | None, str]] = [
    # 1. Finalized Plan A Spec & Experiment Configs
    (
        "analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json",
        "config_and_spec",
        None,
        "Plan A finalized framework specification (peak_anchor_alpha=1.00; alpha=1.05 & val_top2 as sensitivity refs)",
    ),
    (
        "config/experiments/mstc_plan_a_alpha100_final.yml",
        "config_and_spec",
        None,
        "Plan A finalized experiment YAML with explicit co_anomaly_head block (peak_anchor_alpha=1.00)",
    ),
    (
        "config/experiments/mstc_phase2_1_v1.yml",
        "config_and_spec",
        None,
        "Original Phase 2.1 training YAML (MSTC [8,8,8], history_drop_prob=0.15, semantic head)",
    ),
    # 2. Multi-Scale Temporal Encoder & Forward Conditional Semantic Regularization
    (
        "src/mstc/multiscale_encoder.py",
        "encoder_and_semantic",
        None,
        "MultiScaleOrthrusEncoder ([8,8,8] multi-scale attention, static entity text normalization, Cold-Drop history_drop_prob=0.15)",
    ),
    (
        "src/mstc/multiscale_sampler.py",
        "encoder_and_semantic",
        None,
        "Causal multi-scale temporal neighbor sampler & recency ordering",
    ),
    (
        "src/mstc/history_store.py",
        "encoder_and_semantic",
        None,
        "Causal per-node rolling history ring buffer invoking _rcd_native.history_insert",
    ),
    (
        "src/mstc/backbones.py",
        "encoder_and_semantic",
        None,
        "Controlled single-scale backbone variants (GraphSAGE, GATv2, GraphTransformer) with identical Cold-Drop/static entity text normalization",
    ),
    (
        "src/mstc/phase2_semantic.py",
        "encoder_and_semantic",
        None,
        "SemanticPrototypeClusterer, BidirectionalSemanticHead, forward conditional semantic regularization",
    ),
    (
        "src/mstc/semantic_normalization.py",
        "encoder_and_semantic",
        None,
        "Entity text normalization for unsupervised TRAIN template frequency c_train(tpl(v))",
    ),
    (
        "src/mstc/training_loss.py",
        "encoder_and_semantic",
        None,
        "Training objective & triplet/relation label smoothing",
    ),
    (
        "src/model.py",
        "encoder_and_semantic",
        None,
        "Core model wrapper combining temporal encoder, edge decoder, and semantic head",
    ),
    (
        "src/factory.py",
        "encoder_and_semantic",
        None,
        "Component factory wiring MSTC [8,8,8], static entity text normalization, Cold-Drop history_drop_prob, and decoders",
    ),
    (
        "src/decoders.py",
        "encoder_and_semantic",
        None,
        "EdgeDecoder scoring edge-type predictions",
    ),
    # 3. Peak-Anchored Co-Anomaly Micro-Subgraph Verification (Innovation 2 & 3)
    (
        "src/mstc/co_anomaly_head.py",
        "co_anomaly_head",
        None,
        "AsymAttr & gamma(v), unsupervised full-split unique_deg>200 & c_train>1000 hub isolation, 900s tight bridging (bridge_max_deg=5, bridges never alerted), peak_anchor_asym gating",
    ),
    # 4. Training / Frozen Inference Entrypoint & Evaluation Metrics
    (
        "scripts/run_mstc_phase2_semantic.py",
        "entrypoint_and_metrics",
        None,
        "Main training & frozen inference pipeline entrypoint",
    ),
    (
        "src/mstc/metrics.py",
        "entrypoint_and_metrics",
        None,
        "Core classification & detection metrics (Prec/Rec/F1/MCC/AUROC/AUPRC, no Accuracy)",
    ),
    # 5. Native C++ History Insertion Excerpt (_rcd_native)
    (
        "src/mstc/native/rcd_native.cpp",
        "native_sampler_excerpt",
        (705, 841),
        "Excerpt L0705-L0841 of 841 lines: CPU causal HistoryBuffer, history_insert_impl, and pybind/C-API method table",
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_info() -> dict[str, str]:
    branch = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    head_full = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    return {"branch": branch, "head_short": head, "head_full": head_full}


def extract_hyperparam_index() -> list[dict[str, Any]]:
    """Verify and return exact file:line locations for key methodology hyperparameters."""
    specs = [
        (
            "history_drop_prob",
            "0.15 (Cold-Drop causal history masking)",
            [
                ("src/mstc/multiscale_encoder.py", 46, "MultiScaleOrthrusEncoder.__init__ parameter definition"),
                ("src/mstc/multiscale_encoder.py", 215, "Stochastic history-drop mask sampling during training forward"),
                ("src/mstc/backbones.py", 256, "Controlled single-scale backbone history-drop mask sampling"),
                ("src/factory.py", 348, "Factory wiring history_drop_prob to MultiScaleOrthrusEncoder"),
                ("config/experiments/mstc_phase2_1_v1.yml", 42, "Original Phase 2.1 YAML setting (0.15)"),
                ("config/experiments/mstc_plan_a_alpha100_final.yml", 44, "Plan A finalized YAML setting (0.15)"),
                ("analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json", 83, "Plan A frozen spec record (0.15)"),
            ],
        ),
        (
            "bridge_time_window (window_seconds)",
            "900 s (tight 1-hop temporal bridge window)",
            [
                ("src/mstc/co_anomaly_head.py", 471, "CoAnomalyHead.__init__ parameter window_seconds=900.0"),
                ("src/mstc/co_anomaly_head.py", 546, "Conversion to integer ticks: window_ticks = round(window_seconds * time_scale)"),
                ("src/mstc/co_anomaly_head.py", 814, "1-hop common-neighbor bridge temporal window check (+/- win_ticks)"),
                ("src/mstc/co_anomaly_head.py", 1117, "Direct anomalous-edge temporal proximity check (<= win_ticks)"),
                ("config/experiments/mstc_plan_a_alpha100_final.yml", 69, "Plan A finalized YAML setting (900.0)"),
                ("analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json", 40, "Plan A frozen spec record (900)"),
            ],
        ),
        (
            "hub_degree_threshold",
            "200 (full-split unique neighbor degree hub isolation; class default=500, paper frozen=200)",
            [
                ("src/mstc/co_anomaly_head.py", 127, "compute_unique_neighbor_degrees() unsupervised degree calculation"),
                ("src/mstc/co_anomaly_head.py", 474, "CoAnomalyHead.__init__ parameter hub_degree_threshold"),
                ("src/mstc/co_anomaly_head.py", 1007, "Degree-hub flag: is_deg_hub = full_deg > self.hub_degree_threshold"),
                ("config/experiments/mstc_plan_a_alpha100_final.yml", 78, "Plan A finalized YAML setting (200)"),
                ("analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json", 36, "Plan A frozen spec record (200)"),
            ],
        ),
        (
            "c_train threshold (hub_train_count_threshold) & gamma(v)",
            "c_train > 1000 passive public-hub isolation; gamma(v) = 1 / (1 + beta * log(1 + c_train))",
            [
                ("src/mstc/co_anomaly_head.py", 79, "apply_asymmetric_attribution() positive-only decay formula"),
                ("src/mstc/co_anomaly_head.py", 473, "CoAnomalyHead.__init__ parameter hub_train_count_threshold=1000"),
                ("src/mstc/co_anomaly_head.py", 660, "Familiarity decay gamma(v) = 1 / (1 + beta * log1p(c_train))"),
                ("src/mstc/co_anomaly_head.py", 1006, "Passive public-hub flag: ((nts==1)|(nts==2)) & (node_train_counts > hub_train_count_threshold)"),
                ("src/mstc/co_anomaly_head.py", 1012, "Tight bridge eligibility: full_deg <= bridge_max_deg & (subject or c_train == 0)"),
                ("config/experiments/mstc_plan_a_alpha100_final.yml", 77, "Plan A finalized YAML setting (1000)"),
                ("analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json", 37, "Plan A frozen spec record (1000)"),
            ],
        ),
        (
            "peak_anchor_alpha",
            "1.00 (Plan A zero-extra-margin full-split VAL peak anchor; code default=1.05 preserved for backward compat)",
            [
                ("src/mstc/co_anomaly_head.py", 481, "CoAnomalyHead.__init__ parameter peak_anchor_alpha (code default=1.05)"),
                ("src/mstc/co_anomaly_head.py", 1350, "VAL threshold calibration: val_peak_anchor_threshold_asym_ = peak_anchor_alpha * val_max_node_asym_"),
                ("src/mstc/co_anomaly_head.py", 1607, "TEST peak-anchor gate binding: tau_high_pa = self.val_peak_anchor_threshold_asym_"),
                ("src/mstc/co_anomaly_head.py", 1635, "Subgraph alert rule: alert_pa = 1 if sg_peak > tau_high_pa else 0"),
                ("config/experiments/mstc_plan_a_alpha100_final.yml", 82, "Plan A finalized YAML setting (1.00)"),
                ("analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json", 45, "Plan A frozen spec primary setting (1.0)"),
            ],
        ),
    ]

    verified = []
    for name, summary, refs in specs:
        v_refs = []
        for rel, lineno, desc in refs:
            lines = (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
            assert 1 <= lineno <= len(lines), f"Invalid line {rel}:{lineno}"
            snippet = lines[lineno - 1].strip()
            v_refs.append({
                "file": rel,
                "line": lineno,
                "file_line": f"{rel}:L{lineno:04d}",
                "description": desc,
                "code_line": snippet,
            })
        verified.append({"hyperparameter": name, "plan_a_value": summary, "locations": v_refs})
    return verified


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ginfo = git_info()
    hyper_index = extract_hyperparam_index()

    file_entries: list[dict[str, Any]] = []
    sections: list[str] = []

    for rel_path, category, line_range, note in CURATED_FILES:
        full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"Missing curated file: {full_path}"
        raw_bytes = full_path.read_bytes()
        full_sha = sha256_bytes(raw_bytes)
        all_lines = raw_bytes.decode("utf-8").splitlines()
        full_n = len(all_lines)

        if line_range is None:
            start_l, end_l = 1, full_n
            mode = "full"
        else:
            start_l, end_l = line_range
            end_l = min(end_l, full_n)
            mode = "excerpt"

        selected = all_lines[start_l - 1 : end_l]
        inc_n = len(selected)
        header = f"===== FILE: {rel_path} ({inc_n} lines, SHA256: {full_sha}) ====="
        body_lines = [header]
        if mode == "excerpt":
            body_lines.append(
                f"# [EXCERPT L{start_l:04d}-L{end_l:04d} of {full_n} total lines | {note}]"
            )
        else:
            body_lines.append(f"# [FULL FILE | {note}]")
        for idx, text_line in enumerate(selected, start=start_l):
            body_lines.append(f"L{idx:04d}: {text_line}")
        section_text = "\n".join(body_lines) + "\n\n"
        sections.append(section_text)

        file_entries.append({
            "rel_path": rel_path,
            "category": category,
            "mode": mode,
            "full_lines": full_n,
            "included_lines": inc_n,
            "line_range": f"L{start_l:04d}-L{end_l:04d}",
            "raw_bytes": len(raw_bytes),
            "bundled_bytes": len(section_text.encode("utf-8")),
            "full_file_sha256": full_sha,
            "note": note,
        })

    # Build top preamble / table of contents
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    toc_lines = [
        "================================================================================",
        "MSTC-PIDS PLAN A (alpha = 1.00 x val_max) — CORE SOURCE & FORMULA AUDIT BUNDLE",
        "================================================================================",
        f"Generated UTC : {now_iso}",
        f"Repository    : {REPO_ROOT}",
        f"Git Branch    : {ginfo['branch']} (base HEAD={ginfo['head_short']}, uncommitted Plan A configs included)",
        f"Files Bundled : {len(file_entries)} ({sum(e['included_lines'] for e in file_entries)} total lines)",
        "Note          : All line numbers L0001.. match original source file line numbers verbatim.",
        "                Evaluation discipline: no Accuracy metric; label-free deterministic node_uuid ADP.",
        "",
        "--- TABLE OF CONTENTS ---",
    ]
    for i, e in enumerate(file_entries, 1):
        mode_tag = "FULL" if e["mode"] == "full" else f"EXCERPT {e['line_range']}/{e['full_lines']}"
        toc_lines.append(
            f"  {i:02d}. {e['rel_path']}  [{mode_tag} | {e['included_lines']} lines | {e['raw_bytes']/1024:.1f} KB raw | SHA256:{e['full_file_sha256'][:12]}]"
        )

    toc_lines.append("")
    toc_lines.append("--- KEY HYPERPARAMETER QUICK INDEX (file:line) ---")
    for hp in hyper_index:
        toc_lines.append(f"  * {hp['hyperparameter']}  =>  {hp['plan_a_value']}")
        for loc in hp["locations"]:
            toc_lines.append(f"      - {loc['file_line']}: {loc['description']}")
    toc_lines.append("")
    toc_lines.append("================================================================================")
    toc_lines.append("")

    full_text = "\n".join(toc_lines) + "".join(sections)
    bundle_bytes = full_text.encode("utf-8")
    total_b = len(bundle_bytes)
    total_kb = total_b / 1024.0
    bundle_sha = sha256_bytes(bundle_bytes)

    BUNDLE_PATH.write_bytes(bundle_bytes)

    manifest = {
        "bundle_path": str(BUNDLE_PATH),
        "generated_at_utc": now_iso,
        "git": ginfo,
        "file_count": len(file_entries),
        "total_included_lines": sum(e["included_lines"] for e in file_entries),
        "bundle_bytes": total_b,
        "bundle_kb": round(total_kb, 2),
        "bundle_sha256": bundle_sha,
        "target_range_kb": [150.0, 450.0],
        "size_within_target": bool(150.0 <= total_kb <= 450.0),
        "files": file_entries,
        "hyperparameter_index": hyper_index,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[OK] Wrote {BUNDLE_PATH} ({total_b:,} bytes = {total_kb:.2f} KB, SHA256={bundle_sha[:16]}...)")
    print(f"[OK] Wrote {MANIFEST_PATH}")
    print(f"[CHECK] Size within 150-450 KB: {manifest['size_within_target']} ({total_kb:.2f} KB)")
    assert manifest["size_within_target"], f"Bundle size {total_kb:.2f} KB out of [150, 450] KB range!"


if __name__ == "__main__":
    main()
