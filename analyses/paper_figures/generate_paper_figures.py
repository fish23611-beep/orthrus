#!/usr/bin/env python3
"""Render Figures 2–4 and Table 4 from archived MSTC-PIDS evaluations."""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
QA = OUT / ".qa"
QA.mkdir(exist_ok=True)
os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6", MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
    OMP_WAIT_POLICY="PASSIVE", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
    MPLCONFIGDIR=str(QA / "mpl"), TMPDIR=str(QA), XDG_CACHE_HOME=str(QA / "cache"),
)
tempfile.tempdir = str(QA)

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, NullLocator

PATHS = {
    "metrics": "analyses/paper_final_experiments/all_experiments_metrics.csv",
    "benchmark": "analyses/paper_final_experiments/table2_standardized_benchmark.json",
    "sensitivity": "analyses/freeze_v2_2_sensitivity/sensitivity_curves.csv",
    "forensics": "analyses/backbone_tail_forensics/backbone_tail_forensics.json",
    "formal": "analyses/freeze_v2_2_sensitivity/FROZEN_FRAMEWORK_SPEC.json",
    "summary": "analyses/paper_final_experiments/all_experiments_metrics.json",
    "table": "analyses/paper_final_experiments/paper_tables.tex",
    "paper_report": "analyses/paper_final_experiments/PAPER_FINAL_SUMMARY_REPORT.md",
    "tail_report": "analyses/backbone_tail_forensics/BACKBONE_TAIL_FORENSICS_REPORT.md",
    "freeze_report": "analyses/freeze_v2_2_sensitivity/FREEZE_VERIFICATION_AND_SENSITIVITY_REPORT.md",
}
DATASETS = ("THEIA_E3", "THEIA_E5")
BACKBONES = ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC")
FROZEN_RULE = "Subgraph_PeakAnchor"
BASE_RULES = ("VMax+KM", "VMaxOnly")
PROTOCOL = "Protocol 1 (train_only)"
ABLATIONS = {
    "Full Framework (Ours)": ("Full\nFramework", FROZEN_RULE),
    "w/o Norm & Cold-Drop": ("w/o Norm\n& Drop", FROZEN_RULE),
    "w/o SemHead": ("w/o\nSemHead", FROZEN_RULE),
    "w/o AsymAttr": ("w/o\nAsymAttr", "Subgraph_PeakAnchor_Raw"),
    "w/o CoSubgraph": ("w/o\nCoSubgraph", "VMaxOnly_AsymAttr"),
}
BENCH_KEYS = {
    "GraphSAGE": "backbone_graphsage_ours", "GATv2": "backbone_gatv2_ours",
    "GraphTransformer": "backbone_graphtransformer_ours", "MSTC": "mstc_ours",
}
RULES = [
    (f"peak_anchor_asym (alpha={alpha:.2f})", f"PA\n{alpha:.2f}")
    for alpha in (.90, .95, 1., 1.05)
] + [(f"RobustPA_VAL_Top{k} (alpha=1.05)", f"RobustPA\nTop{k}") for k in (2, 3)]
METHODS = {
    "Native ORTHRUS": ("main_baseline", "Native_ORTHRUS_seed0", BASE_RULES[1], None),
    "Vanilla MSTC": ("backbone_matrix", "MSTC_Vanilla", BASE_RULES[0], None),
    **{f"{b} + Ours": ("backbone_matrix", f"{b}_Ours", FROZEN_RULE, b)
       for b in ("MSTC", *BACKBONES[:-1])},
}
BLUE, ORANGE, GREEN, PURPLE, VERMILION = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"
COLORS = dict(zip(BACKBONES, (BLUE, GREEN, PURPLE, VERMILION)))
MARKERS = dict(zip(BACKBONES, ("s", "^", "D", "o")))
DS_STYLES = {DATASETS[0]: (BLUE, "o", "-"), DATASETS[1]: (ORANGE, "s", "--")}
MAJOR = ("tp", "fp", "precision", "mcc", "auroc", "auprc")
FIGURES = ("fig2_pareto_efficiency", "fig3_tail_forensics", "fig4_ablation_and_sensitivity")

mpl.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .65, "axes.axisbelow": True,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.facecolor": "white", "figure.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavuserif", "hatch.linewidth": .55,
})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(name):
    return json.loads((ROOT / PATHS[name]).read_text())


def load_csv(name):
    return pd.read_csv(ROOT / PATHS[name], float_precision="round_trip")


def missing(value):
    return bool(pd.isna(value))


def same(a, b, tol=1e-12):
    if missing(a) or missing(b):
        return missing(a) and missing(b)
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def csv_profile(frame, keys):
    return {
        "rows": len(frame), "dtype_by_field": frame.dtypes.astype(str).to_dict(),
        "missing_by_field": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "record_key": list(keys), "duplicate_key_rows": int(frame.duplicated(list(keys)).sum()),
    }


def json_shape(value):
    if isinstance(value, dict):
        return {key: json_shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return {"length": len(value), "example_item_schema": json_shape(value[0]) if value else None}
    return type(value).__name__


def select_index(frame, keys):
    return frame.set_index(keys, verify_integrity=True).to_dict("index")


def row_locations(frame, keys, offset):
    return {tuple(row[k] for k in keys): i + offset for i, row in enumerate(frame.to_dict("records"))}


def pareto(rows):
    active = [r for r in rows if r["pareto_eligible"]]
    for row in active:
        objective = (row["throughput"], row["mcc"], -row["peak_mib"])
        dominators = []
        for other in active:
            candidate = (other["throughput"], other["mcc"], -other["peak_mib"])
            if all(a >= b for a, b in zip(candidate, objective)) and any(
                a > b for a, b in zip(candidate, objective)
            ):
                dominators.append(other["method"])
        row["dominated_by"] = " | ".join(dominators)
        row["pareto_optimal"] = not dominators


def build_data():
    metrics, sensitivity = load_csv("metrics"), load_csv("sensitivity")
    benchmark, forensics, frozen, summary = (
        load_json(key) for key in ("benchmark", "forensics", "formal", "summary")
    )
    report_rows = (line.split("|")[1:-1] for line in (ROOT / PATHS["paper_report"]).read_text().splitlines()
                   if line.startswith("| THEIA_"))
    reported_speedup = {
        cells[0].strip(): float(cells[6].strip().removesuffix("x")) for cells in report_rows
        if len(cells) == 10 and cells[1].strip() == "Ours (MSTC, 12ep)"
    }
    config = frozen["frozen_unified_config"]
    seed = frozen["shared_backbone_and_training"]["seed"]
    model = config["model_source"]
    alpha, hub = config["peak_anchor_alpha"], config["hub_degree_threshold"]
    reg = frozen["end_to_end_regression_verification"]
    mk = ("group", "variant", "dataset", "rule")
    sk = ("model_source", "sweep_param", "param_value", "dataset")
    matching = select_index(metrics, list(mk))
    metric_lines = row_locations(metrics, mk, 2)
    tails = {}
    for i, row in enumerate(forensics["task2_tail_sharpness"]["table1_rows"]):
        d, b = row["dataset"], row["backbone"]
        ratio = row["best_gt_subgraph_peak_over_val_max"]
        count = row["n_gt_candidate_subgraphs"]
        peak = row["best_gt_subgraph_peak"]
        assert (count == 0) == (ratio is None and peak is None)
        if count:
            assert same(ratio, peak / row["val_max_asym"], 1e-6)
        tails[d, b] = {
            **row, "forensics_source": PATHS["forensics"],
            "forensics_pointer": f"/task2_tail_sharpness/table1_rows/{i}",
        }

    cf = {}
    for i, row in enumerate(forensics["task3_counterfactual_gating"]["table2_rows"]):
        for key, values in row["rules"].items():
            cf[row["dataset"], row["backbone"], key] = {
                **values, "forensics_source": PATHS["forensics"],
                "forensics_pointer": f"/task3_counterfactual_gating/table2_rows/{i}/rules/{key}",
            }

    def metric(group, variant, d, rule):
        key = (group, variant, d, rule)
        return {
            **matching[key], "group": group, "variant": variant, "dataset": d, "rule": rule,
            "metrics_source": PATHS["metrics"], "metrics_csv_line": metric_lines[key],
        }

    def source(figure, panel, row, **extra):
        records.append({"figure": figure, "panel": panel, "protocol": PROTOCOL, "seed": seed,
                        **row, **extra})

    records, fig2, ablation, table, ratios = [], {}, {}, {}, {}
    confirmed = {}
    for d in DATASETS:
        letter = "a" if d == DATASETS[0] else "b"
        fig2[d], ablation[d], table[d] = [], [], []
        native = summary["native_orthrus_seed0"][d]["runtime"]
        vanilla = summary["runtimes_all_runs"]["backbone_mstc_vanilla"][d]
        selections = list(METHODS.items())
        group, variant, _, backbone = METHODS["Native ORTHRUS"]
        selections.insert(1, ("Native ORTHRUS", (group, variant, BASE_RULES[0], backbone)))
        for method, (group, variant, rule, backbone) in selections:
            row = metric(group, variant, d, rule)
            key = BENCH_KEYS.get(backbone)
            measure = benchmark["models"].get(key, {}).get(d, {})
            throughput, memory = (measure.get(k) for k in (
                "infer_ev_s", "peak_vram_infer_allocated_mib",
            ))
            old = native if method == "Native ORTHRUS" else vanilla if method == "Vanilla MSTC" else {}
            old_pointer = (f"/native_orthrus_seed0/{d}/runtime" if method == "Native ORTHRUS" else
                           f"/runtimes_all_runs/backbone_mstc_vanilla/{d}" if old else None)
            if measure:
                assert measure["core_mask"] == benchmark["benchmark_spec"]["core_mask"]
                assert measure["pytorch_cuda_alloc_conf"] == benchmark["benchmark_spec"]["pytorch_cuda_alloc_conf"]
            if old:
                assert same(row["infer_ev_s"], old["infer_ev_s"])
                assert same(row["peak_vram_infer_mib"], old["peak_vram_infer_mib"])
            if old:
                throughput, memory = old["infer_ev_s"], old["peak_vram_infer_mib"]
            mcc_missing = missing(row["mcc"])
            fig2[d].append({
                **row, "method": method, "backbone": backbone,
                "throughput": throughput, "peak_mib": memory,
                "benchmark_source": PATHS["benchmark"] if measure else None,
                "benchmark_pointer": f"/models/{key}/{d}" if measure else None,
                "benchmark_infer_events": measure.get("infer_events"),
                "benchmark_infer_seconds": measure.get("infer_sec"),
                "benchmark_infer_reserved_mib": measure.get("peak_vram_infer_reserved_mib"),
                "mcc_display_y": 0.0 if mcc_missing else row["mcc"],
                "mcc_open_marker": mcc_missing,
                "pareto_eligible": bool(measure) and row["tp"] > 0 and not mcc_missing and row["mcc"] > 0,
                "efficiency_scope": ("standardized one-epoch timing" if measure else
                                     "archived six-epoch run" if method == "Native ORTHRUS" else
                                     "archived Vanilla run"),
                "historical_efficiency_source": PATHS["summary"] if old else None,
                "historical_efficiency_pointer": old_pointer,
                "historical_throughput": old.get("infer_ev_s"),
                "historical_peak_infer_mib": old.get("peak_vram_infer_mib"),
            })
        pareto(fig2[d])
        for row in fig2[d]:
            source("Figure 2", letter, row, plotted=True)
        mstc = next(r for r in fig2[d] if r["method"] == "MSTC + Ours")
        same_run = mstc["infer_ev_s"] / native["infer_ev_s"]
        ratios[d] = {
            "mstc_standardized_events_per_s": mstc["throughput"],
            "native_historical_events_per_s": native["infer_ev_s"],
            "cross_source_ratio": mstc["throughput"] / native["infer_ev_s"],
            "archived_run_csv_ratio": same_run,
            "published_speedup": reported_speedup[d],
            "published_speedup_source": PATHS["paper_report"],
            "native_peak_inference_mib": native["peak_vram_infer_mib"],
            "mstc_peak_inference_mib": mstc["peak_mib"],
            "vram_change_fraction": mstc["peak_mib"] / native["peak_vram_infer_mib"] - 1,
        }
        for variant, (label, rule) in ABLATIONS.items():
            row = {**metric("ablation", variant, d, rule), "display_label": label.replace("\n", " ")}
            ablation[d].append(row)
            source("Figure 4", letter, row)
        full = ablation[d][0]
        ours = metric("backbone_matrix", "MSTC_Ours", d, FROZEN_RULE)
        official = reg["protocol1_train_only_metrics"][d]
        checked = (*MAJOR, "recall", "f1")
        centers = sensitivity.loc[(sensitivity.dataset == d) & (sensitivity.model_source == model)
                                  & sensitivity.is_frozen_center].to_dict("records")
        assert len(centers) == 3
        frozen_cf = cf[d, "MSTC", f"peak_anchor_asym (alpha={alpha:.2f})"]
        for k in checked:
            assert same(full[k], official[k]) and same(full[k], ours[k])
            assert all(same(full[k], item[k]) for item in centers)
        for k in ("tp", "fp", "precision", "mcc", "val_50_50_fp"):
            assert same(full[k], frozen_cf[k])
        assert full["val_50_50_fp"] == reg["val_50_50_gate"][f"{d}_val_50_50_fp"]
        confirmed[d] = {**{k: official[k] for k in checked}, "val_50_50_fp": full["val_50_50_fp"]}

        for b in BACKBONES:
            tail = tails[d, b]
            for rule in (*BASE_RULES, FROZEN_RULE):
                ours = rule == FROZEN_RULE
                row = metric("backbone_matrix", f"{b}_{'Ours' if ours else 'Vanilla'}", d, rule)
                row["backbone"] = b
                if ours:
                    assert row["tp"] == tail["table4_tp"] and row["fp"] == tail["table4_fp"]
                    assert same(row["auroc"], tail["table4_auroc"], 1e-6)
                    for k in ("val_p999_asym", "val_max_asym", "best_gt_subgraph_peak",
                              "n_gt_candidate_subgraphs", "best_gt_subgraph_peak_over_val_max",
                              "forensics_source", "forensics_pointer"):
                        row[k] = tail[k]
                    baseline = metric("backbone_matrix", f"{b}_Vanilla", d, BASE_RULES[0])
                    for k in ("mcc", "precision", "auroc", "auprc"):
                        if not missing(row[k]) and not missing(baseline[k]):
                            row[f"delta_{k}"] = row[k] - baseline[k]
                    row["delta_baseline_csv_line"] = baseline["metrics_csv_line"]
                table[d].append(row)
                source("Table 4", letter, row)
            source("Figure 3", "a", tail, rule=FROZEN_RULE, score_channel=config["score_channel"])
            for key, label in RULES:
                source("Figure 3", "b", cf[d, b, key], dataset=d, backbone=b, rule=key,
                       display_label=label.replace("\n", " "), plotted=d == DATASETS[1],
                       exploratory_post_test=True)
    for i, row in enumerate(sensitivity.to_dict("records"), 2):
        param = row["sweep_param"]
        panel = {"hub_degree_threshold": "c", "peak_anchor_alpha": "d"}.get(param)
        source("Figure 4", panel or "supplement", row, sensitivity_source=PATHS["sensitivity"],
               sensitivity_csv_line=i, plotted=row["model_source"] == model and panel is not None)

    hub_df = sensitivity[(sensitivity.model_source == model) &
                         (sensitivity.sweep_param == "hub_degree_threshold")]
    indexed = hub_df.set_index(["dataset", "param_value"])
    hub_values = sorted(hub_df.param_value.unique())
    stable = [all(same(indexed.loc[(d, val), k], indexed.loc[(d, hub), k])
                  for d in DATASETS for k in ("tp", "fp", "mcc")) for val in hub_values]
    lo = hi = hub_values.index(hub)
    while lo > 0 and stable[lo - 1]:
        lo -= 1
    while hi + 1 < len(stable) and stable[hi + 1]:
        hi += 1
    plateau = [int(v) for v in hub_values[lo:hi + 1]]
    config_key = ["model_source", "dataset", "hub_degree_threshold", "bridge_max_deg", "peak_anchor_alpha"]
    configs = sensitivity.drop_duplicates(config_key)
    center_rows = sensitivity[sensitivity.is_frozen_center]
    val_cols = ["val_50_50_fp", "val_50_50_fp_subgraphs"]
    sensitivity_summary = {
        "rows": len(sensitivity),
        "paired_sweep_points": len(sensitivity.drop_duplicates(list(sk[:-1]))),
        "paired_sweep_points_by_model": sensitivity.groupby("model_source").apply(
            lambda group: len(group.drop_duplicates(["sweep_param", "param_value"])),
            include_groups=False).to_dict(),
        "unique_config_dataset_rows": len(configs),
        "unique_configs_across_models": len(configs.drop_duplicates([k for k in config_key if k != "dataset"])),
        "frozen_center_rows": len(center_rows),
        "frozen_center_rows_per_model_dataset": center_rows.groupby(
            ["model_source", "dataset"]).size().reset_index(name="rows").to_dict("records"),
        "val_counts": {k: {str(n): int(c) for n, c in sensitivity[k].value_counts(dropna=False).items()}
                       for k in val_cols},
        "all_zero": bool(sensitivity[val_cols].eq(0).all().all()),
        "frozen_plateau_sampled_thresholds": plateau,
        "stable_over_100_220": all(flag for val, flag in zip(hub_values, stable) if 100 <= val <= 220),
    }
    archived_eff = {f"{r['dataset']}/{r['model']}": r["benchmark_source"]
                    for r in summary["efficiency_rtx4090"]}
    missing_metrics = [
        {"dataset": r.dataset, "group": r.group, "variant": r.variant, "rule": r.rule,
         "fields": [k for k in ("precision", "mcc", "f1") if missing(getattr(r, k))]}
        for r in metrics.itertuples() if any(missing(getattr(r, k)) for k in ("precision", "mcc", "f1"))
    ]
    audit = {
        "inputs_sha256": {path: digest(ROOT / path) for path in PATHS.values()},
        "csv_profiles": {"metrics": csv_profile(metrics, mk), "sensitivity": csv_profile(sensitivity, sk)},
        "json_schemas": {"benchmark": json_shape(benchmark), "forensics": json_shape(forensics)},
        "benchmark_spec": benchmark["benchmark_spec"],
        "paper_summary_efficiency_source_by_method": archived_eff,
        "benchmark_duplicate_in_metrics_json_identical": summary["standardized_table2_benchmark"] == benchmark,
        "keys_and_selection": {
            "figure2": {"metrics": mk, "benchmark": ["model key", "dataset"],
                        "method_identifiers": METHODS, "benchmark_aliases": BENCH_KEYS,
                        "baseline_rules": "Native VMaxOnly in both panels, plus VMax+KM on E3. Vanilla uses the Table 4 VMax+KM reference.",
                        "efficiency_sources": "Native and Vanilla use archived runs. All + Ours points use the standardized timing JSON.",
                        "mcc_na_display": "Open light-gray marker at y=0 with raw MCC left undefined.",
                        "pareto_eligibility": "Standardized timing, defined positive MCC and TP > 0.",
                        "speedup_annotation": "Published Table 2 value. The audit also gives the ratio from unrounded throughput.",
                        "vram_annotation": "Relative change in measured peak inference VRAM vs Native.",
                        "area_points_squared": "0.035 * peak_vram_infer_allocated_mib (circle area, excluding stroke)",
                        "pareto_objectives": {"infer_ev_s": "max", "mcc": "max", "peak_mib": "min"}},
            "figure3a_and_table4_diagnostics": ["dataset", "backbone", FROZEN_RULE],
            "figure3b": {"keys": ["dataset", "backbone", "rules key"], "rules": RULES,
                         "plot_dataset": "THEIA_E5", "analysis": "exploratory post-test"},
            "figure4ab": {"group": "ablation", "variant_to_display_and_rule": ABLATIONS},
            "figure4cd": {"keys": sk, "model_source": model, "score_channel": config["score_channel"],
                          "type_label_smoothing": config["type_label_smoothing"],
                          "frozen_hub": hub, "frozen_alpha": alpha},
            "figure4_score_labels": "MCC is rounded to four decimals in the figure. Raw values and bar heights are retained.",
            "table4": {"group": "backbone_matrix", "rules": [*BASE_RULES, FROZEN_RULE],
                       "delta_reference": BASE_RULES[0],
                       "best_groups": ["dataset", "rule"], "best_fields": list(MAJOR[2:])},
        },
        "identity": {
            "protocol": PROTOCOL, "seed": seed, "frozen_spec_version": frozen["spec_version"],
            "detection_protocol_evidence": "paper_tables.tex, formal specification and the paper summary manifests_audit",
            "detection_manifest_audit": summary["manifests_audit"],
            "benchmark_seed_evidence": "Seed is explicit for detection in paper tables and frozen spec. The standardized timing JSON does not expose a seed field.",
            "benchmark_checkpoint_scope": "One-epoch standardized timing surrogate paired by method and dataset with official detection metrics from the experiment runs.",
        },
        "units_and_fields": {
            "precision_auprc": "unitless fractions in [0,1]",
            "mcc": "unitless coefficient in [-1,1]; archived NaN is undefined",
            "throughput": "infer_ev_s in the standardized timing or the archived baseline runtime",
            "vram": "peak_vram_infer_allocated_mib (standardized) or peak_vram_infer_mib (archived), MiB",
            "node_scores": "AsymAttr node scores (loss_type); val_p999_asym and val_max_asym summarize VAL node scores",
            "candidate_peak": "best_gt_subgraph_peak, largest active-node score across GT-containing candidate subgraphs",
            "gt_node_peak": "max_gt_asym, largest GT node score across TEST; retained separately",
            "gt_subgraphs": "n_gt_candidate_subgraphs, candidates containing at least one GT node before the final alert filter",
            "alert_subgraphs": "final alerted subgraphs from all_experiments_metrics.csv, distinct from GT candidates",
            "sensitivity_val": "val_50_50_fp counts nodes; val_50_50_fp_subgraphs counts subgraphs",
        },
        "anomalies": {
            "archived_missing_detection": missing_metrics,
            "figure2_coverage": {d: [{k: r[k] for k in ("method", "rule", "throughput", "peak_mib",
                                    "efficiency_scope", "mcc_open_marker", "mcc_display_y")}
                                    for r in rows] for d, rows in fig2.items()},
            "figure2_historical_ratios": ratios,
            "figure2_pareto": {d: {r["method"]: {"non_dominated": r["pareto_optimal"],
                                                "dominated_by": r["dominated_by"]}
                                   for r in rows if r["pareto_eligible"]} for d, rows in fig2.items()},
            "table4_undefined_delta": [
                {"dataset": d, "backbone": r["backbone"], "fields": [
                    k for k in ("delta_mcc", "delta_precision") if k not in r]}
                for d, rows in table.items() for r in rows
                if r["rule"] == FROZEN_RULE and "delta_mcc" not in r
            ],
            "zero_gt_candidates": [{"dataset": d, "backbone": b} for (d, b), r in tails.items()
                                   if r["n_gt_candidate_subgraphs"] == 0],
        },
        "full_framework_confirmed": confirmed, "sensitivity": sensitivity_summary,
    }
    assert metrics.precision.dropna().between(0, 1).all()
    assert metrics.auprc.dropna().between(0, 1).all()
    assert metrics.mcc.dropna().between(-1, 1).all()
    return {
        "audit": audit, "records": records, "fig2": fig2, "ablation": ablation, "table": table,
        "tails": tails, "cf": cf, "sensitivity": sensitivity, "model": model, "alpha": alpha, "hub": hub,
    }


def figure(height_mm):
    return plt.figure(figsize=(182 / 25.4, height_mm / 25.4))


def panel(ax, letter, title):
    ax.set_title(r"$\bf{(" + letter + ")}$  " + title, loc="left", pad=5)


def grid(ax):
    ax.grid(axis="y", color="#DDDDDD", linewidth=.45)


def bubble_size(mib):
    """Convert desired circular area in points squared to scatter diameter squared."""
    return .035 * mib * 4 / math.pi


def point_style(row):
    if row["method"] == "Native ORTHRUS":
        return "#4B5563", "P" if row["rule"] == "VMaxOnly" else "X"
    if row["method"] == "Vanilla MSTC":
        return "#787878", "v"
    return COLORS[row["backbone"]], MARKERS[row["backbone"]]


def efficiency_point(ax, row):
    x, y = row["throughput"], row["mcc_display_y"]
    size = bubble_size(row["peak_mib"])
    color, marker = point_style(row)
    if row["mcc_open_marker"]:
        ax.scatter(x, y, s=size, marker="o", facecolor="none", edgecolor="#B4B4B4",
                   linewidth=.9, zorder=4)
        ax.scatter(x, y, s=13, marker=marker, facecolor="none", edgecolor="#9E9E9E",
                   linewidth=.75, zorder=5)
    else:
        highlight = row["method"] == "MSTC + Ours" and row.get("pareto_optimal", False)
        ax.scatter(x, y, s=size, marker="o", facecolor=mpl.colors.to_rgba(color, .25 if highlight else .12),
                   edgecolor=color, linewidth=1.4 if highlight else .75, zorder=3)
        ax.scatter(x, y, s=16 if highlight else 12, marker=marker, color=color, linewidth=0, zorder=5)


def fig2_plot(data):
    fig = figure(105)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.976, bottom=.30, top=.812, wspace=.16)
    ratios = data["audit"]["anomalies"]["figure2_historical_ratios"]
    for i, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        panel(ax, "ab"[i], dataset)
        ax.set_xscale("log")
        ax.set_xlim(500, 500_000)
        ax.set_ylim(-.037, .452)
        ax.set_xticks([500, 1000, 10_000, 100_000, 500_000], ["500", "1k", "10k", "100k", "500k"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(np.arange(0, .41, .1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.axhline(0, linewidth=.55, color="#888888", zorder=1)
        grid(ax)
        if i == 0:
            ax.set_ylabel("MCC")

        rows = data["fig2"][dataset]
        for row in rows:
            efficiency_point(ax, row)
            x, y = row["throughput"], row["mcc_display_y"]
            color, _ = point_style(row)
            if row["method"] == "Native ORTHRUS":
                rule = "VMO" if row["rule"] == "VMaxOnly" else "KM"
                displayed = round(y, 4) + 0.0
                ax.annotate(f"{displayed:.4f} ({rule})", (x, y),
                            xytext=(7, 5 if displayed == 0 else 0), textcoords="offset points",
                            va="center", fontsize=6.3, color=color)
            elif row["method"] == "MSTC + Ours":
                ax.annotate(f"{y:.4f}\n{x / 1000:.1f}k", (x, y), xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7,
                            color=color, weight="bold")

        r = ratios[dataset]
        native, ours = r["native_historical_events_per_s"], r["mstc_standardized_events_per_s"]
        arrow_y = .174
        ax.annotate("", xy=(ours, arrow_y), xytext=(native, arrow_y),
                    arrowprops={"arrowstyle": "-|>", "linestyle": (0, (3, 2)), "lw": .8,
                                "color": VERMILION, "shrinkA": 0, "shrinkB": 0,
                                "mutation_scale": 8})
        ax.annotate(
            f"{r['published_speedup']:.1f}× faster\n{r['vram_change_fraction']:.0%} VRAM".replace("-", "−"),
            (math.sqrt(native * ours), arrow_y), xytext=(0, 3.5), textcoords="offset points",
            ha="center", va="bottom", color=VERMILION, fontsize=7.4, weight="bold",
        )

        near_zero = [row for row in rows if abs(row["mcc_display_y"]) < .001]
        detail = ax.inset_axes([.107, .715, .48, .24])
        detail.set_title("Near-zero MCC (linear inset)", fontsize=6.2, loc="left", pad=2.5)
        detail.axhline(0, color="#999999", linewidth=.55)
        limits = (310_000, 414_000) if i == 0 else (151_000, 295_000)
        detail.set_xlim(*limits)
        detail.set_xticks([330_000, 390_000] if i == 0 else [170_000, 280_000])
        detail.xaxis.set_major_formatter(lambda value, _: f"{value / 1000:.0f}k")
        detail.set_ylim(-.000103, .000034)
        detail.set_yticks([-.0001, 0], [r"$-10^{-4}$", "0"])
        detail.tick_params(axis="both", labelsize=5.6, pad=1.2, length=1.5)
        for tick_label in (*detail.get_xticklabels(), *detail.get_yticklabels()):
            tick_label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": .2})
        for row in near_zero:
            efficiency_point(detail, row)

    legend_items = []
    for label, (_, _, rule, backbone) in METHODS.items():
        color, marker = point_style({"method": label, "rule": rule, "backbone": backbone})
        text = f"{label} (VMO / KM)" if label == "Native ORTHRUS" else label
        handles = [Line2D([], [], marker=marker, linestyle="none", color=color, markersize=4.6)]
        if label == "Native ORTHRUS":
            handles.append(Line2D([], [], marker="X", linestyle="none", color=color, markersize=4.6))
        legend_items.append((tuple(handles) if len(handles) > 1 else handles[0], text))
    handles, labels = zip(*legend_items)
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=.2)},
               loc="upper center", bbox_to_anchor=(.53, .991), ncols=3, handlelength=1.55,
               columnspacing=1.3, handletextpad=.38, labelspacing=.35)
    fig.text(.53, .205, "Inference throughput (events/s, log scale)", ha="center")
    memory = [Line2D([], [], linestyle="none", marker="o", markerfacecolor="#EEEEEE",
                     markeredgecolor="#555555", markeredgewidth=.55, markersize=math.sqrt(bubble_size(n)),
                     label=f"{n:,}") for n in (500, 1000, 2000)]
    leg = fig.legend(handles=memory, title="Peak inference GPU memory (MiB)",
                     loc="upper left", bbox_to_anchor=(.085, .179), ncols=3,
                     columnspacing=.75, handletextpad=.29, borderaxespad=0)
    leg.get_title().set_fontsize(6.7)
    open_handle = Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                         markeredgecolor="#A0A0A0", markersize=5.8,
                         label="Open marker: 0/0 (MCC N/A)")
    fig.legend(handles=[open_handle], loc="upper left", bbox_to_anchor=(.567, .163),
               fontsize=6.7, handletextpad=.4, borderaxespad=0)
    fig.text(.085, .066, "All timings measured on an RTX 4090 under identical CPU core affinity (see Table 2).",
             fontsize=6.3)
    fig.text(.085, .034, "Detection follows Protocol 1 (train_only, seed=0); VMO = VMaxOnly.",
             fontsize=6.3)
    return fig


def fig3_plot(data):
    fig = figure(155)
    ax = fig.add_axes([.101, .595, .87, .307])
    panel(ax, "a", "GT-containing candidate subgraphs")
    offsets = np.array([-.19, .19])
    x = np.arange(len(BACKBONES))
    for i, d in enumerate(DATASETS):
        for center, b in zip(x + offsets[i], BACKBONES):
            r = data["tails"][d, b]
            ratio = r["best_gt_subgraph_peak_over_val_max"]
            p999 = r["val_p999_asym"]
            color = COLORS[b]
            if ratio is not None:
                ax.bar(center, ratio, width=.32, color=mpl.colors.to_rgba(color, .20 if i else .72),
                       edgecolor=color, hatch="////" if i else "", linewidth=.8)
                ax.text(center, ratio - .075, f"p99.9={p999:.2f}",
                        ha="center", va="top", fontsize=6.0,
                        bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none", "pad": .35})
            else:
                ax.text(center, .174, "N/A", ha="center", color=color, fontsize=7, weight="bold")
                ax.text(center, .087, "No GT\nSubgraph", ha="center", va="center", fontsize=6)
                ax.text(center, .280, f"p99.9={p999:.2f}", ha="center", va="bottom", fontsize=6.35)
    ax.axhline(data["alpha"], color=VERMILION, linestyle="--", linewidth=1, zorder=1)
    grid(ax)
    ax.set_xlim(-.54, 3.54)
    ax.set_ylim(0, 1.42)
    ax.set_xticks(x, BACKBONES)
    ax.set_yticks([0, .25, .50, .75, 1.00, 1.25])
    ax.set_ylabel("Candidate peak / " + r"$\mathrm{VAL}_{\max}$")
    ax.legend(handles=[
        Patch(facecolor=".35", edgecolor=".25", label="THEIA_E3"),
        Patch(facecolor=".92", edgecolor=".35", hatch="////", label="THEIA_E5"),
        Line2D([], [], linestyle="--", color=VERMILION, label=f'Frozen Peak-Anchor Gate ({data["alpha"]:.2f})'),
    ], loc="upper left", bbox_to_anchor=(0, 1.30), ncols=3, columnspacing=1.15,
        handlelength=1.65, handletextpad=.55, borderaxespad=0)
    ax.text(.018, .968, "Labels show raw VAL p99.9",
            transform=ax.transAxes, va="top", fontsize=6.7)

    scores = fig.add_axes([.135, .344, .825, .151])
    rows = fig.add_axes([.135, .170, .825, .141], sharex=scores)
    positions = np.arange(len(RULES))
    d = DATASETS[1]
    panel(scores, "b", "THEIA_E5 counterfactual gating analysis")
    for metric, marker, color, ls in (
        ("precision", "o", VERMILION, "-"), ("mcc", "D", BLUE, "--"),
    ):
        values = [data["cf"][d, "MSTC", key][metric] for key, _ in RULES]
        scores.plot(positions, values, marker=marker, linestyle=ls, color=color, linewidth=1.1,
                    markersize=4.0, label=f"MSTC {'Precision' if metric == 'precision' else 'MCC'}")
    scores.set_ylim(0, 1.14)
    scores.set_yticks([0, .5, 1.0])
    scores.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    scores.tick_params(axis="x", bottom=False, labelbottom=False)
    grid(scores)
    scores.legend(loc="upper left", bbox_to_anchor=(.003, 1.01), ncols=2,
                  handlelength=1.6, columnspacing=1.1, frameon=True,
                  facecolor="white", framealpha=1, edgecolor="none")
    scores.set_ylabel("Score")
    name_x = -2.19
    for y, b in zip((3, 2, 1), BACKBONES[:-1]):
        rows.text(name_x, y, f"{b} (TEST TP)", va="center", fontsize=6.8, weight="bold", color=COLORS[b])
        for i, (key, _) in enumerate(RULES):
            r = data["cf"][d, b, key]
            rows.text(i, y, str(r["tp"]), color=COLORS[b], ha="center", va="center", fontsize=7.35)
    cf_e5 = {k: [data["cf"][d, b, k]["val_50_50_fp"] for b in BACKBONES] for k, _ in RULES}
    rows.text(name_x, 0, "VAL 50/50 FP*", va="center", fontsize=7, weight="bold")
    for i, (key, _) in enumerate(RULES):
        vals = cf_e5[key]
        rows.text(i, 0, str(vals[0]) if len(set(vals)) == 1 else "/".join(map(str, vals)),
                  ha="center", va="center", fontsize=7.35)
    rows.set_xlim(-2.27, 5.5)
    rows.set_ylim(-.54, 3.55)
    for y in (.5, 1.5, 2.5, 3.5):
        rows.axhline(y, color="#DDDDDD", linewidth=.45)
    rows.set_yticks([])
    rows.set_xticks(positions, [label for _, label in RULES])
    rows.tick_params(axis="x", length=2, pad=3)
    rows.spines["left"].set_visible(False)
    scores.set_xlim(rows.get_xlim())
    fig.text(.101, .056, "* FP nodes per backbone on the held-out VAL half. RobustPA uses α = 1.05.",
             fontsize=6.6)
    fig.text(.101, .028, "Protocol 1 (train_only), seed=0.", fontsize=6.6)
    return fig


def value_label(value, metric):
    if missing(value):
        return "N/A"
    if metric == "auprc" and 0 < value < .00005:
        return f"{value:.2g}"
    return f"{round(value, 4) + 0.0:.4f}".replace("-", "−")


def fig4_plot(data):
    fig = figure(144)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.099, right=.971, top=.864, bottom=.169, hspace=.67, wspace=.18)
    metric_styles = [("mcc", "MCC", BLUE, ""), ("auprc", "AUPRC", ORANGE, "///")]
    for dataset, ax, letter in zip(DATASETS, axes[0], "ab"):
        panel(ax, letter, f"{dataset} ablation")
        rows = data["ablation"][dataset]
        for i, (metric, label, color, hatch) in enumerate(metric_styles):
            for x, row in enumerate(rows):
                val = row[metric]
                center = x + (-.198 if i == 0 else .198)
                if not missing(val):
                    ax.bar(center, val, width=.35, color=mpl.colors.to_rgba(color, .58 if i == 0 else .22),
                           edgecolor=color, hatch=hatch, linewidth=.65)
                y = max(0, val) if not missing(val) else 0
                close = i == 1 and (missing(row["mcc"]) or abs(row["mcc"] - val) < .027)
                ax.annotate(value_label(val, metric), (center, y), xytext=(0, 10.5 if close else 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=5.7, color="#242424")
        ax.axhline(0, color="#777777", linewidth=.55)
        ax.set_xlim(-.55, 4.55)
        ax.set_ylim(-.025, .438)
        ax.set_yticks(np.arange(0, .41, .1))
        ax.set_xticks(range(len(ABLATIONS)), [label for label, _ in ABLATIONS.values()], fontsize=6.5)
        grid(ax)
        if letter == "a":
            ax.set_ylabel("Score")
        else:
            ax.tick_params(axis="y", labelleft=False)
    fig.legend(handles=[Patch(facecolor=mpl.colors.to_rgba(c, .55 if not h else .22),
                              edgecolor=c, hatch=h, label=label)
                        for _, label, c, h in metric_styles],
               loc="upper center", bbox_to_anchor=(.535, .987), ncols=2, handlelength=1.7)

    sensitivity = data["sensitivity"]
    model = data["model"]
    plateau = data["audit"]["sensitivity"]["frozen_plateau_sampled_thresholds"]
    for ax, letter, param, title, frozen in zip(
        axes[1], "cd", ("hub_degree_threshold", "peak_anchor_alpha"),
        ("Hub degree threshold sensitivity", "Peak-anchor margin sensitivity"), (data["hub"], data["alpha"])
    ):
        panel(ax, letter, title)
        ax.vlines(frozen, 0, .432, color="#555555", linestyle=(0, (2, 2)), linewidth=.8, zorder=1)
        if letter == "c" and len(plateau) > 1:
            ax.axvspan(min(plateau), max(plateau), color="#E5ECE9", zorder=0)
        for d in DATASETS:
            color, marker, ls = DS_STYLES[d]
            rows = sensitivity.loc[(sensitivity.model_source == model) & (sensitivity.dataset == d)
                                   & (sensitivity.sweep_param == param)].sort_values("param_value")
            ax.plot(rows.param_value, rows.mcc, label=d[-2:], color=color, marker=marker,
                    markersize=3.8, linestyle=ls, linewidth=1.05, zorder=3)
            undefined = rows.loc[rows.mcc.isna(), "param_value"]
            if not undefined.empty:
                y = .091 if d.endswith("E3") else .035
                ax.plot(undefined, [y] * len(undefined), linestyle="none", color=color,
                        marker=marker, markerfacecolor="white", markersize=3.5, zorder=3,
                        transform=ax.get_xaxis_transform())
        ax.set_xlabel(r"Hub degree threshold ($\tau_{\mathrm{deg}}$)" if letter == "c"
                      else r"Peak-anchor margin ($\alpha$)")
        ax.set_ylim(-.001 if letter == "c" else -.076, .432)
        ax.set_yticks(np.arange(0, .41, .1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        if letter == "c":
            ax.set_ylabel("MCC")
            ax.set_xticks([80, 150, 200, 250, 300, 400, 500])
            ax.annotate(f"Frozen {frozen}", (frozen, .118), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=6.7)
            if len(plateau) > 1:
                wider = sensitivity.loc[(sensitivity.model_source == model) &
                                        (sensitivity.dataset == DATASETS[0]) &
                                        (sensitivity.sweep_param == param) &
                                        sensitivity.param_value.between(100, 220), "mcc"]
                ax.text(.39, .179,
                        f"Peak plateau: {min(plateau)}–{max(plateau)}\n"
                        f"E3 MCC {wider.min():.4f}–{wider.max():.4f} (100–220)",
                        transform=ax.transAxes, va="top", fontsize=6.25)
        else:
            ax.set_ylabel("MCC")
            ax.set_xticks([1.00, 1.02, 1.05, 1.08, 1.10, 1.15])
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.annotate(f"Frozen margin ({frozen:.2f})", (frozen, .145), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=6.7)
            ax.axhline(0, color="#888888", linewidth=.6, zorder=1)
            ax.text(.023, .063, "MCC N/A", transform=ax.transAxes, va="center", fontsize=6.6)
        grid(ax)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .054),
               ncols=2, handlelength=1.6, columnspacing=1.0)
    sens_summary = data["audit"]["sensitivity"]
    if sens_summary["all_zero"]:
        n = sens_summary["paired_sweep_points"]
        foot = (f"All {n} paired sweep points yield VAL 50/50 FP = 0 across both label-smoothing "
                "settings (0.0 and 0.01) on E3 and E5.")
        fig.text(.53, .040, foot, ha="center", fontsize=6.6)
    fig.text(.53, .015, "Curves show the frozen MSTC framework (Protocol 1, train_only, seed=0).",
             ha="center", fontsize=6.55)
    return fig


def tex_escape(value):
    escapes = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "\\": r"\textbackslash{}"}
    return "".join(escapes.get(c, c) for c in value)


def tex_num(value, digits=4, signed=False):
    if missing(value):
        return "--"
    spec = "+" if signed else ""
    if 0 < abs(value) < .5 * 10**-digits:
        number, exponent = f"{value:{spec}.1e}".split("e")
        return rf"\ensuremath{{{number}\times10^{{{int(exponent)}}}}}"
    return f"{value:{spec}.{digits}f}"


def create_table(data):
    header = [
        "Backbone / variant", "Rule", "TP/FP", "Prec.", "MCC", "AUROC", "AUPRC",
        r"\shortstack{$\Delta$MCC /\\$\Delta$Prec.}",
        r"\shortstack{$\Delta$AUROC /\\$\Delta$AUPRC}",
        r"\shortstack{VAL~50/50\\FP}", r"\shortstack{VAL\\p99.9}",
        r"\shortstack{GT\\subgraphs}", r"\shortstack{GT peak /\\$\mathrm{VAL}_{\max}$}",
    ]
    body = [
        "% Auto-generated from the Protocol 1 metrics CSV and the backbone forensics JSON.",
        "% Requires booktabs. Use this fragment to replace the original Table 4.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-backbone comparison on DARPA THEIA E3 and E5 with shared frozen post-processing parameters for the + Ours variants.}",
        r"\label{tab:backbone_matrix}",
        r"\fontsize{7}{8.4}\selectfont",
        r"\setlength{\tabcolsep}{1.45pt}",
        r"\begin{tabular}{@{}llrrrrrccccrr@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + item + "}" for item in header) + r" \\",
        r"\midrule",
    ]
    for dataset, rows in data["table"].items():
        body.append(r"\multicolumn{13}{@{}l}{\textit{" + tex_escape(dataset) + r"}} \\")
        best = {}
        for rule in (*BASE_RULES, FROZEN_RULE):
            for k in MAJOR[2:]:
                vals = [r[k] for r in rows if r["rule"] == rule and not missing(r[k])]
                best[rule, k] = max(vals, default=None)
        for i, row in enumerate(rows):
            ours = row["rule"] == FROZEN_RULE
            if i and i % 3 == 0:
                body.append(r"\addlinespace[1pt]")
            delta = [tex_num(row.get(f"delta_{k}"), signed=True) for k in (
                "mcc", "precision", "auroc", "auprc",
            )]
            paired_deltas = [
                "--" if delta[j] == delta[j + 1] == "--" else f"{delta[j]}/{delta[j+1]}"
                for j in (0, 2)
            ]
            count = row.get("n_gt_candidate_subgraphs")
            variant = "+ Ours" if ours else "Vanilla"
            metrics = []
            for k in MAJOR[2:]:
                formatted = tex_num(row[k])
                if not missing(row[k]) and row[k] == best[row["rule"], k]:
                    formatted = r"\textbf{" + formatted + "}"
                metrics.append(formatted)
            cells = [
                tex_escape(f"{row['backbone']} ({variant})"),
                "Frozen v2.2" if ours else tex_escape(row["rule"]),
                f"{row['tp']}/{row['fp']}", *metrics, *paired_deltas,
                str(int(row["val_50_50_fp"])) if not missing(row["val_50_50_fp"]) else "--",
                tex_num(row.get("val_p999_asym"), 3),
                str(count) if count is not None else "--",
                tex_num(row.get("best_gt_subgraph_peak_over_val_max"), 3),
            ]
            assert len(cells) == len(header)
            body.append(" & ".join(cells) + r" \\")
        body.append(r"\midrule" if dataset == DATASETS[0] else r"\bottomrule")
    body.extend([
        r"\end{tabular}\par\smallskip",
        r"\begin{minipage}{\linewidth}",
        r"\fontsize{7}{8.4}\selectfont",
        r"Protocol~1 (\texttt{train\_only}), seed=0, type-label smoothing 0.0.",
        r"Bold marks the maximum defined score within each dataset and rule.",
        r"$\Delta$ compares + Ours with the same backbone's Vanilla (VMax+KM).",
        r"VAL 50/50 FP counts false-positive nodes in the held-out VAL half.",
        r"The three rightmost diagnostics apply to + Ours.",
        r"VAL p99.9 and $\mathrm{VAL}_{\max}$ summarize VAL AsymAttr node scores.",
        r"GT subgraphs are candidates containing at least one ground-truth node before final alert filtering.",
        rf"GT peak is the maximum active-node score in these candidates. The frozen peak-anchor rule uses \({data['alpha']:.2f}\times\mathrm{{VAL}}_{{\max}}\).",
        r"An en dash indicates an undefined or inapplicable value.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    (OUT / "table4_enhanced.tex").write_text("\n".join(body) + "\n")


def rectangle_overlap(a, b):
    dx = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx, dy


def renderer_qa(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text().strip():
            bbox = item.get_window_extent(renderer)
            if bbox.width > 0 and bbox.height > 0:
                texts.append((item.get_text(), item.get_fontsize(), bbox))
    canvas = fig.bbox
    outside = [name for name, _, box in texts if
               box.x0 < -.5 or box.y0 < -.5 or box.x1 > canvas.x1 + .5 or box.y1 > canvas.y1 + .5]
    collision = []
    for i, (first, _, a) in enumerate(texts):
        for second, _, b in texts[:i]:
            dx, dy = rectangle_overlap(a, b)
            overlap = dx * dy / min(a.width * a.height, b.width * b.height)
            if overlap >= .10 and min(dx, dy) >= 1.5:
                collision.append([first, second, round(overlap, 3)])
    return {
        "text_items": len(texts), "minimum_font_pt": min(size for _, size, _ in texts),
        "outside": outside, "collisions": collision,
    }


def render(data):
    checks = {}
    for stem, plot in zip(FIGURES, (fig2_plot, fig3_plot, fig4_plot)):
        fig = plot(data)
        checks[stem] = renderer_qa(fig)
        fig.savefig(OUT / f"{stem}.pdf", metadata={"Title": stem.replace("_", " ")})
        fig.savefig(OUT / f"{stem}.png", dpi=300)
        plt.close(fig)
    return checks


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    started = time.perf_counter()
    data = build_data()
    create_table(data)
    source_data = pd.DataFrame(data["records"])
    integer_fields = (
        "metrics_csv_line", "delta_baseline_csv_line", "sensitivity_csv_line",
        "tp", "fp", "tn", "fn", "val_50_50_fp", "val_50_50_fp_subgraphs",
        "alert_subgraphs", "n_alerted_subgraphs", "n_qualifying_subgraphs",
        "n_candidate_subgraphs", "n_gt_candidate_subgraphs", "n_gt_captured_in_subgraphs",
        "hub_degree_threshold", "bridge_max_deg", "benchmark_infer_events",
    )
    source_data = source_data.astype({key: "Int64" for key in integer_fields if key in source_data})
    source_data.to_csv(OUT / "figure_source_data.csv", index=False)
    data["audit"]["renderer_qa"] = render(data)
    data["audit"]["generator_seconds"] = time.perf_counter() - started
    write_json(OUT / "figure_input_audit.json", data["audit"])
    for stem, result in data["audit"]["renderer_qa"].items():
        print(stem, result)


if __name__ == "__main__":
    main()
