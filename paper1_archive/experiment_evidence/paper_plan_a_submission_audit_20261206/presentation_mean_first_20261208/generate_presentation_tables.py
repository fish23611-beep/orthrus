#!/usr/bin/env python3
"""Compile the frozen Plan A presentation tables from archived evaluation results."""

import csv
import json
import math
import os
import pickle
import statistics
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
FROZEN = ROOT / "paper_plan_a_alpha100/plan_a_alpha100_all_tables.json"
MAIN = ROOT / "main_comparison"
UNIFIED = MAIN / "final_unified_comparison.json"
BASELINES = MAIN / "main_comparison_baselines_metrics.json"
FORENSICS = MAIN / "local_seeds/mstc_3seed_gating_forensics.json"
ARTIFACTS = ROOT / "artifacts"
DATASETS = {"THEIA_E3": (699295, 118), "THEIA_E5": (747452, 69)}
LOCAL_METHODS = {
    "ORTHRUS": ("group_a_local_3seed", "Native_ORTHRUS (VMO)", "A"),
    "VELOX": ("group_a_local_3seed", "VELOX", "A"),
    "ProvFusion (Group B FP32)": (
        "group_b_cross_paradigm_or_non_zero_leak", "ProvFusion (Native FP32, train_only)", "B",
    ),
    "MSTC-PIDS (Ours)": ("group_a_local_3seed", "MSTC-PIDS (Ours, alpha=1.00)", "A"),
}
METRICS = ("TP", "FP", "TN", "FN", "Precision", "Recall", "F1", "MCC", "AUROC", "AUPRC", "ADP")
ALIASES = {"Precision": "prec", "Recall": "rec"}
PT = ("TP", "FP", "TN", "FN")
SEED_FIELDS = ("Dataset", "Method", "Seed", *METRICS)
QA_FIELDS = ("Check", "Dataset", "Method", "Seed", "Metric", "Actual", "Reference",
             "Delta", "Status", "Source", "Note")
NO_VALUE = "—"
MAIN_TITLE = "Table 2. Main node-level detection comparison for Plan A (Protocol 1, α = 1.00)."
S1_TITLE = "Table S1. All 24 local seed-level results for Plan A (Protocol 1, α = 1.00)."
S2_TITLE = "Table S2. Best seed by node-level MCC for each local method and dataset."
SCOPE = (
    "The shared local TEST UUID universe contains 699,295 nodes and 118 ground-truth positives "
    "for THEIA_E3, and 747,452 nodes and 69 ground-truth positives for THEIA_E5."
)
MAIN_NOTES = [
    SCOPE,
    "Local rows show the arithmetic mean ± sample SD over seeds 0, 1, and 2 (ddof = 1). "
    "All seeds enter the aggregate. Undefined seed-level Precision, F1, and MCC follow the frozen "
    "zero-substitution convention for aggregation. Table S1 shows the archived undefined entries.",
    "Group A contains the local training-only comparisons. ProvFusion is the native FP32, training-only "
    "cross-paradigm comparison in Group B. MSTC-PIDS recorded zero held-out VAL 50/50 false positives "
    "for each of its six runs.",
    "† Bilot et al. (KDD 2026), PIDSMaker Table 1, reports best-of-five runs on its published benchmark. "
    "FP values marked k retain the published precision. * denotes F1 derived in the frozen comparison "
    "from the published counts. — denotes an unavailable literature entry.",
    "‡ Jiang et al. (USENIX Security 2025), ORTHRUS Table 1, reports a single ORTHRUS-ano result per "
    "dataset using full-corpus Word2Vec and test-time K-means.",
]
S1_NOTES = [
    SCOPE,
    "— denotes an archived undefined value. The baseline evaluators' reported zeros are preserved.",
    "AUROC, AUPRC, and attack detection percentage (ADP) follow the frozen evaluations. ADP uses "
    "label-free score ordering with deterministic ties.",
]
S2_NOTES = [
    "Highest unrounded MCC wins among defined values. Exact ties for the highest MCC go to the "
    "lowest numeric seed ID. Table S1 gives the full set of runs."
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_key(metric, row):
    return metric.lower() if metric.lower() in row else ALIASES.get(metric, metric.lower())


def qa(check, dataset="", method="", seed="", metric="", actual=None, ref=None,
       source="", note="", status=None):
    numeric = type(actual) in (int, float) and type(ref) in (int, float)
    same = actual == ref or (numeric and math.isclose(actual, ref, rel_tol=1e-12, abs_tol=1e-13))
    return dict(zip(QA_FIELDS, (check, dataset, method, seed, metric, actual, ref,
                                actual - ref if numeric else None,
                                status or ("一致" if same else "差异"), str(source), note)))


def confusion(tp, fp, n, positives):
    return {"TP": tp, "FP": fp, "TN": n - positives - fp, "FN": positives - tp}


def derived_metrics(counts):
    tp, fp, tn, fn = (counts[key] for key in PT)
    product = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return {
        "Precision": tp / (tp + fp) if tp + fp else None,
        "Recall": tp / (tp + fn) if tp + fn else None,
        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "MCC": (tp * tn - fp * fn) / math.sqrt(product) if product else None,
    }


def reference_uuids(dataset):
    config_dir = (
        ARTIFACTS / f"u4090_{dataset[-2:].lower()}/graph_construction/{dataset}/build_graphs"
        / "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    )
    compact = ARTIFACTS / "mstc_phase2_1_v1/features_cache" / dataset / "compact_test.npz"
    with np.load(compact) as data:
        node_ids = np.unique(np.concatenate((data["src"], data["dst"])))
    with (config_dir / "node_id_to_uuid.pkl").open("rb") as stream:
        id_to_uuid = pickle.load(stream)
    with (config_dir / "ground_truth_nodes.pkl").open("rb") as stream:
        gt_ids = pickle.load(stream)
    uuid_scope = {str(id_to_uuid[int(node)]) for node in node_ids}
    uuid_gt = {str(id_to_uuid[int(node)]) for node in gt_ids if int(node) in id_to_uuid}
    return uuid_scope, uuid_scope & uuid_gt, f"{compact}; {config_dir}"


def count_export(export, scope, gt):
    with np.load(export, allow_pickle=True) as data:
        uuids = [str(uuid) for uuid in data["node_uuid"]]
        positives = {uuid for uuid, label in zip(uuids, data["pred_binary"]) if int(label) == 1}
    matched = scope & set(uuids)
    tp = len(positives & gt)
    fp = len(positives & (scope - gt))
    return confusion(tp, fp, len(scope), len(gt)), len(matched), len(set(uuids)), len(uuids)


def tex_text(value):
    mapping = {
        "α": r"$\alpha$", "†": r"\textsuperscript{\dag}", "‡": r"\textsuperscript{\ddag}",
        "—": "---", "±": r"\ensuremath{\pm}", "%": r"\%", "_": r"\_",
        "&": r"\&", "#": r"\#", "$": r"\$", "*": r"\textsuperscript{*}",
    }
    return "".join(mapping.get(char, char) for char in str(value))


def display_seed(value, metric):
    if value is None:
        return NO_VALUE
    if metric in PT:
        return str(value)
    if 0 < abs(value) < 0.00005:
        return f"{value:.4g}"
    return f"{value:.4f}"


def md_table(fields, rows):
    as_markdown = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join((as_markdown(fields), as_markdown("---" for _ in fields),
                      *(as_markdown(row) for row in rows)))


def latex_main_row(row):
    method, group, *values = row
    group = {
        "A / Literature, best of 5": "A / Best of 5",
        "B / Literature, single result": "B / Single result",
        "A / Local, mean ± SD": "A / Local",
        "B / Local, mean ± SD": "B / Local",
    }[group]
    cells = [tex_text(method), tex_text(group)]
    for value in values:
        if isinstance(value, str) and " ± " in value:
            mean, sd = value.split(" ± ")
            cells.append(r"\shortstack[r]{" + mean + r" \\ $\pm$ " + sd + "}")
        else:
            cells.append(tex_text(value))
    return " & ".join(cells) + r" \\"


def write_presentations(name, title, panels, notes, latex=True):
    md = [f"# {title}\n"]
    is_main = name == "Table2_Main_Mean_SD"
    tex = [
        "% Preamble: \\usepackage{booktabs,graphicx}",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{tex_text(title.split('. ', 1)[1])}}}",
        f"\\label{{tab:{name.lower().replace('_', '-')}}}",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\small",
    ]
    for dataset, (fields, rows) in panels.items():
        md.extend((f"## {dataset}\n", md_table(fields, rows), ""))
        layout = "l" * (len(fields) - len(METRICS)) + "r" * len(METRICS)
        tex.extend((r"\textbf{" + tex_text(dataset) + r"}\par\smallskip",
                    r"\resizebox{\textwidth}{!}{%",
                    r"\begin{tabular}{" + layout + "}", r"\toprule",
                    " & ".join(map(tex_text, fields)) + r" \\", r"\midrule"))
        for row in rows:
            if row[0] == "ORTHRUS" and is_main:
                tex.append(r"\midrule")
            tex.append(latex_main_row(row) if is_main else " & ".join(map(tex_text, row)) + r" \\")
            if is_main and "Local" in row[1]:
                tex.append(r"\addlinespace[1.25pt]")
        tex.extend((r"\bottomrule", r"\end{tabular}%", "}", r"\par\smallskip"))
    md.extend(f"- {note}" for note in notes)
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if latex:
        tex.extend((r"\begin{minipage}{\textwidth}", r"\footnotesize",
                    " ".join(map(tex_text, notes)), r"\end{minipage}", r"\end{table*}"))
        (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main():
    frozen = read_json(FROZEN)
    unified = read_json(UNIFIED)
    baselines = read_json(BASELINES)
    forensics = read_json(FORENSICS)
    checks = []
    seed_rows, best_rows, summary_rows = [], [], []
    panels, s1_panels, s2_panels = {}, {}, {}
    for dataset, (n, gt_count) in DATASETS.items():
        scope, positive_uuids, reference_source = reference_uuids(dataset)
        checks.extend([
            qa("冻结 UUID 范围", dataset, metric="TEST nodes", actual=len(scope), ref=n,
               source=reference_source),
            qa("冻结 UUID 范围", dataset, metric="TEST GT", actual=len(positive_uuids),
               ref=gt_count, source=reference_source),
        ])
        ds = frozen["table1_main_comparison"][dataset]
        main_panel = []
        for lit in ds["group_a_literature_pidsmaker"]:
            values = {
                "TP": lit["tp_best"], "FP": lit["fp_best_display"],
                "Precision": f"{lit['prec_best']:.2f}", "Recall": f"{lit['rec_best']:.2f}",
                "F1": lit["f1_derived"], "MCC": lit["mcc_best"], "ADP": f"{lit['adp_best']:.2f}",
            }
            main_panel.append([lit["method"], "A / Literature, best of 5",
                               *(values.get(m, NO_VALUE) for m in METRICS)])
            summary_rows.append(literature_row(dataset, lit["method"], "A", "Best of 5",
                                               lit["source"], values))
        paper = ds["group_b_cross_paradigm_or_non_zero_leak"]["ORTHRUS-ano (Paper)"]
        values = {"TP": paper["tp"], "FP": paper["fp"],
                  "Precision": f"{paper['prec']:.2f}", "MCC": f"{paper['mcc']:.2f}"}
        main_panel.append([paper["method"], "B / Literature, single result",
                           *(values.get(m, NO_VALUE) for m in METRICS)])
        summary_rows.append(literature_row(dataset, paper["method"], "B", "Single result",
                                           paper["source"], values))

        for method, (group_key, name, group) in LOCAL_METHODS.items():
            entry = ds[group_key][name]
            is_mstc = method == "MSTC-PIDS (Ours)"
            official = f"{FROZEN}#/table1_main_comparison/{dataset}/{group_key}/{name}"
            seeds = entry["per_seed" if is_mstc else "seeds"]
            checks.append(qa("种子完整且唯一", dataset, method, actual=sorted(r["seed"] for r in seeds),
                             ref=[0, 1, 2], source=official))
            rows = []
            for raw in sorted(seeds, key=lambda result: result["seed"]):
                seed = raw["seed"]
                at_seed = f"{official} / seed={seed}"
                counts = confusion(raw["tp"], raw["fp"], n, gt_count)
                independent, source = independent_result(
                    dataset, method, seed, raw, baselines, forensics, scope, positive_uuids, checks
                )
                for metric in PT:
                    key = metric.lower()
                    reported = raw.get(key, independent.get(metric_key(metric, independent)))
                    checks.append(qa("逐种子混淆矩阵", dataset, method, seed, metric,
                                     counts[metric], reported, f"{at_seed}; {source}"))
                classification = derived_metrics(counts)
                values = dict(counts)
                for metric, computed in classification.items():
                    recorded = raw[metric_key(metric, raw)]
                    is_undefined = recorded is None
                    display_value = None if is_undefined else (0.0 if computed is None else computed)
                    values[metric] = display_value
                    note = ""
                    if is_undefined:
                        note = "冻结归档标为未定义，逐种子保留，汇总按 0。当 F1 代数式等于 0 时仍保留原记录。"
                    elif computed is None:
                        note = "分母为 0 时，该基线评估器约定输出 0。"
                    checks.append(qa("逐种子混淆矩阵推导", dataset, method, seed, metric,
                                     display_value, recorded, at_seed, note))
                for metric in ("AUROC", "AUPRC", "ADP"):
                    values[metric] = raw[metric.lower()]
                for metric in METRICS:
                    key = metric_key(metric, independent)
                    if key not in independent:
                        continue
                    observed, previous = values[metric], independent[key]
                    status, note = None, ""
                    if observed is None and previous == 0:
                        status, note = "口径差异", "正式归档保留未定义，较早评估在逐种子阶段填 0。"
                    if is_mstc and metric == "ADP":
                        status, note = (
                            "口径差异",
                            "历史法证采用 node_id 升序，正式归档采用 UUID 升序。采用正式归档值。",
                        )
                    checks.append(qa("交叉归档", dataset, method, seed, metric, observed,
                                     previous, f"{at_seed}; {source}", note, status))

                if not is_mstc:
                    independent_unified = next(
                        run for run in unified["datasets"][dataset][
                            "ProvFusion" if method.startswith("ProvFusion") else name
                        ]["seeds"] if run["seed"] == seed
                    )
                    for metric in ("TP", "FP", "AUROC", "AUPRC", "ADP"):
                        checks.append(qa("统一基线归档", dataset, method, seed, metric,
                                         values[metric], independent_unified[metric.lower()],
                                         f"{at_seed}; {UNIFIED}"))
                else:
                    checks.append(qa("验证集锚点归档核对", dataset, method, seed, "tau_high",
                                     round(raw["tau_high"], 6), independent["tau_full"], source,
                                     "历史法证阈值只存到小数点后 6 位。"))
                    checks.append(qa("既有 VAL 50/50 记录", dataset, method, seed, "FP",
                                     raw["val_50_50_fp"], independent["val_50_50_fp"], source))
                rows.append({"Dataset": dataset, "Method": method, "Seed": seed, **values})
            seed_rows.extend(rows)
            aggregate = {}
            for metric in METRICS:
                values = [row[metric] if row[metric] is not None else 0.0 for row in rows]
                mean, sd = statistics.mean(values), statistics.stdev(values)
                aggregate[metric] = mean, sd
                key = metric_key(metric, entry["aggregate"])
                archived = entry["aggregate"].get(key)
                if archived is not None:
                    for stat, value, ref_key in (("Mean", mean, "mean"), ("SD", sd, "std")):
                        checks.append(qa("三种子汇总", dataset, method, metric=f"{metric} {stat}",
                                         actual=value, ref=archived[ref_key], source=official))
                else:
                    # All runs share fixed positives/negatives, so FN/TN are affine in TP/FP.
                    partner, fixed = ("TP", gt_count) if metric == "FN" else ("FP", n - gt_count)
                    mean_ref, sd_ref = aggregate[partner]
                    for stat, value, ref in (("Mean", mean, fixed - mean_ref), ("SD", sd, sd_ref)):
                        checks.append(qa("三种子汇总", dataset, method, metric=f"{metric} {stat}",
                                         actual=value, ref=ref, source=official,
                                         note="冻结聚合未单列该指标，利用共同分母与 TP/FP 的仿射关系独立核对。"))
            main_panel.append([
                method, f"{group} / Local, mean ± SD",
                *(f"{mean:.{2 if metric in PT else 4}f} ± {sd:.{2 if metric in PT else 4}f}"
                  for metric, (mean, sd) in aggregate.items()),
            ])
            summary_rows.append({
                "Dataset": dataset, "Method": method, "Group": group, "Data Origin": "Local",
                "Statistic": "3-seed mean and sample SD", "N": 3, "Source": official,
                **{f"{metric} {stat}": value for metric, pair in aggregate.items()
                   for stat, value in zip(("Mean", "SD"), pair)},
            })
            best = max((row for row in rows if row["MCC"] is not None),
                       key=lambda row: (row["MCC"], -row["Seed"]))
            tied = [row["Seed"] for row in rows if row["MCC"] == best["MCC"]]
            best_rows.append({**best, "Top-MCC Tie Seeds": ", ".join(map(str, tied)) if len(tied) > 1 else ""})
            checks.append(qa("最优种子", dataset, method, metric="Seed", actual=best["Seed"],
                             ref=entry["best_seed"]["seed"], source=official))
            checks.append(qa("最优种子", dataset, method, best["Seed"], "MCC", best["MCC"],
                             entry["best_seed"]["mcc"], official))
            tie_groups = {}
            for row in rows:
                if row["MCC"] is not None:
                    tie_groups.setdefault(row["MCC"], []).append(row["Seed"])
            reported_ties = [f"{value!r}: {ids}" for value, ids in tie_groups.items() if len(ids) > 1]
            checks.append(qa("MCC 并列检查", dataset, method, metric="Exact ties",
                             actual="; ".join(reported_ties) or "无", status="已记录", source=official,
                             note="精确比较，最高 MCC 并列时取种子编号最小者。"))
            if is_mstc:
                regression_checks(dataset, method, aggregate, best, checks)

        panels[dataset] = (("Method", "Group / statistic", *METRICS), main_panel)
        for panels_by_ds, selected, include_ties in (
            (s1_panels, seed_rows, False), (s2_panels, best_rows, True),
        ):
            # Match the published CSV columns; a tie is also visible in the Best Seed table.
            fields = ("Method", "Seed", *(("Top-MCC Tie Seeds",) if include_ties else ()), *METRICS)
            body = []
            for row in selected:
                if row["Dataset"] == dataset:
                    body.append([row["Method"], row["Seed"],
                                 *([row["Top-MCC Tie Seeds"] or NO_VALUE] if include_ties else []),
                                 *(display_seed(row[m], m) for m in METRICS)])
            panels_by_ds[dataset] = (fields, body)

    identities = {(r["Dataset"], r["Method"], r["Seed"]) for r in seed_rows}
    checks.append(qa("本地实验总数", metric="Rows/unique keys",
                     actual=f"{len(seed_rows)}/{len(identities)}", ref="24/24", source=FROZEN))
    checks.append(qa("主表本地配置", metric="Dataset × Method", actual=len(best_rows),
                     ref=8, source=FROZEN, note="MSTC-PIDS 仅读取精确键 MSTC-PIDS (Ours, alpha=1.00)。"))
    summary_fields = (
        "Dataset", "Method", "Group", "Data Origin", "Statistic", "N", "Source",
        *(f"{m} {stat}" for m in METRICS for stat in ("Mean", "SD", "Reported")),
    )
    write_csv(OUT / "Table2_Main_Mean_SD.csv", summary_fields, summary_rows)
    write_csv(OUT / "TableS1_All_24_Seed_Results.csv", SEED_FIELDS, seed_rows)
    write_csv(OUT / "TableS2_Best_Seed_Results.csv", (*SEED_FIELDS, "Top-MCC Tie Seeds"), best_rows)
    write_presentations("Table2_Main_Mean_SD", MAIN_TITLE, panels, MAIN_NOTES)
    write_presentations("TableS1_All_24_Seed_Results", S1_TITLE, s1_panels, S1_NOTES)
    write_presentations("TableS2_Best_Seed_Results", S2_TITLE, s2_panels, S2_NOTES, latex=False)
    write_csv(OUT / "NUMERIC_VERIFICATION.csv", QA_FIELDS, checks)
    print(f"{len(seed_rows)} seeds, {len(best_rows)} local groups, {len(summary_rows)} main-table rows")
    for row in checks:
        if row["Status"] == "差异":
            print(row)


def literature_row(dataset, method, group, statistic, source, values):
    return {
        "Dataset": dataset, "Method": method, "Group": group, "Data Origin": "Literature",
        "Statistic": statistic, "Source": source,
        **{f"{metric} Reported": value for metric, value in values.items()},
    }


def independent_result(dataset, method, seed, raw, baselines, forensics, scope, gt, checks):
    if method == "MSTC-PIDS (Ours)":
        return (
            forensics["datasets"][dataset]["seeds"][str(seed)]["variants"]["val_max_1.00"],
            f"{FORENSICS}#/datasets/{dataset}/seeds/{seed}/variants/val_max_1.00",
        )
    if method == "ORTHRUS":
        path = MAIN / "local_seeds/native_orthrus" / dataset / f"seed{seed}_summary.json"
        return read_json(path)["metrics"], str(path)
    baseline = baselines["velox"][dataset] if method == "VELOX" else baselines["provfusion"][dataset]["native"]
    result = next(row for row in baseline["seeds"] if row["seed"] == seed)
    path = Path(raw["export_path"])
    counted, matched, unique, length = count_export(path, scope, gt)
    checks.extend([
        qa("原始导出 UUID 对齐", dataset, method, seed, "Shared UUIDs", matched, len(scope), path),
        qa("原始导出 UUID 对齐", dataset, method, seed, "Unique exported UUIDs", unique, length, path),
    ])
    for metric, value in counted.items():
        expected = confusion(raw["tp"], raw["fp"], len(scope), len(gt))[metric]
        checks.append(qa("原始导出归档计数", dataset, method, seed, metric, value, expected, path))
    return {"tn": counted["TN"], **result}, f"{BASELINES}; {path}"


def regression_checks(dataset, method, aggregate, best, checks):
    targets = {
        "THEIA_E3": (11.6667, 3.0000, 0.2301, 0.1998, 2, 0.3590),
        "THEIA_E5": (1.3333, 8.6667, 0.0802, 0.1390, 0, 0.2408),
    }
    values = (*[aggregate[m][0] for m in ("TP", "FP", "MCC")], aggregate["MCC"][1],
              best["Seed"], best["MCC"])
    names = ("Mean TP", "Mean FP", "Mean MCC", "MCC SD", "Best Seed", "Best MCC")
    for metric, value, target in zip(names, values, targets[dataset]):
        checks.append(qa("任务回归值", dataset, method, metric=metric, actual=round(value, 4),
                         ref=target, source="任务说明", note="检查四位小数，统计使用未舍入值。"))


if __name__ == "__main__":
    main()

