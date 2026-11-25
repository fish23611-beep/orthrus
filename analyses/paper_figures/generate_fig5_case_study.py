#!/usr/bin/env python3
"""Render the two Fig. 5 cases from frozen CPU evaluation artifacts.

Run with the project's Python environment. E3 reuses the paper's CPU
post-processing on archived losses because the summary JSON lacks its full
candidate topology. E5 uses the exported node and edge records and checks the
same TEST events across backbones. The only outputs are the PDF and PNG.
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np


HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parent
STEM = "fig5_case_study_subgraphs"
VAL = r"$\mathrm{VAL}_{\max}$"
ASYM = r"$s_{\mathrm{asym}}$"
TAU = r"$\tau_{\mathrm{ev}}$"
INK = "#19262B"
MUTED = "#536369"
GREEN = "#276A50"
RED = "#A24448"
RULE = "#D5DEDB"


@dataclass(frozen=True)
class Node:
    nid: int
    template: str
    gt: bool
    asym: float
    gamma: float

    @property
    def kind(self):
        return self.template.split(":", 1)[0]

    @property
    def body(self):
        return self.template.split(":", 1)[1]

    @property
    def label(self):
        if self.kind == "subject":
            parts = self.body.split()
            if "-c" in parts:
                index = parts.index("-c")
                return f"{PurePosixPath(parts[index - 1]).name} -c {parts[index + 1]}"
            return PurePosixPath(parts[0]).name
        if self.kind == "netflow":
            host, port = re.fullmatch(r"ip_pub_(\d+_\d+):port_(\d+)",
                                      self.body.split("->")[-1]).groups()
            return f"{host.replace('_', '.')}:{port}"
        path = PurePosixPath(self.body)
        if path.parent.name == "native-messaging-hosts":
            return f"file:…/{path.name}"
        return self.template


@dataclass(frozen=True)
class Event:
    src: int
    dst: int
    relation: str
    raw: float
    index: int

    @property
    def pair(self):
        return frozenset((self.src, self.dst))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_run(rows):
    return {(row["dataset"], row["backbone"]): row for row in rows}


def check(label, observed, expected, tolerance=0):
    if not math.isclose(observed, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: archived {expected}, observed {observed}")


def event(src, dst, index, relation_index, raw, rel2id, edge_reversed):
    relation = rel2id[int(relation_index) + 1]
    # Convert stored information flow to the acting subject → object.
    if relation in edge_reversed:
        src, dst = dst, src
    return Event(int(src), int(dst), relation.removeprefix("EVENT_"), float(raw), int(index))


def read_e3(run, tail, details, spec, source):
    # The archived paper evaluator loads CPU-only arrays and the fitted TRAIN
    # familiarity counts. No model, checkpoint, or database is needed.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ANALYSES / "paper_final_experiments"))
    import evaluate_and_export_paper as paper
    from config import edge_reversed, rel2id

    dataset = run["dataset"]
    graph = paper._load_shared_dataset_graph(dataset)
    run_dir = Path(run["run_dir"])
    losses = paper._load_loss_type_arrays(run_dir, graph)
    head = paper.CoAnomalyDetector(**paper._detector_kwargs_from_spec(spec))
    head.train_template_counts_ = graph["train_template_counts"]
    head.train_events_count_ = graph["train_events_count"]
    head.train_fitted_ = True

    def split_inputs(split):
        inputs = tuple(graph[f"{split}_{key}"] for key in ("src", "dst", "t"))
        return (*inputs, losses[f"{split}_lt"], graph["node_types"], graph[f"{split}_tpls"])

    def split_cache(split):
        return {"uniq_nodes": graph[f"{split}_uniq"], "degrees": graph[f"{split}_deg"]}

    head.fit_val(*split_inputs("val"), split_cache=split_cache("val"))
    output = head.detect(*split_inputs("test"), split_cache=split_cache("test"),
                         return_subgraph_details=True)
    check("E3 event threshold", head.tau_ev_, run["tau_ev"], 5e-7)
    check("E3 VAL max", head.val_max_node_asym_, tail["val_max_asym"], 5e-7)

    alerts = [sg for sg in output["subgraphs"] if sg["alert_primary"]]
    frozen = read_json(source.parent.parent / "freeze_v2_2_sensitivity" / "sensitivity_curves.json")
    archive = frozen["regression_verification"][dataset]["measured"]["alerted_clusters"][0]
    cluster = alerts[archive["rank"] - 1]
    check("E3 selected peak", cluster["max_active_node_score"], archive["max_active_node_score"], 5e-5)
    all_alerted = {nid for sg in alerts for nid in sg["active_nodes"]}
    check("E3 dataset TP", len(all_alerted & graph["gt_nodes"]), run["table4_tp"])
    check("E3 dataset FP", len(all_alerted - graph["gt_nodes"]), run["table4_fp"])

    nodes = {}
    for nid in cluster["active_nodes"]:
        pos = np.searchsorted(output["node_ids"], nid)
        nodes[nid] = Node(nid, graph["test_tpls"][nid], nid in graph["gt_nodes"],
                          float(output["node_asym_max"][pos]), float(output["node_gamma"][pos]))

    src, dst, ticks = (graph[f"test_{key}"] for key in ("src", "dst", "t"))
    rows = np.flatnonzero(
        (ticks >= cluster["start_ts"]) & (ticks <= cluster["end_ts"])
        & np.isin(src, tuple(nodes)) & np.isin(dst, tuple(nodes))
    )
    with np.load(run_dir / "test_eval" / "test_event_scores.npz") as raw:
        relations = raw["edge_type_index"][rows]
    events_by_pair = {}
    events_by_time = {}
    for row, relation in zip(rows, relations):
        record = event(src[row], dst[row], row, relation, losses["test_lt"][row], rel2id, edge_reversed)
        events_by_pair.setdefault(record.pair, []).append(record)
        events_by_time[(int(src[row]), int(dst[row]), int(ticks[row]))] = record
    seeds = {}
    for edge in cluster["top_unique_edges"]:
        pair = frozenset(edge["pair"])
        if pair <= nodes.keys():
            record = events_by_time[(edge["src"], edge["dst"], edge["t"])]
            check("E3 seed event", record.raw, edge["max_raw_score"])
            seeds[pair] = record

    # The peak gtcache process, its triggering file and the native-messaging
    # entry point identify the case by template and relation, independent of IDs.
    peak = max(nodes.values(), key=lambda node: node.asym)
    group = next(node for node in nodes.values() if not node.gt and node.kind == "file"
                 and frozenset((peak.nid, node.nid)) in seeds)
    entry = next(node for node in nodes.values() if node.kind == "file" and node.label.endswith("/pass_mgr"))
    shell = next(node for node in nodes.values() if node.kind == "subject" and "-c" in node.label)
    binary = next(node for node in nodes.values() if node.kind == "file"
                  and frozenset((node.nid, shell.nid)) in seeds)
    peers = [node for node in nodes.values() if node.kind == "subject"
             and frozenset((node.nid, entry.nid)) in seeds]
    firefox = next(node for node in peers if node.gt)
    benign = next(node for node in peers if not node.gt)
    relay = next(node for node in nodes.values() if node.template == firefox.template
                 and frozenset((entry.nid, node.nid)) in events_by_pair
                 and frozenset((binary.nid, node.nid)) in events_by_pair)
    flow = next(node for node in nodes.values() if node.kind == "netflow"
                and frozenset((relay.nid, node.nid)) in seeds)

    def seed(a, b):
        return seeds[frozenset((a.nid, b.nid))]

    def bridge(a, b):
        return max(events_by_pair[frozenset((a.nid, b.nid))], key=lambda x: x.raw)

    comparison = next(row for row in details["best_gt_subgraph"]["all_gt_active_nodes"]
                      if row["node_id"] == peak.nid and row["template"] == peak.template)
    positions = [(firefox, 13, 68), (entry, 50, 68), (benign, 87, 68),
                 (flow, 13, 49), (relay, 50, 49), (binary, 87, 49),
                 (group, 13, 30), (peak, 50, 30), (shell, 87, 30)]
    solid = [seed(firefox, entry), seed(benign, entry), seed(relay, flow),
             seed(shell, binary), seed(peak, group)]
    bridges = [bridge(relay, entry), bridge(relay, binary), bridge(shell, peak)]
    return positions, solid, bridges, peak, archive, comparison, rel2id, edge_reversed


def read_case_events(run, nodes, rel2id, edge_reversed):
    with np.load(Path(run["run_dir"]) / "test_eval" / "test_event_scores.npz") as score:
        src, dst = score["srcnode"], score["dstnode"]
        rows = np.flatnonzero(np.isin(src, tuple(nodes)) & np.isin(dst, tuple(nodes)))
        fields = (src[rows], dst[rows], score["event_index"][rows],
                  score["edge_type_index"][rows], score[run["score_channel"]][rows])
        return [event(*row, rel2id, edge_reversed) for row in zip(*fields)]


def read_e5(run, summary, spec, baseline_runs, tails, source, rel2id, edge_reversed):
    case = summary["best_gt_subgraph"]
    nodes = {n["node_id"]: Node(n["node_id"], n["template"], n["is_gt"], n["asym_max"], n["gamma"])
             for n in case["all_gt_active_nodes"]}
    check("E5 active GT nodes", len(nodes), case["n_active_nodes"])
    boundary = read_json(source.parent.parent / "step1c_boundary_forensics" / "step1c_boundary_stats.json")
    edges = boundary["task_b_e5_ladder"]["sim_attack"]["node_pair_edges"]
    events = read_case_events(run, nodes, rel2id, edge_reversed)
    head = spec["shared_co_anomaly_head_v2_2"]

    def effective(e):
        if not head["edge_familiarity_damping"]:
            return e.raw
        return e.raw * math.sqrt(nodes[e.src].gamma * nodes[e.dst].gamma)

    def template_pair(e):
        return frozenset((nodes[e.src].template, nodes[e.dst].template))

    reps = {}
    for edge in edges:
        pair = frozenset((edge["u"], edge["v"]))
        for end in ("u", "v"):
            n = nodes[edge[end]]
            if (n.template, n.gt) != (edge[f"tpl_{end}"], edge[f"gt_{end}"]):
                raise ValueError(f"E5 archived template or GT mismatch for node {n.nid}")
        best = max((e for e in events if e.pair == pair), key=effective)
        check("E5 effective event score", effective(best), edge["max_edge_eff"], 5e-7)
        reps.setdefault(template_pair(best), []).append(best)
    check("E5 template edges", len(reps), case["n_template_edges"])
    payload, download = (max(repetitions, key=effective) for repetitions in reps.values())
    if nodes[payload.dst].kind != "file":
        payload, download = download, payload
    support = next(e for e in reps[template_pair(download)] if e != download)
    check("E5 payload peak", nodes[payload.src].asym, effective(payload), 5e-7)
    check("E5 C2 attribution", nodes[download.src].asym, effective(download), 5e-7)

    comparisons = []
    for baseline, tail in zip(baseline_runs, tails):
        threshold = baseline["tau_ev"]
        matched = read_case_events(baseline, nodes, rel2id, edge_reversed)
        c2 = next(e for e in matched if (e.index, e.src, e.dst, e.relation)
                  == (download.index, download.src, download.dst, download.relation))
        surviving = [e for e in matched if effective(e) > threshold]
        seed_nodes = {nid for e in surviving for nid in e.pair}
        seed_templates = {template_pair(e) for e in surviving}
        check("E5 single-scale GT seed nodes", len(seed_nodes), tail["gt_in_seed_nodes"])
        if (seed_nodes != payload.pair or len(seed_templates) >= head["min_unique_edges"]
                or tail["n_gt_candidate_subgraphs"] != 0 or effective(c2) >= threshold):
            raise ValueError(f"{baseline['backbone']} no longer matches the E5 case")
        comparisons.append((effective(c2), threshold, len(seed_nodes), len(seed_templates),
                            tail["n_gt_candidate_subgraphs"]))
    return nodes, payload, download, support, tuple(map(effective, (payload, download, support))), comparisons


def label(ax, x, y, value, size=10, *, color=INK, align="center", weight="normal"):
    ax.text(x, y, value, ha=align, va="center", color=color, fontsize=size, weight=weight, zorder=5)


def shape(ax, kind, x, y, gt, w=23, h=10):
    edge, fill = (GREEN, "#EFF7F2") if gt else (RED, "#FCF1F1")
    left, right, bottom, top = x - w / 2, x + w / 2, y - h / 2, y + h / 2
    style = dict(facecolor=fill, edgecolor=edge, linewidth=1.2, zorder=3)
    if kind == "netflow":
        patch = Polygon([(left, y), (x, top), (right, y), (x, bottom)], **style)
    elif kind == "file":
        fold = min(w, h) * 0.26
        patch = Polygon([(left, bottom), (right, bottom), (right, top - fold),
                         (right - fold, top), (left, top)], **style)
        ax.plot([right - fold, right - fold, right], [top, top - fold, top - fold],
                color=edge, lw=0.85, zorder=4)
    else:
        patch = FancyBboxPatch((left, bottom), w, h,
                               boxstyle=f"round,pad=0,rounding_size={min(w, h) * 0.24}", **style)
    ax.add_patch(patch)


def draw_node(ax, node, x, y, size):
    w, h = size
    shape(ax, node.kind, x, y, node.gt, w, h)
    name_size = {"file": 8.8, "netflow": 9.0, "subject": 9.5}[node.kind]
    label(ax, x - (0.35 if node.kind == "file" else 0), y + (1.35 if node.kind == "file" else 1.25),
          node.label, name_size, weight="semibold")
    label(ax, x, y - (2.30 if node.kind == "file" else 1.85), str(node.nid), 9, color=MUTED)


def draw_arrow(ax, p, q, *, dashed=False):
    patch = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, shrinkA=0, shrinkB=0,
                            color="#74847D" if dashed else GREEN, linewidth=1.05,
                            linestyle=(0, (2.5, 2.1)) if dashed else "solid", zorder=2)
    ax.add_patch(patch)


def draw_event(ax, event_row, layout, dashed=False):
    x0, y0, w0, h0 = layout[event_row.src]
    x1, y1, w1, h1 = layout[event_row.dst]
    if y0 == y1:
        sign = 1 if x1 > x0 else -1
        draw_arrow(ax, (x0 + sign * (w0 / 2 + 0.65), y0),
                   (x1 - sign * (w1 / 2 + 0.65), y1), dashed=dashed)
        label(ax, (x0 + x1) / 2, y0 + 3.15, event_row.relation, 7.1, color=MUTED)
    else:
        sign = 1 if y1 > y0 else -1
        draw_arrow(ax, (x0, y0 + sign * (h0 / 2 + 0.65)),
                   (x1, y1 - sign * (h1 / 2 + 0.65)), dashed=dashed)
        label(ax, x0 + 2, (y0 + y1) / 2, event_row.relation, 7.1, color=MUTED, align="left")


def heading(ax, panel, title, run):
    tp, fp = run["table4_tp"], run["table4_fp"]
    label(ax, 0, 100, f"({panel})  {run['dataset']}", 14, align="left", weight="bold")
    label(ax, 0, 91.5, title, 12.6, align="left", weight="semibold")
    label(ax, 0, 83.3, f"MSTC precision = {tp / (tp + fp):.1%}   ·   {tp} TP / {fp} FP",
          10.7, align="left", color=GREEN, weight="semibold")
    ax.plot([0, 100], [78.3, 78.3], color=RULE, lw=0.8)


def panel_e3(ax, run, tail, alpha, data):
    heading(ax, "a", "Attack Micro-Subgraph Attribution", run)
    positions, seeds, bridges, peak, cluster, comparison, *_ = data
    layout = {n.nid: (x, y, 24 if n.kind == "netflow" else 23,
                      15.5 if n.kind == "netflow" else 10.8) for n, x, y in positions}
    for record in seeds:
        draw_event(ax, record, layout)
    for record in bridges:
        draw_event(ax, record, layout, dashed=True)
    for node, x, y in positions:
        draw_node(ax, node, x, y, layout[node.nid][2:])
    label(ax, 50, 19.5, f"{ASYM} = {peak.asym:.2f}  ({peak.asym / tail['val_max_asym']:.3f}× {VAL} > {alpha:.2f}× {VAL})",
          11, color=GREEN, weight="semibold")
    label(ax, 0, 10, f"Excerpt from the gtcache alert ({cluster['tp']} GT / {cluster['fp']} benign active nodes)",
          9.1, color=MUTED, align="left")
    label(ax, 0, 4.3, f"GraphTransformer at the same node: {comparison['asym_max']:.2f}  "
          f"({comparison['ratio_to_val_max']:.3f}× {VAL})", 9.1, color=MUTED, align="left")


def panel_e5(ax, run, tail, data):
    heading(ax, "b", "Attack Micro-Subgraph & Multi-Scale Advantage", run)
    nodes, payload, c2, support, (payload_score, c2_score, support_score), baselines = data
    payload_y, c2_y = 68, 42.2
    positions = {}
    for record, title, score_text, y in [
        (payload, f"Payload execution  ·  {payload.relation}",
         f"{payload_score:.2f} = {payload_score / tail['val_max_asym']:.3f}× {VAL}", payload_y),
        (c2, f"Secondary C2  ·  {c2.relation}",
         f"{c2_score:.2f} > {TAU} = {run['tau_ev']:.2f}", c2_y),
    ]:
        positions[record.src], positions[record.dst] = (14, y), (86, y)
        draw_node(ax, nodes[record.src], 14, y, (24, 10.8))
        target = nodes[record.dst]
        draw_node(ax, target, 86, y, (26, 15.5 if target.kind == "netflow" else 10.8))
        draw_arrow(ax, (27, y), (72, y))
        label(ax, 49.5, y + 4.15, title, 9.2, weight="semibold")
        label(ax, 49.5, y - 4.65, score_text, 10.8, color=GREEN, weight="semibold")
    # The second RECVFROM event shares the C2 template pair and joins the two rows.
    x0, y0 = positions[support.src]
    x1, y1 = positions[support.dst]
    start = (x0 + 10.4, y0 - 5.7)
    end = (x1 - 7.1, y1 + 4.45)
    draw_arrow(ax, start, end)
    angle = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    ax.text(43.5, 53.4, f"{support.relation}  ·  {support_score:.2f} > {TAU}",
            ha="center", va="center", fontsize=8, color=GREEN, zorder=5,
            rotation=angle, rotation_mode="anchor", transform_rotates_text=True)
    ax.add_patch(FancyBboxPatch(
        (5, 2.2), 90, 23.7, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#F5F7F7", edgecolor="#AEBAB8", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1))
    label(ax, 50, 20.5, f"Single-scale GNNs smooth the C2 event below {TAU}", 10.3, weight="semibold")
    comparisons = []
    for name, (score, threshold, _, _, _) in zip(("GraphSAGE", "GraphTransformer"), baselines):
        comparisons.append(f"{name}  {score:.2f} < {threshold:.2f}")
    label(ax, 50, 13.8, "   ·   ".join(comparisons), 9.7, color=MUTED)
    _, _, n_nodes, n_edges, n_subgraphs = baselines[0]
    label(ax, 50, 7.4, f"{n_nodes} GT seed nodes / {n_edges} template edge  →  {n_subgraphs} GT subgraphs",
          10, color=INK)


def draw_legend(fig):
    ax = fig.add_axes([0.036, 0.025, 0.928, 0.085], xlim=(0, 100), ylim=(0, 10))
    ax.axis("off")
    ax.plot([0, 100], [9.8, 9.8], color=RULE, lw=0.8)
    for x, kind, gt, name in [
        (1.4, "subject", True, "Process / subject"), (18.7, "file", True, "File"),
        (27.6, "netflow", True, "Netflow"), (39.4, "subject", False, "Benign neighbor"),
    ]:
        shape(ax, kind, x, 4.8, gt, 2.5, 3.5)
        label(ax, x + 2.2, 4.8, name, 9.2, align="left")
    label(ax, 57.3, 4.8, "Green = GT", 9.2, color=GREEN, align="left")
    draw_arrow(ax, (68.1, 4.8), (71.5, 4.8))
    label(ax, 72.5, 4.8, "Seed event", 9.2, align="left")
    draw_arrow(ax, (83.0, 4.8), (86.4, 4.8), dashed=True)
    label(ax, 87.4, 4.8, "Bridge event", 9.2, align="left")


def make_figure(runs, tails, alpha, e3_data, e5_data):
    e3, e5 = ("THEIA_E3", "MSTC"), ("THEIA_E5", "MSTC")
    fig = plt.figure(figsize=(11.9, 5.3), facecolor="white")
    left = fig.add_axes([0.036, 0.125, 0.444, 0.815], xlim=(0, 100), ylim=(0, 103))
    right = fig.add_axes([0.520, 0.125, 0.444, 0.815], xlim=(0, 100), ylim=(0, 103))
    for ax in (left, right):
        ax.axis("off")
    panel_e3(left, runs[e3], tails[e3], alpha, e3_data)
    panel_e5(right, runs[e5], tails[e5], e5_data)
    draw_legend(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forensics", type=Path,
                        default=ANALYSES / "backbone_tail_forensics" / "backbone_tail_forensics.json")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    evidence = read_json(args.forensics)
    runs = by_run(evidence["task1_pipeline_audit"]["runs"])
    summary = evidence["task2_tail_sharpness"]
    tails = by_run(summary["table1_rows"])
    details = by_run(summary["gt_details"])
    spec = read_json(Path(evidence["meta"]["formal_spec_path"]))
    e3, e5 = ("THEIA_E3", "MSTC"), ("THEIA_E5", "MSTC")
    models = [("THEIA_E5", name) for name in ("GraphSAGE", "GraphTransformer")]
    e3_data = read_e3(runs[e3], tails[e3], details["THEIA_E3", "GraphTransformer"], spec, args.forensics)
    e5_data = read_e5(runs[e5], details[e5], spec, [runs[key] for key in models],
                      [tails[key] for key in models], args.forensics, *e3_data[-2:])

    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                               "mathtext.fontset": "dejavusans"})
    fig = make_figure(runs, tails, spec["shared_co_anomaly_head_v2_2"]["peak_anchor_alpha"], e3_data, e5_data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / f"{STEM}.pdf")
    fig.savefig(args.out_dir / f"{STEM}.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
