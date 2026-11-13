#!/usr/bin/env python3
"""P5-17 合成正常图 CPU 验收；不读取数据集、不调用 CUDA、不进行正式 TEST。"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
from torch_geometric.data import TemporalData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import get_yml_cfg
from data_utils import save_model, load_training_checkpoint
from factory import build_model
from mstc.experiment_utils import peak_cpu_memory_mb
from mstc.node_evaluation import get_mstc_node_predictions
from mstc.rcd_scoring import run_dual_calibration


def configuration(output, mode="aux", small=True):
    filename = "ablation_no_time.yml" if mode == "legacy_no_time" else f"mstc_rcd_{mode}.yml"
    args = SimpleNamespace(dataset="THEIA_E3", model="orthrus", config=str(ROOT / "config/experiments" / filename),
                           cpu=True, from_weights=False, seed=17, skip_tracing=True,
                           artifact_root=str(output), resume_checkpoint=None, inference_checkpoint=None)
    with redirect_stdout(io.StringIO()):
        cfg = get_yml_cfg(args)
    cfg.defrost()
    if small:
        cfg.detection.gnn_training.node_hid_dim = 8
        cfg.detection.gnn_training.node_out_dim = 8
        cfg.detection.gnn_training.encoder.temporal_dim = 8
        cfg.detection.gnn_training.encoder.graph_attention.num_heads = 2
    cfg.detection.gnn_training.encoder.graph_attention.dropout = 0.
    cfg.detection.gnn_training.decoder.predict_edge_type.custom.dropout = 0.
    cfg.detection.gnn_training.encoder.batch_size = 4
    return cfg


def synthetic_data(count=72):
    # file=1, subject=0，保持生产零基节点类型；READ 对象->主体。
    ids = torch.arange(count)
    files, procs = 10 + (ids % 6), ids % 3
    read = (ids % 4 != 3)
    src, dst = torch.where(read, files, procs), torch.where(read, procs, files)
    rel = torch.where(read, 3, 8)
    def features(nodes):
        return torch.stack((nodes.float().sin(), nodes.float().cos(), (nodes >= 10).float()), -1)
    xs, xd = features(src), features(dst)
    edge_type = torch.nn.functional.one_hot(rel, 10).float()
    data = TemporalData(src=src, dst=dst, t=(ids + 1) * 10, x_src=xs, x_dst=xd,
                        src_type=(src >= 10).long(), dst_type=(dst >= 10).long(),
                        msg=torch.cat((xs, xd), -1), edge_type=edge_type, edge_type_index=rel,
                        edge_feats=edge_type.clone(), global_event_index=ids)
    return data


def batch(data, start, end):
    result = data[start:end]
    result.edge_index = torch.stack((result.src, result.dst))
    return result


def model_for(data, cfg):
    # 仅合成图的固定边界；正式协议仍从正常 TRAIN 的统计恢复 Q50/Q90/Q99。
    stats = SimpleNamespace(scale_boundaries_seconds=[2e-8, 5e-8, 9e-8])
    if cfg.detection.gnn_training.decoder.time_gap.enabled:
        from mstc.time_gap import TimeGapStatistics
        stats = TimeGapStatistics().fit([data[:36]])
    return build_model(data, torch.device("cpu"), cfg, 24, time_gap_statistics=stats)


def replay(model, data, start=0, end=36, size=4):
    model.eval()
    for left in range(start, end, size):
        model(batch(data, left, min(left + size, end)), data, inference=True)


def score_records(model, data, start=36, end=60, size=4):
    model.eval()
    records = []
    for left in range(start, end, size):
        b = batch(data, left, min(left + size, end))
        out = model(b, data, inference=True)
        for i in range(b.num_events):
            records.append(dict(event_index=int(b.global_event_index[i]), time=int(b.t[i]),
                srcnode=int(b.src[i]), dstnode=int(b.dst[i]), src_type=int(b.src_type[i]),
                dst_type=int(b.dst_type[i]), edge_type_index=int(b.edge_type_index[i]),
                score_raw=float(out["score_raw"][i]), loss_type=float(out["loss_type"][i]),
                score_relation=float(out["score_relation"][i]), relation_valid=bool(out["relation_valid"][i]),
                loss_rcd=float(out["loss_rcd"][i]), loss_joint=float(out["loss_joint"][i]),
                candidate_count=int(out["candidate_count"][i])))
    return records


def grad_norm(module):
    return sum(float(p.grad.square().sum()) for p in module.parameters() if p.grad is not None) ** .5


def run(output):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg, data = configuration(output), synthetic_data()
    model = model_for(data, cfg)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    started = perf_counter()
    encoder_time = head_time = candidate_time = 0.
    counts = coverage = 0
    diagnostic_batches = []
    for left in range(0, 36, 4):
        model.train()
        optimizer.zero_grad()
        out = model(batch(data, left, left + 4), data)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        encoder_norm, head_norm = grad_norm(model.encoder.shared_graph_encoder), grad_norm(model.rcd_head)
        optimizer.step()
        d = out["rcd_diagnostics"]
        diagnostic_batches.append((4, d))
        encoder_time += d["encoder_seconds"]
        head_time += d["head_seconds"]
        candidate_time += d["candidate_seconds"]
        counts += d["effective_negative_count"]
        coverage += d["negative_coverage"] * 4
    train_seconds = perf_counter() - started
    assert encoder_norm > 0 and head_norm > 0
    assert any(not torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    checkpoint = output / "checkpoint"
    save_model(model, str(checkpoint), optimizer=optimizer, epoch=1, cfg=cfg)
    restored = model_for(data, cfg)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    resumed = load_training_checkpoint(restored, str(checkpoint), optimizer=restored_optimizer,
                                       cfg=cfg, restore_rng=False)
    assert resumed["epoch"] == 1 and resumed["complete"]
    original_state, restored_state = optimizer.state_dict(), restored_optimizer.state_dict()
    assert original_state["state"] and original_state["param_groups"] == restored_state["param_groups"]
    for param, values in original_state["state"].items():
        for name, value in values.items():
            assert torch.equal(value, restored_state["state"][param][name])
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    restored.reset_state()
    replay(restored, data)
    val = score_records(restored, data)
    query = score_records(restored, data, 60, 72)
    # query 是合成图后续片段，绝非真实 TEST。
    run_dual_calibration(val, query, output / "scores", min_triplet_samples=2, min_type_pair_samples=2)
    nodes = {}
    from mstc.calibration_runner import load_event_records_from_csv
    for mode in ("type", "relation", "fusion"):
        dest = output / "scores" / mode
        v = load_event_records_from_csv(dest / "validation_calibrated.csv")
        q = load_event_records_from_csv(dest / "test_calibrated.csv")
        pred = get_mstc_node_predictions(v, q)
        nodes[mode] = dict(threshold=pred["threshold"], node_count=len(pred["test_node_scores"]))
    no_time_cfg = deepcopy(cfg)
    no_time_cfg.rcd.enabled = False
    no_time_cfg.experiment_identity.semantics_version = "temporal_v2"
    torch.manual_seed(17)
    control = model_for(data, no_time_cfg)
    control_optimizer = torch.optim.Adam(control.parameters(), lr=1e-3)
    start = perf_counter()
    for left in range(0, 36, 4):
        control_optimizer.zero_grad()
        control(batch(data, left, left + 4), data)["loss"].backward()
        control_optimizer.step()
    baseline_seconds = perf_counter() - start
    summary = dict(status="PASS", device="cpu", graph="仅合成正常时序图", train_events=36,
                   normal_val_events=24, synthetic_query_events=12,
                   type_ce=float(out["loss_type"]), rcd_loss=float(out["loss_rcd"]), joint_loss=float(out["loss"]),
                   shared_encoder_grad_norm=encoder_norm, rcd_head_grad_norm=head_norm,
                   parameters=sum(p.numel() for p in model.parameters()),
                   added_parameters=sum(p.numel() for p in model.rcd_head.parameters()),
                   negative_coverage=coverage/36, effective_candidate_count=counts,
                   candidate_seconds=candidate_time, encoder_seconds=encoder_time, head_seconds=head_time,
                   rcd_training_seconds=train_seconds, control_training_seconds=baseline_seconds,
                   training_time_ratio=train_seconds / baseline_seconds,
                   candidate_feature_bytes=sum(x.numel() * x.element_size()
                         for entry in model.candidate_sampler.nodes.values() for x in entry["features"].values()),
                   peak_cpu_rss_mb=peak_cpu_memory_mb(),
                   node_modes=nodes, checkpoint_restore="PASS", trained_optimizer_restore="PASS", gpu_started=False, formal_test_run=False)
    from mstc.rcd_sampler import summarize_diagnostics
    summary["candidate_diagnostics"] = summarize_diagnostics(diagnostic_batches)
    (output / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def profile_cpu(output, mode):
    """独立进程、默认 64 维的 CPU 相对成本；禁止当作真实数据吞吐。"""
    import psutil
    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg, data = configuration(output, small=False), synthetic_data()
    if mode == "no_time":
        cfg.rcd.enabled = False
        cfg.experiment_identity.semantics_version = "temporal_v2"
    process = psutil.Process()
    rss_before = process.memory_info().rss / 2**20
    model = model_for(data, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    started = perf_counter()
    batches = []
    for left in range(0, 36, 4):
        optimizer.zero_grad()
        result = model(batch(data, left, left + 4), data)
        result["loss"].backward()
        optimizer.step()
        if "rcd_diagnostics" in result:
            batches.append((4, result["rcd_diagnostics"]))
    seconds = perf_counter() - started
    summary = dict(mode=mode, node_dim=64, train_seconds=seconds,
                   parameters=sum(p.numel() for p in model.parameters()),
                   rss_before_mb=rss_before, rss_after_mb=process.memory_info().rss / 2**20,
                   peak_cpu_rss_mb=peak_cpu_memory_mb())
    if batches:
        from mstc.rcd_sampler import summarize_diagnostics
        summary["candidate_diagnostics"] = summarize_diagnostics(batches)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"profile_{mode}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="隔离输出目录（建议 /tmp）")
    parser.add_argument("--profile-mode", choices=("no_time", "rcd"), help="默认维度独立 CPU 成本对照")
    args = parser.parse_args()
    profile_cpu(args.output, args.profile_mode) if args.profile_mode else run(args.output)
