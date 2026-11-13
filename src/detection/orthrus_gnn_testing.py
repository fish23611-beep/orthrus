import gc
import os
from tqdm import tqdm

from encoders import OrthrusEncoder
from model import MSTCOrthrus
from provnet_utils import *
from data_utils import *
from config import *
from model import *
from factory import *
import torch

from mstc.experiment_utils import dump_environment, events_per_second, peak_cpu_memory_mb, update_runtime, update_runtime_nested
from runtime.runtime_profiler import get_profiler
from artifact_names import time_window_filename
from detection.inference_stability import deterministic_inference, enabled, inference_rng
from detection.checkpoint_policy import (
    compute_validation_objective,
    select_checkpoint_from_validation,
    selection_manifest_path,
    write_selection_manifest,
)


def _cleanup_checkpoint_cuda(model, device):
    """
    Explicitly break CUDA-holding references and reclaim GPU memory at a
    checkpoint boundary.

    The model hierarchy (Orthrus → encoder → neighbor_loader/graph_reindexer, or
    MSTCOrthrus → encoder → neighbor_loader/graph_reindexer) contains CUDA
    tensors that Python's reference counting alone cannot free because of
    internal reference cycles.  After ``del model`` the object remains alive
    until the next garbage-collection pass, causing allocated CUDA memory to
    grow monotonically across checkpoint iterations.

    This function explicitly nulls every known CUDA-carrying attribute so that
    ``del model`` + ``gc.collect()`` + ``torch.cuda.synchronize()`` +
    ``torch.cuda.empty_cache()`` can reclaim the memory deterministically.

    No-op on CPU-only devices.
    """
    if device is None or device.type == "cpu":
        return

    # Null CUDA tensors inside the encoder (shared across Orthrus / MSTCOrthrus)
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        # LastNeighborLoader / MultiScaleNeighborLoader: CUDA tensors in
        # self.neighbors, self.e_id, self._assoc
        nl = getattr(encoder, "neighbor_loader", None)
        if nl is not None:
            for attr in ("neighbors", "e_id", "_assoc"):
                t = getattr(nl, attr, None)
                if t is not None and t.is_cuda:
                    setattr(nl, attr, torch.empty(0, device=t.device))

        # GraphReindexer may hold per-batch CUDA reindexing tensors
        reindexer = getattr(encoder, "graph_reindexer", None)
        if reindexer is not None:
            for attr_name in dir(reindexer):
                if attr_name.startswith("_"):
                    continue
                try:
                    attr = getattr(reindexer, attr_name)
                except AttributeError:
                    continue
                if isinstance(attr, torch.Tensor) and attr.is_cuda:
                    setattr(reindexer, attr_name, torch.empty(0, device=attr.device))

    # Orthrus: last_h_storage and last_h_non_empty_nodes are CUDA tensors
    for attr in ("last_h_storage", "last_h_non_empty_nodes"):
        t = getattr(model, attr, None)
        if t is not None and isinstance(t, torch.Tensor) and t.is_cuda:
            setattr(model, attr, torch.empty(0, device=t.device))

    # Force a synchronous GC pass so cyclic Python objects are deallocated
    # before we call empty_cache.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
        torch.cuda.empty_cache()


@torch.no_grad()
def test(
        data,
        full_data,
        model,
        nodeid2msg,
        split,
        model_epoch_file,
        cfg,
        device,
):
    model.eval()

    time_with_loss = {}  # key: time锛? value锛?the losses
    edge_list = []
    rcd_batch_diagnostics = []
    unique_nodes = torch.tensor([]).to(device=device)
    start_time = data.t[0]
    event_count = 0
    tot_loss = 0
    start = time.perf_counter()
    profiler = get_profiler()

    # NOTE: warning, this may reindexes the graph
    batch_loader = batch_loader_factory(cfg, data, model.graph_reindexer)

    for batch in batch_loader:
        profiler.add_counter("evaluation.batches")
        profiler.add_counter("evaluation.events", int(batch.edge_index.size(1)))
        unique_nodes = torch.cat([unique_nodes, batch.edge_index.flatten()]).unique()

        outputs = model(batch, full_data, inference=True)
        is_mstc = isinstance(outputs, dict)
        if is_mstc and "rcd_diagnostics" in outputs:
            rcd_batch_diagnostics.append((int(batch.edge_index.size(1)), outputs["rcd_diagnostics"]))
        each_edge_loss = outputs["score_raw"] if is_mstc else outputs
        tot_loss += each_edge_loss.sum().item()

        # If the graph has been reindexed in the loader, we retrieve original node IDs
        # to later find the labels
        if hasattr(batch, "original_edge_index"):
            edge_index = batch.original_edge_index
        else:
            edge_index = batch.edge_index

        num_events = each_edge_loss.shape[0]
        edge_types = torch.argmax(batch.edge_type, dim=1) + 1
        edge_type_indices = getattr(batch, "edge_type_index", edge_types - 1)
        for i in range(num_events):
            srcnode = int(edge_index[0, i])
            dstnode = int(edge_index[1, i])

            # Get node messages based on include_node_messages config
            include_msgs = getattr(getattr(cfg, "testing", None), "include_node_messages", True)
            if include_msgs and nodeid2msg:
                srcmsg = nodeid2msg.get(srcnode, f"node:{srcnode}")
                dstmsg = nodeid2msg.get(dstnode, f"node:{dstnode}")
            else:
                srcmsg = f"node:{srcnode}"
                dstmsg = f"node:{dstnode}"

            t_var = int(batch.t[i])
            edge_type_idx = edge_types[i].item()
            edge_type = rel2id[edge_type_idx]
            score_raw = each_edge_loss[i]
            event_index = int(batch.global_event_index[i]) if hasattr(batch, "global_event_index") else event_count + i
            src_type = int(batch.src_type[i]) if hasattr(batch, "src_type") else None
            dst_type = int(batch.dst_type[i]) if hasattr(batch, "dst_type") else None

            if is_mstc:
                loss_type = float(outputs["loss_type"][i])
                loss_time_src = float(outputs["loss_time_src"][i])
                loss_time_dst = float(outputs["loss_time_dst"][i])
                loss_time = float(outputs["loss_time"][i])
                src_time_target = int(outputs["src_time_target"][i]) if outputs["src_time_target"].numel() else None
                dst_time_target = int(outputs["dst_time_target"][i]) if outputs["dst_time_target"].numel() else None
                src_time_prediction = int(outputs["src_time_logits"][i].argmax()) if outputs["src_time_logits"].numel() else None
                dst_time_prediction = int(outputs["dst_time_logits"][i].argmax()) if outputs["dst_time_logits"].numel() else None
            else:
                loss_type = float(score_raw)
                loss_time_src = loss_time_dst = loss_time = 0.0
                src_time_target = dst_time_target = None
                src_time_prediction = dst_time_prediction = None

            temp_dic = {
                'event_index': event_index,
                'time': t_var,
                'srcnode': srcnode,
                'dstnode': dstnode,
                'srcmsg': srcmsg,
                'dstmsg': dstmsg,
                'src_type': src_type,
                'dst_type': dst_type,
                'edge_type': edge_type,
                'edge_type_index': int(edge_type_indices[i]),
                'loss': float(score_raw),
                'loss_type': loss_type,
                'loss_time_src': loss_time_src,
                'loss_time_dst': loss_time_dst,
                'loss_time': loss_time,
                'score_raw': float(score_raw),
                'src_time_target': src_time_target,
                'dst_time_target': dst_time_target,
                'src_time_prediction': src_time_prediction,
                'dst_time_prediction': dst_time_prediction,
            }
            if is_mstc and "score_relation" in outputs:
                import json
                temp_dic.update(
                    score_relation=float(outputs["score_relation"][i]),
                    relation_valid=bool(outputs["relation_valid"][i]),
                    loss_rcd=float(outputs["loss_rcd"][i]),
                    loss_joint=float(outputs["loss_joint"][i]),
                    candidate_count=int(outputs["candidate_count"][i]),
                    candidate_ids=json.dumps(outputs["candidate_ids"][i].tolist()),
                    candidate_missing_reason=outputs["candidate_reasons"][i],
                    sampler_version=model.rcd_config.sampler_version,
                    sampler_seed=model.rcd_config.seed,
                    temperature=model.rcd_config.temperature,
                    score_mode=model.rcd_config.score_mode,
                )
            edge_list.append(temp_dic)

        event_count += num_events
    tot_loss /= event_count

    # Here is a checkpoint, which records all edge losses in the current time window
    time_interval = ns_time_to_datetime_US(start_time) + "~" + ns_time_to_datetime_US(edge_list[-1]["time"])

    end = time.perf_counter()
    logs_dir = os.path.join(cfg.detection.gnn_testing._edge_losses_dir, split, model_epoch_file)
    os.makedirs(logs_dir, exist_ok=True)
    csv_file = os.path.join(logs_dir, time_window_filename(time_interval) + ".csv")

    df = pd.DataFrame(edge_list)
    with profiler.timer("evaluation.T_export"):
        df.to_csv(csv_file, sep=',', header=True, index=False, encoding='utf-8')

    # log(
    #     f'Time: {time_interval}, Loss: {tot_loss:.4f}, Nodes_count: {len(unique_nodes)}, Edges_count: {event_count}, Cost Time: {(end - start):.2f}s')
    if hasattr(model, "last_rcd_diagnostics"):
        import json
        diagnostics_path = os.path.splitext(csv_file)[0] + ".rcd.json"
        with open(diagnostics_path, "w", encoding="utf-8") as handle:
            from mstc.rcd_sampler import summarize_diagnostics
            json.dump(summarize_diagnostics(rcd_batch_diagnostics), handle, ensure_ascii=False, indent=2)
    return {"processed_event_count": event_count, "test_seconds": end - start}


@torch.no_grad()
def _replay_train_history(model, train_data, full_data, cfg, device):
    """
    Replay the training data through the model to build temporal history.

    Runs the model on each training graph in eval/no_grad mode to populate
    the neighbor loader history WITHOUT computing or storing gradients.
    After this, the model can directly process val/test 鈥?they will see
    the full training-set history.

    This replaces the old approach of loading a serialized neighbor_loader from
    a checkpoint, which saved the LAST-EPOCH history only and required
    O(num_nodes 脳 neighbor_size) disk space.
    """
    model.eval()
    for g in train_data:
        g.to(device=device)
        try:
            batch_loader = batch_loader_factory(cfg, g, model.graph_reindexer)
            for batch in batch_loader:
                # Forward pass only 鈥?builds neighbor-loader history via insert(src, dst)
                # Signature matches model(batch, full_data, inference=True) used in test()
                model(batch, full_data, inference=True)
        finally:
            g.to("cpu")


def _is_detection_only_mode(cfg) -> bool:
    """Check if pipeline mode is detection_only."""
    return (
        hasattr(cfg, "pipeline")
        and hasattr(cfg.pipeline, "mode")
        and cfg.pipeline.mode == "detection_only"
    )


def _run_scoped_metadata_dir(cfg):
    """Resolve the run-scoped metadata directory for time statistics.

    Mirrors the logic in orthrus_gnn_training._run_scoped_metadata_dir.
    Priority:
    1. cfg._run_dir/metadata/  (canonical: run-isolated)
    2. cfg._metadata_dir       (legacy fallback: shared preprocessing path)
    """
    run_dir = getattr(cfg, "_run_dir", None)
    if isinstance(run_dir, (str, os.PathLike)) and os.fspath(run_dir):
        return os.path.join(os.fspath(run_dir), "metadata")
    metadata_dir = getattr(cfg, "_metadata_dir", None)
    if metadata_dir:
        return metadata_dir
    return None


def _load_or_fit_time_gap_statistics(cfg, train_data):
    """Load persisted statistics, or fit train-only in full-pipeline fallback."""
    metadata_dir = _run_scoped_metadata_dir(cfg)
    time_stats_path = (
        os.path.join(metadata_dir, "time_statistics.json")
        if metadata_dir
        else None
    )

    if time_stats_path and os.path.exists(time_stats_path):
        statistics = TimeGapStatistics.load(time_stats_path)
        log(f"Loaded time_statistics.json from {time_stats_path}")
        return statistics

    if _is_detection_only_mode(cfg):
        raise FileNotFoundError(
            "detection_only mode: time_statistics.json not found at "
            f"{time_stats_path}. Training must save the artifact first."
        )

    log(
        f"time_statistics.json not found at {time_stats_path}; fitting from "
        "train_data only (full_pipeline backward-compatible fallback)"
    )
    return fit_time_gap_statistics(train_data)


def _get_metadata_cache(cfg):
    """Get or create MetadataCache instance from cfg."""
    if not hasattr(cfg, "_metadata_dir") or not cfg._metadata_dir:
        return None
    from mstc.metadata_cache import MetadataCache
    return MetadataCache(cfg._metadata_dir)


def _load_nodeid2msg(cfg) -> dict:
    """
    Load node ID to message mapping with cache-first strategy.

    Priority:
    1. nodeid2msg.pkl cache
    2. node_metadata.pkl (derive display field)
    3. full_pipeline: DB fallback
    4. detection_only: raise error
    """
    cache = _get_metadata_cache(cfg)
    include_msgs = getattr(getattr(cfg, "testing", None), "include_node_messages", True)

    # If include_node_messages is False, skip loading and return empty
    if not include_msgs:
        return {}

    # Try nodeid2msg cache first
    if cache is not None and cache.has_nodeid2msg():
        try:
            return cache.load_nodeid2msg()
        except Exception:
            pass  # Fall through to next option

    # Try node_metadata cache
    if cache is not None and cache.has_node_metadata():
        try:
            return cache.derive_nodeid2msg_from_metadata()
        except Exception:
            pass  # Fall through to next option

    # Cache miss - check mode
    if _is_detection_only_mode(cfg):
        if cache is not None:
            missing = cache.validate_required(["nodeid2msg"])
            raise FileNotFoundError(
                f"detection_only mode: required caches missing: {missing}. "
                f"Set testing.include_node_messages=false to skip node messages."
            )
        else:
            raise FileNotFoundError(
                "detection_only mode: no metadata cache configured and include_node_messages is true. "
                "Set testing.include_node_messages=false to skip node messages."
            )

    # full_pipeline: use DB fallback
    cur, _ = init_database_connection(cfg)
    nodeid2msg = gen_nodeid2msg(cur=cur)
    return {k: str(v) for k, v in nodeid2msg.items()}


def _reset_checkpoint_state(model, trained_model, profiler):
    reset_started = time.perf_counter() if profiler.enabled else None
    if isinstance(model, MSTCOrthrus):
        model.reset_state()
        log(f"    [replay] reset_state() called for {trained_model}")
    elif hasattr(model, "encoder") and hasattr(model.encoder, "reset_state"):
        model.encoder.reset_state()
        log(f"    [replay] reset_state() called for {trained_model}")
    if reset_started is not None:
        profiler.record(
            "evaluation.T_reset_state",
            time.perf_counter() - reset_started,
        )


def _run_single_split(
    graphs,
    split,
    *,
    model,
    full_data,
    nodeid2msg,
    trained_model,
    cfg,
    device,
    profiler,
):
    processed_events = 0
    split_started = time.perf_counter() if profiler.enabled else None
    log(f"    Testing {split} set...")
    for g in tqdm(graphs, desc=f"{split} set with {trained_model}"):
        profiler.add_counter("evaluation.windows")
        g.to(device=device)
        try:
            result = test(
                data=g,
                full_data=full_data,
                model=model,
                nodeid2msg=nodeid2msg,
                split=split,
                model_epoch_file=trained_model,
                cfg=cfg,
                device=device,
            )
            if isinstance(result, dict):
                processed_events += int(result.get("processed_event_count", 0))
        finally:
            g.to("cpu")
    if split_started is not None:
        profiler.record(
            f"evaluation.T_{split}",
            time.perf_counter() - split_started,
        )
    return processed_events


def _run_checkpoint_replay(
    trained_model,
    model_path,
    *,
    data_sample,
    train_data,
    split_sequence,
    full_data,
    max_node_num,
    time_gap_statistics,
    nodeid2msg,
    cfg,
    device,
    profiler,
):
    """Construct/load one checkpoint and run reset -> replay -> requested splits."""
    log(f"Evaluation with model {trained_model}...")
    model = None
    try:
        with inference_rng(cfg, device, "construction"):
            with profiler.timer("loading.T_model_construction"):
                model = build_model(
                    data_sample=data_sample,
                    device=device,
                    cfg=cfg,
                    max_node_num=max_node_num,
                    time_gap_statistics=time_gap_statistics,
                )
            model = load_model(model, model_path)
            if cfg._from_weights:
                model.load_state_dict(
                    torch.load(
                        os.path.join(
                            cfg._from_weights_path,
                            f"{cfg.dataset.name}.pkl",
                        )
                    )
                )

        _reset_checkpoint_state(model, trained_model, profiler)
        with inference_rng(cfg, device, "replay"), profiler.timer("evaluation.T_replay_train"):
            _replay_train_history(model, train_data, full_data, cfg, device)
        log(f"    [replay] train history rebuilt for {trained_model}")

        processed_events = 0
        for graphs, split in split_sequence:
            with inference_rng(cfg, device, split):
                processed_events += _run_single_split(
                    graphs,
                    split,
                    model=model,
                    full_data=full_data,
                    nodeid2msg=nodeid2msg,
                    trained_model=trained_model,
                    cfg=cfg,
                    device=device,
                    profiler=profiler,
                )
        return processed_events
    finally:
        if model is not None:
            _cleanup_checkpoint_cuda(model, device)


def _reject_stale_non_selected_test_artifacts(cfg, selected_epoch):
    test_root = os.path.join(
        cfg.detection.gnn_testing._edge_losses_dir,
        "test",
    )
    if not os.path.isdir(test_root):
        return
    checkpoint_dirs = [
        name
        for name in sorted(os.listdir(test_root))
        if os.path.isdir(os.path.join(test_root, name))
    ]
    stale = [name for name in checkpoint_dirs if name != selected_epoch]
    if stale:
        raise RuntimeError(
            "val_select_then_test_best found stale non-selected test artifacts "
            f"{stale} under {test_root}. Use a fresh run root or explicitly use "
            "checkpoint_policy='all_checkpoints' compatibility mode."
        )


def main(cfg):
    if not enabled(cfg):
        return _main(cfg)
    with deterministic_inference(cfg, get_device(cfg)):
        return _main(cfg)


def _main(cfg):
    profiler = get_profiler()
    checkpoint_policy = get_checkpoint_policy(cfg)
    if (
        checkpoint_policy == "val_select_then_test_best"
        and cfg.model_selection.method != "min_val_objective"
    ):
        raise ValueError(
            "checkpoint_policy='val_select_then_test_best' requires "
            "model_selection.method='min_val_objective'"
        )

    nodeid2msg = _load_nodeid2msg(cfg)
    nodeid2msg = {k: str(v) for k, v in nodeid2msg.items()}

    if checkpoint_policy == "all_checkpoints":
        train_data, val_data, test_data, full_data, max_node_num = (
            load_all_datasets(cfg)
        )
    else:
        train_data, val_data, full_data, max_node_num = (
            load_train_val_datasets(cfg)
        )
        test_data = None

    time_gap_statistics = None
    if requires_time_gap_statistics(cfg):
        time_gap_statistics = _load_or_fit_time_gap_statistics(cfg, train_data)

    gnn_models_dir = cfg.detection.gnn_training._trained_models_dir
    inference_checkpoint = getattr(cfg, "_inference_checkpoint", None)
    if isinstance(inference_checkpoint, str) and inference_checkpoint:
        checkpoint_path = os.fspath(inference_checkpoint)
        checkpoint_name = (
            os.path.basename(checkpoint_path.rstrip(os.sep)) or "checkpoint"
        )
        all_trained_models = [(checkpoint_name, checkpoint_path)]
    elif cfg._from_weights:
        all_trained_models = [
            ("model_epoch_1", os.path.join(gnn_models_dir, "model_epoch_1"))
        ]
    else:
        all_trained_models = [
            (name, os.path.join(gnn_models_dir, name))
            for name in listdir_sorted(gnn_models_dir)
        ]

    runtime_dir = getattr(cfg, "_run_dir", None)
    if not isinstance(runtime_dir, (str, os.PathLike)) or not os.fspath(runtime_dir):
        runtime_dir = os.path.dirname(gnn_models_dir)
    dump_environment(cfg, runtime_dir)
    if hasattr(full_data, "loader_telemetry"):
        update_runtime_nested(
            runtime_dir,
            "dataset_loader",
            "testing",
            full_data.loader_telemetry,
        )

    device = get_device(cfg)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device=device)
    testing_started = time.perf_counter()
    processed_events = 0
    selected_epoch = None

    if checkpoint_policy == "all_checkpoints":
        assert test_data is not None
        for trained_model, model_path in all_trained_models:
            processed_events += _run_checkpoint_replay(
                trained_model,
                model_path,
                data_sample=test_data[0],
                train_data=train_data,
                split_sequence=((val_data, "val"), (test_data, "test")),
                full_data=full_data,
                max_node_num=max_node_num,
                time_gap_statistics=time_gap_statistics,
                nodeid2msg=nodeid2msg,
                cfg=cfg,
                device=device,
                profiler=profiler,
            )
        selection_validation_passes = len(all_trained_models)
        canonical_validation_passes = 0
        replay_passes = len(all_trained_models)
        test_passes = len(all_trained_models)
    else:
        per_epoch_validation_objective = {}
        objective_field = None
        for trained_model, model_path in all_trained_models:
            processed_events += _run_checkpoint_replay(
                trained_model,
                model_path,
                data_sample=val_data[0],
                train_data=train_data,
                split_sequence=((val_data, "val"),),
                full_data=full_data,
                max_node_num=max_node_num,
                time_gap_statistics=time_gap_statistics,
                nodeid2msg=nodeid2msg,
                cfg=cfg,
                device=device,
                profiler=profiler,
            )
            val_epoch_path = os.path.join(
                cfg.detection.gnn_testing._edge_losses_dir,
                "val",
                trained_model,
            )
            value, field = compute_validation_objective(val_epoch_path, cfg)
            if objective_field is not None and field != objective_field:
                raise RuntimeError(
                    "Validation objective field changed between checkpoints: "
                    f"{objective_field!r} != {field!r}"
                )
            objective_field = field
            per_epoch_validation_objective[trained_model] = value

        selected_epoch = select_checkpoint_from_validation(
            per_epoch_validation_objective
        )
        manifest = {
            "checkpoint_policy": checkpoint_policy,
            "model_selection_method": cfg.model_selection.method,
            "val_objective_field": objective_field,
            "per_epoch_validation_objective": per_epoch_validation_objective,
            "selected_epoch": selected_epoch,
        }
        write_selection_manifest(selection_manifest_path(cfg), manifest)

        _reject_stale_non_selected_test_artifacts(cfg, selected_epoch)

        # This is the first optimized-policy access to the test split. The
        # manifest above is already durable before this call begins.
        (
            train_data,
            val_data,
            test_data,
            full_data,
            max_node_num,
        ) = load_all_datasets(cfg)
        if hasattr(full_data, "loader_telemetry"):
            update_runtime_nested(
                runtime_dir,
                "dataset_loader",
                "testing_canonical",
                full_data.loader_telemetry,
            )

        selected_paths = dict(all_trained_models)
        if selected_epoch not in selected_paths:
            raise RuntimeError(
                f"Selected checkpoint {selected_epoch!r} is not available"
            )
        processed_events += _run_checkpoint_replay(
            selected_epoch,
            selected_paths[selected_epoch],
            data_sample=test_data[0],
            train_data=train_data,
            split_sequence=((val_data, "val"), (test_data, "test")),
            full_data=full_data,
            max_node_num=max_node_num,
            time_gap_statistics=time_gap_statistics,
            nodeid2msg=nodeid2msg,
            cfg=cfg,
            device=device,
            profiler=profiler,
        )
        selection_validation_passes = len(all_trained_models)
        canonical_validation_passes = 1
        replay_passes = len(all_trained_models) + 1
        test_passes = 1

    test_seconds = time.perf_counter() - testing_started
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)
        if device.type == "cuda"
        else None
    )
    update_runtime(
        runtime_dir,
        "testing",
        {
            "test_seconds": test_seconds,
            "events_per_second": events_per_second(
                processed_events,
                test_seconds,
            ),
            "processed_event_count": processed_events,
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
            "peak_cpu_memory_mb": peak_cpu_memory_mb(),
            "checkpoint_policy": checkpoint_policy,
            "selected_epoch": selected_epoch,
            "selection_validation_passes": selection_validation_passes,
            "canonical_validation_passes": canonical_validation_passes,
            "total_validation_passes": (
                selection_validation_passes + canonical_validation_passes
            ),
            "replay_passes": replay_passes,
            "test_passes": test_passes,
        },
    )



if __name__ == "__main__":
    args = get_runtime_required_args()
    cfg = get_yml_cfg(args)

    main(cfg)
