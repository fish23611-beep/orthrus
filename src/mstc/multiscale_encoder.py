from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
from time import perf_counter
from runtime.runtime_profiler import get_profiler

import torch
from torch import Tensor, nn

from mstc.exact_row_linear import sheet_projection, last_write_rows


_SCALE_NAMES = ("short", "medium", "long")


class RecordList(list):
    """List of frozen ``(event, query, neighbor, direction)`` tuples.

    ``values`` keeps the canonical CPU tensor so ``_encode_scale`` does not
    rebuild it with one Python comprehension per column.  Equality, iteration
    and ``len`` keep the exact list semantics consumed by the trace tests.
    """

    __slots__ = ("values",)

    def __init__(self, values: Tensor):
        super().__init__(tuple(row) for row in values.tolist())
        self.values = values


def _masked_softmax_with_fallback(logits: Tensor, mask: Tensor) -> Tensor:
    """Normalize only valid scales and return zero for an all-empty row."""
    if logits.shape != mask.shape:
        raise ValueError(f"logits and mask must have the same shape, got {logits.shape} and {mask.shape}")
    if logits.ndim != 2:
        raise ValueError(f"logits and mask must be rank 2, got {logits.ndim}")

    safe_logits = logits.masked_fill(~mask, -torch.finfo(logits.dtype).max)
    weights = torch.softmax(safe_logits, dim=-1).masked_fill(~mask, 0.0)
    has_scale = mask.any(dim=-1, keepdim=True)
    normalizer = weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).eps)
    return torch.where(has_scale, weights / normalizer, torch.zeros_like(weights))


class MultiScaleOrthrusEncoder(nn.Module):
    """Causal three-scale Orthrus encoder with event-wise gated fusion."""

    def __init__(
        self,
        shared_graph_encoder: Optional[nn.Module] = None,
        neighbor_loader: Any = None,
        in_dim: Optional[int] = None,
        temporal_dim: Optional[int] = None,
        node_out_dim: Optional[int] = None,
        use_node_feats_in_gnn: bool = True,
        edge_features: Sequence[str] | str = ("edge_type", "msg"),
        device: str | torch.device = "cpu",
        gate_hidden_dim: int = 64,
        use_scale_embedding: bool = False,
        encoder: Optional[nn.Module] = None,
        fusion: Optional[str] = None,
    ) -> None:
        super().__init__()
        if shared_graph_encoder is None:
            shared_graph_encoder = encoder
        if shared_graph_encoder is None:
            raise ValueError("shared_graph_encoder is required")
        if neighbor_loader is None:
            raise ValueError("neighbor_loader is required")
        if in_dim is None or temporal_dim is None or node_out_dim is None:
            raise ValueError("in_dim, temporal_dim, and node_out_dim are required")
        if gate_hidden_dim <= 0:
            raise ValueError("gate_hidden_dim must be positive")

        self.shared_graph_encoder = shared_graph_encoder
        self.neighbor_loader = neighbor_loader
        self.device = torch.device(device)
        self.in_dim = int(in_dim)
        self.temporal_dim = int(temporal_dim)
        self.node_out_dim = int(node_out_dim)
        self.use_node_feats_in_gnn = bool(use_node_feats_in_gnn)
        self.requires_global_event_index = True  # Capability flag for factory/model
        if isinstance(edge_features, str):
            edge_features = edge_features.split(",")
        self.edge_features = tuple(feature.strip() for feature in edge_features)

        self.src_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.dst_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.current_src_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        self.current_dst_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(8 * self.node_out_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 3),
        )
        self.use_scale_embedding = bool(use_scale_embedding)
        self.fusion = str(fusion).strip().lower() if fusion is not None else "gated"
        if self.fusion not in ("gated", "equal"):
            raise ValueError(
                f"Invalid fusion={fusion!r}. Expected 'gated' or 'equal'."
            )
        if self.use_scale_embedding:
            self.scale_embedding = nn.Embedding(3, self.temporal_dim)

        self.last_gate_weights: Optional[Tensor] = None
        self.last_scale_mask: Optional[Tensor] = None

    @property
    def gate_input_dim(self) -> int:
        return 8 * self.node_out_dim

    def _module_device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def _full_values(full_data: Any, field: str, event_ids: Tensor, device: torch.device) -> Tensor:
        if not hasattr(full_data, field):
            raise ValueError(f"full_data is missing required field '{field}'")
        if hasattr(full_data, "get_event_values"):
            return full_data.get_event_values(field, event_ids).to(device)
        values = getattr(full_data, field)
        return values.cpu()[event_ids.cpu()].to(device)

    def _edge_features(self, full_data: Any, event_ids: Tensor, device: torch.device) -> Optional[Tensor]:
        parts = []
        for feature in self.edge_features:
            if feature in ("", "none"):
                continue
            if feature not in ("edge_type", "msg"):
                raise ValueError(f"Unsupported edge feature '{feature}'")
            parts.append(self._full_values(full_data, feature, event_ids, device))
        return torch.cat(parts, dim=-1) if parts else None

    def _historical_node_features(
        self, full_data: Any, event_ids: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        if hasattr(full_data, "x_src") and hasattr(full_data, "x_dst"):
            return (
                self._full_values(full_data, "x_src", event_ids, device),
                self._full_values(full_data, "x_dst", event_ids, device),
            )
        if not hasattr(full_data, "msg"):
            raise ValueError("full_data must provide x_src/x_dst or msg for historical nodes")
        message = self._full_values(full_data, "msg", event_ids, device)
        if message.ndim != 2 or message.size(-1) < 2 * self.in_dim:
            raise ValueError(
                "full_data.msg must contain source and destination node features "
                f"with at least {2 * self.in_dim} columns"
            )
        return message[:, :self.in_dim], message[:, self.in_dim:2 * self.in_dim]

    def _scan_scale(
        self,
        scale: str,
        sampled: Dict[str, Tensor],
        full_data: Any,
        device: torch.device,
    ) -> list[tuple[int, int, int, int]]:
        profiler = get_profiler()
        detail = profiler.detail_active
        materialize_started = perf_counter() if detail else None
        event_ids = sampled[f"{scale}_event_id"].cpu()
        neighbors = sampled[f"{scale}_neighbor_id"].cpu()
        directions = sampled[f"{scale}_direction"].cpu()
        masks = sampled[f"{scale}_mask"].cpu()
        sampled_timestamps = sampled[f"{scale}_timestamp_ns"].cpu()
        query_nodes = sampled["query_nodes"].cpu()
        if materialize_started is not None:
            profiler.record(
                f"training.scan_scale.{scale}.cpu_materialize",
                perf_counter() - materialize_started,
                parent=f"training.scan_scale.{scale}.total",
            )
        loop_started = perf_counter() if detail else None

        # Keep the scalar loop's exact semantics while removing the
        # per-query/per-slot Python iteration:
        #   1. flatten the [Q, B] slots in row-major order;
        #   2. keep slots whose mask is set and whose event id is not -1;
        #   3. record the first flat position of every event id;
        #   4. sort those first positions to restore first-occurrence order.
        # ``unique`` + ``scatter_reduce_(amin)`` is used instead of a Python
        # set so that duplicate handling stays vectorized and deterministic.
        candidate_values = torch.empty((0, 5), dtype=torch.long)
        query_count = event_ids.size(0)
        budget = event_ids.size(1)
        if query_count > 0 and budget > 0:
            flat_event_ids = event_ids.reshape(-1).contiguous()
            flat_neighbors = neighbors.reshape(-1).contiguous()
            flat_directions = directions.reshape(-1).contiguous()
            flat_masks = masks.reshape(-1).contiguous().bool()
            flat_timestamps = sampled_timestamps.reshape(-1).contiguous()

            valid_positions = (
                (flat_masks & flat_event_ids.ne(-1))
                .nonzero(as_tuple=False)
                .squeeze(1)
            )
            if valid_positions.numel() > 0:
                valid_event_ids = flat_event_ids.index_select(0, valid_positions)
                unique_event_ids, inverse = torch.unique(
                    valid_event_ids, sorted=True, return_inverse=True
                )
                first_positions = torch.full(
                    (unique_event_ids.numel(),),
                    flat_event_ids.numel(),
                    dtype=torch.long,
                )
                first_positions.scatter_reduce_(
                    0, inverse, valid_positions, reduce="amin"
                )
                selected_positions = first_positions.sort().values
                selected_queries = selected_positions // budget
                selected_directions = flat_directions.index_select(
                    0, selected_positions
                ).long()

                # Direction validation must happen before full_data lookups,
                # and must report the first invalid record in record order.
                invalid_direction = (selected_directions != 0) & (
                    selected_directions != 1
                )
                if bool(invalid_direction.any()):
                    first_invalid = int(
                        invalid_direction.nonzero(as_tuple=False)[0, 0]
                    )
                    raise ValueError(
                        "history direction must be 0 or 1, got "
                        f"{int(selected_directions[first_invalid])}"
                    )

                candidate_values = torch.stack(
                    [
                        flat_event_ids.index_select(0, selected_positions),
                        query_nodes.index_select(0, selected_queries),
                        flat_neighbors.index_select(0, selected_positions),
                        selected_directions,
                        flat_timestamps.index_select(0, selected_positions),
                    ],
                    dim=1,
                )

        lookup_started = perf_counter() if detail else None
        if candidate_values.size(0):
            lookup_event_ids = candidate_values[:, 0]
            cpu = lookup_event_ids.device
            full_src_values = self._full_values(
                full_data, "src", lookup_event_ids, cpu
            )
            full_dst_values = self._full_values(
                full_data, "dst", lookup_event_ids, cpu
            )
            full_timestamp_values = self._full_values(
                full_data, "t", lookup_event_ids, cpu
            )

            full_src_values = full_src_values.reshape(-1)
            full_dst_values = full_dst_values.reshape(-1)
            full_timestamp_values = full_timestamp_values.reshape(-1)
            expected_size = candidate_values.size(0)
            if not (
                full_src_values.numel()
                == full_dst_values.numel()
                == full_timestamp_values.numel()
                == expected_size
            ):
                raise ValueError("full_data validation fields have inconsistent sizes")

            queries = candidate_values[:, 1]
            neighbors = candidate_values[:, 2]
            forward = candidate_values[:, 3] == 0
            expected_src = torch.where(forward, queries, neighbors)
            expected_dst = torch.where(forward, neighbors, queries)
            if not (
                torch.equal(full_src_values.long(), expected_src)
                and torch.equal(full_dst_values.long(), expected_dst)
            ):
                raise ValueError("history direction and full_data edge endpoints disagree")
            if not torch.equal(
                full_timestamp_values.long(), candidate_values[:, 4]
            ):
                raise ValueError("history timestamp and full_data timestamp disagree")
        lookup_seconds = (
            perf_counter() - lookup_started if lookup_started is not None else 0.0
        )

        records = RecordList(candidate_values[:, :4])
        if loop_started is not None:
            loop_seconds = perf_counter() - loop_started
            profiler.record(
                f"training.scan_scale.{scale}.full_data_query",
                lookup_seconds, parent=f"training.scan_scale.{scale}.total",
            )
            profiler.record(
                f"training.scan_scale.{scale}.candidate_loop",
                max(0.0, loop_seconds - lookup_seconds),
                parent=f"training.scan_scale.{scale}.total",
            )
        profiler.record_batch_stat(f"{scale}_scan_records", len(records))
        return records

    @staticmethod
    def _assign_current_hidden_last_write(
        node_hidden: Tensor,
        node_ids: Tensor,
        query_nodes: Tensor,
        current_hidden: Tensor,
    ) -> None:
        """Overwrite current-node rows, keeping the last write for duplicates.

        ``node_ids`` must be sorted, unique, and contain every id in
        ``query_nodes`` (guaranteed by ``torch.unique(sorted=True)`` above).
        Duplicate query ids are collapsed to their last batch row before the
        write so the in-place update never depends on a device-specific
        duplicate-index overwrite order.
        """
        if query_nodes.numel() == 0:
            return
        local_index = torch.searchsorted(node_ids, query_nodes)
        unique_index, inverse = torch.unique(local_index, return_inverse=True)
        rows = torch.arange(
            local_index.numel(), dtype=torch.long, device=local_index.device
        )
        last_row = torch.full_like(unique_index, -1)
        last_row.scatter_reduce_(0, inverse, rows, reduce="amax")
        node_hidden[unique_index] = current_hidden.index_select(0, last_row)

    def _prepare_scale(
        self,
        scale_index: int,
        sampled: Dict[str, Tensor],
        full_data: Any,
        device: torch.device,
    ) -> Dict[str, Any]:
        """Scan, index and gather one scale without projecting row features."""
        scale = _SCALE_NAMES[scale_index]
        profiler = get_profiler()
        with profiler.timer(
            f"training.scan_scale.{scale}.total", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.record_function(f"MSTC::scan_scale.{scale}"):
            records = self._scan_scale(scale, sampled, full_data, device)
        construct_started = perf_counter() if profiler.detail_active else None
        query_nodes = sampled["query_nodes"].to(device).long()
        src_indices = sampled["src_query_index"].to(device).long()
        dst_indices = sampled["dst_query_index"].to(device).long()
        src_query_nodes = query_nodes[src_indices]
        dst_query_nodes = query_nodes[dst_indices]
        # Integer graph bookkeeping stays on CPU.  In particular, avoid one
        # CUDA equality kernel per historical record and scalar D2H reads per
        # node.  Record order and every floating point operation stay intact.
        query_nodes_cpu = sampled['query_nodes'].detach().cpu()
        src_queries_cpu = query_nodes_cpu[sampled['src_query_index'].cpu()]
        dst_queries_cpu = query_nodes_cpu[sampled['dst_query_index'].cpu()]
        batch_size = src_queries_cpu.numel()
        src_has_history = torch.zeros(batch_size, dtype=torch.bool, device=device)
        dst_has_history = torch.zeros_like(src_has_history)

        with profiler.record_function(f"MSTC::encoder.{scale}.history_mask_loop"):
            values = getattr(records, "values", None)
            if values is None:
                values = (
                    torch.tensor([tuple(row) for row in records], dtype=torch.long)
                    if records else torch.empty((0, 4), dtype=torch.long)
                )
            direction = values[:, 3]
            src_history_queries = values[direction == 0][:, 1]
            dst_history_queries = values[direction == 1][:, 1]
            src_has_history = torch.isin(src_queries_cpu, src_history_queries).to(device)
            dst_has_history = torch.isin(dst_queries_cpu, dst_history_queries).to(device)

        prepared = dict(
            scale=scale, records=records, empty=not records,
            query_nodes=query_nodes, src_query_nodes=src_query_nodes,
            dst_query_nodes=dst_query_nodes, query_nodes_cpu=query_nodes_cpu,
            src_queries_cpu=src_queries_cpu, dst_queries_cpu=dst_queries_cpu,
            src_has_history=src_has_history, dst_has_history=dst_has_history,
            mask=src_has_history | dst_has_history,
        )
        if not records:
            profiler.record_batch_stat(f"{scale}_graph_nodes", 0)
            profiler.record_batch_stat(f"{scale}_graph_edges", 0)
            prepared.update(node_count=0, historical_src=torch.empty(
                (0, self.in_dim), dtype=torch.float32, device=device))
            prepared['historical_dst'] = prepared['historical_src']
            return prepared

        with profiler.record_function(f"MSTC::encoder.{scale}.graph_tensor_build"):
            event_ids = values[:, 0]  # Keep lookup IDs on CPU; only feature values need H2D.
            forward_direction = direction == 0
            edge_src_global = torch.where(
                forward_direction, values[:, 1], values[:, 2]
            )
            edge_dst_global = torch.where(
                forward_direction, values[:, 2], values[:, 1]
            )
            edge_src_cpu = edge_src_global
            edge_dst_cpu = edge_dst_global
            node_ids_cpu = torch.cat([query_nodes_cpu, edge_src_cpu, edge_dst_cpu]).unique(sorted=True)
            node_ids = node_ids_cpu.to(device)
            local_src_cpu = torch.searchsorted(node_ids_cpu, edge_src_cpu)
            local_dst_cpu = torch.searchsorted(node_ids_cpu, edge_dst_cpu)
            local_src = local_src_cpu.to(device)
            local_dst = local_dst_cpu.to(device)
            edge_index = torch.stack([local_src, local_dst])
        if construct_started is not None:
            profiler.record(
                f"training.encode_scale.{scale}.python_tensor_organize",
                perf_counter() - construct_started,
                parent=f"training.encode_scale.{scale}.total",
            )
        with profiler.timer(
            f"training.feature_gather.{scale}.node", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.cuda_timer(
            f"training.feature_gather.{scale}.node_cuda_interval", detail=True,
            parent=f"training.feature_gather.{scale}.node",
        ), profiler.record_function(f"MSTC::encoder.{scale}.node_feature_gather"):
            historical_src, historical_dst = self._historical_node_features(full_data, event_ids, device)
        with profiler.timer(
            f"training.feature_gather.{scale}.edge", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.cuda_timer(
            f"training.feature_gather.{scale}.edge_cuda_interval", detail=True,
            parent=f"training.feature_gather.{scale}.edge",
        ), profiler.record_function(f"MSTC::encoder.{scale}.edge_feature_gather"):
            gathered_edge_features = self._edge_features(full_data, event_ids, device)
        prepared.update(
            node_ids=node_ids, node_ids_cpu=node_ids_cpu,
            edge_index=edge_index, node_count=node_ids.numel(),
            local_src_cpu=local_src_cpu, local_dst_cpu=local_dst_cpu,
            historical_src=historical_src, historical_dst=historical_dst,
            gathered_edge_features=gathered_edge_features,
            event_count=len(records),
        )
        return prepared

    def _encode_scale(
        self,
        scale_index: int,
        prepared: Dict[str, Any],
        node_src_hidden: Tensor,
        node_dst_hidden: Tensor,
        current_src_hidden: Tensor,
        current_dst_hidden: Tensor,
        current_src_out: Tensor,
        current_dst_out: Tensor,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        scale = prepared['scale']
        profiler = get_profiler()
        if prepared['empty']:
            return current_src_out, current_dst_out, prepared['mask']

        node_ids = prepared['node_ids']
        node_ids_cpu = prepared['node_ids_cpu']
        edge_index = prepared['edge_index']
        with profiler.record_function(f"MSTC::encoder.{scale}.current_assign_loop"):
            self._assign_current_hidden_last_write(
                node_src_hidden, node_ids, prepared['src_query_nodes'],
                current_src_hidden,
            )
            self._assign_current_hidden_last_write(
                node_dst_hidden, node_ids, prepared['dst_query_nodes'],
                current_dst_hidden,
            )
        node_features = node_src_hidden + node_dst_hidden
        if self.use_scale_embedding:
            scale_ids = torch.full((node_ids.numel(),), scale_index, dtype=torch.long, device=device)
            node_features = node_features + self.scale_embedding(scale_ids)

        with profiler.timer(
            f"training.graph_encoder.{scale}", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.cuda_timer(
            f"training.graph_encoder.{scale}.cuda_interval", detail=True,
            parent=f"training.graph_encoder.{scale}",
        ), profiler.record_function(f"MSTC::encoder.{scale}.graph_encoder"):
            encoded = self.shared_graph_encoder(
                node_features,
                edge_index,
                edge_feats=prepared['gathered_edge_features'],
            )
        result_started = perf_counter() if profiler.detail_active else None
        src_local = torch.searchsorted(node_ids_cpu, prepared['src_queries_cpu']).to(device)
        dst_local = torch.searchsorted(node_ids_cpu, prepared['dst_queries_cpu']).to(device)
        encoded_src = encoded[src_local]
        encoded_dst = encoded[dst_local]
        encoded_src = torch.where(prepared['src_has_history'].unsqueeze(-1), encoded_src, current_src_out)
        encoded_dst = torch.where(prepared['dst_has_history'].unsqueeze(-1), encoded_dst, current_dst_out)
        if result_started is not None:
            profiler.record(
                f"training.encode_scale.{scale}.result_index",
                perf_counter() - result_started,
                parent=f"training.encode_scale.{scale}.total",
            )
        profiler.record_batch_stat(f"{scale}_graph_nodes", int(node_ids.numel()))
        profiler.record_batch_stat(f"{scale}_graph_edges", prepared['event_count'])
        return encoded_src, encoded_dst, prepared['mask']

    def forward(self, edge_index, t, msg, x, full_data, inference=False, **kwargs) -> tuple[Tensor, Tensor]:
        del msg, inference
        global_event_index = kwargs.get("global_event_index")
        if global_event_index is None:
            raise ValueError("global_event_index is required")
        src, dst = edge_index
        batch_size = src.numel()
        if not isinstance(global_event_index, Tensor):
            raise ValueError("global_event_index must be a Tensor")
        if global_event_index.dtype != torch.long:
            raise ValueError("global_event_index must have dtype torch.long")
        if global_event_index.ndim != 1:
            raise ValueError("global_event_index must be one-dimensional")
        if global_event_index.numel() != batch_size:
            raise ValueError("global_event_index length must equal batch size")

        device = self._module_device()
        src, dst, t = src.to(device), dst.to(device), t.to(device)
        x_src, x_dst = x
        if x_src.size(0) != batch_size:
            x_src, x_dst = x_src[edge_index[0]], x_dst[edge_index[1]]
        x_src, x_dst = x_src.to(device), x_dst.to(device)
        profiler = get_profiler()
        projection_started = perf_counter() if profiler.detail_active else None
        current_src_input = x_src if self.use_node_feats_in_gnn else torch.zeros_like(x_src)
        current_dst_input = x_dst if self.use_node_feats_in_gnn else torch.zeros_like(x_dst)

        with profiler.timer("training.T_neighbor_sample", detail=True,
                            parent="training.T_encoder"), \
                profiler.record_function("MSTC::multiscale_sampling"):
            sampled = self.neighbor_loader(src, dst, timestamp_ns=t)
        with profiler.timer("training.T_scale_prepare", detail=True,
                            parent="training.T_encoder"), \
                profiler.record_function("MSTC::prepare_scales"):
            prepared = [
                self._prepare_scale(scale_index, sampled, full_data, device)
                for scale_index in range(3)
            ]

        src_specs, dst_specs = [], []
        for item in prepared:
            if item['empty']:
                empty_kept = torch.empty(0, dtype=torch.long, device=device)
                for target in (src_specs, dst_specs):
                    target.append((item['historical_src'], empty_kept, 0))
            else:
                kept_src, rows_src = last_write_rows(item['local_src_cpu'])
                src_specs.append((item['historical_src'].index_select(0, rows_src.to(device)),
                                  kept_src.to(device), int(item['node_count'])))
                kept_dst, rows_dst = last_write_rows(item['local_dst_cpu'])
                dst_specs.append((item['historical_dst'].index_select(0, rows_dst.to(device)),
                                  kept_dst.to(device), int(item['node_count'])))
        with profiler.record_function("MSTC::encoder.sheet_projection"):
            current_src_hidden, *node_src_list = sheet_projection(
                current_src_input, self.src_linear.weight, self.src_linear.bias,
                tuple(src_specs),
            )
            current_dst_hidden, *node_dst_list = sheet_projection(
                current_dst_input, self.dst_linear.weight, self.dst_linear.bias,
                tuple(dst_specs),
            )
        current_src_out = self.current_src_out_proj(current_src_hidden)
        current_dst_out = self.current_dst_out_proj(current_dst_hidden)
        if projection_started is not None:
            profiler.record(
                "training.encoder.current_projection",
                perf_counter() - projection_started,
                parent="training.T_encoder",
            )
        scale_src, scale_dst, scale_masks = [], [], []
        for scale_index in range(3):
            scale_name = _SCALE_NAMES[scale_index]
            with profiler.timer(
                f"training.encode_scale.{scale_name}.total", detail=True,
                parent="training.T_encoder",
            ), profiler.record_function(f"MSTC::encode_scale.{scale_name}"):
                encoded_src, encoded_dst, scale_mask = self._encode_scale(
                    scale_index, prepared[scale_index],
                    node_src_list[scale_index], node_dst_list[scale_index],
                    current_src_hidden, current_dst_hidden,
                    current_src_out, current_dst_out, device,
                )
            scale_src.append(encoded_src)
            scale_dst.append(encoded_dst)
            scale_masks.append(scale_mask)
        fusion_started = perf_counter() if profiler.detail_active else None
        h_src_stack = torch.stack(scale_src, dim=1)
        h_dst_stack = torch.stack(scale_dst, dim=1)
        non_empty_scale_mask = torch.stack(scale_masks, dim=1)
        all_empty = ~non_empty_scale_mask.any(dim=-1)
        if self.fusion == "gated":
            gate_input = torch.cat(
                [h_src_stack[:, 0], h_dst_stack[:, 0], h_src_stack[:, 1], h_dst_stack[:, 1],
                 h_src_stack[:, 2], h_dst_stack[:, 2], current_src_out, current_dst_out], dim=-1
            )
            gate_weights = _masked_softmax_with_fallback(self.gate_mlp(gate_input), non_empty_scale_mask)
            h_src = (gate_weights.unsqueeze(-1) * h_src_stack).sum(dim=1)
            h_dst = (gate_weights.unsqueeze(-1) * h_dst_stack).sum(dim=1)
        elif self.fusion == "equal":
            weights = non_empty_scale_mask.float()
            denom = weights.sum(dim=-1, keepdim=True)
            safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
            weights = torch.where(denom > 0, weights / safe_denom, torch.zeros_like(weights))
            gate_weights = weights
            h_src = (weights.unsqueeze(-1) * h_src_stack).sum(dim=1)
            h_dst = (weights.unsqueeze(-1) * h_dst_stack).sum(dim=1)
        h_src = torch.where(all_empty.unsqueeze(-1), current_src_out, h_src)
        h_dst = torch.where(all_empty.unsqueeze(-1), current_dst_out, h_dst)
        self.last_gate_weights = gate_weights.detach().clone()
        self.last_scale_mask = non_empty_scale_mask.detach().clone()
        if fusion_started is not None:
            profiler.record(
                "training.encoder.fusion", perf_counter() - fusion_started,
                parent="training.T_encoder",
            )
        if kwargs.get("update_history", True):
            self.commit_history(edge_index, t, global_event_index)
        return h_src, h_dst

    def encode_readonly(self, **kwargs):
        """只读同一微批历史；当前关系/msg 不作为当前节点编码输入。"""
        return self.forward(**kwargs, update_history=False)

    def commit_history(self, edge_index, t, global_event_index):
        """只提交真实事件；RCD 正负评分完成后调用一次。"""
        profiler = get_profiler()
        with profiler.timer("training.T_history_insert", detail=True,
                            parent="training.T_encoder"), profiler.record_function("MSTC::history_update"):
            self.neighbor_loader.insert(edge_index[0], edge_index[1], timestamp_ns=t,
                                        global_event_index=global_event_index)

    def reset_state(self) -> None:
        self.neighbor_loader.reset_state()
        self.last_gate_weights = None
        self.last_scale_mask = None

    def history_state_dict(self) -> Dict[str, Tensor]:
        return self.neighbor_loader.history_state_dict()

    def load_history_state_dict(self, state: Dict[str, Tensor]) -> None:
        self.neighbor_loader.load_history_state_dict(state)

    def get_last_gate_weights(self) -> Optional[Tensor]:
        return None if self.last_gate_weights is None else self.last_gate_weights.clone()

    def get_last_scale_mask(self) -> Optional[Tensor]:
        return None if self.last_scale_mask is None else self.last_scale_mask.clone()


# ------------------------------------------------------------------
# SingleWindowOrthrusEncoder
# ------------------------------------------------------------------
class SingleWindowOrthrusEncoder(nn.Module):
    """
    Single-window Orthrus encoder for ablation experiments.

    Uses a single time window (0, tau_window_ns] instead of three scales.
    This is designed for the single-window-24 ablation where we want to
    test a simple Q99 window without the multi-scale complexity.

    Parameters
    ----------
    shared_graph_encoder
        The underlying graph encoder (GraphTransformer or GraphSAGE).
    neighbor_loader
        SingleWindowNeighborLoader instance.
    in_dim
        Input feature dimension.
    temporal_dim
        Temporal embedding dimension.
    node_out_dim
        Output dimension per node.
    use_node_feats_in_gnn
        Whether to use node features in the GNN.
    edge_features
        List of edge feature types to use.
    device
        Device for computation.
    gate_hidden_dim
        Hidden dimension for the fusion gate MLP.
    fusion
        Fusion strategy: "gated" or "equal".
    """

    def __init__(
        self,
        shared_graph_encoder: Optional[nn.Module] = None,
        neighbor_loader: Any = None,
        in_dim: Optional[int] = None,
        temporal_dim: Optional[int] = None,
        node_out_dim: Optional[int] = None,
        use_node_feats_in_gnn: bool = True,
        edge_features: Sequence[str] | str = ("edge_type", "msg"),
        device: str | torch.device = "cpu",
        gate_hidden_dim: int = 64,
        encoder: Optional[nn.Module] = None,
        fusion: Optional[str] = None,
    ) -> None:
        super().__init__()
        if shared_graph_encoder is None:
            shared_graph_encoder = encoder
        if shared_graph_encoder is None:
            raise ValueError("shared_graph_encoder is required")
        if neighbor_loader is None:
            raise ValueError("neighbor_loader is required")
        if in_dim is None or temporal_dim is None or node_out_dim is None:
            raise ValueError("in_dim, temporal_dim, and node_out_dim are required")
        if gate_hidden_dim <= 0:
            raise ValueError("gate_hidden_dim must be positive")

        self.shared_graph_encoder = shared_graph_encoder
        self.neighbor_loader = neighbor_loader
        self.device = torch.device(device)
        self.in_dim = int(in_dim)
        self.temporal_dim = int(temporal_dim)
        self.node_out_dim = int(node_out_dim)
        self.use_node_feats_in_gnn = bool(use_node_feats_in_gnn)
        self.requires_global_event_index = True  # Capability flag for factory/model
        if isinstance(edge_features, str):
            edge_features = edge_features.split(",")
        self.edge_features = tuple(feature.strip() for feature in edge_features)

        self.src_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.dst_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.current_src_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        self.current_dst_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)

        self.fusion = str(fusion).strip().lower() if fusion is not None else "equal"
        if self.fusion not in ("equal",):
            # Single-window only supports equal fusion (all neighbors equally weighted)
            self.fusion = "equal"

        self.last_scale_mask: Optional[Tensor] = None

    def _module_device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def _full_values(full_data: Any, field: str, event_ids: Tensor, device: torch.device) -> Tensor:
        if not hasattr(full_data, field):
            raise ValueError(f"full_data is missing required field '{field}'")
        if hasattr(full_data, "get_event_values"):
            return full_data.get_event_values(field, event_ids).to(device)
        values = getattr(full_data, field)
        return values.cpu()[event_ids.cpu()].to(device)

    def _edge_features(self, full_data: Any, event_ids: Tensor, device: torch.device) -> Optional[Tensor]:
        parts = []
        for feature in self.edge_features:
            if feature in ("", "none"):
                continue
            if feature not in ("edge_type", "msg"):
                raise ValueError(f"Unsupported edge feature '{feature}'")
            parts.append(self._full_values(full_data, feature, event_ids, device))
        return torch.cat(parts, dim=-1) if parts else None

    def _historical_node_features(
        self, full_data: Any, event_ids: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        if hasattr(full_data, "x_src") and hasattr(full_data, "x_dst"):
            return (
                self._full_values(full_data, "x_src", event_ids, device),
                self._full_values(full_data, "x_dst", event_ids, device),
            )
        if not hasattr(full_data, "msg"):
            raise ValueError("full_data must provide x_src/x_dst or msg for historical nodes")
        message = self._full_values(full_data, "msg", event_ids, device)
        if message.ndim != 2 or message.size(-1) < 2 * self.in_dim:
            raise ValueError(
                "full_data.msg must contain source and destination node features "
                f"with at least {2 * self.in_dim} columns"
            )
        return message[:, :self.in_dim], message[:, self.in_dim:2 * self.in_dim]

    def _scan_window(
        self,
        sampled: Dict[str, Tensor],
        full_data: Any,
        device: torch.device,
    ) -> list[tuple[int, int, int, int]]:
        event_ids = sampled["window_event_id"].cpu()
        neighbors = sampled["window_neighbor_id"].cpu()
        directions = sampled["window_direction"].cpu()
        masks = sampled["window_mask"].cpu()
        query_nodes = sampled["query_nodes"].cpu()
        records: list[tuple[int, int, int, int]] = []
        seen_event_ids: set[int] = set()

        for q_idx in range(event_ids.size(0)):
            for slot in range(event_ids.size(1)):
                if not bool(masks[q_idx, slot]):
                    continue
                event_id = int(event_ids[q_idx, slot])
                if event_id == -1 or event_id in seen_event_ids:
                    continue
                direction = int(directions[q_idx, slot])
                if direction not in (0, 1):
                    raise ValueError(f"history direction must be 0 or 1, got {direction}")
                query = int(query_nodes[q_idx])
                neighbor = int(neighbors[q_idx, slot])
                full_src = int(self._full_values(full_data, "src", torch.tensor([event_id]), device)[0])
                full_dst = int(self._full_values(full_data, "dst", torch.tensor([event_id]), device)[0])
                full_timestamp = int(self._full_values(full_data, "t", torch.tensor([event_id]), device)[0])
                sampled_timestamp = int(sampled["window_timestamp_ns"].cpu()[q_idx, slot])
                expected_src = query if direction == 0 else neighbor
                expected_dst = neighbor if direction == 0 else query
                if (full_src, full_dst) != (expected_src, expected_dst):
                    raise ValueError("history direction and full_data edge endpoints disagree")
                if full_timestamp != sampled_timestamp:
                    raise ValueError("history timestamp and full_data timestamp disagree")
                seen_event_ids.add(event_id)
                records.append((event_id, query, neighbor, direction))
        return records

    def _encode_window(
        self,
        sampled: Dict[str, Tensor],
        current_src_hidden: Tensor,
        current_dst_hidden: Tensor,
        current_src_out: Tensor,
        current_dst_out: Tensor,
        full_data: Any,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        records = self._scan_window(sampled, full_data, device)
        query_nodes = sampled["query_nodes"].to(device).long()
        src_indices = sampled["src_query_index"].to(device).long()
        dst_indices = sampled["dst_query_index"].to(device).long()
        src_query_nodes = query_nodes[src_indices]
        dst_query_nodes = query_nodes[dst_indices]
        batch_size = current_src_hidden.size(0)
        has_history = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _, query, neighbor, direction in records:
            if direction == 0:
                has_history |= src_query_nodes == query
            else:
                has_history |= dst_query_nodes == query

        if not records:
            return current_src_out, current_dst_out, has_history

        event_ids = torch.tensor([record[0] for record in records], dtype=torch.long, device=device)
        edge_src_global = torch.tensor(
            [query if direction == 0 else neighbor for _, query, neighbor, direction in records],
            dtype=torch.long,
            device=device,
        )
        edge_dst_global = torch.tensor(
            [neighbor if direction == 0 else query for _, query, neighbor, direction in records],
            dtype=torch.long,
            device=device,
        )
        node_ids = torch.cat([query_nodes, edge_src_global, edge_dst_global]).unique(sorted=True)
        node_to_local = {int(node): index for index, node in enumerate(node_ids.cpu().tolist())}
        local_src = torch.tensor([node_to_local[int(node)] for node in edge_src_global.cpu()], dtype=torch.long, device=device)
        local_dst = torch.tensor([node_to_local[int(node)] for node in edge_dst_global.cpu()], dtype=torch.long, device=device)
        edge_index = torch.stack([local_src, local_dst])

        node_src_hidden = torch.zeros((node_ids.numel(), self.temporal_dim), dtype=current_src_hidden.dtype, device=device)
        node_dst_hidden = torch.zeros_like(node_src_hidden)
        historical_src, historical_dst = self._historical_node_features(full_data, event_ids, device)
        for row, (edge_src, edge_dst) in enumerate(zip(edge_src_global.tolist(), edge_dst_global.tolist())):
            node_src_hidden[node_to_local[edge_src]] = self.src_linear(historical_src[row])
            node_dst_hidden[node_to_local[edge_dst]] = self.dst_linear(historical_dst[row])

        for batch_index in range(batch_size):
            node_src_hidden[node_to_local[int(src_query_nodes[batch_index])]] = current_src_hidden[batch_index]
            node_dst_hidden[node_to_local[int(dst_query_nodes[batch_index])]] = current_dst_hidden[batch_index]
        node_features = node_src_hidden + node_dst_hidden

        encoded = self.shared_graph_encoder(
            node_features,
            edge_index,
            edge_feats=self._edge_features(full_data, event_ids, device),
        )
        src_local = torch.tensor([node_to_local[int(node)] for node in src_query_nodes], dtype=torch.long, device=device)
        dst_local = torch.tensor([node_to_local[int(node)] for node in dst_query_nodes], dtype=torch.long, device=device)
        encoded_src = encoded[src_local]
        encoded_dst = encoded[dst_local]

        # For single-window: use equal fusion (average of neighbors)
        # If no history, fall back to current features
        encoded_src = torch.where(has_history.unsqueeze(-1), encoded_src, current_src_out)
        encoded_dst = torch.where(has_history.unsqueeze(-1), encoded_dst, current_dst_out)

        return encoded_src, encoded_dst, has_history

    def forward(self, edge_index, t, msg, x, full_data, inference=False, **kwargs) -> tuple[Tensor, Tensor]:
        del msg, inference
        global_event_index = kwargs.get("global_event_index")
        if global_event_index is None:
            raise ValueError("global_event_index is required")
        src, dst = edge_index
        batch_size = src.numel()
        if not isinstance(global_event_index, Tensor):
            raise ValueError("global_event_index must be a Tensor")
        if global_event_index.dtype != torch.long:
            raise ValueError("global_event_index must have dtype torch.long")
        if global_event_index.ndim != 1:
            raise ValueError("global_event_index must be one-dimensional")
        if global_event_index.numel() != batch_size:
            raise ValueError("global_event_index length must equal batch size")

        device = self._module_device()
        src, dst, t = src.to(device), dst.to(device), t.to(device)
        x_src, x_dst = x
        if x_src.size(0) != batch_size:
            x_src, x_dst = x_src[edge_index[0]], x_dst[edge_index[1]]
        x_src, x_dst = x_src.to(device), x_dst.to(device)
        current_src_hidden = self.src_linear(x_src) if self.use_node_feats_in_gnn else self.src_linear(torch.zeros_like(x_src))
        current_dst_hidden = self.dst_linear(x_dst) if self.use_node_feats_in_gnn else self.dst_linear(torch.zeros_like(x_dst))
        current_src_out = self.current_src_out_proj(current_src_hidden)
        current_dst_out = self.current_dst_out_proj(current_dst_hidden)

        sampled = self.neighbor_loader(src, dst, timestamp_ns=t)
        encoded_src, encoded_dst, has_history = self._encode_window(
            sampled, current_src_hidden, current_dst_hidden,
            current_src_out, current_dst_out, full_data, device,
        )

        self.last_scale_mask = has_history.unsqueeze(-1)
        self.neighbor_loader.insert(src, dst, timestamp_ns=t, global_event_index=global_event_index)
        return encoded_src, encoded_dst

    def reset_state(self) -> None:
        self.neighbor_loader.reset_state()
        self.last_scale_mask = None

    def history_state_dict(self) -> Dict[str, Tensor]:
        return self.neighbor_loader.history_state_dict()

    def load_history_state_dict(self, state: Dict[str, Tensor]) -> None:
        self.neighbor_loader.load_history_state_dict(state)

    def get_last_scale_mask(self) -> Optional[Tensor]:
        return None if self.last_scale_mask is None else self.last_scale_mask.clone()
