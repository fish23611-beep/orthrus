from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
from time import perf_counter
from runtime.runtime_profiler import get_profiler

import torch
from torch import Tensor, nn


_SCALE_NAMES = ("short", "medium", "long")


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


def compute_static_kl_asym_mask(
    has_history_src: Tensor,
    has_history_dst: Tensor,
    history_drop_src: Optional[Tensor],
    history_drop_dst: Optional[Tensor],
    feat_drop_src: Optional[Tensor],
    feat_drop_dst: Optional[Tensor],
) -> Tensor:
    """Compute asymmetric Static-KL mask after history_drop and excluding feat_drop."""
    has_s = has_history_src.bool()
    has_d = has_history_dst.bool()
    hdrop_s = history_drop_src.bool() if history_drop_src is not None else torch.zeros_like(has_s)
    hdrop_d = history_drop_dst.bool() if history_drop_dst is not None else torch.zeros_like(has_d)
    fdrop_s = feat_drop_src.bool() if feat_drop_src is not None else torch.zeros_like(has_s)
    fdrop_d = feat_drop_dst.bool() if feat_drop_dst is not None else torch.zeros_like(has_d)
    effective_src = has_s & (~hdrop_s)
    effective_dst = has_d & (~hdrop_d)
    clean_static = (~fdrop_s) & (~fdrop_d)
    return (effective_src ^ effective_dst) & clean_static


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
        node_dropout: float = 0.0,
        history_drop_prob: float = 0.0,
        endpoint_independent_gate: bool = False,
        fast_vectorized_history: bool = False,
        residual_ln_align: bool = False,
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
        self.node_dropout = float(node_dropout)
        self.history_drop_prob = float(history_drop_prob)
        self.endpoint_independent_gate = bool(endpoint_independent_gate)
        self.fast_vectorized_history = bool(fast_vectorized_history)
        self.residual_ln_align = bool(residual_ln_align)
        if isinstance(edge_features, str):
            edge_features = edge_features.split(",")
        self.edge_features = tuple(feature.strip() for feature in edge_features if feature.strip())

        self.src_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.dst_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.current_src_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        self.current_dst_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        if self.residual_ln_align:
            self.ln_static_src = nn.LayerNorm(self.node_out_dim)
            self.ln_static_dst = nn.LayerNorm(self.node_out_dim)
            self.ln_hist = nn.LayerNorm(self.node_out_dim)
            self.ln_out = nn.LayerNorm(self.node_out_dim)
        if self.endpoint_independent_gate:
            self.gate_mlp = None
            self.src_gate_mlp = nn.Sequential(
                nn.Linear(4 * self.node_out_dim, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, 3),
            )
            self.dst_gate_mlp = nn.Sequential(
                nn.Linear(4 * self.node_out_dim, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, 3),
            )
        else:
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
        self.last_static_aux: Optional[Dict[str, Tensor]] = None

    def encode_static(self, x_src: Tensor, x_dst: Tensor) -> tuple[Tensor, Tensor]:
        """Compute exact cold-start static endpoint embeddings (no historical GNN)."""
        cur_src_h = self.src_linear(x_src) if self.use_node_feats_in_gnn else self.src_linear(torch.zeros_like(x_src))
        cur_dst_h = self.dst_linear(x_dst) if self.use_node_feats_in_gnn else self.dst_linear(torch.zeros_like(x_dst))
        cur_src_out = self.current_src_out_proj(cur_src_h)
        cur_dst_out = self.current_dst_out_proj(cur_dst_h)
        if self.residual_ln_align:
            return self.ln_out(self.ln_static_src(cur_src_out)), self.ln_out(self.ln_static_dst(cur_dst_out))
        return cur_src_out, cur_dst_out

    def _encode_scale_fast(
        self,
        scale_index: int,
        sampled: Dict[str, Tensor],
        current_src_out: Tensor,
        current_dst_out: Tensor,
        full_data: Any,
        device: torch.device,
        *,
        src_feat_drop: Optional[Tensor] = None,
        dst_feat_drop: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Vectorized zero-loop historical subgraph encoder on device."""
        scale = _SCALE_NAMES[scale_index]
        mask_d = sampled[f"{scale}_mask"].to(device)
        src_q_idx = sampled["src_query_index"].to(device)
        dst_q_idx = sampled["dst_query_index"].to(device)

        src_has = mask_d[src_q_idx].any(dim=-1)
        dst_has = mask_d[dst_q_idx].any(dim=-1)

        nz = mask_d.nonzero(as_tuple=False)
        if nz.numel() == 0:
            if self.residual_ln_align:
                return torch.zeros_like(current_src_out), torch.zeros_like(current_dst_out), src_has, dst_has
            return current_src_out, current_dst_out, src_has, dst_has

        nbr_d = sampled[f"{scale}_neighbor_id"].to(device)
        eid_d = sampled[f"{scale}_event_id"].to(device)
        q_global = sampled["query_nodes"].to(device)

        q_row = nz[:, 0]
        k_col = nz[:, 1]
        valid_nbr = nbr_d[q_row, k_col]
        valid_eid = eid_d[q_row, k_col]

        all_global = torch.cat((q_global, valid_nbr), dim=0)
        uniq_nodes, inv = torch.unique(all_global, sorted=True, return_inverse=True)
        num_q = q_global.numel()
        local_q = inv[:num_q]
        local_nbr = inv[num_q:]
        local_q_edge = local_q[q_row]

        # Direct all <t historical neighbors into query node so TransformerConv strictly
        # aggregates causal historical context without cross-endpoint dst leakage.
        hist_edge_index = torch.stack((local_nbr, local_q_edge), dim=0)

        if hasattr(full_data, "node_features"):
            raw_x = full_data.node_features[uniq_nodes]
        else:
            raw_x = full_data.x_src[valid_eid[:1]].new_zeros((uniq_nodes.numel(), self.in_dim))

        if not self.use_node_feats_in_gnn:
            raw_x = torch.zeros_like(raw_x)

        x_local = 0.5 * (self.src_linear(raw_x) + self.dst_linear(raw_x))
        if self.training and self.node_dropout > 0.0:
            if src_feat_drop is not None and src_feat_drop.any():
                x_local = x_local.clone()
                x_local[local_q[src_q_idx[src_feat_drop]]] = 0.0
            if dst_feat_drop is not None and dst_feat_drop.any():
                if not (src_feat_drop is not None and src_feat_drop.any()):
                    x_local = x_local.clone()
                x_local[local_q[dst_q_idx[dst_feat_drop]]] = 0.0
        if self.use_scale_embedding:
            x_local = x_local + self.scale_embedding.weight[scale_index].unsqueeze(0)

        edge_feats: Optional[Tensor] = None
        if self.edge_features:
            if hasattr(full_data, "all_edge_type_idx") and hasattr(full_data, "edge_type_eye"):
                hist_rels = full_data.all_edge_type_idx[valid_eid].long()
                edge_feats = full_data.edge_type_eye[hist_rels]
            else:
                edge_feats = self._edge_features(full_data, valid_eid.cpu(), device)

        out_local = self.shared_graph_encoder(x_local, hist_edge_index, edge_feats=edge_feats)
        if self.residual_ln_align:
            out_norm = self.ln_hist(out_local)
            zeros_s = torch.zeros_like(current_src_out)
            zeros_d = torch.zeros_like(current_dst_out)
            enc_src = torch.where(src_has.unsqueeze(-1), out_norm[local_q[src_q_idx]], zeros_s)
            enc_dst = torch.where(dst_has.unsqueeze(-1), out_norm[local_q[dst_q_idx]], zeros_d)
        else:
            enc_src = torch.where(src_has.unsqueeze(-1), out_local[local_q[src_q_idx]], current_src_out)
            enc_dst = torch.where(dst_has.unsqueeze(-1), out_local[local_q[dst_q_idx]], current_dst_out)
        return enc_src, enc_dst, src_has, dst_has

    def _forward_phase2(
        self,
        edge_index: Tensor,
        t: Tensor,
        x: tuple[Tensor, Tensor],
        full_data: Any,
        *,
        global_event_index: Tensor,
        update_history: bool = True,
    ) -> tuple[Tensor, Tensor]:
        device = self._module_device()
        batch_size = int(edge_index.size(1))
        src = edge_index[0].cpu()
        dst = edge_index[1].cpu()

        x_src, x_dst = x
        if x_src.size(0) != batch_size:
            x_src = x_src[src.to(x_src.device)]
            x_dst = x_dst[dst.to(x_dst.device)]
        x_src = x_src.to(device)
        x_dst = x_dst.to(device)

        src_hist_drop = dst_hist_drop = None
        src_feat_drop = dst_feat_drop = None
        if self.training:
            if self.history_drop_prob > 0.0:
                src_hist_drop = torch.rand(batch_size, device=device) < self.history_drop_prob
                dst_hist_drop = torch.rand(batch_size, device=device) < self.history_drop_prob
            if self.node_dropout > 0.0:
                src_feat_drop = torch.rand(batch_size, device=device) < self.node_dropout
                dst_feat_drop = torch.rand(batch_size, device=device) < self.node_dropout
                if src_hist_drop is not None:
                    src_feat_drop = src_feat_drop & (~src_hist_drop)
                if dst_hist_drop is not None:
                    dst_feat_drop = dst_feat_drop & (~dst_hist_drop)
                if src_feat_drop.any():
                    x_src = x_src.masked_fill(src_feat_drop.unsqueeze(-1), 0.0)
                if dst_feat_drop.any():
                    x_dst = x_dst.masked_fill(dst_feat_drop.unsqueeze(-1), 0.0)

        current_src_hidden = (
            self.src_linear(x_src) if self.use_node_feats_in_gnn else self.src_linear(torch.zeros_like(x_src))
        )
        current_dst_hidden = (
            self.dst_linear(x_dst) if self.use_node_feats_in_gnn else self.dst_linear(torch.zeros_like(x_dst))
        )
        current_src_out = self.current_src_out_proj(current_src_hidden)
        current_dst_out = self.current_dst_out_proj(current_dst_hidden)
        if self.residual_ln_align:
            cur_src = self.ln_static_src(current_src_out)
            cur_dst = self.ln_static_dst(current_dst_out)
        else:
            cur_src = current_src_out
            cur_dst = current_dst_out

        sampled = self.neighbor_loader(src, dst, timestamp_ns=t.cpu())

        scale_src, scale_dst, src_masks, dst_masks = [], [], [], []
        for scale_index in range(3):
            if self.fast_vectorized_history:
                es, ed, sm, dm = self._encode_scale_fast(
                    scale_index,
                    sampled,
                    cur_src,
                    cur_dst,
                    full_data,
                    device,
                    src_feat_drop=src_feat_drop,
                    dst_feat_drop=dst_feat_drop,
                )
            else:
                es, ed, joint_m = self._encode_scale(
                    scale_index,
                    sampled,
                    current_src_hidden,
                    current_dst_hidden,
                    cur_src,
                    cur_dst,
                    full_data,
                    device,
                )
                sm = dm = joint_m
            scale_src.append(es)
            scale_dst.append(ed)
            src_masks.append(sm)
            dst_masks.append(dm)

        h_src_stack = torch.stack(scale_src, dim=1)
        h_dst_stack = torch.stack(scale_dst, dim=1)
        raw_src_scale_mask = torch.stack(src_masks, dim=1)
        raw_dst_scale_mask = torch.stack(dst_masks, dim=1)
        has_history_src = raw_src_scale_mask.any(dim=-1)
        has_history_dst = raw_dst_scale_mask.any(dim=-1)
        src_scale_mask = raw_src_scale_mask
        dst_scale_mask = raw_dst_scale_mask
        if src_hist_drop is not None:
            src_scale_mask = src_scale_mask & (~src_hist_drop.unsqueeze(-1))
        if dst_hist_drop is not None:
            dst_scale_mask = dst_scale_mask & (~dst_hist_drop.unsqueeze(-1))

        if self.endpoint_independent_gate and self.fusion == "gated":
            src_gate_in = torch.cat(
                [h_src_stack[:, 0], h_src_stack[:, 1], h_src_stack[:, 2], cur_src], dim=-1
            )
            dst_gate_in = torch.cat(
                [h_dst_stack[:, 0], h_dst_stack[:, 1], h_dst_stack[:, 2], cur_dst], dim=-1
            )
            src_w = _masked_softmax_with_fallback(self.src_gate_mlp(src_gate_in), src_scale_mask)
            dst_w = _masked_softmax_with_fallback(self.dst_gate_mlp(dst_gate_in), dst_scale_mask)
            h_src = (src_w.unsqueeze(-1) * h_src_stack).sum(dim=1)
            h_dst = (dst_w.unsqueeze(-1) * h_dst_stack).sum(dim=1)
            self.last_gate_weights = 0.5 * (src_w.detach() + dst_w.detach())
        elif self.fusion == "gated" and self.gate_mlp is not None:
            joint_mask = src_scale_mask | dst_scale_mask
            gate_in = torch.cat(
                [
                    h_src_stack[:, 0], h_dst_stack[:, 0],
                    h_src_stack[:, 1], h_dst_stack[:, 1],
                    h_src_stack[:, 2], h_dst_stack[:, 2],
                    cur_src, cur_dst,
                ],
                dim=-1,
            )
            w = _masked_softmax_with_fallback(self.gate_mlp(gate_in), joint_mask)
            h_src = (w.unsqueeze(-1) * h_src_stack).sum(dim=1)
            h_dst = (w.unsqueeze(-1) * h_dst_stack).sum(dim=1)
            self.last_gate_weights = w.detach().clone()
        else:
            src_cnt = src_scale_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            dst_cnt = dst_scale_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            src_w = src_scale_mask.float() / src_cnt
            dst_w = dst_scale_mask.float() / dst_cnt
            h_src = (src_w.unsqueeze(-1) * h_src_stack).sum(dim=1)
            h_dst = (dst_w.unsqueeze(-1) * h_dst_stack).sum(dim=1)
            self.last_gate_weights = 0.5 * (src_w.detach() + dst_w.detach())

        if self.residual_ln_align:
            has_any_src = src_scale_mask.any(dim=-1, keepdim=True)
            has_any_dst = dst_scale_mask.any(dim=-1, keepdim=True)
            h_hist_src = torch.where(has_any_src, h_src, torch.zeros_like(cur_src))
            h_hist_dst = torch.where(has_any_dst, h_dst, torch.zeros_like(cur_dst))
            if src_feat_drop is not None and src_feat_drop.any():
                cur_src_eff = torch.where(
                    src_feat_drop.unsqueeze(-1) & has_any_src,
                    torch.zeros_like(cur_src),
                    cur_src,
                )
            else:
                cur_src_eff = cur_src
            if dst_feat_drop is not None and dst_feat_drop.any():
                cur_dst_eff = torch.where(
                    dst_feat_drop.unsqueeze(-1) & has_any_dst,
                    torch.zeros_like(cur_dst),
                    cur_dst,
                )
            else:
                cur_dst_eff = cur_dst
            h_src = self.ln_out(cur_src_eff + h_hist_src)
            h_dst = self.ln_out(cur_dst_eff + h_hist_dst)
        else:
            h_src = torch.where(~src_scale_mask.any(dim=-1, keepdim=True), current_src_out, h_src)
            h_dst = torch.where(~dst_scale_mask.any(dim=-1, keepdim=True), current_dst_out, h_dst)

        if self.training:
            asym_mask = compute_static_kl_asym_mask(
                has_history_src,
                has_history_dst,
                src_hist_drop,
                dst_hist_drop,
                src_feat_drop,
                dst_feat_drop,
            )
            self.last_static_aux = {
                "cur_src": cur_src.detach(),
                "cur_dst": cur_dst.detach(),
                "has_history_src": has_history_src.detach(),
                "has_history_dst": has_history_dst.detach(),
                "asym_mask": asym_mask.detach(),
            }
        else:
            self.last_static_aux = None
        self.last_scale_mask = (src_scale_mask | dst_scale_mask).detach().clone()

        if update_history:
            self.commit_history(edge_index, t, global_event_index)
        return h_src, h_dst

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

    def _full_columns(self, full_data: Any, fields, event_ids: Tensor, device: torch.device):
        lookup = getattr(full_data, "get_event_columns", None)
        if lookup is not None:
            return tuple(column.to(device) for column in lookup(fields, event_ids))
        return tuple(self._full_values(full_data, field, event_ids, device) for field in fields)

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
            return self._full_columns(full_data, ("x_src", "x_dst"), event_ids, device)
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
            full_src_values, full_dst_values, full_timestamp_values = self._full_columns(
                full_data, ("src", "dst", "t"), lookup_event_ids, cpu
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

        records = [tuple(row) for row in candidate_values[:, :4].tolist()]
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
        local_index = torch.searchsorted(node_ids, query_nodes)
        MultiScaleOrthrusEncoder._assign_local_last_write(node_hidden, local_index, current_hidden)

    @staticmethod
    def _assign_local_last_write(node_hidden, local_index, current_hidden):
        if local_index.numel() == 0:
            return
        unique_index, inverse = torch.unique(local_index, return_inverse=True)
        rows = torch.arange(
            local_index.numel(), dtype=torch.long, device=local_index.device
        )
        last_row = torch.full_like(unique_index, -1)
        last_row.scatter_reduce_(0, inverse, rows, reduce="amax")
        device = current_hidden.device
        node_hidden[unique_index.to(device)] = current_hidden.index_select(0, last_row.to(device))

    @staticmethod
    def _live_history_writes(local_indices, current_indices):
        """Keep the last history row per endpoint unless the batch overwrites it."""
        overwritten = set(current_indices.tolist())
        live = []
        indices = local_indices.tolist()
        for row in range(len(indices) - 1, -1, -1):
            node = indices[row]
            if node not in overwritten:
                live.append((row, node))
                overwritten.add(node)
        return reversed(live)

    @staticmethod
    def _write_live_history(target, layer, features, writes):
        indices, values = [], []
        for row, index in writes:
            indices.append(index)
            # Keep the original single-row FP32 operations and their order.
            values.append(layer(features[row]))
        if indices:
            target.index_copy_(0, torch.tensor(indices, device=target.device), torch.stack(values))

    def _encode_scale(
        self,
        scale_index: int,
        sampled: Dict[str, Tensor],
        current_src_hidden: Tensor,
        current_dst_hidden: Tensor,
        current_src_out: Tensor,
        current_dst_out: Tensor,
        full_data: Any,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        scale = _SCALE_NAMES[scale_index]
        profiler = get_profiler()
        with profiler.timer(
            f"training.scan_scale.{scale}.total", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.record_function(f"MSTC::scan_scale.{scale}"):
            records = self._scan_scale(scale, sampled, full_data, device)
        construct_started = perf_counter() if profiler.detail_active else None
        # Integer graph bookkeeping stays on CPU.  In particular, avoid one
        # CUDA equality kernel per historical record and scalar D2H reads per
        # node.  Record order and every floating point operation stay intact.
        query_nodes_cpu = sampled['query_nodes'].detach().cpu()
        src_queries_cpu = query_nodes_cpu[sampled['src_query_index'].cpu()]
        dst_queries_cpu = query_nodes_cpu[sampled['dst_query_index'].cpu()]
        with profiler.record_function(f"MSTC::encoder.{scale}.history_mask_loop"):
            src_history_queries = torch.tensor([r[1] for r in records if r[3] == 0], dtype=torch.long)
            dst_history_queries = torch.tensor([r[1] for r in records if r[3] == 1], dtype=torch.long)
            src_has_history = torch.isin(src_queries_cpu, src_history_queries).to(device)
            dst_has_history = torch.isin(dst_queries_cpu, dst_history_queries).to(device)

        if not records:
            profiler.record_batch_stat(f"{scale}_graph_nodes", 0)
            profiler.record_batch_stat(f"{scale}_graph_edges", 0)
            if self.residual_ln_align:
                return torch.zeros_like(current_src_out), torch.zeros_like(current_dst_out), src_has_history | dst_has_history
            return current_src_out, current_dst_out, src_has_history | dst_has_history

        with profiler.record_function(f"MSTC::encoder.{scale}.graph_tensor_build"):
            event_ids = torch.tensor([record[0] for record in records], dtype=torch.long)
            edge_src_cpu = torch.tensor(
                [query if direction == 0 else neighbor for _, query, neighbor, direction in records],
                dtype=torch.long,
            )
            edge_dst_cpu = torch.tensor(
                [neighbor if direction == 0 else query for _, query, neighbor, direction in records],
                dtype=torch.long,
            )
            node_ids_cpu = torch.cat([query_nodes_cpu, edge_src_cpu, edge_dst_cpu]).unique(sorted=True)
            local_src_cpu = torch.searchsorted(node_ids_cpu, edge_src_cpu)
            local_dst_cpu = torch.searchsorted(node_ids_cpu, edge_dst_cpu)
            src_lookup = torch.searchsorted(node_ids_cpu, src_queries_cpu)
            dst_lookup = torch.searchsorted(node_ids_cpu, dst_queries_cpu)
            edge_index = torch.stack((local_src_cpu, local_dst_cpu)).to(device)

            node_src_hidden = torch.zeros((node_ids_cpu.numel(), self.temporal_dim), dtype=current_src_hidden.dtype, device=device)
            node_dst_hidden = torch.zeros_like(node_src_hidden)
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
            f"training.history_projection.{scale}", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.record_function(f"MSTC::encoder.{scale}.history_linear_loop"):
            # Later overwrites give these rows zero gradient. Keep each linear's
            # live FP32 calls and their relative order, including its current call.
            project_history = getattr(full_data, "project_history", None)
            if project_history is not None:
                project_history(self.src_linear, node_src_hidden, historical_src, event_ids,
                                self._live_history_writes(local_src_cpu, src_lookup))
                project_history(self.dst_linear, node_dst_hidden, historical_dst, event_ids,
                                self._live_history_writes(local_dst_cpu, dst_lookup))
            elif getattr(full_data, "compact_history_projection", False):
                self._write_live_history(node_src_hidden, self.src_linear, historical_src,
                                         self._live_history_writes(local_src_cpu, src_lookup))
                self._write_live_history(node_dst_hidden, self.dst_linear, historical_dst,
                                         self._live_history_writes(local_dst_cpu, dst_lookup))
            else:
                for row, (src_local, dst_local) in enumerate(zip(local_src_cpu.tolist(), local_dst_cpu.tolist())):
                    node_src_hidden[src_local] = self.src_linear(historical_src[row])
                    node_dst_hidden[dst_local] = self.dst_linear(historical_dst[row])

        with profiler.record_function(f"MSTC::encoder.{scale}.current_assign_loop"):
            self._assign_local_last_write(node_src_hidden, src_lookup, current_src_hidden)
            self._assign_local_last_write(node_dst_hidden, dst_lookup, current_dst_hidden)
        node_features = node_src_hidden + node_dst_hidden
        if self.use_scale_embedding:
            scale_ids = torch.full((node_ids_cpu.numel(),), scale_index, dtype=torch.long, device=device)
            node_features = node_features + self.scale_embedding(scale_ids)

        with profiler.timer(
            f"training.feature_gather.{scale}.edge", detail=True,
            parent=f"training.encode_scale.{scale}.total",
        ), profiler.cuda_timer(
            f"training.feature_gather.{scale}.edge_cuda_interval", detail=True,
            parent=f"training.feature_gather.{scale}.edge",
        ), profiler.record_function(f"MSTC::encoder.{scale}.edge_feature_gather"):
            gathered_edge_features = self._edge_features(full_data, event_ids, device)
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
                edge_feats=gathered_edge_features,
            )
        result_started = perf_counter() if profiler.detail_active else None
        src_local = src_lookup.to(device)
        dst_local = dst_lookup.to(device)
        encoded_src = encoded[src_local]
        encoded_dst = encoded[dst_local]
        if self.residual_ln_align:
            encoded_src = torch.where(src_has_history.unsqueeze(-1), self.ln_hist(encoded_src), torch.zeros_like(current_src_out))
            encoded_dst = torch.where(dst_has_history.unsqueeze(-1), self.ln_hist(encoded_dst), torch.zeros_like(current_dst_out))
        else:
            encoded_src = torch.where(src_has_history.unsqueeze(-1), encoded_src, current_src_out)
            encoded_dst = torch.where(dst_has_history.unsqueeze(-1), encoded_dst, current_dst_out)
        if result_started is not None:
            profiler.record(
                f"training.encode_scale.{scale}.result_index",
                perf_counter() - result_started,
                parent=f"training.encode_scale.{scale}.total",
            )
        profiler.record_batch_stat(f"{scale}_graph_nodes", node_ids_cpu.numel())
        profiler.record_batch_stat(f"{scale}_graph_edges", len(records))
        return encoded_src, encoded_dst, src_has_history | dst_has_history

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
        # The indexed sampler keeps history on CPU. When the caller already
        # has CPU edge identities, consume them directly instead of copying
        # CUDA indices back at the next history query.
        cpu_history_inputs = kwargs.get("cpu_history_inputs")
        if cpu_history_inputs is None:
            src, dst, t = src.to(device), dst.to(device), t.to(device)
        else:
            src, dst, t = cpu_history_inputs
        if (
            self.fast_vectorized_history
            or self.endpoint_independent_gate
            or self.node_dropout > 0.0
            or self.history_drop_prob > 0.0
        ):
            return self._forward_phase2(
                edge_index=edge_index,
                t=t,
                x=x,
                full_data=full_data,
                global_event_index=global_event_index,
                update_history=kwargs.get("update_history", True),
            )
        x_src, x_dst = x
        if x_src.size(0) != batch_size:
            x_src, x_dst = x_src[edge_index[0]], x_dst[edge_index[1]]
        x_src, x_dst = x_src.to(device), x_dst.to(device)
        profiler = get_profiler()
        projection_started = perf_counter() if profiler.detail_active else None
        current_src_hidden = self.src_linear(x_src) if self.use_node_feats_in_gnn else self.src_linear(torch.zeros_like(x_src))
        current_dst_hidden = self.dst_linear(x_dst) if self.use_node_feats_in_gnn else self.dst_linear(torch.zeros_like(x_dst))
        current_src_out = self.current_src_out_proj(current_src_hidden)
        current_dst_out = self.current_dst_out_proj(current_dst_hidden)
        if projection_started is not None:
            profiler.record(
                "training.encoder.current_projection",
                perf_counter() - projection_started,
                parent="training.T_encoder",
            )

        with profiler.timer("training.T_neighbor_sample", detail=True,
                            parent="training.T_encoder"), \
                profiler.record_function("MSTC::multiscale_sampling"):
            sampled = self.neighbor_loader(src, dst, timestamp_ns=t)
        scale_src, scale_dst, scale_masks = [], [], []
        for scale_index in range(3):
            scale_name = _SCALE_NAMES[scale_index]
            with profiler.timer(
                f"training.encode_scale.{scale_name}.total", detail=True,
                parent="training.T_encoder",
            ), profiler.record_function(f"MSTC::encode_scale.{scale_name}"):
                encoded_src, encoded_dst, scale_mask = self._encode_scale(
                    scale_index, sampled, current_src_hidden, current_dst_hidden,
                    current_src_out, current_dst_out, full_data, device,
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
