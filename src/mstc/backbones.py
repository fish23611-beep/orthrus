"""Modular GNN backbones and fast vectorized single-scale causal encoder for paper comparisons."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch
from torch import Tensor, nn
from torch_geometric.nn import GATv2Conv

from .history_store import HistoryStore
from .multiscale_sampler import _recency_order_rows


class GATv2Backbone(nn.Module):
    """Two-layer GATv2 backbone mirroring GraphTransformer's constructor and forward API."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        edge_dim: Optional[int],
        dropout: float,
        activation: nn.Module,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.conv1 = GATv2Conv(
            in_dim,
            hid_dim,
            heads=num_heads,
            concat=True,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.conv2 = GATv2Conv(
            hid_dim * num_heads,
            out_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_feats: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        del kwargs
        h = self.activation(self.conv1(x, edge_index, edge_attr=edge_feats))
        h = self.dropout(h)
        return self.conv2(h, edge_index, edge_attr=edge_feats)


class FastRecentNeighborLoader:
    """Zero-loop vectorized single-scale causal recent-K neighbor sampler backed by HistoryStore."""

    def __init__(self, history_store: HistoryStore, budget: int = 24) -> None:
        if int(budget) < 0:
            raise ValueError(f"budget must be non-negative, got {budget}")
        self.history_store = history_store
        self.budget = int(budget)

    def __call__(
        self,
        src: Tensor,
        dst: Tensor,
        timestamp_ns: Tensor,
    ) -> Dict[str, Tensor]:
        batch_size = int(src.numel())
        device = src.device

        src_cpu = src.detach().cpu().long()
        dst_cpu = dst.detach().cpu().long()
        t_cpu = timestamp_ns.detach().cpu().long()

        nodes = torch.cat((src_cpu, dst_cpu))
        query_nodes, inverse = torch.unique(nodes, sorted=True, return_inverse=True)
        q_count = int(query_nodes.numel())
        if q_count > 0:
            t_all = torch.cat((t_cpu, t_cpu))
            reference_time_ns = torch.full(
                (q_count,), torch.iinfo(torch.int64).max, dtype=torch.int64
            )
            reference_time_ns.scatter_reduce_(0, inverse, t_all, reduce="amin")
        else:
            reference_time_ns = torch.zeros(0, dtype=torch.int64)

        history = self.history_store.query(query_nodes, reference_time_ns)
        src_query_index = inverse[:batch_size].clone()
        dst_query_index = inverse[batch_size:].clone()

        timestamps = history["timestamp_ns"].cpu()
        event_ids = history["event_id"].cpu()
        neighbor_ids = history["neighbor_id"].cpu()
        capacity = int(timestamps.size(1))

        if q_count == 0 or self.budget == 0:
            return {
                "query_nodes": query_nodes.to(device),
                "reference_time_ns": reference_time_ns.to(device),
                "src_query_index": src_query_index.to(device),
                "dst_query_index": dst_query_index.to(device),
                "recent_neighbor_id": torch.full(
                    (q_count, self.budget), -1, dtype=torch.int64, device=device
                ),
                "recent_event_id": torch.full(
                    (q_count, self.budget), -1, dtype=torch.int64, device=device
                ),
                "recent_mask": torch.zeros(
                    (q_count, self.budget), dtype=torch.bool, device=device
                ),
            }

        delta = reference_time_ns.unsqueeze(1) - timestamps
        in_range = (timestamps >= 0) & (delta > 0)
        order = _recency_order_rows(timestamps, event_ids, in_range)
        sel_cols = min(self.budget, capacity)
        top_order = order[:, :sel_cols]
        top_mask = in_range.gather(1, top_order)

        selected_neighbor = torch.where(
            top_mask,
            neighbor_ids.gather(1, top_order),
            torch.full(top_order.shape, -1, dtype=torch.int64),
        )
        selected_event_id = torch.where(
            top_mask,
            event_ids.gather(1, top_order),
            torch.full(top_order.shape, -1, dtype=torch.int64),
        )
        selected_mask = top_mask
        if sel_cols < self.budget:
            pad_cols = self.budget - sel_cols
            selected_neighbor = torch.cat(
                (selected_neighbor, torch.full((q_count, pad_cols), -1, dtype=torch.int64)),
                dim=1,
            )
            selected_event_id = torch.cat(
                (selected_event_id, torch.full((q_count, pad_cols), -1, dtype=torch.int64)),
                dim=1,
            )
            selected_mask = torch.cat(
                (selected_mask, torch.zeros((q_count, pad_cols), dtype=torch.bool)),
                dim=1,
            )

        return {
            "query_nodes": query_nodes.to(device),
            "reference_time_ns": reference_time_ns.to(device),
            "src_query_index": src_query_index.to(device),
            "dst_query_index": dst_query_index.to(device),
            "recent_neighbor_id": selected_neighbor.to(device),
            "recent_event_id": selected_event_id.to(device),
            "recent_mask": selected_mask.to(device),
        }

    def insert(
        self,
        src: Tensor,
        dst: Tensor,
        timestamp_ns: Tensor,
        global_event_index: Tensor,
    ) -> None:
        batch_size = int(src.numel())
        direction = torch.zeros(batch_size, dtype=torch.int8)
        self.history_store.insert(
            src=src,
            dst=dst,
            event_id=global_event_index,
            timestamp_ns=timestamp_ns,
            direction=direction,
        )

    def reset_state(self) -> None:
        self.history_store.reset_state()


class FastRecentCausalEncoder(nn.Module):
    """Single-scale vectorized causal encoder without multi-scale splitting or gate MLP."""

    def __init__(
        self,
        shared_graph_encoder: nn.Module,
        neighbor_loader: FastRecentNeighborLoader,
        in_dim: int,
        temporal_dim: int,
        node_out_dim: int,
        use_node_feats_in_gnn: bool = True,
        edge_features: Sequence[str] | str = ("edge_type",),
        device: str | torch.device = "cpu",
        node_dropout: float = 0.0,
        history_drop_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.shared_graph_encoder = shared_graph_encoder
        self.neighbor_loader = neighbor_loader
        self.in_dim = int(in_dim)
        self.temporal_dim = int(temporal_dim)
        self.node_out_dim = int(node_out_dim)
        self.use_node_feats_in_gnn = bool(use_node_feats_in_gnn)
        self.device = torch.device(device)
        self.node_dropout = float(node_dropout)
        self.history_drop_prob = float(history_drop_prob)
        self.requires_global_event_index = True

        if isinstance(edge_features, str):
            edge_features = edge_features.split(",")
        self.edge_features = tuple(
            f.strip() for f in edge_features if f.strip() and f.strip() != "none"
        )

        self.src_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.dst_linear = nn.Linear(self.in_dim, self.temporal_dim)
        self.current_src_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)
        self.current_dst_out_proj = nn.Linear(self.temporal_dim, self.node_out_dim)

    def _module_device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        edge_index: Tensor,
        t: Tensor,
        msg: Any,
        x: tuple[Tensor, Tensor],
        full_data: Any,
        inference: bool = False,
        *,
        global_event_index: Optional[Tensor] = None,
        update_history: bool = True,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        del msg, inference, kwargs
        device = self._module_device()
        batch_size = int(edge_index.size(1))
        src_cpu = edge_index[0].detach().cpu()
        dst_cpu = edge_index[1].detach().cpu()

        x_src, x_dst = x
        if x_src.size(0) != batch_size:
            x_src = x_src[src_cpu.to(x_src.device)]
            x_dst = x_dst[dst_cpu.to(x_dst.device)]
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
            self.src_linear(x_src)
            if self.use_node_feats_in_gnn
            else self.src_linear(torch.zeros_like(x_src))
        )
        current_dst_hidden = (
            self.dst_linear(x_dst)
            if self.use_node_feats_in_gnn
            else self.dst_linear(torch.zeros_like(x_dst))
        )
        current_src_out = self.current_src_out_proj(current_src_hidden)
        current_dst_out = self.current_dst_out_proj(current_dst_hidden)

        sampled = self.neighbor_loader(src_cpu, dst_cpu, t.detach().cpu())
        mask_d = sampled["recent_mask"].to(device)
        src_q_idx = sampled["src_query_index"].to(device)
        dst_q_idx = sampled["dst_query_index"].to(device)

        src_has = mask_d[src_q_idx].any(dim=-1)
        dst_has = mask_d[dst_q_idx].any(dim=-1)
        if src_hist_drop is not None:
            src_has = src_has & (~src_hist_drop)
        if dst_hist_drop is not None:
            dst_has = dst_has & (~dst_hist_drop)

        nz = mask_d.nonzero(as_tuple=False)
        if nz.numel() == 0 or (not src_has.any() and not dst_has.any()):
            h_src, h_dst = current_src_out, current_dst_out
        else:
            nbr_d = sampled["recent_neighbor_id"].to(device)
            eid_d = sampled["recent_event_id"].to(device)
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
            hist_edge_index = torch.stack((local_nbr, local_q_edge), dim=0)

            if hasattr(full_data, "node_features"):
                raw_x = full_data.node_features[uniq_nodes]
            else:
                raw_x = x_src.new_zeros((uniq_nodes.numel(), self.in_dim))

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

            edge_feats: Optional[Tensor] = None
            if self.edge_features:
                if hasattr(full_data, "all_edge_type_idx") and hasattr(full_data, "edge_type_eye"):
                    hist_rels = full_data.all_edge_type_idx[valid_eid].long()
                    edge_feats = full_data.edge_type_eye[hist_rels]

            out_local = self.shared_graph_encoder(x_local, hist_edge_index, edge_feats=edge_feats)
            h_src = torch.where(src_has.unsqueeze(-1), out_local[local_q[src_q_idx]], current_src_out)
            h_dst = torch.where(dst_has.unsqueeze(-1), out_local[local_q[dst_q_idx]], current_dst_out)

        if update_history:
            if global_event_index is None:
                raise ValueError("FastRecentCausalEncoder requires global_event_index when update_history=True")
            self.commit_history(edge_index, t, global_event_index)

        return h_src, h_dst

    def commit_history(
        self,
        edge_index: Tensor,
        t: Tensor,
        global_event_index: Tensor,
    ) -> None:
        self.neighbor_loader.insert(
            edge_index[0].detach().cpu(),
            edge_index[1].detach().cpu(),
            timestamp_ns=t.detach().cpu(),
            global_event_index=global_event_index.detach().cpu(),
        )

    def reset_state(self) -> None:
        self.neighbor_loader.reset_state()
