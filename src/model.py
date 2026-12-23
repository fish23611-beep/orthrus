from provnet_utils import *
from config import *
from typing import Optional

import torch
from runtime.runtime_profiler import get_profiler
import torch.nn as nn

from mstc.time_gap import TimeGapStatistics


class Orthrus(nn.Module):
    def __init__(self,
            encoder: nn.Module,
            decoders: list[nn.Module],
            num_nodes: int,
            in_dim: int,
            out_dim: int,
            use_contrastive_learning: bool,
            device,
            graph_reindexer,
        ):
        super(Orthrus, self).__init__()

        self.encoder = encoder
        self.decoders = nn.ModuleList(decoders)
        self.use_contrastive_learning = use_contrastive_learning
        self.graph_reindexer = graph_reindexer
        
        self.last_h_storage, self.last_h_non_empty_nodes = None, None
        if self.use_contrastive_learning:
            self.last_h_storage = torch.empty((num_nodes, out_dim), device=device)
            self.last_h_non_empty_nodes = torch.tensor([], dtype=torch.long, device=device)
        
    def forward(self, batch, full_data, inference=False):
        train_mode = not inference
        x = (batch.x_src, batch.x_dst)
        edge_index = batch.edge_index

        with torch.set_grad_enabled(train_mode):
            h = self.encoder(
                edge_index=edge_index,
                t=batch.t,
                x=x,
                msg=batch.msg,
                edge_feats=batch.edge_feats if hasattr(batch, "edge_feats") else None,
                full_data=full_data,
                inference=inference,
                edge_types=batch.edge_type,
            )

            h_src, h_dst = (h[edge_index[0]], h[edge_index[1]]) \
                if isinstance(h, torch.Tensor) \
                else h
        
            if x[0].shape[0] != edge_index.shape[1]:
                x = (batch.x_src[edge_index[0]], batch.x_dst[edge_index[1]])
            
            if self.use_contrastive_learning:
                involved_nodes = edge_index.flatten()
                self.last_h_storage[involved_nodes] = torch.cat([h_src, h_dst]).detach()
                self.last_h_non_empty_nodes = torch.cat([involved_nodes, self.last_h_non_empty_nodes]).unique()
            
            # Train mode: loss | Inference mode: edge scores
            loss_or_scores = (torch.zeros(1) if train_mode else \
                torch.zeros(edge_index.shape[1], dtype=torch.float)).to(h_src.device)
            
            for decoder in self.decoders:
                loss = decoder(
                    h_src=h_src,
                    h_dst=h_dst,
                    x=x,
                    edge_index=edge_index,
                    edge_type=batch.edge_type,
                    inference=inference,
                    last_h_storage=self.last_h_storage,
                    last_h_non_empty_nodes=self.last_h_non_empty_nodes,
                )
                if loss.numel() != loss_or_scores.numel():
                    raise TypeError(f"Shapes of loss/score do not match ({loss.numel()} vs {loss_or_scores.numel()})")
                loss_or_scores = loss_or_scores + loss

            return loss_or_scores


class MSTCOrthrus(nn.Module):
    """C4 multi-task wrapper that keeps causal time state beside the encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        edge_decoder: Optional[nn.Module],
        time_gap_decoder: Optional[nn.Module],
        time_gap_statistics: Optional[TimeGapStatistics],
        lambda_time: float = 0.3,
        graph_reindexer=None,
    ) -> None:
        super().__init__()
        if time_gap_decoder is not None and time_gap_statistics is None:
            raise ValueError("A fitted TimeGapStatistics is required when time task is enabled.")
        self.encoder = encoder
        self.edge_decoder = edge_decoder
        self.time_gap_decoder = time_gap_decoder
        self.time_gap_statistics = time_gap_statistics
        self.lambda_time = lambda_time
        self.graph_reindexer = graph_reindexer
        self.last_seen_per_node: dict[int, int] = {}

    @property
    def time_task_enabled(self) -> bool:
        return self.time_gap_decoder is not None

    def reset_state(self) -> None:
        """Reset both C1 encoder history and C4 time history together."""
        if hasattr(self.encoder, "reset_state"):
            self.encoder.reset_state()
        self.last_seen_per_node.clear()

    def forward(self, batch, full_data, inference: bool = False,
                return_event_losses: bool = False) -> dict[str, torch.Tensor]:
        train_mode = not inference
        per_event = inference or return_event_losses
        edge_index = batch.edge_index
        x = (batch.x_src, batch.x_dst)
        batch_size = edge_index.size(1)

        # Targets are derived from the immutable state snapshot before this batch.
        # The returned post-batch state is committed only after both task outputs are computed.
        updated_last_seen = None
        src_target = dst_target = None
        profiler = get_profiler()
        with profiler.timer(
            "training.T_timegap_target", detail=True,
            parent="training.T_forward",
        ), profiler.record_function("MSTC::timegap_target"):
            if self.time_task_enabled:
                src_target, dst_target, updated_last_seen = self.time_gap_statistics.transform_batch(
                    batch, self.last_seen_per_node
                )

        with torch.set_grad_enabled(train_mode):
            batch_global_event_index = getattr(batch, "global_event_index", None)
            encoder_kwargs = dict(edge_types=batch.edge_type)
            # Capability-based check: only pass global_event_index if encoder requires it
            if getattr(self.encoder, "requires_global_event_index", False):
                if batch_global_event_index is None:
                    raise ValueError(
                        "This encoder requires batch.global_event_index, "
                        "but it is not present on the batch."
                    )
                encoder_kwargs["global_event_index"] = batch_global_event_index
            with profiler.timer(
                "training.T_encoder", detail=True, parent="training.T_forward",
            ), profiler.record_function("MSTC::encoder"):
                h = self.encoder(
                    edge_index=edge_index,
                    t=batch.t,
                    x=x,
                    msg=batch.msg,
                    edge_feats=batch.edge_feats if hasattr(batch, "edge_feats") else None,
                    full_data=full_data,
                    inference=inference,
                    **encoder_kwargs,
                )
            h_src, h_dst = (h[edge_index[0]], h[edge_index[1]]) if isinstance(h, torch.Tensor) else h
            if x[0].shape[0] != batch_size:
                x = (batch.x_src[edge_index[0]], batch.x_dst[edge_index[1]])

            with profiler.timer(
                "training.T_loss", detail=True, parent="training.T_forward",
            ), profiler.record_function("MSTC::decoder_and_loss"):
                zero_scalar = h_src.sum() * 0.0
                zero_per_event = zero_scalar.expand(batch_size)
                with profiler.timer(
                    "training.T_edge_head", detail=True, parent="training.T_loss",
                ), profiler.record_function("MSTC::edge_head"):
                    if self.edge_decoder is None:
                        edge_logits = h_src.new_empty((batch_size, 0))
                        loss_type = zero_per_event if per_event else zero_scalar
                    else:
                        edge_logits = self.edge_decoder.logits(h_src, h_dst)
                        loss_type = self.edge_decoder.loss(
                            h_src, h_dst, batch.edge_type, inference=per_event
                        )

                with profiler.timer(
                    "training.T_time_head", detail=True, parent="training.T_loss",
                ), profiler.record_function("MSTC::timegap_head"):
                    if not self.time_task_enabled:
                        src_time_logits = h_src.new_empty((batch_size, 0))
                        dst_time_logits = h_src.new_empty((batch_size, 0))
                        loss_time = zero_per_event if per_event else zero_scalar
                        loss_time_src = zero_per_event if per_event else zero_scalar
                        loss_time_dst = zero_per_event if per_event else zero_scalar
                    else:
                        src_target = src_target.to(h_src.device)
                        dst_target = dst_target.to(h_src.device)
                        src_time_logits, dst_time_logits = self.time_gap_decoder(h_src, h_dst)
                        reduction = "none" if per_event else "mean"
                        loss_time, loss_time_src, loss_time_dst = self.time_gap_decoder.loss(
                            src_time_logits, dst_time_logits, src_target, dst_target,
                            reduction=reduction,
                        )

                score_raw = loss_type + self.lambda_time * loss_time

        if updated_last_seen is not None:
            self.last_seen_per_node = updated_last_seen

        if train_mode:
            if return_event_losses:
                return {
                    "loss": score_raw.mean(), "event_loss": score_raw,
                    "loss_type": loss_type.mean(), "loss_time": loss_time.mean(),
                    "loss_time_src": loss_time_src.mean(), "loss_time_dst": loss_time_dst.mean(),
                }
            return {
                "loss": score_raw,
                "loss_type": loss_type,
                "loss_time": loss_time,
                "loss_time_src": loss_time_src,
                "loss_time_dst": loss_time_dst,
            }
        return {
            "score_raw": score_raw,
            "loss_type": loss_type,
            "loss_time": loss_time,
            "loss_time_src": loss_time_src,
            "loss_time_dst": loss_time_dst,
            "edge_logits": edge_logits,
            "src_time_logits": src_time_logits,
            "dst_time_logits": dst_time_logits,
            "src_time_target": src_target if src_target is not None else torch.empty(0, dtype=torch.long, device=h_src.device),
            "dst_time_target": dst_target if dst_target is not None else torch.empty(0, dtype=torch.long, device=h_src.device),
        }


class MSTCRCDOrthrus(MSTCOrthrus):
    """RCD v1：Type CE + beta*InfoNCE；B/C/D 共享全部参数。"""

    def __init__(self, encoder, edge_decoder, rcd, graph_reindexer=None, *,
                 node_tail=None, nta=None):
        from mstc.rcd_sampler import RelationCandidateSampler
        from mstc.rcd_head import RelationCompatibilityHead
        import math

        super().__init__(encoder, edge_decoder, None, None, 0., graph_reindexer)
        if not hasattr(encoder, "encode_readonly"):
            raise ValueError("RCD 必须使用支持只读快照的多尺度编码器")
        if not math.isfinite(rcd.beta) or rcd.beta < 0:
            raise ValueError("beta 必须有限且非负")
        if not math.isfinite(rcd.temperature) or rcd.temperature <= 0:
            raise ValueError("temperature 必须有限且为正数")
        if min(rcd.k_train, rcd.k_eval) < 1:
            raise ValueError("候选数量必须为正数")
        self.rcd_config = rcd
        self.candidate_sampler = RelationCandidateSampler(rcd.seed, rcd.sampler_version, rcd.sampler_strategy)
        # 独立 CPU RNG；不改变原有共享编码器/Type Head 初始化随机流。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(rcd.seed)
            self.rcd_head = RelationCompatibilityHead(encoder.node_out_dim)
        self.last_rcd_diagnostics = {}
        self.node_tail = node_tail
        self.nta_config = nta

    def reset_state(self):
        super().reset_state()
        self.candidate_sampler.reset_state()
        if self.node_tail is not None:
            self.node_tail.reset_state()

    def checkpoint_identity(self):
        fields = ("beta", "temperature", "k_train", "k_eval", "seed", "sampler_strategy",
                  "sampler_version", "checkpoint_group")
        identity = dict(semantics_version="rcd_v1", **{k: getattr(self.rcd_config, k) for k in fields})
        if self.node_tail is not None:
            identity.update(semantics_version=self.nta_config.version,
                            node_tail=dict(self.nta_config.node_tail),
                            scoring=dict(self.nta_config.scoring),
                            batch_size=self.node_tail.batch_size)
        return identity

    def forward(self, batch, full_data, inference=False, return_event_losses=False,
                nta_scoring=None, cpu_batch=None, include_logits=True):
        from mstc.rcd_loss import contrastive_loss
        from time import perf_counter

        if return_event_losses and not inference and self.node_tail is None:
            raise ValueError("RCD v1 不支持加权事件损失；必须使用 event_mean")
        cfg = self.rcd_config
        candidate_input = batch if cpu_batch is None else cpu_batch
        candidates, pending_catalogue = self.candidate_sampler.prepare_batch(
            candidate_input, cfg.k_eval if inference else cfg.k_train)
        device = next(self.parameters()).device
        mask = candidates.mask.to(device)
        n, k = mask.shape
        with torch.set_grad_enabled(not inference):
            started = perf_counter()
            h_src, h_dst = self.encoder.encode_readonly(
                edge_index=batch.edge_index, t=batch.t, x=(batch.x_src, batch.x_dst),
                msg=None, full_data=full_data, inference=inference,
                global_event_index=batch.global_event_index,
                cpu_history_inputs=(candidate_input.edge_index[0], candidate_input.edge_index[1], candidate_input.t),
            )
            positive_encoder_seconds = perf_counter() - started
            # 候选去重后只调用一次共享三尺度 GNN；不提交任何候选边。
            neg_src = h_src.new_zeros((n, k, h_src.size(-1)))
            neg_dst = h_dst.new_zeros((n, k, h_dst.size(-1)))
            rows, slots = candidates.mask.nonzero(as_tuple=True)
            if rows.numel():
                pairs = candidates.edge_index[rows, slots]
                query = torch.cat((candidate_input.t.detach().cpu()[rows, None], pairs), dim=1)
                unique, inverse = torch.unique(query, dim=0, return_inverse=True)
                first = torch.full((unique.size(0),), rows.numel(), dtype=torch.long)
                first.scatter_reduce_(0, inverse, torch.arange(rows.numel()), reduce="amin")
                hs, hd = self.encoder.encode_readonly(
                    edge_index=unique[:, 1:].t(), t=unique[:, 0],
                    x=(candidates.x_src[rows[first], slots[first]].to(device),
                       candidates.x_dst[rows[first], slots[first]].to(device)),
                    msg=None, full_data=full_data, inference=inference,
                    global_event_index=batch.global_event_index[rows[first].to(batch.global_event_index.device)],
                    cpu_history_inputs=(unique[:, 1], unique[:, 2], unique[:, 0]),
                )
                gpu_rows, gpu_slots, gpu_inverse = (index.to(device) for index in (rows, slots, inverse))
                neg_src[gpu_rows, gpu_slots] = hs[gpu_inverse]
                neg_dst[gpu_rows, gpu_slots] = hd[gpu_inverse]
            encoder_seconds = perf_counter() - started
            rel = batch.edge_type.argmax(-1).to(device)
            started = perf_counter()
            positive = self.rcd_head(h_src, rel, h_dst)
            negative = self.rcd_head(neg_src, rel[:, None].expand(-1, k), neg_dst, mask=mask)
            compatibility_head_seconds = perf_counter() - started
            loss_started = perf_counter()
            loss_rcd, rel_score, valid = contrastive_loss(positive, negative, mask, cfg.temperature)
            info_nce_seconds = perf_counter() - loss_started
            head_seconds = perf_counter() - started
            type_started = perf_counter()
            loss_type = self.edge_decoder.loss(h_src, h_dst, batch.edge_type, inference=True)
            type_seconds = perf_counter() - type_started
            tail_seconds = 0.
            # 导出逐事件 joint；checkpoint 选择器在全 VAL 有效样本上求 RCD 均值。
            joint_event = loss_type + cfg.beta * rel_score
            joint = loss_type.mean() + cfg.beta * loss_rcd
            edge_logits = self.edge_decoder.logits(h_src, h_dst) if inference and include_logits else None
            scoring = self.nta_config.scoring if self.nta_config is not None else nta_scoring
            extra = {}
            objective = joint
            if scoring is not None:
                from mstc.node_tail import aligned_event_score

                # The committed catalogue is still at the microbatch start.
                catalogue = self.candidate_sampler.nodes
                warm = torch.tensor(
                    [src in catalogue and dst in catalogue for src, dst in candidate_input.edge_index.cpu().T.tolist()],
                    device=device, dtype=torch.bool,
                ) if scoring.require_warm_endpoints else torch.ones(n, device=device, dtype=torch.bool)
                aligned, evidence, count = aligned_event_score(
                    loss_type, positive, negative, mask, warm, cfg.temperature, scoring.relation_weight
                )
                if inference:
                    extra = dict(score_nta=aligned, nta_relation_evidence=evidence,
                                 nta_candidate_count=count, nta_cold=~warm)
                elif self.node_tail is not None:
                    tail_started = perf_counter()
                    tail, stats = self.node_tail(aligned, batch.edge_index)
                    tail_seconds = perf_counter() - tail_started
                    objective = joint + self.nta_config.node_tail.coefficient * tail
                    extra = dict(loss_node_tail=tail, node_tail_stats=stats)
                    if return_event_losses:
                        extra["score_nta"] = aligned
        # 统一历史提交在所有正负评分和损失计算之后；无过期表示缓存。
        self.encoder.commit_history(candidate_input.edge_index, candidate_input.t,
                                    candidate_input.global_event_index)
        self.candidate_sampler.commit_prepared(pending_catalogue)
        self.last_rcd_diagnostics = dict(candidates.diagnostics, encoder_seconds=encoder_seconds,
                                         head_seconds=head_seconds,
                                         positive_encoder_seconds=positive_encoder_seconds,
                                         candidate_encoder_seconds=encoder_seconds-positive_encoder_seconds,
                                         compatibility_head_seconds=compatibility_head_seconds,
                                         info_nce_seconds=info_nce_seconds,
                                         type_cpu_seconds=type_seconds, tail_cpu_seconds=tail_seconds)
        result = dict(loss=objective, loss_type=loss_type.mean(), loss_rcd=loss_rcd,
                      loss_joint=joint, rcd_valid_ratio=valid.float().mean(),
                      loss_time=joint * 0., loss_time_src=joint * 0., loss_time_dst=joint * 0.,
                      rcd_diagnostics=self.last_rcd_diagnostics, **extra)
        if inference:
            empty = h_src.new_empty((n, 0))
            # 缺失关系证据为 NaN + false，不能充当零异常；score_raw 保留 Type 原值，后处理再选模式。
            result.update(score_raw=loss_type, loss_type=loss_type, loss_joint=joint_event,
                          loss_rcd=rel_score, score_relation=rel_score.masked_fill(~valid, torch.nan),
                          relation_valid=valid, candidate_count=mask.sum(-1),
                          candidate_ids=candidates.edge_index, candidate_reasons=candidates.reasons,
                          loss_time=torch.zeros_like(loss_type), loss_time_src=torch.zeros_like(loss_type),
                          loss_time_dst=torch.zeros_like(loss_type), edge_logits=edge_logits,
                          src_time_logits=empty, dst_time_logits=empty,
                          src_time_target=torch.empty(0, dtype=torch.long, device=device),
                          dst_time_target=torch.empty(0, dtype=torch.long, device=device))
        return result


class MSTCPhase2SemanticOrthrus(nn.Module):
    """Phase 2 model: EdgeTypeDecoder + BidirectionalSemanticHead + TRAIN triplet weighting.

    RCD negative sampling and CandidateCatalogue are disabled completely.
    """

    def __init__(
        self,
        encoder,
        edge_decoder,
        semantic_head=None,
        *,
        semantic_weight: float = 1.0,
        triplet_weights=None,
        triplet_weight_on_type: bool = True,
        type_label_smoothing: float = 0.0,
        static_kl_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.edge_decoder = edge_decoder
        self.semantic_head = semantic_head
        self.semantic_weight = float(semantic_weight) if semantic_head is not None else 0.0
        self.triplet_weight_on_type = bool(triplet_weight_on_type)
        ls_val = float(type_label_smoothing)
        if not (0.0 <= ls_val < 1.0):
            raise ValueError(f"type_label_smoothing must be in [0, 1), got {type_label_smoothing}")
        self.type_label_smoothing = ls_val
        kl_w = float(static_kl_weight)
        if kl_w < 0.0:
            raise ValueError(f"static_kl_weight must be >= 0.0, got {static_kl_weight}")
        self.static_kl_weight = kl_w
        weights = (
            torch.ones(90, dtype=torch.float32)
            if triplet_weights is None
            else torch.as_tensor(triplet_weights, dtype=torch.float32)
        )
        self.register_buffer("triplet_weights", weights)

    def reset_state(self) -> None:
        self.encoder.reset_state()

    def set_triplet_weights(self, weights) -> None:
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.triplet_weights.device)
        if w.shape != (90,):
            raise ValueError(f"Expected (90,) triplet weights, got {tuple(w.shape)}")
        self.triplet_weights.copy_(w)

    @staticmethod
    def _module_has_dropout_or_bn(module: nn.Module) -> bool:
        return any(
            isinstance(
                m,
                (
                    nn.Dropout,
                    nn.Dropout1d,
                    nn.Dropout2d,
                    nn.Dropout3d,
                    nn.AlphaDropout,
                    nn.FeatureAlphaDropout,
                    nn.modules.batchnorm._BatchNorm,
                ),
            )
            for m in module.modules()
        )

    def compute_static_kl_loss(
        self,
        logits_full: torch.Tensor,
        cur_src: torch.Tensor,
        cur_dst: torch.Tensor,
        asym_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Asymmetric Static-KL regularization KL(stopgrad(p_static) || p_full)."""
        mask = asym_mask.bool()
        if not bool(mask.any()):
            return logits_full.new_zeros((), dtype=torch.float32)

        need_eval_switch = self._module_has_dropout_or_bn(self.edge_decoder)
        saved_modes = None
        if need_eval_switch:
            saved_modes = [(m, m.training) for m in self.edge_decoder.modules()]
            self.edge_decoder.eval()
        try:
            with torch.no_grad():
                if getattr(self.encoder, "residual_ln_align", False):
                    h_static_src = self.encoder.ln_out(cur_src[mask])
                    h_static_dst = self.encoder.ln_out(cur_dst[mask])
                else:
                    h_static_src = cur_src[mask]
                    h_static_dst = cur_dst[mask]
                logits_static = self.edge_decoder.logits(h_static_src, h_static_dst)
                p_static = torch.nn.functional.softmax(logits_static.float(), dim=-1)
        finally:
            if saved_modes is not None:
                for m, was_training in saved_modes:
                    m.train(was_training)

        log_p_full = torch.nn.functional.log_softmax(logits_full.float(), dim=-1)
        return torch.nn.functional.kl_div(log_p_full[mask], p_static, reduction="batchmean")

    def forward(
        self,
        batch,
        full_data,
        inference: bool = False,
        update_history: bool = True,
        return_diagnostics: bool = False,
    ):
        device = next(self.edge_decoder.parameters()).device
        src_d = batch.src.to(device)
        dst_d = batch.dst.to(device)
        edge_index = torch.stack((src_d, dst_d), dim=0)

        x_src = batch.node_features[src_d]
        x_dst = batch.node_features[dst_d]
        c_src = batch.node_clusters[src_d]
        c_dst = batch.node_clusters[dst_d]

        edge_type_d = batch.edge_type_index.to(device)
        src_type_d = batch.src_type.to(device)
        dst_type_d = batch.dst_type.to(device)

        h_src, h_dst = self.encoder(
            edge_index=edge_index,
            t=batch.t,
            msg=None,
            x=(x_src, x_dst),
            full_data=full_data,
            inference=inference,
            global_event_index=batch.global_event_index,
            update_history=update_history,
        )

        if return_diagnostics and hasattr(self.edge_decoder, "hidden_and_logits"):
            z_hid, edge_logits = self.edge_decoder.hidden_and_logits(h_src, h_dst)
        else:
            z_hid = None
            edge_logits = self.edge_decoder.logits(h_src, h_dst)
        # Apply label smoothing strictly during training; keep eval/VAL/TEST exact NLL (-log p).
        type_ls = self.type_label_smoothing if (self.training and not inference) else 0.0
        loss_type_ev = torch.nn.functional.cross_entropy(
            edge_logits, edge_type_d, reduction="none", label_smoothing=type_ls
        )
        if self.semantic_head is not None:
            sem = self.semantic_head(
                h_src,
                h_dst,
                edge_type_d,
                src_type_d,
                dst_type_d,
                c_src,
                c_dst,
                inference=inference,
            )
            loss_sem_ev = sem["loss_semantic"]
            loss_fwd_ev = sem["loss_fwd"]
            loss_bwd_ev = sem["loss_bwd"]
            score_phase2_ev = loss_type_ev + self.semantic_weight * loss_sem_ev

            tids = src_type_d * 30 + dst_type_d * 10 + edge_type_d
            w = self.triplet_weights[tids]
            if self.triplet_weight_on_type:
                loss = (w * score_phase2_ev).sum() / w.sum().clamp_min(1e-6)
            else:
                # Keep edge_type CE unweighted to match ORTHRUS Bayes-optimal relation priors.
                loss_sem_w = (w * loss_sem_ev).sum() / w.sum().clamp_min(1e-6)
                loss = loss_type_ev.mean() + self.semantic_weight * loss_sem_w
        else:
            loss_sem_ev = torch.zeros_like(loss_type_ev)
            loss_fwd_ev = loss_sem_ev
            loss_bwd_ev = loss_sem_ev
            score_phase2_ev = loss_type_ev
            loss = loss_type_ev.mean()

        aux = getattr(self.encoder, "last_static_aux", None)
        if hasattr(self.encoder, "last_static_aux"):
            self.encoder.last_static_aux = None
        if self.training and (not inference) and self.static_kl_weight > 0.0:
            if aux is None:
                raise RuntimeError("Static-KL requires encoder.last_static_aux during training")
            asym_mask = aux["asym_mask"]
            asym_count = asym_mask.sum()
            loss_cons = self.compute_static_kl_loss(
                edge_logits, aux["cur_src"], aux["cur_dst"], asym_mask
            )
            loss = loss + self.static_kl_weight * loss_cons
        else:
            asym_count = edge_logits.new_zeros((), dtype=torch.long)
            loss_cons = edge_logits.new_zeros((), dtype=torch.float32)

        result = {
            "loss": loss,
            "loss_type": loss_type_ev.mean(),
            "loss_semantic": loss_sem_ev.mean(),
            "loss_cons": loss_cons,
            "asym_mask_count": asym_count,
            "loss_fwd": loss_fwd_ev.mean(),
            "loss_bwd": loss_bwd_ev.mean(),
            "score_phase2": score_phase2_ev.mean(),
        }
        if return_diagnostics:
            result["edge_logits"] = edge_logits.detach()
            if z_hid is not None:
                result["z_hid"] = z_hid.detach()
        if inference:
            if self.semantic_head is not None:
                fwd_rank = sem["fwd_rank"]
                bwd_rank = sem["bwd_rank"]
            else:
                fwd_rank = torch.zeros(loss_type_ev.size(0), dtype=torch.long, device=device)
                bwd_rank = torch.zeros(loss_type_ev.size(0), dtype=torch.long, device=device)
            result.update(
                score_raw=score_phase2_ev,
                score_phase2=score_phase2_ev,
                loss_type=loss_type_ev,
                loss_semantic=loss_sem_ev,
                loss_fwd=loss_fwd_ev,
                loss_bwd=loss_bwd_ev,
                fwd_rank=fwd_rank,
                bwd_rank=bwd_rank,
            )
        return result
