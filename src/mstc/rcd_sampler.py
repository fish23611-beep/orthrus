"""RCD v1：仅消费因果前缀的确定性关系条件候选，不访问标签或 full_data。"""
from __future__ import annotations

from collections import ChainMap, Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
import math
from time import perf_counter

import torch

from .native_sampler import backend as sampler_backend

SAMPLER_VERSION = "rcd_sampler_v1"


@lru_cache(maxsize=1)
def _event_rank_prefix(version, seed, eid):
    # Pure, bounded hash state; not part of catalogue/checkpoint/deepcopy state.
    return hashlib.blake2b(f'{version}|{seed}|{eid}|'.encode(), digest_size=16)
# 与 config.rel2id 的零基索引一致；这些行为的主体->对象记录在 THEIA 入库时改为对象->主体。
REVERSED_RELATIONS = frozenset({1, 2, 3, 4, 5})


def replacement_endpoint(relation: int) -> int:
    if relation not in range(10):
        raise ValueError("RCD v1 仅支持 THEIA 的十类关系")
    return 0 if relation in REVERSED_RELATIONS else 1


@dataclass
class CandidateBatch:
    edge_index: torch.Tensor  # [B,K,2]；无效槽位 -1
    mask: torch.Tensor
    x_src: torch.Tensor
    x_dst: torch.Tensor
    reasons: list[str]
    diagnostics: dict


class RelationCandidateSampler:
    """按 (时间,event ID) 流式消费真实事件；随机性仅由稳定摘要决定。

    同时刻冲突仅来自调用前已知/当前流前缀中的正例，不向未来查询。
    catalogue 与 GNN 的微批 snapshot 分开：目录固定属性可见，图仍仅提交整批真实边。
    """
    def __init__(self, seed=0, version=SAMPLER_VERSION, strategy="type_role_activity"):
        if version != SAMPLER_VERSION or strategy != "type_role_activity":
            raise ValueError("不支持的候选生成合同")
        self.seed, self.version, self.strategy = int(seed), version, strategy
        self.reset_state()

    def reset_state(self):
        self.nodes = {}
        self.pools = defaultdict(set)
        self.last_key = None
        self.positive_time = None
        self.positives = set()
        self._activity_pools = {}
        self._active_buckets = {}
        self._roles_by_node = {}
        self._node_updates = None

    @staticmethod
    @lru_cache(maxsize=4096)
    def activity_bucket(count):
        return int(math.log2(max(1, count)))

    def _rank(self, eid, node):
        # BLAKE2b streaming is byte-for-byte identical to hashing the full
        # concatenation. The event prefix is shared only within this event.
        state = _event_rank_prefix(self.version, self.seed, eid).copy()
        state.update(str(node).encode())
        return state.digest()

    def prepare_batch(self, batch, k):
        """事务内浅拷贝节点引用表；固定属性保持写时复制，评分后只提交写集。"""
        pending = copy(self)
        # Native dict lookup avoids a Python ChainMap call for every eligible
        # candidate. Only references are copied; entries/features stay COW.
        # The bounded transient table is released when this batch finishes.
        pending.nodes = self.nodes.copy()
        pending._node_updates = {}
        pending.pools = ChainMap({}, self.pools)
        pending._activity_pools = ChainMap({}, self._activity_pools)
        pending._active_buckets = ChainMap({}, self._active_buckets)
        pending._roles_by_node = ChainMap({}, self._roles_by_node)
        pending.positives = set(self.positives)
        candidates = pending.sample_batch(batch, k)
        return candidates, pending

    def commit_prepared(self, pending):
        self.nodes.update(pending._node_updates)
        self.pools.update(pending.pools.maps[0])
        self._activity_pools.update(pending._activity_pools.maps[0])
        self._active_buckets.update(pending._active_buckets.maps[0])
        self._roles_by_node.update(pending._roles_by_node.maps[0])
        self.last_key, self.positive_time = pending.last_key, pending.positive_time
        self.positives = pending.positives

    def observe_batch(self, batch):
        """只预热真实目录，不生成无用负例；顺序和登记规则与 sample_batch 完全一致。"""
        edges = batch.edge_index.detach().cpu().t().tolist()
        xs, xd = batch.x_src.detach().cpu(), batch.x_dst.detach().cpu()
        if xs.size(0) != len(edges):
            xs, xd = xs[batch.edge_index[0].cpu()], xd[batch.edge_index[1].cpu()]
        types = zip(batch.src_type.cpu().tolist(), batch.dst_type.cpu().tolist())
        rows = zip(edges, batch.edge_type.cpu().argmax(-1).tolist(), batch.t.cpu().tolist(),
                   batch.global_event_index.cpu().tolist(), types)
        for i, ((src, dst), rel, timestamp, eid, node_types) in enumerate(rows):
            self._begin_event(src, dst, rel, timestamp, eid)
            self._observe_true(src, dst, rel, timestamp, node_types, xs[i], xd[i])
            self.last_key = (timestamp, eid)

    def _begin_event(self, src, dst, rel, timestamp, eid):
        if self.last_key is not None and (timestamp, eid) <= self.last_key:
            raise ValueError("候选目录必须按严格递增 (timestamp,event ID) 消费；新 replay 前请 reset_state")
        if timestamp != self.positive_time:
            self.positives.clear()
            self.positive_time = timestamp
        self.positives.add((src, rel, dst))

    @staticmethod
    def _owned_set(mapping, key):
        """Copy a touched set once per transaction; never mutate its parent."""
        if isinstance(mapping, ChainMap):
            own = mapping.maps[0]
            if key not in own:
                own[key] = set(mapping.get(key, ()))
            return own[key]
        if key not in mapping:
            mapping[key] = set()
        return mapping[key]

    def rebuild_activity_index(self):
        """Rebuild only from the authoritative visible catalogue (e.g. snapshot).

        Real training checkpoints exclude history and catalogue. Epoch/reset and
        normal replay use reset_state/observe_batch, so no old index survives.
        """
        self._activity_pools, self._active_buckets, self._roles_by_node = {}, {}, {}
        for role, pool in self.pools.items():
            for node in pool:
                bucket = self.activity_bucket(self.nodes[node]['count'])
                self._owned_set(self._activity_pools, (role, bucket)).add(node)
                self._owned_set(self._active_buckets, role).add(bucket)
                self._owned_set(self._roles_by_node, node).add(role)

    def _observe_true(self, src, dst, rel, timestamp, node_types, xs, xd):
        for side, node in enumerate((src, dst)):
            feature = (xs, xd)[side]
            if node not in self.nodes:
                self.nodes[node] = dict(type=node_types[side], count=0, first_t=timestamp, features={})
            entry = dict(self.nodes[node])
            if entry['type'] != node_types[side]:
                raise ValueError('同一节点出现不一致的实体类型')
            previous = self.activity_bucket(entry['count'])
            entry['count'] += 1
            current = self.activity_bucket(entry['count'])
            if side not in entry['features']:
                entry['features'] = dict(entry['features'])
                entry['features'][side] = feature.clone()
            self.nodes[node] = entry
            if self._node_updates is not None:
                self._node_updates[node] = entry
            if current != previous:
                for role in self._roles_by_node.get(node, ()):
                    self._owned_set(self._activity_pools, (role, previous)).remove(node)
                    self._owned_set(self._activity_pools, (role, current)).add(node)
                    self._owned_set(self._active_buckets, role).add(current)
            role = (node_types[side], rel, side)
            if node not in self.pools.get(role, ()):
                self._owned_set(self.pools, role).add(node)
                self._owned_set(self._roles_by_node, node).add(role)
                self._owned_set(self._activity_pools, (role, current)).add(node)
                self._owned_set(self._active_buckets, role).add(current)

    def sample_batch(self, batch, k, observer=None):
        if k < 1:
            raise ValueError("K 必须为正数")
        required = ("src_type", "dst_type", "global_event_index")
        if any(getattr(batch, field, None) is None for field in required):
            raise ValueError("RCD 需要显式 src_type/dst_type/global_event_index")
        started = perf_counter()
        native = sampler_backend()
        # Keep custom/debug rank functions on the exact Python path.
        if getattr(self._rank, "__func__", None) is not _PYTHON_RANK:
            native = None
        edges = batch.edge_index.detach().cpu().t().tolist()
        relations = batch.edge_type.detach().cpu().argmax(-1).tolist()
        times = batch.t.detach().cpu().tolist()
        ids = batch.global_event_index.detach().cpu().tolist()
        types = list(zip(batch.src_type.detach().cpu().tolist(), batch.dst_type.detach().cpu().tolist()))
        xs, xd = batch.x_src.detach().cpu(), batch.x_dst.detach().cpu()
        if xs.size(0) != len(edges):
            xs, xd = xs[batch.edge_index[0].cpu()], xd[batch.edge_index[1].cpu()]
        n, dim = len(edges), xs.size(-1)
        result = torch.full((n, k, 2), -1, dtype=torch.long)
        mask = torch.zeros(n, k, dtype=torch.bool)
        out_src = torch.zeros(n, k, dim, dtype=xs.dtype)
        out_dst = torch.zeros_like(out_src)
        reasons, matched, cold, collisions = [], 0, 0, 0
        for i, ((src, dst), rel, timestamp, eid, node_types) in enumerate(zip(edges, relations, times, ids, types)):
            event_started = perf_counter() if observer is not None else 0.
            prior_collisions = collisions
            key = (timestamp, eid)
            self._begin_event(src, dst, rel, timestamp, eid)
            end = replacement_endpoint(rel)
            target = (src, dst)[end]
            target_count = self.nodes.get(target, {}).get("count", 0)
            cold += int(target_count == 0)
            target_bucket = self.activity_bucket(target_count)
            # 精确类型 + 历史已见的同关系端点角色。
            # 冷正例与有历史的负例容易构成历史存在性捷径；首见目标跳过关系比较。
            pool = self.pools.get((node_types[end], rel, end), ()) if target_count else ()
            # The original collision count counts known positives in the whole
            # role pool, including farther buckets and invisible first_t rows.
            # Enumerating the timestamp's positives preserves that count exactly.
            excluded = {a if end == 0 else b for a,r,b in self.positives
                        if r == rel and (b == dst if end == 0 else a == src)}
            collisions += sum(node != target and node in pool for node in excluded)
            selected = []
            if target_count:
                pool_key = (node_types[end], rel, end)
                distances = sorted({abs(bucket-target_bucket)
                    for bucket in self._active_buckets.get(pool_key, ())
                    if self._activity_pools.get((pool_key, bucket))})
                for distance in distances:
                    buckets = tuple(self._activity_pools.get((pool_key, bucket), ())
                                    for bucket in sorted({target_bucket-distance, target_bucket+distance}))
                    remaining = k-len(selected)
                    if native is not None:
                        ranked = native.select(f'{self.version}|{self.seed}|{eid}|'.encode(),
                                               buckets, self.nodes, excluded, timestamp,
                                               target, dst if end == 0 else src, remaining)
                        selected.extend((distance, rank, node) for rank, node in ranked)
                    else:
                        eligible = []
                        for bucket in buckets:
                            for node in bucket:
                                if node == target or node == (dst if end == 0 else src) or node in excluded:
                                    continue
                                if self.nodes[node]['first_t'] >= timestamp:
                                    continue
                                eligible.append((distance, self._rank(eid, node), node))
                        selected.extend(heapq.nsmallest(remaining, eligible))
                    if len(selected) == k:
                        break
            reasons.append("cold_start_target" if not target_count else
                           "ok" if len(selected) == k else "insufficient_type_role_history" if selected else "no_visible_type_role_candidate")
            for j, (distance, _, node) in enumerate(selected):
                result[i, j] = torch.tensor((node, dst) if end == 0 else (src, node))
                out_src[i, j], out_dst[i, j] = xs[i], xd[i]
                if end == 0:
                    out_src[i, j] = self.nodes[node]["features"][0]
                else:
                    out_dst[i, j] = self.nodes[node]["features"][1]
                mask[i, j] = True
                matched += int(distance == 0)
            if observer is not None:
                observer(dict(src=src, dst=dst, relation=rel, timestamp=timestamp, event_id=eid,
                              event_candidate_seconds=perf_counter()-event_started,
                              excluded_known_positive_count=collisions-prior_collisions,
                              src_history=self.nodes.get(src, {}).get("count", 0),
                              dst_history=self.nodes.get(dst, {}).get("count", 0),
                              target_cold=target_count == 0, reason=reasons[-1],
                              candidate_count=len(selected), activity_matches=sum(d == 0 for d, _, _ in selected),
                              candidates=[node for _, _, node in selected],
                              type_matches=sum(self.nodes[node]["type"] == node_types[end] for _, _, node in selected),
                              role_matches=sum(node in self.pools.get((node_types[end], rel, end), ()) for _, _, node in selected),
                              positive_collisions=sum((node, dst) == (src, dst) if end == 0 else (src, node) == (src, dst)
                                                      for _, _, node in selected)))
            # 仅真实事件进入目录，不把负例写入历史；未来统计永远不可见。
            self._observe_true(src, dst, rel, timestamp, node_types, xs[i], xd[i])
            self.last_key = key
        valid_count = int(mask.sum())
        diagnostics = {
            "negative_coverage": float(mask.any(-1).float().mean()) if n else 0.,
            "effective_negative_count": valid_count,
            "mean_effective_negatives": valid_count / max(n, 1),
            "type_match_rate": 1. if valid_count else None,
            "activity_match_rate": matched / valid_count if valid_count else None,
            "cold_start_ratio": cold / max(n, 1),
            "candidate_duplicate_rate": 0., "positive_collision_rate": 0.,
            "excluded_known_positive_count": collisions,
            "missing_reasons": dict(Counter(reasons)),
            "candidate_seconds": perf_counter() - started,
            "sampler_version": self.version,
        }
        return CandidateBatch(result, mask, out_src, out_dst, reasons, diagnostics)


_PYTHON_RANK = RelationCandidateSampler._rank


def summarize_diagnostics(batches):
    """按真实事件数/有效候选数汇总整个窗口，避免只记录最后一批。"""
    total = sum(n for n, _ in batches)
    count = sum(d["effective_negative_count"] for _, d in batches)
    reasons = Counter()
    for _, d in batches:
        reasons.update(d["missing_reasons"])
    result = dict(event_count=total, batch_count=len(batches), effective_negative_count=count,
                  mean_effective_negatives=count / max(total, 1), missing_reasons=dict(reasons),
                  sampler_version=SAMPLER_VERSION)
    for key in ("negative_coverage", "cold_start_ratio"):
        result[key] = sum(n * d[key] for n, d in batches) / max(total, 1)
    for key in ("type_match_rate", "activity_match_rate", "candidate_duplicate_rate", "positive_collision_rate"):
        result[key] = (sum(d["effective_negative_count"] * (d[key] or 0.) for _, d in batches) / count) if count else None
    for key in ("candidate_seconds", "encoder_seconds", "head_seconds", "excluded_known_positive_count"):
        result[key] = sum(d.get(key, 0.) for _, d in batches)
    return result
