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

from runtime.runtime_profiler import get_profiler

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
        # Native catalogue mirror: pure derived cache of _activity_pools plus
        # each node's first visible timestamp. It is rebuilt from Python state
        # whenever that state is replaced (reset/rebuild/snapshot restore) and
        # updated only at the exact points where Python mutates the activity
        # buckets, so it can never invent or hide a candidate.
        self._catalogue = None
        self._catalogue_stale = False
        self._catalogue_module = None
        self._catalogue_audit = None
        self._pool_ids = {}

    def _native_pool_id(self, role):
        pool_ids = self._pool_ids
        pool = pool_ids.get(role)
        if pool is None:
            # IDs are dense and restart with the catalogue rebuild; the dict is
            # shared with every transactional copy of this sampler.
            pool = len(pool_ids)
            pool_ids[role] = pool
        return pool

    def _native_catalogue(self, native):
        """Return the synced native catalogue, rebuilding it if invalidated."""
        catalogue = self._catalogue
        if catalogue is None:
            catalogue = native.catalogue_new()
            self._catalogue = catalogue
            self._catalogue_module = native
            self._catalogue_stale = True
        if self._catalogue_stale:
            native.catalogue_reset(catalogue)
            self._pool_ids = {}
            nodes = self.nodes
            for (role, bucket), members in self._activity_pools.items():
                if not members:
                    continue
                pool = self._native_pool_id(role)
                for node in members:
                    native.catalogue_add(catalogue, pool, bucket, node, nodes[node]['first_t'])
            self._catalogue_stale = False
        return catalogue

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

    def prepare_batch(self, batch, k, observer=None):
        """事务内浅拷贝节点引用表；固定属性保持写时复制，评分后只提交写集。"""
        profiler = get_profiler()
        transaction_started = perf_counter() if profiler.detail_active else None
        native = sampler_backend()
        catalogue = None
        if native is not None and getattr(self._rank, "__func__", None) is _PYTHON_RANK:
            catalogue = self._native_catalogue(native)
            # A previous batch that never committed must not leak into this one.
            if native.catalogue_txn_open(catalogue):
                native.catalogue_txn_rollback(catalogue)
            native.catalogue_txn_begin(catalogue)
        pending = copy(self)
        pending._node_updates = {}
        pending.nodes = ChainMap(pending._node_updates, self.nodes)
        pending.pools = ChainMap({}, self.pools)
        pending._activity_pools = ChainMap({}, self._activity_pools)
        pending._active_buckets = ChainMap({}, self._active_buckets)
        pending._roles_by_node = ChainMap({}, self._roles_by_node)
        pending.pools._mstc_delta_sets = True
        pending._activity_pools._mstc_delta_sets = True
        pending.positives = set(self.positives)
        if transaction_started is not None:
            profiler.record("training.rcd.catalogue_transaction", perf_counter() - transaction_started)
        try:
            candidates = pending.sample_batch(batch, k, observer=observer)
        except BaseException:
            self.abort_prepared()
            raise
        return candidates, pending

    def commit_prepared(self, pending):
        self.nodes.update(pending._node_updates)
        from .delta_set import commit_mapping
        commit_mapping(self.pools,pending.pools.maps[0])
        commit_mapping(self._activity_pools,pending._activity_pools.maps[0])
        self._active_buckets.update(pending._active_buckets.maps[0])
        self._roles_by_node.update(pending._roles_by_node.maps[0])
        self.last_key, self.positive_time = pending.last_key, pending.positive_time
        self.positives = pending.positives
        catalogue = self._catalogue
        if catalogue is not None:
            native = self._catalogue_module
            if native is not None and native.catalogue_txn_open(catalogue):
                native.catalogue_txn_commit(catalogue)

    def abort_prepared(self):
        """Discard an uncommitted transaction (diagnostics/tooling only)."""
        catalogue = self._catalogue
        native = self._catalogue_module
        if catalogue is not None and native is not None and native.catalogue_txn_open(catalogue):
            native.catalogue_txn_rollback(catalogue)
            native.catalogue_txn_commit(catalogue)

    def verify_native_catalogue(self):
        """Exact native/Python state comparison; raises on any divergence."""
        catalogue = self._catalogue
        if catalogue is None:
            return
        native = self._catalogue_module
        expected = {key: {node for node in members if node is not None}
                    for key, members in self._activity_pools.items() if members}
        seen = {}
        for (role, bucket), members in expected.items():
            pool = self._pool_ids.get(role)
            if pool is None:
                raise AssertionError('native pool id missing for ' + repr(role))
            actual = set(native.catalogue_nodes(catalogue, pool, bucket))
            if actual != members:
                raise AssertionError(f'native bucket mismatch {role} {bucket}:'
                                     f' +{len(actual - members)} -{len(members - actual)}')
            seen[(pool, bucket)] = True
        stats = native.catalogue_stats(catalogue)
        if int(stats['entries']) != sum(len(v) for v in expected.values()):
            raise AssertionError(f'native catalogue entry count mismatch {stats}')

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
            self._observe_true(src, dst, rel, timestamp, node_types, xs, xd, row=i)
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
                parent = mapping.get(key, ())
                if getattr(mapping,'_mstc_delta_sets',False):
                    from .delta_set import DeltaSet
                    own[key] = DeltaSet(parent)
                else:
                    own[key] = set(parent)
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
        # The native mirror is a pure function of the rebuilt activity index.
        self._catalogue_stale = True

    def _observe_true(self, src, dst, rel, timestamp, node_types, xs, xd, *, row=None):
        catalogue = self._catalogue
        native = self._catalogue_module if catalogue is not None else None
        pool_ids = self._pool_ids
        for side, node in enumerate((src, dst)):
            entry = self.nodes.get(node)
            if entry is None:
                entry = dict(type=node_types[side], count=0, first_t=timestamp, features={})
            else:
                entry = dict(entry)
                if entry['type'] != node_types[side]:
                    raise ValueError('同一节点出现不一致的实体类型')
            previous = self.activity_bucket(entry['count'])
            entry['count'] += 1
            current = self.activity_bucket(entry['count'])
            if side not in entry['features']:
                entry['features'] = dict(entry['features'])
                feature = xs if side == 0 else xd
                entry['features'][side] = (feature if row is None else feature[row]).clone()
            self.nodes[node] = entry
            if self._node_updates is not None:
                self._node_updates[node] = entry
            if current != previous:
                for role in self._roles_by_node.get(node, ()):
                    self._owned_set(self._activity_pools, (role, previous)).remove(node)
                    self._owned_set(self._activity_pools, (role, current)).add(node)
                    self._owned_set(self._active_buckets, role).add(current)
                    if native is not None:
                        # Mirror exactly the membership moves above.
                        pool = pool_ids.get(role)
                        if pool is None:
                            pool = self._pool_ids[role] = len(pool_ids)
                        native.catalogue_remove(catalogue, pool, previous, node)
                        native.catalogue_add(catalogue, pool, current, node, entry['first_t'])
            role = (node_types[side], rel, side)
            if node not in self.pools.get(role, ()):
                self._owned_set(self.pools, role).add(node)
                self._owned_set(self._roles_by_node, node).add(role)
                self._owned_set(self._activity_pools, (role, current)).add(node)
                self._owned_set(self._active_buckets, role).add(current)
                if native is not None:
                    pool = pool_ids.get(role)
                    if pool is None:
                        pool = self._pool_ids[role] = len(pool_ids)
                    native.catalogue_add(catalogue, pool, current, node, entry['first_t'])

    def sample_batch(self, batch, k, observer=None):
        if k < 1:
            raise ValueError("K 必须为正数")
        required = ("src_type", "dst_type", "global_event_index")
        if any(getattr(batch, field, None) is None for field in required):
            raise ValueError("RCD 需要显式 src_type/dst_type/global_event_index")
        started = perf_counter()
        native = sampler_backend()
        # Keep custom/debug rank functions on the exact Python path.
        custom_rank = getattr(self._rank, "__func__", None) is not _PYTHON_RANK
        if custom_rank:
            native = None
        catalogue = self._catalogue if native is not None else None
        catalogue_select = native.catalogue_select if native is not None else None
        profiler = get_profiler()
        profile = profiler.detail_active
        native_seconds = 0.
        native_queries = python_queries = 0
        pool_ids = self._pool_ids
        endpoints = batch.edge_index.detach().cpu()
        edges = endpoints.t().tolist()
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
        if profile:
            profiler.record("training.rcd.input_and_allocation", perf_counter() - started)
            loop_started = perf_counter()
            feature_seconds = 0.
        sel_rows, sel_slots, sel_nodes, sel_ends, sel_features = [], [], [], [], []
        for i, ((src, dst), rel, timestamp, eid, node_types) in enumerate(zip(edges, relations, times, ids, types)):
            event_started = perf_counter() if observer is not None else 0.
            prior_collisions = collisions
            key = (timestamp, eid)
            self._begin_event(src, dst, rel, timestamp, eid)
            end = replacement_endpoint(rel)
            target = (src, dst)[end]
            entry = self.nodes.get(target)
            target_count = entry["count"] if entry is not None else 0
            cold += int(target_count == 0)
            target_bucket = self.activity_bucket(target_count)
            # 精确类型 + 历史已见的同关系端点角色。
            # 冷正例与有历史的负例容易构成历史存在性捷径；首见目标跳过关系比较。
            pool_key = (node_types[end], rel, end)
            pool = self.pools.get(pool_key, ()) if target_count else ()
            # The original collision count counts known positives in the whole
            # role pool, including farther buckets and invisible first_t rows.
            # Enumerating the timestamp's positives preserves that count exactly.
            excluded = {a if end == 0 else b for a,r,b in self.positives
                        if r == rel and (b == dst if end == 0 else a == src)}
            collisions += sum(node != target and node in pool for node in excluded)
            selected = []
            if target_count:
                pool_id = pool_ids.get(pool_key) if catalogue is not None else None
                if pool_id is not None:
                    if profile:
                        query_started = perf_counter()
                        native_queries += 1
                    ranked = catalogue_select(
                        catalogue, f'{self.version}|{self.seed}|{eid}|'.encode(),
                        pool_id, target_bucket, k, timestamp, target,
                        dst if end == 0 else src, tuple(excluded), 0,
                        self._catalogue_audit)
                    if profile:
                        native_seconds += perf_counter() - query_started
                    selected.extend((distance, rank, node) for rank, node, distance in ranked)
                else:
                    distances = sorted({abs(bucket-target_bucket)
                        for bucket in self._active_buckets.get(pool_key, ())
                        if self._activity_pools.get((pool_key, bucket))})
                    if profile and distances:
                        python_queries += 1
                    for distance in distances:
                        buckets = tuple(self._activity_pools.get((pool_key, bucket), ())
                                        for bucket in sorted({target_bucket-distance, target_bucket+distance}))
                        remaining = k-len(selected)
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
            if not target_count:
                reasons.append("cold_start_target")
            elif len(selected) == k:
                reasons.append("ok")
            elif selected:
                reasons.append("insufficient_type_role_history")
            else:
                reasons.append("no_visible_type_role_candidate")
            if selected:
                if profile:
                    feature_started = perf_counter()
                node_features = self.nodes
                for j, (distance, _, node) in enumerate(selected):
                    sel_rows.append(i)
                    sel_slots.append(j)
                    sel_nodes.append(node)
                    sel_ends.append(end)
                    sel_features.append(node_features[node]["features"][end])
                    matched += int(distance == 0)
                if profile:
                    feature_seconds += perf_counter() - feature_started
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
            self._observe_true(src, dst, rel, timestamp, node_types, xs, xd, row=i)
            self.last_key = key
        if profile:
            profiler.record("training.rcd.catalogue_loop_python", perf_counter() - loop_started
                            - native_seconds - feature_seconds)
            profiler.record("training.rcd.feature_references", feature_seconds)
            assembly_started = perf_counter()
        if sel_rows:
            rows = torch.tensor(sel_rows, dtype=torch.long)
            slots = torch.tensor(sel_slots, dtype=torch.long)
            nodes = torch.tensor(sel_nodes, dtype=torch.long)
            broadcast = torch.tensor(sel_ends, dtype=torch.bool)
            # end == 0 replaces src; end == 1 replaces dst.
            result[rows, slots, 0] = torch.where(broadcast, endpoints[0, rows], nodes)
            result[rows, slots, 1] = torch.where(broadcast, nodes, endpoints[1, rows])
            mask[rows, slots] = True
            features = torch.stack(sel_features)
            replacement = broadcast.unsqueeze(1)
            out_src[rows, slots] = torch.where(replacement, xs[rows], features)
            out_dst[rows, slots] = torch.where(replacement, features, xd[rows])
        valid_count = int(mask.sum())
        if profile:
            profiler.record("training.rcd.output_assembly", perf_counter() - assembly_started)
            profiler.record("training.rcd.native_query", native_seconds)
            profiler.record_batch_stat("native_queries", native_queries)
            profiler.record_batch_stat("python_ranking_queries", python_queries)
            profiler.record_batch_stat("rcd_candidates", valid_count)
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
