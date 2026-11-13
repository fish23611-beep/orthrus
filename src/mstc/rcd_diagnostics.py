"""P5-18：候选分布和正常高分尾部诊断；不读取攻击标签。"""
from collections import Counter
import sys
from time import perf_counter

import numpy as np

from .rcd_sampler import RelationCandidateSampler
from .rcd_realdata import event_batch

RELATIONS = ("CONNECT", "EXECUTE", "OPEN", "READ", "RECVFROM", "RECVMSG", "SENDMSG", "SENDTO", "WRITE", "CLONE")


def quantiles(values):
    if not values:
        return None
    return dict(zip(("min", "p50", "p90", "p99", "max"), map(float, np.quantile(values, [0, .5, .9, .99, 1]))))


def catalogue_bytes(sampler):
    # 不包含 torch allocator/解释器共享对象；统计目录容器与独立固定属性 tensor 的估算。
    total = sys.getsizeof(sampler.nodes) + sys.getsizeof(sampler.pools) + sys.getsizeof(sampler.positives)
    for entry in sampler.nodes.values():
        total += sys.getsizeof(entry) + sys.getsizeof(entry['features'])
        total += sum(sys.getsizeof(x) + x.numel() * x.element_size() for x in entry['features'].values())
    total += sum(sys.getsizeof(k) + sys.getsizeof(pool) + len(pool)*sys.getsizeof(0) for k,pool in sampler.pools.items())
    return total


def candidate_distribution(data, warmup_events, query_events, seed=0, batch_size=128):
    if warmup_events + query_events > data.num_events:
        raise ValueError("所选前缀不足预热和查询预算")
    sampler = RelationCandidateSampler(seed)
    seen = set()
    for left in range(0, warmup_events, batch_size):
        b = event_batch(data, left, min(left+batch_size,warmup_events))
        sampler.observe_batch(b)
        seen.update(zip(b.src.tolist(),b.edge_type_index.tolist(),b.dst.tolist()))
    rows = []
    memory = [dict(after_events=warmup_events, nodes=len(sampler.nodes), bytes=catalogue_bytes(sampler))]
    def observe(r):
        triple = (r['src'],r['relation'],r['dst'])
        both = r['src_history'] > 0 and r['dst_history'] > 0
        r['category'] = ('new_node' if not both else 'seen_repeated_relation' if triple in seen else 'seen_first_relation')
        r['short_history'] = min(r['src_history'], r['dst_history']) < 5
        seen.add(triple)
        rows.append(r)
    started = perf_counter()
    sampler_seconds = 0.
    for left in range(warmup_events,warmup_events+query_events,batch_size):
        b = event_batch(data,left,min(left+batch_size,warmup_events+query_events))
        c = sampler.sample_batch(b,4,observer=observe)
        sampler_seconds += c.diagnostics['candidate_seconds']
        memory.append(dict(after_events=left+b.num_events,nodes=len(sampler.nodes),bytes=catalogue_bytes(sampler)))
    def aggregate(records):
        n = len(records)
        candidates = sum(r['candidate_count'] for r in records)
        return dict(events=n,negative_coverage=sum(r['candidate_count']>0 for r in records)/max(1,n),
                    candidate_count_distribution={str(k):sum(r['candidate_count']==k for r in records) for k in range(5)},
                    cold_target_ratio=sum(r['target_cold'] for r in records)/max(1,n),
                    new_node_ratio=sum(r['category']=='new_node' for r in records)/max(1,n),
                    history_lengths=quantiles([v for r in records for v in (r['src_history'],r['dst_history'])]),
                    type_match_rate=sum(r['type_matches'] for r in records)/candidates if candidates else None,
                    role_match_rate=sum(r['role_matches'] for r in records)/candidates if candidates else None,
                    activity_match_rate=sum(r['activity_matches'] for r in records)/candidates if candidates else None,
                    positive_collisions=sum(r['positive_collisions'] for r in records),
                    duplicate_count=sum(len(r['candidates'])-len(set(r['candidates'])) for r in records),
                    candidate_duplicate_rate=sum(len(r['candidates'])-len(set(r['candidates'])) for r in records)/max(1,candidates),
                    excluded_known_positive_count=sum(r['excluded_known_positive_count'] for r in records),
                    candidate_us_per_event=sum(r['event_candidate_seconds'] for r in records)/max(1,n)*1e6,
                    candidate_total=candidates, missing_reasons=dict(Counter(r['reason'] for r in records)))
    summary=aggregate(rows)
    summary.update(warmup_events=warmup_events,query_events=query_events,sampler_seconds=sampler_seconds,
                   sampler_us_per_event=sampler_seconds/max(1,query_events)*1e6,
                   diagnostic_seconds=perf_counter()-started,catalogue_memory=memory,
                   relations={RELATIONS[rel]:aggregate([r for r in rows if r['relation']==rel]) for rel in sorted({r['relation'] for r in rows})},
                   categories={kind:aggregate([r for r in rows if r['category']==kind]) for kind in ('seen_repeated_relation','seen_first_relation','new_node')},
                   short_history=aggregate([r for r in rows if r['short_history']]))
    return summary,rows


def scoring_diagnostics(reference, query, modes, node_results):
    def summarize(records, outputs):
        n=len(records)
        raw_valid=[r for r in records if r['relation_valid']]
        fusion=outputs['fusion']; relation=outputs['relation']
        missing_nodes={r[k] for r in relation if r['relation_imputed'] for k in ('srcnode','dstnode')}
        nodes=node_results['relation']['test_node_scores']
        tail_n=max(1,int(np.ceil(len(nodes)*.1)))
        tail=sorted(nodes,key=lambda k:(-nodes[k],k))[:tail_n]
        tail_by_mode={}
        for mode,result in node_results.items():
            values=result['test_node_scores']
            ranked=sorted(values,key=lambda k:(-values[k],k))[:max(1,int(np.ceil(len(values)*.1)))]
            tail_by_mode[mode]=dict(node_count=len(values),top_nodes=len(ranked),
                 missing_evidence_node_fraction=sum(node in missing_nodes for node in ranked)/max(1,len(ranked)),
                 above_small_val_threshold=sum(result['test_node_predictions'].values()))
        return dict(events=n,top10pct_by_mode=tail_by_mode,type_range=quantiles([r['loss_type'] for r in records]),
                    relation_range=quantiles([r['score_relation'] for r in raw_valid]),
                    relation_raw_coverage=len(raw_valid)/max(n,1),
                    candidate_counts=dict(Counter(str(r['candidate_count']) for r in records)),
                    type_levels=dict(Counter(r['calibration_level'] for r in fusion)),
                    relation_levels=dict(Counter(r['relation_calibration_level'] for r in fusion)),
                    fusion_fallback_ratio=sum(r['fusion_fallback'] for r in fusion)/max(n,1),
                    relation_imputed_ratio=sum(r['relation_imputed'] for r in relation)/max(n,1),
                    imputed_node_count=len(missing_nodes), top10pct_nodes=len(tail),
                    top10pct_imputed_node_ratio=sum(node in missing_nodes for node in tail)/max(1,len(tail)),
                    calibrated_ranges={m:quantiles([r['score_calibrated'] for r in v]) for m,v in outputs.items()})
    # 高分尾部用后续正常 VAL 查询片段；正常参考段只用于拟合/留一。
    return summarize(query,modes)


def relation_abstention(reference,query):
    """独立诊断替代：保留节点全集；无关系证据为未判定，绝不补正常零分。

    仅有效关系事件进入该诊断聚合；每节点分数和全事件证据覆盖分别输出。
    不替换 P5-17 原始保守补值产物，不产生攻击检测指标。
    """
    from .aggregation import NodeScoreAggregator
    from .thresholding import compute_node_threshold
    aggregator=NodeScoreAggregator()
    def aggregate(records):
        nodes={r[k] for r in records for k in ('srcnode','dstnode')}
        valid=[dict(r,score_calibrated=r['score_relation_calibrated']) for r in records if r['relation_calibration_valid']]
        values=aggregator.aggregate_events(valid) if valid else {}
        rows=[dict(node_id=n,score=values.get(n),relation_node_valid=n in values) for n in sorted(nodes)]
        return rows,values
    ref_rows,ref_scores=aggregate(reference)
    query_rows,query_scores=aggregate(query)
    threshold=compute_node_threshold(ref_scores,method='validation_quantile',quantile=.999) if ref_scores else None
    for row in query_rows:
        row['prediction'] = int(row['score']>threshold) if row['score'] is not None and threshold is not None else None
    return dict(policy='独立诊断：缺证据不判定，保留全节点；不作为全量独立排名或攻击指标',
                threshold=threshold,reference_nodes=ref_rows,query_nodes=query_rows,
                query_node_coverage=len(query_scores)/max(1,len(query_rows)))
