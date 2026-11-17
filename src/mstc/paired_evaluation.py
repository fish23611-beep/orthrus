"""P5-19 frozen normal-VAL thresholds, streaming exports and missingness diagnostics."""
from collections import Counter, defaultdict
import csv
import heapq
import json
import math
from pathlib import Path
import pickle

import numpy as np
from scipy.stats import spearmanr

from .paired_data import MappedHistory, sha256
from .paired_experiment import (build, check_ref, replay, score_batches, write_json)
from .experiment_utils import sanitized_config
from .rcd_scoring import DualViewCalibrator
from .metrics import compute_classification_metrics

MODES = {'A':'type', 'B':'type', 'C':'relation', 'D':'fusion', 'B_type_selected':'type'}
KS = (100, 500, 1000, 5000)


def finite_json(value):
    if isinstance(value, dict):
        return {str(k):finite_json(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def node_metrics(rows):
    ordered = sorted(rows, key=lambda r:(-r['score'], r['node_id']))
    positives = sum(r['y_true'] for r in ordered)
    result = compute_classification_metrics([r['y_true'] for r in ordered],
                                            [r['y_hat'] for r in ordered], [r['score'] for r in ordered])
    result.update(nodes=len(rows), positives=positives, negatives=len(rows)-positives,
                  ap=result['auprc'], balanced_accuracy=(result['recall']+1-result['fpr'])/2,
                  tie_break='score descending then original numeric node_id ascending')
    result['recall_at_k'] = {str(k):sum(r['y_true'] for r in ordered[:k])/positives if positives else None for k in KS}
    return finite_json(result)


class TopNodes:
    def __init__(self):
        self.values = defaultdict(list)

    def add(self, src, dst, score):
        for node in (src, dst):  # Preserve legacy endpoint multiplicity for self-loops.
            heap = self.values[node]
            if len(heap) < 5:
                heapq.heappush(heap, score)
            elif score > heap[0]:
                heapq.heapreplace(heap, score)

    def scores(self):
        return {node:math.fsum(heap)/len(heap) for node,heap in self.values.items()}


class HistoryCategories:
    def __init__(self):
        self.nodes = Counter(); self.triples = set()

    def observe(self, src, relation, dst):
        cold = not self.nodes[src] or not self.nodes[dst]
        triple = (src, relation, dst)
        result = dict(cold_start=cold, cold_start_src=not self.nodes[src], cold_start_dst=not self.nodes[dst],
                      first_relation=triple not in self.triples,
                      short_history=min(self.nodes[src], self.nodes[dst]) < 5)
        self.nodes.update((src,dst)); self.triples.add(triple)
        return result

    def replay(self, source, cfg):
        for split in ('train','val'):
            for b in source.batches(split,cfg):
                for s,r,d in zip(b.src.tolist(),b.edge_type_index.tolist(),b.dst.tolist()):
                    self.observe(s,r,d)


def event_score(record, mode):
    return record[{'type':'score_type_calibrated','relation':'score_relation_imputed','fusion':'score_fusion'}[mode]]


def freeze_profile(source, cfg, device, nodes, checkpoint, dest, names):
    """Only TRAIN and normal VAL. Persist all thresholds before any TEST access."""
    from data_utils import load_training_checkpoint
    dest.mkdir(parents=True)
    check_ref(checkpoint)
    model = build(source,cfg,device,nodes)
    load_training_checkpoint(model,checkpoint['path'],restore_rng=False,map_location='cpu')
    replay(model,source,cfg)
    raw = [r for chunk in score_batches(model,source,cfg,'val',MappedHistory(source,cfg),device) for r in chunk]
    calibration = DualViewCalibrator(min_relation_reference=cfg.rcd.min_relation_reference,
                    alpha=cfg.rcd.fusion_alpha, min_triplet_samples=cfg.calibration.min_triplet_samples,
                    min_type_pair_samples=cfg.calibration.min_type_pair_samples,
                    epsilon=cfg.calibration.epsilon,method=cfg.calibration.method).fit(raw)
    aggregators = {name:TopNodes() for name in names}
    valid = imputed = 0
    for record in calibration.iter_combined(raw,validation=True):
        valid += record['relation_calibration_valid']; imputed += record['relation_imputed']
        for name,agg in aggregators.items():
            agg.add(record['srcnode'],record['dstnode'],event_score(record,MODES[name]))
    thresholds = {name:float(np.quantile(list(agg.scores().values()),.999)) for name,agg in aggregators.items()}
    for name,agg in aggregators.items():
        target = dest/name;target.mkdir()
        write_json(target/'node_threshold.json',dict(threshold=thresholds[name],score_mode=MODES[name],
                    method='validation_quantile',quantile=.999,reference='normal_VAL event LOO',
                    validation_nodes=len(agg.values),validation_events=len(raw),
                    relation_calibration_valid=valid,relation_imputed=imputed))
    calibration_path = dest/'calibrator.pkl'
    with calibration_path.open('xb') as handle:
        pickle.dump(calibration,handle,protocol=pickle.HIGHEST_PROTOCOL)
    profile = dict(checkpoint=checkpoint,calibrator=str(calibration_path.resolve()),
                   calibrator_sha256=sha256(calibration_path),names=list(names),thresholds=thresholds,
                   threshold_sha256={name:sha256(dest/name/'node_threshold.json') for name in names},
                   config=sanitized_config(cfg),test_read=False)
    write_json(dest/'profile.json',profile)
    return profile


class Diagnostics:
    def __init__(self):
        self.relations = defaultdict(Counter)
        self.missing_nodes = set(); self.valid_nodes = set(); self.cold_nodes = set()
        self.groups = defaultdict(list)
        self.events = self.raw_valid = self.valid = self.missing = 0
        self.type_nodes = TopNodes(); self.relation_nodes = TopNodes()

    def add(self,r):
        self.events += 1; self.raw_valid += r['relation_valid']; self.valid += r['relation_calibration_valid']
        self.missing += r['relation_imputed']
        pair = {r['srcnode'],r['dstnode']}
        (self.valid_nodes if r['relation_calibration_valid'] else self.missing_nodes).update(pair)
        if r['cold_start_src']:
            self.cold_nodes.add(r['srcnode'])
        if r['cold_start_dst']:
            self.cold_nodes.add(r['dstnode'])
        rel = self.relations[str(r['edge_type_index'])]
        rel['events'] += 1; rel['raw_valid'] += r['relation_valid']; rel['calibrated_valid'] += r['relation_calibration_valid']
        self.type_nodes.add(*[r[k] for k in ('srcnode','dstnode')],r['score_type_calibrated'])
        if r['relation_calibration_valid']:
            self.relation_nodes.add(r['srcnode'],r['dstnode'],r['score_relation_calibrated'])
        # Exact distribution accumulator on disk would duplicate large raw streams.
        # Keep fixed histograms rather than retaining millions of Python floats.
        for group in ('first_relation' if r['first_relation'] else 'repeated_relation',):
            self._distribution(group,'type',r['loss_type'])
            if r['relation_valid']:
                self._distribution(group,'relation',r['score_relation'])

    def _distribution(self,group,view,value):
        # Under/overflow bins explicit; endpoints fixed before TEST.
        key = (group,view)
        if not self.groups[key]:
            self.groups[key] = [0,0.,float('inf'),float('-inf'),[0]*102]
        a = self.groups[key];a[0]+=1;a[1]+=value;a[2]=min(a[2],value);a[3]=max(a[3],value)
        index = 0 if value < 0 else 101 if value >= 20 else 1+int(value/0.2)
        a[4][index]+=1

    def summary(self, rows):
        top = {}
        relation_rank_impact = {}
        for name,rr in rows.items():
            ordered = sorted(rr,key=lambda r:(-r['score'],r['node_id']))
            top[name] = {str(k):sum(r['node_id'] in self.missing_nodes for r in ordered[:k])/min(k,len(rr)) for k in KS if rr}
            top[name]['top10pct'] = sum(r['node_id'] in self.missing_nodes for r in ordered[:max(1,math.ceil(len(rr)*.1))])/max(1,math.ceil(len(rr)*.1))
            if MODES[name]=='relation':
                supported=self.relation_nodes.scores()
                ranked_supported=sorted(supported,key=lambda n:(-supported[n],n))
                relation_rank_impact[name]={str(k):dict(
                    full_top_k_missing_affected=sum(r['node_id'] in self.missing_nodes for r in ordered[:k]),
                    valid_only_top_k_overlap=len({r['node_id'] for r in ordered[:k]} & set(ranked_supported[:k])),
                    valid_only_budget_used=min(k,len(supported)), full_budget_used=min(k,len(rr))) for k in KS}
        t,r = self.type_nodes.scores(),self.relation_nodes.scores();common=sorted(r)
        correlation = float(spearmanr([t[n] for n in common],[r[n] for n in common]).statistic) if len(common)>1 and len({r[n] for n in common})>1 and len({t[n] for n in common})>1 else None
        return finite_json(dict(events=self.events,raw_valid_relation_events=self.raw_valid,
            effective_relation_events=self.valid,relation_missing_ratio=self.missing/max(1,self.events),
            relation_only_imputed_events=self.missing,fusion_fallback_events=self.missing,
            relation_evidence_nodes=len(self.valid_nodes),missing_affected_nodes=len(self.missing_nodes),
            relation_evidence_node_coverage=len(self.valid_nodes)/max(1,len(t)),
            top_k_imputation_participation=top,relation_ranking_impact=relation_rank_impact,
            by_relation={k:dict(v,raw_coverage=v['raw_valid']/v['events'],
                      effective_coverage=v['calibrated_valid']/v['events']) for k,v in self.relations.items()},
            cold_start_definition='endpoint itself unseen before its first TEST event after complete TRAIN+VAL replay',
            cold_start={name:node_metrics([row for row in rr if row['node_id'] in self.cold_nodes]) for name,rr in rows.items()},
            first_repeated_distributions={f'{g}/{v}':dict(n=a[0],mean=a[1]/a[0],min=a[2],max=a[3],histogram=a[4],
                bins='underflow <0; 100 bins [0,20) width .2; overflow >=20') for (g,v),a in self.groups.items()},
            type_valid_relation_spearman=correlation,correlation_covered_nodes=len(common),
            imputation_participation_definition='at least one missing-relation event touches the Top-K node',
            coverage_policy='all-node metrics retain imputation; relation_valid_only_score is diagnostic and null without evidence, never substituted'))


def verify_frozen(frozen, frozen_base, source_identity, contract=None):
    """Check every referenced artifact before opening TEST events or labels."""
    if frozen.get('stage') != 'FROZEN_EVALUATION' or frozen.get('source_identity') != source_identity:
        raise ValueError('invalid frozen data/stage')
    profiles=frozen['profiles']
    if not {'B','C','D'}.issubset(profiles['BCD']['names']) or profiles['BCD']['checkpoint'] != frozen['primary_bcd_checkpoint']:
        raise ValueError('B/C/D checkpoint identity mismatch')
    all_names=[name for profile in profiles.values() for name in profile['names']]
    if set(all_names) != {'A','B','C','D','B_type_selected'} or len(all_names) != 5:
        raise ValueError('frozen evaluation profiles must cover each predefined result exactly once')
    for key,profile in profiles.items():
        model_name='A' if key=='A' else 'B'
        if profile['checkpoint']['model'] != model_name or (contract and profile['config'] != contract['resolved'][model_name]):
            raise ValueError('frozen model/config mismatch')
        check_ref(profile['checkpoint'])
        if sha256(profile['calibrator']) != profile['calibrator_sha256']:
            raise ValueError('frozen calibrator changed')
        for name in profile['names']:
            path=frozen_base/key/name/'node_threshold.json'
            if sha256(path) != profile['threshold_sha256'][name] or json.loads(path.read_text())['threshold'] != profile['thresholds'][name]:
                raise ValueError('frozen threshold changed')


def evaluate_profile(source, cfg, device, nodes, profile, frozen_dir, dest):
    from data_utils import load_training_checkpoint
    from .evaluation_runtime import phase
    check_ref(profile['checkpoint'])
    if sha256(profile['calibrator']) != profile['calibrator_sha256']:
        raise ValueError('frozen calibrator changed')
    for name in profile['names']:
        if sha256(frozen_dir/name/'node_threshold.json') != profile['threshold_sha256'][name]:
            raise ValueError('frozen threshold changed')
    from .inference_calibration import load_inference_calibrator
    with phase('calibrator_load_compact', stage='initialization'):
        calibration = load_inference_calibrator(profile['calibrator'])
    model = build(source,cfg,device,nodes)
    load_training_checkpoint(model,profile['checkpoint']['path'],restore_rng=False,map_location='cpu')
    replay_receipt = replay(model,source,cfg,('train','val'))
    tracker = HistoryCategories();tracker.replay(source,cfg)
    aggs = {name:TopNodes() for name in profile['names']}
    diagnostics = Diagnostics()
    from contextlib import ExitStack
    with ExitStack() as stack:
        writers = {}
        for name in aggs:
            target=dest/name;target.mkdir()
            handle=stack.enter_context((target/'event_predictions.csv').open('x',newline='',encoding='utf-8',buffering=4*1024**2))
            writers[name]=None,handle
        for chunk in score_batches(model,source,cfg,'test',MappedHistory(source,cfg),device,tracker):
            with phase('relation_calibration'):
                records = list(calibration.iter_combined(chunk))
            with phase('diagnostics_top5'):
                for record in records:
                    diagnostics.add(record)
                    for name,agg in aggs.items():
                        agg.add(record['srcnode'],record['dstnode'],event_score(record,MODES[name]))
            with phase('event_csv_write'):
                for record in records:
                    for name in aggs:
                        value=event_score(record,MODES[name])
                        row=dict(record,score_mode=MODES[name],score_calibrated=value,
                                 relation_imputed=MODES[name]=='relation' and record['relation_imputed'],
                                 fusion_fallback=MODES[name]=='fusion' and record['fusion_fallback'])
                        writer,handle=writers[name]
                        if writer is None:
                            from .evaluation_audit import PositionalDictWriter
                            writer=PositionalDictWriter(handle,fieldnames=list(row));writer.writeheader();writers[name]=writer,handle
                        writer.writerow(row)
        with phase('event_csv_flush',stage='export'):
            for _,handle in writers.values():handle.flush()
    # Labels are first opened after predictions and thresholds have been fixed.
    with (source.manifest_path.parent/'ground_truth_nodes.pkl').open('rb') as handle:
        labels={int(x) for x in pickle.load(handle)}
    all_rows={};computed_metrics={}
    for name,agg in aggs.items():
        with phase('node_aggregation_finalize',stage='export'):
            scores=agg.scores()
        threshold=profile['thresholds'][name]
        if set(scores) != set(diagnostics.type_nodes.values):
            raise ValueError('node universe changed by score mode')
        evidence_scores=diagnostics.relation_nodes.scores()
        rr=[dict(node_id=n,score=s,y_hat=int(s>threshold),y_true=int(n in labels),
                 relation_valid_only_score=evidence_scores.get(n),
                 relation_evidence=n in diagnostics.valid_nodes,imputation_participated=n in diagnostics.missing_nodes,
                 cold_start=n in diagnostics.cold_nodes) for n,s in sorted(scores.items())]
        all_rows[name]=rr;target=dest/name
        with phase('node_csv_export',stage='export'),(target/'node_predictions.csv').open('x',newline='',encoding='utf-8',buffering=4*1024**2) as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rr[0]));writer.writeheader();writer.writerows(rr)
        with phase('node_metrics',stage='export'):
            computed_metrics[name]=node_metrics(rr)
        write_json(target/'metrics.json',dict(computed_metrics[name],test_status='EXPLORATORY_CONDITIONAL',
                    ground_truth_nodes_total=len(labels),ground_truth_outside_test_universe=len(labels-set(scores))))
        resolved = dict(profile['config'], rcd=dict(profile['config']['rcd'],
                        score_mode=MODES[name], inference_only=name in ('C','D')))
        write_json(target/'config_resolved.json',dict(resolved,p5_19_score_mode=MODES[name],
                    p5_19_checkpoint_selector='val_type_ce' if name in ('A','B_type_selected') else 'val_joint_loss'))
        write_json(target/'checkpoint_manifest.json',dict(profile['checkpoint'],shared_bcd=name in ('B','C','D'),
                    calibrator_sha256=profile['calibrator_sha256'],normal_replay=replay_receipt,
                    ground_truth_source=str(source.manifest_path.parent/'ground_truth_nodes.pkl'),
                    ground_truth_sha256=sha256(source.manifest_path.parent/'ground_truth_nodes.pkl')))
        write_json(target/'node_threshold.json',json.loads((frozen_dir/name/'node_threshold.json').read_text()))
    with phase('diagnostics_summary',stage='export'):
        summary=diagnostics.summary(all_rows)
    write_json(dest/('diagnostics_'+'_'.join(profile['names'])+'.json'),
               dict(summary,rcd_applicable=cfg.rcd.enabled))
    if 'B' in all_rows and 'D' in all_rows:
        b={r['node_id']:r for r in all_rows['B']};d={r['node_id']:r for r in all_rows['D']}
        new=[n for n in d if d[n]['y_hat'] and not b[n]['y_hat']]
        lost=[n for n in b if b[n]['y_hat'] and not d[n]['y_hat']]
        mb,md=node_metrics(all_rows['B']),node_metrics(all_rows['D'])
        bp={n for n,r in b.items() if r['y_hat'] and r['y_true']};dp={n for n,r in d.items() if r['y_hat'] and r['y_true']}
        write_json(dest/'fusion_complementarity.json',dict(new_tp=sum(d[n]['y_true'] for n in new),
            new_fp=sum(not d[n]['y_true'] for n in new),lost_tp=sum(b[n]['y_true'] for n in lost),
            lost_fp=sum(not b[n]['y_true'] for n in lost),new_tp_nodes=sorted(dp-bp),lost_tp_nodes=sorted(bp-dp),
            common_tp_nodes=sorted(bp&dp),delta_ap=md['ap']-mb['ap'] if md['ap'] is not None and mb['ap'] is not None else None,
            recall_at_k={'B':mb['recall_at_k'],'D':md['recall_at_k']},
            changed_prediction_nodes=new+lost,changed_node_distances_to_threshold=[dict(node_id=n,
                b_margin=b[n]['score']-profile['thresholds']['B'],d_margin=d[n]['score']-profile['thresholds']['D']) for n in new+lost],
            ranking_spearman=finite_json(float(spearmanr([b[n]['score'] for n in b],[d[n]['score'] for n in b]).statistic))
                if len(b)>1 and len({r['score'] for r in b.values()})>1 and len({r['score'] for r in d.values()})>1 else None))
    return computed_metrics
