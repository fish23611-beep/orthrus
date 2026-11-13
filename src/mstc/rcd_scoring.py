"""双视角正常参考校准；仅 fit 正常 VAL，标签不进入任何计算。"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

from .calibration import HierarchicalRelationCalibrator
from .calibration_runner import _save_calibrated_csv

SCORE_MODES = ("type", "relation", "fusion")


def flag(value):
    return value is True or str(value).lower() in ("true", "1")


class DualViewCalibrator:
    def __init__(self, *, min_relation_reference=2, alpha=0.5, **kwargs):
        if alpha != 0.5:
            raise ValueError("RCD v1 融合 alpha 固定为 0.5")
        if min_relation_reference < 2:
            raise ValueError("关系参考至少需要两个独立样本")
        self.alpha = alpha
        self.minimum = min_relation_reference
        self.kwargs = kwargs
        self.type_calibrator = HierarchicalRelationCalibrator(**kwargs)
        self.relation_calibrators = {}

    @staticmethod
    def view(records, field):
        return [dict(r, score_raw=float(r[field])) for r in records]

    @staticmethod
    def relation_present(r):
        return (flag(r.get("relation_valid", False))
                and r.get("score_relation") is not None
                and math.isfinite(float(r["score_relation"]))
                and int(r.get("candidate_count", 0)) > 0)

    def fit(self, normal_validation_records):
        self.reference = [dict(r) for r in normal_validation_records]
        self.relation_calibrators = {}
        self.type_calibrator.fit(self.view(self.reference, "loss_type"))
        self.groups = {}
        for i, r in enumerate(self.reference):
            if self.relation_present(r):
                self.groups.setdefault(int(r["candidate_count"]), []).append(i)
        for count, indices in self.groups.items():
            if len(indices) >= self.minimum:
                calibrator = HierarchicalRelationCalibrator(**self.kwargs)
                calibrator.fit(self.view([self.reference[i] for i in indices], "score_relation"))
                self.relation_calibrators[count] = calibrator
        return self

    def iter_combined(self, records, *, validation=False):
        """Memory-bounded equivalent of all three transforms, with exact LOO identity.

        Callers must exhaust this iterator: count/order validation is completed at EOF.
        Existing P5-17 transform and scoring rules remain unchanged.
        """
        position = 0
        for position, record in enumerate(records, 1):
            event = self.type_calibrator._normalise_event(dict(record, score_raw=record["loss_type"]))
            if validation:
                if position > len(self.reference):
                    raise ValueError("LOO reference length mismatch")
                original = self.reference[position-1]
                if event != self.type_calibrator._fit_events[position-1] or any(
                    record.get(k) != original.get(k) for k in ("event_index", "candidate_count", "relation_valid", "score_relation")
                ):
                    raise ValueError("LOO reference identity/order mismatch")
            p, level = self.type_calibrator._transform_event(event, leave_one_out=validation)
            t_score = float(-math.log(max(p, self.type_calibrator.epsilon)))
            count = int(record.get("candidate_count", 0))
            rc = self.relation_calibrators.get(count)
            valid = self.relation_present(record) and rc is not None
            if validation and len(self.groups.get(count, []))-1 < self.minimum:
                valid = False
            r_score, r_level = None, "missing_reference_or_candidate"
            if valid:
                re = rc._normalise_event(dict(record, score_raw=record["score_relation"]))
                rp, r_level = rc._transform_event(re, leave_one_out=validation)
                r_score = float(-math.log(max(rp, rc.epsilon)))
            yield dict(record, score_type_calibrated=t_score, score_relation_calibrated=r_score,
                       relation_calibration_valid=valid, calibration_level=level,
                       relation_calibration_level=r_level,
                       score_relation_imputed=r_score if valid else math.log(len(self.reference)+1.),
                       score_fusion=self.alpha*t_score+(1-self.alpha)*r_score if valid else t_score,
                       relation_imputed=not valid, fusion_fallback=not valid)
        if validation and position != len(self.reference):
            raise ValueError("LOO reference length mismatch")

    def transform(self, records, *, validation=False):
        records = [dict(r) for r in records]
        type_view = self.view(records, "loss_type")
        if validation:
            # 原校准器验证有序参考身份，保证恰好剔除本事件一次。
            type_scores = self.type_calibrator.transform_val_with_loo(type_view)
        else:
            type_scores = self.type_calibrator.calibrate(type_view)
        relation_scores = {}
        for count, calibrator in self.relation_calibrators.items():
            if validation:
                indices = self.groups[count]
                if len(indices) - 1 < self.minimum:
                    continue
                vals = calibrator.transform_val_with_loo(self.view([records[i] for i in indices], "score_relation"))
            else:
                indices = [i for i, r in enumerate(records) if self.relation_present(r) and int(r["candidate_count"]) == count]
                vals = calibrator.calibrate(self.view([records[i] for i in indices], "score_relation"))
            relation_scores.update(zip(indices, vals))
        outputs = {mode: [] for mode in SCORE_MODES}
        # Relation-only 缺失时采用正常参考可分辨的保守上界，并明确标记未评分。
        # 保留全部节点；该补值不能解释成实际关系证据，指标需同时报告覆盖率。
        ceiling = math.log(len(self.reference) + 1.)
        for i, (record, type_result) in enumerate(zip(records, type_scores)):
            t_score = type_result["score_calibrated"]
            valid = i in relation_scores
            r_score = relation_scores[i]["score_calibrated"] if valid else None
            common = dict(record, score_type_calibrated=t_score,
                          score_relation_calibrated=r_score, relation_calibration_valid=valid,
                          calibration_level=type_result["calibration_level"],
                          relation_calibration_level=relation_scores[i]["calibration_level"] if valid else "missing_reference_or_candidate")
            for mode in SCORE_MODES:
                if mode == "type":
                    value = t_score
                elif mode == "relation":
                    value = r_score if valid else ceiling
                else:
                    value = self.alpha * t_score + (1 - self.alpha) * r_score if valid else t_score
                outputs[mode].append(dict(common, score_mode=mode, score_calibrated=value,
                                          fusion_fallback=(mode == "fusion" and not valid),
                                          relation_imputed=(mode == "relation" and not valid)))
        return outputs


def coverage(records):
    all_nodes, valid_nodes = set(), set()
    valid = 0
    for r in records:
        pair = {r["srcnode"], r["dstnode"]}
        all_nodes.update(pair)
        if r["relation_calibration_valid"]:
            valid += 1
            valid_nodes.update(pair)
    return dict(event_count=len(records), relation_valid_count=valid,
                relation_event_coverage=valid / len(records) if records else 0.,
                relation_node_coverage=len(valid_nodes) / len(all_nodes) if all_nodes else 0.,
                fusion_fallback_ratio=1 - valid / len(records) if records else 0.,
                all_node_count=len(all_nodes), relation_only_policy="保留全节点；缺失关系事件用正常参考分辨率上界补值，指标需结合覆盖率解释")


def run_dual_calibration(validation_records, query_records, output_dir, *, score_mode="fusion",
                         alpha=0.5, min_relation_reference=2, **kwargs):
    if score_mode not in SCORE_MODES:
        raise ValueError("未知 RCD 评分模式")
    calibrator = DualViewCalibrator(alpha=alpha, min_relation_reference=min_relation_reference, **kwargs).fit(validation_records)
    validation = calibrator.transform(validation_records, validation=True)
    query = calibrator.transform(query_records)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(score_mode=score_mode, reference_split="normal_VAL", validation_loo=True,
                   relation_conditioning="effective_candidate_count_then_hierarchical_relation",
                   validation=coverage(validation[score_mode]), query=coverage(query[score_mode]))
    with (root / "calibrator.pkl").open("wb") as f:
        pickle.dump(calibrator, f)
    for mode in SCORE_MODES:
        dest = root / mode
        dest.mkdir(exist_ok=True)
        _save_calibrated_csv(validation[mode], dest / "validation_calibrated.csv")
        _save_calibrated_csv(query[mode], dest / "test_calibrated.csv")
    _save_calibrated_csv(validation[score_mode], root / "validation_calibrated.csv")
    _save_calibrated_csv(query[score_mode], root / "test_calibrated.csv")
    (root / "calibration_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
