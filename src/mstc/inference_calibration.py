"""Compact TEST-only view of a frozen calibrator; VAL/LOO stays on the original."""
from collections import defaultdict
from copy import copy
import gc
from itertools import islice
import math
import pickle
import numpy as np
from .rcd_scoring import DualViewCalibrator


class FrozenInferenceCalibrator:
    """Retain only immutable fitted distributions and fixed reference counts.

    No fit, threshold selection or label access is performed. The serialized
    calibrator and the original object's VAL LOO identity remain unchanged.
    """
    def __init__(self, frozen):
        self.reference_count = len(frozen.reference)
        self.alpha = frozen.alpha
        self.type_calibrator = self._distribution_view(frozen.type_calibrator)
        self.relation_calibrators = {k:self._distribution_view(v) for k,v in frozen.relation_calibrators.items()}
        self.ceiling = math.log(self.reference_count+1.)

    @staticmethod
    def _distribution_view(calibrator):
        result = copy(calibrator)
        result._fit_events = ()
        return result

    @staticmethod
    def _scores(calibrator, queries):
        groups = defaultdict(list)
        for i,event in queries:
            reference,level = calibrator._select_reference(event,leave_one_out=False)
            groups[id(reference)].append((i,event,reference,level))
        output = {}
        for values in groups.values():
            reference = values[0][2]
            positions = np.searchsorted(reference,np.asarray([v[1].score for v in values],dtype=np.float64),side='left')
            size = int(reference.size)
            for (i,event,_,level),left in zip(values,positions):
                # Keep the original scalar double division and libm log.
                p = (1.0+int(size-left))/(size+1.0)
                output[i] = (float(-math.log(max(p,calibrator.epsilon))),level)
        return output

    def iter_combined(self, records, *, validation=False):
        if validation:
            raise ValueError('compact view is TEST-only; use frozen original for VAL LOO')
        source = iter(records)
        while True:
            chunk = list(islice(source,512))
            if not chunk: return
            type_queries=[];relation_queries=defaultdict(list)
            for i,record in enumerate(chunk):
                type_queries.append((i,self.type_calibrator._normalise_event(dict(record,score_raw=record['loss_type']))))
                count = int(record.get('candidate_count',0))
                rc = self.relation_calibrators.get(count)
                if DualViewCalibrator.relation_present(record) and rc is not None:
                    relation_queries[count].append((i,rc._normalise_event(dict(record,score_raw=record['score_relation']))))
            types = self._scores(self.type_calibrator,type_queries)
            relations = {}
            for count,queries in relation_queries.items():
                relations.update(self._scores(self.relation_calibrators[count],queries))
            for i,record in enumerate(chunk):
                t_score,level = types[i];valid = i in relations
                r_score,r_level = relations.get(i,(None,'missing_reference_or_candidate'))
                yield dict(record,score_type_calibrated=t_score,score_relation_calibrated=r_score,
                    relation_calibration_valid=valid,calibration_level=level,relation_calibration_level=r_level,
                    score_relation_imputed=r_score if valid else self.ceiling,
                    score_fusion=self.alpha*t_score+(1-self.alpha)*r_score if valid else t_score,
                    relation_imputed=not valid,fusion_fallback=not valid)


def load_inference_calibrator(path):
    # Pickle builds an acyclic but very large reference graph. Disable only
    # cyclic scanning during this bounded load, then release LOO-only records.
    enabled = gc.isenabled()
    try:
        gc.disable()
        with open(path,'rb') as handle: frozen = pickle.load(handle)
        result = FrozenInferenceCalibrator(frozen)
        del frozen
    finally:
        if enabled: gc.enable()
    return result
