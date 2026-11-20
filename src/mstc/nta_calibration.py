"""Compact normal reference construction and grouped exact empirical calibration."""

from collections import defaultdict
import math

import numpy as np

from .calibration import HierarchicalRelationCalibrator


def row_groups(raw, fields):
    keys = np.stack([raw[key] for key in fields], axis=-1)
    ordered = np.lexsort(tuple(keys[:, i] for i in reversed(range(len(fields)))))
    keys = keys[ordered]
    starts = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    for rows in np.split(ordered, starts):
        yield tuple(int(raw[key][rows[0]]) for key in fields), rows


def fit_normal_columns(raw, field, **options):
    """Same empirical arrays as fit(), without one Python object per normal event."""
    model = HierarchicalRelationCalibrator(**options)
    scores = np.asarray(raw[field], dtype=np.float64)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError('invalid normal calibration scores')
    triples = ('src_type', 'edge_type_index', 'dst_type')
    type_pairs = ('src_type', 'dst_type')
    model.triplet_scores = {key: np.sort(scores[rows]) for key, rows in row_groups(raw, triples)}
    model.type_pair_scores = {key: np.sort(scores[rows]) for key, rows in row_groups(raw, type_pairs)}
    model.global_scores = np.sort(scores)
    model._fitted = True
    return model


def validation_columns(model, raw, field):
    """LOO against the exact same immutable rows used to fit the reference."""
    result = np.empty(len(raw), dtype=np.float64)
    at_ceiling = 0
    for key, rows in row_groups(raw, ('src_type', 'edge_type_index', 'dst_type')):
        event = model._normalise_event(dict(src_type=key[0], edge_type_index=key[1],
                                            dst_type=key[2], score_raw=0.))
        ref, _ = model._select_reference(event, leave_one_out=True)
        count_ge = ref.size - np.searchsorted(ref, raw[field][rows], side='left')
        if np.any(count_ge < 1):
            raise ValueError('normal calibration reference omitted a LOO row')
        for i, count in zip(rows, count_ge):
            p = int(count) / float(ref.size)
            at_ceiling += int(count == 1)
            result[i] = -math.log(max(p, model.epsilon))
    return result, at_ceiling


def query_batch(model, records, field, record_view):
    groups = defaultdict(list)
    result = [None] * len(records)
    for i, row in enumerate(records):
        event = model._normalise_event(record_view(row, field))
        ref, level = model._select_reference(event, leave_one_out=False)
        groups[id(ref)].append((i, event.score, ref, level))
    for group in groups.values():
        ref = group[0][2]
        positions = np.searchsorted(ref, [x[1] for x in group], side='left')
        for (i, _, _, level), left in zip(group, positions):
            p = (1. + int(ref.size - left)) / (ref.size + 1.)
            result[i] = (-math.log(max(p, model.epsilon)), p, level)
    return result


def query_nta_batch(model, references, records, field):
    """Grouped exact queries for typed records from the NTA scorer."""
    values = ((row['src_type'], row['edge_type_index'], row['dst_type'], row[field]) for row in records)
    return query_nta_rows(model, references, values, len(records))


def query_nta_rows(model, references, values, size):
    groups = defaultdict(list)
    result = [None] * size
    for i, (src_type, relation, dst_type, score) in enumerate(values):
        if not math.isfinite(score):
            raise ValueError("score_raw must be a finite float")
        key = (src_type, relation, dst_type)
        cached = references.get(key)
        if cached is None:
            event = model._normalise_event(dict(score_raw=score, src_type=src_type,
                                                edge_type_index=relation, dst_type=dst_type))
            cached = references[key] = model._select_reference(event, leave_one_out=False)
        ref, level = cached
        groups[id(ref)].append((i, score, ref, level))
    for group in groups.values():
        ref = group[0][2]
        left = np.searchsorted(ref, [x[1] for x in group], side='left')
        for (i, _, _, level), pos in zip(group, left):
            p = (1. + int(ref.size - pos)) / (ref.size + 1.)
            result[i] = (-math.log(max(p, model.epsilon)), p, level)
    return result
