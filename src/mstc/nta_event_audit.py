"""Read back exported event and node streams with positional CSV parsing."""

import csv
import gzip
import hashlib
import math

from .paired_data import sha256
from .paired_evaluation import TopNodes


def audit_events(path, *, mode, first_event, event_count, expected_scores):
    aggregate = TopNodes()
    canonical = hashlib.sha256()

    def hashed_lines(handle):
        for line in handle:
            canonical.update(line.encode('utf-8'))
            yield line

    with gzip.open(path, 'rt', encoding='utf-8', newline='') as handle:
        reader = csv.reader(hashed_lines(handle))
        header = next(reader)
        if len(set(header)) != len(header):
            raise ValueError('duplicate TEST event columns')
        field = 'loss_type' if mode == 'S0' else 'score_nta'
        ix, src, dst, raw, ref, val, scoring = (
            header.index(k) for k in ('event_index', 'srcnode', 'dstnode', 'score_raw',
                                      field, 'score_calibrated', 'score_mode')
        )
        count = 0
        for row in reader:
            if (len(row) != len(header) or int(row[ix]) != first_event + count
                    or row[scoring] != mode or float(row[raw]) != float(row[ref])):
                raise ValueError('TEST CSV event identity, order or scoring mode changed')
            score = float(row[val])
            if not math.isfinite(score):
                raise ValueError('nonfinite TEST exported score')
            aggregate.add(int(row[src]), int(row[dst]), score)
            count += 1
    if count != event_count or aggregate.scores() != expected_scores:
        raise ValueError('TEST event readback changed coverage or Top-5 scores')
    return dict(events=count, nodes=len(expected_scores), decompressed_sha256=canonical.hexdigest(),
                gzip_sha256=sha256(path))


def audit_nodes(path, expected_scores, counts, labels, threshold):
    confusion = {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0}
    expected_nodes = iter(sorted(expected_scores))
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        node_i, score_i, decision_i, label_i, count_i = (
            header.index(k) for k in ('node_id', 'score', 'y_hat', 'y_true', 'endpoint_contributions')
        )
        n = 0
        for row in reader:
            node, score = int(row[node_i]), float(row[score_i])
            truth, decision = node in labels, score > threshold
            if (node != next(expected_nodes, None) or score != expected_scores[node]
                    or int(row[label_i]) != truth or int(row[decision_i]) != decision
                    or int(row[count_i]) != counts[node]):
                raise ValueError('TEST node readback changed labels, scores or decisions')
            key = ('tp' if truth else 'fp') if decision else ('fn' if truth else 'tn')
            confusion[key] += 1
            n += 1
    if n != len(expected_scores):
        raise ValueError('incomplete TEST node export')
    return confusion
