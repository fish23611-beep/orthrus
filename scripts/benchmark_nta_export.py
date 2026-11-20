#!/usr/bin/env python3
"""Benchmark exact TEST export on normal VAL scores and synthetic metadata."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from mstc.nta_calibration import query_batch
from mstc.nta_experiment import FIELDS, make_test_writers, record_view, write_test_chunk
from mstc.paired_evaluation import TopNodes


def events(raw):
    for r in raw:
        ce, evidence, count = float(r['loss_type']), float(r['nta_relation_evidence']), int(r['nta_candidate_count'])
        valid = count > 0
        yield dict(event_index=int(r['event_index']), time=int(r['event_index']),
                   srcnode=int(r['srcnode']), dstnode=int(r['dstnode']), src_type=int(r['src_type']),
                   dst_type=int(r['dst_type']), edge_type_index=int(r['edge_type_index']),
                   score_raw=ce, loss_type=ce, score_relation=evidence if valid else None,
                   loss_rcd=evidence if valid else None, relation_valid=valid, candidate_count=count,
                   loss_joint=ce+.1*evidence if valid else ce, score_nta=float(r['score_nta']),
                   nta_relation_evidence=evidence, nta_candidate_count=count, nta_cold=bool(r['nta_cold']))


def original_chunk(chunk, writers, fields, calibrators, aggs, counts):
    started = perf_counter()
    calibrated = {mode: query_batch(cal, chunk, FIELDS[mode], record_view)
                  for mode, cal in calibrators.items()}
    elapsed = perf_counter()-started
    for i, event in enumerate(chunk):
        endpoints = (event['srcnode'], event['dstnode'])
        counts.update(endpoints)
        for mode, agg in aggs.items():
            score, p, level = calibrated[mode][i]
            agg.add(*endpoints, score)
            row = dict(event, score_raw=event[FIELDS[mode]], score_calibrated=score,
                       score_mode=mode, empirical_p=p, calibration_level=level)
            writers[mode].writerow([row[k] for k in fields])
    return elapsed


def run(chunks, calibrators, paths, optimized):
    fields = tuple(chunks[0][0])
    aggs = {mode: TopNodes() for mode in calibrators}
    references = {mode: {} for mode in calibrators}
    counts = Counter()
    lookup = 0.
    started = perf_counter()
    with ExitStack() as stack:
        files = {mode: stack.enter_context(gzip.open(path, 'wt', compresslevel=3, newline='', encoding='utf-8'))
                 for mode, path in paths.items()}
        writers = make_test_writers(files, fields)
        output_fields = (*fields, 'score_calibrated', 'score_mode', 'empirical_p', 'calibration_level')
        for chunk in chunks:
            if optimized:
                lookup += write_test_chunk(chunk, writers, fields, calibrators, references, aggs, counts)
            else:
                lookup += original_chunk(chunk, writers, output_fields, calibrators, aggs, counts)
    elapsed = perf_counter()-started
    return dict(seconds=elapsed, calibration_seconds=lookup), counts, {m: a.scores() for m, a in aggs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--events', type=int, default=65536)
    args = parser.parse_args()
    root = args.frozen / 'frozen/M1'
    raw = np.load(root / 'normal_val_raw.npy', mmap_mode='r')
    sample = list(events(raw[:args.events]))
    chunks = [sample[i:i+512] for i in range(0, len(sample), 512)]
    calibrators = {}
    for mode in FIELDS:
        with (root/mode/'calibrator.pkl').open('rb') as handle:
            calibrators[mode] = pickle.load(handle)
    with TemporaryDirectory(prefix='nta-export-bench-') as temp:
        paths = [{m: Path(temp)/f'{trial}-{m}.csv.gz' for m in calibrators} for trial in range(2)]
        old, old_counts, old_scores = run(chunks, calibrators, paths[0], False)
        new, new_counts, new_scores = run(chunks, calibrators, paths[1], True)
        assert old_counts == new_counts and old_scores == new_scores
        receipts = {}
        for mode in calibrators:
            a, b = (gzip.decompress(p[mode].read_bytes()) for p in paths)
            assert a == b
            receipts[mode] = hashlib.sha256(a).hexdigest()
    args.output.write_text(json.dumps(dict(events=len(sample), baseline=old, optimized=new,
                                           csv_sha256=receipts, bitwise=True), indent=2) + '\n')


if __name__ == '__main__':
    main()
