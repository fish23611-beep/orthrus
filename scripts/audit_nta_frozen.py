#!/usr/bin/env python3
"""Verify normal-only frozen artifacts and summarize the archived B/S0 TEST."""
import argparse
import csv
from hashlib import sha256 as hash_bytes
import heapq
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np

from mstc.nta_experiment import read_json, verify_normal_freeze
from mstc.paired_data import PairedWindowSource, sha256
from mstc.paired_evaluation import KS


def file_receipt(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


def archived_metrics(contract):
    root = Path(contract['model_b']['historical'])
    manifest = read_json(root / 'result_sha256.json')
    names = ('evaluation/B/node_predictions.csv', 'evaluation/B/metrics.json',
             'evaluation/B/node_threshold.json')
    files = [file_receipt(root / name) for name in names]
    for name, info in zip(names, files):
        if info['sha256'] != manifest[name]:
            raise ValueError(f'Archived B/S0 digest changed: {name}')
    metrics = read_json(root / names[1])
    with (root / names[0]).open(newline='') as handle:
        rows = csv.DictReader(handle)
        top = heapq.nlargest(max(KS), ((float(r['score']), -int(r['node_id']), int(r['y_true']))
                                       for r in rows))
    metrics['precision_at_k'] = {str(k): sum(x[2] for x in top[:k]) / min(k, len(top)) for k in KS}
    metrics['prevalence'] = metrics['positives'] / metrics['nodes']
    return dict(metrics=metrics, files=files, inventory=read_json(root / 'data_inventory.json'))


def audit(run):
    contract = read_json(run / 'experiment_contract.json')
    source = PairedWindowSource(contract['dataset'])
    frozen = verify_normal_freeze(run, source, contract['model_b'])
    status = read_json(run / 'status.json')
    launcher = run.with_name(run.name + '.launcher')
    acceptance_path = launcher / 'acceptance.json'
    if not acceptance_path.exists():
        acceptance_path = run.parent / 'acceptance.json'
    acceptance = read_json(acceptance_path) if acceptance_path.exists() else None
    if status['stage'] != 'COMPLETE' or status['test_read'] or (acceptance and not acceptance['complete']):
        raise ValueError(f'Normal freeze did not complete: {run}')
    arrays, profiles = {}, {}
    for name, profile in frozen['profiles'].items():
        root = run / 'frozen' / name
        path = root / 'normal_val_raw.npy'
        raw = arrays[name] = np.load(path, mmap_mode='r')
        scores = ('loss_type', 'score_nta', 'nta_relation_evidence')
        if not all(np.isfinite(raw[key]).all() for key in scores):
            raise ValueError(f'Nonfinite VAL scores: {path}')
        order_sha = hash_bytes(np.ascontiguousarray(raw['event_index']).tobytes()).hexdigest()
        profiles[name] = dict(profile, raw_path=str(path), raw_bytes=path.stat().st_size,
                              dtype=raw.dtype.descr, min_id=int(raw['event_index'][0]),
                              max_id=int(raw['event_index'][-1]), val_order_sha256=order_sha,
                              mean_candidates=float(raw['nta_candidate_count'].mean()),
                              cold_fraction=float(raw['nta_cold'].mean()))
    archived = archived_metrics(contract)
    return dict(run=str(run), stage=status['stage'], test_read=frozen['test_read'],
                git_commit=status['git_commit'], sampler=contract['sampler_runtime'],
                config_hash=contract['config_hash'], val_windows=sum(h['split'] == 'val' for h in source.active),
                contract=file_receipt(run / 'experiment_contract.json'),
                freeze=file_receipt(run / 'frozen_evaluation.json'),
                profiles=profiles, acceptance=acceptance,
                m0_m1_equal_rows={name: int((arrays['M0'][name] == arrays['M1'][name]).sum())
                                  for name in arrays['M0'].dtype.names},
                archived_B_S0=archived)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
