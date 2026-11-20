#!/usr/bin/env python3
"""Same-GPU normal VAL comparison with causal TRAIN replay and sparse VAL samples."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import resource
import sys
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from mstc import paired_experiment as paired
from mstc.nta_calibration import query_batch
from mstc.nta_experiment import FIELDS, VAL_DTYPE, configurations, load_profile_model, read_json, record_view
from mstc.paired_data import MappedHistory, PairedWindowSource
from mstc.paired_evaluation import TopNodes


def digest(hash_, value):
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
        hash_.update(str((array.shape, array.dtype)).encode())
        hash_.update(array.tobytes())
    else:
        hash_.update(repr(value).encode())


def measured(owner, attr, timings, label, observe=None):
    function = getattr(owner, attr)

    def wrapped(*args, **kwargs):
        start = perf_counter()
        try:
            result = function(*args, **kwargs)
        finally:
            timings[label] = timings.get(label, 0.) + perf_counter() - start
        if observe is not None:
            observe(args, kwargs, result)
        return result

    return patch.object(owner, attr, wrapped)


def run(args, source, cfg, nta, nodes, profile, tag, optimized, verify):
    started = perf_counter()
    device = torch.device(args.device)
    model = load_profile_model(source, cfg, device, nodes, profile['checkpoint'])
    warmup = paired.replay(model, source, cfg)
    history = MappedHistory(source, cfg, nta_inference=optimized)
    val_headers = [h for h in source.active if h['split'] == 'val']
    first_in_window = {h['global_offset']: h['index'] for h in val_headers}
    targets = set(args.windows)
    last_window = max(targets)
    last_header = next(h for h in val_headers if h['index'] == last_window)
    size = cfg.detection.gnn_training.encoder.batch_size
    last_start = last_header['global_offset'] + size * min(
        (last_header['selected_events'] - 1) // size, args.batches - 1)
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    hashes = {key: sha256() for key in ('forward', 'candidates', 'history', 'records', 'calibrated',
                                        'node_scores', 'rankings', 'threshold', 'predictions')}
    records = []
    rows, timings = [], {}

    def observe_forward(_args, _kw, out):
        for key in ('loss_type', 'loss_rcd', 'score_relation', 'score_nta', 'nta_relation_evidence',
                    'nta_candidate_count', 'nta_cold', 'relation_valid'):
            digest(hashes['forward'], out[key])
        digest(hashes['candidates'], out['candidate_ids'])
        digest(hashes['candidates'], out['candidate_reasons'])

    def observe_history(pos, _kw, out):
        digest(hashes['history'], pos[0])
        digest(hashes['history'], pos[1])
        digest(hashes['history'], out)

    iterator = source.batches('val', cfg)
    with torch.no_grad(), ExitStack() as stack:
        if verify:
            stack.enter_context(measured(model, 'forward', timings, 'forward', observe_forward))
            stack.enter_context(measured(history, 'get_event_values', timings, 'lookup', observe_history))
        else:
            for obj, attr, label in (
                    (model, 'forward', 'forward'), (paired, 'stage_rcd_batch', 'h2d'),
                    (model.candidate_sampler, 'prepare_batch', 'sample_candidates'),
                    (model.encoder, 'encode_readonly', 'encode'),
                    (model.encoder, 'commit_history', 'commit_history'),
                    (model.candidate_sampler, 'commit_prepared', 'commit_candidates'),
                    (history, 'get_event_values', 'lookup'),
                    (source, '_open', 'mmap_open')):
                stack.enter_context(measured(obj, attr, timings, label))
        batch_in_window = 0
        scored = 0
        prefix = 0
        while True:
            start = perf_counter()
            batch = next(iterator, None)
            if batch is None:
                break
            input_seconds = perf_counter() - start
            event = int(batch.global_event_index[0])
            if event in first_in_window:
                window = first_in_window[event]
                batch_in_window = 0
            batch_in_window += 1
            if window in targets and batch_in_window <= args.batches:
                timings.clear()
                start = perf_counter()
                chunk = paired.score_nta_records(model, batch, history, device, nta.nta.scoring,
                                                 strict=tag == 'M1')
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                wall = perf_counter() - start
                diag = model.last_rcd_diagnostics
                rows.append(dict(window=window, first_event=event, last_event=int(batch.global_event_index[-1]),
                                 events=len(chunk), seconds=wall + input_seconds, input_seconds=input_seconds,
                                 positive_encoder_seconds=diag['positive_encoder_seconds'],
                                 candidate_encoder_seconds=diag['candidate_encoder_seconds'],
                                 **timings))
                if verify:
                    records.extend(chunk)
                scored += len(chunk)
            else:
                model.candidate_sampler.observe_batch(batch)
                model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
                prefix += batch.num_events
            if event >= last_start or (window == last_window and batch_in_window == args.batches):
                break
    if verify:
        digest(hashes['records'], records)
        for mode, receipt in profile['modes'].items():
            with (args.frozen / 'frozen' / tag / mode / 'calibrator.pkl').open('rb') as handle:
                calibrator = pickle.load(handle)
            agg = TopNodes()
            for offset in range(0, len(records), 512):
                chunk = records[offset:offset + 512]
                for record, score in zip(chunk, query_batch(calibrator, chunk, FIELDS[mode], record_view)):
                    digest(hashes['calibrated'], score)
                    agg.add(record['srcnode'], record['dstnode'], score[0])
            node_scores = agg.scores()
            ranking = sorted(node_scores, key=lambda n: (-node_scores[n], n))
            threshold = receipt['threshold']
            digest(hashes['node_scores'], node_scores)
            digest(hashes['rankings'], ranking)
            digest(hashes['threshold'], threshold)
            digest(hashes['predictions'], [int(node_scores[node] > threshold) for node in ranking])
    telemetry = dict(total_seconds=perf_counter() - started, rows=rows, events=scored, unscored_val_prefix_events=prefix, replay=warmup,
                     rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                     history=history.runtime_identity())
    if device.type == 'cuda':
        telemetry.update(cuda_mib=torch.cuda.max_memory_allocated() / 2**20,
                         cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    if verify:
        path = args.frozen / 'frozen' / tag / 'normal_val_raw.npy'
        frozen = np.load(path, mmap_mode='r')
        fields = frozen.dtype.names
        observed = np.fromiter((tuple(record[key] for key in fields) for record in records),
                               dtype=VAL_DTYPE, count=len(records))
        indices = np.searchsorted(frozen['event_index'], observed['event_index'])
        original = frozen[indices]
        telemetry['frozen_equal_rows'] = {field: int(np.count_nonzero(observed[field] == original[field]))
                                          for field in fields}
        telemetry['sha256'] = {key: digest_.hexdigest() for key, digest_ in hashes.items()}
    return telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('THEIA_E3', 'THEIA_E5'), required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=('M0', 'M1'), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--windows', type=int, nargs='+', default=[0, 3])
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = PairedWindowSource(args.dataset)
    nodes = source.nodes()
    base, nta = configurations(args.dataset, args.frozen, 6)
    nta.detection.gnn_training.num_epochs = 1
    frozen = read_json(args.frozen / 'frozen_evaluation.json')
    assert source.identity() == frozen['source_identity']
    cfg = base if args.model == 'M0' else nta
    result = {}
    order = [False, True] if not args.reverse else [True, False]
    for optimized in order:
        tag = 'optimized' if optimized else 'baseline'
        result[tag] = run(args, source, cfg, nta, nodes, frozen['profiles'][args.model],
                          args.model, optimized, args.verify)
        print(tag, result[tag]['events'], sum(row['seconds'] for row in result[tag]['rows']), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    if args.verify and result['baseline']['sha256'] != result['optimized']['sha256']:
        raise ValueError('normal VAL scores diverged')


if __name__ == '__main__':
    main()
