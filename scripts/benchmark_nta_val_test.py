#!/usr/bin/env python3
"""Compare four normal VAL windows with identical TRAIN and VAL history."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch

from mstc import paired_experiment as paired
from mstc.nta_calibration import query_batch
from mstc.nta_experiment import FIELDS, VAL_DTYPE, configurations, load_profile_model, read_json, record_view, write_normal_batch
from mstc.paired_data import MappedHistory, PairedWindowSource, scoring_history
from mstc.paired_evaluation import TopNodes


def legacy_module(tree):
    spec = importlib.util.spec_from_file_location('mstc.legacy_val_bench', tree / 'src/mstc/paired_experiment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commit(model, batch):
    model.candidate_sampler.observe_batch(batch)
    model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)


def timed(owner, name, counts, key, observe=None):
    previous = getattr(owner, name)

    def wrapped(*args, **kwargs):
        start = perf_counter()
        result = previous(*args, **kwargs)
        counts[key] += perf_counter() - start
        counts[key + '_calls'] += 1
        if observe is not None:
            observe(args, result)
        return result

    return patch.object(owner, name, wrapped)


def update_hash(digest, *values):
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous().numpy()
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        else:
            digest.update(repr(value).encode())


def make_lane(args, source, cfg, nodes, checkpoint, changed, dest, n):
    model = load_profile_model(source, cfg, args.device, nodes, checkpoint)
    model.eval()
    history = MappedHistory(source, cfg, nta_inference=True)
    if changed:
        history = scoring_history(history)
    raw = np.lib.format.open_memmap(dest, mode='w+', dtype=VAL_DTYPE, shape=(n,))
    return dict(model=model, history=history, raw=raw, rows=[], sums=[], proof=hashlib.sha256(),
                records=[], changed=changed, bytes=0, offset=0)


def score_lane(lane, batch, source, args, cfg, timings, previous, validate):
    model, history = lane['model'], lane['history']
    observed = {}
    graph = Counter()

    def forward(_pos, out):
        observed['output'] = out

    def scan(pos, records):
        scale, sampled = pos[:2]
        graph[scale + '_edges'] += len(records)
        graph[scale + '_valid_slots'] += int(sampled[scale + '_mask'].sum())
        graph[scale + '_query_nodes'] += len(sampled['query_nodes'])
        if validate:
            observed.setdefault('history', []).append(records)

    def load(_pos, _out):
        graph['mmap_reopens'] += 1

    phases = Counter()
    with ExitStack() as stack:
        for owner, name, label, hook in (
                (model, 'forward', 'forward', forward),
                (model.candidate_sampler, 'prepare_batch', 'candidate_prepare', None),
                (model.encoder, '_scan_scale', 'history_scan', scan),
                (model.encoder, 'commit_history', 'history_commit', None),
                (model.candidate_sampler, 'commit_prepared', 'candidate_commit', None),
                (model.encoder.src_linear, 'forward', 'projection', None),
                (model.encoder.dst_linear, 'forward', 'projection', None),
                (history, 'get_event_values', 'history_rows', None),
                (source, '_open', 'mmap_open', load)):
            stack.enter_context(timed(owner, name, phases, label, hook))
        start_event = torch.cuda.Event(enable_timing=True) if args.device.type == 'cuda' else None
        stop_event = torch.cuda.Event(enable_timing=True) if start_event is not None else None
        start = perf_counter()
        if start_event is not None:
            start_event.record()
        if lane['changed']:
            arrays = paired.score_nta_arrays(model, batch, history, args.device, cfg.nta.scoring, strict=True)
        else:
            records = previous.score_nta_records(model, batch, history, args.device, cfg.nta.scoring, strict=True)
        scored = perf_counter()
        if stop_event is not None:
            stop_event.record()
            torch.cuda.synchronize()
        waited = perf_counter()
        begin = lane['offset']
        end = begin + batch.num_events
        block = lane['raw'][begin:end]
        if lane['changed']:
            sums = write_normal_batch(block, batch, arrays)
        else:
            block[:] = np.fromiter((tuple(r[key] for key in block.dtype.names) for r in records),
                                   dtype=VAL_DTYPE, count=len(records))
            relations = [r['loss_rcd'] for r in records if r['relation_valid']]
            sums = math.fsum(r['loss_type'] for r in records), math.fsum(relations), len(relations)
        saved = perf_counter()
    lane['sums'].append(sums)
    lane['offset'] = end
    if validate:
        out = observed['output']
        for key in ('candidate_ids', 'candidate_reasons', 'relation_valid', 'loss_type', 'score_relation',
                    'loss_rcd', 'score_nta', 'nta_relation_evidence', 'nta_candidate_count', 'nta_cold'):
            update_hash(lane['proof'], out[key])
        if lane['changed']:
            records = paired.nta_records_from_arrays(batch, arrays)
        update_hash(lane['proof'], observed['history'], records)
        lane['records'].extend(records)
    profile = model.last_rcd_diagnostics
    lane['rows'].append(dict(
        window=batch.source_window, events=batch.num_events, first=int(batch.global_event_index[0]),
        last=int(batch.global_event_index[-1]), input_seconds=timings, seconds=saved - start + timings,
        record_seconds=max(0., scored - start - phases['forward']), sync_seconds=waited - scored,
        store_seconds=saved - waited, cuda_stream_seconds=(start_event.elapsed_time(stop_event) / 1000
                                                            if start_event is not None else None),
        positive_encoder=profile['positive_encoder_seconds'], candidate_encoder=profile['candidate_encoder_seconds'],
        candidates=int(observed['output']['nta_candidate_count'].sum()),
        **phases, **graph))


def calibrate(lane, profile, path):
    digest = hashlib.sha256()
    for mode, definition in profile['modes'].items():
        with (path / mode / 'calibrator.pkl').open('rb') as handle:
            cal = pickle.load(handle)
        agg = TopNodes()
        for offset in range(0, len(lane['records']), 512):
            chunk = lane['records'][offset:offset + 512]
            for row, result in zip(chunk, query_batch(cal, chunk, FIELDS[mode], record_view)):
                agg.add(row['srcnode'], row['dstnode'], result[0])
                update_hash(digest, result)
        scores = agg.scores()
        order = sorted(scores, key=lambda n: (-scores[n], n))
        threshold = definition['threshold']
        update_hash(digest, agg.values, scores, order, threshold, [scores[n] > threshold for n in order])
    return digest.hexdigest()


def selected_windows(source, size, number):
    headers = [h for h in source.active if h['split'] == 'val']
    choices = [h for h in headers if h['selected_events'] >= size * number]
    total = sum(h['selected_events'] for h in headers)
    offset = headers[0]['global_offset']
    return sorted({min(choices, key=lambda h: abs(h['global_offset'] + h['selected_events']/2 -
                    offset - total * q))['index'] for q in (.08, .30, .64, .92)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('/tmp/orthrus-nta-frozen-reuse'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batches', type=int, default=20)
    parser.add_argument('--models', nargs='+', choices=('M0', 'M1'), default=['M0', 'M1'])
    args = parser.parse_args()
    args.device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = PairedWindowSource(args.dataset)
    frozen = read_json(args.frozen / 'frozen_evaluation.json')
    assert frozen['source_identity'] == source.identity()
    nodes = source.nodes()
    base, nta = configurations(args.dataset, args.frozen, 6)
    nta.detection.gnn_training.num_epochs = 1
    size = nta.detection.gnn_training.encoder.batch_size
    windows = selected_windows(source, size, args.batches)
    assert len(windows) == 4
    n = size * len(windows) * args.batches
    previous = legacy_module(args.baseline)
    print('selected', args.dataset, windows, n, flush=True)
    with TemporaryDirectory(prefix='nta-window-bench-') as temporary, torch.no_grad():
        dest = Path(temporary)
        lanes = {}
        for tag in args.models:
            cfg = base if tag == 'M0' else nta
            ckpt = frozen['profiles'][tag]['checkpoint']
            lanes[tag] = [make_lane(args, source, cfg, nodes, ckpt, changed, dest / f'{tag}-{changed}.npy', n)
                          for changed in (False, True)]
        combined = [lane for pair in lanes.values() for lane in pair]
        batch_no = 0
        replay_started = perf_counter()
        for batch in source.batches('train', nta, rows_per_chunk=4096):
            for lane in combined:
                commit(lane['model'], batch)
            batch_no += 1
            if batch_no % 1000 == 0:
                print('replay', batch_no, flush=True)
        replay_seconds = perf_counter() - replay_started
        print('TRAIN replay seconds', replay_seconds, flush=True)
        if args.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        val_started = perf_counter()
        window_rows = Counter()
        for batch in source.batches('val', nta, profile=True):
            window = batch.source_window
            window_rows[window] += 1
            within = window_rows[window]
            if window in windows and 3 <= within <= args.batches + 2 and batch.num_events == size:
                for pair in lanes.values():
                    order = pair if within % 2 else reversed(pair)
                    for lane in order:
                        score_lane(lane, batch, source, args, nta, batch.input_read_parse_seconds,
                                   previous, validate=within <= 6)
                if within == args.batches + 2 or batch.source_window_last:
                    print('scored window', window, flush=True)
            else:
                for lane in combined:
                    commit(lane['model'], batch)
            if window == windows[-1] and (within == args.batches + 2 or batch.source_window_last):
                break
        result = dict(dataset=args.dataset, windows=windows, train_replay_seconds=replay_seconds,
                      val_with_prefix_seconds=perf_counter() - val_started,
                      process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, models={})
        if args.device.type == 'cuda':
            result['peak_cuda_mib'] = torch.cuda.max_memory_allocated() / 2**20
        for tag, (old, new) in lanes.items():
            profile = frozen['profiles'][tag]
            root = args.frozen / 'frozen' / tag
            assert old['offset'] == new['offset'] and old['offset'] > 0
            a, b = (lane['raw'][:lane['offset']] for lane in (old, new))
            archive = np.load(root / 'normal_val_raw.npy', mmap_mode='r')
            archived_rows = archive[np.searchsorted(archive['event_index'], a['event_index'])]
            assert a.tobytes() == b.tobytes() == archived_rows.tobytes()
            assert old['sums'] == new['sums']
            assert old['proof'].hexdigest() == new['proof'].hexdigest()
            assert calibrate(old, profile, root) == calibrate(new, profile, root)
            for lane in (old, new):
                started = perf_counter()
                lane['raw'].flush()
                lane['flush_seconds'] = perf_counter() - started
            result['models'][tag] = dict(
                events=old['offset'], checked_events=len(old['records']), bitwise=True,
                raw_sha256=hashlib.sha256(a.tobytes()).hexdigest(), proof=old['proof'].hexdigest(),
                baseline=old['rows'], optimized=new['rows'],
                baseline_flush_seconds=old['flush_seconds'], optimized_flush_seconds=new['flush_seconds'],
                projection_rows=new['history'].projection_rows,
                projection_calls=new['history'].projection_calls,
                mapped_windows=len(new['history']._scoring_windows))
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
