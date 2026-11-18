#!/usr/bin/env python3
"""u4090 bounded E3/E5 stage comparisons; score real batches without opening labels."""

import argparse
from collections import defaultdict
from copy import copy
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import csv
import sys
from time import perf_counter

import numpy as np
import torch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-events', type=int, default=32768, choices=(16384, 32768, 65536))
    parser.add_argument('--profile-kernels', action='store_true')
    parser.add_argument('--point', choices=('early', 'middle', 'tail'))
    return parser.parse_args()


def exact_digest(value):
    digest = hashlib.sha256()

    def append(obj):
        if isinstance(obj, torch.Tensor):
            x = obj.detach().cpu().contiguous()
            digest.update(str((x.shape, x.dtype)).encode())
            digest.update(x.numpy().tobytes())
        elif isinstance(obj, dict):
            for key in sorted(obj):
                append(key)
                append(obj[key])
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                append(item)
        else:
            digest.update(repr(obj).encode())
            digest.update(b'\0')

    append(value)
    return digest.hexdigest()


def actual_batches(source, cfg, selections):
    width = cfg.detection.gnn_training.encoder.batch_size
    for header, lo, hi in selections:
        for start in range(lo, hi, width):
            batch = source.rows(header, slice(start, min(start + width, hi)), cfg)
            batch.edge_index = torch.stack((batch.src, batch.dst))
            yield batch


class PointSource:
    def __init__(self, source, selection):
        self.source, self.selection = source, selection

    def batches(self, split, cfg):
        return actual_batches(self.source, cfg, self.selection)


class CumulativeTimes(defaultdict):
    def __init__(self):
        super().__init__(float)

    def call(self, name, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        self[name] += perf_counter() - start
        return result


def point(source, split, choice, capacity):
    windows = [(i, h) for i, h in enumerate(source.active) if h['split'] == split]
    # At least 4 scored batches for mature/tail when enough events exist.
    eligible = [(i, h) for i, h in windows if h['events'] >= 2048]
    if choice == 'early':
        i, header = windows[0]
        start = 0
    elif choice == 'middle':
        i, header = (eligible or windows)[len(eligible or windows)//2]
        start = max(0, (header['events']//1024 - 2)*512)
    else:
        i, header = windows[-1]
        start = max(0, ((header['events'] - 2048)//512)*512)
    end = min(header['events'], start + 2048)
    prefix = []
    left = capacity
    for j in range(i, -1, -1):
        h = source.active[j]
        end_at = start if j == i else h['events']
        if not end_at:
            continue
        lo = max(0, ((end_at - left + 511)//512)*512)
        if lo < end_at:
            prefix.append((h, lo, end_at))
            left -= end_at-lo
        if left < 512:
            break
    if choice != 'early' and not prefix:
        raise ValueError('mature point has no prior events')
    return list(reversed(prefix)), [(header, start, end)]


def profile_point(args, source, cfg, device, split, choice, checkpoint, optimized):
    from mstc.paired_data import MappedHistory
    from mstc.paired_experiment import build, score_batches

    prefix, scoring = point(source, split, choice, args.history_events)
    ranges = prefix + scoring
    ids = []
    for header, lo, hi in ranges:
        raw = source._raw(header['path'])
        ids.extend((raw.src[lo:hi], raw.dst[lo:hi]))
    nodes = torch.unique(torch.cat(ids), sorted=True)
    full = MappedHistory(source, cfg)
    times = CumulativeTimes()
    torch.cuda.reset_peak_memory_stats(device)
    model = times.call('construct', build, source, cfg, device, nodes)
    train = split == 'train'
    if not train:
        from data_utils import load_training_checkpoint

        times.call('checkpoint_load', load_training_checkpoint, model, checkpoint['path'],
                   restore_rng=False, map_location='cpu')
    opt = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                           weight_decay=cfg.detection.gnn_training.weight_decay) if train else None
    model.reset_state()
    prefix_start = perf_counter()
    prefix_events = 0
    for batch in actual_batches(source, cfg, prefix):
        model.candidate_sampler.observe_batch(batch)
        model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
        prefix_events += batch.num_events
    torch.cuda.synchronize()
    times['causal_prefix_replay_wall'] = perf_counter() - prefix_start
    model.train(train)

    def timed_method(obj, method, name):
        method_impl = getattr(obj, method)
        def wrapped(*pos, **kw):
            return times.call(name, method_impl, *pos, **kw)
        setattr(obj, method, wrapped)

    class TimedLoader:
        def __init__(self, loader):
            self.loader = loader

        def __getattr__(self, name):
            return getattr(self.loader, name)

        def __call__(self, *pos, **kw):
            return times.call('neighbor_query_host', self.loader, *pos, **kw)

    model.encoder.neighbor_loader = TimedLoader(model.encoder.neighbor_loader)
    timed_method(model.encoder, '_scan_scale', 'history_scan_and_fetch_host')
    timed_method(model.encoder, '_historical_node_features', 'history_node_features_host')
    timed_method(model.encoder.shared_graph_encoder, 'forward', 'graph_transformer_host')
    timed_method(model.edge_decoder, 'loss', 'type_ce_host')

    prediction_chunks, traces = [], []
    sampled_candidates = []
    prepare = model.candidate_sampler.prepare_batch

    def captured(*a, **k):
        candidates, state = prepare(*a, **k)
        sampled_candidates.append((candidates.edge_index, candidates.mask, candidates.x_src,
                                   candidates.x_dst, candidates.reasons))
        return candidates, state

    model.candidate_sampler.prepare_batch = captured
    underlying_tail = model.node_tail.forward

    def timed_tail(*a, **k):
        return times.call('tail_host', underlying_tail, *a, **k)

    model.node_tail.forward = timed_tail
    read = iter(actual_batches(source, cfg, scoring))
    measured_batches = []
    while True:
        batch = times.call('input_read_parse', next, read, None)
        if batch is None:
            break
        measured_batches.append(batch)
        start, after_forward, after_backward, finish = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        if train:
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = perf_counter()
        start.record()
        if train:
            if optimized:
                from mstc.paired_experiment import stage_rcd_batch

                result = model(stage_rcd_batch(batch, device), full, cpu_batch=batch, return_event_losses=True)
            else:
                result = model(copy(batch).to(device), full, return_event_losses=True)
        else:
            batches = PointSource(source, [])
            batches.batches = lambda *_: iter([copy(batch)])
            records = next(score_batches(model, batches, cfg, split, full, device, nta_scoring=cfg.nta.scoring))
            prediction_chunks.append(records)
        after_forward.record()
        host_forward = perf_counter() - started
        if train:
            # Match the pre-backward finite check and save individual tensors outside the timed step.
            if not torch.isfinite(result['loss']):
                raise ValueError('nonfinite benchmark loss')
            times.call('backward_host', result['loss'].backward)
        after_backward.record()
        if train:
            times.call('adam_host', opt.step)
        finish.record()
        torch.cuda.synchronize()
        times['forward_host_wall'] += host_forward
        times['forward_cuda_stream'] += start.elapsed_time(after_forward)/1000.
        times['backward_cuda_stream'] += after_forward.elapsed_time(after_backward)/1000.
        times['optimizer_cuda_stream'] += after_backward.elapsed_time(finish)/1000.
        times['measured_batch_wall'] += perf_counter() - started
        for key, value in model.last_rcd_diagnostics.items():
            if key.endswith('_seconds'):
                times[key] += value
        states = {'candidates': exact_digest(sampled_candidates.pop())}
        if train:
            states.update(loss=exact_digest({k: result[k] for k in (
                'loss_type', 'loss_rcd', 'loss_node_tail', 'loss', 'score_nta')}),
                gradients=exact_digest({k: p.grad for k, p in model.named_parameters()}),
                weights=exact_digest(model.state_dict()),
                adam=exact_digest(opt.state_dict()),
                node_state=exact_digest([model.node_tail.counts, model.node_tail.tops]))
        else:
            states['records'] = exact_digest(records)
        traces.append(states)

    measured_timing = dict(times)
    kernel = None
    if args.profile_kernels and choice == 'middle':
        # Separate one-batch replay from the wall comparison. Profile initialization
        # and event accounting do not enter the measured batch spans.
        model.reset_state()
        for batch in actual_batches(source, cfg, prefix):
            model.candidate_sampler.observe_batch(batch)
            model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
        batch = copy(measured_batches[0])
        try:
            from torch import profiler

            with profiler.profile(activities=[profiler.ProfilerActivity.CPU,
                                              profiler.ProfilerActivity.CUDA]) as report:
                result = model(batch.to(device), full, inference=not train)
                if train:
                    opt.zero_grad(set_to_none=True)
                    result['loss'].backward()
                    opt.step()
                torch.cuda.synchronize()
            gpu_events = [e for e in report.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            kernel = dict(cuda_activity_count=len(gpu_events),
                          cuda_kernel_sum_seconds=sum(e.time_range.elapsed_us() for e in gpu_events
                                                      if not e.name.startswith(('Memcpy', 'Memset')))/1e6)
        except (RuntimeError, AssertionError) as error:
            kernel = dict(error=str(error))

    header, lo, hi = scoring[0]
    row = dict(stage=split, point=choice, source_window=header['index'], start=lo, end=hi,
               replayed_events=prefix_events, events=hi-lo, measured_batches=len(measured_batches),
               timings=measured_timing, traces=traces, kernels_sample=kernel,
               cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(json.dumps({k:v for k,v in row.items() if k != 'traces'}), flush=True)
    return row, prediction_chunks


def postprocess(args, cfg, roc, test, optimized):
    from mstc.calibration import HierarchicalRelationCalibrator
    from mstc.nta_experiment import VAL_DTYPE, calibrated_score, record_view, summarize_nodes
    from mstc.paired_evaluation import TopNodes

    vals = [record for chunk in roc for record in chunk]
    raw = np.fromiter((tuple(r[key] for key in np.dtype(VAL_DTYPE).names) for r in vals),
                      dtype=VAL_DTYPE, count=len(vals))
    results = {}
    for mode, field in [('S0', 'loss_type'), ('S1', 'score_nta')]:
        timer = CumulativeTimes()
        options = {k: cfg.calibration[k] for k in ('method', 'epsilon', 'min_triplet_samples', 'min_type_pair_samples')}
        if optimized:
            from mstc.nta_calibration import fit_normal_columns, query_batch, validation_columns

            cal = timer.call('normal_fit', fit_normal_columns, raw, field, **options)
            loo, _ = timer.call('normal_loo', validation_columns, cal, raw, field)
        else:
            cal = timer.call('normal_fit', HierarchicalRelationCalibrator(**options).fit,
                             (record_view(row, field) for row in raw))
            loo = timer.call('normal_loo', lambda: np.array([
                calibrated_score(cal, row, field, validation_index=i)[0] for i, row in enumerate(raw)
            ]))
        agg = TopNodes()
        for row, value in zip(raw, loo):
            timer.call('normal_top5', agg.add, int(row['srcnode']), int(row['dstnode']), float(value))
        threshold = timer.call('threshold', lambda: float(np.quantile(list(agg.scores().values()), .999)))
        scores, counts = TopNodes(), defaultdict(int)
        gzip_path = args.output.with_suffix('.' + mode + '.csv.gz')
        digest = hashlib.sha256()
        started = perf_counter()
        with gzip.open(gzip_path, 'xt', compresslevel=3 if optimized else 9, newline='', encoding='utf-8') as handle:
            fields = None
            writer = None
            for chunk in test:
                if optimized:
                    cooked = timer.call('test_calibration', query_batch, cal, chunk, field, record_view)
                else:
                    cooked = timer.call('test_calibration', lambda: [calibrated_score(cal, row, field) for row in chunk])
                for r, (score, p, level) in zip(chunk, cooked):
                    src, dst = r['srcnode'], r['dstnode']
                    timer.call('test_top5', scores.add, src, dst, score)
                    counts[src] += 1
                    counts[dst] += 1
                    output = dict(r, score_raw=r[field], score_calibrated=score, score_mode=mode,
                                  empirical_p=p, calibration_level=level)
                    if fields is None:
                        fields = tuple(output)
                        if optimized:
                            writer = csv.writer(handle)
                            writer.writerow(fields)
                        else:
                            writer = csv.DictWriter(handle, fieldnames=fields)
                            writer.writeheader()
                    positional = [output[k] for k in fields] if optimized else output
                    timer.call('test_gzip_write', writer.writerow, positional)
        timer['test_postprocess_wrapper_wall'] = perf_counter()-started
        started = perf_counter()
        with gzip.open(gzip_path, 'rb') as handle:
            for block in iter(lambda: handle.read(256*1024), b''):
                digest.update(block)
        timer['audit_inflate_hash'] = perf_counter()-started
        started = perf_counter()
        audited = TopNodes()
        with gzip.open(gzip_path, 'rt', newline='', encoding='utf-8') as handle:
            reader = csv.reader(handle)
            cols = next(reader)
            ix, si, di, ci = [cols.index(k) for k in ('event_index','srcnode','dstnode','score_calibrated')]
            expected = [r['event_index'] for chunk in test for r in chunk]
            actual = []
            for row in reader:
                actual.append(int(row[ix]))
                audited.add(int(row[si]), int(row[di]), float(row[ci]))
        assert actual == expected and audited.scores() == scores.scores()
        timer['audit_positions_and_top5'] = perf_counter()-started
        # A deterministic synthetic truth vector tests metric equality only.
        # No THEIA TEST labels or detection effects enter this comparison.
        nodes = scores.scores()
        rows = [dict(node_id=n, y_true=int(n % 29 == 0), y_hat=int(v > threshold), score=v)
                for n, v in sorted(nodes.items())]
        metrics = timer.call('synthetic_metrics', summarize_nodes, rows, counts)
        results[mode] = dict(threshold=threshold, loo=exact_digest(loo.tolist()), decompressed_csv=digest.hexdigest(),
                             node_scores=exact_digest(nodes), metrics=exact_digest(metrics), timings=dict(timer))
    return results


def main():
    args = arguments()
    args.repo = args.repo.resolve()
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    from mstc.nta_experiment import configurations, formal_model_b
    from mstc.paired_data import PairedWindowSource
    from mstc.paired_experiment import write_json

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    torch.cuda.init()
    optimized = 'native' == os.environ.get('MSTC_RCD_SAMPLER_BACKEND')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gc_totals = defaultdict(float)
    gc_starts = {}
    def gc_sample(action, info):
        key = info['generation']
        if action == 'start':
            gc_starts[key] = perf_counter()
        elif key in gc_starts:
            gc_totals[key] += perf_counter()-gc_starts.pop(key)
    gc.callbacks.append(gc_sample)
    wall = perf_counter()
    source = PairedWindowSource(args.dataset)
    base, cfg = configurations(args.dataset, args.output.parent, 6)
    formal_model_b(source, base)
    # Sampled input catalogue only. No full evaluation or TEST labels.
    source.open_test(dict(stage='FROZEN_EVALUATION', source_identity=source.identity(),
                          profiles={'bounded_profile': True}))
    startup = perf_counter()-wall
    # Use the same NTA checkpoint on both worktrees for inference.
    receipt = Path('/tmp/nta-stage4-verification') / ('e3_gpu_normal' if args.dataset.endswith('3') else 'e5_gpu_normal')
    checkpoint = json.loads((receipt / 'M1/training_manifest.json').read_text())['selection']['primary']
    points, evaluated = [], defaultdict(list)
    for split in ('train', 'val', 'test'):
        for choice in ((args.point,) if args.point else ('early', 'middle', 'tail')):
            row, records = profile_point(args, source, cfg, device, split, choice, checkpoint, optimized)
            points.append(row)
            evaluated[split].extend(records)
            gc.collect()
            torch.cuda.empty_cache()
            write_json(args.output, dict(stage='running', startup_seconds=startup, points=points))
    downstream = postprocess(args, cfg, evaluated['val'], evaluated['test'], optimized)
    write_json(args.output, dict(stage='complete', dataset=args.dataset, backend='native' if optimized else 'python',
                                 physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), startup_seconds=startup,
                                 wrapper_seconds=perf_counter()-wall, points=points, downstream=downstream,
                                 gc_seconds_by_generation=dict(gc_totals)))


if __name__ == '__main__':
    main()
