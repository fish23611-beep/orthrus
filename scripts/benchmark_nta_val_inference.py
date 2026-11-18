"""Pair frozen NTA runtimes using normal windows and one causal score stream."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
import csv
from functools import wraps
import gzip
import hashlib
import io
import json
import os
import re
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, process_time, time_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch_geometric

from benchmark_nta_stages import exact_digest
from mstc import nta_experiment as nta, paired_experiment as paired, rcd_sampler
from mstc.native_sampler import backend
from mstc.paired_data import MappedHistory, PairedWindowSource, sha256


# (window, first row, maximum original microbatches); selected before any trial.
POINTS = {
    'THEIA_E3': ((2, 0, 1), (5, 0, 2), (16, 17920, 2), (29, 0, 2), (32, 8704, 2)),
    'THEIA_E5': ((0, 2048, 2), (2, 0, 2), (45, 23040, 2), (76, 0, 2), (90, 37888, 2)),
}
SMOKE = Path('/tmp/nta-v2-evidence-20261118')
CHECKPOINTS = {
    'THEIA_E3': '4fdd274301fce892411098318c1f61717a81168a65e5b6a7b137867c3251384a',
    'THEIA_E5': 'ff36d00f3624919a92d00b8f9a7f1ed2cb491aff79452c3946fe0eac25149668',
}
BINARIES = {
    '1b493f8833f69db2de1da2a2c544c48020c48bbc': '952d53cfaddabfa192438955d56bb5f7fcb3b5d140333641885b371cd0b94679',
    '3eee149c64c5c08b1732d8d9e2a10f91dcac94bd': '95a1826d3b67d0035ed4f480aefb163f2b6a4340f6ab462d1c33f767c68eae83',
}
MIB = 2**20


def gpu_inventory():
    def query(fields, kind):
        return subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}',
                                        '--format=csv,noheader,nounits'], text=True).strip()

    gpus = query('index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu', 'gpu')
    active = query('gpu_uuid,pid,used_gpu_memory,process_name', 'compute-apps')
    uuid0 = next(line.split(',')[1].strip() for line in gpus.splitlines() if line.startswith('0,'))
    blocked = []
    for row in csv.reader(active.splitlines()):
        if row[0].strip() != uuid0:
            continue
        pid = row[1].strip()
        try:
            args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError):
            continue
        if b'train' in args and b'THEIA_E3' in args and any(
                a.endswith(b'run_mstc_rcd_nta.py') for a in args):
            blocked.append(int(pid))
    return dict(gpus=gpus, processes=active, formal_e3_pids=blocked)


class Timings:
    def __init__(self):
        self.wall = defaultdict(float)
        self.cpu = defaultdict(float)

    @contextmanager
    def measure(self, name):
        w, c = perf_counter(), process_time()
        yield
        self.wall[name] += perf_counter() - w
        self.cpu[name] += process_time() - c

    def wrap(self, stack, owner, attr, name):
        implementation = getattr(owner, attr)

        @wraps(implementation)
        def wrapped(*args, **kwargs):
            with self.measure(name):
                return implementation(*args, **kwargs)

        stack.enter_context(patch.object(owner, attr, wrapped))


def choose(source):
    by_id = {h['index']: h for h in source.active if h['split'] == 'val'}
    picks = []
    for window, start, batches in POINTS[source.dataset]:
        header = by_id[window]
        stop = min(start + batches * 512, header['selected_events'])
        picks.append(dict(window=window, start=start, stop=stop, events=stop-start,
                          event_first=header['global_offset']+start, file=header['path']))
    return picks


class SelectedVal:
    """Replay skipped VAL rows in order without running their unused forward pass."""
    def __init__(self, source, points, model, timing):
        self.source, self.model, self.timing = source, model, timing
        self.replay_commit = model.encoder.commit_history
        self.active = [dict(split='val', selected_events=p['events']) for p in points]
        self.selected = {p['event_first'] + offset: p['window']
                         for p in points for offset in range(0, p['events'], 512)}
        self.before = {}
        self.prefix_events = 0

    def batches(self, split, cfg):
        assert split == 'val'
        source = iter(self.source.batches('val', cfg))
        seen = 0
        for _ in range(len(self.selected)):
            while True:
                started = perf_counter()
                batch = next(source)
                prepared = perf_counter() - started
                first = int(batch.global_event_index[0])
                if first in self.selected:
                    self.before[first] = (self.selected[first], seen, prepared)
                    break
                with self.timing.measure('val_skipped_history'):
                    self.model.candidate_sampler.observe_batch(batch)
                    self.replay_commit(batch.edge_index, batch.t, batch.global_event_index)
                self.timing.wall['val_skipped_input'] += prepared
                seen += batch.num_events
                self.prefix_events += batch.num_events
            yield batch
            seen += batch.num_events


def observe_forward(stack, model, native, timing, details):
    hashes = {key: [] for key in ('history_query', 'history_scan', 'candidates', 'relation_evidence')}
    counts = Counter(native_queries=0, python_rank_calls=0)
    state = model.encoder.neighbor_loader.history_store

    rank_code = rcd_sampler._PYTHON_RANK.__code__

    def calls(frame, event, _):
        if event == 'call' and frame.f_code is rank_code:
            counts['python_rank_calls'] += 1

    def hook(owner, name, audit_key, transform=lambda x: x, track_python=False):
        impl = getattr(owner, name)

        @wraps(impl)
        def wrapped(*a, **kw):
            prior = sys.getprofile()
            if track_python:
                sys.setprofile(calls)
            try:
                with timing.measure(audit_key):
                    result = impl(*a, **kw)
            finally:
                if track_python:
                    sys.setprofile(prior)
            hashes[audit_key].append(exact_digest(transform(result)))
            return result

        stack.enter_context(patch.object(owner, name, wrapped))

    hook(state, 'query', 'history_query')
    hook(model.encoder, '_scan_scale', 'history_scan')
    timing.wrap(stack, model.encoder, 'commit_history', 'history_insert')
    timing.wrap(stack, model, 'forward', 'model_forward')
    timing.wrap(stack, model.edge_decoder, 'loss', 'type_ce')
    timing.wrap(stack, paired, 'stage_rcd_batch', 'h2d')
    import mstc.node_tail as tail
    hook(tail, 'aligned_event_score', 'relation_evidence', lambda out: out[1])

    def candidate_fields(result):
        sample, _ = result
        return sample.edge_index, sample.mask, sample.x_src, sample.x_dst, sample.reasons

    hook(model.candidate_sampler, 'prepare_batch', 'candidates', candidate_fields, track_python=True)
    upstream = native.catalogue_select

    def native_select(*a, **kw):
        counts['native_queries'] += 1
        with timing.measure('native_select'):
            return upstream(*a, **kw)

    stack.enter_context(patch.object(native, 'catalogue_select', native_select))
    details.update(hashes=hashes, counts=counts)


def cuda_kernels(path):
    count = 0
    duration_us = 0.
    in_kernel = False
    with path.open() as trace:
        for line in trace:
            if '"cat": "kernel"' in line:
                in_kernel = True
            if in_kernel and (match := re.search(r'"dur":\s*([0-9.]+)', line)):
                count += 1
                duration_us += float(match[1])
                in_kernel = False
    return dict(count=count, seconds=duration_us/1e6)


def production_export(records, calibration_root, profile, cfg, output, timing, detailed):
    # The raw normal stream was already scored with its true history. Exercise the
    # production exporter, replacing only its input transport and model setup.
    output.mkdir()
    proxy = SimpleNamespace(headers=[dict(split='test', events=len(records))])
    scope = SimpleNamespace(load_profile_model=lambda *_: None,
                            replay=lambda *_: {'already_scored_normal_stream': True},
                            stream_events=lambda *_: iter(records))
    original_query = nta.query_batch
    original_writer = csv.writer

    def query(calibrator, chunk, field, view):
        with timing.measure('export_calibration'):
            return original_query(calibrator, chunk, field, view)

    def writer(*args, **kwargs):
        original = original_writer(*args, **kwargs)

        def writerow(row):
            with timing.measure('export_event_csv'):
                return original.writerow(row)

        return SimpleNamespace(writerow=writerow)

    with ExitStack() as stack:
        for name, value in vars(scope).items():
            stack.enter_context(patch.object(nta, name, value))
        stack.enter_context(patch.object(nta, 'query_batch', query))
        if detailed:
            stack.enter_context(patch.object(nta, 'csv', SimpleNamespace(writer=writer)))
            timing.wrap(stack, nta.TopNodes, 'add', 'export_top5_add')
            timing.wrap(stack, nta.TopNodes, 'scores', 'export_top5_reduce')
        with timing.measure('production_export'):
            scores, counts, _ = nta.score_test_profile(
                proxy, cfg, torch.device('cpu'), None, cfg.nta.scoring, calibration_root,
                profile, output, {'S0': 'S0', 'S1': 'S1'}, lambda **_: None)
    result = {}
    for mode in nta.FIELDS:
        threshold = profile['modes'][mode]['threshold']
        with timing.measure('export_threshold_apply'):
            rows = [(node, score, int(score > threshold), counts[node])
                    for node, score in sorted(scores[mode].items())]
        with timing.measure('export_node_csv'):
            with gzip.open(output/mode/'nodes.csv.gz', 'wt', newline='', encoding='utf-8') as handle:
                out = csv.writer(handle)
                out.writerow(('node_id', 'score', 'y_hat', 'endpoint_contributions'))
                out.writerows(rows)
        with gzip.open(output/mode/'event_predictions.csv.gz', 'rb') as handle:
            payload = handle.read()
        ids = nta.ContributionIds()
        text = io.StringIO(payload.decode(), newline='')
        for row in csv.DictReader(text):
            ids.add(row, float(row['score_calibrated']))
        result[mode] = dict(csv=hashlib.sha256(payload).hexdigest(),
                            schema=payload.splitlines()[0].decode(),
                            top5_event_ids=exact_digest({n: sorted(heap) for n, heap in ids.heaps.items()}),
                            node_rows=exact_digest(rows), threshold=threshold, nodes=len(rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=POINTS)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeat', required=True)
    parser.add_argument('--train-windows', type=int, help='limit replay to this many trailing TRAIN windows')
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--kernel-window', type=int, help='Kineto on first selected batch of this window')
    args = parser.parse_args()
    if args.train_windows is not None and args.train_windows < 1:
        parser.error('train window budget must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = gpu_inventory()
    if args.device == 'cuda':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            parser.error('physical GPU 0 must be selected')
        if gpu['formal_e3_pids']:
            paired.write_json(args.output/'result.json', dict(dataset=args.dataset, device=args.device,
                              status='BLOCKED_BY_FORMAL_TRAIN', exit_code=75, gpu=gpu))
            return 75
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = torch.device(args.device)
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = paired.git_commit()
    native = backend()
    fingerprint = sha256(native.__file__)
    if fingerprint != BINARIES[runtime]:
        raise ValueError('benchmark requires the frozen runtime binary')
    timing, details = Timings(), {}
    with timing.measure('source_preflight'):
        source = PairedWindowSource(args.dataset)
        _, cfg = nta.configurations(args.dataset, args.output, 6)
        nodes = source.nodes()
        points = choose(source)
        selected = set(p['window'] for p in points)
        if args.kernel_window is not None and (not args.diagnostics or args.kernel_window not in selected):
            parser.error('kernel window requires diagnostics and one selected window')
        frozen_root = SMOKE/f'gpu-smoke-{args.dataset}-v2'/'frozen'/'M1'
        profile = nta.read_json(frozen_root/'profile.json')
        ref = profile['checkpoint']
        assert ref['sha256'] == CHECKPOINTS[args.dataset]
        v1 = SMOKE/f'gpu-smoke-{args.dataset}-v1'/'M1'/'epoch_001'/'checkpoint.pt'
        assert sha256(v1) == ref['sha256']
        reference = np.load(frozen_root/'normal_val_raw.npy', mmap_mode='r')
        if int(reference['event_index'][-1]) >= points[0]['event_first']:
            raise ValueError('inference calibration overlaps measurement points')
        train = [h for h in source.active if h['split']=='train']
        bounded = copy(source)
        bounded.active = train if args.train_windows is None else train[-args.train_windows:]
        plan = dict(points=points, checkpoint=ref, source=exact_digest(source.identity()),
                    train_window_first=bounded.active[0]['index'], train_window_last=bounded.active[-1]['index'],
                    train_events=sum(h['selected_events'] for h in bounded.active),
                    val_total_events=sum(h['selected_events'] for h in source.active if h['split']=='val'),
                    calibration_reference_events=len(reference), batch_size=512)
        paired.write_json(args.output/'plan.json', plan)
    print(json.dumps({'stage': 'PLAN', **plan}), flush=True)
    if device.type == 'cuda':
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    with timing.measure('checkpoint_load'):
        model = nta.load_profile_model(source, cfg, device, nodes, ref)
    with ExitStack() as stack:
        timing.wrap(stack, model, 'reset_state', 'history_reset')
        with timing.measure('train_replay'):
            replay = paired.replay(model, bounded, cfg)
    print(json.dumps({'stage': 'REPLAY', **replay}), flush=True)
    raw = args.output/'val_raw.npy'
    selected_source = SelectedVal(source, points, model, timing)
    model_rows, batch_rows = [], []
    kernel_done = False
    original_score = paired.score_nta_records
    groups_before = native.hash_vector_groups()

    def score(model, batch, history, device, scoring, *, strict=False):
        nonlocal kernel_done
        first = int(batch.global_event_index[0])
        window, prefix, prepared = selected_source.before[first]
        kernel = window == args.kernel_window and not kernel_done
        trace = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]
                                        if device.type == 'cuda' else [torch.profiler.ProfilerActivity.CPU])
                 if kernel else nullcontext())
        events = None
        if args.diagnostics and device.type == 'cuda':
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        phase_start = time_ns() if args.diagnostics else None
        hash_start = native.hash_vector_groups() if args.diagnostics else 0
        stage_started = perf_counter()
        with trace as prof, timing.measure('event_scoring'):
            if events:
                events[0].record()
            records = original_score(model, batch, history, device, scoring, strict=strict)
            if events:
                events[1].record()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        score_wall = perf_counter()-stage_started
        phase_end = time_ns() if args.diagnostics else None
        accessed_hash_groups = native.hash_vector_groups() - hash_start if args.diagnostics else None
        stream_seconds = events[0].elapsed_time(events[1])/1000 if events else None
        if kernel:
            path = args.output/'kineto.json'
            prof.export_chrome_trace(str(path))
            if device.type == 'cuda':
                details['cuda_kernels'] = dict(window=window, **cuda_kernels(path))
            kernel_done = True
        n = len(records)
        transfer = getattr(model, 'last_rcd_diagnostics', {})
        batch_rows.append(dict(window=window, event_first=first, events=n,
                               causal_history_events=replay['events']+prefix, cpu_prepare=prepared,
                               score_wall=score_wall, kineto=kernel, cuda_stream_seconds=stream_seconds,
                               score_started_unix_ns=phase_start, score_ended_unix_ns=phase_end,
                               vector_hash_groups=accessed_hash_groups,
                               candidates=transfer.get('effective_negative_count'),
                               **{k:v for k,v in transfer.items() if k.endswith('_seconds')}))
        model_rows.extend(records)
        return records

    with ExitStack() as stack:
        stack.enter_context(patch.object(paired, 'score_nta_records', score))
        if args.diagnostics:
            observe_forward(stack, model, native, timing, details)
        with timing.measure('val_capture'):
            metrics = nta.capture_normal_scores(selected_source, cfg, model, MappedHistory(source, cfg),
                                                device, cfg.nta.scoring, raw, lambda **_: None, strict=True)
    groups = native.hash_vector_groups() - groups_before
    with ExitStack() as stack:
        def threshold(values, q, *a, **kw):
            if q == .999:
                with timing.measure('freeze_threshold'):
                    return np.quantile(values, q, *a, **kw)
            return np.quantile(values, q, *a, **kw)

        # Preserve the other NumPy helpers without modifying NumPy itself.
        class NumpyView:
            quantile = staticmethod(threshold)

            def __getattr__(self, key):
                return getattr(np, key)

        stack.enter_context(patch.object(nta, 'np', NumpyView()))
        with timing.measure('freeze_reused_raw'):
            frozen = nta.freeze_profile(selected_source, cfg, device, nodes, ref, cfg.nta.scoring,
                                        args.output/'frozen', ('S0','S1'), lambda **_: None, selected_val=raw)
    exported = production_export(model_rows, frozen_root, profile, cfg, args.output/'inference',
                                 timing, args.diagnostics)
    full_wall = perf_counter()-started
    wall = timing.wall
    wall['val_pure'] = wall['val_capture'] - wall['val_skipped_history'] - wall['val_skipped_input']
    wall['val_with_replay'] = wall['train_replay'] + wall['val_capture']
    wall['freeze_cold'] = (wall['source_preflight'] + wall['checkpoint_load'] +
                           wall['val_with_replay'] + wall['freeze_reused_raw'])
    wall['inference_warm_exported'] = sum(wall[name] for name in (
        'event_scoring', 'production_export', 'export_threshold_apply', 'export_node_csv'))
    wall['normal_proxy_cold'] = sum(wall[name] for name in (
        'source_preflight', 'checkpoint_load', 'val_with_replay', 'production_export',
        'export_threshold_apply', 'export_node_csv'))
    result = dict(status='PASS', exit_code=0, dataset=args.dataset, device=args.device, repeat=args.repeat,
                  runtime=runtime, native_file=native.__file__, native_sha256=fingerprint,
                  native_backend='native', native_threads=native.sampler_threads(),
                  hash_backend=native.hash_backend(), avx2_groups=groups, seed=0, dtype='float32',
                  profiling=args.diagnostics, elapsed=full_wall, timings=dict(timing.wall),
                  cpu_seconds=dict(timing.cpu), gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                  pyg=torch_geometric.__version__, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/MIB if device.type=='cuda' else None,
                  cuda_reserved_mib=torch.cuda.max_memory_reserved(device)/MIB if device.type=='cuda' else None,
                  test_read=source.test_opened, plan=plan, history_replay=replay,
                  val_skipped_events=selected_source.prefix_events, batches=batch_rows, val_metrics=metrics,
                  frozen=dict(raw=frozen['raw_val_sha256'], modes=frozen['modes'], performance=frozen['performance']),
                  records_sha256=exact_digest(model_rows), exported=exported, diagnostics=details)
    paired.write_json(args.output/'result.json', result)
    print(json.dumps({'stage':'COMPLETE', 'events':len(model_rows), 'timings':dict(timing.wall)}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
