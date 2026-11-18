"""Bounded TRAIN benchmark with exact causal replay. Never opens TEST."""
import argparse
import gc
import json
import os
import resource
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import copy
from functools import wraps
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_nta_stages import exact_digest
from mstc.native_sampler import backend
from mstc.paired_data import MappedHistory, PairedWindowSource, sha256
from mstc.paired_experiment import build, config_for, git_commit, parameter_digests


POINTS = {
    'THEIA_E3': (1, 18, 19, 300, 699, 800, 1199, 1600, 2000),
    'THEIA_E5': (1, 63, 64, 198, 247, 319, 350, 449, 549, 649, 1600),
}
PEAK_MIB = 1024 ** 2


class Steps:
    def __init__(self):
        self.row = None

    @contextmanager
    def timer(self, name):
        if self.row is None:
            yield
            return
        start = perf_counter()
        with torch.profiler.record_function(name):
            yield
        times = self.row['host_seconds']
        times[name] = times.get(name, 0.) + perf_counter() - start

    def wrap(self, instance, method, name, capture=None):
        original = getattr(instance, method)

        @wraps(original)
        def wrapped(*args, **kwargs):
            with self.timer(name):
                result = original(*args, **kwargs)
            if self.row is not None and capture is not None:
                capture(result)
            return result

        setattr(instance, method, wrapped)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def windows(source, cfg, split):
    size = cfg.detection.gnn_training.encoder.batch_size
    for header in source.active:
        if header['split'] == split:
            yield header, range(0, header['selected_events'], size)


def batch_at(source, cfg, header, start):
    size = cfg.detection.gnn_training.encoder.batch_size
    return source.rows(header, slice(start, min(start + size, header['selected_events'])), cfg)


def stats(rows):
    phases = defaultdict(list)
    for row in rows:
        for key, seconds in row.get('host_seconds', {}).items():
            phases[key].append(seconds)
    return {phase: dict(zip(('p50', 'p90', 'p95', 'p99', 'max', 'total', 'count'),
                            [*np.percentile(values, [50, 90, 95, 99, 100]).tolist(),
                             sum(values), len(values)]))
            for phase, values in phases.items()}


def audit_tail(model, out, batch):
    parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    losses = ('loss_type', 'loss_rcd', 'loss_node_tail')
    grads = {}
    for name in losses:
        raw = torch.autograd.grad(out[name], parameters, retain_graph=True, allow_unused=True)
        grads[name] = [v.detach().double().flatten() if v is not None else None for v in raw]
    norms = {name: sum(float((part * part).sum()) for part in g if part is not None) ** .5
             for name, g in grads.items()}
    cosines = {}
    for index, a in enumerate(losses):
        for b in losses[index + 1:]:
            denominator = norms[a] * norms[b]
            dot = sum(float((x * y).sum()) for x, y in zip(grads[a], grads[b])
                      if x is not None and y is not None)
            cosines[f'{a}/{b}'] = dot / denominator if denominator else None
    stats = out['node_tail_stats']
    score = out['score_nta']
    slope = torch.autograd.grad(out['loss_node_tail'], score, retain_graph=True)[0].detach().abs()
    prior = stats['prior'][torch.searchsorted(stats['nodes'], batch.edge_index)].amax(dim=0)
    activity = {}
    for lo, hi in ((0, 0), (1, 4), (5, 19), (20, None)):
        mask = (prior >= lo) if hi is None else ((prior >= lo) & (prior <= hi))
        values = slope[mask]
        activity[str(lo)] = dict(events=int(mask.sum()), active=int(values.count_nonzero()),
                                 slope_sum=float(values.sum()))
    return dict(norms=norms, cosine=cosines, activity=activity,
                node_prior_max=int(prior.max()), score_std=float(score.detach().std()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=POINTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--arm', choices=('NTA', 'B', 'formal-B'), default='NTA')
    parser.add_argument('--points', type=int, nargs='+')
    parser.add_argument('--width', type=int, default=2, choices=range(1, 9))
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--exact', action='store_true')
    parser.add_argument('--kernel-point', type=int)
    parser.add_argument('--tail-audit', action='store_true')
    args = parser.parse_args()
    points = args.points or POINTS[args.dataset]
    if min(points) < 1 or max(points) > 3500 or len(points) > 24:
        parser.error('use up to 24 points in the first 3500 original batches')
    targets = {step for point in points for step in range(point, point + args.width)}
    if args.kernel_point is not None and args.kernel_point not in targets:
        parser.error('--kernel-point must be inside a measured interval')
    if (args.exact or args.tail_audit) and args.arm != 'NTA':
        parser.error('equivalence and tail diagnostics require the NTA arm')
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native = backend()
    if native is None:
        raise RuntimeError('benchmark requires the native sampler')

    def emit(row):
        with (args.output / 'trace.jsonl').open('a') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
        if row['kind'] != 'window':
            print(json.dumps(row, allow_nan=False), flush=True)

    preflight = perf_counter()
    source = PairedWindowSource(args.dataset)
    if args.arm == 'formal-B':
        import config as runtime_config
        from mstc.paired_experiment import ROOT

        # Only resolve the installed directory; no label files are opened.
        runtime_config.ROOT_GROUND_TRUTH_DIR = str(Path(__file__).resolve().parents[1] / 'Ground_Truth/darpa')
        name = 'E3_formal_v2' if args.dataset == 'THEIA_E3' else 'E5_formal_seed0_v1'
        run = Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116') / name / args.dataset / 'seed_0'
        contract = json.loads((run / 'experiment_contract.json').read_text())
        if any(sha256(ROOT / path) != digest for path, digest in contract['code_sha256'].items()):
            raise ValueError('formal Model B source differs from frozen contract')
        if source.identity() != contract['source_identity']:
            raise ValueError('formal Model B normal source differs from frozen contract')
        ref = json.loads((run / 'B/training_manifest.json').read_text())['selection']['primary']
        if sha256(ref['path']) != ref['sha256']:
            raise ValueError('formal Model B checkpoint differs from frozen manifest')
        reference = dict(checkpoint=ref, initial_shared_parameters=contract['initial_shared_parameters'])
        cfg = config_for(args.dataset, args.output, 'B', 6)
    else:
        from mstc.nta_experiment import configurations, formal_model_b
        from mstc.paired_experiment import stage_rcd_batch

        base, nta = configurations(args.dataset, args.output, 6)
        reference = formal_model_b(source, base)
        cfg = nta if args.arm == 'NTA' else base
    model = build(source, cfg, device, source.nodes())
    if parameter_digests(model, shared_only=True) != reference['initial_shared_parameters']:
        raise ValueError('shared initialization differs from the frozen contract')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                                 weight_decay=cfg.detection.gnn_training.weight_decay)
    full = MappedHistory(source, cfg)
    if args.arm == 'B':
        full.compact_history_projection = True  # Same runtime as NTA for the objective ablation.
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    sampler = model.candidate_sampler
    native_calls = [0, 0.]
    native_select = native.catalogue_select
    vector_groups = getattr(native, 'hash_vector_groups', lambda: 0)

    def counted_select(*pos, **kw):
        native_calls[0] += 1
        start = perf_counter() if args.profile else 0.
        result = native_select(*pos, **kw)
        if args.profile:
            native_calls[1] += perf_counter() - start
        return result

    native.catalogue_select = counted_select
    profiler = Steps()
    captured = defaultdict(list)
    if args.profile or args.exact:
        def capture(key):
            def append(value):
                if args.exact:
                    captured[key].append(exact_digest(value))
            return append

        profiler.wrap(source, '_open', 'deserialize')
        profiler.wrap(source, 'adapt', 'feature_gather_and_parse')
        profiler.wrap(sampler, 'prepare_batch', 'catalogue_snapshot_and_sample',
                      lambda pair: capture('candidate')(vars(pair[0]) | {'diagnostics': {
                          key: val for key, val in pair[0].diagnostics.items() if not key.endswith('_seconds')}}))
        profiler.wrap(sampler, 'commit_prepared', 'catalogue_commit')
        profiler.wrap(model.encoder.neighbor_loader, 'insert', 'history_insert')
        profiler.wrap(model.encoder.neighbor_loader.history_store, 'query', 'history_snapshot', capture('history_query'))
        profiler.wrap(model.encoder, '_scan_scale', 'history_scan', capture('history_records'))
        profiler.wrap(full, 'get_event_values', 'historical_feature_gather', capture('historical_features'))
        profiler.wrap(model.encoder.shared_graph_encoder, 'forward', 'graph_transformer')
        profiler.wrap(model.edge_decoder, 'loss', 'type_ce', capture('type_ce'))
        profiler.wrap(model.rcd_head, 'forward', 'rcd_head', capture('rcd_logits'))
        if getattr(model, 'node_tail', None) is not None:
            profiler.wrap(model.node_tail, 'forward', 'tail', lambda result: capture('tail')(result[0]))
    emit(dict(kind='identity', dataset=args.dataset, arm=args.arm, commit=git_commit(),
              device=str(device), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
              initial=exact_digest(model.state_dict()), hash_backend=getattr(native, 'hash_backend', lambda: 'scalar')(),
              native_file=native.__file__, native_sha256=sha256(native.__file__),
              native_threads=native.sampler_threads(), model_b=reference,
              dense_history=getattr(full, 'dense_receipt', None),
              runtime_env={k: v for k, v in os.environ.items() if k.startswith('MSTC_')},
              preflight_seconds=perf_counter() - preflight, points=points, width=args.width))
    model.train()
    gc_started = []
    gc_durations = []

    def gc_pause(phase, _):
        if phase == 'start':
            gc_started.append(perf_counter())
        elif gc_started:
            gc_durations.append(perf_counter() - gc_started.pop())

    if args.profile:
        gc.callbacks.append(gc_pause)
    rows = []
    batch_stream = (source.training_batches(cfg, device=device)
                    if args.arm == 'NTA' and hasattr(source, 'training_batches') else source.batches('train', cfg))
    step = history = trained = 0
    for header, offsets in windows(source, cfg, 'train'):
        window_rows = []
        window_started = perf_counter()
        for _ in offsets:
            step += 1
            if step > max(targets):
                break
            if step not in targets:
                batch = next(batch_stream)
                sampler.observe_batch(batch)
                model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
                history += batch.num_events
                continue
            synchronize(device)
            counter = native_calls.copy()
            gc_mark = len(gc_durations)
            cpu = resource.getrusage(resource.RUSAGE_SELF)
            hash_groups = vector_groups()
            row = dict(kind='batch', dataset=args.dataset, arm=args.arm, epoch=1, window_id=header['index'],
                       batch_id=step, cumulative_history_size=history, host_seconds={})
            profiler.row = row if args.profile or args.exact else None
            captured.clear()
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            kernel = step == args.kernel_point
            trace = torch.profiler.profile(activities=activities) if kernel else nullcontext()
            markers = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if args.profile and device.type == 'cuda' else None
            if markers:
                markers[0].record()
            started = perf_counter()
            with trace as kernel_trace:
                with profiler.timer('batch_generation'):
                    batch = next(batch_stream)
                with profiler.timer('h2d'):
                    staged = copy(batch).to(device) if args.arm == 'formal-B' else stage_rcd_batch(batch, device)
                if markers:
                    markers[1].record()
                optimizer.zero_grad(set_to_none=True)
                with profiler.timer('forward'):
                    if args.arm == 'formal-B':
                        out = model(staged, full)
                    else:
                        out = model(staged, full, cpu_batch=batch, return_event_losses=args.tail_audit)
                if args.tail_audit:
                    row['tail_audit'] = audit_tail(model, out, staged)
                if markers:
                    markers[2].record()
                with profiler.timer('loss_read_wait'):
                    loss = out['loss']
                    if args.arm == 'formal-B':
                        finite = bool(torch.isfinite(loss))
                    else:
                        value = (torch.stack((loss.detach(), out['loss_node_tail'].detach())).tolist()[0]
                                 if args.arm == 'NTA' else float(loss.detach()))
                        finite = np.isfinite(value)
                    if not finite:
                        raise ValueError('nonfinite training loss')
                with profiler.timer('backward'):
                    loss.backward()
                if markers:
                    markers[3].record()
                with profiler.timer('optimizer'):
                    optimizer.step()
                    if args.arm == 'formal-B':
                        value = float(loss.detach())
                if markers:
                    markers[4].record()
                with profiler.timer('end_sync_wait'):
                    synchronize(device)
            wall = perf_counter() - started
            if kernel:
                kernel_events = [e for e in kernel_trace.events() if str(e.device_type).endswith('CUDA')]
                row['cuda_kernel_count'] = len(kernel_events)
                row['cuda_kernel_seconds'] = sum(e.device_time_total for e in kernel_events) / 1e6
                kernel_trace.export_chrome_trace(str(args.output / f'kineto_{step}.json'))
            profiler.row = None
            if markers:
                row['cuda_stream_seconds'] = {
                    phase: markers[i].elapsed_time(markers[i+1])/1000
                    for i, phase in enumerate(('batch_and_h2d', 'forward', 'backward_and_loss_read', 'optimizer'))
                }
            host = row['host_seconds']
            host.update(total_wall=wall, native_query=native_calls[1]-counter[1])
            diag = out['rcd_diagnostics']
            host.update({k: v for k, v in diag.items() if k.endswith('_seconds')})
            if args.profile:
                finished_cpu = resource.getrusage(resource.RUSAGE_SELF)
                row.update(process_cpu_seconds=finished_cpu.ru_utime + finished_cpu.ru_stime - cpu.ru_utime - cpu.ru_stime,
                           major_faults=finished_cpu.ru_majflt - cpu.ru_majflt,
                           involuntary_switches=finished_cpu.ru_nivcsw - cpu.ru_nivcsw,
                           gc_seconds=sum(gc_durations[gc_mark:]))
            n = batch.num_events
            row.update(event_count=n, events_per_second=n/wall, loss=value,
                       rcd_candidates=diag['effective_negative_count'], missing_reasons=diag['missing_reasons'],
                       native_queries=native_calls[0]-counter[0],
                       vector_hash_groups=vector_groups()-hash_groups,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            if device.type == 'cuda':
                row.update(cuda_allocated_mib=torch.cuda.memory_allocated(device)/PEAK_MIB,
                           cuda_reserved_mib=torch.cuda.memory_reserved(device)/PEAK_MIB,
                           peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/PEAK_MIB)
            if args.exact:
                row['exact'] = dict(calls=exact_digest(dict(captured)),
                                    outputs=exact_digest({k: v for k, v in out.items() if isinstance(v, torch.Tensor)}),
                                    gradients=exact_digest([p.grad for p in model.parameters()]),
                                    parameters=exact_digest(model.state_dict()), adam=exact_digest(optimizer.state_dict()),
                                    tail=exact_digest(vars(model.node_tail)['_buffers']) if model.node_tail is not None else None,
                                    rng=exact_digest([torch.get_rng_state(), torch.cuda.get_rng_state(device)
                                                      if device.type == 'cuda' else None]))
            history += n
            trained += n
            rows.append(row)
            window_rows.append(row)
            emit(row)
        synchronize(device)
        emit(dict(kind='window', dataset=args.dataset, epoch=1, window_id=header['index'],
                  cumulative_history_size=history, measured_batches=len(window_rows),
                  measured_events=sum(row['event_count'] for row in window_rows),
                  wall_with_replay_seconds=perf_counter()-window_started))
        if step >= max(targets):
            break
    if len(rows) != len(targets) or not native_calls[0] or sampler._catalogue is None:
        raise RuntimeError('benchmark did not cover the requested native steps')
    final = dict(kind='summary', dataset=args.dataset, arm=args.arm, train_batches=len(rows), train_events=trained,
                 replay_events=history-trained, native_queries=native_calls[0], vector_hash_groups=vector_groups(), phases=stats(rows))
    if args.exact:
        from mstc.paired_experiment import score_nta_records

        directory = dict(nodes=sampler.nodes, pools=sampler.pools, last_key=sampler.last_key,
                         positive_time=sampler.positive_time, positives=sorted(sampler.positives),
                         activity={key: sorted(value) for key, value in sampler._activity_pools.items()})
        final['catalogue'] = exact_digest(directory)
        final['history'] = exact_digest(model.encoder.history_state_dict())
        final['checkpoint_payload'] = exact_digest([model.state_dict(), optimizer.state_dict(),
                                                     torch.get_rng_state(), final['history'], final['catalogue']])
        val = []
        model.eval()
        with torch.no_grad():
            for header, offsets in windows(source, cfg, 'val'):
                for offset in list(offsets)[:args.width]:
                    batch = batch_at(source, cfg, header, offset)
                    val.extend(score_nta_records(model, batch, full, device, nta.nta.scoring, strict=True))
                break
        final.update(val_events=len(val), val_scores=exact_digest(val))
    if args.profile:
        gc.callbacks.remove(gc_pause)
    emit(final)
    (args.output / 'summary.json').write_text(json.dumps(final, indent=2) + '\n')


if __name__ == '__main__':
    main()
