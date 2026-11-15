#!/usr/bin/env python3
"""Bounded end-to-end pipeline profiler for THEIA E3/E5 Model B.

Rebuilds the exact causal catalogue/history prefix with the frozen
``observe_batch`` + ``commit_history`` path (no model compute, no skipped
warmup targets), then times complete real training batches component by
component. Never runs the formal trainer, never reads TEST or labels.

The script is a measurement tool only: it does not modify the sampler,
encoder, data or checkpoint semantics. GPU execution requires an explicit
authorization variable and, when the device is shared with other users'
processes, an explicit shared-device flag; it never signals other processes.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--start-batch', type=int, required=True,
                   help='zero-based TRAIN batch index of the first measured batch')
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--warmup', type=int, default=1,
                   help='untimed batches executed right after the prefix replay')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--physical-gpu-id', type=int, choices=[0, 1])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-shared-gpu', action='store_true',
                   help='explicitly allow other users compute processes on the GPU')
    p.add_argument('--count-candidates', action='store_true',
                   help='audit mode: count exact ranked candidates instead of timing')
    p.add_argument('--threads', type=int, default=1,
                   help='torch intra-op threads (formal launcher uses 1)')
    p.add_argument('--label', default=None)
    p.add_argument('--cprofile-prepare', action='store_true',
                   help='cProfile the candidate prepare of every measured batch')
    p.add_argument('--cprofile-top', type=int, default=25)
    p.add_argument('--profile-first', action='store_true', help='cProfile and torch CPU/CUDA trace of first measured batch; do not use its timing for benchmarks')
    p.add_argument('--scan-epoch', action='store_true',
                   help='stream the whole TRAIN epoch and measure --batches batches every --sample-every batches')
    p.add_argument('--sample-every', type=int, default=1000)
    return p


def device_guard(args):
    if args.device == 'cuda':
        if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1':
            raise PermissionError('GPU_EXECUTION_AUTHORIZATION required')
        if args.physical_gpu_id is None or \
                os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu_id):
            raise ValueError('physical GPU must be mapped exactly once')
        busy = subprocess.check_output(
            ['nvidia-smi', '-i', str(args.physical_gpu_id), '--query-compute-apps=pid',
             '--format=csv,noheader,nounits'], text=True).strip()
        if busy and not args.allow_shared_gpu:
            raise RuntimeError('GPU busy; shared use needs --allow-shared-gpu. PIDs=' + busy)
        args.shared_pids = busy
    elif os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU profiling requires an empty CUDA_VISIBLE_DEVICES')


def no_labels(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir') or not args:
        return
    path = args[0]
    if isinstance(path, (str, bytes, os.PathLike)):
        parts = Path(os.fsdecode(path)).parts
        if 'Ground_Truth' in parts or 'unused_labels' in parts or 'test' in parts:
            raise PermissionError('label/TEST access prohibited in profiling')


def counter_wrappers(module, counts):
    """Wrap native select/_rank to count exactly ranked candidates."""
    original_select = module.select

    def select(*call_args):
        audit = call_args[7] if len(call_args) > 7 else None

        def counted(node, rank):
            counts['select_candidates'] += 1
            return audit(node, rank) if audit is not None else None

        forwarded = list(call_args[:8])
        while len(forwarded) < 8:
            forwarded.append(None)
        forwarded[7] = counted
        return original_select(*forwarded)

    module.select = select
    return original_select


def main():
    args = parser().parse_args()
    device_guard(args)
    if args.batches < 1 or args.warmup < 0 or args.start_batch < 0:
        raise ValueError('invalid bounded budget')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)]
    sys.addaudithook(no_labels)
    import torch
    torch.set_num_threads(args.threads)
    from runtime.runtime_profiler import configure_profiler, finish_profiler
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for
    from mstc.experiment_utils import sanitized_config
    from mstc.rcd_sampler import RelationCandidateSampler
    import mstc.native_sampler as native_sampler

    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        probe = torch.empty(1, device=device)
        del probe
        torch.cuda.reset_peak_memory_stats(device)

    profiler = configure_profiler(
        enabled=True, run_root=str(args.output), basic_timing=False,
        inventory_history_stats=False, sample_every_n_batches=1,
        raw_sample_limit=10000,
        metadata=dict(profiler='profile_e3_e5_pipeline', dataset=args.dataset,
                      start_batch=args.start_batch, batches=args.batches,
                      backend=os.environ.get('MSTC_RCD_SAMPLER_BACKEND', 'python')),
    )

    source = PairedWindowSource(args.dataset)
    with patch('config._resolve_ground_truth_dir',
               return_value=str(args.output / 'unused_labels') + '/'):
        cfg = config_for(args.dataset, args.output / 'config', 'B', 6, 0)
    nodes = source.nodes()
    torch.manual_seed(cfg.rcd.seed)
    model = build(source, cfg, device, nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                                 weight_decay=cfg.detection.gnn_training.weight_decay)
    full = MappedHistory(source, cfg)
    model.reset_state()
    model.train()

    counts = dict(select_candidates=0, python_rank=0)
    module = None
    if args.count_candidates:
        module = native_sampler.backend()
        if module is not None:
            counter_wrappers(module, counts)
        else:
            original_rank = RelationCandidateSampler._rank

            def counted_rank(self, eid, node):
                counts['select_candidates'] += 1
                return original_rank(self, eid, node)
            RelationCandidateSampler._rank = counted_rank
            model.candidate_sampler._rank = counted_rank.__get__(model.candidate_sampler)

    batch_iter = source.batches('train', cfg)
    batch_rows = []
    replay_started = perf_counter()
    replayed = 0
    cpu_before = perf_counter()
    process_cpu_before = __import__('time').process_time()
    try:
        for index in range(args.start_batch):
            batch = next(batch_iter)
            model.candidate_sampler.observe_batch(batch)
            model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
            replayed += 1
        replay_seconds = perf_counter() - replay_started
        catalogue_nodes = len(model.candidate_sampler.nodes)
        for index in range(args.warmup):
            batch = next(batch_iter)
            with torch.no_grad():
                model(batch.to(device), full, inference=False)
        # Build the measurement schedule: consecutive batches, or an epoch-wide
        # sample of short windows separated by unmeasured replay batches.
        measured = []
        epoch_batches = None

        def measure_batch(batch, index):
            token = profiler.begin_batch()
            process_cpu_started = __import__('time').process_time()
            batch_started = perf_counter()
            profiler.set_context(dataset=args.dataset, batch_index=index)
            load_started = perf_counter()
            load_seconds = perf_counter() - load_started
            if device.type == 'cuda':
                torch.cuda.synchronize()
            h2d_started = perf_counter()
            batch = batch.to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            h2d_seconds = perf_counter() - h2d_started

            prepare = model.candidate_sampler.prepare_batch
            prepare_times = []
            profile_payload = None

            def timed_prepare(*a, **kw):
                started = perf_counter()
                out = prepare(*a, **kw)
                prepare_times.append(perf_counter() - started)
                return out
            model.candidate_sampler.prepare_batch = timed_prepare
            if args.cprofile_prepare:
                import cProfile
                import pstats
                profiler_obj = cProfile.Profile()
                profiler_obj.enable()
                try:
                    # Profile a private replay of the same batch's candidates only.
                    prepare(batch, cfg.rcd.k_train)
                finally:
                    profiler_obj.disable()
                    stats = pstats.Stats(profiler_obj)
                    stats.sort_stats('tottime')
                    import io as _io
                    buffer = _io.StringIO()
                    stats.stream = buffer
                    stats.print_stats(args.cprofile_top)
                    profile_payload = buffer.getvalue()
                    print(profile_payload, flush=True)
            trace = cpu_profile = None
            if args.profile_first and not batch_rows:
                import cProfile
                cpu_profile = cProfile.Profile()
                trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if device.type == 'cuda' else []), record_shapes=True, profile_memory=True)
                trace.__enter__()
                cpu_profile.enable()
            try:
                forward_started = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                result = model(batch, full)
                loss = result['loss']
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                forward_seconds = perf_counter() - forward_started
                backward_started = perf_counter()
                loss.backward()
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                backward_seconds = perf_counter() - backward_started
                adam_started = perf_counter()
                optimizer.step()
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                adam_seconds = perf_counter() - adam_started
            finally:
                model.candidate_sampler.prepare_batch = prepare
            if trace is not None:
                cpu_profile.disable()
                trace.__exit__(None, None, None)
                trace.export_chrome_trace(str(args.output / 'trace.json'))
                import pstats, io
                buffer = io.StringIO()
                pstats.Stats(cpu_profile, stream=buffer).sort_stats('cumtime').print_stats(70)
                (args.output / 'cprofile.txt').write_text(buffer.getvalue())
                (args.output / 'torch_profile.txt').write_text(trace.key_averages().table(sort_by='self_cpu_time_total', row_limit=60) + '\n' + trace.key_averages().table(sort_by='self_cuda_time_total', row_limit=60))
            loss_value = float(loss.detach().cpu())
            total_seconds = perf_counter() - batch_started
            process_cpu = __import__('time').process_time() - process_cpu_started
            diagnostics = dict(getattr(model, 'last_rcd_diagnostics', {}) or {})
            row = dict(
                batch_index=index,
                events=int(batch.num_events),
                load_seconds=load_seconds, h2d_seconds=h2d_seconds,
                prepare_seconds=prepare_times[0] if prepare_times else None,
                forward_seconds=forward_seconds,
                forward_without_prepare_seconds=(
                    forward_seconds - prepare_times[0]) if prepare_times else None,
                backward_seconds=backward_seconds, adam_seconds=adam_seconds,
                internal_seconds=total_seconds, wall_seconds=total_seconds,
                process_cpu_seconds=process_cpu, loss=loss_value,
                candidate_seconds=float(diagnostics.get('candidate_seconds', float('nan'))),
                positive_encoder_seconds=float(diagnostics.get('positive_encoder_seconds', float('nan'))),
                candidate_encoder_seconds=float(diagnostics.get('candidate_encoder_seconds', float('nan'))),
                compatibility_head_seconds=float(diagnostics.get('compatibility_head_seconds', float('nan'))),
                info_nce_seconds=float(diagnostics.get('info_nce_seconds', float('nan'))),
                effective_negative_count=int(diagnostics.get('effective_negative_count', -1)),
                mean_effective_negatives=float(diagnostics.get('mean_effective_negatives', float('nan'))),
                start_batch=args.start_batch, warmup=args.warmup,
            )
            profiler.add_counter('training.batches', 1)
            profiler.add_counter('training.events', int(batch.num_events))
            profiler.record('perf.T_load', load_seconds, parent='training.T_total_batch')
            profiler.record('perf.T_h2d', h2d_seconds, parent='training.T_total_batch')
            profiler.record('perf.T_prepare', prepare_times[0] if prepare_times else 0.0,
                            parent='training.T_total_batch')
            profiler.record('perf.T_forward', forward_seconds, parent='training.T_total_batch')
            profiler.record('perf.T_backward', backward_seconds, parent='training.T_total_batch')
            profiler.record('perf.T_adam', adam_seconds, parent='training.T_total_batch')
            profiler.end_batch(token, 'training.T_total_batch')
            batch_rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            measured.append(row)

        seen = args.start_batch + args.warmup
        if args.scan_epoch:
            # Stream the whole epoch once; measure a short window every
            # ``--sample-every`` batches and replay the rest exactly.
            next_sample = seen
            measured_count = 0
            for batch in batch_iter:
                if seen >= next_sample and measured_count < args.batches:
                    measure_batch(batch, seen)
                    measured_count += 1
                    next_sample = seen + args.sample_every
                else:
                    model.candidate_sampler.observe_batch(batch)
                    model.encoder.commit_history(batch.edge_index, batch.t,
                                                 batch.global_event_index)
                seen += 1
            epoch_batches = seen
        else:
            for offset in range(args.batches):
                measure_batch(next(batch_iter), seen + offset)
    finally:
        payload = finish_profiler(status='completed')
        summary = dict(
            dataset=args.dataset, device=str(device), start_batch=args.start_batch,
            batches=args.batches, warmup=args.warmup,
            backend=os.environ.get('MSTC_RCD_SAMPLER_BACKEND', 'python'),
            label=args.label,
            physical_gpu_id=args.physical_gpu_id,
            shared_gpu_pids=getattr(args, 'shared_pids', ''),
            replay_batches=replayed, replay_seconds=replay_seconds,
            catalogue_nodes=catalogue_nodes,
            scan_epoch=bool(args.scan_epoch), epoch_batches=epoch_batches,
            sample_every=args.sample_every if args.scan_epoch else None,
            configuration=sanitized_config(cfg), batch_rows=batch_rows,
            candidate_counts=counts if args.count_candidates else None,
            wall_seconds=__import__('time').perf_counter() - cpu_before,
            process_cpu_seconds=__import__('time').process_time() - process_cpu_before,
            peak_cuda_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                       if device.type == 'cuda' else None),
            peak_cuda_reserved_bytes=(torch.cuda.max_memory_reserved(device)
                                      if device.type == 'cuda' else None),
            profiler_payload=payload,
        )
        (args.output / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str) + '\n')
        print(json.dumps({k: v for k, v in summary.items() if k != 'profiler_payload'},
                         ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
