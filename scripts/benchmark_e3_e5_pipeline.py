#!/usr/bin/env python3
"""Interleaved paired full-pipeline benchmark: frozen Python vs optimized sampler.

Runs ``profile_e3_e5_pipeline.py`` as a subprocess for both variants on the same
real TRAIN batch range and aggregates the per-component timings. Alternating
the variant order removes a systematic ordering bias; every run rebuilds the
identical causal prefix, so both variants start from the same state.

No formal output directory is touched and no training run is started.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/yby/mstc/envs/mstc-pids/bin/python'
VARIANTS = {
    'python': dict(MSTC_RCD_SAMPLER_BACKEND='python', MSTC_RCD_CATALOGUE='0'),
    'catalogue': dict(MSTC_RCD_SAMPLER_BACKEND='native', MSTC_RCD_CATALOGUE='1'),
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--stages', nargs='+', required=True,
                   help='stage=start_batch pairs, e.g. Early=30 Middle=4000')
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--physical-gpu-id', type=int, choices=[0, 1])
    p.add_argument('--allow-shared-gpu', action='store_true')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--output', type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    stages = [tuple(item.split('=')) for item in args.stages]
    report = dict(dataset=args.dataset, device=args.device, batches=args.batches,
                  warmup=args.warmup, rounds=args.rounds, threads=args.threads,
                  stages={}, variant_environment=VARIANTS)
    for name, start in stages:
        runs = []
        for round_index in range(args.rounds):
            order = ('python', 'catalogue') if round_index % 2 == 0 else ('catalogue', 'python')
            for variant in order:
                target = args.output / f'{name}_{variant}_r{round_index}'
                environment = dict(os.environ, **VARIANTS[variant],
                                   MSTC_RCD_SAMPLER_THREADS=str(args.threads))
                command = [PYTHON, str(ROOT / 'scripts/profile_e3_e5_pipeline.py'),
                           '--dataset', args.dataset, '--start-batch', str(start),
                           '--batches', str(args.batches), '--warmup', str(args.warmup),
                           '--device', args.device, '--output', str(target),
                           '--threads', '1']
                if args.device == 'cuda':
                    command += ['--physical-gpu-id', str(args.physical_gpu_id)]
                    if args.allow_shared_gpu:
                        command += ['--allow-shared-gpu']
                    environment['GPU_EXECUTION_AUTHORIZATION'] = '1'
                    environment['CUDA_VISIBLE_DEVICES'] = str(args.physical_gpu_id)
                else:
                    environment['CUDA_VISIBLE_DEVICES'] = ''
                environment['OMP_NUM_THREADS'] = '1'
                environment['OPENBLAS_NUM_THREADS'] = '1'
                environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
                print('run', name, variant, round_index, flush=True)
                completed = subprocess.run(command, env=environment, capture_output=True, text=True)
                if completed.returncode != 0:
                    (target.parent / f'{target.name}.stderr').write_text(completed.stderr)
                    raise SystemExit(f'{name}/{variant} failed: {completed.stderr[-2000:]}')
                summary = json.loads((target / 'summary.json').read_text())
                rows = summary['batch_rows']
                runs.append(dict(variant=variant, round=round_index, rows=rows,
                                 replay_seconds=summary['replay_seconds'],
                                 peak_cuda_allocated_bytes=summary['peak_cuda_allocated_bytes'],
                                 process_cpu_seconds=summary['process_cpu_seconds'],
                                 wall_seconds=summary['wall_seconds']))
        aggregate = {}
        for variant in VARIANTS:
            variant_runs = [run for run in runs if run['variant'] == variant]
            if not variant_runs:
                continue
            rows = [row for run in variant_runs for row in run['rows']]
            events = sum(row['events'] for row in rows)
            total = sum(row['wall_seconds'] for row in rows)
            aggregate[variant] = dict(
                runs=len(variant_runs), batches=len(rows), events=events,
                total_seconds=total, seconds_per_batch=total / max(1, len(rows)),
                events_per_second=events / total if total else None,
                prepare_seconds=sum(row['prepare_seconds'] or 0. for row in rows),
                forward_seconds=sum(row['forward_seconds'] for row in rows),
                forward_without_prepare_seconds=sum(
                    row['forward_without_prepare_seconds'] or 0. for row in rows),
                backward_seconds=sum(row['backward_seconds'] for row in rows),
                adam_seconds=sum(row['adam_seconds'] for row in rows),
                load_seconds=sum(row['load_seconds'] for row in rows),
                h2d_seconds=sum(row['h2d_seconds'] for row in rows),
                process_cpu_seconds=sum(run['process_cpu_seconds'] for run in variant_runs),
                peak_cuda_allocated_bytes=max(
                    (run['peak_cuda_allocated_bytes'] or 0) for run in variant_runs) or None,
                per_batch_seconds=[row['wall_seconds'] for row in rows],
                effective_negatives=[row['effective_negative_count'] for row in rows],
                raw_runs=[dict(round=run['round'], replay_seconds=run['replay_seconds'],
                               rows=run['rows']) for run in variant_runs])
        if 'python' in aggregate and 'catalogue' in aggregate:
            aggregate['speedup'] = dict(
                full_batch=aggregate['python']['total_seconds'] / aggregate['catalogue']['total_seconds'],
                prepare=(aggregate['python']['prepare_seconds']
                         / aggregate['catalogue']['prepare_seconds']
                         if aggregate['catalogue']['prepare_seconds'] else None),
                forward_without_prepare=(
                    aggregate['python']['forward_without_prepare_seconds']
                    / aggregate['catalogue']['forward_without_prepare_seconds']
                    if aggregate['catalogue']['forward_without_prepare_seconds'] else None))
        report['stages'][name] = dict(start_batch=int(start), aggregate=aggregate)
        print(json.dumps({name: {key: value for key, value in aggregate.items()
                                 if key in ('python', 'catalogue', 'speedup')}},
                         ensure_ascii=False, indent=1), flush=True)
    (args.output / 'benchmark.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
