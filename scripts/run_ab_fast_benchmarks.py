#!/usr/bin/env python3
"""Interleaved P5-21 baseline vs A/B fast GPU throughput with utilization samples."""
import argparse, json, os, statistics, subprocess, sys, threading, time
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
FAST = Path('/home/yby/mstc/code/orthrus-ab-fast')
BASE = Path('/home/yby/mstc/code/orthrus-p5-21')
SNAPSHOT_ROOT = Path('/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517')


def gpu_samples(stop, samples, gpu):
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '-i', str(gpu),
                 '--query-gpu=utilization.gpu,memory.used',
                 '--format=csv,noheader,nounits'], text=True).strip()
            util, used = (x.strip() for x in out.split(','))
            samples.append((time.time(), float(util), float(used)))
        except Exception:
            pass
        stop.wait(0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--batches', type=int, default=6)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--datasets', nargs='+', default=['THEIA_E3', 'THEIA_E5'])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for rnd in range(1, args.rounds + 1):
        for dataset in args.datasets:
            order = (['baseline', 'fast'] if rnd % 2 else ['fast', 'baseline'])
            for tag in order:
                repo = BASE if tag == 'baseline' else FAST
                run_dir = args.output / f'{dataset}_{tag}_r{rnd}'
                cmd = [sys.executable, str(FAST / 'scripts/benchmark_p5_21_long_history.py'),
                       '--repo', str(repo), '--dataset', dataset,
                       '--output', str(run_dir),
                       '--snapshots', str(SNAPSHOT_ROOT / f'snapshots_fast_{dataset[-2:]}'),
                       '--device', 'cuda', '--physical-gpu-id', str(args.gpu),
                       '--models', 'A', 'B', '--stages', 'Early', 'Middle', 'Late',
                       '--batches', str(args.batches), '--warmup', '1', '--repeats', '1']
                env = os.environ.copy()
                env.update(GPU_EXECUTION_AUTHORIZATION='1',
                           CUDA_VISIBLE_DEVICES=str(args.gpu),
                           CUBLAS_WORKSPACE_CONFIG=':4096:8',
                           PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                stop = threading.Event(); samples = []
                monitor = threading.Thread(target=gpu_samples, args=(stop, samples, args.gpu))
                monitor.start(); started = time.perf_counter()
                with (args.output / f'{dataset}_{tag}_r{rnd}.log').open('w') as log:
                    completed = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                wall = time.perf_counter() - started
                stop.set(); monitor.join()
                report = json.loads((run_dir / 'report.json').read_text())
                util = [s[1] for s in samples]
                mem = [s[2] for s in samples]
                (args.output / f'{dataset}_{tag}_r{rnd}_gpu.csv').write_text(
                    '\n'.join(f'{a:.3f},{b},{c}' for a, b, c in samples))
                summary[f'{dataset}/{tag}/r{rnd}'] = dict(
                    exit_code=completed.returncode, wall_seconds=wall,
                    gpu_util_mean=statistics.fmean(util) if util else None,
                    gpu_util_max=max(util) if util else None,
                    gpu_memory_mean_mib=statistics.fmean(mem) if mem else None,
                    results=report['results'])
                print(f'{dataset} {tag} r{rnd}: exit={completed.returncode} '
                      f'wall={wall:.1f}s util={summary[f"{dataset}/{tag}/r{rnd}"]["gpu_util_mean"]:.1f}%',
                      flush=True)
    (args.output / 'interleaved_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
