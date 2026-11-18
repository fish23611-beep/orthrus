"""Summarize bounded runs without opening any original dataset files."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import statistics

import numpy as np

from benchmark_nta_stages import exact_digest
from mstc.nta_calibration import validation_columns
from mstc.nta_experiment import ContributionIds, FIELDS


STAGES = ('event_scoring', 'val_pure', 'val_with_replay', 'inference_warm_exported',
          'inference_cold_no_val_capture', 'freeze_cold', 'freeze_reused_raw')


def read_run(path):
    result = json.loads((path/'result.json').read_text())
    if result['status'] == 'PASS':
        wall = result['timings']
        wall['probe_elapsed'] = result['elapsed']
        wall['inference_cold_no_val_capture'] = sum(wall[name] for name in (
            'source_preflight', 'checkpoint_load', 'train_replay', 'val_skipped_history',
            'val_skipped_input', 'inference_warm_exported'
        )) + sum(row['cpu_prepare'] for row in result['batches'])
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def normal_arrays(case, mode, field):
    folder = case / 'frozen'
    raw = np.load(folder/'normal_val_raw.npy', mmap_mode='r')
    with (folder/mode/'calibrator.pkl').open('rb') as handle:
        calibrator = pickle.load(handle)
    scores, ceiling = validation_columns(calibrator, raw, field)
    ids = ContributionIds()
    for event, score in zip(raw, scores):
        ids.add(event, float(score))
    return dict(loo=exact_digest(scores.tolist()), ceiling=ceiling,
                top5_event_ids=exact_digest({n: sorted(heap) for n, heap in ids.heaps.items()}),
                reference=exact_digest((calibrator.global_scores.tolist(),
                                        {k: v.tolist() for k, v in calibrator.triplet_scores.items()},
                                        {k: v.tolist() for k, v in calibrator.type_pair_scores.items()})))


def compare(left, right):
    a, b = read_run(left), read_run(right)
    ca = {k: a['frozen'][k] for k in ('raw','modes')}
    cb = {k: b['frozen'][k] for k in ('raw','modes')}
    batches = lambda record: [(x['window'], x['events'], x['event_first'], x['causal_history_events'])
                              for x in record['batches']]
    result = dict(left=left.name, right=right.name, same_plan=a['plan']==b['plan'],
                  event_order=batches(a)==batches(b), records=a['records_sha256']==b['records_sha256'],
                  raw_scores_and_thresholds=ca==cb, export=a['exported']==b['exported'],
                  val_objective=a['val_metrics']==b['val_metrics'], normal_arrays={},
                  test_opened=a['test_read'] or b['test_read'])
    if a['profiling'] and b['profiling']:
        result['diagnostic_hashes'] = {k: v == b['diagnostics']['hashes'][k]
                                       for k,v in a['diagnostics']['hashes'].items()}
        result['native_calls'] = {case.name: run['diagnostics']['counts'] for case,run in ((left,a),(right,b))}
    for mode, field in FIELDS.items():
        x, y = normal_arrays(left, mode, field), normal_arrays(right, mode, field)
        result['normal_arrays'][mode] = {k: x[k] == y[k] for k in x}
    exact = [result[k] for k in ('same_plan','event_order','records','raw_scores_and_thresholds','export','val_objective')]
    exact.extend(v for mode in result['normal_arrays'].values() for v in mode.values())
    exact.extend(result.get('diagnostic_hashes', {}).values())
    assert all(exact) and not result['test_opened'], result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, batches, details, verdicts, overview = [], [], [], {}, []
    gpu_samples, gpu_processes = [], []
    for file in sorted(args.runs.glob('*/result.json')):
        run = read_run(file.parent)
        name = file.parent.name
        if run['status'] != 'PASS':
            continue
        receipt_file = args.runs/(name+'.exit')
        if not receipt_file.is_file():
            continue
        receipt = int(receipt_file.read_text())
        mismatched = receipt != run['exit_code']
        if mismatched:
            raise ValueError(f'exit receipt differed for {name}')
        events = sum(b['events'] for b in run['batches'])
        if run['device'] == 'cuda':
            with (args.runs/(name+'.gpu.csv')).open(newline='') as telemetry:
                snapshots = list(csv.DictReader(telemetry, skipinitialspace=True))
            gpu_samples.extend(dict(case=name, **row) for row in snapshots)
            other_sm = []
            with (args.runs/(name+'.pmon.log')).open() as process_log:
                for line in process_log:
                    cols = line.split()
                    if len(cols) < 12 or cols[0] != '0' or not cols[1].isdigit():
                        continue
                    gpu_processes.append(dict(case=name, gpu=cols[0], pid=cols[1], type=cols[2], sm=cols[3],
                                              mem=cols[4], fb_mib=cols[9], process=' '.join(cols[11:])))
                    if cols[1] == '2687698' and cols[3].isdigit():
                        other_sm.append(int(cols[3]))
            utilization = []
            for sample in snapshots:
                value = sample['utilization.gpu [%]'].split()[0]
                if value.isdigit():
                    utilization.append(int(value))
            utilization_mean = statistics.mean(utilization) if utilization else None
            utilization_peak = max(utilization, default=None)
            if args.require_gpu and len(snapshots) < 2:
                raise ValueError(f'GPU time series missing for {name}')
        else:
            snapshots, other_sm = [], []
            utilization_mean = utilization_peak = None
        for stage, wall in run['timings'].items():
            score_stage = stage in STAGES and stage != 'freeze_reused_raw'
            rows.append(dict(case=name, dataset=run['dataset'], device=run['device'],
                             stage=stage, status=run['status'], repeat=run['repeat'], exit_code=receipt,
                             diagnostics=run['profiling'], wall_seconds=wall,
                             cpu_seconds=run['cpu_seconds'].get(stage),
                             event_count=events if score_stage else None,
                             events_per_second=events/wall if score_stage else None,
                             batches_per_second=len(run['batches'])/wall if score_stage else None,
                             replay_train_events=run['history_replay']['events'],
                             replay_val_skipped_events=run['val_skipped_events'],
                             peak_rss_mib=run['peak_rss_mib'], peak_cuda_allocated_mib=run['cuda_allocated_mib'],
                             peak_cuda_reserved_mib=run['cuda_reserved_mib'],
                             cuda_kernel_seconds=run['diagnostics'].get('cuda_kernels',{}).get('seconds'),
                             gpu_sample_count=len(snapshots) if snapshots else None,
                             gpu_utilization_mean=utilization_mean, gpu_utilization_peak=utilization_peak,
                             other_compute_sm_max=max(other_sm, default=None),
                             runtime=run['runtime'], native_backend=run['native_backend'],
                             native_sha256=run['native_sha256'], hash_backend=run['hash_backend'],
                             native_threads=run['native_threads'], avx2_groups=run['avx2_groups'],
                             checkpoint_sha256=run['plan']['checkpoint']['sha256'], dtype=run['dtype'],
                             seed=run['seed'], batch_size=run['plan']['batch_size'],
                             source_id=run['plan']['source'], artifact=str(file)))
        batches.extend(dict(case=name, dataset=run['dataset'], diagnostics=run['profiling'], **row)
                       for row in run['batches'])
        for mode in FIELDS:
            details.append(dict(case=name, mode=mode, dataset=run['dataset'], status=run['status'],
                                **run['frozen']['performance'][mode]))
    for case, dataset, device, status in (
        ('e3-pilot','THEIA_E3','cpu','PILOT_EXPORT_PATH_FAILURE_FIXED'),
        ('gpu-detached-probe','THEIA_E3','cuda','NO_EXIT_RECEIPT_EXCLUDED'),
    ):
        log = args.runs/(case+'.log') if device=='cpu' else args.runs/case
        receipt = args.runs/(case+'.exit')
        if log.exists():
            rows.append(dict(case=case, dataset=dataset, device=device, stage='pilot', status=status,
                             exit_code=int(receipt.read_text()) if receipt.exists() else None,
                             artifact=str(log)))
    blocked = args.runs/'gpu-admission'/'result.json'
    if blocked.exists():
        rows.append(dict(dataset='THEIA_E3', device='cuda', stage='initial_gpu_admission',
                         status='BLOCKED_BY_FORMAL_TRAIN', exit_code=75, artifact=str(blocked)))
    for device in ('cpu','cuda'):
        for short in ('e3','e5'):
            prefix = short if device == 'cpu' else f'gpu-theia_{short}'
            names = [f'{prefix}-{ver}-{rep}' for ver in ('v1','v2') for rep in ('a','b','diagnostic')]
            if not all((args.runs/name/'result.json').exists() and (args.runs/(name+'.exit')).exists()
                       for name in names):
                if device == 'cpu' or args.require_gpu:
                    raise ValueError(f'incomplete suite for {prefix}')
                continue
            all_runs = {}
            for ver in ('v1','v2'):
                cases = [args.runs/f'{prefix}-{ver}-{repeat}' for repeat in ('a','b')]
                all_runs[ver] = [read_run(p) for p in cases]
            for repeat in ('a','b','diagnostic'):
                paths = [args.runs/f'{prefix}-{ver}-{repeat}' for ver in ('v1','v2')]
                verdicts[f'{device}-{short}-{repeat}'] = compare(*paths)
            if device == 'cpu':
                full = [args.runs/f'theia_{short}-{ver}-full-prefix' for ver in ('v1','v2')]
                if all((p/'result.json').exists() for p in full):
                    verdicts[f'{device}-{short}-full-prefix'] = compare(*full)
            for stage in STAGES:
                a, b = [tuple(x['timings'][stage] for x in all_runs[v]) for v in ('v1','v2')]
                ma, mb = statistics.median(a), statistics.median(b)
                events = sum(x['events'] for x in all_runs['v1'][0]['batches'])
                rates = stage != 'freeze_reused_raw'
                stable = max(b)<min(a) and ma/mb > 1.02
                overview.append(dict(dataset=short, device=device, stage=stage, v1_a=a[0], v1_b=a[1],
                                     v2_a=b[0], v2_b=b[1], v1_median=ma, v2_median=mb,
                                     v1_events_per_s=events/ma if rates else None,
                                     v2_events_per_s=events/mb if rates else None, speedup=ma/mb,
                                     conclusion='BOUNDED_SPEEDUP' if stable else 'NO_CONCLUSIVE_SPEEDUP'))
            for ver,runs in all_runs.items():
                samples = [x['score_wall'] for r in runs for x in r['batches']]
                p50,p95 = np.percentile(samples, [50,95]).tolist()
                overview.append(dict(dataset=short, device=device, stage=f'{ver}_score_latency',
                                     p50=p50, p95=p95, samples=len(samples)))
    write_csv(args.output/'BENCHMARK_RESULTS.csv', rows)
    write_csv(args.output/'batches.csv', batches)
    write_csv(args.output/'freeze_stages.csv', details)
    write_csv(args.output/'summary.csv', overview)
    if gpu_samples:
        write_csv(args.output/'gpu_timeseries.csv', gpu_samples)
        write_csv(args.output/'gpu_process_samples.csv', gpu_processes)
    (args.output/'equivalence.json').write_text(json.dumps(verdicts, indent=2) + '\n')


if __name__ == '__main__':
    main()
