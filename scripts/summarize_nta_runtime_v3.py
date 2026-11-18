"""Build CSV and exactness receipts from an NTA V3 data-disk run."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean, median
import sys


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as handle:
        output = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n')
        output.writeheader()
        output.writerows(rows)


def percentile(values, q):
    ranks = sorted(values)
    index = (len(ranks) - 1) * q
    i = int(index)
    return ranks[i] + (ranks[min(i + 1, len(ranks) - 1)] - ranks[i]) * (index - i)


def exit_code(run, case):
    path = run/'progress'/case/'exit'
    return int(path.read_text()) if path.is_file() else None


def gpu_metrics(run, case):
    path = run/'gpu_telemetry'/f'{case}.csv'
    if not path.is_file():
        return {}
    with path.open(newline='') as handle:
        samples = list(csv.DictReader(handle, skipinitialspace=True))
    values = [int(row['utilization.gpu [%]'].split()[0]) for row in samples
              if row.get('utilization.gpu [%]', '').split() and
              row['utilization.gpu [%]'].split()[0].isdigit()]
    if not values:
        return {}
    return dict(gpu_samples=len(values), gpu_util_mean=mean(values), gpu_util_p50=median(values),
                gpu_util_p95=percentile(values, .95), gpu_zero_ratio=values.count(0)/len(values))


def train_groups(rows, dataset):
    if dataset == 'THEIA_E3':
        short, middle, long, pool = (18, 19), (1199, 1200), (3100, 3101, 3500, 3501), (1199, 1200)
    else:
        short, middle, long, pool = (64, 65), (350, 351), (1600, 1601), (449, 450, 650, 651)
    for name, ids in (('train_short', short), ('train_medium', middle), ('train_long', long),
                      ('train_large_pool', pool), ('train_selected', None)):
        selection = rows if ids is None else [r for r in rows if r['batch_id'] in ids]
        if selection:
            yield name, selection


def exact_train(a, b):
    left, right = (read_jsonl(f) for f in (a, b))
    stages = {}
    for records in zip([r for r in left if r['kind'] == 'batch'], [r for r in right if r['kind'] == 'batch']):
        x, y = records
        assert x['batch_id'] == y['batch_id']
        stages[x['batch_id']] = {k: v == y['exact'][k] for k, v in x['exact'].items()}
    final = {k: left[-1][k] == right[-1][k] for k in ('catalogue', 'history', 'checkpoint_payload', 'val_scores')}
    return dict(batches=stages, final=final,
                exact=all(final.values()) and all(all(row.values()) for row in stages.values()))


def detailed_kernel(file):
    trace = read_json(file)['traceEvents']
    kernel = [(e['ts'], e['ts'] + e['dur']) for e in trace
              if e.get('cat') == 'kernel' and 'dur' in e]
    transfers = [e['dur'] for e in trace if e.get('cat') == 'gpu_memcpy' and 'dur' in e]

    def union(intervals):
        end = float('-inf')
        duration = 0
        for a, b in sorted(intervals):
            duration += max(0, b - max(a, end))
            end = max(end, b)
        return duration

    stages = []
    for e in trace:
        if e.get('cat') != 'user_annotation' or e.get('name') not in (
                'forward', 'backward', 'optimizer', 'loss_read_wait', 'end_sync_wait') or 'dur' not in e:
            continue
        a, b = e['ts'], e['ts']+e['dur']
        occupied = union([(max(a, x), min(b, y)) for x, y in kernel if x < b and y > a])
        stages.append(dict(stage=e['name'], wall_seconds=e['dur']/1e6, aligned_kernel_seconds=occupied/1e6,
                           kernel_wall_fraction=occupied/e['dur'] if e['dur'] else None))
    return dict(kernel_count=len(kernel), kernel_union_seconds=union(kernel)/1e6,
                kernel_sum_seconds=sum(y-x for x, y in kernel)/1e6,
                gpu_copy_seconds=sum(transfers)/1e6, phases=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-tree', type=Path, default=Path('/tmp/orthrus-nta-val-infer-benchmark-20261118'))
    args = parser.parse_args()
    run, output = args.run, args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, batch_rows, gpu_rows, statuses, effects = [], [], [], [], []
    completed, kernel_data, equality = {}, {}, {}
    for directory in sorted((run/'progress').iterdir()):
        if directory.is_dir():
            statuses.append(dict(case=directory.name, exit_code=exit_code(run, directory.name),
                                 state=(directory/'status.json').read_text().strip()
                                 if (directory/'status.json').is_file() else None))
        elif directory.suffix == '.exit':
            statuses.append(dict(case=directory.stem, exit_code=int(directory.read_text())))
    for file in sorted((run/'gpu_telemetry').glob('*.csv')):
        with file.open(newline='') as handle:
            gpu_rows.extend(dict(case=file.stem, **row) for row in csv.DictReader(handle, skipinitialspace=True))
    for file in sorted(run.glob('*/**/trace.jsonl')):
        case = file.parent.name
        if exit_code(run, case) != 0:
            continue
        records = read_jsonl(file)
        if records[-1]['kind'] != 'summary':
            continue
        identity = records[0]
        batches = [r for r in records if r['kind'] == 'batch']
        windows = [r for r in records if r['kind'] == 'window']
        native = identity['native_sha256']
        meta = dict(case=case, dataset=identity['dataset'], stage=None, device=identity['device'],
                    runtime=identity['commit'], native_sha256=native, native_threads=identity['native_threads'],
                    exit_code=0, **gpu_metrics(run, case))
        for r in batches:
            batch_rows.append(meta | dict(stage='train', batch_id=r['batch_id'], window=r['window_id'],
                                          events=r['event_count'], prefix=r['cumulative_history_size'],
                                          negatives=r['rcd_candidates'], vector_hash_groups=r['vector_hash_groups'],
                                          rss_mib=r['peak_rss_mib'], cuda_mib=r.get('peak_cuda_allocated_mib'),
                                          cpu_seconds=r.get('process_cpu_seconds'), **r['host_seconds']))
        for stage, group in train_groups(batches, identity['dataset']):
            wall = sum(r['host_seconds']['total_wall'] for r in group)
            events = sum(r['event_count'] for r in group)
            rows.append(meta | dict(stage=stage, wall_seconds=wall, event_count=events,
                                    events_per_second=events/wall, batches=len(group), batches_per_second=len(group)/wall,
                                    vector_hash_groups=sum(r['vector_hash_groups'] for r in group),
                                    rss_mib=max(r['peak_rss_mib'] for r in group),
                                    cuda_mib=max((r.get('peak_cuda_allocated_mib', 0) for r in group), default=0)))
        total = sum(r['wall_with_replay_seconds'] for r in windows)
        rows.append(meta | dict(stage='train_with_prefix', wall_seconds=total,
                                event_count=records[-1]['train_events'], replay_events=records[-1]['replay_events'],
                                batches=len(batches)))
        for trace in file.parent.glob('kineto_*.json'):
            kernel_data[case] = detailed_kernel(trace)
    for file in sorted(run.glob('*/**/result.json')):
        case = file.parent.name
        if exit_code(run, case) != 0:
            continue
        if case.startswith('cold-recheck-snapshot-'):
            # The original cold probe also printed its complete JSON receipt.
            # Preserve the raw file with its literal two-character newline.
            result = read_json(run/'logs'/f'{case}.log')
        else:
            result = read_json(file)
        completed[case] = result
        meta = dict(case=case, dataset=result.get('dataset'), runtime=result.get('runtime'),
                    device=result.get('device', 'cpu'), native_sha256=result.get('native_sha256'),
                    native_threads=result.get('native_threads'), exit_code=0, **gpu_metrics(run, case))
        if case.startswith('native-'):
            for record in result['rows']:
                for replicate, sample in enumerate(record['samples'], 1):
                    rows.append(meta | dict(stage='synthetic_rank', pool=record['pool'], native_threads=record['threads'],
                                            replicate=replicate, wall_seconds=sample['seconds'],
                                            vector_hash_groups=sample['vector_groups']))
        elif 'history_replay' in result:
            if (file.parent/'kineto.json').is_file():
                kernel_data[case] = detailed_kernel(file.parent/'kineto.json')
            events = sum(b['events'] for b in result['batches'])
            for stage, wall in result['timings'].items():
                include_events = stage in ('event_scoring', 'val_pure', 'val_with_replay', 'normal_proxy_cold',
                                           'freeze_cold', 'inference_warm_exported', 'train_replay')
                count = ((result['history_replay']['events'] if stage == 'train_replay' else events)
                         if include_events else None)
                rows.append(meta | dict(stage=stage, wall_seconds=wall,
                                        event_count=count, events_per_second=count/wall if count and wall else None,
                                        rss_mib=result['peak_rss_mib'], cuda_mib=result.get('cuda_allocated_mib'),
                                        cpu_seconds=result['cpu_seconds'].get(stage),
                                        checkpoint_sha256=result['plan']['checkpoint']['sha256'],
                                        source_id=result['plan']['source'],
                                        replay_events=result['history_replay']['events']+result['val_skipped_events']))
            for batch in result['batches']:
                batch_rows.append(meta | dict(stage='val', **batch))
        elif 'replay' in result and 'restores' not in result:
            wall = result['replay']['seconds']
            rows.append(meta | dict(stage='full_train_replay', wall_seconds=wall, event_count=result['replay']['events'],
                                    events_per_second=result['events_per_second'], rss_mib=result['peak_rss_mib'],
                                    cpu_seconds=result['cpu_seconds'], source_id=result['source_id']))
            rows.extend(meta | dict(stage=f'replay_{k}', wall_seconds=v) for k, v in result['stages'].items())
        elif 'restore_seconds' in result:
            equality[case] = dict(exact=result['exact'], payload_sha256=result['payload_sha256'])
            rows.append(meta | dict(stage='snapshot_fresh_process', wall_seconds=result['restore_seconds']))
        elif 'restores' in result:
            equality[case] = dict(exact=result['exact'], payload_sha256=result['payload_sha256'])
            rows.append(meta | dict(stage='snapshot_creation', wall_seconds=result['creation_seconds'], bytes=result['bytes']))
            rows.extend(meta | dict(stage=f"snapshot_{r['label']}", wall_seconds=r['total_seconds'])
                        for r in result['restores'])
    for dataset in ('THEIA_E3', 'THEIA_E5'):
        for stage in ('train_short', 'train_medium', 'train_long', 'train_large_pool', 'train_selected',
                      'train_with_prefix', 'full_train_replay', 'val_pure', 'event_scoring',
                      'inference_warm_exported', 'normal_proxy_cold', 'freeze_cold', 'freeze_reused_raw'):
            eligible = [r for r in rows if r['dataset'] == dataset and r['stage'] == stage]
            selection = [r for r in eligible if re.fullmatch(
                rf'(paired-(train|val)|replay)-{dataset}-v[23]-[ab]', r['case'])]
            quiet_val = [r for r in eligible if re.fullmatch(rf'quiet-val-{dataset}-v[23]-[ab]', r['case'])]
            if len(quiet_val) == 4:
                selection = quiet_val
            for version in (2, 3):
                if sum(f'-v{version}-' in row['case'] for row in selection) == 1:
                    retries = [r for r in eligible if r['case'] in (
                        f'recheck-train-{dataset}-v{version}-c', f'replay-{dataset}-v{version}-c')]
                    if not retries and stage.startswith('train_'):
                        retries = [r for r in eligible if r['case'] == f'train-{dataset}-v{version}-a']
                    selection.extend(retries)
            pair = [[r['wall_seconds'] for r in selection if f'-v{version}-' in r['case']] for version in (2, 3)]
            if any(len(v) != 2 for v in pair):
                effects.append(dict(dataset=dataset, stage=stage, verdict='INCOMPLETE_PAIR',
                                    v2_runs=len(pair[0]), v3_runs=len(pair[1])))
                continue
            a, b = pair
            speedup = median(a)/median(b)
            verdict = ('BOUNDED_SPEEDUP' if max(b) * 1.02 < min(a) else
                       'REGRESSION' if max(a) * 1.02 < min(b) else 'NO_CONCLUSIVE_SPEEDUP')
            effects.append(dict(dataset=dataset, stage=stage, v2_median=median(a), v3_median=median(b),
                                speedup=speedup, verdict=verdict, v2_a=a[0], v2_b=a[1], v3_a=b[0], v3_b=b[1],
                                cases=' '.join(r['case'] for r in selection)))
        baseline_exact = run/'numerical_equivalence'/f'paired-train-exact-{dataset}-v2-exact'/'trace.jsonl'
        for name in (f'paired-train-exact-{dataset}-v3-exact', f'variant-{dataset}-exact'):
            exact = run/'numerical_equivalence'/name/'trace.jsonl'
            if baseline_exact.is_file() and exact.is_file() and exit_code(run, name)==0:
                equality[name] = exact_train(baseline_exact, exact)
        a, b = (completed.get(f'replay-{dataset}-v{v}-exact') for v in (2, 3))
        if a and b:
            equality[f'replay-{dataset}'] = {key: a[key]==b[key] for key in
                                             ('source_id', 'boundary', 'next_score', 'after_next')}
        sys.path.append(str(args.audit_tree/'scripts'))
        from summarize_nta_val_inference_benchmark import compare
        for series in ('paired', 'quiet', 'parallel'):
            for repeat in ('a', 'b'):
                v2_series = 'quiet' if series == 'parallel' else series
                a = run/'benchmarks'/f'{v2_series}-val-{dataset}-v2-{repeat}'
                b = run/'benchmarks'/f'{series}-val-{dataset}-v3-{repeat}'
                if series == 'parallel' and b.name not in completed:
                    b = run/'benchmarks'/f'parallel-recheck-val-{dataset}-v3-{repeat}'
                if a.name in completed and b.name in completed:
                    try:
                        equality[f'{series}-val-{dataset}-{repeat}'] = compare(a, b)
                    except AssertionError as error:
                        equality[f'{series}-val-{dataset}-{repeat}'] = dict(exact=False, reason=str(error))
    native_cases = [completed.get(f'native-v{ver}') for ver in (2, 3)]
    if all(native_cases):
        digests = {}
        for case in native_cases:
            for item in case['rows']:
                digests.setdefault(item['pool'], set()).update(
                    sample['digest'] for sample in item['samples'])
        equality['native_synthetic'] = {size: len(hashes) == 1 for size, hashes in digests.items()}
    for name, table in (('BEFORE_AFTER_BENCHMARK.csv', rows), ('GPU_UTILIZATION_TIMESERIES.csv', gpu_rows),
                        ('BATCHES.csv', batch_rows), ('EXIT_CODES.csv', statuses), ('STAGE_SUMMARY.csv', effects)):
        write_csv(output/name, table)
    for name, value in (('NUMERICAL_RECEIPTS.json', equality), ('CUDA_PHASES.json', kernel_data)):
        (output/name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
