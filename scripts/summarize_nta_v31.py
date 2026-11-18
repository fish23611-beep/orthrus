"""Join V3.1 measurements and compare frozen event/state digests."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys

from summarize_nta_runtime_v3 import detailed_kernel, exact_train, read_json, read_jsonl, write_csv


def gpu_utilization(path):
    if not path.is_file():
        return {}
    with path.open() as handle:
        values = [int(column.split()[0]) for row in csv.DictReader(handle, skipinitialspace=True)
                  if (column := row.get('utilization.gpu [%]', '')) and column.split()[0].isdigit()]
    if not values:
        return {}
    return dict(gpu_samples=len(values), gpu_zero_fraction=values.count(0)/len(values),
                gpu_mean=sum(values)/len(values))


def trace_metrics(path):
    result = detailed_kernel(path)
    trace = read_json(path)['traceEvents']
    runtimes = [e for e in trace if e.get('cat') == 'cuda_runtime' and 'dur' in e]
    launch = {e.get('args', {}).get('correlation'): e for e in runtimes if e['name'].startswith('cudaLaunch')}
    gaps = [e['ts'] - command['ts'] for e in trace if e.get('cat') == 'kernel' and
            (command := launch.get(e.get('args', {}).get('correlation')))]
    synchronizations = Counter()
    for e in runtimes:
        if 'Synchronize' in e['name'] or 'Memcpy' in e['name']:
            synchronizations[e['name']] += e['dur']/1e6
    copies = {}
    for event in trace:
        if event.get('cat') != 'gpu_memcpy' or 'dur' not in event:
            continue
        direction = event['name'].split()[1]
        item = copies.setdefault(direction, dict(count=0, seconds=0, bytes=0))
        item['count'] += 1
        item['seconds'] += event['dur']/1e6
        item['bytes'] += event.get('args', {}).get('bytes', 0)
    result.update(copies=copies, launch_queue_median_seconds=median(gaps)/1e6 if gaps else None,
                  launch_queue_max_seconds=max(gaps)/1e6 if gaps else None,
                  runtime_calls_seconds=dict(synchronizations))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run, dest = args.run, args.output
    dest.mkdir(parents=True)
    paths, receipts, exact, kernels = {}, {}, {}, {}
    scored, batches = [], []
    host = {}
    host_path = run/'evidence'/'host-samples.csv'
    if host_path.is_file():
        with host_path.open() as f:
            for r in csv.DictReader(f):
                host.setdefault(r['case'], []).append(r)
    memory = []
    for name, rows in host.items():
        memory.append(dict(case=name, samples=len(rows),
            peak_anon_kib=max(int(x['anon_kib']) for x in rows), peak_file_kib=max(int(x['file_kib']) for x in rows),
            peak_rss_kib=max(int(x['rss_kib']) for x in rows), peak_threads=max(int(x['threads']) for x in rows),
            blocked_samples=sum(x['state']=='D' for x in rows)))
    for f in sorted((run/'progress').glob('*/exit')):
        name = f.parent.name
        code = receipts[name] = int(f.read_text())
        if code:
            continue
        folder = next((run/k/name for k in ('benchmarks','numerical_equivalence','profiler')
                       if (run/k/name).is_dir()), None)
        if not folder:
            continue
        paths[name.rsplit('-',1)[0]] = folder
        trace = next(iter(folder.glob('kineto*.json')), None)
        if trace:
            kernels[name] = trace_metrics(trace)
        gpu = gpu_utilization(run/'gpu_telemetry'/f'{name}.csv')
        if (folder/'result.json').exists():
            result = read_json(folder/'result.json')
            resources = read_json(folder/'latency.json')
            if len(resources) != len(result['batches']):
                raise ValueError(f'incomplete score trace: {name}')
            for probe, batch in zip(resources, result['batches']):
                assert probe['event_first']==batch['event_first']
                hits = [r for r in host.get(name, ()) if probe['started_ns'] <= int(r['timestamp_ns']) <= probe['ended_ns']]
                waits = Counter(r['wchan'] for r in hits if r['state'] != 'R')
                kernel = kernels.get(name, {}) if batch['kineto'] else {}
                scored.append(dict(case=name, dataset=result['dataset'], revision=result['runtime'],
                    native_sha256=result['native_sha256'], threads=result['native_threads'],
                    window=batch['window'], event_first=batch['event_first'], events=batch['events'],
                    wall=batch['score_wall'], score_wall=probe['score_wall'], cpu=probe['score_resources']['cpu'],
                    explicit_sync=probe['sync_wall'], stream_interval=probe['cuda_stream_seconds'],
                    kernel_seconds=kernel.get('kernel_union_seconds'), native_wall=probe['native_wall'],
                    encoder_wall=batch['encoder_seconds'], read_bytes=probe['score_resources']['read_bytes'],
                    minor_faults=probe['score_resources']['minor'], major_faults=probe['score_resources']['major'],
                    voluntary=probe['score_resources']['voluntary'], involuntary=probe['score_resources']['involuntary'],
                    runnable_wait=probe['score_resources']['runnable_wait_ns']/1e9,
                    host_samples=len(hits), blocked_channels=json.dumps(waits), phases=json.dumps(probe.get('phases', {})), **gpu))
        elif (folder/'trace.jsonl').exists():
            rows = read_jsonl(folder/'trace.jsonl')
            assert rows[-1]['kind'] == 'summary', name
            meta = rows[0]
            for row in rows:
                if row['kind']=='batch':
                    batches.append(dict(case=name, dataset=meta['dataset'], revision=meta['commit'],
                        native_sha256=meta['native_sha256'], threads=meta['native_threads'], step=row['batch_id'],
                        prefix=row['cumulative_history_size'], events=row['event_count'],
                        rss_mib=row['peak_rss_mib'], vram_mib=row['peak_cuda_allocated_mib'],
                        hash_groups=row['vector_hash_groups'], kernel_seconds=kernels.get(name,{}).get('kernel_union_seconds')
                        if row.get('cuda_kernel_count') else None, **row['host_seconds'], **gpu))
    sys.path.append('/tmp/orthrus-nta-val-infer-benchmark-20261118/scripts')
    from summarize_nta_val_inference_benchmark import compare

    for ds in ('THEIA_E3','THEIA_E5'):
        ref = paths.get(f'train-ref-{ds}')
        normal = paths.get(f'val-{ds}-t1')
        for t in (1,2,4,8):
            key = f'train-{ds}-t{t}'
            other = paths.get(key)
            if ref and other:
                exact[key] = exact_train(ref/'trace.jsonl', other/'trace.jsonl')
            key = f'val-{ds}-t{t}'
            other = paths.get(key)
            if normal and other:
                exact[key] = compare(normal, other)
        frozen = paths.get('pair-1-v3') if ds.endswith('E3') else paths.get('v3-reference-THEIA_E5')
        if normal and frozen:
            exact[f'v3-to-v31-{ds}'] = compare(frozen, normal)
    for i in range(1,6):
        a, b = (paths.get(f'pair-{i}-v{v}') for v in (2,3))
        if a and b:
            exact[f'pair-{i}'] = compare(a,b)
        trace_a, trace_b = (paths.get(f'trace-pair-{i}-v{v}') for v in (2,3))
        if trace_a and trace_b:
            exact[f'trace-pair-{i}'] = compare(trace_a, trace_b)
    for f in sorted((run/'progress').glob('*.exit')):
        receipts[f.stem] = int(f.read_text())
    for name, rows in (('E3_E5_TRAIN_LONG_HISTORY_BENCHMARK.csv',batches),
                       ('VAL_INFERENCE_PAIRED_BENCHMARK.csv',scored),('MEMORY_SAMPLES.csv',memory)):
        write_csv(dest/name, rows)
    for name, obj in (('NUMERICAL_RECEIPTS.json',exact),('KERNEL_RECEIPTS.json',kernels),('EXIT_CODES.json',receipts)):
        (dest/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
