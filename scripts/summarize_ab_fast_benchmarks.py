#!/usr/bin/env python3
"""Aggregate interleaved baseline/fast benchmark rounds into a comparison table."""
import argparse, json, statistics
from pathlib import Path


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.summary.read_text())
    grouped = {}
    for key, run in data.items():
        dataset, tag, _round = key.split('/')
        for case, rows in run['results'].items():
            for row in rows:
                grouped.setdefault((dataset, tag, case), []).append(row)
    table = {}
    cases = sorted({(d, c) for (d, t, c) in grouped})
    for dataset, case in cases:
        entry = {}
        for tag in ('baseline', 'fast'):
            rows = grouped[(dataset, tag, case)]
            latencies = [v for row in rows for v in row['batch_seconds']]
            events = sum(row['events'] for row in rows)
            seconds = sum(row['seconds'] for row in rows)
            entry[tag] = dict(
                samples=len(latencies),
                events_per_second=events / seconds,
                batches_per_second=len(latencies) / seconds,
                p50_seconds=percentile(latencies, 50),
                p95_seconds=percentile(latencies, 95),
                cpu_user_seconds_per_event=sum(row['cpu_user_seconds'] for row in rows) / events,
                cpu_system_seconds_per_event=sum(row['cpu_system_seconds'] for row in rows) / events,
                cpu_peak_rss_mib=max(row['cpu_peak_rss_kib'] for row in rows) / 1024,
                cpu_current_rss_mib=max(row['cpu_rss_kib'] for row in rows) / 1024,
                gpu_peak_allocated_mib=max(
                    (row['gpu_allocated'] or 0) for row in rows) / 2**20,
                gpu_peak_reserved_mib=max(
                    (row['gpu_reserved'] or 0) for row in rows) / 2**20,
                index_mib=max(row['index_bytes'] for row in rows) / 2**20,
                index_restore_seconds=max(row['index_restore_seconds'] for row in rows),
            )
            phases = {}
            phase_count = 0
            for row in rows:
                for phase_entry in row['phase_seconds']:
                    phase_count += 1
                    for phase, value in phase_entry.items():
                        phases[phase] = phases.get(phase, 0.0) + value
            entry[tag]['phase_seconds'] = {
                k: v / max(phase_count, 1) for k, v in phases.items()}
        entry['speedup_events_s'] = (entry['fast']['events_per_second']
                                     / entry['baseline']['events_per_second'])
        entry['speedup_p50'] = (entry['baseline']['p50_seconds']
                                / entry['fast']['p50_seconds'])
        table[f'{dataset}/{case}'] = entry
    util = {}
    for key, run in data.items():
        dataset, tag, rnd = key.split('/')
        util[f'{dataset}/{tag}/{rnd}'] = dict(
            gpu_util_mean=run['gpu_util_mean'], gpu_util_max=run['gpu_util_max'],
            wall_seconds=run['wall_seconds'])
    args.output.write_text(json.dumps({'cases': table, 'process_runs': util},
                                      ensure_ascii=False, indent=2))
    print(json.dumps(table, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
