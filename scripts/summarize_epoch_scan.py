#!/usr/bin/env python3
"""Summarize epoch-scan profiler outputs into one JSON evidence file."""
import json
import statistics
import sys
from pathlib import Path


def summarize(path):
    summary = json.loads((Path(path) / 'summary.json').read_text())
    rows = summary['batch_rows']
    totals = sorted(row['wall_seconds'] for row in rows)
    prepares = [row['prepare_seconds'] or 0.0 for row in rows]
    forwards = [row['forward_without_prepare_seconds'] or 0.0 for row in rows]
    backwards = [row['backward_seconds'] for row in rows]
    events = sum(row['events'] for row in rows)
    return dict(
        dataset=summary['dataset'], epoch_batches=summary['epoch_batches'],
        sampled_batches=len(rows), sample_every=summary['sample_every'],
        total_seconds=sum(totals), mean_ms=1000 * sum(totals) / len(totals),
        median_ms=1000 * totals[len(totals) // 2],
        p10_ms=1000 * totals[int(0.1 * len(totals))],
        p90_ms=1000 * totals[int(0.9 * len(totals))], max_ms=1000 * totals[-1],
        prepare_share=sum(prepares) / sum(totals),
        prepare_mean_ms=1000 * statistics.mean(prepares),
        forward_mean_ms=1000 * statistics.mean(forwards),
        backward_mean_ms=1000 * statistics.mean(backwards),
        events_per_second=events / sum(totals),
        peak_cuda_allocated_bytes=summary['peak_cuda_allocated_bytes'],
        replay_seconds=summary['replay_seconds'],
        replay_batches=summary['replay_batches'],
        per_batch=[dict(index=row['batch_index'], ms=1000 * row['wall_seconds'],
                        prepare_ms=1000 * (row['prepare_seconds'] or 0.0))
                   for row in rows])


def main():
    output = Path(sys.argv[1])
    result = {}
    for path in sys.argv[2:]:
        result[Path(path).name] = summarize(path)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for name, item in result.items():
        printable = {key: (round(value, 1) if isinstance(value, float) else value)
                     for key, value in item.items() if key != 'per_batch'}
        print(name, json.dumps(printable, ensure_ascii=False))
        print('  sampled ms:', [round(row['ms']) for row in item['per_batch']])


if __name__ == '__main__':
    main()
