#!/usr/bin/env python3
"""Summarize the first and last deciles of an existing NTA TRAIN profile."""
import argparse
import csv
import json
from pathlib import Path


PHASES = (
    'forward', 'backward', 'adam', 'T_neighbor_sample', 'history_store.query',
    'rcd.native_query', 'rcd.candidate_seconds', 'rcd.candidate_encoder_seconds',
    'rcd.positive_encoder_seconds', 'history_projection.short',
    'history_projection.medium', 'history_projection.long', 'loss_read_wait',
    'scan_scale.short.full_data_query', 'scan_scale.medium.full_data_query',
    'scan_scale.long.full_data_query',
)
COUNTERS = ('rcd_candidates', 'query_nodes', 'history_valid_slots',
            'short_graph_edges', 'medium_graph_edges', 'long_graph_edges')


def summarize(rows):
    def total(selected, key):
        return sum(float(row[key] or 0) for row in selected)

    sampled = [row for row in rows if row['detail_sampled'].lower() in ('1', 'true')]
    events = int(total(rows, 'event_count'))
    seconds = total(rows, 'total_seconds')
    sampled_events = int(total(sampled, 'event_count'))
    return dict(batches=len(rows), events=events, seconds=seconds, events_s=events / seconds,
                first_batch=int(rows[0]['batch_index']), last_batch=int(rows[-1]['batch_index']),
                detail_batches=[int(row['batch_index']) for row in sampled], detail_events=sampled_events,
                initial_history_size=int(rows[0]['cumulative_history_size']),
                final_history_size=int(rows[-1]['cumulative_history_size']),
                detail_ms_per_1000_events={
                    name: total(sampled, 'time.training.' + name) * 1e6 / sampled_events
                    for name in PHASES} if sampled_events else {},
                detail_counts_per_event={
                    name: total(sampled, name) / sampled_events for name in COUNTERS
                } if sampled_events else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('perf_batches_csv', type=Path)
    args = parser.parse_args()
    with args.perf_batches_csv.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    size = len(rows) // 10
    if not size:
        raise ValueError('At least 10 TRAIN batches are needed')
    print(json.dumps(dict(early=summarize(rows[:size]), late=summarize(rows[-size:])), indent=2))


if __name__ == '__main__':
    main()
