"""Run the frozen normal VAL workload with per-batch host and stream accounting."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch
from time import perf_counter, thread_time, time_ns

import torch
from mstc import paired_experiment as paired
from mstc.native_sampler import backend

audit = Path(os.environ.get('NTA_VAL_AUDIT_TREE', '/tmp/orthrus-nta-val-infer-benchmark-20261118'))
sys.path.append(str(audit / 'scripts'))
import benchmark_nta_val_inference as protocol


def counters():
    r = resource.getrusage(resource.RUSAGE_THREAD)
    io = dict((k, int(v)) for k, v in
              (line.split(':') for line in Path('/proc/self/io').read_text().splitlines()))
    sched = list(map(int, Path('/proc/thread-self/schedstat').read_text().split()))
    return dict(cpu=thread_time(), runnable_wait_ns=sched[1], run_slices=sched[2],
                voluntary=r.ru_nvcsw, involuntary=r.ru_nivcsw, minor=r.ru_minflt, major=r.ru_majflt,
                read_bytes=io['read_bytes'], rchar=io['rchar'])


def main():
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    cuda = sys.argv[sys.argv.index('--device') + 1] == 'cuda'
    original = paired.score_nta_records
    synchronize = torch.cuda.synchronize
    native = backend()
    receipt = Path(native.__file__).with_name('_rcd_native.build.json')
    revision = paired.git_commit()
    if revision not in protocol.BINARIES:
        protocol.BINARIES[revision] = json.loads(receipt.read_text())['binary_sha256']
    rows = []
    def score(model, batch, history, device, scoring, *, strict=False):
        native_seconds = 0.0
        ranking = native.catalogue_select
        phases = {}
        detail = '--diagnostics' in sys.argv or os.environ.get('NTA_V31_SCORE_PHASES') == '1'

        def rank(*args, **kwargs):
            nonlocal native_seconds
            started = perf_counter()
            try:
                return ranking(*args, **kwargs)
            finally:
                native_seconds += perf_counter() - started

        def wrap(owner, attribute, label):
            upstream = getattr(owner, attribute)
            def measured(*args, **kwargs):
                start, cpu = perf_counter(), thread_time()
                try:
                    with torch.profiler.record_function('NTA31::'+label):
                        return upstream(*args, **kwargs)
                finally:
                    phase = phases.setdefault(label, [0, 0, 0])
                    phase[0] += perf_counter()-start
                    phase[1] += thread_time()-cpu
                    phase[2] += 1
            return patch.object(owner, attribute, measured)

        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if cuda else None
        before = counters()
        stamp, start = time_ns(), perf_counter()
        with ExitStack() as stack:
            stack.enter_context(patch.object(native, 'catalogue_select', rank))
            if detail:
                for owner, name, label in (
                    (history.source, '_open', 'mmap_open'),
                    (history, 'get_event_values', 'feature_gather'),
                    (model.encoder, '_scan_scale', 'history_scan'),
                    (model.encoder, 'encode_readonly', 'encode'),
                    (paired, 'stage_rcd_batch', 'stage_h2d'),
                    (model, 'forward', 'forward'),
                ):
                    stack.enter_context(wrap(owner, name, label))
            if events:
                events[0].record()
            result = original(model, batch, history, device, scoring, strict=strict)
            if events:
                events[1].record()
        rows.append(dict(event_first=int(batch.global_event_index[0]), events=batch.num_events,
                         started_ns=stamp, score_wall=perf_counter()-start, native_wall=native_seconds, phases=phases,
                         begin=counters(), before=before, cuda_events=events))
        return result

    def tracked_sync(*args, **kwargs):
        row = rows[-1] if rows and 'ended_ns' not in rows[-1] else None
        if row is None:
            return synchronize(*args, **kwargs)
        start = perf_counter()
        synchronize(*args, **kwargs)
        stop = perf_counter()
        after = counters()
        events = row.pop('cuda_events')
        row.update(sync_wall=stop-start, ended_ns=time_ns(),
                   cuda_stream_seconds=events[0].elapsed_time(events[1])/1000,
                   score_resources={k: row['begin'][k]-row['before'][k] for k in after},
                   sync_resources={k: after[k]-row['begin'][k] for k in after})
        del row['before'], row['begin']

    paired.score_nta_records = score
    if cuda:
        torch.cuda.synchronize = tracked_sync
    try:
        return protocol.main()
    finally:
        torch.cuda.synchronize = synchronize
        paired.score_nta_records = original
        for row in rows:
            row.pop('cuda_events', None)
        if output.exists():
            (output/'latency.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
