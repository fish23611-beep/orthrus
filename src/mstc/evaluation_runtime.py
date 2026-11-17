"""Optional evaluation telemetry. Wall scopes never synchronize CUDA implicitly."""
from collections import defaultdict
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import threading
import time

class RuntimeProbe:
    def __init__(self, output):
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.stream = (self.output / 'phases.jsonl').open('x', buffering=1024*1024)
        self.totals = defaultdict(float); self.stack = []; self.gc_start = {}; self.gc_seconds = defaultdict(float)
        self.origin = time.perf_counter(); self.stop = threading.Event(); self.thread = None
        gc.callbacks.append(self.gc_callback)

    def gc_callback(self, action, info):
        generation = info['generation']
        if action == 'start': self.gc_start[generation] = time.perf_counter()
        elif generation in self.gc_start:
            self.gc_seconds[generation] += time.perf_counter() - self.gc_start.pop(generation)

    def emit(self, kind, **values):
        self.stream.write(json.dumps(dict(kind=kind, wall_time=time.time(), elapsed=time.perf_counter()-self.origin, **values))+'\n')
        self.stream.flush()

    @contextmanager
    def phase(self, name, **metadata):
        frame = [time.perf_counter(), 0.]; self.stack.append(frame)
        try: yield
        finally:
            elapsed = time.perf_counter()-frame[0]; self.stack.pop()
            self.totals[name] += elapsed-frame[1]
            if self.stack: self.stack[-1][1] += elapsed
            if metadata: self.emit('phase', name=name, seconds=elapsed, **metadata)

    def wrap(self, obj, method, name):
        original = getattr(obj, method)
        def measured(*args, **kwargs):
            with self.phase(name): return original(*args, **kwargs)
        setattr(obj, method, measured)
        return original

    def start_monitor(self):
        def monitor():
            import subprocess
            path = self.output / 'resources.jsonl'
            with path.open('x') as handle:
                while not self.stop.is_set():
                    row = dict(wall_time=time.time(), elapsed=time.perf_counter()-self.origin)
                    for name in ('status','stat','io'):
                        row['self_'+name] = Path('/proc/self/'+name).read_text()
                    row['system_stat'] = Path('/proc/stat').read_text().splitlines()[0]
                    row['vmstat'] = {k:int(v) for k,v in (line.split() for line in Path('/proc/vmstat').read_text().splitlines()) if k in ('pswpin','pswpout','pgmajfault','pgfault')}
                    row['diskstats'] = Path('/proc/diskstats').read_text()
                    row['meminfo'] = Path('/proc/meminfo').read_text()
                    row['gc_seconds'] = dict(self.gc_seconds); row['gc_stats'] = gc.get_stats()
                    try:
                        result = subprocess.run(['nvidia-smi','-i','1','--query-gpu=uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
                        row['gpu'] = result.stdout.strip(); row['gpu_returncode'] = result.returncode
                    except (OSError,subprocess.TimeoutExpired) as exc: row['gpu_error'] = str(exc)
                    handle.write(json.dumps(row)+'\n'); handle.flush()
                    self.stop.wait(2.)
        self.thread = threading.Thread(target=monitor, daemon=True); self.thread.start()

    def close(self):
        global _ACTIVE
        if _ACTIVE is self:_ACTIVE=None
        self.stop.set()
        if self.thread: self.thread.join(timeout=3.)
        gc.callbacks.remove(self.gc_callback)
        self.emit('totals', exclusive_seconds=dict(self.totals), gc_seconds=dict(self.gc_seconds))
        self.stream.close()

_ACTIVE = None

def phase(name, **metadata):
    from contextlib import nullcontext
    return _ACTIVE.phase(name, **metadata) if _ACTIVE is not None else nullcontext()


def release_static_history(source):
    """Only after all scoring/export has completed; no model state is touched."""
    released = 0
    for name in ('_dense_history_parsed','_dense_history_raw'):
        cached = getattr(source,name,None)
        if cached is not None:
            released += cached[1]['bytes'];delattr(source,name)
    source.raw_cache.clear()
    gc.collect()
    # Release only this process's unused allocator cache after the last score.
    import sys
    torch=sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():torch.cuda.empty_cache()
    return released


def install(probe, pe, legacy):
    """Attach optional profiling to this private worker; preserve all original calls."""
    global _ACTIVE
    _ACTIVE = probe
    build = pe.build
    def measured_build(*args,**kwargs):
        source=args[0]
        probe.wrap(source,'rows','cpu_batch_prepare')
        probe.wrap(source,'_open','source_deserialize')
        with probe.phase('model_build'): model = build(*args,**kwargs)
        for obj,method,name in ((model.candidate_sampler,'prepare_batch','candidate_query'),
            (model.candidate_sampler,'commit_prepared','candidate_commit'),
            (model.encoder.neighbor_loader.history_store,'query','history_query'),
            (model.encoder,'commit_history','history_update'),
            (model.encoder,'_prepare_scale','cpu_feature_assembly'),
            (model.encoder,'encode_readonly','encoder_cpu_and_cuda_launch')):
            probe.wrap(obj,method,name)
        return model
    pe.build = measured_build
    mapped_history=pe.MappedHistory
    def measured_history(*args,**kwargs):
        with probe.phase('static_history_build',stage='initialization'):
            return mapped_history(*args,**kwargs)
    pe.MappedHistory=measured_history
    probe.wrap(pe,'replay','train_val_replay')
    probe.wrap(pe.HistoryCategories,'replay','category_replay')
    probe.wrap(legacy,'verify_inputs','input_identity_audit')
    probe.wrap(legacy,'check_frozen','frozen_identity_audit')
    probe.wrap(legacy,'training_identity','training_identity_audit')
    original = pe.score_batches
    def score(*args,**kwargs):
        import bisect
        source=args[1];headers=[h for h in source.active if h['split']=='test'];starts=[h['global_offset'] for h in headers]
        iterator=iter(original(*args,**kwargs));batches=events=0;latencies=[];window=None;window_start=None;window_events=0;block_start=time.perf_counter();block_events=0
        while True:
            started=time.perf_counter()
            try:chunk=next(iterator)
            except StopIteration:break
            index=headers[bisect.bisect_right(starts,chunk[0]['event_index'])-1]['index']
            if index!=window:
                if window is not None:probe.emit('window',window=window,events=window_events,seconds=started-window_start)
                window=index;window_start=started;window_events=0
            yield chunk
            elapsed=time.perf_counter()-started;latencies.append(elapsed);batches+=1;events+=len(chunk);window_events+=len(chunk);block_events+=len(chunk)
            if batches%100==0:
                import numpy as np
                probe.emit('batch_latency',batches=batches,events=events,window=window,p50=float(np.quantile(latencies,.5)),p95=float(np.quantile(latencies,.95)),p99=float(np.quantile(latencies,.99)),block_seconds=time.perf_counter()-block_start,block_events=block_events,interval_batches=len(latencies),thousand_boundary=batches%1000==0)
                latencies.clear();block_start=time.perf_counter();block_events=0
        if window is not None:probe.emit('window',window=window,events=window_events,seconds=time.perf_counter()-window_start)
    pe.score_batches = score
