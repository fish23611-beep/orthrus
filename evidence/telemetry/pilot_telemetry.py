"""在冻结生产入口外采集批、窗口与缓存遥测。"""
from collections import Counter, OrderedDict
from functools import wraps
import os
import json
from pathlib import Path
import resource
from time import perf_counter, process_time, thread_time, time
import weakref

import torch

from model import MSTCRCDOrthrus
from mstc.paired_data import MappedHistory, PairedWindowSource
from runtime.runtime_profiler import RuntimeProfiler


class CacheProbe(OrderedDict):
    def __init__(self, source, counters):
        super().__init__(source)
        self.counters = counters

    def pop(self, key, default=None):
        result = super().pop(key, default)
        self.counters['miss' if result is None else 'hit'] += 1
        return result

    def popitem(self, last=True):
        result = super().popitem(last)
        self.counters['evict'] += 1
        return result


def install(folder, trace_batches, progress, period=100):
    folder = Path(folder)
    history_refs = weakref.WeakSet()
    source_sizes = weakref.WeakKeyDictionary()
    counters = {name: Counter(hit=0,miss=0,evict=0) for name in ('history','rows','source')}
    original_source = PairedWindowSource.__init__
    original_history = MappedHistory.__init__
    original_forward = MSTCRCDOrthrus.forward
    original_batches = RuntimeProfiler.profile_batches
    active_result = None

    def emit(name, row):
        with (folder/name).open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')

    @wraps(original_source)
    def source_init(self, *args, **kwargs):
        original_source(self,*args,**kwargs)
        self.raw_cache = CacheProbe(self.raw_cache,counters['source'])
        source_sizes[self] = {h['path']: Path(h['path']).stat().st_size for h in self.active}

    @wraps(original_history)
    def history_init(self, *args, **kwargs):
        original_history(self,*args,**kwargs)
        self._row_cache=CacheProbe(self._row_cache,counters['rows'])
        self._mapped_windows=CacheProbe(self._mapped_windows,counters['history'])
        history_refs.add(self)

    @wraps(original_forward)
    def forward(self, *args, **kwargs):
        nonlocal active_result
        output = original_forward(self,*args,**kwargs)
        if self.training and active_result is not None:
            active_result.update((k,v) for k,v in output.get('rcd_diagnostics', {}).items() if k.endswith('_seconds'))
        return output

    def health():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result = dict(rss_peak_kib=usage.ru_maxrss,
                      faults_major=usage.ru_majflt, faults_minor=usage.ru_minflt,
                      main_cpu_s=thread_time(), process_cpu_s=process_time(),
                      history_bytes=sum(h._mapped_bytes for h in history_refs),
                      history_windows=sum(len(h._mapped_windows) for h in history_refs),
                      request_bytes=sum(h._row_cache_bytes for h in history_refs),
                      requests=sum(len(h._row_cache) for h in history_refs),
                      source_bytes=sum(sizes[k] for s,sizes in source_sizes.items() for k in s.raw_cache),
                      source_windows=sum(len(s.raw_cache) for s in source_sizes),
                      counters={k:dict(v) for k,v in counters.items()})
        try:
            status = Path('/proc/self/status').read_text().splitlines()
            _, runqueue_ns, _ = Path('/proc/self/schedstat').read_text().split()
            io = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
            result.update(rss_kib=next(int(line.split()[1]) for line in status if line.startswith('VmRSS:')),
                          main_runnable_wait_s=int(runqueue_ns)/1e9,
                          io_read_bytes=int(io['read_bytes']), io_write_bytes=int(io['write_bytes']))
        except (OSError, KeyError, ValueError, StopIteration) as error:
            result['proc_sample_error'] = str(error)
        if torch.cuda.is_initialized():
            result.update(vram_allocated_bytes=torch.cuda.memory_allocated(),
                          vram_reserved_bytes=torch.cuda.memory_reserved(),
                          vram_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          vram_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return result

    def boundary(name, group, state, batch, number, started):
        end=perf_counter()
        n=group['events']
        baseline=state['baseline']
        output=dict(epoch=progress()['epoch'], group=group, last_window=int(batch.source_window), last_batch=number,
                    last_event=int(batch.global_event_index[-1]), unix=time(), first_batch=state['first_batch'],
                    wall_seconds=end-started, events_per_second=n/(end-started), resources=baseline)
        latest=health()
        previous=baseline
        output['resources']=latest
        output['resource_delta']={k:latest[k]-previous[k] for k in
                                  ('main_cpu_s','process_cpu_s','main_runnable_wait_s','io_read_bytes','io_write_bytes',
                                   'faults_major','faults_minor') if k in latest and k in previous}
        if 'main_runnable_wait_s' in output['resource_delta']:
            output['main_offcpu_estimate_s']=max(0., output['wall_seconds'] - output['resource_delta']['main_cpu_s']
                                                  - output['resource_delta']['main_runnable_wait_s'])
        output['cache_delta']={k:{n:latest['counters'][k][n]-prior[n] for n in prior}
                               for k,prior in previous['counters'].items()}
        emit(name,output)
        group.clear()
        state.update(first_batch=number+1, baseline=latest)

    @wraps(original_batches)
    def monitored_batches(self, batches, **kwargs):
        nonlocal active_result
        iterator = original_batches(self, batches, **kwargs)
        if progress().get('model') != 'M1':
            yield from iterator
            return
        block, window = Counter(), Counter()
        base = health()
        epoch = progress()['epoch']
        first = progress()['batch'] + 1
        final_event = progress()['selected_normal_events']['train']
        state_block = dict(first_batch=first,baseline=base)
        state_window = dict(first_batch=first,baseline=base)
        for number, (batch, token) in enumerate(iterator, first):
            start = token[0].started
            if not block:
                block_start=start
            if not window:
                window_start=start
            trace=None
            if epoch == 1 and number in trace_batches and torch.cuda.is_initialized():
                trace=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA])
                trace.start()
            active_result={}
            try:
                yield batch,token
            finally:
                if trace is not None:
                    trace.stop()
            if trace is not None:
                export=perf_counter()
                target=folder/f'kineto-{number:06d}.json'
                trace.export_chrome_trace(str(target))
                emit('traces.jsonl',dict(batch=number, export_s=perf_counter()-export, file=target.name))
            for group in (block,window):
                group.update(active_result)
                group.update(events=batch.num_events,batches=1,input_s=batch.input_read_parse_seconds)
            active_result=None
            if number==1:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                emit('first-train-step.jsonl',dict(epoch=epoch, batch=number, events=batch.num_events,
                     last_event=int(batch.global_event_index[-1]),unix=time(),resources=health()))
            last=int(batch.global_event_index[-1])+1==final_event
            close_block=number % period == 0 or last
            close_window=bool(batch.source_window_last)
            if (close_block or close_window) and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            if close_block:
                boundary('blocks.jsonl',block,state_block,batch,number,block_start)
            if close_window:
                boundary('windows.jsonl',window,state_window,batch,number,window_start)

    PairedWindowSource.__init__=source_init
    MappedHistory.__init__=history_init
    MSTCRCDOrthrus.forward=forward
    RuntimeProfiler.profile_batches=monitored_batches
    emit('telemetry.jsonl',dict(pid=os.getpid(), period=period, trace_batches=list(trace_batches),
                               stage='ARMED',unix=time()))
