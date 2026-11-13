#!/usr/bin/env python3
"""有界真实 TRAIN 对照；只读取正常数据，计时与剖析/等价取证分离。"""
import argparse
import atexit
import cProfile
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import pstats
import resource
import statistics
import subprocess
import sys
from time import perf_counter, time_ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--replay-batches', type=int, default=32)
    p.add_argument('--warmup', type=int, default=4)
    p.add_argument('--batches', type=int, default=12)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--trace', action='store_true')
    args = p.parse_args()
    if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1':
        raise PermissionError('GPU_EXECUTION_AUTHORIZATION required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('physical GPU mapping mismatch')
    sys.path[:0] = [str(args.repo/'src'), str(args.repo)]
    import torch
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import config_for, build, parameter_digests
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    probe = torch.empty(1, device=device)
    del probe
    torch.cuda.reset_peak_memory_stats(device)
    args.output.mkdir(parents=True, exist_ok=False)
    monitors = []
    for filename,query in [('gpu_samples.csv','--query-gpu=timestamp,index,utilization.gpu,memory.used'),
                           ('gpu_process_samples.csv','--query-compute-apps=timestamp,gpu_uuid,pid,used_gpu_memory')]:
        handle=(args.output/filename).open('w')
        process=subprocess.Popen(['nvidia-smi','-i',str(args.gpu),query,'--format=csv','-lms','200'],stdout=handle,stderr=subprocess.STDOUT)
        monitors.append((process,handle))
    def stop_monitors():
        for process,handle in monitors:
            process.terminate(); process.wait(timeout=10); handle.close()
    atexit.register(stop_monitors)
    source = PairedWindowSource(args.dataset)
    nodes = source.nodes()
    report = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  environment=dict(torch=torch.__version__, python=sys.version, host=os.uname().nodename),
                  source_identity=source.identity(), inventory=source.inventory(), models={})

    def digest(value):
        h = hashlib.sha256()
        def add(v):
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().contiguous()
                h.update(str((v.dtype, tuple(v.shape))).encode()); h.update(v.numpy().tobytes())
            elif isinstance(v, dict):
                for k in sorted(v):
                    h.update(str(k).encode()); add(v[k])
            elif isinstance(v, (tuple, list)):
                for x in v: add(x)
            else: h.update(str(v).encode())
        add(value)
        return h.hexdigest()

    for name in ('A', 'B'):
        cfg = config_for(args.dataset, args.output/name, name, 6, 0)
        trials, traces = [], []
        for rep in range(args.repeats + (0 if args.trace else 1)):
            diagnostic = not args.trace and rep == args.repeats
            model = build(source, cfg, device, nodes)
            initial = parameter_digests(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                                         weight_decay=cfg.detection.gnn_training.weight_decay)
            full = MappedHistory(source, cfg)
            model.reset_state(); model.train()
            batches = iter(source.batches('train', cfg))
            for batch in itertools.islice(batches, args.replay_batches):
                if hasattr(model, 'candidate_sampler'): model.candidate_sampler.observe_batch(batch)
                model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
            times, events, wall_intervals, components = [], [], [], defaultdict(float)
            discrete = []
            restores = []
            invocations = defaultdict(int)
            def wrap(obj, attr, label, capture=False, synchronize=False):
                original = getattr(obj, attr)
                restores.append((obj, attr, original))
                def measured(*a, **kw):
                    if synchronize: torch.cuda.synchronize()
                    start = perf_counter(); result = original(*a, **kw)
                    if synchronize: torch.cuda.synchronize()
                    components[label] += perf_counter()-start
                    if attr == 'encode_readonly':
                        components['positive_encoder' if invocations[label] % 2 == 0 else 'candidate_encoder'] += perf_counter()-start
                    invocations[label] += 1
                    if capture: discrete.append((label, digest(result)))
                    return result
                setattr(obj, attr, measured)
            if args.trace:
                loader = model.encoder.neighbor_loader
                # __call__ dispatch lives on the class; capture its sampling method below.
                original_call = type(loader).__call__
                def capture_loader(self, *a, **kw):
                    out = original_call(self, *a, **kw); discrete.append(('neighbors', digest(out))); return out
                type(loader).__call__ = capture_loader
                if hasattr(model, 'candidate_sampler'):
                    sampler = model.candidate_sampler
                    original_prepare = sampler.prepare_batch
                    def capture_candidates(*a, **kw):
                        out, pending = original_prepare(*a, **kw)
                        discrete.append(('candidates', digest([out.edge_index,out.mask,out.reasons,out.x_src,out.x_dst])))
                        return out, pending
                    sampler.prepare_batch = capture_candidates
            if diagnostic:
                wrap(full, 'get_event_values', 'historical_feature_lookup')
                wrap(source, 'rows', 'data_rows')
                wrap(model.encoder, '_scan_scale', 'scan_scale')
                wrap(model.encoder, '_encode_scale', 'subgraph_and_gnn')
                wrap(model.edge_decoder, 'loss', 'type_head_and_ce', synchronize=True)
                wrap(model.edge_decoder, 'logits', 'type_head', synchronize=True)
                wrap(model.edge_decoder, 'loss_fn', 'type_ce', synchronize=True)
                store = model.encoder.neighbor_loader.history_store
                wrap(store, 'query', 'history_query')
                wrap(type(model.encoder.neighbor_loader), '__call__', 'multiscale_sampler')
                wrap(model.encoder.shared_graph_encoder, 'forward', 'gnn_encoder', synchronize=True)
                wrap(model.encoder, 'encode_readonly', 'readonly_encoder', synchronize=True)
                if hasattr(model, 'candidate_sampler'):
                    wrap(model.candidate_sampler, 'prepare_batch', 'candidate_sampling')
                    wrap(model.rcd_head, 'forward', 'rcd_head', synchronize=True)
                    import mstc.rcd_loss as rcd_loss_module
                    wrap(rcd_loss_module, 'contrastive_loss', 'rcd_loss', synchronize=True)
                profiler = cProfile.Profile()
            for i in range(args.warmup + (4 if diagnostic else args.batches)):
                torch.cuda.synchronize(); wall_start = time_ns(); started = perf_counter()
                batch = next(batches)
                loaded = perf_counter()
                cpu_digest = digest({k: v for k, v in batch.items()}) if args.trace else None
                batch = batch.to(device); torch.cuda.synchronize()
                copied = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                if diagnostic and i == args.warmup:
                    components.clear()
                    profiler.enable()
                out = model(batch, full); torch.cuda.synchronize()
                forwarded = perf_counter()
                if not torch.isfinite(out['loss']): raise ValueError('nonfinite loss')
                out['loss'].backward(); torch.cuda.synchronize()
                backwarded = perf_counter()
                optimizer.step(); torch.cuda.synchronize()
                stopped = perf_counter()
                if i >= args.warmup:
                    times.append(stopped-started); events.append(batch.num_events)
                    wall_intervals.append([wall_start,time_ns()])
                    for k, t in [('data_loading',loaded-started), ('h2d',copied-loaded),
                                 ('forward',forwarded-copied),('backward',backwarded-forwarded),
                                 ('optimizer',stopped-backwarded)]: components[k] += t
                if args.trace:
                    traces.append(dict(batch=cpu_digest,discrete=list(discrete),
                        history=digest(model.encoder.history_state_dict()),
                        candidate_state=digest(model.candidate_sampler.nodes) if name=='B' else None,
                        losses={k:v.detach().cpu() for k,v in out.items() if k in ('loss','loss_type','loss_rcd')},
                        gradients={k:v.grad.detach().cpu().clone() for k,v in model.named_parameters() if v.grad is not None},
                        parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))
                    discrete.clear()
            if diagnostic:
                profiler.disable()
                profiler.dump_stats(str(args.output/f'{name}.prof'))
                with (args.output/f'{name}_profile.txt').open('w') as handle:
                    pstats.Stats(profiler, stream=handle).sort_stats('cumtime').print_stats(60)
                report['models'].setdefault(name, dict(trials=trials, initial_parameters=initial))
                report['models'][name]['diagnostic_synchronized_seconds'] = dict(components)
                for obj, attr, original in reversed(restores):
                    setattr(obj, attr, original)
                from data_utils import save_training_checkpoint
                from mstc.paired_experiment import write_json
                checkpoint = args.output/name/'diagnostic_checkpoint'
                checkpoint.mkdir(parents=True)
                started = perf_counter()
                save_training_checkpoint(model,optimizer,1,str(checkpoint),cfg=cfg)
                checkpoint_seconds = perf_counter()-started
                started = perf_counter()
                write_json(args.output/f'{name}_diagnostic_status.json',dict(stage='BENCHMARK',test_read=False))
                with (args.output/f'{name}_diagnostic_progress.jsonl').open('a') as handle:
                    handle.write(json.dumps(dict(stage='BENCHMARK',test_read=False))+'\n')
                report['models'][name]['io_seconds'] = dict(checkpoint=checkpoint_seconds,status_and_progress=perf_counter()-started)
            else:
                trials.append(dict(batch_seconds=times, median_batch_seconds=statistics.median(times),
                    wall_intervals_ns=wall_intervals,
                    events=sum(events), seconds=sum(times), events_per_second=sum(events)/sum(times),
                    components=dict(components), peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(), cpu_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    cpu_rss_kib=int(next(line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:')).split()[1]),
                    gpu_sample=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),
                        '--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()))
                report['models'][name] = dict(trials=trials, initial_parameters=initial)
            if args.trace:
                type(loader).__call__ = original_call
                from data_utils import save_training_checkpoint, load_training_checkpoint
                checkpoint = args.output/name/'checkpoint'; checkpoint.mkdir(parents=True)
                save_training_checkpoint(model,optimizer,1,str(checkpoint),cfg=cfg)
                before = parameter_digests(model)
                load_training_checkpoint(model,str(checkpoint/'checkpoint.pt'),optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
                assert parameter_digests(model) == before
                torch.save(traces,args.output/f'{name}_trace.pt')
                report['models'][name]['checkpoint_restore_parameters_equal'] = True
            del model, optimizer, out, full
            torch.cuda.empty_cache()
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(dict(model=name,events_per_second=[t['events_per_second'] for t in trials])),flush=True)


if __name__ == '__main__':
    main()
