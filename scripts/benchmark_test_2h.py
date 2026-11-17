#!/usr/bin/env python3
"""Bounded, label-blind TEST benchmark; never a complete formal evaluation."""
import argparse
import cProfile
from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import pstats
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], default='THEIA_E5')
    p.add_argument('--start-window', type=int, default=0)
    p.add_argument('--windows', type=int, default=3)
    p.add_argument('--max-batches', type=int, default=0)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--sampler-trials', action='store_true')
    p.add_argument('--warm-repeat', action='store_true')
    p.add_argument('--golden', action='store_true')
    a = p.parse_args()
    if not 1 <= a.windows <= 10 or a.start_window < 0 or a.max_batches < 0:
        raise ValueError('bounded benchmark only')
    a.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    if a.golden:
        import subprocess,types
        for leaf in ('native_sampler','paired_data'):
            name='mstc.'+leaf;module=types.ModuleType(name);sys.modules[name]=module
            code=subprocess.check_output(['git','show','e1620245ece27cf0f2edf0cc9873d13068123498:src/mstc/'+leaf+'.py'],cwd=ROOT,text=True)
            exec(compile(code,'golden_e162024/'+leaf+'.py','exec'),module.__dict__)
    import torch
    import numpy as np
    from mstc.paired_data import PairedWindowSource, MappedHistory, sha256
    from mstc import paired_experiment as px, paired_evaluation as pe
    from data_utils import load_training_checkpoint
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old = Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116')/f'E{a.dataset[-1]}_TEST_B_seed0_v1'
    frozen = json.loads((old/'frozen_evaluation.json').read_text())
    profile = frozen['profiles']['B']
    cfg = px.config_for(a.dataset, a.output/'config', 'B', 6)
    px.validate_config(cfg, 'B')
    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            if 'Ground_Truth' in path or 'ground_truth_nodes.pkl' in path:
                raise PermissionError('labels forbidden in performance benchmark')
    sys.addaudithook(guard)
    source = PairedWindowSource(a.dataset)
    assert source.identity() == frozen['source_identity']
    source.open_test(frozen)
    headers = [h for h in source.active if h['split'] == 'test']
    selected = headers[a.start_window:a.start_window+a.windows]
    if len(selected) != a.windows or len(selected) == len(headers):
        raise ValueError('invalid bounded window selection')
    (a.output/'window_inventory.json').write_text(json.dumps(headers, indent=2))
    nodes = source.nodes()
    device = torch.device('cuda:0')
    model = px.build(source, cfg, device, nodes)
    assert sha256(profile['checkpoint']['path']) == profile['checkpoint']['sha256']
    load_training_checkpoint(model, profile['checkpoint']['path'], restore_rng=False, map_location='cpu')
    model.eval()
    replay = px.replay(model, source, cfg, ('train','val'))
    print(json.dumps(dict(stage='replay_done', **replay)), flush=True)
    tracker = pe.HistoryCategories()
    tick = perf_counter(); tracker.replay(source, cfg); tracker_seconds = perf_counter()-tick
    # Scores do not mutate history beyond these exact two commits. Prefix
    # fast replay is separately checked against score+commit by regression.
    prefix_events = 0
    tick = perf_counter()
    for h in headers[:a.start_window]:
        for left in range(0, h['events'], 512):
            b = source.rows(h, slice(left, min(left+512, h['events'])), cfg)
            b.edge_index = torch.stack((b.src, b.dst))
            model.candidate_sampler.observe_batch(b)
            model.encoder.commit_history(b.edge_index, b.t, b.global_event_index)
            for s,r,d in zip(b.src.tolist(), b.edge_type_index.tolist(), b.dst.tolist()):
                tracker.observe(s,r,d)
            prefix_events += b.num_events
    prefix_seconds = perf_counter()-tick
    tick = perf_counter(); full = MappedHistory(source, cfg); history_build = perf_counter()-tick
    print(json.dumps(dict(stage='history_ready', receipt=full.dense_receipt)), flush=True)
    assert sha256(profile['calibrator']) == profile['calibrator_sha256']
    tick = perf_counter()
    with open(profile['calibrator'], 'rb') as f: calibration = pickle.load(f)
    calibration_load = perf_counter()-tick
    model.candidate_sampler.verify_native_catalogue()
    initialization = perf_counter()-started
    times = defaultdict(list)
    current = defaultdict(float)
    stack = []
    @contextmanager
    def phase(name):
        frame = [perf_counter(), 0.]
        stack.append(frame)
        with torch.profiler.record_function('TEST2H::'+name):
            yield
        elapsed = perf_counter()-frame[0]
        stack.pop()
        current[name] += elapsed-frame[1]
        current[name+'.inclusive'] += elapsed
        if stack: stack[-1][1] += elapsed
    def wrap(obj, name, category):
        original = getattr(obj, name)
        def wrapped(*args, **kw):
            with phase(category): return original(*args, **kw)
        setattr(obj, name, wrapped)
    wrap(source, '_open', '01_deserialize')
    wrap(source, 'rows', '02_batch_prepare')
    wrap(model.candidate_sampler, 'prepare_batch', '04_rcd_sampling')
    wrap(model.candidate_sampler, 'commit_prepared', '12_catalogue_commit')
    loader = model.encoder.neighbor_loader
    wrap(loader.history_store, 'query', '03_history_query')
    wrap(loader, '_sample_scale_vectorized', '04_neighbor_sampling')
    wrap(model.encoder, '_scan_scale', '05_graph_scan')
    wrap(model.encoder, '_prepare_scale', '05_feature_assembly')
    wrap(full, 'get_event_values', '05_feature_index')
    wrap(model.encoder, '_encode_scale', '07_gnn_forward')
    wrap(model.encoder, 'encode_readonly', '07_encoder_other')
    wrap(model.encoder, 'commit_history', '12_history_update')
    wrap(model.edge_decoder, 'loss', '08_type_loss')
    if a.profile:
        # Private profiling process only. Attribute transfers inside encoder /
        # sampler as well as the outer batch copies, preserving original calls.
        tensor_to,tensor_cpu,tensor_item=torch.Tensor.to,torch.Tensor.cpu,torch.Tensor.item
        def traced_to(value,*args,**kw):
            target=kw.get('device')
            if target is None and args:
                if isinstance(args[0],(str,torch.device)):target=args[0]
                elif isinstance(args[0],torch.Tensor):target=args[0].device
            if target is not None:
                target=torch.device(target)
                if value.device.type=='cpu' and target.type=='cuda':
                    with phase('06_h2d'):return tensor_to(value,*args,**kw)
                if value.device.type=='cuda' and target.type=='cpu':
                    with phase('09_d2h'):return tensor_to(value,*args,**kw)
            return tensor_to(value,*args,**kw)
        def traced_cpu(value,*args,**kw):
            if value.device.type=='cuda':
                with phase('09_d2h'):return tensor_cpu(value,*args,**kw)
            return tensor_cpu(value,*args,**kw)
        def traced_item(value,*args,**kw):
            if value.device.type=='cuda':
                with phase('13_gpu_scalar_sync'):return tensor_item(value,*args,**kw)
            return tensor_item(value,*args,**kw)
        torch.Tensor.to=traced_to;torch.Tensor.cpu=traced_cpu;torch.Tensor.item=traced_item
    agg = pe.TopNodes(); diag = pe.Diagnostics()
    batches = events = 0
    digests = []
    windows = []; batch_metrics=[]
    torch.cuda.reset_peak_memory_stats()
    profiler = cProfile.Profile()
    stream = (a.output/'event_predictions.csv').open('x', newline='', buffering=1024*1024)
    writer = None
    scoring_start = perf_counter()
    for h in selected:
        window_start = perf_counter(); window_events = 0
        for left in range(0, h['events'], 512):
            if a.max_batches and batches >= a.max_batches: break
            current.clear(); batch_start = perf_counter()
            with phase('02_batch_prepare'):
                batch = source.rows(h, slice(left, min(left+512, h['events'])), cfg)
                batch.edge_index = torch.stack((batch.src, batch.dst))
            trace = a.profile and batches in (2,3,20,21)
            ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) if trace else __import__('contextlib').nullcontext()
            if a.profile and batches in (4,5,22,23): profiler.enable()
            with ctx as prof, torch.no_grad():
                with phase('06_h2d'):
                    batch = batch.to(device)
                with phase('07_model_other'):
                    out = model(batch, full, inference=True)
                with phase('09_d2h'):
                    out = {k:v.detach().cpu() for k,v in out.items() if isinstance(v, torch.Tensor)}
                    batch = batch.cpu()
                with phase('10_score_collection'):
                    records = px._score_records(batch, out, tracker)
                with phase('11_calibration_aggregation_csv'):
                    for record in calibration.iter_combined(records):
                        diag.add(record)
                        value = record['score_type_calibrated']
                        agg.add(record['srcnode'], record['dstnode'], value)
                        row = dict(record, score_mode='type', score_calibrated=value,
                                   relation_imputed=False, fusion_fallback=False)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
                        writer.writerow(row)
            profiler.disable()
            elapsed = perf_counter()-batch_start
            # Hash outputs outside throughput timing; retained separately below.
            current['batch_wall'] = elapsed
            batch_metrics.append(dict(batch=batches,events=batch.num_events,**current))
            for k,v in current.items(): times[k].append(v)
            events += batch.num_events; window_events += batch.num_events; batches += 1
            if trace:
                prof.export_chrome_trace(str(a.output/f'trace_{batches}.json'))
                (a.output/f'operators_{batches}.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=70))
            if batches % 100 == 0:
                print(json.dumps(dict(stage='scoring', batches=batches, events=events, seconds=perf_counter()-scoring_start)), flush=True)
        windows.append(dict(index=h['index'], events=window_events, seconds=perf_counter()-window_start,
                            source_events=h['events']))
        if a.max_batches and batches >= a.max_batches: break
    stream.flush(); stream.close(); torch.cuda.synchronize()
    scoring_seconds = perf_counter()-scoring_start
    sampler_trials=[]
    if a.sampler_trials:
        from mstc import _rcd_native as native
        original_select=native.catalogue_select
        # Query the next real microbatch against the same committed context.
        stop=left+batch.num_events
        if stop < h['events']:
            b=source.rows(h,slice(stop,min(stop+512,h['events'])),cfg)
            b.edge_index=torch.stack((b.src,b.dst));b=b.to(device)
            golden_candidate=None
            for threads in (8,1,4,16,1,8):
                def select(*args):
                    args=list(args);args[9]=threads
                    return original_select(*args)
                native.catalogue_select=select
                tick=perf_counter();c,pending=model.candidate_sampler.prepare_batch(b,4);seconds=perf_counter()-tick
                payload=hashlib.sha256()
                for field in ('edge_index','mask','x_src','x_dst'):
                    payload.update(getattr(c,field).contiguous().numpy().tobytes())
                digest=payload.hexdigest()
                if golden_candidate is None:golden_candidate=digest
                assert digest==golden_candidate
                model.candidate_sampler.abort_prepared()
                sampler_trials.append(dict(threads=threads,seconds=seconds,candidate_sha256=digest))
            native.catalogue_select=original_select
    if a.profile:
        profiler.dump_stats(str(a.output/'cpu_profile.pstats'))
        with (a.output/'cpu_profile.txt').open('w') as f: pstats.Stats(profiler, stream=f).sort_stats('cumtime').print_stats(65)
    # Exact history digest, outside the performance region, no full clone.
    tick = perf_counter(); store = getattr(loader.history_store, 'inner', loader.history_store); state_hash = {}
    for key in ('_neighbor_id','_event_id','_timestamp_ns','_direction','_count'):
        value = getattr(store,key)
        hh = hashlib.sha256()
        if value is not None:
            for part in value.split(8192): hh.update(part.numpy().tobytes())
        state_hash[key] = hh.hexdigest()
    model.candidate_sampler.verify_native_catalogue()
    validation_seconds = perf_counter()-tick
    stats = {k:dict(seconds=sum(v), p50=float(np.quantile(v,.5)), p95=float(np.quantile(v,.95)), p99=float(np.quantile(v,.99)), samples=len(v)) for k,v in times.items()}
    result = dict(status='PASS', formal_7200_status='NOT_YET_VERIFIED', dataset=a.dataset,
        checkpoint=profile['checkpoint'], calibrator_sha256=profile['calibrator_sha256'], threshold=profile['thresholds']['B'],
        initialization_seconds=initialization, replay=replay, tracker_replay_seconds=tracker_seconds,
        prefix_events=prefix_events, prefix_seconds=prefix_seconds, history_build_seconds=history_build,
        calibration_load_seconds=calibration_load, dense_receipt=full.dense_receipt,
        events=events,batches=batches,windows=windows,scoring_seconds=scoring_seconds,
        events_per_second=events/scoring_seconds, instrumented=a.profile,
        transfer_profile_scope='all Python Tensor.to/cpu and GPU item' if a.profile else 'outer batch transfers; nested copies included in model scopes',
        timings=stats,batch_metrics=batch_metrics,sampler_trials=sampler_trials, rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(), history_sha256=state_hash,
        node_scores_sha256=hashlib.sha256(json.dumps(sorted(agg.scores().items())).encode()).hexdigest(),
        event_csv_sha256=sha256(a.output/'event_predictions.csv'), validation_seconds=validation_seconds,
        environment={k:v for k,v in os.environ.items() if k.startswith(('MSTC_','CUDA_','CUBLAS_','OMP_','MKL_','OPENBLAS_'))})
    (a.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('timings','environment','checkpoint','batch_metrics')}),flush=True)
    if a.warm_repeat:
        # Same causal initial state; same process, static cache and CUDA graph
        # cache retained. Never score the selected window on future history.
        warm_replay=px.replay(model,source,cfg,('train','val'))
        tracker=pe.HistoryCategories();tracker.replay(source,cfg)
        for header in headers[:a.start_window]:
            for pos in range(0,header['events'],512):
                b=source.rows(header,slice(pos,min(pos+512,header['events'])),cfg)
                b.edge_index=torch.stack((b.src,b.dst))
                model.candidate_sampler.observe_batch(b)
                model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
                for s,r,d in zip(b.src.tolist(),b.edge_type_index.tolist(),b.dst.tolist()):tracker.observe(s,r,d)
        agg=pe.TopNodes();diag=pe.Diagnostics();writer=None
        warm_batches=warm_events=0;warm_windows=[];latencies=[]
        tick=perf_counter()
        with (a.output/'warm_event_predictions.csv').open('x',newline='',buffering=1024*1024) as handle,torch.no_grad():
            for header in selected:
                wt=perf_counter();we=0
                for pos in range(0,header['events'],512):
                    if a.max_batches and warm_batches>=a.max_batches:break
                    bt=perf_counter()
                    b=source.rows(header,slice(pos,min(pos+512,header['events'])),cfg)
                    b.edge_index=torch.stack((b.src,b.dst))
                    out=model(b.to(device),full,inference=True)
                    out={k:v.detach().cpu() for k,v in out.items() if isinstance(v,torch.Tensor)}
                    b=b.cpu();records=px._score_records(b,out,tracker)
                    for record in calibration.iter_combined(records):
                        diag.add(record);value=record['score_type_calibrated'];agg.add(record['srcnode'],record['dstnode'],value)
                        row=dict(record,score_mode='type',score_calibrated=value,relation_imputed=False,fusion_fallback=False)
                        if writer is None:writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)
                    latencies.append(perf_counter()-bt);warm_batches+=1;warm_events+=b.num_events;we+=b.num_events
                    if warm_batches%100==0:print(json.dumps(dict(stage='warm_scoring',batches=warm_batches,events=warm_events,seconds=perf_counter()-tick)),flush=True)
                warm_windows.append(dict(index=header['index'],events=we,seconds=perf_counter()-wt))
                if a.max_batches and warm_batches>=a.max_batches:break
        torch.cuda.synchronize();seconds=perf_counter()-tick
        csv_sha=sha256(a.output/'warm_event_predictions.csv')
        assert csv_sha==result['event_csv_sha256'],'cold/warm CSV differs'
        assert hashlib.sha256(json.dumps(sorted(agg.scores().items())).encode()).hexdigest()==result['node_scores_sha256']
        result['warm']=dict(events=warm_events,batches=warm_batches,seconds=seconds,events_per_second=warm_events/seconds,
             windows=warm_windows,replay=warm_replay,event_csv_sha256=csv_sha,cold_warm_exact=True,
             p50=float(np.quantile(latencies,.5)),p95=float(np.quantile(latencies,.95)),p99=float(np.quantile(latencies,.99)))
        (a.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(dict(stage='warm_done',**result['warm'])),flush=True)


if __name__ == '__main__': main()
