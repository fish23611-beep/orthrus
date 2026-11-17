#!/usr/bin/env python3
"""Bounded real-history early/middle/late workload with exact Golden CSV checks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
GOLD=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--windows',default='0,67,154');p.add_argument('--batches-per-window',type=int,default=400)
    p.add_argument('--rotate',action='store_true');p.add_argument('--compact',action='store_true');p.add_argument('--profile-batches',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if a.rotate and a.windows=='0,67,154':a.windows='0,67,154,164'
    selected=set(map(int,a.windows.split(',')))
    if not selected or len(selected)>8 or a.batches_per_window<=0: raise ValueError('bounded windows required')
    if a.rotate:os.environ['MSTC_RCD_TEST_ROTATE_SHUFFLE']='1'
    import torch
    import numpy as np
    from mstc.evaluation_runtime import RuntimeProbe
    from mstc.paired_data import PairedWindowSource,MappedHistory,sha256
    from mstc import paired_experiment as px,paired_evaluation as pe
    from data_utils import load_training_checkpoint
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    probe=RuntimeProbe(a.output/'profile');probe.start_monitor();started=time.perf_counter()
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=os.fsdecode(args[0])
            if 'Ground_Truth' in path or 'ground_truth_nodes.pkl' in path: raise PermissionError('no TEST labels in profiling')
    sys.addaudithook(guard)
    frozen=json.loads((GOLD/'frozen_evaluation.json').read_text());profile=frozen['profiles']['B']
    cfg=px.config_for('THEIA_E5',a.output/'config','B',6)
    with probe.phase('calibrator_load',stage='initialization'):
        assert sha256(profile['calibrator'])==profile['calibrator_sha256']
        if a.compact:
            from mstc.inference_calibration import load_inference_calibrator
            cal=load_inference_calibrator(profile['calibrator'])
        else:
            with open(profile['calibrator'],'rb') as f:cal=pickle.load(f)
    with probe.phase('source_and_nodes',stage='initialization'):
        source=PairedWindowSource('THEIA_E5');source.open_test(frozen);nodes=source.nodes()
    with probe.phase('model_checkpoint',stage='initialization'):
        model=px.build(source,cfg,torch.device('cuda:0'),nodes)
        assert sha256(profile['checkpoint']['path'])==profile['checkpoint']['sha256']
        load_training_checkpoint(model,profile['checkpoint']['path'],restore_rng=False,map_location='cpu');model.eval()
    with probe.phase('full_train_val_replay',stage='initialization'): replay=px.replay(model,source,cfg,('train','val'))
    tracker=pe.HistoryCategories()
    with probe.phase('category_train_val_replay',stage='initialization'):tracker.replay(source,cfg)
    with probe.phase('static_history_build',stage='initialization'):full=MappedHistory(source,cfg)
    print(json.dumps(dict(stage='ready',seconds=time.perf_counter()-started,dense=full.dense_receipt)),flush=True)
    initialization=time.perf_counter()-started
    for obj,method,name in [(source,'rows','cpu_prepare'),(model.candidate_sampler,'prepare_batch','candidate_query'),(model.candidate_sampler,'commit_prepared','candidate_commit'),(model.encoder.neighbor_loader.history_store,'query','history_query'),(model.encoder,'commit_history','history_update'),(model.encoder,'encode_readonly','cuda_encoder_launch_and_nested_cpu'),(model.encoder,'_prepare_scale','feature_assembly')]:probe.wrap(obj,method,name)
    agg=pe.TopNodes();diag=pe.Diagnostics();metrics=[];windows=[];events=0;prefix=0;prefix_seconds=0.
    headers=[h for h in source.active if h['split']=='test'];g=(GOLD/'evaluation/B/event_predictions.csv').open();reader=csv.DictReader(g)
    import cProfile,pstats
    cpu_profile=cProfile.Profile()
    output=(a.output/'event_predictions.csv').open('x',newline='',buffering=4*1024**2 if a.compact else 1024*1024);writer=None
    torch.cuda.reset_peak_memory_stats();all_t=time.perf_counter()
    try:
        with torch.no_grad():
            for h in headers:
                if h['index']>max(selected):break
                wt=time.perf_counter();measured_events=0;latencies=[];prefix_at_start=prefix
                for bi,left in enumerate(range(0,h['events'],512)):
                    measure=h['index'] in selected and (a.compact or bi<a.batches_per_window)
                    t=time.perf_counter();before=dict(probe.totals);gc_before=sum(probe.gc_seconds.values())
                    with probe.phase('batch_prepare'):b=source.rows(h,slice(left,min(left+512,h['events'])),cfg);b.edge_index=torch.stack((b.src,b.dst))
                    golden=[next(reader) for _ in range(b.num_events)]
                    if not measure:
                        model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
                        for s,r,d in zip(b.src.tolist(),b.edge_type_index.tolist(),b.dst.tolist()):tracker.observe(s,r,d)
                        for row in golden:
                            # Reconstruct the EXACT growing diagnostics/Top-5 state, without labels or GNN.
                            record={k:row[k] for k in row}
                            for k in ('srcnode','dstnode','edge_type_index'):record[k]=int(record[k])
                            for k in ('relation_valid','relation_calibration_valid','cold_start_src','cold_start_dst','first_relation'):record[k]=record[k]=='True'
                            # Export mode B masks relation_imputed. Diagnostics consumes the original missingness flag.
                            record['relation_imputed']=not record['relation_calibration_valid']
                            for k in ('loss_type','score_type_calibrated','score_relation','score_relation_calibrated'):record[k]=float(record[k]) if record[k] else None
                            diag.add(record);agg.add(record['srcnode'],record['dstnode'],record['score_type_calibrated'])
                        prefix+=b.num_events;prefix_seconds+=time.perf_counter()-t
                        continue
                    # Golden I/O is excluded from measured batch throughput and timed separately below.
                    trace=a.profile_batches and bi in (2,100)
                    if trace:cpu_profile.enable()
                    cuda_start=torch.cuda.Event(enable_timing=True);cuda_end=torch.cuda.Event(enable_timing=True)
                    cuda_start.record()
                    start=time.perf_counter()
                    with probe.phase('h2d'):b=b.to('cuda:0')
                    with probe.phase('forward_wall'):out=model(b,full,inference=True)
                    cuda_end.record()
                    with probe.phase('d2h_and_sync'):
                        out={k:v.detach().cpu() for k,v in out.items() if isinstance(v,torch.Tensor)};b=b.cpu()
                    with probe.phase('score_collection'):records=px._score_records(b,out,tracker)
                    with probe.phase('calibration'):records=list(cal.iter_combined(records))
                    with probe.phase('diagnostics_and_top5'):
                        for row in records:diag.add(row);agg.add(row['srcnode'],row['dstnode'],row['score_type_calibrated'])
                    with probe.phase('csv_write'):
                        for row in records:
                            row=dict(row,score_mode='type',score_calibrated=row['score_type_calibrated'],relation_imputed=False,fusion_fallback=False)
                            if writer is None:
                                if a.compact:
                                    from mstc.evaluation_audit import PositionalDictWriter
                                    writer=PositionalDictWriter(output,fieldnames=list(row))
                                else:writer=csv.DictWriter(output,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                    elapsed=time.perf_counter()-start
                    if trace:cpu_profile.disable()
                    phases={k:v-before.get(k,0.) for k,v in probe.totals.items()}
                    # Source preparation belongs to throughput; reference read/comparison does not.
                    elapsed+=phases.get('batch_prepare',0.)+phases.get('cpu_prepare',0.)
                    with probe.phase('golden_exact_check'):
                        for row,reference in zip(records,golden):
                            row=dict(row,score_mode='type',score_calibrated=row['score_type_calibrated'],relation_imputed=False,fusion_fallback=False)
                            actual={k:'' if v is None else str(v) for k,v in row.items()}
                            if actual!=reference:
                                delta={k:[actual.get(k),reference.get(k)] for k in set(actual)|set(reference) if actual.get(k)!=reference.get(k)}
                                raise AssertionError((row['event_index'],delta))
                    events+=b.num_events;measured_events+=b.num_events;latencies.append(elapsed)
                    metrics.append(dict(model_wall={k:float(model.last_rcd_diagnostics.get(k,0.)) for k in ('positive_encoder_seconds','candidate_encoder_seconds','compatibility_head_seconds','info_nce_seconds')},effective_candidates=sum(r['candidate_count'] for r in records),valid_relations=sum(r['relation_valid'] for r in records),window=h['index'],batch=bi,events=b.num_events,seconds=elapsed,cuda_interval_ms=cuda_start.elapsed_time(cuda_end),gc_seconds=sum(probe.gc_seconds.values())-gc_before,phases=phases))
                    if len(latencies)%100==0:
                        probe.emit('throughput',window=h['index'],batches=len(latencies),events=measured_events,measured_seconds=sum(latencies),p50=float(np.quantile(latencies,.5)),p95=float(np.quantile(latencies,.95)),p99=float(np.quantile(latencies,.99)))
                        print(json.dumps(dict(stage='scoring',window=h['index'],batches=len(latencies),events=measured_events,seconds=sum(latencies))),flush=True)
                if h['index'] in selected:
                    result=dict(sampler_nodes=len(model.candidate_sampler.nodes),category_nodes=len(tracker.nodes),category_triples=len(tracker.triples),diagnostic_nodes=len(diag.type_nodes.values),window=h['index'],source_events=h['events'],events=measured_events,batches=len(latencies),actual_wall_seconds=time.perf_counter()-wt,prefix_events=prefix_at_start,seconds=sum(latencies),events_per_second=measured_events/sum(latencies),p50=float(np.quantile(latencies,.5)),p95=float(np.quantile(latencies,.95)),p99=float(np.quantile(latencies,.99)))
                    windows.append(result);probe.emit('window',**result);print(json.dumps(result),flush=True)
        with probe.phase('csv_close',stage='export'):output.close()
        with probe.phase('top5_finalize',stage='export'):node_scores=agg.scores()
        kernel_profile=None
        if a.profile_batches and max(selected)+1<len(headers):
            # A separate next chronological microbatch, outside ALL reported throughput.
            # This uses the full real prefix and commits in the original order.
            header=headers[max(selected)+1]
            b=source.rows(header,slice(0,min(512,header['events'])),cfg);b.edge_index=torch.stack((b.src,b.dst))
            with torch.no_grad(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                out=model(b.to('cuda:0'),full,inference=True)
                out={k:v.detach().cpu() for k,v in out.items() if isinstance(v,torch.Tensor)}
            prof.export_chrome_trace(str(a.output/'cuda_trace.json'))
            (a.output/'cuda_operators.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=80))
            kernels=[e for e in prof.events() if str(e.device_type).endswith('CUDA')]
            kernel_profile=dict(events=b.num_events,window=header['index'],outside_throughput=True,cuda_kernel_count=len(kernels),cuda_kernel_sum_microseconds=sum(e.time_range.elapsed_us() for e in kernels))
        if a.profile_batches:
            cpu_profile.dump_stats(str(a.output/'cpu_profile.pstats'))
            with (a.output/'cpu_profile.txt').open('w') as handle:pstats.Stats(cpu_profile,stream=handle).sort_stats('cumtime').print_stats(70)
        native=model.candidate_sampler._catalogue_module
        native_identity=dict(path=native.__file__,sha256=sha256(native.__file__),hash_vector_groups=native.hash_vector_groups()) if native is not None else None
        report=dict(status='PASS',sampler_native_binary=native_identity,kernel_profile=kernel_profile,golden_event_fields_exact=True,formal_full_run=False,initialization_seconds=initialization,replay=replay,windows=windows,events=events,prefix_events=prefix,prefix_seconds=prefix_seconds,measured_seconds=sum(x['seconds'] for x in metrics),wall_seconds=time.perf_counter()-started,batch_metrics=metrics,dense_receipt=full.dense_receipt,gpu_peak_bytes=torch.cuda.max_memory_allocated(),gpu_reserved_bytes=torch.cuda.max_memory_reserved(),rss_peak_kib=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss,gc_seconds=dict(probe.gc_seconds),timings=dict(probe.totals),event_csv_sha256=sha256(a.output/'event_predictions.csv'),node_scores_sha256=hashlib.sha256(json.dumps(sorted(node_scores.items())).encode()).hexdigest(),environment={k:v for k,v in os.environ.items() if k.startswith(('MSTC_','CUDA_','GOMP_','OMP_','MKL_','OPENBLAS_'))})
        (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('batch_metrics','environment','timings')}),flush=True)
    finally:output.close();g.close();probe.close()

if __name__=='__main__':main()
