#!/usr/bin/env python3
"""One real cache-hit TRAIN step profile after exact full causal prefix replay."""
import argparse,cProfile,io,json,os
from pathlib import Path
import pstats,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import startup_receipt,precision_receipt,variant,write


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--cache-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--start-batch',type=int,default=11753);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 startup_receipt(a.output)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1);torch.cuda.set_device(0)
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for
 from mstc.candidate_cache import attach_candidate_cache
 from data_utils import load_training_checkpoint
 source=PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 model=build(source,cfg,torch.device('cuda:0'),source.nodes());opt=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
 load_training_checkpoint(model,str(a.checkpoint),optimizer=opt,cfg=cfg,map_location='cpu',restore_rng=True)
 precision_receipt(a.output,model);model.reset_state();model.train()
 with variant('candidate'):
  full=MappedHistory(source,cfg);cache=attach_candidate_cache(model.candidate_sampler,source,cfg,a.cache_root)
  it=iter(source.batches('train',cfg))
  for _ in range(a.start_batch):
   b=next(it);model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
  b=next(it)
  # Graph scheduling cache is warm by this point in a real epoch. Warm only
  # the same two live parameter projections; no model update/history mutation.
  from mstc import _exact_rows
  from mstc.graph_rows import project_rows
  from mstc.exact_row_linear import _plain_blas_scope
  with _plain_blas_scope(),torch.no_grad():
   for linear in (model.encoder.src_linear,model.encoder.dst_linear):
    project_rows(_exact_rows,torch.zeros(256,linear.weight.size(1),device='cuda'),linear.weight,linear.bias)
  # Prefix replay observes events without eagerly creating the optional
  # native index. A real TRAIN epoch has built it on its first batch already.
  from mstc.rcd_sampler import sampler_backend
  mark=time.perf_counter();model.candidate_sampler._native_catalogue(sampler_backend())
  catalogue_warm_seconds=time.perf_counter()-mark
  model.candidate_sampler.verify_native_catalogue()
  assert not model.candidate_sampler._catalogue_stale
  torch.cuda.synchronize();before=cache.stats['hits'];profiler=cProfile.Profile()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as trace:
   profiler.enable();mark=time.perf_counter();opt.zero_grad(set_to_none=True)
   out=model(b.to('cuda:0'),full);assert torch.isfinite(out['loss']);out['loss'].backward();opt.step();loss=float(out['loss'].detach());torch.cuda.synchronize()
   seconds=time.perf_counter()-mark;profiler.disable()
  assert cache.stats['hits']==before+1,'profile must use a real validated cache hit'
  stream=io.StringIO();pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(90)
  (a.output/'cprofile.txt').write_text(stream.getvalue())
  (a.output/'torch_profile.txt').write_text(trace.key_averages().table(sort_by='self_cpu_time_total',row_limit=90))
  (a.output/'torch_profile_cuda.txt').write_text(trace.key_averages().table(sort_by='self_cuda_time_total',row_limit=90))
  trace.export_chrome_trace(str(a.output/'trace.json'))
  trace_events=json.loads((a.output/'trace.json').read_text())['traceEvents']
  kernels=[event for event in trace_events if event.get('cat')=='kernel']
  assert kernels,'CUDA kernel trace must contain actual device events'
  kernel_groups={}
  for event in kernels:
   name=event['name'];kernel_groups[name]=kernel_groups.get(name,0.)+event.get('dur',0.)
  write(a.output/'kernel_summary.json',dict(kernel_events=len(kernels),summed_kernel_microseconds=sum(kernel_groups.values()),
        top=sorted(kernel_groups.items(),key=lambda item:item[1],reverse=True)[:20],
        scope='instrumented single step; summed kernel duration is not wall time and is excluded from ETA'))
  from stage3_ablations import measure_gpu,measure_delta
  write(a.output/'gpu_ablations.json',measure_gpu(model))
  write(a.output/'delta_ablation.json',measure_delta(model,next(it)))
  write(a.output/'report.json',dict(status='PASS',batch=a.start_batch,events=int(b.num_events),profiled_wall_seconds=seconds,loss=loss,
        catalogue_warm_seconds=catalogue_warm_seconds,cuda_kernel_events=len(kernels),cache_stats=cache.stats,scope='single real complete TRAIN step, cache-hit/static graph/native catalogue warmed; instrumented time excluded from speed/ETA',
        source_checkpoint=str(a.checkpoint),trace=str(a.output/'trace.json')))


if __name__=='__main__':main()
