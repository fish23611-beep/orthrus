#!/usr/bin/env python3
"""Consecutive useful updates for >=600s; frozen and cache-hit consume same events."""
import argparse
from copy import deepcopy
import json,os
from pathlib import Path
import resource,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import frozen,reference_sampler,variant,write
from stage3_resources import ResourceMonitor


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--start-batch',type=int,default=11000);p.add_argument('--seconds',type=float,default=600)
 p.add_argument('--max-batches',type=int,default=12000);p.add_argument('--after-report',type=Path,required=True)
 a=p.parse_args();assert json.loads(a.after_report.read_text())['status']=='PASS'
 a.output.mkdir(parents=True,exist_ok=False)
 from stage3_common import startup_receipt
 startup_receipt(a.output)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for
 from mstc.candidate_cache import attach_candidate_cache
 from p521_support import rng_state,restore_rng,digest,catalogue_state
 from verify_e3_e5_model_equivalence import compare
 source=PairedWindowSource('THEIA_E5');old_source=frozen('paired_data').PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 nodes=source.nodes()
 with patch('factory.MultiScaleOrthrusEncoder',frozen('multiscale_encoder').MultiScaleOrthrusEncoder),patch('mstc.rcd_sampler.RelationCandidateSampler',reference_sampler()):
  old=build(old_source,cfg,torch.device('cuda:0'),nodes)
 models={'build':build(source,cfg,torch.device('cuda:0'),nodes),'baseline':old,'hit':build(source,cfg,torch.device('cuda:0'),nodes)}
 from stage3_common import precision_receipt
 precision_receipt(a.output,models['build'])
 fulls={'baseline':frozen('paired_data').MappedHistory(old_source,cfg)}
 with variant('candidate'):fulls.update({key:MappedHistory(source,cfg) for key in ('build','hit')})
 caches={key:attach_candidate_cache(models[key].candidate_sampler,source,cfg,a.output/'cache') for key in ('build','hit')}
 initial=rng_state('cuda:0');rows=[];runs={};states={};limit=None
 with ResourceMonitor(a.output) as monitor:
  for key in ('build','baseline','hit'):
   model=models[key];src=old_source if key=='baseline' else source;full=fulls[key]
   restore_rng(initial);model.reset_state();model.train();opt=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
   it=iter(src.batches('train',cfg));monitor.state=dict(variant=key,stage='PREFIX')
   mark=time.perf_counter()
   for _ in range(a.start_batch):
    b=next(it);model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
   prefix=time.perf_counter()-mark
   torch.cuda.synchronize();begin=time.time();started=time.perf_counter();cpu=time.process_time();count=events=0
   monitor.state=dict(variant=key,stage='TRAIN')
   with variant('baseline' if key=='baseline' else 'candidate'):
    for offset in range(a.max_batches):
     mark=time.perf_counter();cpu_mark=time.process_time();b=next(it)
     opt.zero_grad(set_to_none=True);out=model(b.to('cuda:0'),full);loss=out['loss']
     if not torch.isfinite(loss):raise AssertionError('nonfinite loss')
     loss.backward();opt.step();value=float(loss.detach());torch.cuda.synchronize()
     wall=time.perf_counter()-mark;count+=1;events+=b.num_events
     rows.append(dict(variant=key,batch=a.start_batch+offset,events=int(b.num_events),wall_seconds=wall,process_cpu_seconds=time.process_time()-cpu_mark,loss=value))
     if count%100==0:print(json.dumps(dict(variant=key,batches=count,seconds=time.perf_counter()-started,events=events)),flush=True)
     if (limit is not None and count>=limit) or (limit is None and time.perf_counter()-started>=a.seconds):break
   seconds=time.perf_counter()-started
   if key=='build':
    assert seconds>=600,'a shorter run cannot be called ten-minute sustained validation';limit=count
   else:assert count==limit
   runs[key]=dict(batches=count,events=events,seconds=seconds,start_unix=begin,end_unix=time.time(),process_cpu_seconds=time.process_time()-cpu,prefix_seconds=prefix,events_per_second=events/seconds)
   monitor.state=dict(variant=key,stage='VERIFY')
   states[key]=dict(params=deepcopy(model.state_dict()),gradients={n:None if v.grad is None else v.grad.detach().cpu().clone() for n,v in model.named_parameters()},adam=deepcopy(opt.state_dict()),rng=rng_state('cuda:0'),history_catalogue_digest=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler))))
   print(json.dumps(dict(variant=key,summary=runs[key])),flush=True)
   model.candidate_sampler.verify_native_catalogue()
  errors=[];tensors=[0]
  for key in ('build','hit'):compare(states['baseline'],states[key],key,errors,tensors)
  report=dict(status='PASS' if not errors else 'FAIL',runs=runs,rows=rows,start_batch=a.start_batch,problems=errors[:20],tensors_compared=tensors[0],cache_stats={k:c.stats for k,c in caches.items()},dense_receipt=fulls['build'].dense_receipt,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated(),pid=os.getpid(),scope='three independent continuous runs, exact same true event and Adam sequence; first cache build counted')
  write(a.output/'report.json',report)
  if errors:raise AssertionError(errors[:10])


if __name__=='__main__':main()
