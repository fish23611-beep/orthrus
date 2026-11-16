#!/usr/bin/env python3
"""Unabridged production VAL, with nested CPU-wall attribution and resource samples.

--repo can pin the untouched ee7231a stage2 tree while stage3 development proceeds.
No TEST discovery, labels, event skipping, reduced candidates or model precision.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--cache',type=Path);p.add_argument('--label',default='stage2_full_val')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 sys.path[:0]=[str(a.repo/'src'),str(a.repo/'scripts'),str(a.repo)]
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for,replay,validation_objective
 from mstc.experiment_utils import sanitized_config,stable_config_hash
 from p521_support import digest,rng_state,catalogue_state
 source=PairedWindowSource('THEIA_E5');inventory=source.inventory()
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 model=build(source,cfg,torch.device('cuda:0'),source.nodes());full=MappedHistory(source,cfg)
 state={'stage':'REPLAY','batch':0};stop=threading.Event();ticks=os.sysconf('SC_CLK_TCK')
 def monitor():
  previous=None
  while not stop.is_set():
   started=time.time()
   pmon=subprocess.run(['nvidia-smi','pmon','-i','1','-s','um','-c','1'],capture_output=True,text=True).stdout
   card=subprocess.run(['nvidia-smi','-i','1','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
   threads=[]
   for task in Path('/proc/self/task').iterdir():
    try:
     fields=(task/'stat').read_text().rsplit(')',1)[1].split();threads.append((int(task.name),(int(fields[11])+int(fields[12]))/ticks))
    except OSError:pass
   status=Path('/proc/self/status').read_text().splitlines();rss=int(next(s for s in status if s.startswith('VmRSS:')).split()[1])
   row=dict(time_unix=started,pid=os.getpid(),**state,card=card,pmon=pmon,threads=threads,rss_kib=rss)
   with (a.output/'resources.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   stop.wait(4)
 thread=threading.Thread(target=monitor,daemon=True);thread.start()
 try:
  if a.cache:
   from mstc.candidate_cache import attach_candidate_cache
   attach_candidate_cache(model.candidate_sampler,source,cfg,a.cache,'val')
  receipt=replay(model,source,cfg);print(json.dumps(dict(replay=receipt)),flush=True)
  parts={};counts={};rows=[];original_batches=source.batches
  def batches(split,cfg):
   it=iter(original_batches(split,cfg))
   while True:
    mark=time.perf_counter()
    try:b=next(it)
    except StopIteration:return
    parts['data_load']=parts.get('data_load',0)+time.perf_counter()-mark
    state['batch']+=1
    yield b
  source.batches=batches
  for obj,name,label in [(model,'forward','model_forward'),(model.candidate_sampler,'prepare_batch','candidate_prepare'),
                         (model.encoder,'encode_readonly','encoder'),(full,'get_event_values','mapped_history')]:
   original=getattr(obj,name)
   def measured(*args,_fn=original,_label=label,**kwargs):
    mark=time.perf_counter()
    try:return _fn(*args,**kwargs)
    finally:
     elapsed=time.perf_counter()-mark;parts[_label]=parts.get(_label,0)+elapsed;counts[_label]=counts.get(_label,0)+1
     if _label=='model_forward':
      rows.append(dict(batch=state['batch']-1,forward_seconds=elapsed))
      if state['batch']%100==0:
       progress=dict(stage='VAL',batch=state['batch'],total_batches=inventory['val']['batches'],seconds=time.perf_counter()-started,parts=parts)
       (a.output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
   setattr(obj,name,measured)
  state['stage']='VAL';torch.cuda.synchronize();cpu=time.process_time();started=time.perf_counter();begin=time.time()
  metrics=validation_objective(model,source,cfg,full,torch.device('cuda:0'))
  torch.cuda.synchronize();wall=time.perf_counter()-started;cpu=time.process_time()-cpu
  assert state['batch']==inventory['val']['batches'] and metrics['val_events']==inventory['val']['events']
  report=dict(status='PASS',scope='complete VAL at seed0 initialization after complete TRAIN replay; no training performed',
              label=a.label,repo=str(a.repo),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.repo,text=True).strip(),
              source_identity=source.identity(),config_hash=stable_config_hash(cfg),configuration=sanitized_config(cfg),inventory=inventory,
              val_seconds=wall,process_cpu_seconds=cpu,events_per_second=metrics['val_events']/wall,metrics=metrics,replay=receipt,
              parts_nested_seconds=parts,call_counts=counts,rows=rows,start_unix=begin,end_unix=time.time(),
              aggregate_and_transfer_residual_seconds=wall-parts.get('model_forward',0)-parts.get('data_load',0),
              sync_scope='forward timings include implicit H2D/D2H waits; residual includes loss D2H, CPU aggregation and final synchronize; not a pure GPU kernel breakdown',
              final_state_digest=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler),rng=rng_state('cuda:0'))),
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated(),pid=os.getpid())
  (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
  print(json.dumps({k:v for k,v in report.items() if k not in ('rows','configuration','source_identity')},ensure_ascii=False),flush=True)
 finally:stop.set();thread.join(timeout=10)


if __name__=='__main__':main()
