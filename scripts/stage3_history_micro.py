#!/usr/bin/env python3
"""Real causal positive/negative history lookups, stage2 versus dense raw input."""
import argparse,json,os
from pathlib import Path
import resource,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import frozen,write


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1)
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for
 from p521_support import digest
 source=PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 model=build(source,cfg,torch.device('cpu'),source.nodes());model.reset_state()
 old=frozen('paired_data').MappedHistory(source,cfg)
 os.environ['MSTC_HISTORY_DENSE']='1';new=MappedHistory(source,cfg)
 points={32,450,12000,23500};rows=[];began=time.perf_counter()
 for index,b in enumerate(source.batches('train',cfg)):
  if index>max(points):break
  if index not in points:
   model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index);continue
  candidate,pending=model.candidate_sampler.prepare_batch(b,4)
  queries=[('positive',b.edge_index,b.t)]
  r,s=candidate.mask.nonzero(as_tuple=True)
  if r.numel():
   unique=torch.unique(torch.cat((b.t[r,None],candidate.edge_index[r,s]),dim=1),dim=0)
   queries.append(('negative',unique[:,1:].t(),unique[:,0]))
  ids=[]
  for label,edge,t in queries:
   sampled=model.encoder.neighbor_loader(edge[0],edge[1],timestamp_ns=t)
   for scale in ('short','medium','long'):
    records=model.encoder._scan_scale(scale,sampled,old,torch.device('cpu'))
    if len(records):ids.append((label,scale,records.values[:,0]))
  for repeat in range(4):
   timings={};outputs={}
   order=('stage2','dense') if repeat%2==0 else ('dense','stage2')
   for key in order:
    full=old if key=='stage2' else new;full._row_cache.clear();full._row_cache_bytes=0
    mark=time.perf_counter();cpu=time.process_time();values=[]
    for label,scale,event_ids in ids:
     for field in ('src','dst','t','x_src','x_dst','edge_type','msg'):
      values.append(full.get_event_values(field,event_ids))
    timings[key]=dict(seconds=time.perf_counter()-mark,cpu_seconds=time.process_time()-cpu)
    outputs[key]=digest(values)
   assert outputs['stage2']==outputs['dense'],index
   row=dict(batch=index,repeat=repeat,lookups=len(ids)*7,historical_events=sum(v.numel() for _,_,v in ids),timings=timings,status='PASS')
   rows.append(row);print(json.dumps(row),flush=True)
  model.candidate_sampler.commit_prepared(pending);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
 write(a.output/'report.json',dict(status='PASS',dataset='THEIA_E5',reference='ee7231a',rows=rows,dense_receipt=new.dense_receipt,
                                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_seconds=time.perf_counter()-began,
                                 scope='function-level original parsing/validation on real causal sampled IDs, no model compute or formal training'))


if __name__=='__main__':main()
