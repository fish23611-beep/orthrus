#!/usr/bin/env python3
"""Two complete optimized VAL passes: first-build and cache-hit, original metrics."""
import argparse
import json,math,os
from pathlib import Path
import resource,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import variant,write
from stage3_resources import ResourceMonitor


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--reference-report',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True)
 a=p.parse_args();reference=json.loads(a.reference_report.read_text());assert reference['status']=='PASS'
 assert json.loads(a.qualification.read_text())['status']=='PASS'
 a.output.mkdir(parents=True,exist_ok=False)
 from stage3_common import startup_receipt
 startup_receipt(a.output)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for,replay
 from mstc.candidate_cache import attach_candidate_cache
 from mstc.experiment_utils import stable_config_hash
 from p521_support import digest,rng_state,restore_rng,catalogue_state
 source=PairedWindowSource('THEIA_E5');inventory=source.inventory()
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 assert stable_config_hash(cfg)==reference['config_hash'] and source.identity()==reference['source_identity']
 nodes=source.nodes();models={key:build(source,cfg,torch.device('cuda:0'),nodes) for key in ('build','hit')}
 from stage3_common import precision_receipt
 precision_receipt(a.output,models['build'])
 with variant('candidate'):fulls={key:MappedHistory(source,cfg) for key in models}
 caches={key:attach_candidate_cache(model.candidate_sampler,source,cfg,a.output/'cache') for key,model in models.items()}
 rows=[];metrics={key:dict(types=0.,relations=0.,events=0,valid=0) for key in models};replays={};cpu_totals={key:0. for key in models};seconds={key:0. for key in models}
 with ResourceMonitor(a.output) as monitor,variant('candidate'):
  for key,model in models.items():
   monitor.state=dict(variant=key,stage='REPLAY');replays[key]=replay(model,source,cfg)
  monitor.state=dict(variant=None,stage='VAL')
  wall_start=time.perf_counter();load_seconds=0.
  it=iter(source.batches('val',cfg))
  with torch.no_grad():
   for index in range(inventory['val']['batches']):
    mark=time.perf_counter();b=next(it);loaded=time.perf_counter()-mark;load_seconds+=loaded
    input_rng=rng_state('cuda:0')
    for key,model in models.items():
     restore_rng(input_rng)
     monitor.state=dict(variant=key,stage='VAL',batch=index);parts={};saved=[]
     for obj,name,label in [(model.candidate_sampler,'prepare_batch','prepare'),(model.encoder,'encode_readonly','encoder'),(fulls[key],'get_event_values','history')]:
      fn=getattr(obj,name);saved.append((obj,name,fn))
      def measured(*args,_fn=fn,_label=label,**kw):
       mark=time.perf_counter()
       try:return _fn(*args,**kw)
       finally:parts[_label]=parts.get(_label,0)+time.perf_counter()-mark
      setattr(obj,name,measured)
     torch.cuda.synchronize();mark=time.perf_counter();cpu=time.process_time()
     out=model(b.clone().to('cuda:0'),fulls[key],inference=True)
     losses=out['loss_type'].detach().cpu().tolist();flags=out['relation_valid'].detach().cpu().tolist()
     relation_losses=out['loss_rcd'].detach().cpu().tolist();scores=out['score_relation'].detach().cpu().tolist()
     assert all(math.isfinite(v) for v in losses) and all(not flag or math.isfinite(score) for flag,score in zip(flags,scores))
     # Exact production math.fsum per batch and chronological additions.
     m=metrics[key];m['types']+=math.fsum(losses);m['events']+=len(losses)
     rr=[loss for flag,loss in zip(flags,relation_losses) if flag];m['relations']+=math.fsum(rr);m['valid']+=len(rr)
     torch.cuda.synchronize();elapsed=time.perf_counter()-mark
     seconds[key]+=elapsed+loaded;cpu_totals[key]+=time.process_time()-cpu
     for obj,name,fn in saved:setattr(obj,name,fn)
     rows.append(dict(variant=key,batch=index,events=int(b.num_events),wall_seconds=elapsed+loaded,load_seconds=loaded,**parts))
    if (index+1)%100==0:
     progress=dict(batch=index+1,total_batches=inventory['val']['batches'],variant_seconds=seconds,wall_seconds=time.perf_counter()-wall_start)
     write(a.output/'progress.json',progress);print(json.dumps(progress),flush=True)
  finalized={};states={}
  for key,m in metrics.items():
   assert m['events']==inventory['val']['events']
   finalized[key]=dict(val_type_ce=m['types']/m['events'],val_joint_loss=m['types']/m['events']+.1*m['relations']/m['valid'],
                       val_rcd=m['relations']/m['valid'],val_events=m['events'],val_rcd_valid=m['valid'])
   assert finalized[key]==reference['metrics'],(key,finalized[key],reference['metrics'])
   states[key]=digest(dict(history=models[key].encoder.history_state_dict(),catalogue=catalogue_state(models[key].candidate_sampler),rng=rng_state('cuda:0')))
   assert states[key]==reference['final_state_digest'],(key,'complete VAL state/RNG differ')
  report=dict(status='PASS',total_val_batches=inventory['val']['batches'],events=inventory['val']['events'],metrics=finalized,
              variant_seconds=seconds,shared_data_load_seconds=load_seconds,process_cpu_seconds=cpu_totals,wall_seconds=time.perf_counter()-wall_start,rows=rows,replays=replays,
              cache_stats={key:c.stats for key,c in caches.items()},dense_receipt=fulls['build'].dense_receipt,state_digests=states,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
              scope='two unabridged VAL streams, seed0 initial parameters, first-build cost included, no TRAIN optimization; shared data-load measured and assigned to each variant; actual composite stream wall separately recorded')
  write(a.output/'report.json',report)


if __name__=='__main__':main()
