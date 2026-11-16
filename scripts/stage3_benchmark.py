#!/usr/bin/env python3
"""Bounded paired stage2/stage3 Model B steps; build and hit costs kept separate."""
import argparse
from copy import deepcopy
import json,os
from pathlib import Path
import resource,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import frozen,reference_sampler,variant,write


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--points',default='32:4,450:4,12000:4,23500:4');p.add_argument('--checks-only',action='store_true')
 p.add_argument('--skip-kernel-checks',action='store_true');p.add_argument('--verify',action='store_true')
 p.add_argument('--checkpoint',action='store_true');p.add_argument('--cache',type=Path)
 p.add_argument('--stratified',type=Path,help='registered stage2 plan JSON; same weighted strata')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 from stage3_common import startup_receipt
 startup_receipt(a.output)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1);torch.cuda.set_device(0)
 if not a.skip_kernel_checks:
  import pytest
  result=pytest.main([str(ROOT/'tests/test_stage3_cuda_accumulate.py'),'-q'])
  write(a.output/'kernel_tests.json',dict(exit_code=int(result),status='PASS' if result==0 else 'FAIL'))
  if result:raise AssertionError('CUDA ordered accumulation failed strict byte comparison')
 if a.checks_only:return
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for
 from mstc.candidate_cache import attach_candidate_cache
 from p521_support import rng_state,restore_rng,digest,catalogue_state,canonical_candidates
 from verify_e3_e5_model_equivalence import compare
 from data_utils import save_training_checkpoint,load_training_checkpoint
 source=PairedWindowSource('THEIA_E5');old_source=frozen('paired_data').PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 nodes=source.nodes()
 with patch('factory.MultiScaleOrthrusEncoder',frozen('multiscale_encoder').MultiScaleOrthrusEncoder),patch('mstc.rcd_sampler.RelationCandidateSampler',reference_sampler()):
  old=build(old_source,cfg,torch.device('cuda:0'),nodes)
 models={'baseline':old,'build':build(source,cfg,torch.device('cuda:0'),nodes),'hit':build(source,cfg,torch.device('cuda:0'),nodes)}
 from stage3_common import precision_receipt
 precision_receipt(a.output,models['build'])
 fulls={}
 with variant('baseline'):fulls['baseline']=frozen('paired_data').MappedHistory(old_source,cfg)
 with variant('candidate'):
  fulls['build']=MappedHistory(source,cfg);fulls['hit']=MappedHistory(source,cfg)
 cache_root=a.cache or a.output/'cache'
 caches={key:attach_candidate_cache(models[key].candidate_sampler,source,cfg,cache_root) for key in ('build','hit')}
 opts={k:torch.optim.Adam(m.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay) for k,m in models.items()}
 for m in models.values():m.reset_state();m.train()
 plan=None
 if a.stratified:
  raw=json.loads(a.stratified.read_text());plan=raw if isinstance(raw,list) else raw.get('plan',raw.get('strata'))
  points=[(row['start'],row.get('count',row.get('batches',12))) for row in plan]
 else:points=[tuple(map(int,x.split(':'))) for x in a.points.split(',')]
 schedule={i:start for start,count in points for i in range(start,start+count)};last=max(schedule)
 from mstc import _exact_accum_cuda,_rcd_native
 runtime_calls={'cuda_accumulate':0}
 original_accum=_exact_accum_cuda.accumulate_rows
 def counted_accum(*args,**kw):
  runtime_calls['cuda_accumulate']+=1
  return original_accum(*args,**kw)
 _exact_accum_cuda.accumulate_rows=counted_accum
 vector_groups_before=_rcd_native.hash_vector_groups()
 rows=[];errors=[];checkpoint_times={};tensors=[0];initial=rng_state('cuda:0');begin=time.perf_counter()
 def state(m,opt):return dict(params=deepcopy(m.state_dict()),grads={n:None if v.grad is None else v.grad.detach().clone() for n,v in m.named_parameters()},adam=deepcopy(opt.state_dict()),rng=rng_state('cuda:0'))
 iters={'baseline':iter(old_source.batches('train',cfg)),'candidate':iter(source.batches('train',cfg))}
 for index in range(last+1):
  mark=time.perf_counter();bnew=next(iters['candidate']);load_new=time.perf_counter()-mark
  mark=time.perf_counter();bold=next(iters['baseline']);load_old=time.perf_counter()-mark
  if index not in schedule:
   for key,m in models.items():
    b=bold if key=='baseline' else bnew;m.candidate_sampler.observe_batch(b);m.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
   continue
  rng=rng_state('cuda:0');states={};outputs={};candidates={}
  # Cache builder must commit before the cache reader. Alternate baseline and
  # builder order; this controls source-cache order without hiding build work.
  order=('baseline','build','hit') if index%2==0 else ('build','baseline','hit')
  for key in order:
   m=models[key];opt=opts[key];parts={};saved=[]
   for obj,name,label in [(m.candidate_sampler,'prepare_batch','prepare'),(m.encoder,'encode_readonly','encoder'),(fulls[key],'get_event_values','history')]:
    fn=getattr(obj,name);saved.append((obj,name,fn))
    def measured(*args,_fn=fn,_label=label,**kwargs):
     mark=time.perf_counter()
     try:
      result=_fn(*args,**kwargs)
      if _label=='prepare' and a.verify:candidates[key]=digest(canonical_candidates(result[0]))
      return result
     finally:parts[_label]=parts.get(_label,0)+time.perf_counter()-mark
    setattr(obj,name,measured)
   restore_rng(rng)
   with variant('baseline' if key=='baseline' else 'candidate'):
    torch.cuda.synchronize();cpu=time.process_time();mark=time.perf_counter()
    b=(bold if key=='baseline' else bnew).clone().to('cuda:0');opt.zero_grad(set_to_none=True)
    out=m(b,fulls[key]);assert torch.isfinite(out['loss']);out['loss'].backward();opt.step();value=float(out['loss'].detach());torch.cuda.synchronize()
    wall=time.perf_counter()-mark
   for obj,name,fn in saved:setattr(obj,name,fn)
   row=dict(variant=key,batch=index,window=schedule[index],events=int(b.num_events),wall_seconds=wall+(load_old if key=='baseline' else load_new),process_cpu_seconds=time.process_time()-cpu,loss=value,**parts)
   rows.append(row);print(json.dumps(row),flush=True)
   if a.verify:
    states[key]=state(m,opt);states[key]['losses']={k:out[k].detach().clone() for k in ('loss','loss_type','loss_rcd')}
  if a.verify:
   for key in ('build','hit'):
    compare(states['baseline'],states[key],f'batch{index}/{key}',errors,tensors)
    if candidates['baseline']!=candidates[key]:errors.append(f'candidates{index}/{key}')
   if errors:raise AssertionError(errors[:12])
  if index==last or index+1 not in schedule:
   digests={k:digest(dict(history=m.encoder.history_state_dict(),catalogue=catalogue_state(m.candidate_sampler))) for k,m in models.items()}
   assert len(set(digests.values()))==1,digests
  if a.checkpoint and index==last:
   paths={}
   for key in models:
    dest=a.output/('checkpoint_'+key);dest.mkdir();torch.cuda.synchronize();cp_started=time.perf_counter()
    save_training_checkpoint(models[key],opts[key],1,str(dest),cfg=cfg);paths[key]=dest/'checkpoint.pt'
    from mstc.candidate_cache import file_sha256
    cp_sha=file_sha256(paths[key]);checkpoint_times[key]=dict(seconds=time.perf_counter()-cp_started,sha256=cp_sha,bytes=paths[key].stat().st_size)
   payloads={k:torch.load(p,map_location='cpu',weights_only=False) for k,p in paths.items()}
   for key in ('build','hit'):compare(payloads['baseline'],payloads[key],'checkpoint/'+key,errors,tensors)
   # Complete supported epoch-boundary restore: reset then replay the exact
   # true prefix, never pretend the checkpoint serializes graph history.
   for key,m in models.items():
    load_training_checkpoint(m,str(paths[key]),optimizer=opts[key],cfg=cfg,map_location='cpu',restore_rng=True);m.reset_state()
   for j,b in enumerate(source.batches('train',cfg)):
    if j>index:break
    for m in models.values():m.candidate_sampler.observe_batch(b);m.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
   for offset in range(3):
    b=next(iters['candidate']);rng=rng_state('cuda:0');states={}
    for key,m in models.items():
     restore_rng(rng)
     with variant('baseline' if key=='baseline' else 'candidate'):
      opt=opts[key];opt.zero_grad(set_to_none=True);out=m(b.clone().to('cuda:0'),fulls[key]);out['loss'].backward();opt.step()
     states[key]=state(m,opt);states[key]['losses']={k:out[k].detach().clone() for k in ('loss','loss_type','loss_rcd')}
    for key in ('build','hit'):compare(states['baseline'],states[key],f'restored{offset}/{key}',errors,tensors)
 report=dict(status='PASS' if not errors else 'FAIL',reference_commit='ee7231a',points=points,plan=plan,rows=rows,errors=errors[:30],tensors_compared=tensors[0],
             graph_stats=dict(__import__('mstc.graph_rows',fromlist=['STATS']).STATS),
             runtime_calls=dict(**runtime_calls,avx2_groups=_rcd_native.hash_vector_groups()-vector_groups_before),
             checkpoint_measurements=checkpoint_times,checkpoint_continuation=3 if a.checkpoint else 0,cache_stats={k:c.stats for k,c in caches.items()},dense_receipt=fulls['build'].dense_receipt,
             wall_seconds=time.perf_counter()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
             scope='paired full batch TRAIN steps; gap prefixes replayed without optimizer; build costs included in build rows; checks add timing overhead and are labelled')
 assert runtime_calls['cuda_accumulate']>0
 assert report['runtime_calls']['avx2_groups']>0
 write(a.output/'report.json',report)
 if errors:raise AssertionError(errors[:10])


if __name__=='__main__':main()
