#!/usr/bin/env python3
"""Real E5 exact candidate audit at Early/451/Middle/Late, CPU only."""
from copy import copy
import argparse,json,os
from pathlib import Path
import resource,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import reference_sampler,write


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--points',default='32:4,450:4,12000:4,23500:4');a=p.parse_args()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 a.output.mkdir(parents=True,exist_ok=False)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1)
 from mstc.paired_data import PairedWindowSource
 from mstc.paired_experiment import config_for
 from mstc.rcd_sampler import RelationCandidateSampler
 from mstc.candidate_cache import attach_candidate_cache
 from p521_support import canonical_candidates,digest,catalogue_state,restore_catalogue,rng_state
 source=PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 old=reference_sampler()(0);new=RelationCandidateSampler(0)
 cache=attach_candidate_cache(new,source,cfg,a.output/'cache')
 points=[tuple(map(int,item.split(':'))) for item in a.points.split(',')]
 schedule={i for start,count in points for i in range(start,start+count)};last=max(schedule)
 rows=[];states=[];begin=time.perf_counter()
 for index,b in enumerate(source.batches('train',cfg)):
  if index>last:break
  if index not in schedule:
   old.observe_batch(b);new.observe_batch(b)
   if index%1000==0:print(json.dumps(dict(stage='PREFIX',batch=index,seconds=time.perf_counter()-begin)),flush=True)
   continue
  reader=RelationCandidateSampler(0)
  # A snapshot for measurement only, reconstructed from the SAME visible
  # prefix. Containers are independent; immutable node entries/features shared.
  state={k:(v.copy() if hasattr(v,'copy') else v) for k,v in catalogue_state(new).items()}
  restore_catalogue(reader,state);reader._candidate_cache=cache;reader._cache_prefix=new._cache_prefix
  old._native_catalogue(old._catalogue_module or __import__('stage3_common').old_native())
  native=__import__('mstc.native_sampler',fromlist=['backend']).backend();new._native_catalogue(native);reader._native_catalogue(native)
  before=digest(rng_state());outputs={};pending={}
  os.environ['MSTC_RCD_HASH_BACKEND']='scalar'
  mark=time.perf_counter();outputs['stage2'],pending['stage2']=old.prepare_batch(b,4);scalar=time.perf_counter()-mark
  os.environ['MSTC_RCD_HASH_BACKEND']='avx2'
  new._candidate_cache=None
  mark=time.perf_counter();outputs['simd'],discard=new.prepare_batch(b,4);simd=time.perf_counter()-mark
  new.abort_prepared();new._candidate_cache=cache
  mark=time.perf_counter();outputs['cache_build'],pending['cache_build']=new.prepare_batch(b,4);build=time.perf_counter()-mark
  new.commit_prepared(pending['cache_build'])
  mark=time.perf_counter();outputs['cache_hit'],pending['cache_hit']=reader.prepare_batch(b,4);hit=time.perf_counter()-mark
  old.commit_prepared(pending['stage2']);reader.commit_prepared(pending['cache_hit'])
  wanted=digest(canonical_candidates(outputs['stage2']))
  assert all(digest(canonical_candidates(out))==wanted for out in outputs.values()),index
  assert digest(catalogue_state(old))==digest(catalogue_state(new))==digest(catalogue_state(reader))
  assert digest(rng_state())==before
  new.verify_native_catalogue();reader.verify_native_catalogue()
  row=dict(batch=index,events=int(b.num_events),stage2_seconds=scalar,simd_seconds=simd,cache_build_seconds=build,cache_hit_seconds=hit,
           digest=wanted,status='PASS');rows.append(row);print(json.dumps(row),flush=True)
 report=dict(status='PASS',dataset='THEIA_E5',reference='ee7231a + its original .so',rows=rows,points=points,cache_stats=cache.stats,
             wall_seconds=time.perf_counter()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             scope='real full512 batches candidate/feature/mask/history/RNG differential, function-level timing only; skipped prefix consumes every true event without model compute')
 write(a.output/'report.json',report)


if __name__=='__main__':main()
