#!/usr/bin/env python3
"""Stream actual ranked multisets per real event; audit every digest with AVX2."""
import argparse,hashlib,json,os
from pathlib import Path
import struct,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from stage3_common import reference_sampler,old_native,startup_receipt,write


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 startup_receipt(a.output)
 from profile_e3_e5_pipeline import no_labels
 sys.addaudithook(no_labels)
 import torch
 torch.set_num_threads(1)
 from mstc import _rcd_native as native
 from mstc.paired_data import PairedWindowSource
 from mstc.paired_experiment import config_for
 from mstc.rcd_sampler import RelationCandidateSampler
 from p521_support import canonical_candidates,catalogue_state,digest,rng_state
 source=PairedWindowSource('THEIA_E5')
 with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
  cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
 old=reference_sampler()(0);new=RelationCandidateSampler(0);points={32,450,12000,23500}
 streams={'old':[],'new':[]};auditing={'on':False};rows=[];totals={'digests_checked':0};began=time.perf_counter()
 for module,key in ((old_native(),'old'),(native,'new')):
  original=module.catalogue_select
  def select(*args,_fn=original,_key=key):
   if not auditing['on']:return _fn(*args)
   records=[];forwarded=list(args)
   def collect(node,rank):records.append((node,rank))
   forwarded[10]=collect
   result=_fn(*forwarded)
   prefix=args[1]
   # Independently execute actual four-way code on every enumerated node.
   actual=native.rank_many(prefix,[node for node,rank in records])
   assert actual==[rank for node,rank in records]
   totals['digests_checked']+=len(records)
   h=hashlib.sha256(prefix)
   for node,rank in sorted(records):h.update(struct.pack('<q',node));h.update(rank)
   streams[_key].append(dict(prefix=prefix.decode(),count=len(records),sha256=h.hexdigest()))
   return result
  module.catalogue_select=select
 os.environ['MSTC_RCD_HASH_BACKEND']='avx2';os.environ['MSTC_RCD_DELTA_STATE']='1'
 for index,b in enumerate(source.batches('train',cfg)):
  if index>max(points):break
  if index not in points:
   old.observe_batch(b);new.observe_batch(b);continue
  auditing['on']=True;streams['old'].clear();streams['new'].clear();initial=digest(rng_state());mark=time.perf_counter()
  left,lp=old.prepare_batch(b,4);right,rp=new.prepare_batch(b,4)
  assert streams['old']==streams['new'],index
  assert digest(canonical_candidates(left))==digest(canonical_candidates(right))
  old.commit_prepared(lp);new.commit_prepared(rp);new.verify_native_catalogue()
  assert digest(catalogue_state(old))==digest(catalogue_state(new)) and initial==digest(rng_state())
  row=dict(batch=index,events=int(b.num_events),rank_calls=len(streams['old']),ranked_candidates=sum(r['count'] for r in streams['old']),
           multiset_sha256=hashlib.sha256(json.dumps(streams['old'],sort_keys=True).encode()).hexdigest(),seconds=time.perf_counter()-mark,status='PASS')
  rows.append(row);print(json.dumps(row),flush=True);auditing['on']=False
 write(a.output/'report.json',dict(status='PASS',reference='ee7231a native binary',rows=rows,**totals,wall_seconds=time.perf_counter()-began,
                                 scope='full actual ranked multiset of every invoked distance-layer selection in four real full batches; all enumerated digests also executed through AVX2 rank_many; not performance timing'))


if __name__=='__main__':main()
