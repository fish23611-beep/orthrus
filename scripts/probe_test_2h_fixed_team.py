#!/usr/bin/env python3
"""Real-prefix, CPU-only exact fixed-team candidate probe; no TEST labels."""
import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def digest(candidate):
    h=hashlib.sha256()
    for name in ('edge_index','mask','x_src','x_dst'):
        value=getattr(candidate,name);h.update(memoryview(value.contiguous().numpy()))
    h.update(json.dumps(candidate.reasons).encode());return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only probe')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from mstc import rcd_sampler as rs
    from mstc.native_sampler import _extension,_fixed_team_extension
    from mstc.paired_data import PairedWindowSource,sha256
    from mstc.paired_experiment import config_for
    cfg=config_for('THEIA_E5',a.output/'config','B',6)
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            value=os.fsdecode(args[0])
            if 'Ground_Truth' in value or 'ground_truth_nodes.pkl' in value:raise PermissionError('labels prohibited')
    sys.addaudithook(guard)
    base=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_v1')
    frozen=json.loads((base/'frozen_evaluation.json').read_text())
    source=PairedWindowSource('THEIA_E5');assert source.identity()==frozen['source_identity'];source.open_test(frozen)
    sampler=rs.RelationCandidateSampler(0)
    tick=perf_counter();events=0
    for split in ('train','val'):
        for b in source.batches(split,cfg):sampler.observe_batch(b);events+=b.num_events
    replay_seconds=perf_counter()-tick
    print(json.dumps(dict(stage='candidate_replay_done',events=events,seconds=replay_seconds)),flush=True)
    modules=dict(frozen=_extension(),fixed_team=_fixed_team_extension())
    records=[]
    for i,b in enumerate(source.batches('test',cfg)):
        if i in (2,24,287):
            variants={}
            for name in ('frozen','fixed_team'):
                clone=copy(sampler);clone._catalogue=None;clone._catalogue_stale=True;clone._pool_ids={}
                trials=[];hashes=[]
                with patch.object(rs,'sampler_backend',return_value=modules[name]):
                    for repeat in range(4):
                        start=perf_counter();candidate,pending=clone.prepare_batch(b,4);elapsed=perf_counter()-start
                        hashes.append(digest(candidate));clone.abort_prepared();trials.append(elapsed)
                    clone.verify_native_catalogue()
                assert len(set(hashes))==1
                variants[name]=dict(seconds=trials,candidate_sha256=hashes[0])
            assert variants['frozen']['candidate_sha256']==variants['fixed_team']['candidate_sha256']
            records.append(dict(batch=i,events=b.num_events,variants=variants))
            (a.output/'progress.json').write_text(json.dumps(records,indent=2))
            print(json.dumps(records[-1]),flush=True)
        if i==287:break
        sampler.observe_batch(b)
    report=dict(status='PASS',real_prefix_train_val_events=events,replay_seconds=replay_seconds,
                trials=records,cuda_initialized=torch.cuda.is_initialized(),rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                binary_sha256={name:sha256(mod.__file__) for name,mod in modules.items()})
    assert not torch.cuda.is_initialized()
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
