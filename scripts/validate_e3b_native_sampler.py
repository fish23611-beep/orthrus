#!/usr/bin/env python3
"""Bounded, sequential CPU-only frozen/native differential on real TRAIN snapshots."""
import argparse
from collections import ChainMap
from copy import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT), str(ROOT / 'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], default='THEIA_E3')
    p.add_argument('--stages', nargs='+', choices=['Early', 'Middle', 'Late'], default=['Middle', 'Late'])
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--rounds', type=int, default=3)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU validation requires CUDA_VISIBLE_DEVICES empty')
    if not 1 <= a.batches <= 4 or not 1 <= a.rounds <= 3:
        raise ValueError('bounded CPU budget exceeded')
    from probe_e3b_sampler_batches import no_labels
    sys.addaudithook(no_labels)
    from p521_resource_guard import acquire_validation_lock
    lease = acquire_validation_lock()
    import torch
    from mstc import _rcd_native
    from mstc.rcd_sampler import RelationCandidateSampler, replacement_endpoint
    from mstc.paired_data import PairedWindowSource
    from mstc.paired_experiment import config_for
    from p521_support import (batch_at, specs_for, load_snapshot, restore_catalogue, catalogue_state,
                             canonical_candidates, tree_errors, rng_state, digest)
    from tests.test_e3b_native_sampler import frozen_sampler, complete_state
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    source = PairedWindowSource(a.dataset)
    # Configuration only checks label-directory existence. Do not initialize or
    # read the ground-truth submodule in this isolated, label-free validation.
    with patch('config._resolve_ground_truth_dir', return_value=str(a.output/'unused_labels')+'/'):
        cfg = config_for(a.dataset, a.output / 'config', 'B', 6, 0)
    specs = specs_for(source, cfg)
    report = dict(frozen_commit='2195f9e', code_head=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),dataset=a.dataset,
        source_identity=source.identity(),device='cpu',threads=1,affinity=sorted(os.sched_getaffinity(0)),
        priority=os.getpriority(os.PRIO_PROCESS,0),gpu_calls=0,results={})
    report['source_sha256'] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in [ROOT/'src/mstc/rcd_sampler.py', ROOT/'src/mstc/native_sampler.py',
                                         ROOT/'src/mstc/native/rcd_native.cpp']}
    def write():
        (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    def restored(cls, state):
        sampler = cls(0)
        # Independent mutable maps/sets; entries/features shared read-only under COW.
        state = {**state,'nodes':state['nodes'].copy(),'pools':state['pools'].copy(),
                 'positives':set(state['positives'])}
        restore_catalogue(sampler, state)
        return sampler
    Frozen = frozen_sampler()
    for stage in a.stages:
        snap = load_snapshot(a.snapshots / (stage+'.pt'))
        if snap['source_identity'] != source.identity():
            raise ValueError('snapshot source identity mismatch')
        history_before = digest(snap['history'])
        bs = [batch_at(source,cfg,spec) for spec in
              specs[snap['next_batch_index']:snap['next_batch_index']+a.batches]]
        old,new = restored(Frozen,snap['catalogue']),restored(RelationCandidateSampler,snap['catalogue'])
        old_hash,new_hash = hashlib.sha256(),hashlib.sha256()
        counts=[0,0]
        original_rank, original_select = Frozen._rank,_rcd_native.select
        def record(stream,eid,node,rank):
            stream.update(str(eid).encode()+b'|')
            stream.update(node.to_bytes(8,'little',signed=True))
            stream.update(rank)
        def rank(self,eid,node):
            value=original_rank(self,eid,node)
            record(old_hash,eid,node,value);counts[0]+=1
            return value
        def select(*args):
            prefix=args[0]
            eid=int(prefix.split(b'|')[-2])
            def audit(node,value):
                expected=hashlib.blake2b(prefix+str(node).encode(),digest_size=16).digest()
                if value != expected:raise AssertionError('digest differs')
                record(new_hash,eid,node,value);counts[1]+=1
            return original_select(*args,audit)
        observed=[[],[]]
        sample_methods=[Frozen.sample_batch,RelationCandidateSampler.sample_batch]
        def observe(sampler, index, row):
            end = replacement_endpoint(row['relation'])
            target_count = row['src_history'] if end == 0 else row['dst_history']
            target_bucket = sampler.activity_bucket(target_count)
            row['candidate_distances'] = [abs(sampler.activity_bucket(sampler.nodes[n]['count'])-
                                               target_bucket) for n in row['candidates']]
            row['selected_digests'] = [hashlib.blake2b(
                f'{sampler.version}|{sampler.seed}|{row["event_id"]}|{n}'.encode(),
                digest_size=16).hexdigest() for n in row['candidates']]
            observed[index].append(row)
        def old_sample(self,b,k):return sample_methods[0](self,b,k,observer=lambda row:observe(self,0,row))
        def new_sample(self,b,k):return sample_methods[1](self,b,k,observer=lambda row:observe(self,1,row))
        # Complete per-candidate audit is separate from timed benchmark trials.
        with patch.object(Frozen,'_rank',rank),patch.object(_rcd_native,'select',select), \
             patch.object(Frozen,'sample_batch',old_sample), \
             patch.object(RelationCandidateSampler,'sample_batch',new_sample), \
             patch.dict(os.environ,MSTC_RCD_SAMPLER_BACKEND='native'):
            for b in bs:
                old_before,new_before=digest(complete_state(old)),digest(complete_state(new))
                before=rng_state()
                ca,pa=old.prepare_batch(b,4)
                tree_errors(before,rng_state())
                cb,pb=new.prepare_batch(b,4)
                tree_errors(before,rng_state())
                assert old_before==digest(complete_state(old)) and new_before==digest(complete_state(new))
                tree_errors(canonical_candidates(ca),canonical_candidates(cb))
                tree_errors(complete_state(pa),complete_state(pb))
                old.commit_prepared(pa);new.commit_prepared(pb)
                tree_errors(complete_state(old),complete_state(new))
        assert counts[0]==counts[1] and old_hash.digest()==new_hash.digest()
        for records in observed:
            for row in records:row.pop('event_candidate_seconds')
        tree_errors(observed[0],observed[1])
        assert history_before==digest(snap['history'])
        result=dict(status='PASS',batches=len(bs),events=sum(b.num_events for b in bs),
                    next_batch_index=snap['next_batch_index'],rank_count=counts[0],
                    enumeration_digest=old_hash.hexdigest(),catalogue_and_indices_exact=True,
                    reasons_masks_features_relations_exact=True,observer_exact=True,
                    rng_exact=True,history_snapshot_unchanged=True,max_absolute_error=0,
                    max_relative_error=0,performance=[])
        report['results'][stage]=result
        del old,new,ca,cb,pa,pb,observed;gc.collect();write()
        for rnd in range(a.rounds):
            order=['frozen','native'] if rnd%2==0 else ['native','frozen']
            trial={}
            for variant in order:
                cls=Frozen if variant=='frozen' else RelationCandidateSampler
                sampler=restored(cls,snap['catalogue'])
                gc.collect()
                usage_before=resource.getrusage(resource.RUSAGE_SELF)
                batch_seconds=[]
                with patch.dict(os.environ,MSTC_RCD_SAMPLER_BACKEND=variant if variant=='native' else 'python'):
                    for b in bs:
                        start=perf_counter()
                        candidate,pending=sampler.prepare_batch(b,4)
                        elapsed=perf_counter()-start
                        # Complete prepare includes COW/reference-table creation and output features.
                        batch_seconds.append(elapsed)
                        sampler.commit_prepared(pending)
                usage_after=resource.getrusage(resource.RUSAGE_SELF)
                trial[variant]=dict(prepare_seconds=sum(batch_seconds),batch_seconds=batch_seconds,
                    events_s=result['events']/sum(batch_seconds),
                    cpu_seconds=(usage_after.ru_utime+usage_after.ru_stime)-
                                (usage_before.ru_utime+usage_before.ru_stime),
                    peak_rss_kib=usage_after.ru_maxrss,
                    rss_kib=int(next(s for s in Path('/proc/self/status').read_text().splitlines()
                                     if s.startswith('VmRSS:')).split()[1]))
                del sampler,candidate,pending;gc.collect()
            trial['speedup']=trial['frozen']['prepare_seconds']/trial['native']['prepare_seconds']
            result['performance'].append(trial);write()
            print(json.dumps(dict(stage=stage,round=rnd,**trial)),flush=True)
        del snap,bs;gc.collect()
    write()
    print('PASS: real TRAIN candidate differential; GPU and real checkpoint continuity pending',flush=True)

if __name__=='__main__':main()
