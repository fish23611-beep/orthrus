#!/usr/bin/env python3
"""独立GPU内存/索引审计；不参与吞吐统计，不改变任何训练算子。"""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from time import perf_counter
from benchmark_p5_21_long_history import device_guard
from p521_resource_guard import acquire_validation_lock

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['THEIA_E3','THEIA_E5'],required=True);p.add_argument('--physical-gpu-id',type=int,required=True);p.add_argument('--snapshots',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    guard=SimpleNamespace(device='cuda',physical_gpu_id=a.physical_gpu_id);device_guard(guard);lease=acquire_validation_lock('cuda',a.physical_gpu_id);device_guard(guard)
    sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parents[1])]
    import torch
    from p521_support import load_snapshot,restore_catalogue,specs_for,batch_at,index_bytes
    from mstc.paired_data import PairedWindowSource,MappedHistory
    from mstc.paired_experiment import config_for,build
    from mstc.rcd_sampler import _event_rank_prefix
    torch.set_num_threads(1);device=torch.device('cuda:0');assert torch.cuda.device_count()==1
    a.output.mkdir(exist_ok=False,parents=True);source=PairedWindowSource(a.dataset);cfg=config_for(a.dataset,a.output/'config','B',6,0);nodes=source.nodes();specs=specs_for(source,cfg);records=[]
    for stage in ('Early','Middle','Late'):
        for cycle in range(2):
            snap=load_snapshot(a.snapshots/f'{stage}.pt');model=build(source,cfg,device,nodes);model.encoder.load_history_state_dict(snap['history']);started=perf_counter();restore_catalogue(model.candidate_sampler,snap['catalogue']);restore_seconds=perf_counter()-started
            sampler=model.candidate_sampler;expected=set(sampler.nodes);start=snap['next_batch_index'];del snap;gc.collect();full=MappedHistory(source,cfg);optimizer=torch.optim.Adam(model.parameters(),lr=1e-5,weight_decay=1e-5);model.train();torch.cuda.reset_peak_memory_stats()
            cache_times=dict(row_cache_build_seconds=0.,row_cache_build_calls=0,mmap_miss_seconds=0.,mmap_miss_calls=0)
            original_select=full._select_rows;original_raw=source._raw
            def select_rows(ids):
                began=perf_counter();value=original_select(ids);cache_times['row_cache_build_seconds']+=perf_counter()-began;cache_times['row_cache_build_calls']+=1;return value
            def raw(path):
                miss=path not in source.raw_cache;began=perf_counter();value=original_raw(path)
                if miss:cache_times['mmap_miss_seconds']+=perf_counter()-began;cache_times['mmap_miss_calls']+=1
                return value
            full._select_rows=select_rows;source._raw=raw
            for step,spec in enumerate(specs[start:start+3]):
                b=batch_at(source,cfg,spec);expected.update(b.src.tolist());expected.update(b.dst.tolist());b=b.to(device)
                optimizer.zero_grad(set_to_none=True);out=model(b,full);assert torch.isfinite(out['loss']);out['loss'].backward();optimizer.step();torch.cuda.synchronize()
                assert set(sampler.nodes)==expected
                assert len(source.raw_cache)<=4 and len(full._row_cache)<=4 and full._row_cache_bytes<=full._row_cache_limit
                assert _event_rank_prefix.cache_info().currsize<=1 and sampler.activity_bucket.cache_info().currsize<=4096
                records.append(dict(stage=stage,cycle=cycle,step=step,nodes=len(sampler.nodes),expected_nodes=len(expected),role_pool_members=sum(map(len,sampler.pools.values())),activity_members=sum(map(len,sampler._activity_pools.values())),index_mib=index_bytes(sampler)/2**20,raw_cache_entries=len(source.raw_cache),row_cache_entries=len(full._row_cache),row_cache_bytes=full._row_cache_bytes,rank_cache=_event_rank_prefix.cache_info()._asdict(),bucket_cache=sampler.activity_bucket.cache_info()._asdict(),cpu_rss_kib=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1]),gpu_allocated_peak=torch.cuda.max_memory_allocated(),gpu_reserved_peak=torch.cuda.max_memory_reserved(),restore_seconds=restore_seconds,cache_build=dict(cache_times)))
                assert records[-1]['activity_members']==records[-1]['role_pool_members']
            source._raw=original_raw
            model.reset_state();assert not sampler.nodes and not sampler.pools and not sampler._activity_pools and not sampler._active_buckets and not sampler._roles_by_node
            del model,sampler,optimizer,full,b,out;gc.collect();torch.cuda.empty_cache()
            (a.output/'evidence.json').write_text(json.dumps(dict(dataset=a.dataset,pid=os.getpid(),device=str(device),records=records,all_checks_exact=True,reset_exact=True),ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(dict(stage=stage,cycle=cycle,status='PASS',last=records[-1]),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
