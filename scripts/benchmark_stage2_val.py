#!/usr/bin/env python3
"""Complete E3 VAL or stratified E5 VAL, always following complete TRAIN replay."""
from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import random
import resource
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from benchmark_stage2 import frozen, variant, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['THEIA_E3','THEIA_E5'])
    p.add_argument('--physical-gpu-id',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--full',action='store_true')
    p.add_argument('--strata',type=int,default=32)
    p.add_argument('--window',type=int,default=12)
    a=p.parse_args();a.device='cuda';a.allow_shared_gpu=True
    from profile_e3_e5_pipeline import device_guard,no_labels
    device_guard(a);sys.addaudithook(no_labels)
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    from mstc.paired_data import PairedWindowSource,MappedHistory
    from mstc.paired_experiment import build,config_for,replay,validation_objective,val_objective
    from p521_support import rng_state,restore_rng,digest,catalogue_state
    torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_device(device)
    source=PairedWindowSource(a.dataset);old_source=frozen('paired_data').PairedWindowSource(a.dataset)
    with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
        cfg=config_for(a.dataset,a.output/'config','B',6,0)
    nodes=source.nodes()
    with patch('factory.MultiScaleOrthrusEncoder',frozen('multiscale_encoder').MultiScaleOrthrusEncoder):
        old=build(old_source,cfg,device,nodes)
    new=build(source,cfg,device,nodes)
    total=source.inventory()['val']['batches']
    plan=[];r=random.Random(20261115)
    if a.full:plan=[dict(left=0,right=total,start=0,count=total,weight=total)]
    else:
        for i in range(a.strata):
            left=total*i//a.strata;right=total*(i+1)//a.strata
            start=r.randrange(left,right-a.window+1)
            plan.append(dict(left=left,right=right,start=start,count=a.window,weight=right-left))
    schedule={index:row['start'] for row in plan for index in range(row['start'],row['start']+row['count'])}
    results={};states={};rows=[];initial=rng_state(device)
    for key,model,src,full in [('baseline',old,old_source,frozen('paired_data').MappedHistory(old_source,cfg)),('candidate',new,source,MappedHistory(source,cfg))]:
        restore_rng(initial)
        with variant(key):
            receipt=replay(model,src,cfg);print(json.dumps(dict(variant=key,replay=receipt)),flush=True)
            torch.cuda.synchronize();started=time.perf_counter()
            if a.full:
                if key=='baseline':metrics=frozen('paired_experiment').val_objective(frozen('paired_experiment').score_batches(model,src,cfg,'val',full,device))
                else:metrics=validation_objective(model,src,cfg,full,device)
                torch.cuda.synchronize();seconds=time.perf_counter()-started
                results[key]=dict(replay=receipt,val_seconds=seconds,metrics=metrics,full=True)
            else:
                chunks=[]
                it=iter(src.batches('val',cfg))
                with torch.no_grad():
                    for index in range(total):
                        mark=time.perf_counter();b=next(it);load=time.perf_counter()-mark
                        if index not in schedule:
                            model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
                            continue
                        torch.cuda.synchronize();cpu=time.process_time();mark=time.perf_counter()
                        # Exercise production scoring/summary helpers on exactly one batch.
                        class OneBatch:
                            def batches(self,*args):yield b.clone()
                        if key=='baseline':metric=frozen_experiment.val_objective(frozen_experiment.score_batches(model,OneBatch(),cfg,'val',full,device))
                        else:metric=validation_objective(model,OneBatch(),cfg,full,device)
                        torch.cuda.synchronize();wall=time.perf_counter()-mark
                        row=dict(variant=key,batch=index,window=schedule[index],wall_seconds=wall+load,load_seconds=load,process_cpu_seconds=time.process_time()-cpu,metrics=metric)
                        rows.append(row);chunks.append(metric);print(json.dumps(row),flush=True)
                results[key]=dict(replay=receipt,full=False,sampled_batches=len(chunks),stream_seconds=time.perf_counter()-started)
            states[key]=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler),rng=rng_state(device)))
    problems=[]
    if a.full:
        if results['baseline']['metrics'] != results['candidate']['metrics']:problems.append('complete VAL metrics differ')
    else:
        left={r['batch']:r['metrics'] for r in rows if r['variant']=='baseline'}
        right={r['batch']:r['metrics'] for r in rows if r['variant']=='candidate'}
        if left != right:problems.append('sampled VAL metrics differ')
    if states['baseline'] != states['candidate']:problems.append('final history/catalogue/RNG differ')
    report=dict(dataset=a.dataset,full=a.full,total_val_batches=total,plan=plan,rows=rows,results=results,state_digests=states,status='PASS' if not problems else 'FAIL',problems=problems,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    write(a.output/'report.json',report)
    if problems:raise AssertionError(problems)


if __name__=='__main__':
    # Load once; do not include repeated git subprocesses in measured batches.
    frozen_experiment=frozen('paired_experiment')
    main()
