#!/usr/bin/env python3
"""At least ten minutes of useful consecutive Model-B updates, paired by batch.

Candidate runs until --seconds, then frozen baseline consumes exactly the same
batches. Optional candidate prefetch is measured separately, never padding GPU
work. SM sampling records unsupported/missing values as null, not zero.
"""
from contextlib import nullcontext
import argparse
from copy import deepcopy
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
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from benchmark_stage2 import frozen,variant,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['THEIA_E3','THEIA_E5'])
    p.add_argument('--physical-gpu-id',type=int,required=True)
    p.add_argument('--start-batch',type=int,required=True)
    p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--max-batches',type=int,default=4000)
    p.add_argument('--pipeline',action='store_true')
    p.add_argument('--reference-stage2',action='store_true')
    p.add_argument('--baseline-first',action='store_true')
    p.add_argument('--fixed-batches',type=int)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.device='cuda';a.allow_shared_gpu=True
    if a.baseline_first and a.fixed_batches is None:raise ValueError('baseline-first requires a fixed paired budget')
    from profile_e3_e5_pipeline import device_guard,no_labels
    device_guard(a);sys.addaudithook(no_labels)
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    from mstc.paired_data import PairedWindowSource,MappedHistory
    from mstc.paired_experiment import build,config_for
    from mstc.train_pipeline import CandidatePrefetcher
    from p521_support import rng_state,restore_rng,digest,catalogue_state
    from verify_e3_e5_model_equivalence import compare
    torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_device(device)
    source=PairedWindowSource(a.dataset);old_source=frozen('paired_data').PairedWindowSource(a.dataset)
    with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
        cfg=config_for(a.dataset,a.output/'config','B',6,0)
    nodes=source.nodes()
    if a.reference_stage2:
        old_source=PairedWindowSource(a.dataset)
        old=build(old_source,cfg,device,nodes)
    else:
        with patch('factory.MultiScaleOrthrusEncoder',frozen('multiscale_encoder').MultiScaleOrthrusEncoder):
            old=build(old_source,cfg,device,nodes)
    new=build(source,cfg,device,nodes)
    initial=rng_state(device);rows=[];runs={};states={};limit=a.fixed_batches
    current={'variant':None,'measuring':False};stop=threading.Event()
    def monitor():
        while not stop.is_set():
            before=time.time()
            pmon=subprocess.run(['nvidia-smi','pmon','-i',str(a.physical_gpu_id),'-s','um','-c','1'],capture_output=True,text=True).stdout
            cards=subprocess.run(['nvidia-smi','-i',str(a.physical_gpu_id),'--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
            apps=subprocess.run(['nvidia-smi','-i',str(a.physical_gpu_id),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
            own=[]
            for line in pmon.splitlines():
                fields=line.split()
                if len(fields)>4 and fields[0].isdigit() and fields[1]==str(os.getpid()):
                    own.append(dict(sm_percent=float(fields[3]) if fields[3]!='-' else None,mem_percent=float(fields[4]) if fields[4]!='-' else None))
            with (a.output/'gpu_samples.jsonl').open('a') as f:f.write(json.dumps(dict(start_unix=before,end_unix=time.time(),pid=os.getpid(),**current,card=cards,pmon_own=own,compute_processes=apps))+'\n')
            stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        variants=[('candidate',new,source,MappedHistory(source,cfg)),('baseline',old,old_source,MappedHistory(old_source,cfg) if a.reference_stage2 else frozen('paired_data').MappedHistory(old_source,cfg))]
        if a.baseline_first:variants.reverse()
        for key,model,src,full in variants:
            restore_rng(initial);model.reset_state();model.train();current['variant']=key
            opt=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
            it=src.batches('train',cfg);mark=time.perf_counter()
            for _ in range(a.start_batch):
                b=next(it);model.candidate_sampler.observe_batch(b);model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
            prefix=time.perf_counter()-mark
            use_pipeline=a.pipeline and key=='candidate'
            ctx=CandidatePrefetcher(model,it,cfg.rcd.k_train) if use_pipeline else nullcontext(it)
            torch.cuda.synchronize();started=time.perf_counter();begin=time.time();current['measuring']=True
            count=events=0;cpu_started=time.process_time()
            with variant('candidate' if a.reference_stage2 else key),ctx as batches:
                for offset in range(a.max_batches):
                    mark=time.perf_counter();cpu=time.process_time()
                    b=next(batches);loaded=time.perf_counter()-mark
                    opt.zero_grad(set_to_none=True);out=model(b.to(device),full);loss=out['loss']
                    wait=time.perf_counter()
                    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                    finite_wait=time.perf_counter()-wait
                    if use_pipeline:batches.prefetch_after_forward()
                    loss.backward();opt.step()
                    wait=time.perf_counter();value=float(loss.detach());torch.cuda.synchronize();scalar_wait=time.perf_counter()-wait
                    wall=time.perf_counter()-mark;count+=1;events+=b.num_events
                    row=dict(variant=key,batch=a.start_batch+offset,events=int(b.num_events),wall_seconds=wall,load_or_wait_seconds=loaded,process_cpu_seconds=time.process_time()-cpu,explicit_sync_seconds=finite_wait+scalar_wait,loss=value)
                    rows.append(row)
                    if count%50==0:print(json.dumps(dict(variant=key,batches=count,seconds=time.perf_counter()-started,events=events)),flush=True)
                    if limit is not None:
                        if count>=limit:break
                    elif time.perf_counter()-started>=a.seconds:break
            seconds=time.perf_counter()-started;end=time.time();current['measuring']=False
            runs[key]=dict(batches=count,events=events,seconds=seconds,events_per_second=events/seconds,start_unix=begin,end_unix=end,prefix_seconds=prefix,pipeline=use_pipeline,process_cpu_seconds=time.process_time()-cpu_started)
            print(json.dumps(dict(variant=key,summary=runs[key])),flush=True)
            if key=='candidate':limit=count
            states[key]=dict(parameters=deepcopy(model.state_dict()),gradients={n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in model.named_parameters()},adam=deepcopy(opt.state_dict()),rng=rng_state(device),history_catalogue_digest=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler))))
            model.candidate_sampler.verify_native_catalogue()
        errors=[];tensors=[0];compare(states['baseline'],states['candidate'],'sustained_final',errors,tensors)
        report=dict(dataset=a.dataset,start_batch=a.start_batch,pipeline=a.pipeline,reference_stage2=a.reference_stage2,baseline_first=a.baseline_first,minimum_requested_seconds=a.seconds,fixed_batches=a.fixed_batches,runs=runs,rows=rows,status='PASS' if not errors else 'FAIL',problems=errors[:30],tensors_compared=tensors[0],pid=os.getpid(),physical_gpu_id=a.physical_gpu_id,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write(a.output/'report.json',report)
        if errors:raise AssertionError(errors[:10])
    finally:
        stop.set();thread.join(timeout=10)


if __name__=='__main__':main()
