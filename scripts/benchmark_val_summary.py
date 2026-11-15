#!/usr/bin/env python3
"""Isolate VAL bookkeeping from model compute; keep per-batch fsum order."""
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
import torch
from torch_geometric.data import TemporalData
from benchmark_stage2 import frozen
from mstc.paired_experiment import validation_objective


def main():
    torch.set_num_threads(1);torch.manual_seed(83)
    n=512
    b=TemporalData(src=torch.arange(n),dst=torch.arange(n)+1,t=torch.arange(n),global_event_index=torch.arange(n),src_type=torch.zeros(n,dtype=torch.long),dst_type=torch.ones(n,dtype=torch.long),edge_type_index=torch.arange(n)%10)
    valid=torch.arange(n)%3!=0
    rel=torch.rand(n);typ=torch.rand(n)
    out=dict(relation_valid=valid,loss_type=typ,loss_rcd=rel,score_raw=typ,score_relation=rel.masked_fill(~valid,torch.nan),candidate_count=torch.full((n,),4))
    class Model:
        def eval(self):pass
        def __call__(self,*args,**kwargs):return out
    class Source:
        def batches(self,*args):
            for _ in range(100):yield b.clone()
    old=frozen('paired_experiment');times=[]
    for r in range(8):
        results={}
        for key in (['baseline','candidate'] if r%2==0 else ['candidate','baseline']):
            mark=time.perf_counter()
            if key=='baseline':result=old.val_objective(old.score_batches(Model(),Source(),None,'val',None,torch.device('cpu')))
            else:result=validation_objective(Model(),Source(),None,None,torch.device('cpu'))
            seconds=time.perf_counter()-mark;results[key]=result
            if r>0:times.append(dict(variant=key,seconds=seconds,batches=100))
        assert results['baseline']==results['candidate']
    means={k:statistics.mean(x['seconds']/100 for x in times if x['variant']==k) for k in ['baseline','candidate']}
    p=ROOT/'reports/stage2/evidence/val_summary_micro.json'
    p.write_text(json.dumps(dict(status='PASS',timings=times,mean_seconds_per_batch=means,speedup=means['baseline']/means['candidate'],scope='CPU bookkeeping only, frozen model outputs; not complete VAL'),indent=2)+'\n')
    print(means)
if __name__=='__main__':main()
