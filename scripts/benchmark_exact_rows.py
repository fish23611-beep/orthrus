#!/usr/bin/env python3
"""Independent paired CUDA ablation of identical sequential ATen row loops."""
import json
import os
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import torch
from mstc.exact_row_linear import FusedSheetProjection

def main():
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(78)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for count in [16,256,1024,4096]:
        inputs=torch.randn(512,67,device='cuda')
        weight0=torch.randn(100,67,device='cuda');bias0=torch.randn(100,device='cuda')
        features=[torch.randn(count,67,device='cuda') for _ in range(3)]
        specs=tuple((x,torch.arange(count,device='cuda'),count) for x in features)
        gradients=[torch.randn(n,100,device='cuda') for n in [512,count,count,count]]
        for iteration in range(12):
            states={}
            for name in (['python','native'] if iteration%2==0 else ['native','python']):
                os.environ['MSTC_EXACT_ROW_BACKEND']=name
                w=weight0.clone().requires_grad_();b=bias0.clone().requires_grad_()
                torch.cuda.synchronize();mark=time.perf_counter()
                out=FusedSheetProjection.apply(inputs,w,b,specs)
                torch.autograd.backward(out,gradients)
                torch.cuda.synchronize();seconds=time.perf_counter()-mark
                states[name]=[*(x.detach().clone() for x in out),w.grad.clone(),b.grad.clone()]
                if iteration>=2:rows.append(dict(count=count,iteration=iteration,backend=name,wall_seconds=seconds))
            assert all(torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8)) for x,y in zip(states['python'],states['native'])),f'nonzero difference at {count}/{iteration}'
    report=dict(status='PASS',rows=rows,summary=[])
    for count in [16,256,1024,4096]:
        means={name:statistics.mean(r['wall_seconds'] for r in rows if r['count']==count and r['backend']==name) for name in ['python','native']}
        report['summary'].append(dict(count=count,**means,speedup=means['python']/means['native']))
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary']),flush=True)
if __name__=='__main__':main()
