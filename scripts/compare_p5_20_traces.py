#!/usr/bin/env python3
"""Compare bounded reference/optimized CUDA evidence, requiring bitwise equality."""
import argparse
import json
from pathlib import Path
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('optimized',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report={}
    for model in ('A','B'):
        aa=torch.load(args.baseline/f'{model}_trace.pt',weights_only=False,map_location='cpu')
        bb=torch.load(args.optimized/f'{model}_trace.pt',weights_only=False,map_location='cpu')
        assert len(aa)==len(bb)
        metrics={k:dict(max_absolute_error=0.,max_relative_error=0.) for k in ('losses','gradients','parameters')}
        for a,b in zip(aa,bb):
            for key in ('batch','discrete','history','candidate_state'):assert a[key]==b[key],(model,key)
            for group in metrics:
                assert a[group].keys()==b[group].keys()
                for key,value in a[group].items():
                    other=b[group][key]
                    difference=(value.double()-other.double()).abs()
                    absolute=float(difference.max()) if difference.numel() else 0.
                    relative=float((difference/value.double().abs().clamp_min(torch.finfo(torch.float64).tiny)).max()) if difference.numel() else 0.
                    metrics[group]['max_absolute_error']=max(metrics[group]['max_absolute_error'],absolute)
                    metrics[group]['max_relative_error']=max(metrics[group]['max_relative_error'],relative)
                    assert torch.equal(value,other),(model,group,key,absolute,relative)
        report[model]=dict(batches=len(aa),discrete_exact=True,**metrics)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
