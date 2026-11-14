#!/usr/bin/env python3
"""逐位比较长历史输入/图/候选/损失/梯度/Adam/RNG/VAL与恢复证据。"""
import argparse
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from p521_support import tree_errors


def compare(folder,output):
    report={}
    for file in sorted(folder.glob('*_baseline_trace.pt')):
        case=file.name.removesuffix('_baseline_trace.pt')
        other=folder/(case+'_optimized_trace.pt')
        a=torch.load(file,map_location='cpu',weights_only=False)
        b=torch.load(other,map_location='cpu',weights_only=False)
        assert a['initial']==b['initial'] and a['checkpoint_exact'] and b['checkpoint_exact']
        assert len(a['steps'])==len(b['steps'])
        errors={k:dict(max_absolute_error=0.,max_relative_error=0.,tensors=0) for k in ('loss','gradients','parameters','optimizer','rng')}
        for step,(old,new) in enumerate(zip(a['steps'],b['steps'])):
            for key in ('event_hash','discrete','history','catalogue'):
                assert old[key]==new[key],(case,step,key)
            for key in errors:
                result=tree_errors(old[key],new[key],case+'/'+key)
                for field in ('max_absolute_error','max_relative_error'):errors[key][field]=max(errors[key][field],result[field])
                errors[key]['tensors']+=result['tensors']
        if 'checkpoint_continuation' in a or 'checkpoint_continuation' in b:
            errors['checkpoint_continuation']=tree_errors(a['checkpoint_continuation'],b['checkpoint_continuation'],case+'/continuation')
        errors['normal_val_probe']=tree_errors(a['val'],b['val'],case+'/val')
        report[case]=dict(steps=len(a['steps']),discrete_exact=True,checkpoint_exact=True,
            rcd_nonzero_gradient_steps=sum(any(k.startswith('rcd_head.') and bool(torch.count_nonzero(v)) for k,v in step['gradients'].items()) for step in a['steps']),
            gnn_nonzero_gradient_steps=sum(any(k.startswith('encoder.') and bool(torch.count_nonzero(v)) for k,v in step['gradients'].items()) for step in a['steps']),**errors)
    if not report:raise ValueError('没有成对取证文件')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();compare(args.folder,args.output)
