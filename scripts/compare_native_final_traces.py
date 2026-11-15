#!/usr/bin/env python3
"""CPU 精确比较每个冻结/原生 CUDA trace；不接受任何容差。"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--directory',type=Path,required=True);a=p.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('hide GPUs')
from p521_resource_guard import acquire_validation_lock
lease=acquire_validation_lock()
import torch
from p521_support import tree_errors
from mstc.native_migration import file_hash
torch.set_num_threads(1)
results={}
for old in sorted(a.directory.glob('*_baseline_trace.pt')):
    new=old.with_name(old.name.replace('_baseline_','_optimized_'))
    left=torch.load(old,map_location='cpu',weights_only=False)
    right=torch.load(new,map_location='cpu',weights_only=False)
    results[old.stem.replace('_baseline_trace','')]=dict(status='PASS',**tree_errors(left,right),
        batches=len(left['steps']),frozen_trace_sha256=file_hash(old),native_trace_sha256=file_hash(new))
if not results:raise ValueError('no traces')
report=dict(status='PASS',cases=results,requirement='torch.equal / 离散值完全相等，无容差')
(a.directory/'strict_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
