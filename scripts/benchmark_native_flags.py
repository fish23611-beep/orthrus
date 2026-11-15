#!/usr/bin/env python3
"""Isolated integer-only compiler-target probe, never replaces loaded sampler."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import sysconfig
import time
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/stage2/runtime/compiler_probe';R.mkdir(parents=True,exist_ok=False)
source=ROOT/'src/mstc/native/rcd_native.cpp'
mods={};receipts={}
for name,flags in [('generic',[]),('native',['-march=native'])]:
    p=R/name;p.mkdir();target=p/('_rcd_native'+sysconfig.get_config_var('EXT_SUFFIX'))
    cmd=['g++','-std=c++17','-O3','-shared','-fPIC','-pthread','-fopenmp','-I'+sysconfig.get_path('include'),*flags,str(source),'-o',str(target)]
    subprocess.run(cmd,check=True)
    spec=importlib.util.spec_from_file_location(name+'._rcd_native',target)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mods[name]=mod
    receipts[name]=dict(command=cmd,binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
nodes=list(range(100000));prefix=b'rcd_sampler_v1|0|8000000|';values={};rows=[]
for iteration in range(10):
    for name in (['generic','native'] if iteration%2==0 else ['native','generic']):
        mark=time.perf_counter();out=mods[name].rank_many(prefix,nodes);seconds=time.perf_counter()-mark
        if iteration>1:rows.append(dict(backend=name,seconds=seconds))
        values[name]=out
    assert values['generic']==values['native']
for i,node in enumerate(nodes):assert values['native'][i]==hashlib.blake2b(prefix+str(node).encode(),digest_size=16).digest()
means={name:statistics.mean(x['seconds'] for x in rows if x['backend']==name) for name in mods}
report=dict(status='PASS',candidates=100000,rows=rows,means=means,speedup=means['generic']/means['native'],build=receipts)
(ROOT/'reports/stage2/evidence/compiler_probe.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(means),report['speedup'])
