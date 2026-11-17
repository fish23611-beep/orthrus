#!/usr/bin/env python3
"""CPU-only controlled OpenMP wait-policy ablation, unrelated to TEST throughput."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from mstc.native_sampler import _fixed_team_extension
native=_fixed_team_extension();cat=native.catalogue_new()
for node in range(60000):native.catalogue_add(cat,1,7,node,0)
rows=[];digest=hashlib.sha256()
for repeat in range(3):
 t=time.perf_counter()
 for i in range(200):
    ranked=native.catalogue_select(cat,('mstc-v1|0|'+str(i)+'|').encode(),1,7,4,1,-1,-2,(),0,None)
    digest.update(repr(ranked).encode())
    # Match the master-thread CPU preparation between ranking queries.
    sum(x*x for x in range(1500))
 rows.append(time.perf_counter()-t)
report=dict(seconds=rows,queries_per_repeat=200,pool_nodes=60000,result_sha256=digest.hexdigest(),environment={k:v for k,v in os.environ.items() if k.startswith(('OMP_','GOMP_','MSTC_RCD'))},scope='controlled native query microbenchmark, never E5 wall-clock')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
