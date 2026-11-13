#!/usr/bin/env python3
"""单进程紧凑化长历史快照；复制值并严格验证，不改变历史前缀。"""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from p521_support import pack_catalogue,unpack_catalogue,load_snapshot,digest

p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
from p521_resource_guard import acquire_validation_lock
resource_lock=acquire_validation_lock()
a.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1)
results={}
for stage in ('Early','Middle','Late'):
    start=perf_counter();old=load_snapshot(a.source/f'{stage}.pt')
    expected=digest(old['catalogue']);history=digest(old['history'])
    packed=pack_catalogue(old['catalogue']);decoded=unpack_catalogue(packed)
    assert digest(decoded)==expected
    del decoded;old.pop('catalogue');old['catalogue_packed']=packed;old['compact_catalogue_sha256']=expected
    old['snapshot_format']='p521_compact_v1'
    target=a.output/f'{stage}.pt';torch.save(old,target);del packed,old;gc.collect()
    restored=load_snapshot(target)
    assert digest(restored['catalogue'])==expected and digest(restored['history'])==history
    results[stage]=dict(source=str(a.source/f'{stage}.pt'),output=str(target),source_bytes=(a.source/f'{stage}.pt').stat().st_size,
        compact_bytes=target.stat().st_size,seconds=perf_counter()-start,history_exact=True,catalogue_exact=True,
        next_batch_index=restored['next_batch_index'],prefix_events=restored['prefix_events'],catalogue_nodes=len(restored['catalogue']['nodes']))
    del restored;gc.collect()
    (a.output/'compact_report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(json.dumps(dict(stage=stage,**results[stage]),ensure_ascii=False),flush=True)
