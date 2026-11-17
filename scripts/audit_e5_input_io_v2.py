#!/usr/bin/env python3
"""Read each frozen input once; compare SHA256 and report per-file disk throughput."""
import argparse,hashlib,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
gold=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1')
data=json.loads((gold/'acceptance/data_audit.json').read_text());labels=json.loads((gold/'acceptance/label_audit.json').read_text());records=data['windows']+[data['manifest'],data['statistics']]+labels['sources']
started=time.perf_counter();rows=[]
with (a.output/'files.jsonl').open('x') as log:
 for record in records:
    path=Path(record['path']);before=path.stat();tick=time.perf_counter();digest=hashlib.sha256()
    with path.open('rb',buffering=4*1024**2) as handle:
        for block in iter(lambda:handle.read(4*1024**2),b''):digest.update(block)
    seconds=time.perf_counter()-tick;after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)==(record['bytes'],record['mtime_ns'])
    assert digest.hexdigest()==record['sha256'],str(path)
    row=dict(path=str(path),split=record.get('split'),bytes=before.st_size,seconds=seconds,sha256=digest.hexdigest());rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
report=dict(status='PASS',seconds=time.perf_counter()-started,bytes=sum(r['bytes'] for r in rows),files=len(rows),all_frozen_input_sha256_exact=True,rows=rows)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
