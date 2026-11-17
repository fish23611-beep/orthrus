#!/usr/bin/env python3
"""Read-only reconstruction of frozen run timing; no assumed phase durations."""
import argparse
from datetime import datetime
import json
from pathlib import Path


def audit(root):
    rows = [json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines()]
    dt = lambda r: datetime.fromisoformat(r['updated_at'])
    first = lambda stage: next(r for r in rows if r['stage']==stage)
    end = lambda stage: next(r for r in reversed(rows) if r['stage']==stage)
    stages = ['INITIALIZING','PREPARE_TRAIN_VAL_REPLAY','CHECKPOINT_LOADED','RESET_FULL_TRAIN_VAL_REPLAY','TEST_CAUSAL_SCORING','TEST_SCORING_DONE','FINAL_COVERAGE_AND_METRICS_AUDIT','EVALUATION_DONE_PENDING_WRAPPER_AUDIT']
    transitions = [first(s) for s in stages]
    intervals = [dict(start=a['stage'],end=b['stage'],seconds=(dt(b)-dt(a)).total_seconds()) for a,b in zip(transitions,transitions[1:])]
    scoring = [r for r in rows if r['stage']=='TEST_CAUSAL_SCORING' and r.get('batches',0)>0]
    unique = {r['batches']:r for r in scoring}; scored = [unique[k] for k in sorted(unique)]
    chunks=[]; previous=first('TEST_CAUSAL_SCORING')
    for row in scored:
        if row['batches']%1000: continue
        seconds=(dt(row)-dt(previous)).total_seconds(); batches=row['batches']-previous['batches']; events=row['events']-previous['events']
        chunks.append(dict(first_batch=previous['batches'],last_batch=row['batches'],seconds=seconds,events=events,events_per_second=events/seconds,mean_batch_seconds=seconds/batches))
        previous=row
    marker=unique[26400];done=first('TEST_SCORING_DONE');worker=end('EVALUATION_DONE_PENDING_WRAPPER_AUDIT')
    files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file() and ('evaluation' in p.parts or 'launcher' in p.parts)}
    runtime=json.loads((root/'launcher/runtime.json').read_text())
    return dict(source=str(root),intervals=intervals,thousand_batch_intervals=chunks,last_7_71_percent=dict(events=done['events']-marker['events'],scoring_and_inline_export_seconds=(dt(done)-dt(marker)).total_seconds(),post_scoring_worker_seconds=(dt(worker)-dt(done)).total_seconds()),worker_seconds=(dt(worker)-dt(rows[0])).total_seconds(),wrapper=runtime,files=files,unknown=['historical RSS/CPU/GPU utilization/swap/GC','individual final audit subphases; file mtime is supporting evidence only','pure GPU time vs inline CSV and calibration in old scoring'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.run),ensure_ascii=False,indent=2))
