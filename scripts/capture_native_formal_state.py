#!/usr/bin/env python3
"""正式任务只读快照；交叉核验进程、GPU、manifest 和文件 SHA。"""
from datetime import datetime
import json
from pathlib import Path
import pwd
import statistics
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstc.native_migration import file_hash

def process(pid):
    path=Path('/proc',str(pid))
    if not path.exists():return dict(pid=pid,exists=False)
    return dict(pid=pid,exists=True,user=pwd.getpwuid(path.stat().st_uid).pw_name,
                cmdline=path.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode(),
                stat=path.joinpath('stat').read_text())

report=dict(observed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),datasets={})
for dataset,root in [('THEIA_E3','seed0_ab_fast_20261114_170509'),('THEIA_E5','seed0_ab_fast_e5b_20261115_152318')]:
    base=Path('/mnt/datadisk/yby/mstc/artifacts')/root/dataset;run=base/'seed_0';launcher=base/'launcher'
    status=json.loads((run/'status.json').read_text())
    receipt={p.name:p.read_text().strip() for p in launcher.iterdir() if p.name in ('pid','python_pid','exit_code','finished_at','started_at')}
    current=dict(status=status,receipts=receipt,processes={name:process(int(receipt[name])) for name in ('pid','python_pid') if name in receipt})
    manifest=run/'B/training_manifest.json'
    if manifest.exists():
        rows=json.loads(manifest.read_text())['epochs'];current['manifest_sha256']=file_hash(manifest)
        current['complete_epochs']=[]
        for row in rows:
            actual=file_hash(row['checkpoint']['path'])
            if actual!=row['checkpoint']['sha256']:raise ValueError('formal checkpoint hash mismatch')
            current['complete_epochs'].append(dict(row,actual_sha256=actual))
    else:current['complete_epochs']=[]
    current['checkpoint_files']=[str(p) for p in (run/'B').glob('epoch_*/checkpoint.pt')]
    progress=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
    train=[r for r in progress if r.get('stage')=='TRAIN' and r.get('epoch')==status.get('epoch') and r.get('batch',0)>0]
    intervals=[]
    recent=train[-11:]
    for left,right in zip(recent,recent[1:]):
        dt=(datetime.fromisoformat(right['updated_at'])-datetime.fromisoformat(left['updated_at'])).total_seconds()
        if dt>0 and right['batch']>left['batch']:
            intervals.append(dict(start_batch=left['batch'],end_batch=right['batch'],seconds=dt,
                 seconds_per_batch=dt/(right['batch']-left['batch']),events_s=(right['events']-left['events'])/dt))
    current['recent_intervals']=intervals
    if intervals:current['median_recent_seconds_per_batch']=statistics.median(r['seconds_per_batch'] for r in intervals)
    report['datasets'][dataset]=current
report['gpu']=subprocess.check_output(['nvidia-smi'],text=True)
report['git']={}
for repo in [ROOT,Path('/home/yby/mstc/code/orthrus-ab-fast'),Path('/home/yby/mstc/code/orthrus-e3b-sampler-fast'),Path('/home/yby/mstc/code/orthrus-e5b-runtime-diagnosis')]:
    report['git'][str(repo)]={name:subprocess.check_output(['git',*args],cwd=repo,text=True).strip() for name,args in
        [('head',['rev-parse','HEAD']),('branch',['branch','--show-current']),('status',['status','--short'])]}
Path(sys.argv[1]).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({d:dict(epoch=r['status'].get('epoch'),batch=r['status'].get('batch'),
                         completed_epochs=len(r['complete_epochs']),receipts=r['receipts']) for d,r in report['datasets'].items()},ensure_ascii=False))
