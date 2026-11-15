#!/usr/bin/env python3
"""只读监控正式 wrapper/Python、GPU、CPU 与训练进度；不自动重启。"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--launcher',type=Path,required=True);p.add_argument('--gpu',type=int,choices=[0,1],required=True)
a=p.parse_args();previous=None
while True:
    row=dict(time=datetime.now(timezone.utc).isoformat())
    for name in ('pid','python_pid','exit_code','finished_at'):
        path=a.launcher/name
        if path.exists():row[name]=path.read_text().strip()
    pid=row.get('python_pid')
    if pid:
        row['process']=subprocess.run(['ps','-p',pid,'-o','user,pid,ppid,etime,time,pcpu,pmem,rss,state,args'],capture_output=True,text=True).stdout
    row['gpu']=subprocess.run(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid,utilization.gpu,memory.used,power.draw','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    status=a.launcher.parent/'seed_0/status.json'
    if status.exists():
        try:
            row['progress']=json.loads(status.read_text());current=row['progress']
            if previous and previous.get('epoch')==current.get('epoch') and previous.get('stage')==current.get('stage')=='TRAIN':
                delta=(datetime.fromisoformat(current['updated_at'])-datetime.fromisoformat(previous['updated_at'])).total_seconds()
                if delta>0:row['events_s']=(current['events']-previous['events'])/delta
            previous=current
        except (ValueError,KeyError):row['progress_read_retry']=True
    if 'exit_code' not in row and pid and not Path('/proc',pid).exists():
        row['alert']='Python 已不存在但尚无退出回执；请检查 wrapper，禁止自动重启'
    with (a.launcher/'resource_monitor.jsonl').open('a') as handle:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    if 'exit_code' in row:break
    time.sleep(60)
