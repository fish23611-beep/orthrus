#!/usr/bin/env python3
"""Read-only resource monitor for this worktree's bounded benchmark processes."""
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/stage2/runtime'
previous={};ticks=os.sysconf('SC_CLK_TCK')
while not (R/'monitor.stop').exists():
    now=time.time();rows=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            cwd=(p/'cwd').resolve()
            if cwd != ROOT or not any(s in cmd for s in ['scripts/benchmark_stage2.py','scripts/benchmark_stage2_val.py','scripts/benchmark_exact_rows.py']):continue
            if not cmd.split()[0].endswith('python'):continue
            status=(p/'status').read_text().splitlines()
            threads=[]
            for task in (p/'task').iterdir():
                fields=(task/'stat').read_text().rsplit(')',1)[1].split()
                cpu=(int(fields[11])+int(fields[12]))/ticks
                key=(p.name,task.name);prev=previous.get(key);previous[key]=(now,cpu)
                if prev:threads.append(max(0,(cpu-prev[1])/(now-prev[0])))
            rows.append(dict(pid=int(p.name),rss_kib=int(next(x for x in status if x.startswith('VmRSS:')).split()[1]),threads=len(threads),active_threads=sum(x>.01 for x in threads),cpu_cores=sum(threads),top_thread_cores=sorted(threads,reverse=True)[:10]))
        except (OSError,ValueError,StopIteration):continue
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
    with (R/'resources.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=now,processes=rows,gpu=gpu,gpu_processes=processes))+'\n')
    time.sleep(5)
