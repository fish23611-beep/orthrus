#!/usr/bin/env bash
# 只读：不创建文件，不发送信号，不修改训练状态。
set -euo pipefail
p520_python=${P519_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
if (($#)); then
  p520_root=$1
else
  p520_root=$(find /mnt/datadisk/yby/mstc/artifacts -maxdepth 1 -type d -name 'p5_20_optimized_*' | sort | tail -1)
fi
[[ -n "$p520_root" && -d "$p520_root" ]]
"$p520_python" - "$p520_root" <<'PY'
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
print(f'运行目录：{root}')
for dataset in ('THEIA_E3', 'THEIA_E5'):
    base = root/dataset; launch = base/'launcher'; run = base/'seed_0'
    def read(path):
        return path.read_text().strip() if path.exists() else '尚无'
    state = json.loads(read(run/'status.json')) if (run/'status.json').exists() else {}
    pid = read(launch/'python_pid')
    print(f'\n{dataset}：GPU={state.get("physical_gpu_id")} 状态={state.get("status")} 阶段={state.get("stage")} 模型={state.get("model")} '
          f'Epoch={state.get("epoch")} Batch={state.get("batch")} events={state.get("events")}')
    print(f'Python PID={pid} wrapper PID={read(launch/"pid")} 真实退出码={read(launch/"exit_code")}')
    if pid.isdigit():
        result = subprocess.run(['ps','-p',pid,'-o','pid,ppid,etime,time,pcpu,rss,args'],capture_output=True,text=True)
        print(result.stdout.strip() or '进程已退出；以上状态文件可能是退出前最后快照')
    print(f'checkpoint 数量={len(list(run.glob("[AB]/epoch_*/checkpoint.pt")))}')
    progress = run/'progress.jsonl'
    recent = []
    if progress.exists():
        # 每100 Batch一条，读尾部即可；避免扫描长期日志。
        with progress.open('rb') as handle:
            handle.seek(max(0, progress.stat().st_size-262144))
            for line in handle:
                try: row=json.loads(line)
                except (ValueError,UnicodeDecodeError): continue
                if row.get('stage')=='TRAIN' and row.get('model')==state.get('model') and row.get('epoch')==state.get('epoch'):
                    recent.append(row)
    if state.get('stage')=='TRAIN' and len(recent)>1:
        a,b=recent[-2:]; seconds=(datetime.fromisoformat(b['updated_at'])-datetime.fromisoformat(a['updated_at'])).total_seconds()
        if seconds>0:
            age=(datetime.now().astimezone()-datetime.fromisoformat(b['updated_at'])).total_seconds()
            print(f'最近两个进度点吞吐={(b["events"]-a["events"])/seconds:.2f} events/s '
                  f'（区间 {seconds:.1f}s，末点距现在 {age:.1f}s）')
    else:
        print('最近吞吐：尚无同一 TRAIN Epoch 的两个进度点')
    manifest=run/state.get('model','A')/'training_manifest.json'
    if manifest.exists():
        rows=json.loads(manifest.read_text()).get('epochs',[])
        if rows:
            r=rows[-1]
            print(f'最近完整 Epoch={r["epoch"]} TRAIN耗时={r["train_seconds"]:.1f}s '
                  f'TRAIN吞吐={r["train_events"]/r["train_seconds"]:.2f} events/s（含VAL总耗时={r["epoch_seconds"]:.1f}s）')
    print('最近日志：', flush=True)
    log=launch/'training.log'
    if log.exists():
        subprocess.run(['tail','-n','4',str(log)],check=True)
    print(f'日志={log}\n退出码文件={launch/"exit_code"}', flush=True)
subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv'],check=True)
PY
