#!/usr/bin/env python3
"""Sequential finite experiment queue. No formal evaluator or training is launched."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=Path('/mnt/datadisk/yby/mstc/artifacts/test_performance_v2_20261117');PYTHON='/home/yby/mstc/envs/mstc-pids/bin/python'
rows=[]
while not (BASE/'long_baseline_r2/exit_code').is_file():time.sleep(5)
code=int((BASE/'long_baseline_r2/exit_code').read_text())
if code:raise SystemExit('baseline failed: '+str(code))
for job,extra in [('long_compact_passive',['--passive','--compact','--batches-per-window','400','--profile-batches']),('postprocess',['--script','benchmark_e5_postprocess_v2.py','--full']),('input_io',['--script','audit_e5_input_io_v2.py'])]:
    cmd=[PYTHON,str(ROOT/'scripts/run_e5_v2_job.py'),'--job',str(BASE/job)]+extra
    tick=time.time();print(json.dumps(dict(stage='start',job=job,command=cmd)),flush=True)
    result=subprocess.run(cmd);rows.append(dict(job=job,exit_code=result.returncode,seconds=time.time()-tick))
    (BASE/'followups.json').write_text(json.dumps(rows,indent=2))
    if result.returncode:raise SystemExit(result.returncode)
