#!/usr/bin/env python3
"""Bounded final CPU-thread screen, after the main matrix and E3 audit."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);a=p.parse_args();e=a.evidence
    state=e/'thread_screen_status.json'
    def save(**kw):state.write_text(json.dumps(kw,indent=2))
    save(status='WAITING_MAIN_MATRIX_AND_E3_AUDIT')
    while not (e/'e3_saved_audit/exit_code').exists():time.sleep(5)
    if (e/'e3_saved_audit/exit_code').read_text().strip()!='0':raise ValueError('E3 read-only audit failed')
    first='optimized_fixed_early' if (e/'optimized_fixed_early/exit_code').exists() else 'optimized_early'
    reports=[json.loads((e/n/'result/report.json').read_text()) for n in (first,'optimized_late')]
    total_events=sum(r['events'] for r in reports)
    cold_rate=total_events/sum(r['scoring_seconds'] for r in reports)
    warm_rate=total_events/sum(r['warm']['seconds'] for r in reports)
    if min(cold_rate,warm_rate)>=3000:
        save(status='COMPLETED',reason='existing policy passed representative target; no extra tuning');return 0
    probe=e/'thread32_probe';probe.mkdir(exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MSTC_RCD_SAMPLER_BACKEND='native',MSTC_RCD_CATALOGUE='1',MSTC_RCD_DELTA_STATE='1',MSTC_RCD_HASH_BACKEND='avx2',MSTC_RCD_SAMPLER_THREADS='32')
    with (probe/'worker.log').open('x') as f:
        proc=subprocess.Popen(['nohup',sys.executable,str(ROOT/'scripts/probe_test_2h_fixed_team.py'),'--output',str(probe/'result')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        (probe/'worker_pid').write_text(str(proc.pid));save(status='RUNNING',job='thread32_probe',worker_pid=proc.pid);code=proc.wait()
    (probe/'exit_code').write_text(str(code))
    if code:save(status='FAILED',job='thread32_probe',exit_code=code);return code
    old=json.loads((e/'fixed_team_probe/result/report.json').read_text())
    new=json.loads((probe/'result/report.json').read_text())
    old_times=[];new_times=[]
    for before,after in zip(old['trials'],new['trials']):
        assert before['batch']==after['batch']
        assert before['variants']['fixed_team']['candidate_sha256']==after['variants']['fixed_team']['candidate_sha256']
        old_times.append(statistics.median(before['variants']['fixed_team']['seconds'][1:]))
        new_times.append(statistics.median(after['variants']['fixed_team']['seconds'][1:]))
    candidate_speedup=sum(old_times)/sum(new_times)
    # Thread count changes integer scheduling only. Benchmark it only after a
    # predeclared >=10% aggregate candidate benefit over the 16-thread probe.
    if candidate_speedup<1.1:
        save(status='COMPLETED',thread32_selected=False,candidate_speedup=candidate_speedup);return 0
    for name,start in [('optimized_32_early',0),('optimized_32_late',113)]:
        apps=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        if apps:raise ValueError('GPU 1 occupied, no interference: '+apps)
        cmd=['nohup',sys.executable,str(ROOT/'scripts/run_test_2h_job.py'),'--job',str(e/name),'--dense-bytes',str(48*1024**3),
             '--sampler-threads','32','--fixed-team','--start-window',str(start),'--windows','3','--warm-repeat']
        with (e/(name+'.nohup.log')).open('x') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            save(status='RUNNING',job=name,supervisor_pid=proc.pid,command=cmd);code=proc.wait()
        if code:save(status='FAILED',job=name,exit_code=code);return code
    save(status='COMPLETED',thread32_selected=True,candidate_speedup=candidate_speedup);return 0


if __name__=='__main__':raise SystemExit(main())
