#!/usr/bin/env python3
"""Serial, predeclared bounded benchmarks; never dispatches a formal TEST."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--wait-job',type=Path,required=True);a=p.parse_args()
    jobs=[('baseline_early',['--windows','3','--golden']),
          ('optimized_late',['--dense-bytes',str(48*1024**3),'--sampler-threads','16',
                             '--start-window','113','--windows','3','--warm-repeat'])]
    receipt=a.evidence/'matrix_status.json'
    def save(**kw):receipt.write_text(json.dumps(kw,indent=2))
    save(status='WAITING_OWN_BENCHMARK',waiting=str(a.wait_job),jobs=jobs)
    while not (a.wait_job/'exit_code').exists():time.sleep(5)
    if int((a.wait_job/'exit_code').read_text()):raise ValueError('prerequisite bounded benchmark failed')
    probe=a.evidence/'fixed_team_probe';probe.mkdir(exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MSTC_RCD_SAMPLER_BACKEND='native',MSTC_RCD_CATALOGUE='1',MSTC_RCD_DELTA_STATE='1',MSTC_RCD_HASH_BACKEND='avx2',MSTC_RCD_SAMPLER_THREADS='16')
    with (probe/'worker.log').open('x') as log:
        proc=subprocess.Popen(['nohup',sys.executable,str(ROOT/'scripts/probe_test_2h_fixed_team.py'),'--output',str(probe/'result')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        save(status='RUNNING',job='fixed_team_probe',worker_pid=proc.pid);code=proc.wait()
    (probe/'exit_code').write_text(str(code))
    if code:return code
    measured=json.loads((probe/'result/report.json').read_text())
    # Predeclared screen: improve the known hot context by >=20%, aggregate
    # candidate time by >=10%, and regress no context by more than 10%.
    ratios=[]
    import statistics
    old_times=[];new_times=[]
    for r in measured['trials']:
        old=statistics.median(r['variants']['frozen']['seconds'][1:])
        new=statistics.median(r['variants']['fixed_team']['seconds'][1:]);ratios.append(old/new)
        old_times.append(old);new_times.append(new)
    adopted=min(ratios)>=.9 and ratios[1]>=1.2 and sum(old_times)/sum(new_times)>=1.1
    if adopted:
        jobs.insert(1,('optimized_fixed_early',['--dense-bytes',str(48*1024**3),'--sampler-threads','16','--fixed-team','--windows','3','--warm-repeat']))
        jobs[-1][1].append('--fixed-team')
    save(status='PROBE_DONE',candidate_speedups=ratios,fixed_team_adopted=adopted)
    for name,extra in jobs:
        apps=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        if apps:raise ValueError('GPU 1 occupied, will not interfere: '+apps)
        job=a.evidence/name
        cmd=['nohup',sys.executable,str(ROOT/'scripts/run_test_2h_job.py'),'--job',str(job)]+extra
        with (a.evidence/(name+'.nohup.log')).open('x') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            save(status='RUNNING',job=name,supervisor_pid=proc.pid,command=cmd)
            code=proc.wait()
        if code:save(status='FAILED',job=name,exit_code=code);return code
    save(status='COMPLETED',jobs=[n for n,_ in jobs],exit_code=0)
    return 0


if __name__=='__main__':raise SystemExit(main())
