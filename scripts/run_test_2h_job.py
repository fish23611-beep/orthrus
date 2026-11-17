#!/usr/bin/env python3
"""nohup supervisor for bounded benchmarks, persistent exit status."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PY='/home/yby/mstc/envs/mstc-pids/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--dense-bytes',default=str(24*1024**3))
    p.add_argument('--sampler-threads',default='8',choices=['1','4','8','16','24','32'])
    p.add_argument('--fixed-team',action='store_true')
    a,extra=p.parse_known_args();a.job.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ)
    for k in list(env):
        if k.startswith('MSTC_'):del env[k]
    training=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5/launcher/startup_environment.json')
    env.update(json.loads(training.read_text()))
    env.update(CUDA_VISIBLE_DEVICES='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MSTC_HISTORY_DENSE_MAX_BYTES=a.dense_bytes)
    env['MSTC_RCD_SAMPLER_THREADS']=a.sampler_threads
    env['MSTC_RCD_TEST_FIXED_TEAM']='1' if a.fixed_team else '0'
    # Persistent ranking cache remains off in benchmarks: measure actual work.
    env.pop('MSTC_CANDIDATE_CACHE_DIR',None)
    cmd=[PY,str(ROOT/'scripts/benchmark_test_2h.py'),'--output',str(a.job/'result')]+extra
    started=time.time()
    (a.job/'command.json').write_text(json.dumps(cmd))
    (a.job/'supervisor_pid').write_text(str(os.getpid()))
    with (a.job/'worker.log').open('x') as f:
        worker=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        (a.job/'worker_pid').write_text(str(worker.pid))
        code=worker.wait()
    (a.job/'exit_code').write_text(str(code)+'\n')
    (a.job/'status.json').write_text(json.dumps(dict(exit_code=code,seconds=time.time()-started,command=cmd)))
    return code


if __name__=='__main__':raise SystemExit(main())
