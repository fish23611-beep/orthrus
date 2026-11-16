#!/usr/bin/env python3
"""Detached, GPU-1-only bounded measurement supervisor; never starts a trainer."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
SCRIPTS={'stage3_profile.py','stage3_universe_audit.py','stage3_paired_val.py','stage3_history_micro.py','stage3_full_val.py','stage3_benchmark.py','stage3_cache_audit.py','stage3_sustained.py'}


def now():return datetime.now(timezone.utc).isoformat()


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--after',type=Path);p.add_argument('--wait-for-lock',action='store_true');p.add_argument('--cpu',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--output',type=Path,required=True)
 p.add_argument('script',choices=sorted(SCRIPTS));p.add_argument('args',nargs=argparse.REMAINDER)
 a=p.parse_args();receipt=Path(str(a.output)+'.launcher')
 if a.cpu and a.script not in ('stage3_cache_audit.py','stage3_history_micro.py','stage3_universe_audit.py'):raise ValueError('CPU mode is only for the bounded candidate/history audit')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',GPU_EXECUTION_AUTHORIZATION='1',
          CUBLAS_WORKSPACE_CONFIG=':4096:8',MSTC_RCD_SAMPLER_BACKEND='native',
          MSTC_RCD_CATALOGUE='1',MSTC_RCD_SAMPLER_THREADS='8',MSTC_EXACT_ROW_BACKEND='native',
          MSTC_TRAIN_PIPELINE='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
          PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
 if a.cpu:env['CUDA_VISIBLE_DEVICES']=''
 cmd=[sys.executable,str(ROOT/'scripts'/a.script),'--output',str(a.output),*a.args]
 if not a.worker:
  if a.output.exists() or receipt.exists():raise ValueError('new output required')
  receipt.mkdir(parents=True)
  (receipt/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
  (receipt/'git').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True))
  with (receipt/'measurement.log').open('w') as log:
   child=subprocess.Popen(['nohup',sys.executable,str(Path(__file__).resolve()),*(['--cpu'] if a.cpu else []),*(['--wait-for-lock'] if a.wait_for_lock else []),*(['--after',str(a.after)] if a.after else []),'--worker','--output',str(a.output),a.script,*a.args],
                          cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  (receipt/'pid').write_text(str(child.pid)+'\n');print(json.dumps(dict(wrapper_pid=child.pid,receipt=str(receipt))));return
 (receipt/'started_at').write_text(now()+'\n')
 result=1
 try:
  if a.after:
   while not (a.after/'exit_code').exists():time.sleep(5)
   if (a.after/'exit_code').read_text().strip()!='0':raise RuntimeError('dependency failed; bounded measurement not started')
  with open('/tmp/p5_21_cpu_validation.lock' if a.cpu else '/tmp/p5_19_gpu_1.lock','a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX | (0 if a.wait_for_lock else fcntl.LOCK_NB))
   busy=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
   free=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if not a.cpu and (busy or free<18000):raise RuntimeError('GPU1 busy or insufficient VRAM; no other process signalled')
   (receipt/'python_started_at').write_text(now()+'\n')
   child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL)
   (receipt/'python_pid').write_text(str(child.pid)+'\n');result=child.wait()
 finally:
  (receipt/'finished_at').write_text(now()+'\n')
  (receipt/'exit_code').write_text(str(result)+'\n')
 raise SystemExit(result)


if __name__=='__main__':main()
