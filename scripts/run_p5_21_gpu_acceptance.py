#!/usr/bin/env python3
"""一次性串行GPU验收控制器；配合nohup/setsid，保存真实退出码，可验证身份后取消。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

REPO=Path(__file__).resolve().parents[1]
PYTHON='/home/yby/mstc/envs/mstc-pids/bin/python'
SNAPSHOTS=Path('/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517')

def now():return datetime.now().astimezone().isoformat()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=['THEIA_E3','THEIA_E5'],default=['THEIA_E3','THEIA_E5']);p.add_argument('--wait-for-free',action='store_true');p.add_argument('--throughput-only',action='store_true');p.add_argument('--batches',type=int,default=3);p.add_argument('--memory-audit',action='store_true');p.add_argument('--memory-only',action='store_true');p.add_argument('--models',nargs='+',choices=['A','B'],default=['A','B']);p.add_argument('--stages',nargs='+',choices=['Early','Middle','Late'],default=['Early','Middle','Late']);p.add_argument('--repeats',type=int,default=3);p.add_argument('--cancel',action='store_true');a=p.parse_args();root=a.output.resolve()
    if a.cancel:
        state=json.loads((root/'controller.json').read_text());pid=state['pid'];proc=Path(f'/proc/{pid}')
        if not proc.exists():print('验收控制器已退出');return 0
        cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode();start=(proc/'stat').read_text().split()[21]
        if str(root) not in cmd or 'run_p5_21_gpu_acceptance.py' not in cmd or start!=state['proc_start_ticks']:raise RuntimeError('控制器身份不匹配，拒绝发送信号')
        os.kill(pid,signal.SIGTERM);print('已请求取消本轮验收控制器；不会向正式PID发信号。');return 0
    if os.environ.get('GPU_EXECUTION_AUTHORIZATION')!='1':raise PermissionError('GPU_EXECUTION_AUTHORIZATION required')
    root.mkdir(parents=True,exist_ok=False)
    state=dict(pid=os.getpid(),wrapper_pid=os.getppid(),proc_start_ticks=Path('/proc/self/stat').read_text().split()[21],started_at=now(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),datasets=a.datasets,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},status='STARTING',steps=[])
    write(root/'controller.json',state);child=None;cancelled=False;done=threading.Event()
    def cancel(sig,frame):
        nonlocal cancelled
        cancelled=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
    def sample():
        with (root/'gpu_samples.jsonl').open('a') as h:
            while not done.is_set():
                try:
                    q=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=10)
                    h.write(json.dumps(dict(time=now(),gpu=q))+'\n');h.flush()
                except Exception as e:h.write(json.dumps(dict(time=now(),error=str(e)))+'\n')
                done.wait(1)
    sampler=threading.Thread(target=sample,daemon=True);sampler.start();rc=0
    def execute(name,command,gpu):
        nonlocal child
        if cancelled:raise InterruptedError('CANCELLED')
        env=os.environ.copy();env.update(GPU_EXECUTION_AUTHORIZATION='1',CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(REPO/'src')+':'+str(REPO))
        step=dict(name=name,started_at=now(),physical_gpu=gpu,command=command,status='RUNNING');state['steps'].append(step);state.update(status='RUNNING',active_step=name);write(root/'controller.json',state)
        with (root/(name+'.log')).open('w') as log:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT);step['pid']=child.pid;write(root/'controller.json',state)
            if cancelled and child.poll() is None:child.terminate()
            code=child.wait()
        child=None;step.update(exit_code=code,finished_at=now(),status='PASS' if code==0 else 'FAIL');write(root/'controller.json',state)
        if code:raise RuntimeError(f'{name} returned {code}')
    try:
        for dataset in a.datasets:
            gpu=0 if dataset=='THEIA_E3' else 1
            while True:
                busy=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
                if not busy:break
                state.update(status='BLOCKED_GPU_BUSY',busy_pids=busy);write(root/'controller.json',state)
                if not a.wait_for_free:rc=75;return rc
                if cancelled:raise InterruptedError('CANCELLED')
                time.sleep(10)
            if dataset==a.datasets[0] and not a.throughput_only and not a.memory_only:execute('cuda_regression',[PYTHON,'-u','scripts/p521_gpu_regression.py','--physical-gpu-id',str(gpu),'--output',str(root/'cuda_regression')],gpu)
            common=[PYTHON,'-u','scripts/benchmark_p5_21_long_history.py','--repo',str(REPO),'--dataset',dataset,'--device','cuda','--physical-gpu-id',str(gpu),'--snapshots',str(SNAPSHOTS/('compact_E3' if gpu==0 else 'compact_E5')),'--compare-reference','--warmup','3','--batches',str(a.batches),'--repeats',str(a.repeats),'--models',*a.models,'--stages',*a.stages]
            for mode in (() if a.memory_only else ('throughput',) if a.throughput_only else ('trace','throughput','profile')):
                folder=root/(dataset+'_'+mode);command=common+['--output',str(folder)]
                if mode!='throughput':command+=['--'+mode]
                if mode=='trace':command+=['--batches','2']
                execute(dataset+'_'+mode,command,gpu)
                if mode=='trace':execute(dataset+'_compare',[PYTHON,'scripts/compare_p5_21_traces.py',str(folder),'--output',str(root/(dataset+'_equivalence.json'))],gpu)
            if a.memory_audit or a.memory_only:execute(dataset+'_memory',[PYTHON,'-u','scripts/p521_gpu_memory_audit.py','--dataset',dataset,'--physical-gpu-id',str(gpu),'--snapshots',str(SNAPSHOTS/('compact_E3' if gpu==0 else 'compact_E5')),'--output',str(root/(dataset+'_memory'))],gpu)
        state['status']='COMPLETE'
    except BaseException as error:
        rc=143 if cancelled else 1;state.update(status='CANCELLED' if cancelled else 'FAIL',error=repr(error));print(repr(error),flush=True)
    finally:
        done.set();sampler.join(timeout=12);state.update(finished_at=now(),exit_code=rc);write(root/'controller.json',state);(root/'exit_code.tmp').write_text(str(rc)+'\n');(root/'exit_code.tmp').replace(root/'exit_code')
    return rc
if __name__=='__main__':sys.exit(main())
