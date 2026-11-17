"""Single detached nohup wrapper. No online monitor is needed for finalization."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_v1')
PYTHON=Path('/home/yby/mstc/envs/mstc-pids/bin/python')
GPU_UUID='GPU-78802eaf-12bf-2a2a-7c9d-22839c0b1162'


def now():return datetime.now(timezone.utc).isoformat()

def read(p):return json.loads(Path(p).read_text())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def save(p,d):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));os.replace(tmp,p)


def env_for(out=OUT):
    env=dict(os.environ)
    # Only the audited numerical/runtime switches are inherited from training.
    for k in list(env):
        if k.startswith('MSTC_'):del env[k]
    training=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5/launcher/startup_environment.json')
    env.update(read(training))
    env['MSTC_CANDIDATE_CACHE_DIR']=str(out/'runtime_candidate_cache')
    env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']='1'
    return env


def resources():
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows=[r.split(', ') for r in query.strip().splitlines()]
    gpu=next(r for r in rows if r[0]=='1')
    if gpu[1]!=GPU_UUID or int(gpu[3])<12000:raise ValueError('GPU 1 identity/free VRAM gate')
    apps=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if apps:raise ValueError('GPU 1 already has compute processes: '+apps)
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k in ('MemTotal','MemAvailable','SwapFree'):memory[k]=v.strip()
    if int(memory['MemAvailable'].split()[0])*1024<60*1024**3:raise ValueError('insufficient RAM')
    disk=os.statvfs(OUT.parent);free=disk.f_bavail*disk.f_frsize
    if free<150*1024**3:raise ValueError('insufficient output disk')
    return dict(time=now(),gpu=gpu,gpu_compute_pids=apps,memory=memory,output_free_bytes=free)


def seal_acceptance():
    if (OUT/'launcher').exists() or (OUT/'evaluation').exists():raise ValueError('output already launched')
    if read(OUT/'status.json')['status']!='PREFLIGHT_READY':raise ValueError('preflight incomplete')
    if (OUT/'acceptance/preflight_exit_code').read_text().strip()!='0':raise ValueError('preflight process exit code')
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:args=(proc/'cmdline').read_bytes().split(b'\0')
            except (OSError,PermissionError):continue
            if str(ROOT/'scripts/evaluate_e5_b.py').encode() in args and b'run' in args:
                raise ValueError('duplicate E5 TEST worker PID '+proc.name)
    tests=read(OUT/'acceptance/code_tests.json')
    if tests['exit_code']!=0:raise ValueError('code tests did not pass')
    for name in ('training_audit','data_audit','label_audit','smoke','freeze_audit'):
        if read(OUT/f'acceptance/{name}.json')['status']!='PASS':raise ValueError(name+' gate')
    resource=resources();save(OUT/'acceptance/resources.json',resource)
    git=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip()
    if dirty:raise ValueError('evaluation Git tree must be clean: '+dirty)
    files=['protocol.json','environment.json','frozen_evaluation.json','experiment_contract.json',
           'acceptance/code_tests.json','acceptance/code_tests.log','acceptance/resources.json']
    files += [f'acceptance/{name}.json' for name in ('training_audit','data_audit','label_audit','smoke','freeze_audit')]
    files += [str(p.relative_to(OUT)) for p in (OUT/'frozen').rglob('*') if p.is_file()]
    save(OUT/'acceptance/acceptance.json',dict(status='PASS',time=now(),git=git,
        gates=['checkpoint_and_six_epoch_manifest','all_window_sha_order_boundaries','DARPA_UUID_mapping',
               'real_GPU1_checkpoint_forward','type_score_hierarchical_LOO_calibration','Top5_mean_and_VAL_threshold',
               'causal_history_and_no_TEST_fit','metrics_exports_and_coverage_tests','GPU1_RAM_disk','duplicate_output'],
        sealed_artifacts={rel:sha(OUT/rel) for rel in files},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/evaluate_e5_b.py',ROOT/'scripts/launch_e5_test.py',ROOT/'scripts/check_e5_test_start.py',ROOT/'tests/test_e5_formal_evaluation.py']},
        scope='runtime final coverage and final audit will be written by detached wrapper; no TEST results asserted'))


def wrapper():
    launch=OUT/'launcher';lock=(launch/'run.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (launch/'wrapper_pid').write_text(str(os.getpid())+'\n')
    (launch/'started_at').write_text(now()+'\n')
    command=[str(PYTHON),str(ROOT/'scripts/evaluate_e5_b.py'),'--mode','run','--output',str(OUT)]
    save(launch/'command.json',command);(launch/'command.sh').write_text(shlex.join(command)+'\n')
    env=env_for();save(launch/'environment.json',{k:v for k,v in env.items() if k.startswith(('MSTC_','CUDA_','CUBLAS_','OMP_','MKL_','OPENBLAS_','PYTHON','WANDB_'))})
    save(launch/'identity.json',dict(git=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        acceptance_sha256=sha(OUT/'acceptance/acceptance.json'),wrapper_sha256=sha(__file__),start=now()))
    code=125;error=None
    try:
        acceptance=read(OUT/'acceptance/acceptance.json')
        for rel,h in acceptance['code_sha256'].items():
            if sha(ROOT/rel)!=h:raise ValueError('accepted code changed: '+rel)
        resources()
        with (launch/'evaluation.log').open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (launch/'python_pid').write_text(str(child.pid)+'\n')
            code=child.wait()
    except BaseException as exc:
        error=repr(exc)
    worker_code=code
    (launch/'worker_exit_code').write_text(str(worker_code)+'\n')
    try:
        if code!=0:raise ValueError('worker exit '+str(code)+' '+str(error))
        state=read(OUT/'status.json')
        if state['stage']!='EVALUATION_DONE_PENDING_WRAPPER_AUDIT':raise ValueError('worker did not complete audit')
        coverage=read(OUT/'coverage.json')
        if coverage['status']!='PASS' or coverage['event_coverage']!=1. or coverage['node_coverage']!=1.:raise ValueError('coverage failed')
        required=['evaluation/B/event_predictions.csv','evaluation/B/node_predictions.csv','evaluation/B/metrics.json',
            'evaluation/B/event_endpoint_proxy_predictions.csv','evaluation/B/event_endpoint_proxy_metrics.json',
            'coverage.json','frozen_evaluation.json','replay_receipts.jsonl','startup_identity.json']
        if not all((OUT/rel).is_file() and (OUT/rel).stat().st_size>0 for rel in required):raise ValueError('missing outputs')
        acceptance=read(OUT/'acceptance/acceptance.json')
        for rel,h in acceptance['sealed_artifacts'].items():
            if sha(OUT/rel)!=h:raise ValueError('sealed artifact mutated: '+rel)
        hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and 'runtime_candidate_cache' not in p.parts
            and p.name not in ('status.json','progress.jsonl','result_sha256.json','final_audit.json','exit_code','run.lock','wrapper.log','launch_receipt.json','startup_check.json','启动与验收报告.txt')}
        save(OUT/'result_sha256.json',hashes)
        audit=dict(status='PASS',time=now(),worker_exit_code=0,coverage=coverage,
            result_sha256=sha(OUT/'result_sha256.json'),node_metrics=read(OUT/'evaluation/B/metrics.json'))
        save(launch/'final_audit.json',audit)
        (launch/'exit_code').write_text('0\n');state.update(status='COMPLETED',stage='FINAL_AUDIT_PASS',exit_code=0,finished_at=now())
    except BaseException as exc:
        code=code if code!=0 else 125
        save(launch/'final_audit.json',dict(status='FAIL',time=now(),worker_exit_code=worker_code,final_exit_code=code,error=repr(exc)))
        (launch/'exit_code').write_text(str(code)+'\n')
        state=read(OUT/'status.json');state.update(status='BLOCKED',stage='FINAL_AUDIT_FAILED',exit_code=code,error=repr(exc),finished_at=now())
    save(OUT/'status.json',state);(launch/'finished_at').write_text(now()+'\n')
    return code


def start():
    seal_acceptance()
    launch=OUT/'launcher';launch.mkdir(exist_ok=False)
    command=['nohup',str(PYTHON),str(ROOT/'scripts/launch_e5_test.py'),'--wrapper']
    save(launch/'nohup_command.json',command)
    with (launch/'wrapper.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=ROOT,env=env_for(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (launch/'pid').write_text(str(proc.pid)+'\n')
    save(OUT/'launch_receipt.json',dict(status='STARTING',time=now(),wrapper_pid=proc.pid,command=command,
        git=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),physical_gpu_id=1,gpu_uuid=GPU_UUID))
    print(json.dumps(read(OUT/'launch_receipt.json'),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wrapper',action='store_true');p.add_argument('--seal-only',action='store_true');a=p.parse_args()
    if a.wrapper:raise SystemExit(wrapper())
    elif a.seal_only:seal_acceptance()
    else:start()
