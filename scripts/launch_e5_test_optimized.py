#!/usr/bin/env python3
"""E5 Seed 0 formal runner. Manual authorization required; never run by benchmarks.

Preparation copies sealed preflight evidence into a NEW directory. The worker
retains the frozen evaluator and all independent coverage/metric/input audits.
Only the static-history cache implementation and runtime resource policy differ.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
GOLDEN=Path('/home/yby/mstc/code/orthrus-e5-eval-20261116')
BASE=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_v1')
PY='/home/yby/mstc/envs/mstc-pids/bin/python'
GOLDEN_GIT='e1620245ece27cf0f2edf0cc9873d13068123498'
CHECKPOINT='c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8'
CALIBRATOR='7f0447ae117acc620cbf5f487ba587f6bd347a569b0486d1c0437a392dee6595'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def git(*args,path=ROOT):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()


def pathsafe(out):
    out=out.resolve()
    protected(out)
    if out.exists():raise ValueError('output must be new')
    return out


def protected(out):
    roots=(BASE,BASE.parent/'E5_TEST_B_seed0_optimized_v1',BASE.parent/'E3_TEST_B_seed0_v1',BASE.parent/'E5_formal_seed0_v1',GOLDEN,
           Path('/home/yby/mstc/code/orthrus-e3-eval-20261116'),
           Path('/home/yby/mstc/code/orthrus-stage3-e5-release-20261116'))
    if any(out==p or p in out.parents or out in p.parents for p in roots):
        raise ValueError('original formal evidence, checkpoint and frozen trees are protected')


def prepare(out,qualification):
    out=pathsafe(out)
    if git('rev-parse','HEAD',path=GOLDEN)!=GOLDEN_GIT or git('status','--porcelain',path=GOLDEN):
        raise ValueError('Golden reference changed')
    if git('status','--porcelain'):raise ValueError('commit optimization and reports before preparation')
    q=read(qualification)
    if q.get('gate1_equivalence')!='PASS' or q.get('gate2_equivalence')!='PASS':
        raise ValueError('Gate 1/2 qualification not passed')
    # Performance is a reported target. Launcher-only changes do not affect equivalence.
    if q.get('git')!=git('rev-parse','HEAD') and git('diff',q['git'],'HEAD','--','.',
            ':(exclude)scripts/launch_e5_test_optimized.py'):
        raise ValueError('qualification Git is stale')
    if q.get('checkpoint_sha256')!=CHECKPOINT or q.get('calibrator_sha256')!=CALIBRATOR:
        raise ValueError('qualification identity mismatch')
    old=read(BASE/'acceptance/acceptance.json')
    out.mkdir(parents=True,exist_ok=False)
    for rel,digest in old['sealed_artifacts'].items():
        src=BASE/rel
        if sha(src)!=digest:raise ValueError('original sealed artifact changed: '+rel)
        dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    save(out/'optimization_qualification.json',q)
    files=git('ls-files').splitlines()
    files += [str(p.relative_to(ROOT)) for pattern in ('*.so','*.build.json') for p in (ROOT/'src/mstc').rglob(pattern)]
    code={rel:sha(ROOT/rel) for rel in files if (ROOT/rel).is_file()}
    acceptance=dict(old,git=git('rev-parse','HEAD'),code_sha256=code,
        golden_git=GOLDEN_GIT,golden_acceptance_sha256=sha(BASE/'acceptance/acceptance.json'),
        qualification_sha256=sha(out/'optimization_qualification.json'))
    acceptance['sealed_artifacts']=dict(old['sealed_artifacts'],**{'optimization_qualification.json':sha(out/'optimization_qualification.json')})
    save(out/'acceptance/acceptance.json',acceptance)
    save(out/'status.json',dict(status='PREFLIGHT_READY',stage='WAITING_USER_AUTHORIZATION',formal_7200_status='NOT_YET_VERIFIED'))
    print(json.dumps(dict(status='PREPARED_ONLY',output=str(out),formal_test_started=False),ensure_ascii=False))


def environment(out):
    env=dict(os.environ)
    for k in list(env):
        if k.startswith('MSTC_'):del env[k]
    env.update(read(Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5/launcher/startup_environment.json')))
    env.update(CUDA_VISIBLE_DEVICES='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        MSTC_HISTORY_DENSE_MAX_BYTES=str(48*1024**3),MSTC_RCD_SAMPLER_THREADS='16',
        MSTC_CANDIDATE_CACHE_DIR=str(out/'runtime_candidate_cache'))
    q=read(out/'optimization_qualification.json')
    env['MSTC_RCD_TEST_FIXED_TEAM']='1' if q.get('fixed_team') else '0'
    env['MSTC_RCD_TEST_ROTATE_SHUFFLE']='1' if q.get('rotate_shuffle') else '0'
    if q.get('openmp_wait_policy')=='passive':
        env.update(OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='0')
    threads=q.get('sampler_threads',16)
    if threads not in (16,32):raise ValueError('unqualified sampler thread policy')
    env['MSTC_RCD_SAMPLER_THREADS']=str(threads)
    return env


def resources(out):
    apps=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if apps:raise ValueError('GPU 1 occupied: '+apps)
    memory=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    if int(memory['MemAvailable'].split()[0])*1024<90*1024**3:raise ValueError('need at least 90 GiB available RAM')
    if shutil.disk_usage(out.parent).free<150*1024**3:raise ValueError('need at least 150 GiB disk')


def worker(out):
    # Heavy imports happen in the child and are INCLUDED in wrapper wall time.
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
    import evaluate_e5_b as legacy
    original=legacy.training_identity
    def audited_training_identity(dest):
        # Check ALL training files against the immutable release using Golden
        # files, then separately verify the optimized source seal in wrapper.
        with patch.object(legacy,'ROOT',GOLDEN):return original(dest)
    legacy.training_identity=audited_training_identity
    from mstc.evaluation_runtime import RuntimeProbe,install
    from mstc import paired_evaluation
    probe=RuntimeProbe(out/'runtime_profile');probe.start_monitor()
    install(probe,paired_evaluation,legacy)
    try: legacy.run_test(out,legacy.Progress(out,'run'))
    finally: probe.close()
    return 0


def wrapper(out):
    launch=out/'launcher';launch.mkdir(exist_ok=False)
    lease=(launch/'run.lock').open('w');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(launch/'supervisor.json',dict(pid=os.getpid(),git=git('rev-parse','HEAD')))
    worker_code=125;code=125;start=None;gpu_lease=None
    try:
        gpu_lease=Path('/tmp/mstc_e5_test_gpu1.lock').open('a')
        fcntl.flock(gpu_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=read(out/'acceptance/acceptance.json')
        if seal['git']!=git('rev-parse','HEAD') or git('status','--porcelain'):raise ValueError('unsealed source')
        for rel,h in seal['code_sha256'].items():
            if sha(ROOT/rel)!=h:raise ValueError('optimized source changed: '+rel)
        for rel,h in seal.get('sealed_artifacts',{}).items():
            if sha(out/rel)!=h:raise ValueError('frozen preflight changed: '+rel)
        resources(out)
        cmd=[PY,str(Path(__file__).resolve()),'--worker','--output',str(out)]
        save(launch/'command.json',cmd)
        save(launch/'environment.json',{k:v for k,v in environment(out).items()
            if k.startswith(('MSTC_','CUDA_','CUBLAS_','OMP_','MKL_','OPENBLAS_','PYTHON','WANDB_'))})
        start=time.monotonic()
        with (launch/'worker.log').open('x') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=environment(out),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (launch/'worker_pid').write_text(str(child.pid)+'\n');worker_code=child.wait()
        (launch/'worker_exit_code').write_text(str(worker_code)+'\n')
        if worker_code:raise ValueError('worker failed: '+str(worker_code))
        state=read(out/'status.json');coverage=read(out/'coverage.json')
        if state['stage']!='EVALUATION_DONE_PENDING_WRAPPER_AUDIT' or coverage['status']!='PASS':raise ValueError('incomplete worker')
        if coverage['scored_test_events']!=14605144 or coverage['event_coverage']!=1. or coverage['node_coverage']!=1.:
            raise ValueError('full coverage failed')
        if read(out/'data_inventory.json')['test']['windows']!=175:raise ValueError('TEST window coverage failed')
        for rel,h in seal['sealed_artifacts'].items():
            if sha(out/rel)!=h:raise ValueError('frozen artifact changed: '+rel)
        for rel,h in seal['code_sha256'].items():
            if sha(ROOT/rel)!=h:raise ValueError('source changed during worker: '+rel)
        required=['evaluation/B/event_predictions.csv','evaluation/B/node_predictions.csv','evaluation/B/metrics.json',
                  'evaluation/B/event_endpoint_proxy_predictions.csv','evaluation/B/event_endpoint_proxy_metrics.json',
                  'coverage.json','replay_receipts.jsonl','startup_identity.json']
        if any(not (out/r).is_file() or not (out/r).stat().st_size for r in required):raise ValueError('missing final output')
        hashes={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()
                and 'runtime_candidate_cache' not in p.parts and p.name not in
                ('status.json','progress.jsonl','result_sha256.json','final_audit.json','wrapper.log','run.lock')}
        save(out/'result_sha256.json',hashes)
        save(launch/'final_audit.json',dict(status='PASS',worker_exit_code=0,result_sha256=sha(out/'result_sha256.json')))
        state.update(status='COMPLETED',stage='FINAL_AUDIT_PASS',exit_code=0,
                     updated_at=datetime.now(timezone.utc).isoformat())
        save(out/'status.json',state)
        # Include final-audit/status persistence. Reserve one conservative
        # second for the final timing receipt/exit persistence below.
        elapsed=time.monotonic()-start;bound=elapsed+1.
        save(launch/'runtime.json',dict(worker_to_final_audit_seconds=elapsed,conservative_runtime_seconds=bound,
             threshold_seconds=7200,formal_7200_status='PASS' if bound<7200 else 'TARGET_NOT_MET',
             timing_scope='Popen through final SHA256 audit and fsynced status, plus 1 second final receipt allowance'))
        code=0
    except BaseException as exc:
        save(launch/'final_audit.json',dict(status='FAIL',worker_exit_code=worker_code,error=repr(exc)))
        save(out/'status.json',dict(status='BLOCKED',stage='FINAL_AUDIT_FAILED',error=repr(exc)))
    finally:
        if gpu_lease is not None:gpu_lease.close()
        lease.close()
    (launch/'exit_code').write_text(str(code)+'\n')
    if code==0 and time.monotonic()-start>bound:
        save(launch/'runtime.json',dict(worker_to_final_audit_seconds=elapsed,
            observed_after_exit_receipt_seconds=time.monotonic()-start,
            formal_7200_status='NOT_YET_VERIFIED',reason='final persistence exceeded conservative timing allowance'))
    return code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--qualification',type=Path)
    p.add_argument('--prepare',action='store_true');p.add_argument('--start-authorized-full-e5-seed0',action='store_true')
    p.add_argument('--wrapper',action='store_true',help=argparse.SUPPRESS);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();out=a.output.resolve()
    protected(out)
    if a.prepare:
        if not a.qualification:raise ValueError('qualification required')
        prepare(out,a.qualification);return 0
    if a.worker or a.wrapper:
        marker=read(out/'launch_authorization.json')
        if not marker.get('manual_authorization_flag') or marker.get('git')!=git('rev-parse','HEAD'):
            raise ValueError('manual authorization receipt missing/stale')
        if marker['qualification_sha256']!=sha(out/'optimization_qualification.json'):
            raise ValueError('authorized qualification changed')
        return worker(out) if a.worker else wrapper(out)
    if not a.start_authorized_full_e5_seed0:p.error('manual user authorization required; no run started')
    if read(out/'status.json')['stage']!='WAITING_USER_AUTHORIZATION':raise ValueError('not prepared')
    resources(out)
    save(out/'launch_authorization.json',dict(manual_authorization_flag=True,git=git('rev-parse','HEAD'),
         qualification_sha256=sha(out/'optimization_qualification.json'),time_unix=time.time()))
    with (out/'wrapper.log').open('x') as log:
        child=subprocess.Popen(['nohup',PY,str(Path(__file__).resolve()),'--wrapper','--output',str(out)],
            cwd=ROOT,env=environment(out),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(out/'launch_receipt.json',dict(supervisor_pid=child.pid,physical_gpu=1,seed=0))
    print(read(out/'launch_receipt.json'));return 0


if __name__=='__main__':raise SystemExit(main())
