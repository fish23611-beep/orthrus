#!/usr/bin/env python3
"""冻结计划预检、用户确认后的精确停止或 nohup 正式启动。默认仅预检。"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--action',choices=['verify','stop-old','launch'],default='verify')
    a=p.parse_args()
    from mstc.native_migration import file_hash,runtime_identity,verify_migration
    plan=json.loads(a.plan.read_text());base=a.plan.parent
    if plan['dataset'] != 'THEIA_E3' and a.action != 'verify':
        raise ValueError('this release only authorizes E3 continuation')
    if Path(plan['repo']).resolve()!=ROOT or subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=plan['target_git']:
        raise ValueError('wrong source checkout/commit')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip():raise ValueError('tracked source dirty')
    for path,expected in plan['tracked_files'].items():
        if file_hash(ROOT/path)!=expected:raise ValueError('source changed: '+path)
    if runtime_identity()!=plan['native_artifacts']:raise ValueError('native binary/build/source changed')
    old=Path(plan['old_run'])
    if plan['dataset']=='THEIA_E3':
        protected=Path(plan['protected_run'])
        if file_hash(plan['migration_receipt'])!=plan['migration_receipt_sha256']:raise ValueError('migration receipt changed')
        if file_hash(old/'B/training_manifest.json')!=plan['original_manifest_sha256']:
            raise ValueError('E3 completed a newer epoch; prepare and qualify the latest checkpoint before switching')
        os.environ['MSTC_RCD_SAMPLER_BACKEND']='native'
        verify_migration(plan['migration_receipt'],protected,json.loads((protected/'experiment_contract.json').read_text()),
                         json.loads((base/'target_contract.json').read_text()))
    else:
        launcher=old.parent/'launcher'
        if file_hash(launcher/'exit_code')!=plan['old_exit_code_sha256'] or list((old/'B').glob('epoch_*/checkpoint.pt')):
            raise ValueError('E5 old receipts/checkpoint state changed')
    status=json.loads((old/'status.json').read_text());pid=status['pid']
    def old_alive():
        proc=Path('/proc')/str(pid)
        if not proc.exists():return False
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if proc.stat().st_uid!=os.getuid() or not any(b'run_p5_19_paired.py' in arg for arg in args) or str(old.parent.parent).encode() not in args:
            raise ValueError('old PID reused or ownership/command mismatch; refuse signal')
        if '--dataset'.encode() not in args or plan['dataset'].encode() not in args:raise ValueError('old PID dataset mismatch')
        return True
    if a.action=='verify':
        print(json.dumps(dict(status='PASS',formal_started=False,old_process_alive=old_alive(),
                              next_epoch=plan['next_epoch'],epochs=6),ensure_ascii=False));return
    evidence=json.loads((base/'acceptance.json').read_text())
    if evidence.get('status')!='PASS' or evidence.get('plan_sha256')!=file_hash(a.plan):
        raise ValueError('formal launch requires exact plan PASS evidence')
    for path,expected in evidence['evidence_sha256'].items():
        if file_hash(path)!=expected:raise ValueError('acceptance evidence changed')
    if a.action=='stop-old':
        if plan['dataset']!='THEIA_E3':raise ValueError('only the identified E3 formal Python may be stopped')
        if old_alive():
            os.kill(pid,signal.SIGTERM)
            for _ in range(120):
                if not old_alive():break
                time.sleep(1)
            if old_alive():raise RuntimeError('SIGTERM timed out; no SIGKILL sent; investigate before launch')
        print('旧 Python 已退出；原 wrapper 保留真实退出回执，尚未启动替代训练。');return
    if old_alive():raise ValueError('old formal process still alive; refuse duplicate training')
    env=dict(os.environ,GPU_EXECUTION_AUTHORIZATION='1',MSTC_RCD_SAMPLER_BACKEND='native',
             PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MSTC_RCD_CATALOGUE='1',MSTC_RCD_SAMPLER_THREADS='8',MSTC_EXACT_ROW_BACKEND='native',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',MSTC_TRAIN_PIPELINE='0',MSTC_RUNTIME_NATIVE_AUDIT='1',MSTC_NORMAL_ONLY_LABEL_FREE='1')
    cmd=['bash',str(ROOT/'scripts/launch_p5_19_paired_training.sh'),'--dataset',plan['dataset'],
         '--physical-gpu-id',str(plan['physical_gpu']),'--seed','0','--epochs','6','--output-root',plan['formal_root'],'--mode','B',
         '--expected-contract-sha256',plan['target_contract_sha256']]
    if plan['dataset']=='THEIA_E3':cmd+=['--resume-run',plan['protected_run'],'--migration-receipt',plan['migration_receipt']]
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    launcher=Path(plan['formal_root'])/plan['dataset']/'launcher'
    with (launcher/'monitor.log').open('a') as log:
        monitor=subprocess.Popen(['nohup',sys.executable,str(ROOT/'scripts/monitor_native_release.py'),
                                  '--launcher',str(launcher),'--gpu',str(plan['physical_gpu'])],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    (launcher/'monitor_pid').write_text(str(monitor.pid)+'\n')


if __name__=='__main__':main()
