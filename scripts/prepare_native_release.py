#!/usr/bin/env python3
"""准备独立正式目录、只读 checkpoint 和来源合同；不启动训练或发信号。"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['THEIA_E3','THEIA_E5'],required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--formal-root',type=Path,help='独立正式输出根；默认 destination/formal')
    p.add_argument('--old-run',type=Path,required=True)
    a=p.parse_args()
    formal=(a.formal_root or a.destination/'formal').resolve()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('preparation requires hidden GPUs')
    from p521_resource_guard import acquire_validation_lock
    lease=acquire_validation_lock()
    from probe_e3b_sampler_batches import no_labels
    sys.addaudithook(no_labels)
    import torch
    from mstc.native_migration import (BASE,file_hash,object_hash,runtime_identity,check_compatibility)
    from mstc.paired_data import PairedWindowSource
    from mstc.paired_experiment import paired_contract,select_references,write_json
    torch.set_num_threads(1)
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip():
        raise ValueError('commit final source before preparing release')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    source=PairedWindowSource(a.dataset)
    with patch('config._resolve_ground_truth_dir',return_value=str(a.destination/'unused_labels')+'/'):
        target=paired_contract(source,formal/a.dataset/'seed_0',6,0,torch.device('cpu'),source.nodes())
    previous=json.loads((a.old_run/'experiment_contract.json').read_text())
    if previous['dataset']!=a.dataset:raise ValueError('old run dataset mismatch')
    changed=check_compatibility(previous,target)
    a.destination.mkdir(parents=True,exist_ok=False)
    plan=dict(version='native_release_v1',dataset=a.dataset,repo=str(ROOT),target_git=head,
              native_artifacts=runtime_identity(),old_run=str(a.old_run.resolve()),
              formal_root=str(formal),physical_gpu=0 if a.dataset=='THEIA_E3' else 1,
              target_contract_sha256=object_hash(target),total_epochs=6,seed=0,backend='native',
              authorization='2026-11-16 用户任务授权：A1–A3 真实验收全部 PASS 后自动启动 E3 Seed0 剩余 Epoch；不授权 E5 正式启动',
              launch_script_sha256=file_hash(ROOT/'scripts/launch_p5_19_paired_training.sh'))
    write_json(a.destination/'target_contract.json',target)
    if a.dataset=='THEIA_E3':
        original=json.loads((a.old_run/'B/training_manifest.json').read_text())
        rows=original['epochs']
        if not rows or [r['epoch'] for r in rows]!=list(range(1,len(rows)+1)) or len(rows)>=6:
            raise ValueError('no remaining epochs or invalid complete epoch sequence')
        protected=a.destination/'protected'/'THEIA_E3'/'seed_0';protected.mkdir(parents=True)
        protected_files={};copied={};origins=[]
        def copy(src,dst):
            before=file_hash(src);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
            if file_hash(src)!=before or file_hash(dst)!=before:raise ValueError('source changed during copy')
            dst.chmod(0o444);protected_files[str(dst.relative_to(protected))]=before
            return before
        for name in ('experiment_contract.json','source_identity.json','normal_inventory.json'):
            copy(a.old_run/name,protected/name)
        copy(a.old_run/'B/config_resolved.json',protected/'B/config_resolved.json')
        copy(a.old_run/'B/training_manifest.json',protected/'B/original_training_manifest.json')
        for row in rows:
            ref=row['checkpoint'];src=Path(ref['path']);dst=protected/'B'/f"epoch_{row['epoch']:03d}"/'checkpoint.pt'
            actual=copy(src,dst)
            if actual!=ref['sha256']:raise ValueError('original checkpoint reference mismatch')
            payload=torch.load(dst,map_location='cpu',weights_only=False)
            required={'model_state_dict','optimizer_state_dict','epoch','config_hash','model_identity',
                      'python_random_state','numpy_random_state','torch_cpu_rng_state','torch_cuda_rng_states'}
            if not required<=payload.keys() or not payload['torch_cuda_rng_states'] or payload['epoch']!=row['epoch'] or payload['config_hash']!=ref['config_hash']:
                raise ValueError('checkpoint missing full model/Adam/RNG/config identity')
            if not payload['optimizer_state_dict']['state']:raise ValueError('empty Adam state')
            copied[ref['path']]=dict(ref,path=str(dst.resolve()))
            origins.append(dict(original=ref,protected=copied[ref['path']],model_identity=payload['model_identity'],
                                adam_parameters=len(payload['optimizer_state_dict']['state']),
                                model_tensor_count=len(payload['model_state_dict'])))
            del payload
        migrated=deepcopy(original)
        for row in migrated['epochs']:row['checkpoint']=copied[row['checkpoint']['path']]
        migrated['selection']=select_references(migrated['epochs'],'B')
        write_json(protected/'B/training_manifest.json',migrated)
        (protected/'B/training_manifest.json').chmod(0o444)
        protected_files['B/training_manifest.json']=file_hash(protected/'B/training_manifest.json')
        receipt=dict(version='stage2_migration_v2',protected_run=str(protected.resolve()),
                     old_contract_sha256=file_hash(protected/'experiment_contract.json'),
                     target_contract_sha256=object_hash(target),changed_code=changed,target_git=head,
                     old_git=BASE,native_artifacts=runtime_identity(),protected_files=protected_files,
                     completed_epoch=len(rows),next_epoch=len(rows)+1,total_epochs=6,origins=origins)
        write_json(a.destination/'migration_receipt.json',receipt)
        plan.update(protected_run=str(protected.resolve()),migration_receipt=str((a.destination/'migration_receipt.json').resolve()),
                    migration_receipt_sha256=file_hash(a.destination/'migration_receipt.json'),
                    completed_epoch=len(rows),next_epoch=len(rows)+1,
                    original_manifest_sha256=file_hash(a.old_run/'B/training_manifest.json'))
        for path in sorted(protected.rglob('*'),reverse=True):
            if path.is_dir():path.chmod(0o555)
        protected.chmod(0o555)
    else:
        if list((a.old_run/'B').glob('epoch_*/checkpoint.pt')):raise ValueError('E5 has completed checkpoints; reassess restart')
        launcher=a.old_run.parent/'launcher'
        if (launcher/'exit_code').read_text().strip()!='143':raise ValueError('E5 old exit receipt changed')
        plan.update(completed_epoch=0,next_epoch=1,old_exit_code=143,
                    old_exit_code_sha256=file_hash(launcher/'exit_code'),
                    old_finished_at=(launcher/'finished_at').read_text().strip())
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    plan['tracked_files']={path:file_hash(ROOT/path) for path in tracked if path and (ROOT/path).is_file()}
    write_json(a.destination/'release_plan.json',plan)
    print(json.dumps(dict(status='PREPARED_NOT_LAUNCHED',plan=str(a.destination/'release_plan.json'),
                          completed_epoch=plan['completed_epoch'],next_epoch=plan['next_epoch']),ensure_ascii=False))


if __name__=='__main__':main()
