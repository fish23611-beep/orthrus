"""迁移不能放宽数据/配置/预算/来源；真实 launcher 跨代码合同恢复。"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import torch

from test_p5_19_paired import paired_cache
from test_p5_18_rcd_realdata import cache,cpu_only
from mstc.native_migration import BASE,ROOT,check_compatibility,object_hash,runtime_identity,file_hash
from mstc.paired_data import PairedWindowSource
from mstc.paired_experiment import paired_contract,config_for,train_model,write_json
from scripts.run_p5_19_paired import parser,run
from scripts.p521_support import tree_errors


def original_code(current):
    previous=deepcopy(current);previous['code_sha256']={}
    for path in current['code_sha256']:
        r=subprocess.run(['git','show',BASE+':'+path],cwd=ROOT,capture_output=True)
        if r.returncode==0:previous['code_sha256'][path]=hashlib.sha256(r.stdout).hexdigest()
    return previous


def test_contract_rejects_every_semantic_change(paired_cache,tmp_path):
    source=PairedWindowSource('THEIA_E3',paired_cache())
    target=paired_contract(source,tmp_path,6,0,torch.device('cpu'),source.nodes())
    previous=original_code(target)
    assert 'src/mstc/rcd_sampler.py' in check_compatibility(previous,target)
    for key,value in [('epochs',7),('batch_size',256),('train_order_sha256','changed'),('beta',.2)]:
        changed=deepcopy(target);changed[key]=value
        with pytest.raises(ValueError,match='data/config'):check_compatibility(previous,changed)
    changed=deepcopy(target);changed['code_sha256']['src/model.py']='changed'
    with pytest.raises(ValueError,match='unapproved'):check_compatibility(previous,changed)
    changed=deepcopy(previous);changed['code_sha256']['src/model.py']='changed'
    with pytest.raises(ValueError,match='not frozen'):check_compatibility(changed,target)


def test_actual_launcher_migrates_two_to_six_with_adam_rng_and_all_val(paired_cache,tmp_path,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native')
    source_root=paired_cache();source=PairedWindowSource('THEIA_E3',source_root)
    old=tmp_path/'protected';old.mkdir();device=torch.device('cpu');nodes=source.nodes()
    cfg=config_for('THEIA_E3',old/'B','B',6)
    target=paired_contract(source,old,6,0,device,nodes);previous=original_code(target)
    write_json(old/'experiment_contract.json',previous)
    def stop(**kw):
        if kw.get('stage')=='SELECT_CHECKPOINT' and kw['epoch']==2:raise RuntimeError('bounded boundary')
    with pytest.raises(RuntimeError,match='bounded boundary'):
        train_model(source,old,'B',cfg,device,nodes,target,stop)
    protected_files={str(p.relative_to(old)):file_hash(p) for p in old.rglob('*') if p.is_file()}
    for path in protected_files:(old/path).chmod(0o444)
    receipt=dict(version='native_migration_v1',protected_run=str(old.resolve()),
                 old_contract_sha256=file_hash(old/'experiment_contract.json'),
                 target_contract_sha256=object_hash(target),changed_code=check_compatibility(previous,target),
                 target_git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 native_artifacts=runtime_identity(),protected_files=protected_files,
                 completed_epoch=2,next_epoch=3,total_epochs=6)
    receipt_path=tmp_path/'receipt.json';write_json(receipt_path,receipt)
    args=parser().parse_args(['--dataset','THEIA_E3','--physical-gpu-id','0','--epochs','6','--mode','B',
          '--output-root',str(tmp_path/'resumed'),'--source-root',str(source_root),'--device','cuda',
          '--resume-run',str(old),'--migration-receipt',str(receipt_path)])
    real=subprocess.check_output
    def clean_only(cmd,*a,**kw):
        # Working changes are under test; only replace the cleanliness probe.
        if cmd[:3]==['git','status','--porcelain']:return ''
        return real(cmd,*a,**kw)
    with patch('scripts.run_p5_19_paired.execution_device',return_value=device),patch('subprocess.check_output',side_effect=clean_only):
        result=run(args)
    assert result['stage']=='TRAIN_VAL_COMPLETE' and not result['test_read']
    resumed=tmp_path/'resumed/THEIA_E3/seed_0'
    manifest=json.loads((resumed/'B/training_manifest.json').read_text())
    assert manifest['complete'] and [r['epoch'] for r in manifest['epochs']]==list(range(1,7))
    assert all(manifest['epochs'][i]['checkpoint']['path'].startswith(str(old)) for i in (0,1))
    baseline=tmp_path/'baseline';baseline.mkdir()
    reference=train_model(source,baseline,'B',cfg,device,nodes,target,lambda **kw:None)
    for i in range(2,6):
        actual=torch.load(manifest['epochs'][i]['checkpoint']['path'],map_location='cpu',weights_only=False)
        expected=torch.load(reference['epochs'][i]['checkpoint']['path'],map_location='cpu',weights_only=False)
        tree_errors(expected,actual)
        for key in ('val_type_ce','val_joint_loss','val_rcd'):
            assert manifest['epochs'][i][key]==reference['epochs'][i][key]
    for path,expected in protected_files.items():assert file_hash(old/path)==expected
    # Inference on a pre-migration winner uses the same standard load path.
    from data_utils import load_training_checkpoint
    from mstc.paired_experiment import build
    old_model=build(source,cfg,device,nodes)
    assert load_training_checkpoint(old_model,manifest['epochs'][0]['checkpoint']['path'],map_location='cpu',restore_rng=False)['complete']
