#!/usr/bin/env python3
"""Read-only final/snapshot audit of the isolated authorized E3 formal run."""
import argparse, hashlib, json, subprocess
from pathlib import Path
from datetime import datetime, timezone
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    root=Path(plan['formal_root'])/plan['dataset'];run=root/'seed_0'
    repo=Path(plan['repo']);protected=Path(plan['protected_run'])
    manifest=json.loads((run/'B/training_manifest.json').read_text())
    prior=json.loads((protected/'B/training_manifest.json').read_text())
    assert manifest['epochs'][:plan['completed_epoch']]==prior['epochs']
    assert sha(protected/'B/original_training_manifest.json')==plan['original_manifest_sha256']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==plan['target_git']
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=repo,text=True).strip()
    for relative,expected in (plan['tracked_files']|plan['native_artifacts']).items():
        assert sha(repo/relative)==expected,relative
    reference=None;reference_adam=None;checks=[]
    for expected_epoch,row in enumerate(manifest['epochs'],1):
        assert row['epoch']==expected_epoch
        ref=row['checkpoint'];assert sha(ref['path'])==ref['sha256']
        value=torch.load(ref['path'],map_location='cpu',weights_only=False)
        assert value['format_version']==2 and value['epoch']==expected_epoch
        assert value['config_hash']==ref['config_hash']
        identity=(value['config_hash'],value['model_identity'])
        if reference is None:reference=identity
        assert identity==reference
        params=value['model_state_dict'];adam=value['optimizer_state_dict']
        assert len(params)==44 and len(adam['state'])==44
        if reference_adam is None:reference_adam=adam['param_groups']
        assert adam['param_groups']==reference_adam
        assert all(torch.isfinite(v).all() for v in params.values())
        for state in adam['state'].values():
            assert {'step','exp_avg','exp_avg_sq'}<=state.keys()
            assert all(torch.isfinite(v).all() for v in state.values() if isinstance(v,torch.Tensor))
        assert all(k in value for k in ('python_random_state','numpy_random_state','torch_cpu_rng_state','torch_cuda_rng_states'))
        assert value['torch_cpu_rng_state'].dtype==torch.uint8 and len(value['torch_cuda_rng_states'])==1
        assert row['train_events']==4063357 and row['train_batches']==8045 and row['val_events']==257199
        assert row['replay']['events']==4063357
        if expected_epoch>=3:
            assert row['native_calls']['catalogue_select']>0 and row['native_calls']['select']==0
            assert row['native_calls']['project_rows']>0 and row['native_calls']['accumulate_rows']>0
        checks.append(dict(epoch=expected_epoch,checkpoint=ref,model_tensors=len(params),adam_states=len(adam['state']),
                           adam_steps=sorted({int(s['step']) for s in adam['state'].values()}),epoch_seconds=row['epoch_seconds']))
    for selection,metric in [('primary','val_joint_loss'),('val_joint_loss','val_joint_loss'),('val_type_ce','val_type_ce')]:
        best=min(manifest['epochs'],key=lambda r:(r[metric],r['epoch']))
        assert manifest['selection'][selection]==best['checkpoint']
    exit_path=root/'launcher/exit_code'
    exit_code=exit_path.read_text().strip() if exit_path.exists() else None
    started=(root/'launcher/started_at').read_text().strip()
    finish_path=root/'launcher/finished_at'
    finished=finish_path.read_text().strip() if finish_path.exists() else None
    started_time=datetime.fromisoformat(started.replace('Z','+00:00'))
    end_time=datetime.fromisoformat(finished.replace('Z','+00:00')) if finished else datetime.now(timezone.utc)
    launcher=dict(started_at=started,finished_at=finished,wall_seconds=(end_time-started_time).total_seconds(),
                  wrapper_pid=(root/'launcher/pid').read_text().strip(),python_pid=(root/'launcher/python_pid').read_text().strip())
    if manifest['complete']:
        assert len(checks)==6 and exit_code=='0'
    result=dict(status='PASS',time=datetime.now(timezone.utc).isoformat(),formal_complete=manifest['complete'],
                exit_code=exit_code,launcher=launcher,latest_complete_epoch=len(checks),release_commit=plan['target_git'],
                source_and_binaries_unchanged=True,prior_epochs_merged_unchanged=True,
                config_hash=reference[0],model_identity=reference[1],selection=manifest['selection'],checkpoints=checks,
                resumed_epoch_seconds=sum(r['epoch_seconds'] for r in manifest['epochs'][2:]),
                mixed_historical_six_epoch_seconds=sum(r['epoch_seconds'] for r in manifest['epochs']),
                scope='SHA/config/model/Adam/RNG presence/finiteness/protocol/counts/selection audit; does not rerun trained epochs')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checkpoints','model_identity','selection')},ensure_ascii=False))


if __name__=='__main__':main()
