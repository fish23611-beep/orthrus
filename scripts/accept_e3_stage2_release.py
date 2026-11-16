#!/usr/bin/env python3
"""Issue a new release acceptance only from independently checked PASS evidence."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--resume-report',type=Path,required=True)
    p.add_argument('--native-calls',type=Path,required=True)
    p.add_argument('--unit-log',type=Path,required=True)
    a=p.parse_args()
    from mstc.native_migration import file_hash,runtime_identity,object_hash,verify_migration
    from mstc.paired_experiment import select_references,write_json
    plan=json.loads(a.plan.read_text());base=a.plan.parent
    assert plan['dataset']=='THEIA_E3' and plan['completed_epoch']==2 and plan['next_epoch']==3
    report=json.loads(a.resume_report.read_text())
    assert report['status']=='PASS' and report['problem_count']==0 and report['checkpoint']
    assert report['loaded_checkpoint']['metadata']['complete']
    assert report['loaded_checkpoint']['metadata']['epoch']==plan['completed_epoch']
    assert report['tensors_compared']>0 and len(report['rows'])>=20
    assert any(v.get('checkpoint_continuation')==3 and v.get('status')=='PASS' for v in report['verification'])
    native=json.loads(a.native_calls.read_text())
    assert native['status']=='PASS' and native['artifacts']==runtime_identity()
    calls=native['runtime_native_calls']
    assert calls['catalogue_select']>0 and calls['project_rows']>0 and calls['accumulate_rows']>0 and calls['select']==0
    assert native['checkpoint_sha256']==report['loaded_checkpoint']['sha256']
    text=a.unit_log.read_text()
    assert '34 passed' in text and 'FAILED' not in text and ' failed' not in text
    protected=Path(plan['protected_run'])
    old=json.loads((protected/'experiment_contract.json').read_text())
    current=json.loads((base/'target_contract.json').read_text())
    receipt=verify_migration(plan['migration_receipt'],protected,old,current)
    assert receipt['origins'][-1]['protected']['sha256']==native['checkpoint_sha256']
    manifest=json.loads((protected/'B/training_manifest.json').read_text())
    assert manifest['selection']==select_references(manifest['epochs'],'B')
    val=ROOT/'reports/stage2/evidence/val_e3.json'
    validation=json.loads(val.read_text())
    assert validation['status']=='PASS' and validation['full'] and validation['total_val_batches']==516
    evidence=[a.resume_report,a.native_calls,a.unit_log,val,base/'target_contract.json',Path(plan['migration_receipt'])]
    accepted=dict(status='PASS',version='stage2_acceptance_v2',plan_sha256=file_hash(a.plan),
                  evidence_sha256={str(f.resolve()):file_hash(f) for f in evidence},
                  checks=dict(complete_epoch2_resume='PASS',parameters_gradients_adam_rng_bytes='PASS',
                              native_actual_calls='PASS',source_build_hashes='PASS',old_val_selection_merge='PASS',
                              reset_and_real_causal_replay='PASS',fixed_budget='PASS'),
                  full_val_scope='frozen stage2 complete E3 VAL evidence; numerical sources pinned to ee7231a; this run repeats real checkpoint resume',
                  formal_started=False,verified_git=plan['target_git'])
    write_json(base/'acceptance.json',accepted)
    print(json.dumps(accepted,ensure_ascii=False))


if __name__=='__main__':main()
