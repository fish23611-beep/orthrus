"""显式、可校验的原生后端迁移合同；不修改原始合同或配置。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = '2195f9eac85688e72c85bd29c2e9b080adfa64b9'
ALLOWED = {
    'src/mstc/rcd_sampler.py', 'src/mstc/native_sampler.py',
    'src/mstc/native_migration.py', 'src/mstc/paired_experiment.py',
    'scripts/run_p5_19_paired.py', 'scripts/launch_p5_19_paired_training.sh',
}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def check_compatibility(previous, current):
    old = {k:v for k,v in previous.items() if k != 'code_sha256'}
    new = {k:v for k,v in current.items() if k != 'code_sha256'}
    if old != new:
        raise ValueError('migration changed data/config/initial tensors/order/selection/budget')
    if current['epochs'] != 6 or current['seed'] != 0:
        raise ValueError('migration requires original six epoch seed0 budget')
    for path, expected in previous['code_sha256'].items():
        original = subprocess.check_output(['git', 'show', BASE + ':' + path], cwd=ROOT)
        if hashlib.sha256(original).hexdigest() != expected:
            raise ValueError('source contract is not frozen 2195f9e: ' + path)
    changed = sorted(p for p in previous['code_sha256'].keys() | current['code_sha256'].keys()
                     if previous['code_sha256'].get(p) != current['code_sha256'].get(p))
    if not changed or not set(changed) <= ALLOWED:
        raise ValueError('unapproved source changes: ' + repr(changed))
    return changed


def runtime_identity():
    from . import _rcd_native
    binary = Path(_rcd_native.__file__).resolve()
    if binary.parent != ROOT/'src/mstc':
        raise ValueError('unexpected loaded native extension path')
    files = [ROOT/'src/mstc/native/rcd_native.cpp', binary,
             ROOT/'scripts/build_e3b_native_sampler.py', ROOT/'src/mstc/_rcd_native.build.json']
    return {str(p.relative_to(ROOT)):file_hash(p) for p in files}


def verify_migration(receipt_path, resume, previous, current):
    receipt = json.loads(Path(receipt_path).read_text())
    if os.environ.get('MSTC_RCD_SAMPLER_BACKEND') != 'native':
        raise ValueError('explicit native backend required for this migration')
    if receipt['version'] != 'native_migration_v1' or Path(receipt['protected_run']).resolve() != Path(resume).resolve():
        raise ValueError('migration destination mismatch')
    if receipt['old_contract_sha256'] != file_hash(Path(resume)/'experiment_contract.json'):
        raise ValueError('protected original contract changed')
    if receipt['target_contract_sha256'] != object_hash(current):
        raise ValueError('target contract changed since migration preparation')
    if receipt['changed_code'] != check_compatibility(previous, current):
        raise ValueError('migration change set changed')
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if receipt['target_git'] != head or subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip():
        raise ValueError('frozen target checkout changed')
    if receipt['native_artifacts'] != runtime_identity():
        raise ValueError('native source/build/loaded binary changed')
    for path, expected in receipt['protected_files'].items():
        target = Path(resume)/path
        if target.stat().st_mode & 0o222 or file_hash(target) != expected:
            raise ValueError('protected artifact changed/writable: ' + path)
    manifest = json.loads((Path(resume)/'B/training_manifest.json').read_text())
    if [r['epoch'] for r in manifest['epochs']] != list(range(1,receipt['completed_epoch']+1)):
        raise ValueError('protected epoch sequence changed')
    if receipt['next_epoch'] != receipt['completed_epoch']+1 or receipt['total_epochs'] != 6:
        raise ValueError('migration epoch budget changed')
    return receipt
