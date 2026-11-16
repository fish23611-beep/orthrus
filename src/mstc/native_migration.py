"""显式、可校验的原生后端迁移合同；不修改原始合同或配置。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = '2195f9eac85688e72c85bd29c2e9b080adfa64b9'
STAGE2 = 'ee7231a'
# Additional numerical paths are accepted only at their frozen stage2 bytes.
STAGE2_PATHS = {
    'src/mstc/paired_data.py', 'src/mstc/multiscale_encoder.py',
    'src/mstc/exact_row_linear.py', 'src/mstc/exact_rows_backend.py',
    'src/mstc/train_pipeline.py',
}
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
    if not changed or not set(changed) <= ALLOWED | STAGE2_PATHS:
        raise ValueError('unapproved source changes: ' + repr(changed))
    for path in set(changed) & STAGE2_PATHS:
        frozen = subprocess.check_output(['git', 'show', STAGE2 + ':' + path], cwd=ROOT)
        if hashlib.sha256(frozen).hexdigest() != current['code_sha256'][path]:
            raise ValueError('numerical source differs from qualified stage2: ' + path)
    return changed


def runtime_identity():
    import torch  # Load ATen shared libraries before dlopen in a fresh launcher.
    from . import _rcd_native, _exact_rows
    files = []
    for module, stem, source, builder in (
            (_rcd_native, '_rcd_native', 'rcd_native.cpp', 'build_e3b_native_sampler.py'),
            (_exact_rows, '_exact_rows', 'exact_rows.cpp', 'build_exact_rows.py')):
        binary = Path(module.__file__).resolve()
        if binary.parent != ROOT/'src/mstc':
            raise ValueError('unexpected loaded native extension path')
        cpp = ROOT/'src/mstc/native'/source
        build = ROOT/'src/mstc'/(stem + '.build.json')
        receipt = json.loads(build.read_text())
        if receipt['source_sha256'] != file_hash(cpp) or receipt['binary_sha256'] != file_hash(binary):
            raise ValueError('native build receipt does not match source/binary: ' + stem)
        files.extend([cpp, binary, ROOT/'scripts'/builder, build])
    return {str(p.relative_to(ROOT)):file_hash(p) for p in files}


def install_native_call_audit():
    """Count actual calls, never infer execution merely from dlopen."""
    if os.environ.get('MSTC_RUNTIME_NATIVE_AUDIT') != '1':
        return {}
    from . import _rcd_native, _exact_rows
    counts = {}
    for module, names in ((_rcd_native, ('catalogue_select', 'select')),
                          (_exact_rows, ('project_rows', 'accumulate_rows'))):
        for name in names:
            counts[name] = 0
            original = getattr(module, name)
            def counted(*args, _fn=original, _name=name, **kwargs):
                counts[_name] += 1
                return _fn(*args, **kwargs)
            setattr(module, name, counted)
    return counts


def verify_migration(receipt_path, resume, previous, current):
    receipt = json.loads(Path(receipt_path).read_text())
    required = dict(MSTC_RCD_SAMPLER_BACKEND='native', MSTC_RCD_CATALOGUE='1',
                    MSTC_RCD_SAMPLER_THREADS='8', MSTC_EXACT_ROW_BACKEND='native',
                    CUBLAS_WORKSPACE_CONFIG=':4096:8', MSTC_TRAIN_PIPELINE='0',
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if any(os.environ.get(k) != v for k,v in required.items()):
        raise ValueError('stage2 release requires frozen native/thread/pipeline environment')
    if os.environ.get('MSTC_RCD_SAMPLER_BACKEND') != 'native':
        raise ValueError('explicit native backend required for this migration')
    if receipt['version'] != 'stage2_migration_v2' or Path(receipt['protected_run']).resolve() != Path(resume).resolve():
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
