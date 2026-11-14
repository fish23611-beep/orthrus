#!/usr/bin/env python3
"""Create an A-only resume bundle, preserving original checkpoints and provenance."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT)]
ALLOWED = {'src/mstc/multiscale_encoder.py', 'src/mstc/rcd_sampler.py', 'src/mstc/exact_row_linear.py'}


def validate_contract(previous, current):
    old, new = deepcopy(previous), deepcopy(current)
    old_code, new_code = old.pop('code_sha256'), new.pop('code_sha256')
    if old != new or (new['dataset'],new['seed'],new['epochs']) != ('THEIA_E5',0,6):
        raise ValueError('non-code contract changed; migration is restricted to THEIA_E5 Seed0 A, six-epoch budget')
    changed = {p for p in old_code.keys() | new_code.keys() if old_code.get(p) != new_code.get(p)}
    if changed != ALLOWED:
        raise ValueError(f'unexpected code delta: {changed}')
    return sorted(changed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='new dataset/seed_0 resume directory')
    a = p.parse_args()
    import torch
    from mstc.paired_data import PairedWindowSource, sha256
    from mstc.paired_experiment import paired_contract, select_references
    torch.set_num_threads(1)
    original = json.loads((a.source_run/'experiment_contract.json').read_text())
    proof = json.loads(a.evidence.read_text())
    if proof.get('status') != 'PASS' or len(proof.get('traces',{})) != 12:
        raise ValueError('twelve exact CUDA cases are required')
    boundary = proof['epoch_boundary']
    if boundary['status'] != 'PASS' or boundary['batches'] != 16:
        raise ValueError('real reset-boundary proof missing')
    for result in boundary['comparisons'].values():
        if result['max_absolute_error'] != 0 or result['max_relative_error'] != 0:
            raise ValueError('nonzero boundary difference')
    source = PairedWindowSource('THEIA_E5')
    current = paired_contract(source,a.output,6,0,torch.device('cpu'),source.nodes())
    changed = validate_contract(original,current)
    for path, expected in original['code_sha256'].items():
        frozen = subprocess.check_output(['git','show',f'ff1181a:{path}'],cwd=ROOT)
        if hashlib.sha256(frozen).hexdigest() != expected:
            raise ValueError('old source provenance mismatch: '+path)
    for path, expected in boundary['validated_code_sha256'].items():
        if current['code_sha256'].get(path) != expected:
            raise ValueError('validated target code changed: '+path)
    manifest = json.loads((a.source_run/'A/training_manifest.json').read_text())
    if [row['epoch'] for row in manifest['epochs']] != [1,2,3] or manifest['complete']:
        raise ValueError('exactly three completed A epochs are required')
    if manifest['epochs'][-1]['checkpoint']['sha256'] != boundary['checkpoint_sha256']:
        raise ValueError('proof does not refer to this Epoch3 checkpoint')
    for row in manifest['epochs']:
        ref = row['checkpoint']
        if ref['model'] != 'A' or sha256(ref['path']) != ref['sha256']:
            raise ValueError('checkpoint provenance mismatch')
    # All validation precedes creation. No old asset or production gate changes.
    a.output.mkdir(parents=True,exist_ok=False)
    source_contract_sha = sha256(a.source_run/'experiment_contract.json')
    (a.output/'source_experiment_contract.json').write_text(json.dumps(original,indent=2))
    (a.output/'experiment_contract.json').write_text(json.dumps(current,indent=2))
    copied=[]
    for row in manifest['epochs']:
        ref = row['checkpoint']; dest = a.output/'A'/f'epoch_{row["epoch"]:03d}'/'checkpoint.pt'
        dest.parent.mkdir(parents=True)
        # The artifact filesystem does not permit setting original timestamps.
        # Preserve checkpoint bytes; filesystem metadata is not model state.
        shutil.copyfile(ref['path'],dest)
        assert sha256(dest) == ref['sha256']
        copied.append(dict(source=ref['path'],target=str(dest.resolve()),sha256=ref['sha256']))
        row['source_contract_sha256'] = source_contract_sha
        ref['path'] = str(dest.resolve())
    manifest['selection'] = select_references(manifest['epochs'],'A')
    (a.output/'A/training_manifest.json').write_text(json.dumps(manifest,indent=2))
    receipt = dict(status='PASS',scope='THEIA_E5 Seed0 A only; completed Epoch3 -> Epoch4',
        source_run=str(a.source_run), source_contract_sha256=source_contract_sha,
        source_code_sha256=original['code_sha256'], target_code_sha256=current['code_sha256'],
        changed_files=changed, checkpoints=copied, evidence=str(a.evidence),evidence_sha256=sha256(a.evidence),
        contract_gate_unchanged=True,checkpoint_bytes_unchanged=True,formal_training_started=False,
        target_contract_sha256=sha256(a.output/'experiment_contract.json'))
    (a.output/'compatibility_migration.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(status='PASS',output=str(a.output),checkpoints=len(copied),contract_gate_unchanged=True)))


if __name__ == '__main__':
    main()
