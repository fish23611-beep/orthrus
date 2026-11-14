#!/usr/bin/env python3
"""Re-read raw trace/performance receipts; never trusts the PASS summary alone."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from p521_support import tree_errors
from compare_ab_fast_traces import _discrete_by_label
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    assert a['initial'] == b['initial']
    assert a['checkpoint_exact'] and b['checkpoint_exact']
    assert len(a['steps']) == len(b['steps']) == 2
    for old, new in zip(a['steps'], b['steps']):
        for key in ('event_hash','history','catalogue'):
            assert old[key] == new[key], key
        assert _discrete_by_label(old['discrete']) == _discrete_by_label(new['discrete'])
        for key in ('loss','gradients','parameters','optimizer','rng'):
            tree_errors(old[key], new[key], key)
        for trace in (old, new):
            for key in ('loss','gradients','parameters'):
                assert all(not value.is_floating_point() or bool(torch.isfinite(value).all())
                           for value in trace[key].values())
    tree_errors(a['val'], b['val'], 'val')
    return dict(status='PASS', steps=2, max_absolute_error=0, checkpoint_roundtrip=True,
                checkpoint_next_update_in_original_trace=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--final-traces', type=Path)
    a = p.parse_args()
    output = dict(status='PASS', traces={}, performance_runs={}, files={})
    identities = {}
    for ds in ('E3','E5'):
        bd = a.root/f'eq2_baseline_{ds}'
        br = json.loads((bd/'report.json').read_text())
        identities[ds] = br['source_identity']
        # The report's base_commit is snapshot/P5-20 provenance. Verify the
        # actual production sources against frozen P5-21, independently.
        for path, value in br['core_source_sha256'].items():
            frozen = subprocess.check_output(['git','show',f'346118b:{path}'], cwd=ROOT)
            assert hashlib.sha256(frozen).hexdigest() == value, path
        for model in ('A','B'):
            fd = a.final_traces/f'final_trace_{ds}' if a.final_traces else a.root/f'eq{4 if model == "A" else 3}_fast_{ds}'
            fr = json.loads((fd/'report.json').read_text())
            assert fr['source_identity'] == identities[ds]
            assert br['configuration'] == fr['configuration']
            if a.final_traces:
                for path, value in fr['core_source_sha256'].items():
                    assert sha(ROOT/path) == value, path
            for stage in ('Early','Middle','Late'):
                case = f'{model}_{stage}'
                for path in (bd/f'{case}_trace.pt', fd/f'{case}_trace.pt'):
                    output['files'][str(path)] = sha(path)
                base = torch.load(bd/f'{case}_trace.pt', map_location='cpu', weights_only=False)
                fast = torch.load(fd/f'{case}_trace.pt', map_location='cpu', weights_only=False)
                output['traces'][f'{ds}/{case}'] = compare(base, fast)
    summary = json.loads((a.root/'interleaved_v1/interleaved_summary.json').read_text())
    for key, value in summary.items():
        ds, tag, rnd = key.split('/')
        run = a.root/'interleaved_v1'/f'{ds}_{tag}_{rnd}'
        report = json.loads((run/'report.json').read_text())
        assert value['exit_code'] == 0 and report['gpu_validation_complete']
        assert value['results'] == report['results']
        assert report['source_identity'] == identities[ds[-2:]]
        assert not report['arguments']['trace'] and not report['arguments']['profile']
        assert report['arguments']['batches'] == 6 and report['arguments']['warmup'] == 1
        for case, rows in report['results'].items():
            assert len(rows) == 1 and rows[0]['batches'] == 6
            assert len(rows[0]['batch_seconds']) == 6
            assert abs(sum(rows[0]['batch_seconds']) - rows[0]['seconds']) < 1e-12
        output['performance_runs'][key] = dict(exit_code=0, batches_per_case=6,
            profile=False, trace=False, report_sha256=sha(run/'report.json'),
            source_sha256=report['core_source_sha256'], gpu_csv_exists=run.with_name(run.name+'_gpu.csv').is_file())
    output['current_source_sha256'] = {str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'src/mstc').glob('*.py'))}
    if a.final_traces:
        def epoch_trace(tag):
            value = torch.load(a.final_traces/tag/'trace.pt', map_location='cpu', weights_only=False)
            for step in value['steps']:
                step['discrete'] = _discrete_by_label(step['discrete'])
            return value
        continuous = epoch_trace('epoch_continuous')
        assert len(continuous['steps']) == 16
        boundary = dict(status='PASS', batches=16, comparisons={})
        for tag in ('epoch_restored_ref','epoch_restored_fast'):
            boundary['comparisons'][tag] = tree_errors(continuous, epoch_trace(tag), tag)
        receipt = json.loads((a.final_traces/'epoch_restored_fast/receipt.json').read_text())
        assert receipt['code_sha256'] == output['current_source_sha256']
        boundary['checkpoint_sha256'] = receipt['checkpoint_sha256']
        boundary['validated_code_sha256'] = receipt['code_sha256']
        output['epoch_boundary'] = boundary
    output['provenance_limits'] = [
        'Historical reports hash three core files, but omit exact_row_linear.py and environment/workspace capture.',
        'Historical numeric traces contain two updates and a checkpoint roundtrip, not an update after restoring.',
        'Historical GPU peaks and ru_maxrss are process cumulative; individual case values are upper bounds.',
        'Final traces, when supplied, close the custom-module hash gap via the closeout source manifest.']
    a.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(dict(status='PASS', trace_cases=len(output['traces']), performance_runs=len(output['performance_runs']))))


if __name__ == '__main__':
    main()
