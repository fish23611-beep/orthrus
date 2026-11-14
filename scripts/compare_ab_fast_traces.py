#!/usr/bin/env python3
"""逐位比较两个工作树的 *_{case}_trace.pt 取证（冻结 P5-21 基线 vs 新实现）。"""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p521_support import tree_errors


def _discrete_by_label(entries):
    grouped = {}
    for label, value in entries:
        grouped.setdefault(label, []).append(value)
    return grouped


def compare(baseline: Path, fast: Path, output: Path):
    report = {}
    files = sorted(baseline.glob('*_trace.pt'))
    if not files:
        raise ValueError(f'no traces in {baseline}')
    for file in files:
        case = file.name.removesuffix('_trace.pt')
        other = fast / file.name
        if not other.is_file():
            raise FileNotFoundError(other)
        a = torch.load(file, map_location='cpu', weights_only=False)
        b = torch.load(other, map_location='cpu', weights_only=False)
        assert a['initial'] == b['initial'] and a['checkpoint_exact'] and b['checkpoint_exact'], case
        assert len(a['steps']) == len(b['steps']), case
        errors = {k: dict(max_absolute_error=0., max_relative_error=0., tensors=0)
                  for k in ('loss', 'gradients', 'parameters', 'optimizer', 'rng')}
        for step, (old, new) in enumerate(zip(a['steps'], b['steps'])):
            for key in ('event_hash', 'history', 'catalogue'):
                assert old[key] == new[key], (case, step, key)
            assert _discrete_by_label(old['discrete']) == _discrete_by_label(new['discrete']), (
                case, step, 'discrete')
            for key in errors:
                result = tree_errors(old[key], new[key], case + '/' + key)
                for field in ('max_absolute_error', 'max_relative_error'):
                    errors[key][field] = max(errors[key][field], result[field])
                errors[key]['tensors'] += result['tensors']
        errors['normal_val_probe'] = tree_errors(a['val'], b['val'], case + '/val')
        report[case] = dict(steps=len(a['steps']), discrete_exact=True,
                            checkpoint_exact=True,
                            rcd_nonzero_gradient_steps=sum(
                                any(k.startswith('rcd_head.') and bool(torch.count_nonzero(v))
                                    for k, v in step['gradients'].items())
                                for step in a['steps']),
                            gnn_nonzero_gradient_steps=sum(
                                any(k.startswith('encoder.') and bool(torch.count_nonzero(v))
                                    for k, v in step['gradients'].items())
                                for step in a['steps']),
                            **errors)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('fast', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    compare(args.baseline, args.fast, args.output)
