#!/usr/bin/env python3
"""Model-level zero-tolerance equivalence for the optimized RCD sampler.

Two identical Model B instances (same parameters, same Adam, same replayed
causal prefix, same RNG stream) consume the same real TRAIN batches:

* reference: frozen Python ranking path (``MSTC_RCD_SAMPLER_BACKEND=python``);
* candidate: native catalogue + parallel exact Top-K.

Every step compares, with byte-level tensor equality (including signed zeros; zero absolute
and relative tolerance): joint/type/RCD losses, all gradients (including absent ones),
all parameters after Adam, every Adam step/exp_avg/exp_avg_sq tensor, the
Python/NumPy/Torch/CUDA RNG state, the graph history store and the candidate
catalogue. A second phase saves a real checkpoint with the reference, reloads
it through the production loader into a fresh candidate model and continues,
proving checkpoint continuity across the backend switch.

CPU mode is deterministic and self-contained; GPU mode requires an explicit
authorization variable and an explicit shared-device flag.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import types
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FROZEN = '2195f9e'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--start-batch', type=int, required=True)
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--continuation-batches', type=int, default=4)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--physical-gpu-id', type=int, choices=[0, 1])
    p.add_argument('--allow-shared-gpu', action='store_true')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--output', type=Path, required=True)
    return p


def device_guard(args):
    if args.device != 'cuda':
        return ''
    if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1':
        raise PermissionError('GPU_EXECUTION_AUTHORIZATION required')
    if args.physical_gpu_id is None or os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu_id):
        raise ValueError('physical GPU must be mapped exactly once')
    busy = subprocess.check_output(['nvidia-smi', '-i', str(args.physical_gpu_id),
                                    '-q', '-d', 'COMPUTE'], text=True)
    pids = [line.split(':')[1].strip() for line in busy.splitlines()
            if line.strip().startswith('Process ID')]
    if pids and not args.allow_shared_gpu:
        raise RuntimeError('GPU busy; shared use needs --allow-shared-gpu: ' + ','.join(pids))
    return ','.join(pids)


def no_labels(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir') or not args:
        return
    path = args[0]
    if isinstance(path, (str, bytes, os.PathLike)):
        parts = Path(os.fsdecode(path)).parts
        if 'Ground_Truth' in parts or 'unused_labels' in parts or 'test' in parts:
            raise PermissionError('label/TEST access prohibited')


def rng_state():
    import numpy as np
    import torch
    return dict(torch=torch.get_rng_state().clone(),
                numpy=np.random.get_state(),
                cuda=[value.clone() for value in torch.cuda.get_rng_state_all()])


def restore_rng(state):
    import numpy as np
    import torch
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def compare(left, right, path, problems, tensors):
    import numpy as np
    import torch
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor):
            problems.append(path + ' type')
            return
        if left.shape != right.shape or left.dtype != right.dtype:
            problems.append(path + ' metadata')
            return
        tensors[0] += 1
        left_cpu = left.detach().cpu().contiguous()
        right_cpu = right.detach().cpu().contiguous()
        # Equal numeric zeros can have different sign bits. Enforce byte-level
        # identity for deterministic tensor paths, including signed zeros.
        equal = torch.equal(left_cpu.reshape(-1).view(torch.uint8),
                            right_cpu.reshape(-1).view(torch.uint8))
        if not equal:
            delta = (left.detach().cpu().double() - right.detach().cpu().double()).abs().max()
            problems.append(f'{path} values differ (max abs {float(delta)})')
        return
    if isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.dtype != right.dtype or left.shape != right.shape:
            problems.append(path + ' ndarray metadata')
            return
        tensors[0] += 1
        if not np.array_equal(left, right):
            problems.append(path + ' ndarray values differ')
        return
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            problems.append(path + ' keys')
            return
        for key in left:
            compare(left[key], right[key], f'{path}/{key}', problems, tensors)
        return
    if isinstance(left, (list, tuple)):
        if not isinstance(right, (list, tuple)) or len(left) != len(right):
            problems.append(path + ' length')
            return
        for index, (a, b) in enumerate(zip(left, right)):
            compare(a, b, f'{path}[{index}]', problems, tensors)
        return
    if left is None or right is None:
        if left is not right:
            problems.append(path + ' None mismatch')
        return
    if isinstance(left, float) and isinstance(right, float):
        if left != right and not (left != left and right != right):
            problems.append(path + ' float')
        return
    if left != right:
        problems.append(path + ' scalar')


def main():
    args = parser().parse_args()
    shared_pids = device_guard(args)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['MSTC_RCD_SAMPLER_THREADS'] = str(args.threads)
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
    sys.addaudithook(no_labels)
    import torch
    torch.set_num_threads(1)
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for
    import mstc.rcd_sampler as rcd

    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        probe = torch.empty(1, device=device)
        del probe
    source = PairedWindowSource(args.dataset)
    with patch('config._resolve_ground_truth_dir', return_value=str(args.output / 'unused_labels') + '/'):
        cfg = config_for(args.dataset, args.output / 'config', 'B', 6, 0)
    nodes = source.nodes()
    torch.manual_seed(cfg.rcd.seed)
    reference = build(source, cfg, device, nodes)
    candidate = deepcopy(reference)

    def optimizer_for(model):
        return torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                                weight_decay=cfg.detection.gnn_training.weight_decay)

    optimizer_reference = optimizer_for(reference)
    optimizer_candidate = optimizer_for(candidate)
    full = MappedHistory(source, cfg)
    reference.reset_state()
    candidate.reset_state()
    iterator = source.batches('train', cfg)
    for _ in range(args.start_batch):
        batch = next(iterator)
        reference.candidate_sampler.observe_batch(batch)
        candidate.candidate_sampler.observe_batch(batch)
        reference.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
        candidate.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
    measured = [next(iterator) for _ in range(args.batches + args.continuation_batches)]

    problems, tensors = [], [0]
    steps = []

    def run_step(model, optimizer, batch, backend, catalogue):
        os.environ['MSTC_RCD_SAMPLER_BACKEND'] = backend
        os.environ['MSTC_RCD_CATALOGUE'] = '1' if catalogue else '0'
        model.train()
        optimizer.zero_grad(set_to_none=True)
        result = model(batch.to(device), full)
        loss = result['loss']
        loss.backward()
        gradients = {name: (None if parameter.grad is None else parameter.grad.detach().clone())
                     for name, parameter in model.named_parameters()}
        optimizer.step()
        return dict(loss=loss.detach().clone(),
                    loss_type=result['loss_type'].detach().clone(),
                    loss_rcd=result['loss_rcd'].detach().clone(),
                    diagnostics={k: v for k, v in result['rcd_diagnostics'].items()
                                 if k in ('effective_negative_count', 'mean_effective_negatives',
                                          'negative_coverage', 'cold_start_ratio',
                                          'excluded_known_positive_count', 'missing_reasons')},
                    gradients=gradients,
                    parameters={name: parameter.detach().clone()
                                for name, parameter in model.named_parameters()},
                    adam=optimizer.state_dict(),
                    rng=rng_state(),
                    history=model.encoder.history_state_dict(),
                    catalogue=deepcopy(getattr(model.candidate_sampler, 'nodes', {})),
                    active=deepcopy(getattr(model.candidate_sampler, '_activity_pools', {})))

    for index, batch in enumerate(measured[:args.batches]):
        reference_rng = rng_state()
        left = run_step(reference, optimizer_reference, batch, 'python', False)
        restore_rng(reference_rng)
        right = run_step(candidate, optimizer_candidate, batch, 'native', True)
        step_problems = []
        compare(left, right, f'step{index}', step_problems, tensors)
        candidate.candidate_sampler.verify_native_catalogue()
        problems.extend(step_problems)
        steps.append(dict(index=index, batch_index=args.start_batch + index,
                          events=int(batch.num_events),
                          loss=float(left['loss']), problems=step_problems))

    # ---- checkpoint continuity: reference saves, candidate loads and continues.
    checkpoint_dir = args.output / 'checkpoint'
    checkpoint_dir.mkdir()
    from data_utils import save_training_checkpoint, load_training_checkpoint
    save_training_checkpoint(reference, optimizer_reference, 1, str(checkpoint_dir), cfg=cfg)
    torch.manual_seed(1234)  # ensure the loaded state, not the constructor, defines the model
    fresh = build(source, cfg, device, nodes)
    optimizer_fresh = optimizer_for(fresh)
    load_training_checkpoint(fresh, str(checkpoint_dir / 'checkpoint.pt'),
                             optimizer=optimizer_fresh, cfg=cfg, map_location='cpu',
                             restore_rng=True)
    # The production epoch boundary resets history/catalogue and replays TRAIN;
    # here both sides continue from the same saved (catalogueless) checkpoint.
    fresh.reset_state()
    reference.reset_state()
    continuation_problems = []
    continuation = []
    for index, batch in enumerate(measured[args.batches:]):
        for model in (reference, fresh):
            model.reset_state()
        reference_rng = rng_state()
        left = run_step(reference, optimizer_reference, batch, 'python', False)
        restore_rng(reference_rng)
        right = run_step(fresh, optimizer_fresh, batch, 'native', True)
        step_problems = []
        compare(left, right, f'continuation{index}', step_problems, tensors)
        fresh.candidate_sampler.verify_native_catalogue()
        continuation_problems.extend(step_problems)
        continuation.append(dict(index=index, events=int(batch.num_events),
                                 loss=float(left['loss']), problems=step_problems))
    problems.extend(continuation_problems)

    report = dict(dataset=args.dataset, device=str(device), start_batch=args.start_batch,
                  batches=args.batches, continuation_batches=args.continuation_batches,
                  threads=args.threads, shared_gpu_pids=shared_pids,
                  tensors_compared=tensors[0], steps=steps, continuation=continuation,
                  status='PASS' if not problems else 'FAIL', problems=problems[:20],
                  problem_count=len(problems), frozen_reference_commit=FROZEN,
                  checkpoint_sha256=hashlib.sha256(
                      (checkpoint_dir / 'checkpoint.pt').read_bytes()).hexdigest())
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('steps', 'continuation')},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
