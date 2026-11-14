#!/usr/bin/env python3
"""Bounded real Epoch-3 checkpoint -> reset -> Epoch-4 continuity probe."""
import argparse
from copy import deepcopy
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-boundary', type=Path)
    p.add_argument('--batches', type=int, default=16)
    p.add_argument('--physical-gpu-id', type=int, required=True)
    p.add_argument('--load-only', action='store_true', help='three loads and one reset; no training update')
    a = p.parse_args()
    if not 1 <= a.batches <= 32:
        raise ValueError('bounded verification only')
    if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.physical_gpu_id):
        raise PermissionError('GPU mapping/authorization mismatch')
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(a.repo / 'src'), str(a.repo)]
    import torch
    from p521_support import digest, rng_state, tree_errors
    from mstc.paired_data import PairedWindowSource, MappedHistory, sha256
    from mstc.paired_experiment import build, config_for
    from data_utils import load_training_checkpoint, save_training_checkpoint
    torch.set_num_threads(1)
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    source = PairedWindowSource('THEIA_E5')
    cfg = config_for('THEIA_E5', a.output / 'config', 'A', 6, 0)
    nodes = source.nodes()
    build_started = time.perf_counter()
    model = build(source, cfg, device, nodes)
    torch.cuda.synchronize()
    build_seconds = time.perf_counter()-build_started
    opt = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                           weight_decay=cfg.detection.gnn_training.weight_decay)
    start = time.perf_counter()
    receipt = load_training_checkpoint(model, str(a.checkpoint), optimizer=opt,
                                      cfg=cfg, map_location='cpu', restore_rng=True)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    assert receipt['epoch'] == 3 and receipt['complete']
    initial = dict(parameters=deepcopy(model.state_dict()), optimizer=deepcopy(opt.state_dict()),
                   rng=rng_state(device))
    payload = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    tree_errors(payload['model_state_dict'], initial['parameters'])
    tree_errors(payload['optimizer_state_dict'], initial['optimizer'])
    tree_errors(payload['python_random_state'], initial['rng']['python'])
    tree_errors(payload['numpy_random_state'], initial['rng']['numpy'])
    tree_errors(payload['torch_cpu_rng_state'], initial['rng']['torch'])
    tree_errors(payload['torch_cuda_rng_states'], initial['rng']['cuda'])
    if a.load_only:
        times = [load_seconds]
        for _ in range(2):
            started = time.perf_counter()
            load_training_checkpoint(model,str(a.checkpoint),optimizer=opt,cfg=cfg,
                                     map_location='cpu',restore_rng=True)
            torch.cuda.synchronize(); times.append(time.perf_counter()-started)
        started = time.perf_counter(); model.reset_state(); model.train()
        torch.cuda.synchronize(); reset_seconds = time.perf_counter()-started
        info = dict(status='PASS', epoch=3, model_build_seconds=build_seconds,
                    checkpoint_load_seconds=times, reset_seconds=reset_seconds,
                    loaded_digest=digest(initial), training_updates=0,
                    physical_gpu_id=a.physical_gpu_id,checkpoint_sha256=sha256(a.checkpoint))
        (a.output/'load_cost.json').write_text(json.dumps(info,indent=2))
        print(json.dumps(info),flush=True)
        return
    if a.save_boundary:
        a.save_boundary.mkdir(parents=True, exist_ok=False)
        saved = save_training_checkpoint(model, opt, 3, str(a.save_boundary), cfg=cfg)
        tree_errors(payload, saved)
    # Identical to train_model: no replay into TRAIN; reset at epoch boundary.
    model.reset_state(); model.train()
    reset = model.encoder.history_state_dict()
    full = MappedHistory(source, cfg)
    discrete = []
    for obj, name, label in ((type(model.encoder.neighbor_loader), '__call__', 'neighbors'),
                             (model.encoder, '_scan_scale', 'records'),
                             (model.encoder.shared_graph_encoder, 'forward', 'graph')):
        original = getattr(obj, name)
        def wrapped(*args, _original=original, _label=label, **kwargs):
            out = _original(*args, **kwargs)
            value = (args[0], args[1], kwargs.get('edge_feats'), out) if _label == 'graph' else out
            discrete.append((_label, digest(value)))
            return out
        setattr(obj, name, wrapped)
    steps = []
    for batch in itertools.islice(source.batches('train', cfg), a.batches):
        event = digest({k: v for k, v in batch.items()})
        opt.zero_grad(set_to_none=True)
        out = model(batch.to(device), full)
        assert torch.isfinite(out['loss'])
        out['loss'].backward()
        grads = {k: None if v.grad is None else v.grad.detach().cpu().clone() for k, v in model.named_parameters()}
        assert len(grads) == len(list(model.parameters()))
        assert all(v is None or torch.isfinite(v).all() for v in grads.values())
        opt.step()
        steps.append(dict(event=event, discrete=list(discrete),
                          history=digest(model.encoder.history_state_dict()),
                          loss={k: v.detach().cpu().clone() for k, v in out.items() if k in ('loss', 'loss_type')},
                          gradients=grads, parameters=deepcopy(model.state_dict()),
                          optimizer=deepcopy(opt.state_dict()), rng=rng_state(device)))
        discrete.clear()
    torch.cuda.synchronize()
    trace = dict(initial=initial, reset=reset, steps=steps)
    torch.save(trace, a.output / 'trace.pt')
    info = dict(status='PASS', checkpoint=str(a.checkpoint), checkpoint_sha256=sha256(a.checkpoint),
                epoch=3, target_epoch=4, batches=len(steps), initial_digest=digest(initial),
                reset_history_digest=digest(reset), trace_sha256=sha256(a.output / 'trace.pt'),
                train_order_sha256=source.order_hash(), source_identity=source.identity(),
                gpu=torch.cuda.get_device_name(), physical_gpu_id=a.physical_gpu_id,
                torch_version=torch.__version__, seconds=time.perf_counter()-start,
                code_sha256={str(f.relative_to(a.repo)): sha256(f) for f in sorted((a.repo/'src/mstc').glob('*.py'))})
    (a.output/'receipt.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in info.items() if k not in ('source_identity','code_sha256')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
