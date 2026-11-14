#!/usr/bin/env python3
"""Dump every intermediate tensor of one frozen train step and the VAL probe."""
import argparse, hashlib, json, sys
from copy import deepcopy
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--stage', default='Early')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--physical-gpu-id', type=int, required=True)
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--warmup', type=int, default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    import torch
    from p521_support import digest, specs_for, batch_at, load_snapshot, tree_errors, rng_state, restore_rng
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for
    import mstc.multiscale_encoder as me
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    source = PairedWindowSource(args.dataset)
    cfg = config_for(args.dataset, args.output / 'config', 'A', 6, 0)
    nodes = source.nodes(); specs = specs_for(source, cfg)
    snap = load_snapshot(args.snapshots / f'{args.stage}.pt')
    model = build(source, cfg, device, nodes)
    model.encoder.load_history_state_dict(snap['history'])
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-5)
    full = MappedHistory(source, cfg)
    start = snap['next_batch_index']
    record = {}
    initial = dict(parameters=deepcopy(model.state_dict()),
                   optimizer=deepcopy(optimizer.state_dict()),
                   rng=rng_state(device))
    def put(name, value):
        if isinstance(value, torch.Tensor):
            record[name] = value.detach().cpu().clone()
        else:
            record[name] = value
    selected = specs[start:start + args.warmup] + specs[start:start + args.steps]
    for step, spec in enumerate(selected):
        if step == args.warmup and args.warmup:
            model.load_state_dict(initial['parameters'])
            optimizer.load_state_dict(initial['optimizer'])
            reset = load_snapshot(args.snapshots / f'{args.stage}.pt')
            model.encoder.load_history_state_dict(reset['history'])
            restore_rng(initial['rng'])
            del reset
        measured = step - args.warmup
        batch = batch_at(source, cfg, spec).to(device)
        put(f'train{measured}.batch_digest', digest({k: v for k, v in batch.items()}))
        put(f'train{measured}.pre_params_digest', digest(model.state_dict()))
        optimizer.zero_grad(set_to_none=True)
        out = model(batch, full)
        put(f'train{measured}.loss', {k: v.detach().cpu() for k, v in out.items()
                                      if k in ('loss', 'loss_type', 'loss_rcd')})
        out['loss'].backward()
        put(f'train{measured}.grad_digest', digest({k: p.grad for k, p in model.named_parameters()
                                                    if p.grad is not None}))
        optimizer.step()
    put('params_digest', digest(model.state_dict()))
    put('history_digest', digest(model.encoder.history_state_dict()))
    # instrument the VAL forward
    captured = {}
    def wrap_encode_scale(original):
        def call(self, scale_index, sampled, *a, **kw):
            for key, value in sampled.items():
                if isinstance(value, torch.Tensor):
                    captured[f'sampled.{me._SCALE_NAMES[scale_index]}.{key}'] = value.detach().cpu().clone()
            result = original(self, scale_index, sampled, *a, **kw)
            for i, name in enumerate(('src', 'dst', 'mask')):
                captured[f'encode.{me._SCALE_NAMES[scale_index]}.{name}'] = result[i].detach().cpu().clone()
            return result
        return call
    me.MultiScaleOrthrusEncoder._encode_scale = wrap_encode_scale(me.MultiScaleOrthrusEncoder._encode_scale)
    def hook(name):
        def fn(module, inputs, output):
            if isinstance(output, torch.Tensor):
                captured[name] = output.detach().cpu().clone()
            elif isinstance(output, (tuple, list)):
                for i, item in enumerate(output):
                    if isinstance(item, torch.Tensor):
                        captured[f'{name}.{i}'] = item.detach().cpu().clone()
        return fn
    for name, module in (('src_linear', model.encoder.src_linear),
                         ('dst_linear', model.encoder.dst_linear),
                         ('current_src_out_proj', model.encoder.current_src_out_proj),
                         ('current_dst_out_proj', model.encoder.current_dst_out_proj),
                         ('gate_mlp', model.encoder.gate_mlp),
                         ('gnn.conv1', model.encoder.shared_graph_encoder.conv),
                         ('gnn.conv2', model.encoder.shared_graph_encoder.conv2),
                         ('encoder', model.encoder)):
        module.register_forward_hook(hook(name))
    model.eval()
    val_batch = next(source.batches('val', cfg))
    put('val.batch_digest', digest({k: v for k, v in val_batch.items()}))
    with torch.no_grad():
        val_out = model(val_batch.to(device), full, inference=True)
    put('val.loss_type', val_out['loss_type'])
    for key, value in captured.items():
        put(key, value)
    torch.save(record, args.output / 'forward_dump.pt')
    print(json.dumps(dict(output=str(args.output), tensors=len(record)), ensure_ascii=False))

if __name__ == '__main__':
    main()
