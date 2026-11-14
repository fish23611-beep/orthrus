#!/usr/bin/env python3
"""Verify that an old A checkpoint continues exactly under a given code tree."""
import argparse, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--stage', default='Early')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--physical-gpu-id', type=int, required=True)
    p.add_argument('--full-replay', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    import torch
    from p521_support import digest, specs_for, batch_at, load_snapshot, rng_state
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for, replay
    from data_utils import load_training_checkpoint
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    source = PairedWindowSource(args.dataset)
    cfg = config_for(args.dataset, args.output / 'config', 'A', 6, 0)
    nodes = source.nodes(); specs = specs_for(source, cfg)
    model = build(source, cfg, device, nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-5)
    receipt = load_training_checkpoint(model, str(args.checkpoint), optimizer=optimizer,
                                       cfg=cfg, map_location='cpu', restore_rng=True)
    full = MappedHistory(source, cfg)
    info = dict(epoch=receipt['epoch'],
                loaded_parameters=digest(model.state_dict()),
                loaded_optimizer=digest(optimizer.state_dict()),
                loaded_rng=digest(rng_state(device)))
    if args.full_replay:
        info['replay'] = replay(model, source, cfg)
        start = 0
    else:
        snap = load_snapshot(args.snapshots / f'{args.stage}.pt')
        model.encoder.load_history_state_dict(snap['history'])
        start = snap['next_batch_index']
    info['history_after_load'] = digest(model.encoder.history_state_dict())
    model.train()
    batch = batch_at(source, cfg, specs[start]).to(device)
    optimizer.zero_grad(set_to_none=True)
    out = model(batch, full)
    out['loss'].backward()
    info['loss'] = {k: float(v) for k, v in out.items() if k in ('loss', 'loss_type', 'loss_rcd')}
    info['gradients'] = digest({k: p.grad for k, p in model.named_parameters() if p.grad is not None})
    optimizer.step()
    info['parameters_after_step'] = digest(model.state_dict())
    info['optimizer_after_step'] = digest(optimizer.state_dict())
    info['rng_after_step'] = digest(rng_state(device))
    (args.output / 'resume_probe.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
