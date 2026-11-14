#!/usr/bin/env python3
"""Measure normal VAL replay + scoring cost independently from TRAIN throughput."""
import argparse, json, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--model', choices=['A', 'B'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--physical-gpu-id', type=int, required=True)
    p.add_argument('--val-batches', type=int, default=0,
                   help='0 = full VAL; otherwise measure a bounded prefix')
    p.add_argument('--no-replay', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    import torch
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for, replay, val_objective, score_batches
    from mstc.experiment_utils import sanitized_config
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    source = PairedWindowSource(args.dataset)
    cfg = config_for(args.dataset, args.output / 'config', args.model, 6, 0)
    nodes = source.nodes()
    info = dict(dataset=args.dataset, model=args.model, node_count=int(nodes.numel()),
                inventory=source.inventory())
    started = time.perf_counter()
    model = build(source, cfg, device, nodes)
    full = MappedHistory(source, cfg)
    torch.cuda.synchronize()
    info['build_seconds'] = time.perf_counter() - started
    started = time.perf_counter()
    if args.no_replay:
        info['replay'] = None
    else:
        receipt = replay(model, source, cfg)
        torch.cuda.synchronize()
        info['replay'] = dict(receipt, wall_seconds=time.perf_counter() - started,
                              events_per_second=receipt['events'] / (time.perf_counter() - started))
    def limited_chunks():
        for index, records in enumerate(score_batches(model, source, cfg, 'val', full, device)):
            if args.val_batches and index >= args.val_batches:
                break
            yield records
    started = time.perf_counter()
    metrics = val_objective(limited_chunks())
    torch.cuda.synchronize()
    val_seconds = time.perf_counter() - started
    info['normal_val'] = dict(metrics, wall_seconds=val_seconds,
                              events_per_second=metrics['val_events'] / val_seconds,
                              measured_batches=args.val_batches or None,
                              extrapolated_full_seconds=(
                                  val_seconds * info['inventory']['val']['events']
                                  / metrics['val_events']))
    info['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    (args.output / 'residue.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
