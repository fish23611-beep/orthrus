#!/usr/bin/env python3
"""Matched normal-VAL prefix, frozen encoder vs fast, one full TRAIN replay."""
import argparse
from copy import deepcopy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['THEIA_E3','THEIA_E5'], required=True)
    p.add_argument('--model', choices=['A','B'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batches', type=int, default=64)
    p.add_argument('--physical-gpu-id', type=int, required=True)
    a = p.parse_args()
    if not 1 <= a.batches <= 256:
        raise ValueError('bounded normal VAL prefix only')
    if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.physical_gpu_id):
        raise PermissionError('GPU authorization/mapping mismatch')
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    import factory
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for, replay, score_batches, val_objective
    from p521_support import digest, rng_state, restore_rng, catalogue_state, restore_catalogue
    torch.set_num_threads(1)
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    source = PairedWindowSource(a.dataset)
    cfg = config_for(a.dataset, a.output/'config', a.model, 6, 0)
    nodes = source.nodes()
    frozen_code = subprocess.check_output(['git','show','346118b:src/mstc/multiscale_encoder.py'], cwd=ROOT, text=True)
    module = types.ModuleType('mstc._ab_fast_frozen_encoder')
    sys.modules[module.__name__] = module
    exec(compile(frozen_code, 'p521_frozen_multiscale_encoder.py', 'exec'), module.__dict__)
    original = factory.MultiScaleOrthrusEncoder
    started = time.perf_counter()
    try:
        factory.MultiScaleOrthrusEncoder = module.MultiScaleOrthrusEncoder
        base = build(source, cfg, device, nodes)
    finally:
        factory.MultiScaleOrthrusEncoder = original
    torch.cuda.synchronize(); base_build = time.perf_counter()-started
    started = time.perf_counter()
    fast = build(source, cfg, device, nodes)
    torch.cuda.synchronize(); fast_build = time.perf_counter()-started
    assert digest(base.state_dict()) == digest(fast.state_dict())
    initial_rng = rng_state(device)
    receipt = replay(base, source, cfg)
    # Replay code and HistoryStore are unchanged. Clone its exact authoritative
    # output to avoid a second 12M-event replay merely for a VAL comparison.
    started = time.perf_counter()
    fast.encoder.load_history_state_dict(deepcopy(base.encoder.history_state_dict()))
    if a.model == 'B':
        restore_catalogue(fast.candidate_sampler, deepcopy(catalogue_state(base.candidate_sampler)))
        assert digest(catalogue_state(base.candidate_sampler)) == digest(catalogue_state(fast.candidate_sampler))
    history = digest(base.encoder.history_state_dict())
    assert history == digest(fast.encoder.history_state_dict())
    restored_seconds = time.perf_counter()-started
    results = {}
    for tag, model in [('baseline', base), ('fast', fast)]:
        restore_rng(initial_rng)
        source.raw_cache.clear()
        full = MappedHistory(source, cfg)
        h = hashlib.sha256()
        batches = [0]
        captured = []
        def chunks():
            for records in itertools.islice(score_batches(model, source, cfg, 'val', full, device), a.batches):
                batches[0] += 1
                captured.append(records)
                yield records
        torch.cuda.synchronize(); started = time.perf_counter()
        metrics = val_objective(chunks())
        torch.cuda.synchronize(); seconds = time.perf_counter()-started
        for records in captured:
            h.update(digest(records).encode())
        results[tag] = dict(metrics=metrics, score_sha256=h.hexdigest(), batches=batches[0],
                            seconds=seconds, events_s=metrics['val_events']/seconds,
                            rng_after=digest(rng_state(device)))
    assert results['baseline']['metrics'] == results['fast']['metrics']
    assert results['baseline']['score_sha256'] == results['fast']['score_sha256']
    assert results['baseline']['rng_after'] == results['fast']['rng_after']
    info = dict(status='PASS', dataset=a.dataset, model=a.model, results=results,
                speedup=results['fast']['events_s']/results['baseline']['events_s'],
                replay_baseline=receipt, fast_replay='authoritative state cloned; no independent timing in this probe',
                initial_history=history, build_seconds=dict(baseline=base_build, fast=fast_build),
                state_clone_seconds=restored_seconds, frozen_encoder_sha256=hashlib.sha256(frozen_code.encode()).hexdigest(),
                source_identity=source.identity(), physical_gpu_id=a.physical_gpu_id,
                score_hash_in_timing=False, full_val_measured=False)
    (a.output/'comparison.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in info.items() if k != 'source_identity'},ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
