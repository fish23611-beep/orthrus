"""Test a versioned full-TRAIN causal state snapshot outside production."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import random
from time import perf_counter

import numpy as np
import torch

from benchmark_nta_runtime_v3_replay import causal_fingerprint
from benchmark_nta_stages import exact_digest
from mstc.native_sampler import backend
from mstc.nta_experiment import configurations
from mstc.paired_data import MappedHistory, PairedWindowSource, sha256
from mstc.paired_experiment import build, git_commit, replay, score_nta_records

SCHEMA = 1
COLLECTIONS = ('pools', '_activity_pools', '_active_buckets', '_roles_by_node')


def source_binding(source, cfg):
    headers = [h for h in source.active if h['split'] == 'train']
    return dict(schema=SCHEMA, dataset=source.dataset, commit=git_commit(),
                native_sha256=sha256(backend().__file__),
                source_id=exact_digest(source.identity()), order_sha256=source.order_hash(),
                source_files=[(h['path'], sha256(h['path'])) for h in headers],
                window_range=[headers[0]['index'], headers[-1]['index']],
                event_count=sum(h['selected_events'] for h in headers),
                seed=cfg.rcd.seed, rcd=dict(cfg.rcd),
                history=cfg.detection.gnn_training.encoder.dump())


def pack(model):
    sampler = model.candidate_sampler
    nodes = sorted(sampler.nodes.items())
    by_side = [[], []]
    for node, entry in nodes:
        for side, features in entry['features'].items():
            by_side[side].append((node, features))
    sides = [(torch.tensor([node for node, _ in side], dtype=torch.long),
              torch.stack([features for _, features in side])) for side in by_side]
    rng = np.random.get_state()
    return dict(history=model.encoder.history_state_dict(), sides=sides,
                nodes=torch.tensor([(node, entry['type'], entry['count'], entry['first_t'])
                                    for node, entry in nodes], dtype=torch.long),
                catalogue={key: {k: sorted(v) for k, v in getattr(sampler, key).items()}
                           for key in COLLECTIONS},
                watermark=sampler.last_key, positive_time=sampler.positive_time,
                positives=sorted(sampler.positives), torch_rng=torch.get_rng_state(),
                python_rng=random.getstate(), numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]))


def unpack(model, state):
    model.eval()
    model.reset_state()
    model.encoder.load_history_state_dict(state['history'])
    sampler = model.candidate_sampler
    sampler.nodes = {node: dict(type=typ, count=count, first_t=first_t, features={})
                     for node, typ, count, first_t in state['nodes'].tolist()}
    for side, (ids, rows) in enumerate(state['sides']):
        for node, features in zip(ids.tolist(), rows.unbind()):
            sampler.nodes[node]['features'][side] = features
    for key in COLLECTIONS:
        mapping = {k: set(v) for k, v in state['catalogue'][key].items()}
        setattr(sampler, key, defaultdict(set, mapping) if key == 'pools' else mapping)
    sampler.last_key = state['watermark']
    sampler.positive_time = state['positive_time']
    sampler.positives = set(state['positives'])
    sampler._native_catalogue(backend())
    torch.set_rng_state(state['torch_rng'])
    random.setstate(state['python_rng'])
    name, keys, *rest = state['numpy_rng']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *rest))


def check_fresh_process(source, cfg, model, folder, root):
    before = perf_counter()
    metadata = json.loads((folder/'binding.json').read_text())
    previous = json.loads((folder/'result.json').read_text())
    current = source_binding(source, cfg)
    last = next(h for h in reversed(source.active) if h['split'] == 'train')
    end = last['selected_events'] - 1
    timestamp = int(source._raw(last['path']).t[end])
    current['watermark'] = (timestamp, last['global_offset'] + end)
    source_seconds = perf_counter() - before
    payload = folder/'history.pt'
    checksum = sha256(payload)
    recorded_binding = {key: value for key, value in metadata.items() if key != 'payload_sha256'}
    if exact_digest(current) != exact_digest(recorded_binding) or checksum != metadata['payload_sha256']:
        raise ValueError('fresh process rejected snapshot source or payload')
    loaded = torch.load(payload, map_location='cpu', mmap=True, weights_only=True)
    if loaded['binding'] != current or loaded['state']['watermark'] != current['watermark']:
        raise ValueError('fresh process rejected snapshot metadata or watermark')
    unpack(model, loaded['state'])
    restore_seconds = perf_counter() - before
    actual = causal_fingerprint(model)
    if exact_digest(actual) != exact_digest(previous['matching_boundary']):
        raise ValueError('fresh process snapshot state differs from replay')
    batch = next(source.batches('val', cfg))
    with torch.no_grad():
        result = score_nta_records(model, batch, MappedHistory(source, cfg), torch.device('cpu'), cfg.nta.scoring)
    expected = previous['matching_next']
    if exact_digest(result) != expected['score'] or exact_digest(causal_fingerprint(model)) != exact_digest(expected['after']):
        raise ValueError('fresh process next score or successor state differs from replay')
    output = dict(dataset=source.dataset, source_hash_seconds=source_seconds, restore_seconds=restore_seconds,
                  exact=True, payload_sha256=checksum, page_cache='system-managed')
    (root/'result.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu',), required=True)
    parser.add_argument('--dataset', choices=('THEIA_E3', 'THEIA_E5'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--restore-existing', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    device = torch.device('cpu')
    source = PairedWindowSource(args.dataset)
    _, cfg = configurations(args.dataset, args.output, 6)
    nodes = source.nodes()
    model = build(source, cfg, device, nodes)
    if args.restore_existing is not None:
        check_fresh_process(source, cfg, model, args.restore_existing, args.output)
        return
    receipt = replay(model, source, cfg)
    print(json.dumps(dict(stage='REPLAY', **receipt)), flush=True)
    before = causal_fingerprint(model)
    started = perf_counter()
    binding = source_binding(source, cfg)
    binding['watermark'] = model.candidate_sampler.last_key
    source_hash_seconds = perf_counter() - started
    print(json.dumps(dict(stage='SOURCE_HASH', seconds=source_hash_seconds)), flush=True)
    payload = args.output/'history.pt'
    temporary = args.output/'history.partial'
    started = perf_counter()
    torch.save(dict(binding=binding, state=pack(model)), temporary)
    os.replace(temporary, payload)
    bytes_written = payload.stat().st_size
    digest = sha256(payload)
    save_seconds = perf_counter() - started
    (args.output/'binding.json').write_text(json.dumps(dict(binding, payload_sha256=digest), indent=2) + '\n')

    batch = next(source.batches('val', cfg))

    def follow(candidate):
        with torch.no_grad():
            result = score_nta_records(candidate, batch, MappedHistory(source, cfg), device, cfg.nta.scoring)
        return dict(score=exact_digest(result), after=causal_fingerprint(candidate),
                    python_rng=exact_digest(random.getstate()),
                    numpy_rng=hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest())

    expected = follow(model)
    del model
    restores = []
    for label in ('fresh_model', 'repeat'):
        restored = build(source, cfg, device, nodes)
        started = perf_counter()
        current = source_binding(source, cfg)
        current['watermark'] = before['causal_watermark']
        verify_source = perf_counter() - started
        if current != binding or sha256(payload) != digest:
            raise ValueError('snapshot binding or checksum mismatch')
        started_load = perf_counter()
        loaded = torch.load(payload, map_location='cpu', mmap=True, weights_only=True)
        if loaded['binding'] != current or loaded['state']['watermark'] != current['watermark']:
            raise ValueError('snapshot watermark or metadata mismatch')
        unpack(restored, loaded['state'])
        mapped_restore = perf_counter() - started_load
        elapsed = perf_counter() - started
        if causal_fingerprint(restored) != before or follow(restored) != expected:
            raise ValueError('restored history or subsequent score differs from replay')
        restores.append(dict(label=label, total_seconds=elapsed, source_hash_seconds=verify_source,
                             mapped_restore_seconds=mapped_restore))
        del restored, loaded
        print(json.dumps(dict(stage='RESTORE', **restores[-1])), flush=True)

    result = dict(dataset=args.dataset, replay=receipt, bytes=bytes_written, payload_sha256=digest,
                  creation_seconds=source_hash_seconds+save_seconds, save_seconds=save_seconds,
                  source_hash_seconds=source_hash_seconds, restores=restores, exact=True,
                  matching_boundary=before, matching_next=expected)
    (args.output/'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
