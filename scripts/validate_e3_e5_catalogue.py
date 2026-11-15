#!/usr/bin/env python3
"""Real-data exactness + paired performance validation for the E3/E5 sampler.

Compares the frozen reference sampler (``2195f9e``) against the optimized
catalogue/parallel implementation on identical real TRAIN batches:

* complete ranked candidate multiset per event (event id, node, BLAKE2b digest);
* exact Top-K candidate tensors, mask, reasons and diagnostics;
* full authoritative catalogue state and the native mirror;
* paired wall time of ``prepare_batch`` (interleaved, both orders).

CPU only; never enables CUDA, never reads TEST or labels, never writes into a
formal output directory. A bounded causal prefix is rebuilt with the frozen
``observe_batch`` path so the compared state is exactly the state the formal
trainer would hold at that batch index.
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
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FROZEN = '2195f9e'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['THEIA_E3', 'THEIA_E5'], required=True)
    p.add_argument('--start-batch', type=int, required=True)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--rounds', type=int, default=2, help='interleaved timing rounds')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--no-audit-universe', dest='audit_universe', action='store_false')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--label', default=None)
    return p


def clone_sampler(sampler):
    """Deep-copy the authoritative catalogue state, never the native capsule."""
    saved = {name: getattr(sampler, name, None)
             for name in ('_catalogue', '_catalogue_module', '_catalogue_audit')}
    sampler._catalogue = None
    sampler._catalogue_module = None
    sampler._catalogue_audit = None
    try:
        clone = deepcopy(sampler)
    finally:
        for name, value in saved.items():
            setattr(sampler, name, value)
    clone._catalogue = None
    clone._catalogue_module = None
    clone._catalogue_audit = None
    clone._catalogue_stale = True
    return clone


def no_labels(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir') or not args:
        return
    path = args[0]
    if isinstance(path, (str, bytes, os.PathLike)):
        parts = Path(__import__('os').fsdecode(path)).parts
        if 'Ground_Truth' in parts or 'unused_labels' in parts or 'test' in parts:
            raise PermissionError('label/TEST access prohibited')


def frozen_sampler():
    name = 'mstc._extreme_frozen_reference'
    module = types.ModuleType(name)
    sys.modules[name] = module
    code = __import__('subprocess').check_output(
        ['git', 'show', FROZEN + ':src/mstc/rcd_sampler.py'], cwd=ROOT, text=True)
    exec(compile(code, 'extreme_frozen_rcd_sampler.py', 'exec'), module.__dict__)
    return module.RelationCandidateSampler


def catalogue_digest(sampler):
    payload = hashlib.sha256()
    for node in sorted(sampler.nodes):
        entry = sampler.nodes[node]
        payload.update(node.to_bytes(8, 'little', signed=True))
        payload.update(repr((entry['type'], entry['count'], entry['first_t'])).encode())
        for side in sorted(entry['features']):
            payload.update(bytes([side]))
            payload.update(entry['features'][side].detach().cpu().contiguous().numpy().tobytes())
    roles = sorted((repr(role), tuple(sorted(pool))) for role, pool in sampler.pools.items())
    payload.update(repr(roles).encode())
    activity = sorted(((repr(role), bucket, tuple(sorted(members)))
                       for (role, bucket), members in sampler._activity_pools.items() if members))
    payload.update(repr(activity).encode())
    return payload.hexdigest()


def compare_candidates(reference, candidate):
    import torch
    problems = []
    for field in ('edge_index', 'mask', 'x_src', 'x_dst'):
        left = getattr(reference, field)
        right = getattr(candidate, field)
        if left.shape != right.shape or left.dtype != right.dtype:
            problems.append(f'{field} metadata {left.shape}/{left.dtype} vs {right.shape}/{right.dtype}')
        elif not torch.equal(left, right):
            problems.append(f'{field} values differ')
    if reference.reasons != candidate.reasons:
        problems.append('reasons differ')
    left = {k: v for k, v in reference.diagnostics.items() if k != 'candidate_seconds'}
    right = {k: v for k, v in candidate.diagnostics.items() if k != 'candidate_seconds'}
    if left != right:
        problems.append('diagnostics differ: ' + repr({k: (left.get(k), right.get(k))
                                                        for k in set(left) | set(right)
                                                        if left.get(k) != right.get(k)}))
    return problems


def main():
    args = parser().parse_args()
    if args.batches < 1 or args.rounds < 1 or args.threads < 1:
        raise ValueError('positive bounded budget required')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['MSTC_RCD_SAMPLER_BACKEND'] = 'native'
    os.environ['MSTC_RCD_CATALOGUE'] = '1'
    os.environ['MSTC_RCD_SAMPLER_THREADS'] = str(args.threads)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
    sys.addaudithook(no_labels)
    import torch
    torch.set_num_threads(1)
    from mstc.paired_data import PairedWindowSource
    from mstc.paired_experiment import config_for
    from mstc.rcd_sampler import RelationCandidateSampler
    import mstc.native_sampler as native_sampler

    worker_threads = int(native_sampler._extension().sampler_threads())
    source = PairedWindowSource(args.dataset)
    with patch('config._resolve_ground_truth_dir', return_value=str(args.output / 'unused_labels') + '/'):
        cfg = config_for(args.dataset, args.output / 'config', 'B', 6, 0)

    reference = frozen_sampler()(cfg.rcd.seed, cfg.rcd.sampler_version, cfg.rcd.sampler_strategy)
    candidate = RelationCandidateSampler(cfg.rcd.seed, cfg.rcd.sampler_version, cfg.rcd.sampler_strategy)

    replay_started = perf_counter()
    iterator = source.batches('train', cfg)
    replay_events = 0
    for index in range(args.start_batch):
        batch = next(iterator)
        reference.observe_batch(batch)
        candidate.observe_batch(batch)
        replay_events += batch.num_events
    replay_seconds = perf_counter() - replay_started
    measured = [next(iterator) for _ in range(args.batches)]

    report = dict(dataset=args.dataset, start_batch=args.start_batch, batches=args.batches,
                  batch_events=[int(b.num_events) for b in measured],
                  frozen_commit=FROZEN, worker_threads=worker_threads, label=args.label,
                  reference_catalogue_nodes=len(reference.nodes),
                  catalogue_nodes=len(candidate.nodes),
                  replay_events=replay_events, replay_seconds=replay_seconds,
                  rounds=args.rounds)

    # ---- exactness pass: universe audit + outputs + state, batch by batch.
    state = dict(event=None)
    original_begin = RelationCandidateSampler._begin_event

    def begin(self, src, dst, rel, timestamp, eid):
        state['event'] = eid
        return original_begin(self, src, dst, rel, timestamp, eid)

    reference_stream, candidate_stream = [], []
    original_reference_rank = reference._rank

    def reference_rank(eid, node):
        digest = original_reference_rank(eid, node)
        reference_stream.append((eid, int(node), bytes(digest)))
        return digest

    problems = []
    per_batch = []
    # Pristine copies of the pre-batch state for the paired timing pass.
    timing_reference = clone_sampler(reference)
    timing_candidate = clone_sampler(candidate)
    RelationCandidateSampler._begin_event = begin
    reference._rank = reference_rank
    if args.audit_universe:
        candidate._catalogue_audit = lambda node, digest: candidate_stream.append(
            (state['event'], int(node), bytes(digest)))
    try:
        for index, batch in enumerate(measured):
            reference_buffer = len(reference_stream)
            candidate_buffer = len(candidate_stream)
            left, left_pending = reference.prepare_batch(batch, cfg.rcd.k_train)
            right, right_pending = candidate.prepare_batch(batch, cfg.rcd.k_train)
            batch_problems = compare_candidates(left, right)
            if catalogue_digest(left_pending) != catalogue_digest(right_pending):
                batch_problems.append('pending catalogue state differs')
            if args.audit_universe:
                left_universe = sorted(reference_stream[reference_buffer:])
                right_universe = sorted(candidate_stream[candidate_buffer:])
                if left_universe != right_universe:
                    batch_problems.append(
                        'candidate multiset differs: reference %d vs candidate %d'
                        % (len(left_universe), len(right_universe)))
            reference.commit_prepared(left_pending)
            candidate.commit_prepared(right_pending)
            candidate.verify_native_catalogue()
            if catalogue_digest(reference) != catalogue_digest(candidate):
                batch_problems.append('committed catalogue state differs')
            problems.extend(batch_problems)
            per_batch.append(dict(index=index, batch_index=args.start_batch + index,
                                  events=int(batch.num_events),
                                  ranked_reference=len(reference_stream) - reference_buffer,
                                  ranked_candidate=len(candidate_stream) - candidate_buffer,
                                  problems=batch_problems))
    finally:
        RelationCandidateSampler._begin_event = original_begin
        reference._rank = original_reference_rank
        candidate._catalogue_audit = None
    report['exactness'] = dict(
        status='PASS' if not problems else 'FAIL', problems=problems,
        reference_candidates=len(reference_stream), candidate_candidates=len(candidate_stream),
        reference_universe_sha256=hashlib.sha256(repr(reference_stream).encode()).hexdigest(),
        candidate_universe_sha256=hashlib.sha256(repr(candidate_stream).encode()).hexdigest(),
        reference_multiset_sha256=hashlib.sha256(repr(sorted(reference_stream)).encode()).hexdigest(),
        candidate_multiset_sha256=hashlib.sha256(repr(sorted(candidate_stream)).encode()).hexdigest(),
        catalogue_digest_reference=catalogue_digest(reference),
        catalogue_digest_candidate=catalogue_digest(candidate),
        native_mirror='PASS', per_batch=per_batch,
        universe_audited=bool(args.audit_universe))

    # ---- paired interleaved prepare timing from identical catalogue copies.
    base_reference = timing_reference
    base_candidate = timing_candidate
    rows = []
    for round_index in range(args.rounds):
        order = ('reference', 'candidate') if round_index % 2 == 0 else ('candidate', 'reference')
        for name in order:
            sampler = base_reference if name == 'reference' else base_candidate
            started = perf_counter()
            _, pending = sampler.prepare_batch(measured[round_index % len(measured)], cfg.rcd.k_train)
            elapsed = perf_counter() - started
            rows.append(dict(round=round_index, variant=name, seconds=elapsed))
            if hasattr(sampler, 'abort_prepared'):
                sampler.abort_prepared()
    totals = {name: sum(row['seconds'] for row in rows if row['variant'] == name)
              for name in ('reference', 'candidate')}
    report['timing'] = dict(
        rows=rows, reference_seconds=totals['reference'], candidate_seconds=totals['candidate'],
        speedup=totals['reference'] / totals['candidate'] if totals['candidate'] else None)
    report['status'] = report['exactness']['status']
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('timing', 'exactness')},
                     ensure_ascii=False), flush=True)
    print(json.dumps(dict(status=report['exactness']['status'],
                          problems=report['exactness']['problems'][:5],
                          ranked_reference=report['exactness']['reference_candidates'],
                          ranked_candidate=report['exactness']['candidate_candidates'],
                          universe_sha_equal=(report['exactness']['reference_universe_sha256']
                                              == report['exactness']['candidate_universe_sha256']),
                          catalogue_digest_equal=(report['exactness']['catalogue_digest_reference']
                                                  == report['exactness']['catalogue_digest_candidate'])),
                     ensure_ascii=False), flush=True)
    print(json.dumps(report['timing'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
