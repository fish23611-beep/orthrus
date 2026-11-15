"""Catalogue-mirror + parallel exact Top-K differential tests.

The frozen reference is read from git (``2195f9e``); the optimized sampler runs
with ``MSTC_RCD_CATALOGUE=1``. Because the mirror may enumerate the same
candidate multiset in a different (unobservable) order, the comparison is:

* identical Top-K candidates, mask, features, reasons and diagnostics;
* identical candidate **multiset** per event (event id, node, digest);
* identical pending and committed catalogue state;
* identical native mirror versus the authoritative Python buckets;
* a rolled-back transaction leaves both states untouched.
"""
from copy import deepcopy
import os
import sys
import types
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from mstc.rcd_sampler import RelationCandidateSampler
from scripts.p521_support import canonical_candidates, catalogue_state, tree_errors
from tests.test_p5_21_long_history import data, batches, check_index

FROZEN = '2195f9e'


def frozen_sampler():
    name = 'mstc._extreme_frozen_reference'
    module = types.ModuleType(name)
    sys.modules[name] = module
    code = subprocess.check_output(['git', 'show', FROZEN + ':src/mstc/rcd_sampler.py'],
                                   cwd=ROOT, text=True)
    exec(compile(code, 'extreme_frozen_rcd_sampler.py', 'exec'), module.__dict__)
    return module.RelationCandidateSampler


def native():
    return pytest.importorskip('mstc._rcd_native', reason='explicit native build required')


@pytest.fixture(autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


def run_pair(k, threads, size=512):
    """Run frozen reference and catalogue backend on identical synthetic batches."""
    module = native()
    original_begin = RelationCandidateSampler._begin_event
    state = dict(event=None)

    def begin(self, src, dst, rel, timestamp, eid):
        state['event'] = eid
        return original_begin(self, src, dst, rel, timestamp, eid)

    old, new = frozen_sampler()(17), RelationCandidateSampler(17)
    reference_stream, candidate_stream = [], []
    original_rank = old._rank

    def rank(eid, node):
        digest = original_rank(eid, node)
        reference_stream.append((eid, int(node), bytes(digest)))
        return digest

    old._rank = rank
    RelationCandidateSampler._begin_event = begin
    new._catalogue_audit = lambda node, digest: candidate_stream.append(
        (state['event'], int(node), bytes(digest)))
    try:
        with patch.dict(os.environ, MSTC_RCD_SAMPLER_BACKEND='native',
                        MSTC_RCD_CATALOGUE='1', MSTC_RCD_SAMPLER_THREADS=str(threads)):
            for batch in batches(data(1024), size):
                reference_buffer = len(reference_stream)
                candidate_buffer = len(candidate_stream)
                left, left_pending = old.prepare_batch(batch, k)
                right, right_pending = new.prepare_batch(batch, k)
                tree_errors(canonical_candidates(left), canonical_candidates(right))
                tree_errors(catalogue_state(left_pending), catalogue_state(right_pending))
                assert sorted(reference_stream[reference_buffer:]) == \
                       sorted(candidate_stream[candidate_buffer:])
                old.commit_prepared(left_pending)
                new.commit_prepared(right_pending)
                new.verify_native_catalogue()
                tree_errors(catalogue_state(old), catalogue_state(new))
                check_index(new)
    finally:
        RelationCandidateSampler._begin_event = original_begin
        new._catalogue_audit = None
    return old, new, len(reference_stream)


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('k', [1, 4])
def test_catalogue_differential_multiset_and_state(k, threads):
    old, new, ranked = run_pair(k, threads)
    assert ranked > 0
    assert old.last_key == new.last_key


def test_thread_count_does_not_change_results():
    left, _, _ = run_pair(4, 1)
    right, _, _ = run_pair(4, 4)
    tree_errors(catalogue_state(left), catalogue_state(right))


def test_rollback_restores_native_mirror():
    native()
    sampler = RelationCandidateSampler(3)
    with patch.dict(os.environ, MSTC_RCD_SAMPLER_BACKEND='native', MSTC_RCD_CATALOGUE='1'):
        first = next(batches(data(512), 128))
        candidates, pending = sampler.prepare_batch(first, 4)
        sampler.commit_prepared(pending)
        before_native = {}
        for (role, bucket), members in sampler._activity_pools.items():
            pool = sampler._pool_ids.get(role)
            before_native[(role, bucket)] = sorted(native().catalogue_nodes(
                sampler._catalogue, pool, bucket)) if pool is not None else sorted(members)
        before_python = deepcopy(catalogue_state(sampler))
        second = next(batches(data(512), 128))
        original = sampler.sample_batch
        try:
            sampler.sample_batch = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom'))
            with pytest.raises(RuntimeError):
                sampler.prepare_batch(second, 4)
        finally:
            sampler.sample_batch = original
        sampler.verify_native_catalogue()
        for (role, bucket), members in sampler._activity_pools.items():
            pool = sampler._pool_ids.get(role)
            if pool is not None:
                assert sorted(native().catalogue_nodes(sampler._catalogue, pool, bucket)) == \
                       before_native[(role, bucket)]
        tree_errors(before_python, catalogue_state(sampler))


def test_catalogue_is_opt_in():
    native()
    sampler = RelationCandidateSampler(5)
    with patch.dict(os.environ, MSTC_RCD_SAMPLER_BACKEND='native', MSTC_RCD_CATALOGUE='0'):
        candidates, pending = sampler.prepare_batch(next(batches(data(256), 64)), 4)
    assert sampler._catalogue is None
    assert candidates.mask.any()
