"""Exact reference paths for the NTA performance changes."""

import csv
import gzip
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mstc.calibration import HierarchicalRelationCalibrator
from mstc.native_sampler import backend
from mstc.nta_calibration import fit_normal_columns, query_batch, validation_columns
from mstc.nta_event_audit import audit_events, audit_nodes
from mstc.nta_experiment import VAL_DTYPE, calibrated_score, record_view
from mstc.paired_data import PairedWindowSource
from mstc.rcd_sampler import RelationCandidateSampler
from scripts.smoke_mstc_rcd_cpu import batch, synthetic_data


def test_grouped_fit_loo_and_query_preserve_scalar_rounding_and_backoff():
    raw = np.zeros(29, dtype=VAL_DTYPE)
    raw['loss_type'] = [i % 9 / 13 for i in range(len(raw))]
    raw['src_type'][:6] = 1
    raw['dst_type'][:6] = 1
    raw['edge_type_index'][2:7] = 2
    raw['src_type'][-1] = 2
    config = dict(min_triplet_samples=4, min_type_pair_samples=5)
    reference = HierarchicalRelationCalibrator(**config).fit(record_view(r, 'loss_type') for r in raw)
    optimized = fit_normal_columns(raw, 'loss_type', **config)
    expected = [calibrated_score(reference, r, 'loss_type', validation_index=i) for i, r in enumerate(raw)]
    assert {r[2] for r in expected} == {'triplet', 'type_pair', 'global'}
    actual, ceiling = validation_columns(optimized, raw, 'loss_type')
    assert actual.tobytes() == np.array([r[0] for r in expected]).tobytes()
    assert query_batch(optimized, raw, 'loss_type', record_view) == [
        calibrated_score(reference, r, 'loss_type') for r in raw
    ]
    assert 0 <= ceiling <= len(raw)
    assert optimized._fit_events == ()


def test_native_catalogue_batch_transaction_exact(monkeypatch):
    data = synthetic_data()
    original, native = RelationCandidateSampler(0), RelationCandidateSampler(0)
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'native')
    try:
        extension = backend()
    except ImportError:
        pytest.skip('optional native extension was not built')
    assert extension.hash_backend() in ('scalar', 'avx2')
    for start in range(0, 72, 4):
        b = batch(data, start, start + 4)
        monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'python')
        expected, p = original.prepare_batch(b, 4)
        monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'native')
        actual, q = native.prepare_batch(b, 4)
        assert native.last_key == original.last_key
        native.abort_prepared()
        assert not extension.catalogue_txn_open(native._catalogue)
        actual, q = native.prepare_batch(b, 4)
        assert actual.reasons == expected.reasons
        for key in ('edge_index', 'mask', 'x_src', 'x_dst'):
            assert torch.equal(getattr(actual, key), getattr(expected, key))
        stable = lambda v: {k: x for k, x in v.items() if k != 'candidate_seconds'}
        assert stable(actual.diagnostics) == stable(expected.diagnostics)
        if start in (16, 44):
            native.abort_prepared()
            original.observe_batch(b)
            native.observe_batch(b)
        else:
            original.commit_prepared(p)
            native.commit_prepared(q)
        native.verify_native_catalogue()
        assert native.pools == original.pools and native.last_key == original.last_key


def test_node_universe_cache_reuses_normal_membership_and_preserves_ids():
    source = PairedWindowSource.__new__(PairedWindowSource)
    source.paths = {'train': [], 'val': []}
    source._node_universes = {}
    source.active = [{'split': 'train', 'path': 'a', 'selected_events': 2},
                     {'split': 'val', 'path': 'b', 'selected_events': 1}]
    calls = []
    values = {'a': [1, 500], 'b': [500], 'c': [4]}
    def raw(path):
        calls.append(path)
        ids = torch.tensor(values[path])
        return SimpleNamespace(src=ids, dst=ids + 1)
    source._raw = raw
    assert source.nodes().tolist() == [1, 2, 500, 501]
    source.paths['test'] = []
    source.active.append({'split': 'test', 'path': 'c', 'selected_events': 1})
    assert source.nodes().tolist() == [1, 2, 4, 5, 500, 501]
    assert calls == ['a', 'b', 'c']


def test_positional_readback_audits_canonical_content_and_threshold(tmp_path):
    path = tmp_path / 'event.csv.gz'
    header = ['event_index', 'srcnode', 'dstnode', 'score_raw', 'loss_type', 'score_calibrated', 'score_mode']
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[10, 1, 2, 0.9, 0.9, 1.0, 'S0'], [11, 2, 2, 1.1, 1.1, 2.5, 'S0']])
    expected = {1: 1., 2: 2.}
    result = audit_events(path, mode='S0', first_event=10, event_count=2, expected_scores=expected)
    assert result['decompressed_sha256'] == hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
    with pytest.raises(ValueError, match='order'):
        audit_events(path, mode='S0', first_event=11, event_count=2, expected_scores=expected)
    path = tmp_path / 'node.csv.gz'
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['node_id', 'score', 'y_hat', 'y_true', 'endpoint_contributions'])
        writer.writerows([[1, 1.0, 0, 1, 1], [2, 2.0, 1, 0, 3]])
    assert audit_nodes(path, expected, {1: 1, 2: 3}, {1}, 1.) == {'tp': 0, 'tn': 0, 'fp': 1, 'fn': 1}
