"""Regress repeated history assignments and native runtime selection."""

import hashlib

import pytest
import torch

from mstc.multiscale_encoder import MultiScaleOrthrusEncoder
from mstc.native_sampler import backend


def test_history_projection_keeps_live_writes_in_accumulation_order():
    historical = torch.tensor([2, 1, 2, 3, 4, 3])
    current = torch.tensor([1, 2, 1])
    keep = list(MultiScaleOrthrusEncoder._live_history_writes(historical, current))
    assert keep == [(4, 4), (5, 3)]
    torch.manual_seed(71)
    old = torch.nn.Linear(8, 6)
    new = torch.nn.Linear(8, 6)
    new.load_state_dict(old.state_dict())
    features = torch.randn(6, 8)
    latest = torch.randn(3, 8)
    outputs = []
    for layer, rows in ((old, enumerate(historical.tolist())), (new, keep)):
        current_features = layer(latest)
        result = torch.zeros(5, 6)
        for row, node in rows:
            result[node] = layer(features[row])
        for row, node in enumerate(current):
            result[node] = current_features[row]
        result.square().sum().backward()
        outputs.append(result)
    assert torch.equal(*outputs)
    for left, right in zip(old.parameters(), new.parameters()):
        assert left.grad.numpy().tobytes() == right.grad.numpy().tobytes()


def test_native_automatic_hash_matches_scalar_across_distance_layers(monkeypatch):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'native')
    try:
        native = backend()
    except ImportError:
        pytest.skip('optional native extension was not built')
    catalogue = native.catalogue_new()
    pool = 5
    for bucket, values in ((2, (4, 5, 6)), (4, (8, 9, 10)), (6, (-2**63, 11, 12, 13, 14, 2**63-1))):
        for node in values:
            native.catalogue_add(catalogue, pool, bucket, node, 10 if node == 6 else 1)
    prefix = b'rcd_v1|0|42|'
    args = (catalogue, prefix, pool, 3, 8, 10, 4, 8, (5,), 1)
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND', 'scalar')
    expected = native.catalogue_select(*args)
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND', 'auto')
    actual = native.catalogue_select(*args)
    assert actual == expected
    assert len(actual) == 8
    assert [distance for _, _, distance in actual] == [1] * 2 + [3] * 6
    for digest, node, _ in actual:
        assert digest == hashlib.blake2b(prefix + str(node).encode(), digest_size=16).digest()
