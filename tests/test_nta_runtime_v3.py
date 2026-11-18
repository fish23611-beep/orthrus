"""V3 history equivalence for duplicate times, keys, and self-loop directions."""
import pytest
import torch

from mstc.history_store import HistoryStore
from mstc.native_sampler import backend


@pytest.mark.parametrize('store_direction', (True, False))
def test_native_history_retains_stable_rows(monkeypatch, store_direction):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'native')
    try:
        native = backend()
    except ImportError:
        pytest.skip('optional native extension was not built')
    if not hasattr(native, 'history_insert'):
        pytest.skip('V3 Native build is required')
    source = torch.tensor([1, 1, 0, 2, -1, 2, 1, 3, 0, 1])
    target = torch.tensor([1, 2, 1, 1, 0, 1, 1, 1, 1, 0])
    ids = torch.tensor([5, 4, 3, 5, 7, 1, 5, 3, 5, 8])
    timestamp = torch.tensor([8, 8, 8, 8, 3, 9, 8, 8, 8, 2])
    directions = torch.tensor([0, 1, 0, 0, 0, 0, 1, 0, 0, 1], dtype=torch.int8)
    actual = HistoryStore(4, 5, store_direction=store_direction)
    expected = HistoryStore(4, 5, store_direction=store_direction)
    for rows, direction in ((slice(0, 4), None), (slice(4, 10), directions[4:])):
        args = (source[rows], target[rows], ids[rows], timestamp[rows], direction)
        monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'native')
        actual.insert(*args)
        monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND', 'python')
        expected.insert(*args)
        actual_state = actual.state_dict()
        for key, value in expected.state_dict().items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual_state[key], value), key
            else:
                assert actual_state[key] == value, key
