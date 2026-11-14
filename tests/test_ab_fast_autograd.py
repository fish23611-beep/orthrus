"""Differential coverage for the supported single-process first-order trainer."""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mstc.exact_row_linear import FusedSheetProjection, sheet_projection, _plain_blas_scope, last_write_rows


def frozen(x, weight, bias, specs):
    current = torch.nn.functional.linear(x, weight, bias)
    nodes = []
    for features, kept, count in specs:
        node = x.new_zeros((count, weight.shape[0]))
        for row, index in enumerate(kept.tolist()):
            node[index] = torch.nn.functional.linear(features[row], weight, bias)
        nodes.append(node)
    return (current, *nodes)


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA not exposed to this test process')
    return request.param


@pytest.mark.parametrize('set_to_none', [False, True])
@pytest.mark.parametrize('calls', [1, 2])
@pytest.mark.parametrize('accumulate', [False, True])
def test_shared_scales_accumulation(device, set_to_none, calls, accumulate):
    torch.manual_seed(79)
    w = torch.nn.Parameter(torch.randn(5, 7, device=device))
    b = torch.nn.Parameter(torch.randn(5, device=device))
    nw = torch.nn.Parameter(w.detach().clone())
    nb = torch.nn.Parameter(b.detach().clone())
    opt = torch.optim.Adam([w, b], lr=1e-5)
    newopt = torch.optim.Adam([nw, nb], lr=1e-5)
    for batch in range(3):
        # Batch 1 deliberately accumulates into the previous batch's gradient.
        if batch != 1 or not accumulate:
            opt.zero_grad(set_to_none=set_to_none)
            newopt.zero_grad(set_to_none=set_to_none)
        old_loss = new_loss = 0
        for _ in range(calls):
            x = torch.randn(6, 7, device=device)
            specs = tuple((torch.randn(n, 7, device=device),
                           torch.arange(n, device=device), n + 2)
                          for n in (3, 0, 4))
            old = frozen(x, w, b, specs)
            new = sheet_projection(x, nw, nb, specs)
            for a, z in zip(old, new):
                assert torch.equal(a, z)
                g = torch.randn_like(a)
                old_loss = old_loss + (a * g).sum()
                new_loss = new_loss + (z * g).sum()
        old_loss.backward()
        new_loss.backward()
        assert torch.equal(w.grad, nw.grad), (batch, (w.grad - nw.grad).abs().max().item())
        assert torch.equal(b.grad, nb.grad), (batch, (b.grad - nb.grad).abs().max().item())
        assert torch.isfinite(nw.grad).all() and torch.isfinite(nb.grad).all()
        opt.step(); newopt.step()
        assert torch.equal(w, nw) and torch.equal(b, nb)
        for p, q in ((w, nw), (b, nb)):
            for key in opt.state[p]:
                assert torch.equal(opt.state[p][key], newopt.state[q][key])


def test_repeated_cuda_backward_rejected_before_mutation(device):
    if device != 'cuda':
        pytest.skip('Retained graph restriction only applies to fused CUDA path')
    w = torch.nn.Parameter(torch.ones(3, 4, device=device))
    loss = sheet_projection(torch.ones(2, 4, device=device), w, None, ())[0].sum()
    loss.backward(retain_graph=True)
    before = w.grad.clone()
    with pytest.raises(RuntimeError, match='one backward'):
        loss.backward()
    assert torch.equal(before, w.grad)


def test_eval_preserves_existing_gradients(device):
    w = torch.nn.Parameter(torch.ones(3, 4, device=device))
    w.grad = torch.full_like(w, 7)
    before = w.grad.clone()
    with torch.no_grad():
        value = sheet_projection(torch.ones(2, 4, device=device), w, None, ())[0]
    assert torch.equal(value, torch.full_like(value, 4))
    assert torch.equal(before, w.grad)


def test_trainable_historical_features_use_native_autograd(device):
    w = torch.nn.Parameter(torch.ones(3, 4, device=device))
    feature = torch.ones(1, 4, device=device, requires_grad=True)
    out = sheet_projection(torch.ones(2, 4, device=device), w, None,
                           ((feature, torch.tensor([0], device=device), 1),))
    grad, = torch.autograd.grad(out[1].sum(), (feature,))
    assert torch.equal(grad, torch.full_like(feature, 3))
    assert w.grad is None


def test_projection_failure_restores_global_state(monkeypatch):
    original = torch.nn.functional.linear
    before = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    def fail_historical(x, *args):
        if x.ndim == 1:
            raise RuntimeError('injected linear failure')
        return original(x, *args)
    monkeypatch.setattr(torch.nn.functional, 'linear', fail_historical)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        w = torch.nn.Parameter(torch.ones(3, 4))
        with pytest.raises(RuntimeError, match='injected linear'):
            FusedSheetProjection.apply(torch.ones(2, 4), w, None,
                ((torch.ones(1, 4), torch.tensor([0]), 1),))
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        assert w.grad is None
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn)


@pytest.mark.parametrize('deterministic,warn_only', [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('env', [None, ':4096:8'])
def test_scope_restores_after_nested_exception(monkeypatch, deterministic, warn_only, env):
    old = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    if env is None:
        monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    else:
        monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', env)
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        with pytest.raises(RuntimeError, match='injected'):
            with _plain_blas_scope():
                with _plain_blas_scope():
                    raise RuntimeError('injected')
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == env
        assert torch.are_deterministic_algorithms_enabled() == deterministic
        assert torch.is_deterministic_algorithms_warn_only_enabled() == warn_only
    finally:
        torch.use_deterministic_algorithms(old, warn_only=old_warn)


def test_last_write_rows_duplicate_and_empty():
    kept, rows = last_write_rows(torch.tensor([2, 1, 2, 0, 1]))
    assert kept.tolist() == [2, 0, 1] and rows.tolist() == [2, 3, 4]
    assert all(t.numel() == 0 for t in last_write_rows(torch.empty(0, dtype=torch.long)))
