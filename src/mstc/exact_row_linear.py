"""Exact per-row linear projection for historical edge features.

The frozen P5-21 encoder projects every historical edge with a Python loop of
one-dimensional ``F.linear`` calls::

    for row, (src_local, dst_local) in enumerate(records):
        node_src_hidden[src_local] = self.src_linear(historical_src[row])
        node_dst_hidden[dst_local] = self.dst_linear(historical_dst[row])

That path is numerically exact but pathological on GPU: when
``CUBLAS_WORKSPACE_CONFIG`` is set (required by
``torch.use_deterministic_algorithms(True)``), PyTorch re-parses the variable
with ``std::regex`` and calls ``cublasSetWorkspace`` on *every* cuBLAS call.
Measured on the RTX 4090 host this is ~37 us of CPU overhead per call, so a
single batch with thousands of historical edges spends most of its wall time
launching tiny GEMVs.

This module keeps the **same per-row cuBLAS operations** (identical inputs,
identical kernels, bitwise-identical results) while

* temporarily removing the workspace-configuration environment variable and
  the deterministic-algorithms guard around the private loop only.  Both are
  restored in ``finally`` blocks.  No other PyTorch op runs inside the scope;
* replacing the per-row in-place slice writes with one ``index_copy`` of the
  last write for every node (duplicate writes are overwritten by the frozen
  code, so only the last one can influence the result or receive gradient);
* accumulating ``weight``/``bias`` gradients in the exact reverse row order
  used by the autograd engine in the frozen graph.

Equivalence is verified against the frozen implementation with zero tolerance
(see ``docs/MSTC_RCD_AB_HIGH_PERFORMANCE_OPTIMIZATION_ZH.md``).
"""
from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

import torch
from torch import Tensor

from mstc.exact_rows_backend import backend as exact_rows_backend

_WORKSPACE_ENV = "CUBLAS_WORKSPACE_CONFIG"

# Validation-only ablation switch.  ``custom_last`` is the performance path;
# ``loop`` reproduces the frozen implementation literally, ``loop_plain`` only
# moves that loop inside the private BLAS scope, and ``custom_full`` keeps the
# custom autograd function over every row (no last-write compaction).
ROW_PROJECTION_MODES = ("loop", "loop_plain", "custom_full", "custom_last")
_MODE = os.environ.get("MSTC_ROW_PROJECTION_MODE", "custom_last")
if _MODE not in ROW_PROJECTION_MODES:
    raise ValueError(f"unknown MSTC_ROW_PROJECTION_MODE={_MODE!r}")


def projection_mode() -> str:
    return _MODE


@contextmanager
def _plain_blas_scope():
    """Run cuBLAS calls without the per-call deterministic workspace overhead.

    ``torch.use_deterministic_algorithms(True)`` requires
    ``CUBLAS_WORKSPACE_CONFIG`` for cuBLAS, but PyTorch resolves that variable
    with a fresh ``std::regex`` on every BLAS call.  For the thousands of tiny
    per-row GEMVs this dominates the batch.  Removing the variable and the
    guard only for this private scope leaves the cuBLAS math untouched; a
    bitwise comparison against the frozen path is performed by the test suite.
    """
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = False
    if previous_deterministic and hasattr(
            torch, "is_deterministic_algorithms_warn_only_enabled"):
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_env = os.environ.pop(_WORKSPACE_ENV, None)
    try:
        if previous_deterministic:
            torch.use_deterministic_algorithms(False)
        yield
    finally:
        if previous_deterministic:
            torch.use_deterministic_algorithms(True, warn_only=previous_warn_only)
        if previous_env is not None:
            os.environ[_WORKSPACE_ENV] = previous_env


class ExactRowLinear(torch.autograd.Function):
    """``y[i] = weight @ x[i] + bias`` with frozen per-row cuBLAS semantics."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: Tensor, weight: Tensor,
                bias: Tensor | None) -> Tensor:
        ctx.save_for_backward(x, weight, bias)
        output = torch.empty(
            (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
        )
        with _plain_blas_scope(), torch.no_grad():
            for row in range(x.shape[0]):
                output[row] = torch.nn.functional.linear(x[row], weight, bias)
        return output

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: Tensor):
        x, weight, bias = ctx.saved_tensors
        rows = x.shape[0]
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight)
        grad_bias = None if bias is None else torch.zeros_like(bias)
        # The frozen graph writes rows in ascending order, so autograd visits
        # the corresponding linear nodes in descending order and accumulates
        # the parameter gradients in that order.
        with _plain_blas_scope():
            if grad_x is not None:
                for row in range(rows):
                    grad_x[row] = torch.mv(weight.t(), grad_output[row])
            for row in range(rows - 1, -1, -1):
                grad_weight += torch.outer(grad_output[row], x[row])
                if grad_bias is not None:
                    grad_bias += grad_output[row]
        return grad_x, grad_weight, grad_bias


def last_write_rows(local_index: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(kept_index, last_row)`` for the last row of every local index.

    ``local_index`` may live on CPU or CUDA.  ``last_row`` is sorted in
    ascending row order so that a reverse iteration reproduces the frozen
    autograd accumulation order.
    """
    count = local_index.numel()
    if count == 0:
        empty = local_index.new_empty((0,))
        return empty, empty
    size = int(local_index.max()) + 1
    last = torch.full((size,), -1, dtype=torch.long, device=local_index.device)
    last.scatter_reduce_(
        0, local_index, torch.arange(count, device=local_index.device),
        reduce="amax",
    )
    kept = (last >= 0).nonzero(as_tuple=False).squeeze(1)
    rows = last[kept]
    order = rows.argsort()
    return kept[order], rows[order]


class FusedSheetProjection(torch.autograd.Function):
    """One autograd node for every use of a linear on the current forward.

    The frozen graph creates one ``AddmmBackward`` per historical row plus one
    for the current projection.  The autograd engine accumulates those
    parameter gradients **sequentially** into ``weight.grad``:

    * scales in reverse creation order (long, medium, short),
    * rows in descending row order inside each scale,
    * the current 2-D projection last.

    Returning one pre-summed tensor per scale changes the floating-point
    associativity of that accumulation.  This function therefore receives all
    row blocks and the current input together, computes the forward values
    exactly like the frozen loop, and reproduces the frozen accumulation order
    inside a single backward node.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, current_x: Tensor,
                weight: Tensor, bias: Tensor | None, specs: tuple) -> tuple:
        output_dim = weight.shape[0]
        current = torch.nn.functional.linear(current_x, weight, bias)
        nodes = []
        with _plain_blas_scope(), torch.no_grad():
            for features, kept, node_count in specs:
                if features.shape[0]:
                    projected = torch.empty(
                        (features.shape[0], output_dim),
                        dtype=features.dtype, device=features.device,
                    )
                    native = exact_rows_backend()
                    if native is not None:
                        projected = native.project_rows(features, weight, bias)
                    else:
                        for row in range(features.shape[0]):
                            projected[row] = torch.nn.functional.linear(
                                features[row], weight, bias
                            )
                else:
                    projected = torch.empty(
                        (0, output_dim), dtype=current.dtype,
                        device=current.device,
                    )
                node = torch.zeros(
                    (int(node_count), output_dim), dtype=current.dtype,
                    device=current.device,
                )
                nodes.append(node.index_copy(0, kept, projected))
        ctx.n_specs = len(specs)
        ctx.save_for_backward(
            current_x, weight, bias,
            *[spec[0] for spec in specs],
            *[spec[1] for spec in specs],
        )
        return (current, *nodes)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, *grads):
        # A retained graph would append rows to an already populated leaf,
        # unlike the engine's fresh per-backward input buffer. Fail before any
        # mutation rather than silently changing floating-point association.
        if getattr(ctx, 'backward_seen', False):
            raise RuntimeError('FusedSheetProjection supports one backward per graph; use the native projection path for retained graphs')
        if torch.is_grad_enabled():
            raise RuntimeError('FusedSheetProjection does not support higher-order gradients')
        ctx.backward_seen = True
        grad_current, *grad_nodes = grads
        saved = ctx.saved_tensors
        n = ctx.n_specs
        current_x, weight, bias = saved[:3]
        features = saved[3:3 + n]
        kept = saved[3 + n:3 + 2 * n]
        grad_current_x = None
        with _plain_blas_scope():
            if ctx.needs_input_grad[0] and grad_current is not None:
                grad_current_x = torch.mm(grad_current, weight)
            # The frozen autograd engine appends every row node and every
            # current projection to the leaf's gradient buffer **sequentially**.
            # B/C perform two encoder calls per batch (positive and candidates),
            # so a block sum assembled by this node would change the
            # floating-point associativity of that shared accumulation.
            # Accumulate directly into the leaf gradient in the engine's call
            # order instead (later-created call first), which reproduces the
            # frozen sequence bit for bit.
            if (weight.requires_grad and not torch.is_grad_enabled()
                    and ctx.needs_input_grad[1]):
                with torch.no_grad():
                    acc_weight = weight.grad
                    if acc_weight is None:
                        acc_weight = torch.zeros_like(weight)
                        weight.grad = acc_weight
                    acc_bias = None
                    if bias is not None and ctx.needs_input_grad[2]:
                        acc_bias = bias.grad
                        if acc_bias is None:
                            acc_bias = torch.zeros_like(bias)
                            bias.grad = acc_bias
                    for index in range(n - 1, -1, -1):
                        grad_node = grad_nodes[index]
                        if grad_node is None:
                            continue
                        grad_rows = grad_node.index_select(0, kept[index])
                        feature_rows = features[index]
                        native = exact_rows_backend()
                        if native is not None:
                            native.accumulate_rows(grad_rows, feature_rows, acc_weight, acc_bias)
                        else:
                            for row in range(grad_rows.shape[0] - 1, -1, -1):
                                acc_weight += torch.outer(grad_rows[row], feature_rows[row])
                                if acc_bias is not None:
                                    acc_bias += grad_rows[row]
                    if grad_current is not None:
                        acc_weight += torch.mm(grad_current.t(), current_x)
                        if acc_bias is not None:
                            acc_bias += grad_current.sum(0)
                return grad_current_x, None, None, None
            grad_weight = torch.zeros_like(weight)
            grad_bias = None if bias is None else torch.zeros_like(bias)
            for index in range(n - 1, -1, -1):
                grad_node = grad_nodes[index]
                if grad_node is None:
                    continue
                grad_rows = grad_node.index_select(0, kept[index])
                feature_rows = features[index]
                for row in range(grad_rows.shape[0] - 1, -1, -1):
                    grad_weight += torch.outer(grad_rows[row], feature_rows[row])
                    if grad_bias is not None:
                        grad_bias += grad_rows[row]
            if grad_current is not None:
                grad_weight += torch.mm(grad_current.t(), current_x)
                if grad_bias is not None:
                    grad_bias += grad_current.sum(0)
        return grad_current_x, grad_weight, grad_bias, None


def sheet_projection(current_x: Tensor, weight: Tensor, bias: Tensor | None,
                     specs: tuple) -> tuple:
    """Select the validated CUDA path, or native autograd for accumulation.

    The official trainer clears gradients to None before every forward. When
    gradients already exist (including zero_grad(set_to_none=False)), native
    autograd preserves its per-backward buffering semantics. CPU also uses
    native linear backward, whose rounding need not match CUDA's outer product.
    Historical features are fixed data in the official trainer; preserve their
    gradients through native autograd if a caller instead makes them trainable.

    The fused CUDA path is for single-process, first-order loss.backward() on
    one stream, without gradient hooks, autograd.grad, AMP, or DDP. It is not a
    general-purpose replacement for nn.Linear.
    """
    if (current_x.is_cuda and weight.requires_grad
            and (not torch.is_grad_enabled() or (weight.grad is None
                 and (bias is None or bias.grad is None)))
            and weight.is_leaf and (bias is None or bias.is_leaf)
            and not current_x.requires_grad
            and not any(features.requires_grad for features, _, _ in specs)):
        return FusedSheetProjection.apply(current_x, weight, bias, specs)
    current = torch.nn.functional.linear(current_x, weight, bias)
    nodes = []
    for features, kept, count in specs:
        node = current.new_zeros((int(count), weight.shape[0]))
        for row, index in enumerate(kept.tolist()):
            node[index] = torch.nn.functional.linear(features[row], weight, bias)
        nodes.append(node)
    return (current, *nodes)


def project_rows(
    source_features: Tensor,
    local_index: Tensor,
    linear: torch.nn.Module,
    destination: Tensor,
) -> Tensor:
    """Scatter the last-write row projection of ``source_features``.

    Numerically identical to the frozen loop
    ``destination[local_index[row]] = linear(source_features[row])``; returns a
    new tensor instead of mutating ``destination`` (except in the literal
    ``loop``/``loop_plain`` ablation modes, which mutate it like the frozen
    implementation).
    """
    if _MODE in ("loop", "loop_plain"):
        scope = _plain_blas_scope() if _MODE == "loop_plain" else nullcontext()
        with scope:
            for row, local in enumerate(local_index.tolist()):
                destination[local] = linear(source_features[row])
        return destination
    kept, rows = last_write_rows(local_index)
    if rows.numel() == 0:
        return destination
    rows_dev = rows.to(source_features.device)
    kept = kept.to(destination.device)
    if _MODE == "custom_full":
        projected = ExactRowLinear.apply(
            source_features, linear.weight, linear.bias
        )
        projected = projected.index_select(0, rows_dev)
    else:
        selected = source_features.index_select(0, rows_dev)
        projected = ExactRowLinear.apply(selected, linear.weight, linear.bias)
    return destination.index_copy(0, kept, projected)
