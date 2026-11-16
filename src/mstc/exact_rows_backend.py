"""Explicit opt-in ATen loop backend; never compiles during training."""
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def _extension():
    from . import _exact_rows
    return _exact_rows


def backend():
    name = os.environ.get('MSTC_EXACT_ROW_BACKEND', 'python')
    if name not in ('python', 'native'):
        raise ValueError('MSTC_EXACT_ROW_BACKEND must be python or native')
    if name == 'python':return None
    accumulation = os.environ.get('MSTC_EXACT_ACCUM_BACKEND', 'aten')
    if accumulation not in ('aten','cuda'):
        raise ValueError('MSTC_EXACT_ACCUM_BACKEND must be aten or cuda')
    projection = os.environ.get('MSTC_EXACT_PROJECT_BACKEND','aten')
    if projection not in ('aten','graph'):
        raise ValueError('MSTC_EXACT_PROJECT_BACKEND must be aten or graph')
    return _cuda_backend() if accumulation == 'cuda' or projection == 'graph' else _extension()


@lru_cache(maxsize=1)
def _cuda_backend():
    import torch
    from . import _exact_accum_cuda
    native = _extension()
    class CudaRows:
        @staticmethod
        def project_rows(features,weight,bias):
            if os.environ.get('MSTC_EXACT_PROJECT_BACKEND','aten') == 'graph':
                from .graph_rows import project_rows
                return project_rows(native,features,weight,bias)
            return native.project_rows(features,weight,bias)
        @staticmethod
        def accumulate_rows(gradients, features, weight_gradient, bias_gradient):
            if (os.environ.get('MSTC_EXACT_ACCUM_BACKEND','aten') == 'cuda'
                    and gradients.is_cuda and gradients.dtype in (torch.float32, torch.float64)):
                return _exact_accum_cuda.accumulate_rows(gradients, features, weight_gradient, bias_gradient)
            return native.accumulate_rows(gradients, features, weight_gradient, bias_gradient)
    return CudaRows()
