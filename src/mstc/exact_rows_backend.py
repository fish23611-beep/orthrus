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
    return _extension() if name == 'native' else None
