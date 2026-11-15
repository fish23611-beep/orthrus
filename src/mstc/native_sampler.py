"""Optional native CPU backend. No compilation or CUDA initialization at import."""
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def _extension():
    try:
        from . import _rcd_native
    except ImportError as error:
        raise RuntimeError('native sampler unavailable; run scripts/build_e3b_native_sampler.py '
                           'with the training Python, or select python backend') from error
    return _rcd_native


def backend():
    # Deliberately opt-in until exact GPU/checkpoint continuity qualification.
    name = os.environ.get('MSTC_RCD_SAMPLER_BACKEND', 'python')
    if name not in ('python', 'native'):
        raise ValueError('MSTC_RCD_SAMPLER_BACKEND must be python or native')
    return _extension() if name == 'native' else None


def catalogue_backend():
    """Whether the stateful native catalogue mirror feeds candidate ranking.

    Opt-in and independent from ``MSTC_RCD_SAMPLER_BACKEND``: the legacy
    ``select`` path must keep producing the byte-identical enumeration stream
    used by the frozen release evidence, while the mirror path may enumerate
    the same candidate multiset in a different (unobservable) order.
    """
    return os.environ.get('MSTC_RCD_CATALOGUE', '0').strip().lower() in ('1', 'true', 'yes', 'on')
