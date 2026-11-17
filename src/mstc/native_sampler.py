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
    fixed=os.environ.get('MSTC_RCD_TEST_FIXED_TEAM','0')
    if fixed not in ('0','1'):raise ValueError('MSTC_RCD_TEST_FIXED_TEAM must be 0 or 1')
    rotate=os.environ.get('MSTC_RCD_TEST_ROTATE_SHUFFLE','0')
    if rotate not in ('0','1'):raise ValueError('MSTC_RCD_TEST_ROTATE_SHUFFLE must be 0 or 1')
    return (_rotate_extension() if rotate=='1' else _fixed_team_extension() if fixed=='1' else _extension()) if name == 'native' else None


@lru_cache(maxsize=1)
def _fixed_team_extension():
    import importlib.util
    from pathlib import Path
    import sys
    import sysconfig
    path=Path(__file__).parent/'_test_fixed_team'/('_rcd_native'+sysconfig.get_config_var('EXT_SUFFIX'))
    if not path.is_file():raise RuntimeError('build isolated TEST fixed-team binary explicitly first')
    name='mstc._test_fixed_team._rcd_native'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules[name]=module
    return module


def catalogue_backend():
    """Whether the stateful native catalogue mirror feeds candidate ranking.

    Opt-in and independent from ``MSTC_RCD_SAMPLER_BACKEND``: the legacy
    ``select`` path must keep producing the byte-identical enumeration stream
    used by the frozen release evidence, while the mirror path may enumerate
    the same candidate multiset in a different (unobservable) order.
    """
    return os.environ.get('MSTC_RCD_CATALOGUE', '0').strip().lower() in ('1', 'true', 'yes', 'on')


@lru_cache(maxsize=1)
def _rotate_extension():
    """Separate TEST binary; never replace a frozen training/fixed-team library."""
    import importlib.util
    from pathlib import Path
    import sys
    import sysconfig
    path=Path(__file__).parent/'_test_rotate'/('_rcd_native'+sysconfig.get_config_var('EXT_SUFFIX'))
    name='mstc._test_rotate._rcd_native'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules[name]=module
    return module
