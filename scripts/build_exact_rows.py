#!/usr/bin/env python3
"""Explicit bounded CPU compiler build for exact ATen row loops; no CUDA compiler."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ.setdefault('MAX_JOBS', '1')
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from setuptools import setup
    import torch
    build = ROOT / 'reports/stage2/runtime/row_build'
    build.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'src/mstc/native/exact_rows.cpp'
    setup(name='mstc_exact_rows',
          ext_modules=[CppExtension('_exact_rows', [str(source)], extra_compile_args=['-O2', '-g0'])],
          cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
          script_args=['build_ext', '--build-lib', str(build), '--build-temp', str(build / 'temp')])
    target = ROOT / 'src/mstc' / ('_exact_rows' + sysconfig.get_config_var('EXT_SUFFIX'))
    shutil.copyfile(next(build.glob('_exact_rows*.so')), target)
    receipt = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   torch=torch.__version__, python=sys.version, compiler=os.environ.get('CXX', 'c++'),
                   build_backend='setuptools BuildExtension(use_ninja=False), -O2 -g0')
    (target.parent / '_exact_rows.build.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
