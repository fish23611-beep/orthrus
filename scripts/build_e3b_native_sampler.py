#!/usr/bin/env python3
"""Explicit single-compiler build; never imported or invoked by training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sanitize', action='store_true', help='UBSan validation build')
    parser.add_argument('--no-openmp', action='store_true',
                        help='compile the serial reduction only')
    parser.add_argument('--test-fixed-team',action='store_true',help='isolated experimental TEST runtime binary')
    parser.add_argument('--test-rotate-shuffle',action='store_true',help='isolated TEST fixed-team integer shuffle rotations')
    args = parser.parse_args()
    source = ROOT / 'src/mstc/native/rcd_native.cpp'
    target = ROOT / 'src/mstc' / ('_rcd_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    if args.test_fixed_team or args.test_rotate_shuffle:
        target=target.parent/('_test_rotate' if args.test_rotate_shuffle else '_test_fixed_team')/target.name
        target.parent.mkdir(exist_ok=True)
    compiler = shlex.split(os.environ.get('CXX', 'g++'))
    flags = ['-std=c++17', '-O3', '-shared', '-fPIC', '-pthread', '-Wall', '-Wextra',
             '-Wno-missing-field-initializers', '-I' + sysconfig.get_path('include')]
    if not args.no_openmp:
        candidate = flags + ['-fopenmp']
        probe = subprocess.run(compiler + candidate + [str(source), '-fsyntax-only'],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            flags = candidate
        else:
            print('OpenMP unavailable; building the serial reduction only:\n' + probe.stderr)
    if args.sanitize:
        flags += ['-fsanitize=undefined', '-fno-sanitize-recover=undefined']
    if args.test_fixed_team or args.test_rotate_shuffle:flags += ['-DMSTC_TEST_FIXED_TEAM=1']
    if args.test_rotate_shuffle:flags += ['-DMSTC_TEST_ROTATE_SHUFFLE=1']
    with tempfile.TemporaryDirectory(prefix='e3b-build-', dir=target.parent) as temp:
        output = Path(temp) / target.name
        command = compiler + flags + [str(source), '-o', str(output)]
        subprocess.run(command, check=True)
        output.replace(target)
    manifest = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    dependency_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.parent.glob('rcd_*.h')},
                    python=sys.version, compiler=subprocess.check_output(compiler + ['--version'], text=True),
                    command=command, sanitize=args.sanitize)
    (target.parent / '_rcd_native.build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    main()
