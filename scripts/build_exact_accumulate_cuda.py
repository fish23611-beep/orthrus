#!/usr/bin/env python3
"""Explicit bounded CUDA build for exact sequential gradient accumulation."""
import hashlib,json,os
from pathlib import Path
import shutil,sys,sysconfig
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MAX_JOBS','1');os.environ.setdefault('TORCH_CUDA_ARCH_LIST','8.9')
from torch.utils.cpp_extension import CUDAExtension,BuildExtension
from setuptools import setup
import torch
build=ROOT/'reports/stage3/runtime/accumulate_build';build.mkdir(parents=True,exist_ok=True)
source=ROOT/'src/mstc/native/exact_accumulate_cuda.cu'
setup(name='mstc_exact_accumulate_cuda',ext_modules=[CUDAExtension('_exact_accum_cuda',[str(source)],
      extra_compile_args={'cxx':['-O2','-g0'],'nvcc':['-O3','--fmad=false','--ftz=false','--prec-div=true','--prec-sqrt=true']})],
      cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
      script_args=['build_ext','--build-lib',str(build),'--build-temp',str(build/'temp')])
target=ROOT/'src/mstc'/('_exact_accum_cuda'+sysconfig.get_config_var('EXT_SUFFIX'))
shutil.copyfile(next(build.glob('_exact_accum_cuda*.so')),target)
receipt=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
             torch=torch.__version__,python=sys.version,arch=os.environ['TORCH_CUDA_ARCH_LIST'],
             flags=['-O3','--fmad=false','--ftz=false','--prec-div=true','--prec-sqrt=true'])
(target.parent/'_exact_accum_cuda.build.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
