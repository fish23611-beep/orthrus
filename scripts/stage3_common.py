"""Frozen ee7231a loader and strict state comparison for stage3 evidence only."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
BASE='ee7231a'
FROZEN_ROOT=ROOT.parent/'orthrus-stage2-20261115'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]


def frozen(module):
    name='mstc._stage3_reference_'+module
    if name in sys.modules:return sys.modules[name]
    m=types.ModuleType(name);m.__file__=str(FROZEN_ROOT/'src/mstc'/(module+'.py'));sys.modules[name]=m
    code=subprocess.check_output(['git','show',BASE+':src/mstc/'+module+'.py'],cwd=ROOT,text=True)
    exec(compile(code,'stage2/'+module+'.py','exec'),m.__dict__);return m


def old_native():
    name='mstc._stage3_old._rcd_native'
    if name in sys.modules:return sys.modules[name]
    package=types.ModuleType('mstc._stage3_old');package.__path__=[];sys.modules[package.__name__]=package
    binary=next((FROZEN_ROOT/'src/mstc').glob('_rcd_native*.so'))
    spec=importlib.util.spec_from_file_location(name,binary);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules[name]=m
    return m


def reference_sampler():
    m=frozen('rcd_sampler');m.sampler_backend=old_native
    return m.RelationCandidateSampler


@contextmanager
def variant(key,cache=True,history=True):
    with patch.dict(os.environ,MSTC_EXACT_ROW_BACKEND='native',
                    MSTC_EXACT_ACCUM_BACKEND='aten' if key=='baseline' else os.environ.get('MSTC_STAGE3_ACCUM_BACKEND','cuda'),
                    MSTC_EXACT_PROJECT_BACKEND='aten' if key=='baseline' else os.environ.get('MSTC_STAGE3_PROJECT_BACKEND','graph'),
                    MSTC_RCD_HASH_BACKEND='scalar' if key=='baseline' else os.environ.get('MSTC_STAGE3_HASH_BACKEND','avx2'),
                    MSTC_RCD_DELTA_STATE='0' if key=='baseline' else '1',
                    MSTC_HISTORY_DENSE='0' if key=='baseline' or not history else '1',
                    MSTC_HISTORY_DENSE_PARSE='0' if key=='baseline' else '1'):
        yield


def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n')


def startup_receipt(output):
    import hashlib
    from datetime import datetime,timezone
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    paths=list((ROOT/'src/mstc').glob('*.py'))+list((ROOT/'src/mstc/native').glob('*'))+list((ROOT/'src/mstc').glob('*.so'))+list((ROOT/'src/mstc').glob('*.build.json'))+list((ROOT/'scripts').glob('stage3_*.py'))
    receipt=dict(time=datetime.now(timezone.utc).isoformat(),git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 tracked_status=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True),
                 source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()},
                 frozen_git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=FROZEN_ROOT,text=True).strip(),
                 frozen_status=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=FROZEN_ROOT,text=True),
                 environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','MSTC_RCD_SAMPLER_BACKEND','MSTC_RCD_CATALOGUE','MSTC_RCD_SAMPLER_THREADS')})
    if receipt['frozen_status'] or not receipt['frozen_git'].startswith(BASE):raise ValueError('frozen stage2 reference changed')
    write(Path(output)/'startup_identity.json',receipt)


def precision_receipt(output,model):
    import torch
    from mstc import _rcd_native
    write(Path(output)/'precision.json',dict(torch=torch.__version__,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_precision=torch.get_float32_matmul_precision(),autocast=torch.is_autocast_enabled(),
        deterministic=torch.are_deterministic_algorithms_enabled(),sampler_threads=_rcd_native.sampler_threads(),
        state_dtypes=sorted({str(v.dtype) for v in model.state_dict().values()})))
