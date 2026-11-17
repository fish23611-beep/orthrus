#!/usr/bin/env python3
"""nohup worker supervisor, preserving real exit status for bounded experiments."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/yby/mstc/envs/mstc-pids/bin/python'
p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--script',default='benchmark_e5_long_v2.py');p.add_argument('--passive',action='store_true');a,extra=p.parse_known_args()
a.job.mkdir(parents=True,exist_ok=False)
env=dict(os.environ)
for k in list(env):
    if k.startswith('MSTC_'):del env[k]
env.update(json.loads(Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5/launcher/startup_environment.json').read_text()))
env.update(CUDA_VISIBLE_DEVICES='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MSTC_HISTORY_DENSE_MAX_BYTES=str(48*1024**3),MSTC_RCD_SAMPLER_THREADS='16',MSTC_RCD_TEST_FIXED_TEAM='1')
env.pop('MSTC_CANDIDATE_CACHE_DIR',None)
if a.passive:env.update(OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='0')
cmd=[PYTHON,str(ROOT/'scripts'/a.script),'--output',str(a.job/'result')]+extra
(a.job/'command.json').write_text(json.dumps(cmd));(a.job/'environment.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith(('MSTC_','CUDA_','OMP_','GOMP_','MKL_','OPENBLAS_','CUBLAS_'))},indent=2));(a.job/'supervisor_pid').write_text(str(os.getpid()))
start=time.perf_counter()
with (a.job/'worker.log').open('x') as log:
    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);(a.job/'worker_pid').write_text(str(child.pid));code=child.wait()
(a.job/'exit_code').write_text(str(code)+'\n');(a.job/'status.json').write_text(json.dumps(dict(exit_code=code,seconds=time.perf_counter()-start)))
raise SystemExit(code)
