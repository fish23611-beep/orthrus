#!/usr/bin/env python3
"""One finite shuffle-native GPU equivalence/throughput job, never formal TEST."""
import subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=Path('/mnt/datadisk/yby/mstc/artifacts/test_performance_v2_20261117');PYTHON='/home/yby/mstc/envs/mstc-pids/bin/python'
while not (BASE/'long_compact_passive/exit_code').exists():time.sleep(5)
code=int((BASE/'long_compact_passive/exit_code').read_text())
if code:raise SystemExit(code)
raise SystemExit(subprocess.run([PYTHON,str(ROOT/'scripts/run_e5_v2_job.py'),'--job',str(BASE/'long_rotate'),'--passive','--compact','--rotate','--batches-per-window','400','--profile-batches']).returncode)
