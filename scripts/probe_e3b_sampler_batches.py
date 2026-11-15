#!/usr/bin/env python3
"""Run existing bounded A/B benchmark, adding complete prepare timings.

All arguments are forwarded to benchmark_p5_21_long_history.py; its CPU/CUDA
resource guards run before any device allocation. Never runs the formal trainer.
The isolated worktree needs no label submodule: only its unused config directory
lookup is replaced. Audit hooks reject attempts to read ground truth/TEST files.
"""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT))


def no_labels(event, args):
    if event not in ('open','os.listdir','os.scandir') or not args:
        return
    path = args[0]
    if isinstance(path, (str, bytes, os.PathLike)):
        parts = Path(os.fsdecode(path)).parts
        if 'Ground_Truth' in parts or 'unused_labels' in parts or 'test' in parts:
            raise PermissionError('label/TEST access prohibited in sampler probe')


def main():
    from benchmark_p5_21_long_history import parser, device_guard, main as benchmark
    args = parser().parse_args()
    device_guard(args)
    sys.path[:0] = [str(args.repo/'src'),str(args.repo)]
    sys.addaudithook(no_labels)
    import mstc.paired_experiment as experiment
    builds=[]
    original_build=experiment.build
    def build(*a,**kw):
        model=original_build(*a,**kw)
        times=[]
        builds.append(times)
        if hasattr(model,'candidate_sampler'):
            prepare=model.candidate_sampler.prepare_batch
            def timed(*a,**kw):
                start=perf_counter();out=prepare(*a,**kw)
                times.append(perf_counter()-start)
                return out
            model.candidate_sampler.prepare_batch=timed
        return model
    with patch('config._resolve_ground_truth_dir',return_value=str(args.output/'unused_labels')+'/'), \
         patch.object(experiment,'build',build):
        benchmark()
    report=json.loads((args.output/'report.json').read_text())
    results=[r for group in report['results'].values() for r in group]
    if len(results)!=len(builds):raise AssertionError('model/result count mismatch')
    for r,times in zip(results,builds):
        measured=times[args.warmup:]
        if measured:
            if len(measured)!=r['batches']:raise AssertionError('prepare count mismatch')
            r['complete_prepare_seconds']=sum(measured)
            r['complete_prepare_batch_seconds']=measured
    report['sampler_backend']=os.environ.get('MSTC_RCD_SAMPLER_BACKEND','python')
    report['label_test_access_guard']=True
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
