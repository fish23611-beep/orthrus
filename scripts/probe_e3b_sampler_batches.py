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
        def attach():
            if not hasattr(model,'candidate_sampler'):
                return
            prepare=model.candidate_sampler.prepare_batch
            def timed(*a,**kw):
                start=perf_counter();out=prepare(*a,**kw)
                times.append(perf_counter()-start)
                return out
            model.candidate_sampler.prepare_batch=timed
        # The benchmark may install a frozen reference after build().
        model._attach_sampler_prepare_timer=attach
        return model
    with patch('config._resolve_ground_truth_dir',return_value=str(args.output/'unused_labels')+'/'), \
         patch.object(experiment,'build',build):
        benchmark()
    report=json.loads((args.output/'report.json').read_text())
    # The report groups variants, while model construction interleaves them.
    # Reconstruct the benchmark's execution order before attaching timings.
    results=[]
    rounds=1 if args.trace or args.profile else args.repeats
    for name in args.models:
        for stage in args.stages:
            for rep in range(rounds):
                variants=(('baseline','optimized') if rep%2==0 else ('optimized','baseline')) if args.compare_reference else ('implementation',)
                for variant in variants:
                    key=f'{name}_{stage}_{variant}' if args.compare_reference else f'{name}_{stage}'
                    results.append(next(r for r in report['results'][key] if r['rep']==rep))
    if len(results)!=len(builds):raise AssertionError('model/result count mismatch')
    for r,times in zip(results,builds):
        # Trace mode also runs an untimed normal-VAL probe after TRAIN.
        measured=times[args.warmup:args.warmup+args.batches]
        if measured:
            if len(measured)!=r['batches']:raise AssertionError('prepare count mismatch')
            r['complete_prepare_seconds']=sum(measured)
            r['complete_prepare_batch_seconds']=measured
    report['sampler_backend']=os.environ.get('MSTC_RCD_SAMPLER_BACKEND','python')
    report['label_test_access_guard']=True
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
