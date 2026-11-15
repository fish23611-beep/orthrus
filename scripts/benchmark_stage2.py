#!/usr/bin/env python3
"""Bounded interleaved frozen-stage1/stage2 benchmark and strict validation.

Replay gaps do not train. All measured windows execute consecutive Adam steps.
Timing excludes equality checks and snapshots, includes source rows, H2D,
forward, finite loss check, backward, Adam, and final scalar synchronization.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT)]
sys.dont_write_bytecode = True
BASE = '4247e2b'


def frozen(module):
    name = 'mstc._stage2_frozen_' + module
    result = types.ModuleType(name)
    result.__file__ = str(ROOT / 'src/mstc' / (module+'.py'))
    sys.modules[name] = result
    code = subprocess.check_output(['git','show',f'{BASE}:src/mstc/{module}.py'], cwd=ROOT, text=True)
    exec(compile(code, 'stage1/'+module+'.py', 'exec'), result.__dict__)
    return result


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str)+'\n')


@contextmanager
def variant(name):
    with patch.dict(os.environ, MSTC_EXACT_ROW_BACKEND='python' if name == 'baseline' else 'native'):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=['THEIA_E3','THEIA_E5'])
    p.add_argument('--points', required=True, help='comma separated zero based start:consecutive-count')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--physical-gpu-id', type=int, required=True)
    p.add_argument('--verify', action='store_true')
    p.add_argument('--checkpoint', action='store_true')
    p.add_argument('--initial-checkpoint', type=Path)
    p.add_argument('--ablate-rows', action='store_true', help='disable native rows in both variants')
    a = p.parse_args()
    from profile_e3_e5_pipeline import no_labels, device_guard
    a.allow_shared_gpu = True
    device_guard(a)
    a.output.mkdir(parents=True, exist_ok=False)
    sys.addaudithook(no_labels)
    import torch
    from mstc.paired_data import PairedWindowSource, MappedHistory
    from mstc.paired_experiment import build, config_for
    from p521_support import rng_state, restore_rng, tree_errors, digest, catalogue_state
    from verify_e3_e5_model_equivalence import compare
    torch.set_num_threads(1)
    device = torch.device('cuda:0' if a.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats()
    source = PairedWindowSource(a.dataset)
    baseline_source = frozen('paired_data').PairedWindowSource(a.dataset)
    with patch('config._resolve_ground_truth_dir', return_value=str(a.output/'unused_labels')+'/'):
        cfg = config_for(a.dataset, a.output/'config', 'B', 6, 0)
    nodes = source.nodes()
    with patch('factory.MultiScaleOrthrusEncoder', frozen('multiscale_encoder').MultiScaleOrthrusEncoder):
        baseline = build(baseline_source, cfg, device, nodes)
    candidate = build(source, cfg, device, nodes)
    models = {'baseline': baseline, 'candidate': candidate}
    fulls = {'baseline': frozen('paired_data').MappedHistory(baseline_source,cfg),
             'candidate': MappedHistory(source,cfg)}
    optimizers = {key:torch.optim.Adam(m.parameters(), lr=cfg.detection.gnn_training.lr,
                                     weight_decay=cfg.detection.gnn_training.weight_decay)
                  for key,m in models.items()}
    loaded = None
    if a.initial_checkpoint:
        from data_utils import load_training_checkpoint
        import hashlib
        for key,m in models.items():
            loaded = load_training_checkpoint(m, str(a.initial_checkpoint), optimizer=optimizers[key], cfg=cfg, map_location='cpu', restore_rng=True)
        loaded = dict(path=str(a.initial_checkpoint.resolve()), metadata=loaded,
                      sha256=hashlib.sha256(a.initial_checkpoint.read_bytes()).hexdigest())
    for m in models.values(): m.reset_state(); m.train()
    points = [tuple(map(int, item.split(':'))) for item in a.points.split(',')]
    if any(start < 0 or count < 1 for start,count in points): raise ValueError('invalid windows')
    schedule = {i:start for start,count in points for i in range(start,start+count)}
    final = max(start+count for start,count in points)
    rows = []; verification = []; problems = []; tensors = [0]
    runtime_calls = {'catalogue_select':0, 'select':0}
    from mstc.native_sampler import backend
    native = backend()
    for method in runtime_calls:
        original = getattr(native, method)
        def counted(*args, _fn=original, _name=method, **kwargs):
            runtime_calls[_name] += 1
            return _fn(*args, **kwargs)
        setattr(native, method, counted)
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize()
    def state(m, opt):
        return dict(parameters=m.state_dict(), gradients={n:v.grad for n,v in m.named_parameters()}, adam=opt.state_dict())
    def check(index, states, rngs):
        err=[]
        compare(states['baseline'], states['candidate'],f'batch{index}',err,tensors)
        compare(rngs['baseline'], rngs['candidate'], f'rng{index}',err,tensors)
        problems.extend(err)
        verification.append(dict(batch=index, status='PASS' if not err else 'FAIL', problems=err[:10]))
    iterators = {key: src.batches('train',cfg) for key,src in [('baseline',baseline_source),('candidate',source)]}
    started = time.perf_counter()
    for index in range(final):
        batches={}; loads={}
        for key,it in iterators.items():
            mark=time.perf_counter(); batches[key]=next(it); loads[key]=time.perf_counter()-mark
        if index not in schedule:
            # Both consume the same real prefix; neither optimizes omitted batches.
            for key,m in models.items():
                b=batches[key];m.candidate_sampler.observe_batch(b)
                m.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
            continue
        initial_rng=rng_state(device); states={}; rngs={}; results={}
        order=('baseline','candidate') if index%2 == 0 else ('candidate','baseline')
        for key in order:
            restore_rng(initial_rng)
            with variant('baseline' if a.ablate_rows else key):
                model=models[key];opt=optimizers[key];full=fulls[key]
                parts={}
                # CPU wall attribution, nested times must not be added together.
                saved=[]
                for obj,method,label in [(model.candidate_sampler,'prepare_batch','prepare'),
                                          (model.encoder,'encode_readonly','encoder'),
                                          (full,'get_event_values','history')]:
                    fn=getattr(obj,method); saved.append((obj,method,fn))
                    def measured(*args,_fn=fn,_label=label,**kwargs):
                        mark=time.perf_counter()
                        try:return _fn(*args,**kwargs)
                        finally:parts[_label]=parts.get(_label,0)+time.perf_counter()-mark
                    setattr(obj,method,measured)
                sync();cpu=time.process_time();mark=time.perf_counter()
                b=batches[key].to(device)
                opt.zero_grad(set_to_none=True)
                out=model(b,full)
                if not torch.isfinite(out['loss']):raise ValueError('nonfinite loss')
                out['loss'].backward();opt.step()
                value=float(out['loss'].detach());sync()
                wall=time.perf_counter()-mark;cpu=time.process_time()-cpu
                for obj,method,fn in saved:setattr(obj,method,fn)
            row=dict(variant=key,batch=index,window=schedule[index],events=int(b.num_events),
                     wall_seconds=wall+loads[key],compute_seconds=wall,load_seconds=loads[key],
                     process_cpu_seconds=cpu,loss=value,**parts)
            rows.append(row);print(json.dumps(row),flush=True)
            results[key]={name:out[name].detach().clone() for name in ('loss','loss_type','loss_rcd')}
            if a.verify:
                states[key]=deepcopy(state(model,opt)); states[key]['losses']=results[key]
                rngs[key]=rng_state(device)
        if a.verify:
            check(index,states,rngs)
        if a.verify and (index+1 == final or index+1 not in schedule):
            left=digest(dict(history=baseline.encoder.history_state_dict(), catalogue=catalogue_state(baseline.candidate_sampler)))
            right=digest(dict(history=candidate.encoder.history_state_dict(), catalogue=catalogue_state(candidate.candidate_sampler)))
            if left != right: problems.append(f'history/catalogue boundary {index}')
            candidate.candidate_sampler.verify_native_catalogue()
            verification.append(dict(boundary=index, history_catalogue_equal=left == right))
    # Production checkpoints contain parameters/Adam/RNG, not graph history/catalogue.
    # Restore at the supported epoch boundary, replay the exact prefix, then continue.
    if a.checkpoint:
        from data_utils import save_training_checkpoint,load_training_checkpoint
        dest=a.output/'checkpoint';dest.mkdir()
        save_training_checkpoint(baseline,optimizers['baseline'],1,str(dest),cfg=cfg)
        fresh=build(source,cfg,device,nodes)
        fresh_opt=torch.optim.Adam(fresh.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
        load_training_checkpoint(fresh,str(dest/'checkpoint.pt'),optimizer=fresh_opt,cfg=cfg,map_location='cpu',restore_rng=True)
        baseline.reset_state();fresh.reset_state()
        for index,b in enumerate(source.batches('train',cfg)):
            if index >= final:break
            for m in (baseline,fresh):
                m.candidate_sampler.observe_batch(b);m.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
        for offset in range(3):
            b=next(iterators['candidate']);initial_rng=rng_state(device);states={};rngs={}
            for key,m,opt in [('baseline',baseline,optimizers['baseline']),('candidate',fresh,fresh_opt)]:
                restore_rng(initial_rng)
                with variant(key):
                    m.train();opt.zero_grad(set_to_none=True);out=m(b.clone().to(device),fulls[key]);out['loss'].backward();opt.step()
                    states[key]=deepcopy(state(m,opt));states[key]['losses']={k:out[k].detach().clone() for k in ('loss','loss_type','loss_rcd')}
                    rngs[key]=rng_state(device)
            check(final+offset,states,rngs)
        err=[];compare(baseline.encoder.history_state_dict(),fresh.encoder.history_state_dict(),'checkpoint_history',err,tensors)
        if digest(catalogue_state(baseline.candidate_sampler)) != digest(catalogue_state(fresh.candidate_sampler)):err.append('checkpoint catalogue')
        problems.extend(err)
        verification.append(dict(checkpoint_continuation=3, status='PASS' if not err else 'FAIL'))
    report=dict(dataset=a.dataset,base_commit=BASE,points=points,device=str(device),rows=rows,
                verification=verification,problems=problems[:40],problem_count=len(problems),
                tensors_compared=tensors[0],status=('PASS' if not problems else 'FAIL') if a.verify else 'TIMING_ONLY',
                checkpoint=bool(a.checkpoint),loaded_checkpoint=loaded,runtime_native_calls=runtime_calls,
                wall_seconds=time.perf_counter()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
                environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','MSTC_RCD_SAMPLER_BACKEND','MSTC_RCD_CATALOGUE','MSTC_RCD_SAMPLER_THREADS']})
    write(a.output/'report.json',report)
    if problems: raise AssertionError(problems[:10])


if __name__ == '__main__':main()
