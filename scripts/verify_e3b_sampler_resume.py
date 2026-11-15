#!/usr/bin/env python3
"""Bounded E3-B real epoch-boundary continuity probe; never a formal trainer.

Run twice on an idle GPU, frozen/native trees and the SAME protected checkpoint.
Then --compare the two traces on CPU. No source/checkpoint migration is performed.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parent
sys.path.insert(0,str(SCRIPT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--expected-epoch',type=int)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--physical-gpu-id',type=int,choices=[0,1])
    p.add_argument('--batches',type=int,default=16)
    p.add_argument('--compare',type=Path,nargs=2,metavar=('OLD_TRACE','NEW_TRACE'))
    a=p.parse_args()
    if a.compare:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU comparison requires hidden GPUs')
        from p521_resource_guard import acquire_validation_lock
        lease=acquire_validation_lock()
        import torch
        from p521_support import tree_errors
        torch.set_num_threads(1)
        old,new=[torch.load(path,map_location='cpu',weights_only=False) for path in a.compare]
        errors=tree_errors(old,new)
        if not any(step['effective_negatives'] for step in old['steps']):
            raise AssertionError('no effective negatives in continuity probe')
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/'comparison.json').write_text(json.dumps(dict(status='PASS',**errors),indent=2)+'\n')
        print(json.dumps(dict(status='PASS',**errors)));return
    if any(v is None for v in (a.repo,a.checkpoint,a.expected_epoch,a.physical_gpu_id)):
        p.error('--repo, --checkpoint, --expected-epoch and --physical-gpu-id required')
    if not 1<=a.batches<=32:raise ValueError('bounded continuity budget exceeded')
    from benchmark_p5_21_long_history import device_guard
    from types import SimpleNamespace
    device_guard(SimpleNamespace(device='cuda',physical_gpu_id=a.physical_gpu_id))
    from p521_resource_guard import acquire_validation_lock
    lease=acquire_validation_lock('cuda',a.physical_gpu_id)
    # Check occupancy again while holding the formal launcher mutex.
    device_guard(SimpleNamespace(device='cuda',physical_gpu_id=a.physical_gpu_id))
    sys.path[:0]=[str(a.repo/'src'),str(a.repo)]
    from probe_e3b_sampler_batches import no_labels
    sys.addaudithook(no_labels)
    import torch
    from p521_support import (rng_state,digest,canonical_candidates,catalogue_state,tree_errors)
    from mstc.paired_data import PairedWindowSource,MappedHistory,sha256
    from mstc.paired_experiment import build,config_for
    from mstc.experiment_utils import sanitized_config
    from mstc.rcd_sampler import replacement_endpoint
    from data_utils import load_training_checkpoint
    torch.set_num_threads(1)
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    a.output.mkdir(parents=True,exist_ok=False)
    source=PairedWindowSource('THEIA_E3')
    with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
        cfg=config_for('THEIA_E3',a.output/'config','B',6,0)
    model=build(source,cfg,device,source.nodes())
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,
                               weight_decay=cfg.detection.gnn_training.weight_decay)
    checkpoint_sha=sha256(a.checkpoint)
    receipt=load_training_checkpoint(model,str(a.checkpoint),optimizer=optimizer,cfg=cfg,
                                    map_location='cpu',restore_rng=True)
    if not receipt['complete'] or receipt['epoch']!=a.expected_epoch:
        raise AssertionError('complete expected-epoch checkpoint required')
    def cpu_state():
        return dict(parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    optimizer=deepcopy(optimizer.state_dict()),rng=rng_state(device))
    initial=cpu_state()
    payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    tree_errors(payload['model_state_dict'],initial['parameters'])
    tree_errors(payload['optimizer_state_dict'],initial['optimizer'])
    for key,rng_key in (('python_random_state','python'),('numpy_random_state','numpy'),
                        ('torch_cpu_rng_state','torch'),('torch_cuda_rng_states','cuda')):
        tree_errors(payload[key],initial['rng'][rng_key])
    del payload
    model.reset_state();model.train()
    reset=dict(history=digest(model.encoder.history_state_dict()),
               catalogue=digest(catalogue_state(model.candidate_sampler)))
    discrete=[];candidate_audits=[]
    original=model.candidate_sampler.prepare_batch
    def prepare(*a,**kw):
        counts={node:entry['count'] for node,entry in model.candidate_sampler.nodes.items()}
        result=original(*a,**kw)
        candidate=result[0];batch=a[0]
        pairs=batch.edge_index.detach().cpu().t().tolist()
        relations=batch.edge_type.detach().cpu().argmax(-1).tolist()
        eids=batch.global_event_index.detach().cpu().tolist()
        ids=candidate.edge_index.tolist();masks=candidate.mask.tolist();rows=[]
        sampler=model.candidate_sampler
        for i,((src,dst),relation,eid) in enumerate(zip(pairs,relations,eids)):
            end=replacement_endpoint(relation);target=(src,dst)[end]
            bucket=sampler.activity_bucket(counts.get(target,0))
            selected=[]
            for pair,valid in zip(ids[i],masks[i]):
                if valid:
                    node=pair[end]
                    distance=abs(sampler.activity_bucket(counts[node])-bucket)
                    rank=hashlib.blake2b(f'{sampler.version}|{sampler.seed}|{eid}|{node}'.encode(),digest_size=16).digest()
                    selected.append((node,distance,rank))
            rows.append((eid,relation,masks[i],candidate.reasons[i],selected))
            counts[src]=counts.get(src,0)+1;counts[dst]=counts.get(dst,0)+1
        candidate_audits.append(rows)
        discrete.append(('candidates',digest(canonical_candidates(candidate))))
        return result
    model.candidate_sampler.prepare_batch=prepare
    for obj,name,label in ((type(model.encoder.neighbor_loader),'__call__','neighbors'),
                           (model.encoder,'_scan_scale','records'),
                           (model.encoder.shared_graph_encoder,'forward','graph')):
        fn=getattr(obj,name)
        def wrapped(*args,_fn=fn,_label=label,**kwargs):
            out=_fn(*args,**kwargs)
            value=(args[0],args[1],kwargs.get('edge_feats'),out) if _label=='graph' else out
            discrete.append((_label,digest(value)))
            return out
        setattr(obj,name,wrapped)
    full=MappedHistory(source,cfg);steps=[]
    import itertools
    for batch in itertools.islice(source.batches('train',cfg),a.batches):
        event=digest({k:v for k,v in batch.items()})
        optimizer.zero_grad(set_to_none=True)
        out=model(batch.to(device),full)
        if not torch.isfinite(out['loss']):raise AssertionError('nonfinite loss')
        out['loss'].backward()
        gradients={name:None if param.grad is None else param.grad.detach().cpu().clone()
                   for name,param in model.named_parameters()}
        optimizer.step()
        steps.append(dict(event=event,discrete=list(discrete),
            loss={k:out[k].detach().cpu().clone() for k in ('loss','loss_type','loss_rcd')},
            gradients=gradients,candidate_audit=list(candidate_audits),**cpu_state(),history=digest(model.encoder.history_state_dict()),
            catalogue=digest(catalogue_state(model.candidate_sampler)),
            effective_negatives=model.last_rcd_diagnostics['effective_negative_count']))
        discrete.clear();candidate_audits.clear()
    if checkpoint_sha!=sha256(a.checkpoint):raise AssertionError('source checkpoint changed')
    torch.save(dict(checkpoint_sha256=checkpoint_sha,epoch=a.expected_epoch,initial=initial,
                    reset=reset,steps=steps),a.output/'trace.pt')
    native_files=list((a.repo/'src/mstc').glob('_rcd_native*.so'))
    native_files += [p for p in (a.repo/'src/mstc/native/rcd_native.cpp',
                                 a.repo/'src/mstc/_rcd_native.build.json') if p.exists()]
    receipt=dict(native_artifacts_sha256={str(p.relative_to(a.repo)):sha256(p) for p in native_files},
        status='PROBE_COMPLETE_REQUIRES_COMPARISON',checkpoint_sha256=checkpoint_sha,
        epoch=a.expected_epoch,batches=len(steps),backend=os.environ.get('MSTC_RCD_SAMPLER_BACKEND','python'),
        repo=str(a.repo),code_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.repo,text=True).strip(),
        source_identity=source.identity(),configuration=sanitized_config(cfg),
        code_sha256={str(path.relative_to(a.repo)):sha256(path)
                     for path in [a.repo/'src/mstc/rcd_sampler.py',a.repo/'src/mstc/multiscale_encoder.py']})
    (a.output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
