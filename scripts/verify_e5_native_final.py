#!/usr/bin/env python3
"""有界 E5 CUDA 连续训练/受控序列化验收；绝非真实完整 Epoch 迁移。"""
import argparse
from copy import deepcopy
import gc
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import subprocess

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['controlled','hot-snapshot'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from benchmark_p5_21_long_history import device_guard
    from p521_resource_guard import acquire_validation_lock
    args=SimpleNamespace(device='cuda',physical_gpu_id=1)
    device_guard(args); lease=acquire_validation_lock('cuda',1);device_guard(args)
    from probe_e3b_sampler_batches import no_labels
    sys.addaudithook(no_labels)
    import torch
    from p521_support import (BASE_COMMIT,digest,rng_state,restore_rng,catalogue_state,
                             canonical_candidates,tree_errors,pack_catalogue)
    from mstc.paired_data import PairedWindowSource,MappedHistory
    from mstc.paired_experiment import build,config_for
    from data_utils import save_training_checkpoint,load_training_checkpoint
    torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_device(device)
    a.output.mkdir(parents=True,exist_ok=False)
    source=PairedWindowSource('THEIA_E5')
    with patch('config._resolve_ground_truth_dir',return_value=str(a.output/'unused_labels')+'/'):
        cfg=config_for('THEIA_E5',a.output/'config','B',6,0)
    nodes=source.nodes();full=MappedHistory(source,cfg)
    if a.mode=='hot-snapshot':
        model=build(source,cfg,device,nodes);model.reset_state();events=0
        for batch in itertools.islice(source.batches('train',cfg),450):
            model.candidate_sampler.observe_batch(batch)
            model.encoder.commit_history(batch.edge_index,batch.t,batch.global_event_index)
            events+=batch.num_events
        history=model.encoder.history_state_dict();catalogue=catalogue_state(model.candidate_sampler)
        torch.save(dict(base_commit=BASE_COMMIT,dataset='THEIA_E5',stage='Hot451',next_batch_index=450,
                        history=history,catalogue_packed=pack_catalogue(catalogue),source_identity=source.identity(),
                        prefix_events=events,prefix_batches=450,history_digest=digest(history),
                        catalogue_digest=digest(catalogue)),a.output/'Early.pt')
        (a.output/'receipt.json').write_text(json.dumps(dict(status='PASS',prefix_batches=450,
             prefix_events=events,method='原始逐事件 observe_batch + commit_history，无跳过/近似'),ensure_ascii=False,indent=2)+'\n')
        return
    module=ModuleType('mstc._final_frozen');sys.modules[module.__name__]=module
    exec(compile(subprocess.check_output(['git','show','2195f9e:src/mstc/rcd_sampler.py'],cwd=ROOT,text=True),
                 'frozen_sampler.py','exec'),module.__dict__)
    all_traces={};results={};began=perf_counter()
    def make(variant):
        model=build(source,cfg,device,nodes)
        if variant=='frozen':model.candidate_sampler=module.RelationCandidateSampler(cfg.rcd.seed,cfg.rcd.sampler_version,cfg.rcd.sampler_strategy)
        opt=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,
                             weight_decay=cfg.detection.gnn_training.weight_decay)
        return model,opt
    def state(model,opt):
        return dict(parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    optimizer=deepcopy(opt.state_dict()),rng=rng_state(device))
    def steps(model,opt):
        model.reset_state();model.train();trace=[];discrete=[];restores=[];candidates=[]
        for obj,name,label in ((type(model.encoder.neighbor_loader),'__call__','neighbors'),
                               (model.encoder,'_scan_scale','records'),
                               (model.encoder.shared_graph_encoder,'forward','graph')):
            fn=getattr(obj,name);restores.append((obj,name,fn))
            def wrapped(*args,_fn=fn,_label=label,**kwargs):
                out=_fn(*args,**kwargs)
                discrete.append((_label,digest((args[0],args[1],kwargs.get('edge_feats'),out) if _label=='graph' else out)))
                return out
            setattr(obj,name,wrapped)
        fn=model.candidate_sampler.prepare_batch
        def prepared(*args,**kwargs):
            out=fn(*args,**kwargs);candidates.append(digest(canonical_candidates(out[0])));return out
        model.candidate_sampler.prepare_batch=prepared
        try:
            for batch in itertools.islice(source.batches('train',cfg),16):
                opt.zero_grad(set_to_none=True);out=model(batch.to(device),full)
                out['loss'].backward();gradients={k:None if v.grad is None else v.grad.detach().cpu().clone() for k,v in model.named_parameters()}
                opt.step()
                trace.append(dict(loss={k:out[k].detach().cpu().clone() for k in ('loss','loss_type','loss_rcd')},
                    gradients=gradients,candidates=list(candidates),discrete=list(discrete),
                    history=digest(model.encoder.history_state_dict()),catalogue=digest(catalogue_state(model.candidate_sampler)),
                    **state(model,opt)))
                candidates.clear();discrete.clear()
        finally:
            model.candidate_sampler.prepare_batch=fn
            for obj,name,fn in reversed(restores):setattr(obj,name,fn)
        return trace
    for variant in ('frozen','native'):
        model,opt=make(variant);prefix=steps(model,opt)
        boundary=a.output/variant;boundary.mkdir()
        saved=save_training_checkpoint(model,opt,1,str(boundary),cfg=cfg)
        boundary_state=state(model,opt)
        continuous=steps(model,opt)
        del model,opt;gc.collect();torch.cuda.empty_cache()
        model,opt=make(variant)
        receipt=load_training_checkpoint(model,str(boundary/'checkpoint.pt'),optimizer=opt,cfg=cfg,map_location='cpu',restore_rng=True)
        assert receipt['complete'] and receipt['epoch']==1
        tree_errors(boundary_state,state(model,opt))
        resumed=steps(model,opt)
        results[variant]=tree_errors(continuous,resumed)
        all_traces[variant]=dict(prefix=prefix,suffix=resumed)
        del model,opt,saved,boundary_state,continuous,resumed;gc.collect();torch.cuda.empty_cache()
    results['frozen_native']=tree_errors(all_traces['frozen'],all_traces['native'])
    torch.save(all_traces,a.output/'trace.pt')
    report=dict(status='PASS',results=results,prefix_batches=16,suffix_batches=16,
                seconds=perf_counter()-began,real_completed_epoch_checkpoint=False,
                scope='真实 TRAIN 前缀 16批构造受控边界，原始保存/加载路径；下一轮 reset 后16批与不中断路线零误差',
                source_identity=source.identity())
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
