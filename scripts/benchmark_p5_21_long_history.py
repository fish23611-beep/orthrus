#!/usr/bin/env python3
"""真实长历史匹配对照：CPU 隔离验证与未来独占 GPU 入口，不启动正式训练。"""
import argparse
import cProfile
from collections import defaultdict
from copy import deepcopy
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import pstats
import resource
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode=True
SCRIPT_ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(SCRIPT_ROOT))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--dataset',choices=['THEIA_E3','THEIA_E5'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--snapshots',type=Path)
    p.add_argument('--prepare-snapshots',action='store_true')
    p.add_argument('--fast-catalogue-replay',action='store_true',help='只在单所有者replay用等价集合原地累积，避免重复复制完整角色池')
    p.add_argument('--verify-replay-against',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--physical-gpu-id',type=int,choices=[0,1])
    p.add_argument('--models',nargs='+',choices=['A','B'],default=['A','B'])
    p.add_argument('--stages',nargs='+',choices=['Early','Middle','Late'],default=['Early','Middle','Late'])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--batches',type=int,default=3)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--sampler-only',action='store_true')
    p.add_argument('--compare-reference',action='store_true',help='同进程交错冻结基线与优化候选实现')
    return p


def device_guard(args):
    if args.device=='cuda':
        if os.environ.get('GPU_EXECUTION_AUTHORIZATION')!='1':raise PermissionError('GPU_EXECUTION_AUTHORIZATION required')
        if args.physical_gpu_id is None or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.physical_gpu_id):raise ValueError('物理GPU必须只映射一次')
        busy=subprocess.check_output(['nvidia-smi','-i',str(args.physical_gpu_id),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        if busy:raise RuntimeError('GPU 被占用，拒绝与正式任务争用；计算 PID='+busy)
    elif os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU 隔离验证要求 CUDA_VISIBLE_DEVICES 为空')


def main():
    args=parser().parse_args();device_guard(args)
    from p521_resource_guard import acquire_validation_lock
    resource_lock=acquire_validation_lock(args.device,args.physical_gpu_id)
    device_guard(args)  # recheck after acquiring the cooperating launcher mutex
    if args.repeats<1 or not 1<=args.batches<=32 or not 0<=args.warmup<=8:raise ValueError('无效有界预算')
    args.output.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(args.repo/'src'),str(args.repo)]
    import torch
    from p521_support import (BASE_COMMIT,digest,rng_state,restore_rng,catalogue_state,restore_catalogue,
                              specs_for,batch_at,canonical_candidates,index_bytes,tree_errors,load_snapshot,pack_catalogue,unpack_catalogue)
    from mstc.paired_data import PairedWindowSource,MappedHistory
    from mstc.paired_experiment import build,config_for
    from mstc.experiment_utils import sanitized_config
    torch.set_num_threads(args.threads)
    device=torch.device('cuda:0' if args.device=='cuda' else 'cpu')
    if device.type=='cuda':
        torch.cuda.set_device(device);probe=torch.empty(1,device=device);del probe;torch.cuda.reset_peak_memory_stats(device)
    source=PairedWindowSource(args.dataset);cfg=config_for(args.dataset,args.output/'config','B',6,0)
    nodes=source.nodes();specs=specs_for(source,cfg)
    reference_sampler=None
    if args.compare_reference:
        import types
        module=types.ModuleType('mstc._p521_benchmark_reference');sys.modules[module.__name__]=module
        code=subprocess.check_output(['git','show',BASE_COMMIT+':src/mstc/rcd_sampler.py'],cwd=SCRIPT_ROOT.parent,text=True)
        import linecache
        linecache.cache['p520_frozen_rcd_sampler.py']=(len(code),None,code.splitlines(True),'p520_frozen_rcd_sampler.py')
        exec(compile(code,'p520_frozen_rcd_sampler.py','exec'),module.__dict__)
        reference_sampler=module.RelationCandidateSampler
    info=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},base_commit=BASE_COMMIT,repo=str(args.repo),dataset=args.dataset,device=str(device),pid=os.getpid(),
              source_identity=source.identity(),configuration=sanitized_config(cfg),node_count=nodes.numel(),
              train_batches=len(specs),threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
              torch_version=torch.__version__,results={},snapshots={},
              core_source_sha256={str(p.relative_to(args.repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.repo/'src/mstc/rcd_sampler.py',args.repo/'src/mstc/multiscale_encoder.py',args.repo/'src/model.py')})
    def write():
        (args.output/'report.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
    def synchronize():
        if device.type=='cuda':torch.cuda.synchronize()
    if args.prepare_snapshots:
        if device.type!='cpu':raise ValueError('只在CPU构建历史快照')
        boundaries=[i for i in range(1,len(specs)) if specs[i][0]['path']!=specs[i-1][0]['path']]
        points={'Early':32,'Middle':min(boundaries,key=lambda i:abs(i-len(specs)*.5))-1,
                'Late':min(boundaries,key=lambda i:abs(i-len(specs)*.9))-1}
        assert list(sorted(points.values()))==list(points.values())
        model=build(source,cfg,device,nodes);model.reset_state()
        if reference_sampler is not None:model.candidate_sampler=reference_sampler(cfg.rcd.seed,cfg.rcd.sampler_version,cfg.rcd.sampler_strategy)
        begin=perf_counter();events=0
        fast_observe=None
        if args.fast_catalogue_replay:
            import inspect,textwrap
            # Only this CPU snapshot builder, never sample/prepare transactions.
            # Under a single owner, S | {x} and S.add(x) have the same contents.
            # Counts, first_t, features and event ordering remain frozen code.
            text=textwrap.dedent(inspect.getsource(type(model.candidate_sampler)._observe_true))
            if 'self.pools[key] = pool | {node}' not in text:raise ValueError('快照快路径只适用于已冻结的P5-20 observer')
            text=text.replace('self.pools[key] = pool | {node}', 'self.pools.setdefault(key, set()).add(node)')
            namespace={};exec(compile(text,'p521_owned_pool_replay.py','exec'),namespace)
            fast_observe=namespace['_observe_true']
            info['replay_optimization']='冻结observe逻辑，仅单所有者集合union替换为add；每一个事件仍顺序登记'
        for i,batch in enumerate(source.batches('train',cfg)):
            for stage,count in points.items():
                if i!=count:continue
                history=model.encoder.history_state_dict();catalogue=catalogue_state(model.candidate_sampler)
                payload=dict(base_commit=BASE_COMMIT,dataset=args.dataset,stage=stage,next_batch_index=i,
                    history=history,catalogue=catalogue,source_identity=source.identity(),
                    prefix_events=events,prefix_batches=i,history_digest=digest(history),catalogue_digest=digest(catalogue),
                    live_loader_e_id=model.encoder.neighbor_loader._current_e_id if hasattr(model.encoder.neighbor_loader,'_current_e_id') else None)
                path=args.output/f'{stage}.pt';torch.save(payload,path)
                restored=torch.load(path,map_location='cpu',weights_only=False)
                anchor_exact=None
                if args.verify_replay_against and (args.verify_replay_against/f'{stage}.pt').exists():
                    anchor=torch.load(args.verify_replay_against/f'{stage}.pt',map_location='cpu',weights_only=False)
                    assert anchor['next_batch_index']==i
                    tree_errors(anchor['history'],restored['history']);tree_errors(anchor['catalogue'],restored['catalogue'])
                    anchor_exact=True;del anchor
                tree_errors(history,restored['history']);tree_errors(catalogue,restored['catalogue'])
                # Compare the live sequential replay snapshot and its serialized
                # round trip through future queries/updates on private clones.
                la=deepcopy(model.encoder.neighbor_loader);lb=deepcopy(la)
                lb.load_history_state_dict(restored['history'])
                sa=deepcopy(model.candidate_sampler);sb=deepcopy(sa);restore_catalogue(sb,restored['catalogue'])
                for spec in specs[i:i+2]:
                    b=batch_at(source,cfg,spec)
                    tree_errors(la(b.src,b.dst,b.t),lb(b.src,b.dst,b.t))
                    ca,pa=sa.prepare_batch(b,4);cb,pb=sb.prepare_batch(b,4)
                    tree_errors(canonical_candidates(ca),canonical_candidates(cb))
                    sa.commit_prepared(pa);sb.commit_prepared(pb)
                    for loader in (la,lb):loader.insert(b.src,b.dst,timestamp_ns=b.t,global_event_index=b.global_event_index)
                    tree_errors(la.history_state_dict(),lb.history_state_dict())
                del la,lb,sa,sb,history,catalogue,restored;gc.collect()
                info['snapshots'][stage]=dict(path=str(path),next_batch=i,prefix_events=events,prefix_batches=i,
                    seconds=perf_counter()-begin,catalogue_nodes=len(model.candidate_sampler.nodes),
                    role_pool_sizes={str(k):len(v) for k,v in model.candidate_sampler.pools.items()},
                    history_digest=payload['history_digest'],catalogue_digest=payload['catalogue_digest'],
                    serialized_and_suffix_replay_exact=True,frozen_replay_anchor_exact=anchor_exact,window_boundary_sequence=stage!='Early')
                write();print(json.dumps(dict(snapshot=stage,**info['snapshots'][stage]),ensure_ascii=False),flush=True)
                del payload
            if i>=points['Late']:break
            sampler=model.candidate_sampler
            oracle=deepcopy(sampler) if fast_observe is not None and i<64 else None
            if oracle is not None:oracle.observe_batch(batch)
            if fast_observe is not None:sampler._observe_true=fast_observe.__get__(sampler,type(sampler))
            try:sampler.observe_batch(batch)
            finally:
                if fast_observe is not None:del sampler._observe_true
            if oracle is not None:
                tree_errors(catalogue_state(oracle),catalogue_state(sampler));del oracle
            model.encoder.commit_history(batch.edge_index,batch.t,batch.global_event_index)
            events+=batch.num_events
            if i%1000==0:print(json.dumps(dict(replay_batch=i,events=events,seconds=perf_counter()-begin)),flush=True)
        assert set(info['snapshots'])==set(points);write();return
    if not args.snapshots:raise ValueError('--snapshots required')
    for name in args.models:
        cfg=config_for(args.dataset,args.output/name,name,6,0)
        for stage in args.stages:
            case=f'{name}_{stage}';results=[]
            # Trace/profiler runs are separate from the three throughput trials.
            total_rounds=1 if args.trace or args.profile else args.repeats
            sequence=[(rep,variant) for rep in range(total_rounds) for variant in (('baseline','optimized') if rep%2==0 else ('optimized','baseline'))] if args.compare_reference else [(rep,'implementation') for rep in range(total_rounds)]
            for rep,variant in sequence:
                case=f'{name}_{stage}_{variant}' if args.compare_reference else f'{name}_{stage}'
                snap=load_snapshot(args.snapshots/f'{stage}.pt')
                if snap['base_commit']!=BASE_COMMIT or snap['source_identity']!=source.identity():raise ValueError('快照来源身份不匹配')
                if stage not in info['snapshots']:
                    hd=digest(snap['history']);cd=digest(snap['catalogue'])
                    assert hd==snap['history_digest'] and cd==snap.get('compact_catalogue_sha256',snap['catalogue_digest'])
                    info['snapshots'][stage]=dict(history_digest=hd,catalogue_digest=cd,prefix_events=snap['prefix_events'],prefix_batches=snap['prefix_batches'],catalogue_nodes=len(snap['catalogue']['nodes']),integrity_exact=True)
                model=build(source,cfg,device,nodes)
                if name=='B' and variant=='baseline':model.candidate_sampler=reference_sampler(cfg.rcd.seed,cfg.rcd.sampler_version,cfg.rcd.sampler_strategy)
                model.encoder.load_history_state_dict(snap['history'])
                index_started=perf_counter()
                if name=='B':restore_catalogue(model.candidate_sampler,snap['catalogue'])
                index_restore_seconds=perf_counter()-index_started
                model.train();optimizer=torch.optim.Adam(model.parameters(),lr=1e-5,weight_decay=1e-5)
                initial_state=dict(parameters=deepcopy(model.state_dict()),optimizer=deepcopy(optimizer.state_dict()),rng=rng_state(device))
                initial=digest(initial_state)
                state_bytes=index_bytes(model.candidate_sampler) if name=='B' else 0
                start_index=snap['next_batch_index'];del snap;gc.collect()
                full=MappedHistory(source,cfg)
                # Canonical data-only cache warmup, outside timed sampling. Both
                # implementations read the same real rows without history writes.
                for spec in specs[start_index:start_index+args.warmup+args.batches]:batch_at(source,cfg,spec)
                source.raw_cache.clear()  # identical application-cache start; OS cache is not flushed
                components=defaultdict(float);discrete=[];traces=[];restores=[]
                graph_stats=[];encoding_context=[None];encoding_calls=[0]
                profile=cProfile.Profile() if args.profile else None
                gc_timing=dict(seconds=0.,collections=0,start=0.)
                def gc_event(phase,details):
                    if phase=='start':gc_timing['start']=perf_counter()
                    else:
                        gc_timing['seconds']+=perf_counter()-gc_timing['start'];gc_timing['collections']+=1
                if args.profile:gc.callbacks.append(gc_event)
                def wrap(obj,attr,label,capture=None,gpu_time=False):
                    original=getattr(obj,attr);restores.append((obj,attr,original))
                    calls=[0]
                    def call(*a,**kw):
                        if gpu_time:synchronize()
                        if label=='readonly_encoding':encoding_context[0]='positive' if encoding_calls[0]==0 else 'candidate'
                        started=perf_counter();out=original(*a,**kw)
                        if gpu_time:synchronize()
                        elapsed=perf_counter()-started;components[label]+=elapsed
                        if label=='readonly_encoding':
                            components['positive_encoding' if encoding_calls[0]==0 else 'candidate_encoding']+=elapsed
                            encoding_calls[0]+=1
                        if args.profile and label=='candidate_sampling':graph_stats.append(dict(kind='candidates',effective_negative_count=out[0].diagnostics['effective_negative_count'],coverage=out[0].diagnostics['negative_coverage']))
                        if args.profile and label=='gnn':graph_stats.append(dict(kind=encoding_context[0] or 'shared',nodes=a[0].shape[0],edges=a[1].shape[1]))
                        if args.profile and label=='subgraph_scan':graph_stats.append(dict(kind=encoding_context[0] or 'shared',scale=a[0],historical_records=len(out)))
                        if label=='readonly_encoding':encoding_context[0]=None
                        calls[0]+=1
                        if capture is not None:
                            value=capture(out)
                            if label=='gnn_graph':value=(a[0],a[1],kw.get('edge_feats'),value)
                            discrete.append((label,digest(value)))
                        return out
                    setattr(obj,attr,call)
                if args.profile:
                    wrap(model.encoder.neighbor_loader.history_store,'query','history_query')
                    wrap(model.encoder,'commit_history','history_update')
                    wrap(type(model.encoder.neighbor_loader),'__call__','neighbor_sampling')
                    wrap(model.encoder,'_scan_scale','subgraph_scan')
                    wrap(model.encoder,'_encode_scale','subgraph_and_projection')
                    wrap(model.encoder.shared_graph_encoder,'forward','gnn',gpu_time=True)
                    wrap(full,'get_event_values','feature_query')
                    wrap(source,'_raw','mmap_cache_lookup')
                    wrap(source,'rows','source_rows')
                    if name=='B':
                        wrap(model.candidate_sampler,'prepare_batch','candidate_sampling')
                        wrap(model.encoder,'encode_readonly','readonly_encoding',gpu_time=True)
                if args.trace:
                    wrap(type(model.encoder.neighbor_loader),'__call__','neighbors',capture=lambda x:x)
                    wrap(model.encoder,'_scan_scale','ordered_records',capture=lambda x:x)
                    wrap(model.encoder.shared_graph_encoder,'forward','gnn_graph',capture=lambda x:x)
                    if name=='B':wrap(model.candidate_sampler,'prepare_batch','candidates',capture=lambda x:canonical_candidates(x[0]))
                wall=[];counts=[];phase=[]
                usage_before=resource.getrusage(resource.RUSAGE_SELF)
                selected=specs[start_index:start_index+args.warmup]+specs[start_index:start_index+args.batches]
                for step,spec in enumerate(selected):
                    if step==args.warmup:
                        # Warmup is disposable. Restore *all* mathematical state
                        # so measured Middle/Late samples include the final old
                        # window batch AND the next window, without future graph.
                        if args.warmup:
                            model.load_state_dict(initial_state['parameters'])
                            optimizer.load_state_dict(initial_state['optimizer'])
                            reset=load_snapshot(args.snapshots/f'{stage}.pt')
                            model.encoder.load_history_state_dict(reset['history'])
                            if name=='B':restore_catalogue(model.candidate_sampler,reset['catalogue'])
                            restore_rng(initial_state['rng']);del reset;gc.collect()
                        assert digest(dict(parameters=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(device)))==initial
                        discrete.clear();traces.clear()
                        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
                        if args.profile:
                            gc_timing.update(seconds=0.,collections=0,start=0.);graph_stats.clear()
                    if args.profile and step==args.warmup:components.clear();profile.enable()
                    synchronize();started=perf_counter();batch=batch_at(source,cfg,spec);loaded=perf_counter()
                    event_hash=digest({k:v for k,v in batch.items()}) if args.trace else None
                    batch=batch.to(device);copied=perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    if args.sampler_only:
                        if name!='B':raise ValueError('sampler-only仅支持B')
                        candidate,pending=model.candidate_sampler.prepare_batch(batch,4)
                        model.candidate_sampler.commit_prepared(pending)
                        model.encoder.commit_history(batch.edge_index,batch.t,batch.global_event_index)
                        out={};forwarded=backwarded=perf_counter()
                    else:
                        if args.profile:encoding_calls[0]=0
                        out=model(batch,full)
                        if not torch.isfinite(out['loss']):raise ValueError('非有限loss')
                        if args.profile:synchronize()
                        forwarded=perf_counter();out['loss'].backward()
                        if args.profile:synchronize()
                        backwarded=perf_counter();optimizer.step()
                    synchronize();ended=perf_counter()
                    if step>=args.warmup:
                        wall.append(ended-started);counts.append(batch.num_events)
                        phase.append(dict(load=loaded-started,h2d=copied-loaded,forward=forwarded-copied,backward=backwarded-forwarded,optimizer=ended-backwarded))
                    if args.trace and step>=args.warmup:
                        traces.append(dict(event_hash=event_hash,discrete=list(discrete),history=digest(model.encoder.history_state_dict()),
                            catalogue=digest(catalogue_state(model.candidate_sampler)) if name=='B' else None,
                            loss={k:v.detach().cpu().clone() for k,v in out.items() if k in ('loss','loss_type','loss_rcd')},
                            gradients={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None},
                            parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},optimizer=deepcopy(optimizer.state_dict()),rng=rng_state(device)))
                        discrete.clear()
                usage_after=resource.getrusage(resource.RUSAGE_SELF)
                if profile:
                    profile.disable();gc.callbacks.remove(gc_event);profile.dump_stats(str(args.output/f'{case}.prof'))
                    with (args.output/f'{case}_profile.txt').open('w') as handle:pstats.Stats(profile,stream=handle).sort_stats('cumtime').print_stats(100)
                for obj,attr,original in reversed(restores):setattr(obj,attr,original)
                checkpoint_equal=None
                if args.trace:
                    from data_utils import save_training_checkpoint,load_training_checkpoint
                    checkpoint=args.output/case;checkpoint.mkdir()
                    before=dict(parameters=deepcopy(model.state_dict()),optimizer=deepcopy(optimizer.state_dict()),rng=rng_state(device))
                    save_training_checkpoint(model,optimizer,1,str(checkpoint),cfg=cfg)
                    load_training_checkpoint(model,str(checkpoint/'checkpoint.pt'),optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
                    tree_errors(before,dict(parameters=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(device)))
                    checkpoint_equal=True
                    # Compare an uninterrupted next update with a checkpoint-restored
                    # next update. History is replay-owned, never put into weights.
                    resume_history=model.encoder.history_state_dict()
                    resume_catalogue=pack_catalogue(catalogue_state(model.candidate_sampler)) if name=='B' else None
                    def continue_once():
                        model.train();optimizer.zero_grad(set_to_none=True)
                        follow=batch_at(source,cfg,specs[start_index+args.batches]).to(device)
                        result=model(follow,full);result['loss'].backward();optimizer.step();synchronize()
                        return dict(event_hash=digest(dict(follow.items())),loss={k:v.detach().cpu().clone() for k,v in result.items() if k in ('loss','loss_type','loss_rcd')},
                            gradients={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None},
                            parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},optimizer=deepcopy(optimizer.state_dict()),rng=rng_state(device),
                            history=digest(model.encoder.history_state_dict()),catalogue=digest(catalogue_state(model.candidate_sampler)) if name=='B' else None)
                    uninterrupted=continue_once()
                    load_training_checkpoint(model,str(checkpoint/'checkpoint.pt'),optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
                    model.encoder.load_history_state_dict(resume_history)
                    if name=='B':restore_catalogue(model.candidate_sampler,unpack_catalogue(resume_catalogue))
                    continuation=continue_once();tree_errors(uninterrupted,continuation,case+'/checkpoint_continuation')
                    del resume_history,resume_catalogue,uninterrupted
                    # VAL normal input with unchanged long historical snapshot;
                    # full official TRAIN replay protocol is covered by regressions.
                    model.eval();val_batch=next(source.batches('val',cfg));model.last_rcd_diagnostics={}
                    with torch.no_grad():val_out=model(val_batch.to(device),full,inference=True)
                    val_keys=('loss_type','loss_joint','loss_rcd','relation_valid','candidate_ids','candidate_count','candidate_reasons')
                    val={k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in val_out.items() if k in val_keys}
                    torch.save(dict(initial=initial,steps=traces,val=val,checkpoint_exact=checkpoint_equal,checkpoint_continuation=continuation),args.output/f'{case}_trace.pt')
                latency=torch.tensor(wall,dtype=torch.float64)
                result=dict(rep=rep,profile=args.profile,trace=args.trace,initial_identity=initial,actual_parameter_device=str(next(model.parameters()).device),actual_batch_device=str(batch.src.device),
                    warmup_mode='独立热身后恢复全部模型/Adam/RNG/历史/目录；测量从快照边界开始',
                    start_batch_index=start_index,events=sum(counts),batches=len(wall),seconds=sum(wall),events_s=sum(counts)/sum(wall),batches_s=len(wall)/sum(wall),batch_seconds=wall,
                    latency_seconds={f'p{p}':float(torch.quantile(latency,p/100)) for p in (50,90,95,99)},phase_seconds=phase,
                    graph_diagnostic=graph_stats if args.profile else None,
                    gc_diagnostic=gc_timing if args.profile else None,cpu_time_scope='轮次生命周期含热身/状态恢复；不能与纯采样墙钟相除',
                    major_faults=usage_after.ru_majflt-usage_before.ru_majflt,minor_faults=usage_after.ru_minflt-usage_before.ru_minflt,
                    diagnostic_components=dict(components),cpu_user_seconds=usage_after.ru_utime-usage_before.ru_utime,cpu_system_seconds=usage_after.ru_stime-usage_before.ru_stime,
                    cpu_peak_rss_kib=usage_after.ru_maxrss,cpu_rss_kib=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1]),
                    node_reference_table_bytes=sys.getsizeof(model.candidate_sampler.nodes) if name=='B' and variant!='baseline' else 0,
                    index_bytes=state_bytes,index_restore_seconds=index_restore_seconds,gpu_allocated=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
                    gpu_reserved=torch.cuda.max_memory_reserved() if device.type=='cuda' else None,physical_gpu_utilization=None if device.type=='cpu' else subprocess.check_output(['nvidia-smi','-i',str(args.physical_gpu_id),'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip(),
                    cpu_gpu_synchronization='不适用（CPU）' if device.type=='cpu' else '吞吐样本仅外层边界同步；模块同步仅剖析',checkpoint_restore_exact=checkpoint_equal)
                result['variant']=variant
                info['results'].setdefault(case,[]).append(result);write()
                print(json.dumps(dict(case=case,rep=rep,events_s=result['events_s'],seconds=result['seconds'],index_bytes=state_bytes),ensure_ascii=False),flush=True)
                del model,optimizer,full,out;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    info['gpu_validation_complete']=device.type=='cuda';write()


if __name__=='__main__':main()
