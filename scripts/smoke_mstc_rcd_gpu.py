#!/usr/bin/env python3
"""P5-18 专用有界真实数据 smoke；CUDA 执行须已有用户授权，不调用正式流水线或 TEST。"""
from __future__ import annotations
import argparse
import json
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch

from mstc.rcd_realdata import (DATASETS, NormalWindowSource, SelectedHistoryData, configuration, event_batch)
from mstc.rcd_diagnostics import scoring_diagnostics


def write_json(path,value):
    path=Path(path)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def grad_norm(module):
    norms=[p.grad.detach().double().square().sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(norms).sum().sqrt()) if norms else 0.


def warm_history(model,data,end,batch_size):
    """stateless GNN 无需重复计算表示；只按同一微批边界提交真实图与目录。"""
    catalogue_seconds=history_seconds=0.
    for left in range(0,end,batch_size):
        b=event_batch(data,left,min(left+batch_size,end))
        started=perf_counter();model.candidate_sampler.observe_batch(b)
        catalogue_seconds+=perf_counter()-started
        started=perf_counter();model.encoder.commit_history(b.edge_index,b.t,b.global_event_index)
        history_seconds+=perf_counter()-started
    return dict(events=end,catalogue_seconds=catalogue_seconds,history_insert_seconds=history_seconds)


def scores(model,data,full,batch_size,device):
    model.eval(); records=[]
    for left in range(0,data.num_events,batch_size):
        b=event_batch(data,left,min(left+batch_size,data.num_events)).to(device)
        out=model(b,full,inference=True)
        if not torch.isfinite(out['score_raw']).all():
            raise ValueError('Type Score 非有限')
        valid=out['relation_valid']
        if not torch.isfinite(out['score_relation'][valid]).all():
            raise ValueError('有效 Relation Score 非有限')
        if not torch.isnan(out['score_relation'][~valid]).all():
            raise ValueError('缺失关系未显式标记')
        for i in range(b.num_events):
            records.append(dict(event_index=int(b.global_event_index[i]), time=int(b.t[i]), srcnode=int(b.src[i]),
                dstnode=int(b.dst[i]),src_type=int(b.src_type[i]),dst_type=int(b.dst_type[i]),edge_type_index=int(b.edge_type_index[i]),
                score_raw=float(out['score_raw'][i]),loss_type=float(out['loss_type'][i]),
                score_relation=float(out['score_relation'][i]) if bool(valid[i]) else None,
                relation_valid=bool(valid[i]),candidate_count=int(out['candidate_count'][i]),
                loss_rcd=float(out['loss_rcd'][i]),loss_joint=float(out['loss_joint'][i])))
    return records


def scoring_check(model,train,val,full,args,cfg,device):
    from mstc.rcd_scoring import DualViewCalibrator,run_dual_calibration
    from mstc.node_evaluation import get_mstc_node_predictions
    from mstc.calibration_runner import _save_calibrated_csv
    model.reset_state()
    replay_timing=warm_history(model,train,train.num_events,args.batch_size)
    mid=max(1,val.num_events//2)
    if mid>=val.num_events:
        raise ValueError('正常 VAL 至少需要两个事件分成独立参考/查询段')
    started=perf_counter()
    reference=scores(model,val[:mid],full,args.batch_size,device)
    query=scores(model,val[mid:],full,args.batch_size,device)
    scoring_seconds=perf_counter()-started
    opts=dict(min_triplet_samples=cfg.calibration.min_triplet_samples,
              min_type_pair_samples=cfg.calibration.min_type_pair_samples,epsilon=cfg.calibration.epsilon,
              method=cfg.calibration.method)
    started=perf_counter()
    calibration=DualViewCalibrator(**opts).fit(reference)
    v=calibration.transform(reference,validation=True); q=calibration.transform(query)
    run_dual_calibration(reference,query,args.output/'scores',**opts)
    _save_calibrated_csv(reference,args.output/'normal_val_reference_raw.csv')
    _save_calibrated_csv(query,args.output/'normal_val_query_raw.csv')
    nodes={m:get_mstc_node_predictions(v[m],q[m]) for m in v}
    expected={r[k] for r in query for k in ('srcnode','dstnode')}
    for mode,result in nodes.items():
        if set(result['test_node_scores']) != expected:
            raise ValueError('缺关系节点被删除')
        write_json(args.output/'scores'/mode/'node_summary.json',dict(threshold=result['threshold'],
                    node_scores=result['test_node_scores'],reference_node_count=len(result['validation_node_scores'])))
    for t,f in zip(q['type'],q['fusion']):
        if f['fusion_fallback'] and t['score_calibrated']!=f['score_calibrated']:
            raise ValueError('Fusion fallback 改变 Type 分数')
    from mstc.rcd_diagnostics import relation_abstention
    abstention=relation_abstention(v['relation'],q['relation'])
    write_json(args.output/'scores'/'relation_abstention_diagnostic.json',abstention)
    summary=scoring_diagnostics(reference,query,q,nodes)
    summary['alternative_abstention_node_coverage']=abstention['query_node_coverage']
    summary['normal_train_replay']=replay_timing
    summary.update(reference_events=len(reference),normal_query_events=len(query),
        reference_relation_raw_coverage=sum(r['relation_valid'] for r in reference)/len(reference),
        reference_loo_relation_valid_ratio=sum(r['relation_calibration_valid'] for r in v['relation'])/len(reference),
        reference_loo_fallback_ratio=sum(r['fusion_fallback'] for r in v['fusion'])/len(reference),
        reference_by_k={str(k):len(indices) for k,indices in calibration.groups.items()},
        thresholds={m:r['threshold'] for m,r in nodes.items()},node_count=len(expected),
        scoring_seconds=scoring_seconds,calibration_node_seconds=perf_counter()-started,
        reference_scope='正常 VAL 前半段；后半段只查询，非正式 TEST',
        model_status='有限正常 TRAIN 更新的工程 smoke 权重，非收敛检测模型')
    return summary


def run(args):
    if args.max_windows<1 or args.max_batches<1 or args.batch_size<1 or args.warmup_events<0:
        raise ValueError('窗口/批数/批大小必须为正，预热数非负')
    if args.output.exists():
        raise FileExistsError('输出目录已存在，拒绝覆盖：'+str(args.output))
    args.output.mkdir(parents=True)
    result=dict(status='RUNNING',dataset=args.dataset,device=args.device,gpu_executed=False,test_read=False,
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                environment=dict(python=sys.version,torch=torch.__version__,host=platform.node(),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))
    tracked=("src/model.py","src/factory.py","src/mstc/rcd_sampler.py","src/mstc/rcd_realdata.py",
             "src/mstc/rcd_diagnostics.py","scripts/smoke_mstc_rcd_gpu.py")
    result['source_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in tracked}
    result['worktree_dirty']=bool(subprocess.check_output(['git','status','--porcelain=v1'],cwd=ROOT,text=True).strip())
    result['timing_scope']='CPU 分项为 wall-clock；CUDA 分项为主机提交时间，整体 forward/backward/transfer 另有同步 wall-clock'
    start=perf_counter()
    def sync():
        if args.device=='cuda':torch.cuda.synchronize()
    try:
        torch.set_num_threads(args.cpu_threads)
        random.seed(args.seed);np.random.seed(args.seed);torch.random.default_generator.manual_seed(args.seed)
        cfg=configuration(args.dataset,args.output,args.seed)
        cfg._use_cpu = args.device == 'cpu'
        cfg._is_smoke = True
        cfg._max_windows_per_split = args.max_windows
        cfg.detection.gnn_training.encoder.batch_size=args.batch_size
        source=NormalWindowSource(args.dataset,args.source_root)
        raw=source.prefix('train',args.warmup_events+args.max_batches*args.batch_size,args.max_windows)
        train=source.adapt(raw,cfg)
        val=source.adapt(source.prefix('val',2*args.max_batches*args.batch_size,args.max_windows),cfg) if args.score_val else None
        if train.num_events<=args.warmup_events:
            raise ValueError('所选窗口不足预热与训练预算，请减少 warmup-events')
        full=SelectedHistoryData(train,*([val] if val is not None else []))
        node_ids=torch.unique(torch.cat((full.src,full.dst)))
        result.update(source=dict(cache=str(source.cache),reads=source.reads,provenance=source.provenance,
                   metadata_headers=len(source.headers),header_scan_only_metadata=True,statistics=str(source.statistics_path)),
                   loaded_train_events=train.num_events,loaded_val_events=val.num_events if val is not None else 0,
                   node_ids_preserved=True,selected_unique_nodes=node_ids.numel(),global_index_scope='生产 TRAIN/VAL 窗口偏移+原行号',
                   semantic_visibility='manifest 声明 train_only 离线固定语义；不能证明 TRAIN 内逐事件因果词向量；仅在节点首次可见后登记属性')
        from mstc.experiment_utils import sanitized_config,peak_cpu_memory_mb
        write_json(args.output/'config_sanitized.json',sanitized_config(cfg))
        from mstc.time_gap import TimeGapStatistics
        from factory import build_model
        from data_utils import save_model,load_training_checkpoint
        stats=TimeGapStatistics.load(source.statistics_path)
        device=torch.device(args.device)
        if args.device=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('CUDA 不可用')
            torch.cuda.manual_seed_all(args.seed)
            torch.cuda.reset_peak_memory_stats()
            result['gpu_executed']=True
            result['environment']['gpu']=torch.cuda.get_device_name()
        torch.use_deterministic_algorithms(True)
        build=lambda:build_model(train,device,cfg,int(node_ids.max())+1,stats,history_node_ids=node_ids)
        model=build()
        warmup_timing=warm_history(model,train,args.warmup_events,args.batch_size)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
        batches=[]
        for index,left in enumerate(range(args.warmup_events,train.num_events,args.batch_size)):
            if index>=args.max_batches:break
            b=event_batch(train,left,min(left+args.batch_size,train.num_events))
            sync(); transfer=perf_counter();b=b.to(device);sync();transfer=perf_counter()-transfer
            started=perf_counter();optimizer.zero_grad();model.train()
            out=model(b,full);sync();forward=perf_counter()-started
            if not torch.isfinite(out['loss']):raise ValueError('联合损失非有限')
            backward_start=perf_counter();out['loss'].backward();sync();backward=perf_counter()-backward_start
            shared_grad,head_grad=grad_norm(model.encoder.shared_graph_encoder),grad_norm(model.rcd_head)
            optimizer.step();sync()
            row=dict(batch=index,events=b.num_events,first_event=int(b.global_event_index[0]),last_event=int(b.global_event_index[-1]),
                     loss=float(out['loss']),loss_type=float(out['loss_type']),loss_rcd=float(out['loss_rcd']),
                     shared_gnn_grad=shared_grad,rcd_head_grad=head_grad,transfer_seconds=transfer,
                     forward_seconds=forward,backward_seconds=backward,batch_seconds=perf_counter()-started,
                     **out['rcd_diagnostics'])
            batches.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        if not any(b['shared_gnn_grad']>0 and b['rcd_head_grad']>0 and b['effective_negative_count']>0 for b in batches):
            raise ValueError('所选真实片段没有完成有效候选及双路梯度验证')
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('参数非有限')
        save_model(model,str(args.output/'checkpoint'),optimizer=optimizer,epoch=0,cfg=cfg)
        restored=build(); restored_optimizer=torch.optim.Adam(restored.parameters(),lr=cfg.detection.gnn_training.lr)
        loaded=load_training_checkpoint(restored,str(args.output/'checkpoint'),optimizer=restored_optimizer,cfg=cfg,map_location='cpu',restore_rng=False)
        if not loaded['complete'] or not all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items()):
            raise ValueError('checkpoint 保存恢复不一致')
        for key,values in optimizer.state_dict()['state'].items():
            for name,value in values.items():
                if not torch.equal(value.cpu(),restored_optimizer.state_dict()['state'][key][name].cpu()):
                    raise ValueError('优化器状态恢复不一致')
        result.update(checkpoint_restore='PASS',checkpoint_epoch=0,is_smoke=True,full_epoch_executed=False,
                      warmup_timing=warmup_timing,batches=batches,trained_batches=len(batches),
                      train_events_updated=sum(b['events'] for b in batches),warmup_events=args.warmup_events,
                      history_updated=bool(model.candidate_sampler.last_key),peak_cpu_rss_mb=peak_cpu_memory_mb(),
                      max_windows=args.max_windows,max_batches=args.max_batches,seed=args.seed)
        if args.score_val:result['scoring']=scoring_check(restored,train,val,full,args,cfg,device)
        if args.device=='cuda':
            sync()
            result['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
            result['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved()
        result.update(status='PASS',seconds=perf_counter()-start,peak_cpu_rss_mb=peak_cpu_memory_mb())
    except Exception as exc:
        result.update(status='FAIL',error=f'{type(exc).__name__}: {exc}',seconds=perf_counter()-start)
        traceback.print_exc()
        raise
    finally:
        write_json(args.output/'smoke_result.json',result)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--source-root',type=Path,help='现有预处理产物根目录，仅只读')
    p.add_argument('--max-windows',type=int,default=2)
    p.add_argument('--max-batches',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--warmup-events',type=int,default=4096)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--score-val',action='store_true',help='额外有界正常 VAL 三模式检查；默认仅 TRAIN')
    p.add_argument('--cpu-threads',type=int,default=1)
    return p

if __name__=='__main__':
    run(parser().parse_args())
