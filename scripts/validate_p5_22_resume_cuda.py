#!/usr/bin/env python3
"""未来另获授权后运行的E5-A Epoch3→4最小CUDA连续性入口；P5-22本轮不执行。"""
import argparse
from copy import deepcopy
from datetime import datetime
from zoneinfo import ZoneInfo
import gc
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from audit_p5_22_recovery import FORMAL,OLD,read,write,sha,trusted_load

def parser():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=OLD);p.add_argument('--physical-gpu-id',type=int,choices=[1],default=1);p.add_argument('--output',type=Path,required=True);p.add_argument('--batches',type=int,choices=[2],default=2);return p

def main():
 a=parser().parse_args()
 if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('必须保留原CUBLAS_WORKSPACE_CONFIG=:4096:8数值合同')
 # 不增加人工开关，复用已有授权和锁；本轮仅生成，不调用此main。
 from benchmark_p5_21_long_history import device_guard
 from p521_resource_guard import acquire_validation_lock
 guard=SimpleNamespace(device='cuda',physical_gpu_id=a.physical_gpu_id);device_guard(guard);lease=acquire_validation_lock('cuda',a.physical_gpu_id);device_guard(guard)
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 if uuid!='GPU-78802eaf-12bf-2a2a-7c9d-22839c0b1162':raise ValueError('物理GPU1 UUID与原E5训练不一致')
 a.output.mkdir(parents=True,exist_ok=False)
 write(a.output/'launch_identity.json',dict(用途='仅验证非正式训练',开始=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),pid=os.getpid(),repo=str(a.repo),HEAD=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip(),物理GPU=1,UUID=uuid,可见设备=os.environ.get('CUDA_VISIBLE_DEVICES'),CUBLAS配置=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),正式Epoch预算=6,真实输入批数=2,比较路径数=3,计划验证更新次数=5,TEST=False))
 folder=FORMAL/'THEIA_E5/seed_0';contract=read(folder/'experiment_contract.json');manifest=read(folder/'A/training_manifest.json');ref=next(r['checkpoint'] for r in manifest['epochs'] if r['epoch']==3)
 if any(sha(a.repo/f)!=h for f,h in contract['code_sha256'].items()):raise ValueError('此探针严格验证原冻结代码；不静默放宽原contract/code_sha256')
 sys.path[:0]=[str(a.repo/'src'),str(a.repo)]
 import torch
 from data_utils import load_training_checkpoint,save_training_checkpoint
 from mstc.paired_data import PairedWindowSource,MappedHistory
 from mstc.paired_experiment import build,config_for,parameter_digests
 from mstc.experiment_utils import restore_rng_state,stable_config_hash
 from p521_support import digest,rng_state,tree_errors
 torch.set_num_threads(1);device=torch.device('cuda:0');assert torch.cuda.is_available() and torch.cuda.device_count()==1
 source=PairedWindowSource('THEIA_E5');assert source.identity()==contract['source_identity'];nodes=source.nodes()
 raw,load_receipt=trusted_load(ref['path'],ref['sha256']);assert raw['epoch']==3 and raw['torch_cuda_rng_states'] is not None and len(raw['torch_cuda_rng_states'])==1
 paths={}
 def cpu(x):
  if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
  if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
  if isinstance(x,tuple):return tuple(cpu(v) for v in x)
  if isinstance(x,list):return [cpu(v) for v in x]
  return x
 c1=a.output/'仅验证C1_非完整Epoch4';c1_sha=None
 for name in ('连续参考','保存加载恢复','真实首批保存恢复'):
  cfg=config_for('THEIA_E5',a.output/name,'A',6,0);assert stable_config_hash(cfg)==raw['config_hash']
  model=build(source,cfg,device,nodes);assert parameter_digests(model,True)==contract['initial_shared_parameters'];optimizer=torch.optim.Adam(model.parameters(),lr=1e-5,weight_decay=1e-5)
  if name=='连续参考':
   model.load_state_dict(raw['model_state_dict']);optimizer.load_state_dict(deepcopy(raw['optimizer_state_dict']));restore_rng_state(raw)
  elif name=='保存加载恢复':load_training_checkpoint(model,ref['path'],optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
  else:
   assert sha(c1/'checkpoint.pt')==c1_sha
   load_training_checkpoint(model,str(c1/'checkpoint.pt'),optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
  # 正式下一Epoch从空历史开始；禁止为Epoch4先replay TRAIN。
  model.reset_state();model.train();source.raw_cache.clear();full=MappedHistory(source,cfg);discrete=[];restore=[]
  if name=='真实首批保存恢复':
   prefix=next(source.batches('train',cfg));model.encoder.commit_history(prefix.edge_index,prefix.t,prefix.global_event_index)  # 仅1批数据前缀重建，无GNN/RNG/完整TRAIN回放
  initial=digest(dict(parameters=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(device),history=model.encoder.history_state_dict()))
  def wrap(obj,attr,label):
   original=getattr(obj,attr);restore.append((obj,attr,original))
   def call(*args,**kwargs):
    out=original(*args,**kwargs)
    value=(args[0],args[1],kwargs.get('edge_feats'),out) if label=='GNN图与输出' else out
    discrete.append((label,digest(value)));return out
   setattr(obj,attr,call)
  wrap(type(model.encoder.neighbor_loader),'__call__','邻居ID');wrap(model.encoder,'_scan_scale','有序历史记录');wrap(model.encoder.shared_graph_encoder,'forward','GNN图与输出')
  steps=[]
  for i,batch in enumerate(itertools.islice(source.batches('train',cfg),a.batches)):
   if name=='真实首批保存恢复' and i==0:continue
   assert batch.num_events<=512;event_ids=batch.global_event_index.clone();b=batch.to(device);optimizer.zero_grad(set_to_none=True)
   out=model(b,full);assert torch.isfinite(out['loss']);out['loss'].backward();optimizer.step();torch.cuda.synchronize()
   steps.append(dict(events=event_ids,input=digest(dict(batch.items())),discrete=list(discrete),loss=cpu({k:v for k,v in out.items() if k in ('loss','loss_type')}),gradients=cpu({k:p.grad for k,p in model.named_parameters() if p.grad is not None}),parameters=cpu(model.state_dict()),optimizer=cpu(optimizer.state_dict()),rng=rng_state(device),history=digest(model.encoder.history_state_dict()),device=str(next(model.parameters()).device)))
   discrete.clear()
   if name=='连续参考' and i==0:
    c1.mkdir();save_training_checkpoint(model,optimizer,4,str(c1),cfg=cfg);c1_sha=sha(c1/'checkpoint.pt')
    write(c1/'ONLY_VALIDATION_NOT_FORMAL.json',dict(用途='真实C0后首批更新保存，仅验证，不是正式Epoch4完成checkpoint，禁止用于正式resume/选模',已完成正式Epoch=3,验证Epoch4完成Batch=1,源checkpoint=ref,验证checkpointSHA=c1_sha))
  for obj,attr,original in reversed(restore):setattr(obj,attr,original)
  paths[name]=dict(initial=initial,steps=steps);torch.save(paths[name],a.output/(name+'.pt'))
  del model,optimizer,full;gc.collect();torch.cuda.empty_cache()
 assert len(paths['连续参考']['steps'])==len(paths['保存加载恢复']['steps'])==a.batches
 try:
  result=tree_errors(paths['连续参考'],paths['保存加载恢复'],'Epoch3_C0到Epoch4')
  continuation=tree_errors(paths['连续参考']['steps'][1],paths['真实首批保存恢复']['steps'][0],'真实C1不中断下一步对比新模型恢复')
 except BaseException as error:
  write(a.output/'failure.json',dict(状态='FAIL',错误=repr(error),原始Tensor轨迹='连续参考.pt与保存加载恢复.pt均已保存，禁止跳样本或放宽容差'));raise
 write(a.output/'result.json',dict(状态='PASS',误差=result,真实C1后续连续性误差=continuation,checkpoint=ref,真实CUDA=True,physical_gpu=1,uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip(),事件批数=a.batches,完整TRAIN回放=False,验证前缀重建批数=1,正式Checkpoint未修改=True,TEST=False,checkpoint安全加载=load_receipt,解释='第一层验证真实C0直接状态与原API加载；第二层在真实首批更新后保存验证C1，让原模型不间断继续，与新模型恢复C1+一批数据前缀后继续比对。C1不是完整Epoch4资产，没有正式manifest，不能作正式续训起点；不回溯证明已丢失的旧Epoch4'))
if __name__=='__main__':main()
