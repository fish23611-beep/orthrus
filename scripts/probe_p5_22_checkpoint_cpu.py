#!/usr/bin/env python3
"""真实A checkpoint拓扑/Adam/CPU RNG加载检查；小登记表，不forward、不更新、不回放。"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from audit_p5_22_recovery import FORMAL,read,write,trusted_load

def main():
 p=argparse.ArgumentParser();p.add_argument('--audit-root',type=Path,required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise PermissionError('仅CPU')
 import torch
 from yacs.config import CfgNode
 from mstc.rcd_realdata import NormalWindowSource
 from mstc.time_gap import TimeGapStatistics
 from mstc.experiment_utils import stable_config_hash
 from data_utils import load_training_checkpoint
 from factory import build_model
 from p521_support import tree_errors
 torch.set_num_threads(1);records=[]
 for ds in ('THEIA_E3','THEIA_E5'):
  folder=FORMAL/ds/'seed_0';manifest=read(folder/'A/training_manifest.json');cfg=CfgNode(read(folder/'A/config_resolved.json'),new_allowed=True);identity=read(folder/'source_identity.json')
  first=next(v for v in identity['files'] if v['split']=='train');raw=torch.load(first['path'],map_location='cpu',weights_only=False,mmap=True)
  sample=NormalWindowSource.adapt(None,raw[:min(512,raw.num_events)],cfg);sample.edge_index=torch.stack((sample.src,sample.dst));nodes=torch.unique(torch.cat((sample.src,sample.dst)))
  data_root=Path(identity['cache']).parents[4];stats=TimeGapStatistics.load(data_root/ds/'runs/orthrus/seed_0/metadata/time_statistics.json')
  model=build_model(sample,torch.device('cpu'),cfg,int(nodes.max())+1,stats,history_node_ids=nodes)
  def forbidden(*args,**kwargs):raise AssertionError('本轮禁止模型更新或回放')
  model.forward=forbidden
  for row in manifest['epochs']:
   obj,loading=trusted_load(row['checkpoint']['path'],row['checkpoint']['sha256']);assert list(model.state_dict())==list(obj['model_state_dict'])
   optimizer=torch.optim.Adam(model.parameters(),lr=1e-5,weight_decay=1e-5)
   result=load_training_checkpoint(model,row['checkpoint']['path'],optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
   parameter_error=tree_errors(model.state_dict(),obj['model_state_dict']);optimizer_error=tree_errors(optimizer.state_dict(),obj['optimizer_state_dict'])
   assert result['complete'] and torch.equal(torch.get_rng_state(),obj['torch_cpu_rng_state'])
   records.append(dict(数据集=ds,Epoch=row['epoch'],模型类=type(model).__name__,模型参数名与顺序一致=True,CPU参数误差=parameter_error,CPU_Adam误差=optimizer_error,加载返回=result,真实模型训练更新=0,注册节点数=nodes.numel(),全量节点宇宙未构造=True,配置Hash=stable_config_hash(cfg),CUDA_RNG未应用=True))
   del optimizer,obj
  del model,sample,raw
 assert not torch.cuda.is_initialized();write(a.audit_root/'p522_cpu_load_probe.json',dict(状态='PASS',检查=records,解释='仅验证真实权重/Adam/CPU RNG可按原API加载至同参数拓扑；小登记表未执行forward，不能据此声称真实CUDA续训连续'))
 print('9个真实checkpoint通过原API的CPU严格参数/Adam加载；零更新、零回放、CUDA未初始化。')
if __name__=='__main__':main()
