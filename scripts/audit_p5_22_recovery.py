#!/usr/bin/env python3
"""P5-22只读CPU资产审计；不训练、不回放、不发现TEST、不初始化CUDA。"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import warnings
from zoneinfo import ZoneInfo

REPO=Path(__file__).resolve().parents[1]
OLD=Path('/home/yby/mstc/code/orthrus')
NEW=Path('/home/yby/mstc/code/orthrus-p5-21')
FORMAL=Path('/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944')
BASE='ff1181ad9b51b55fb329d75edf80225f4c9d00bb'
CODE='346118bdbf13d5fb80e44703802be1f91d2ce1ff'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def git(path,*args):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
def protected_files():return {str(p.relative_to(FORMAL)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in FORMAL.rglob('*') if p.is_file()}
def trusted_load(path,expected):
 import torch
 assert sha(path)==expected,'checkpoint与已完成Epoch回执SHA不一致'
 failure=None
 with warnings.catch_warnings(record=True) as captured:
  try:value=torch.load(path,map_location='cpu',weights_only=True)
  except (pickle.UnpicklingError,RuntimeError) as error:
   failure=type(error).__name__+': '+str(error)
   # 只对用户指定、SHA已与正式回执逐一核实的本地checkpoint回退。
   value=torch.load(path,map_location='cpu',weights_only=False)
 return value,dict(safe_first=True,safe_error=failure,trusted_sha_verified_fallback=failure is not None,warnings=[str(x.message) for x in captured])
def plain_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise PermissionError('本轮只允许CUDA_VISIBLE_DEVICES为空的CPU审计')
 a.output.mkdir(parents=True,exist_ok=False);before=protected_files()
 sys.path[:0]=[str(REPO/'src'),str(REPO)]
 import torch
 import numpy as np
 from mstc.experiment_utils import stable_config_hash,restore_rng_state
 torch.set_num_threads(1);assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
 asset=dict(生成时间=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),正式目录=str(FORMAL),源码={},数据集={},禁止执行={'CUDA更新':True,'完整TRAIN回放':True,'真实TEST':True,'正式训练':True},保护初始=before)
 for label,repo in [('P5-20',OLD),('P5-21',NEW),('P5-22',REPO)]:asset['源码'][label]=dict(路径=str(repo),分支=git(repo,'branch','--show-current'),HEAD=git(repo,'rev-parse','HEAD'),状态=git(repo,'status','--porcelain'))
 changed=git(NEW,'diff','--name-only',BASE,CODE,'--','src').splitlines();assert changed==['src/mstc/rcd_sampler.py'];asset['生产差异']=changed
 rows=[];checkpoints={};contracts={};progress={}
 for ds in ('THEIA_E3','THEIA_E5'):
  folder=FORMAL/ds/'seed_0';contract=read(folder/'experiment_contract.json');identity=read(folder/'source_identity.json');config=read(folder/'A/config_resolved.json');man=read(folder/'A/training_manifest.json');contracts[ds]=contract
  assert contract['source_identity']==identity and stable_config_hash(config)==man['epochs'][0]['checkpoint']['config_hash']
  assert contract['epochs']==6 and contract['batch_size']==512 and contract['seed']==0
  src={f:dict(旧=sha(OLD/f),新=sha(NEW/f),合同=h) for f,h in contract['code_sha256'].items()};assert all(v['旧']==v['合同'] for v in src.values())
  diffs=[f for f,v in src.items() if v['旧']!=v['新']];assert diffs==['src/mstc/rcd_sampler.py']
  for split in ('train','val'):
   assert {str(p) for p in (Path(identity['cache'])/split).iterdir() if p.is_file()}=={f['path'] for f in identity['files'] if f['split']==split}
  expected_order=hashlib.sha256(json.dumps([(f['path'],f['global_offset'],f['events']) for f in identity['files'] if f['split']=='train' and f['events']]).encode()).hexdigest()
  assert expected_order==contract['train_order_sha256']
  for r in man['epochs']:
   inv=read(folder/'normal_inventory.json');assert r['train_events']==inv['train']['events'] and r['train_batches']==inv['train']['batches'] and r['val_events']==inv['val']['events']
  files=[]
  for f in identity['files']:
   pp=Path(f['path']);st=pp.stat();assert st.st_size==f['bytes'] and st.st_mtime_ns==f['mtime_ns'];files.append(dict(路径=str(pp),split=f['split'],元数据一致=True))
  # 仅核验正常数据对应manifest/statistics，不读取TEST或标签。
  cache=Path(identity['cache']);data_root=cache.parents[4]
  manifests=list(data_root.glob(f'graph_construction/{ds}/build_graphs/*/metadata/dataset_manifest.json'));assert len(manifests)==1
  stats=data_root/ds/'runs/orthrus/seed_0/metadata/time_statistics.json'
  assert sha(manifests[0])==identity['manifest_sha256'] and sha(stats)==identity['statistics_sha256']
  progress[ds]=[json.loads(line) for line in (folder/'progress.jsonl').read_text().splitlines() if line.strip()]
  refs={r['checkpoint']['path']:r for r in man['epochs']};actual=list(folder.rglob('checkpoint.pt'));assert set(map(str,actual))==set(refs)
  checkpoints[ds]={}
  for path in sorted(actual):
   reference=refs[str(path)];obj,loading=trusted_load(path,reference['checkpoint']['sha256']);assert obj['epoch']==reference['epoch'] and obj['config_hash']==stable_config_hash(config)
   required=['model_state_dict','optimizer_state_dict','epoch','python_random_state','numpy_random_state','torch_cpu_rng_state','torch_cuda_rng_states','config_hash']
   assert all(k in obj for k in required)
   states=obj['optimizer_state_dict']['state'];groups=obj['optimizer_state_dict']['param_groups'];steps=sorted(set(int(v['step']) for v in states.values()))
   expected_steps=obj['epoch']*read(folder/'normal_inventory.json')['train']['batches']
   assert steps and min(steps)>0 and max(steps)<=expected_steps
   assert groups[0]['lr']==1e-5 and groups[0]['weight_decay']==1e-5
   assert all(bool(torch.isfinite(v).all()) for v in obj['model_state_dict'].values() if isinstance(v,torch.Tensor) and v.is_floating_point())
   assert all(bool(torch.isfinite(v).all()) for state in states.values() for v in state.values() if isinstance(v,torch.Tensor))
   cuda=obj['torch_cuda_rng_states'];assert isinstance(cuda,list) and len(cuda)==1 and all(v.device.type=='cpu' and v.dtype==torch.uint8 for v in cuda)
   restore_rng_state(obj)
   assert random.getstate()==obj['python_random_state'] and np.array_equal(np.random.get_state()[1],obj['numpy_random_state'][1]) and torch.equal(torch.get_rng_state(),obj['torch_cpu_rng_state'])
   item=dict(数据集=ds,模型='A',Epoch=obj['epoch'],路径=str(path),大小=path.stat().st_size,修改时间=datetime.fromtimestamp(path.stat().st_mtime,ZoneInfo('Asia/Shanghai')).isoformat(),SHA256=sha(path),来源源码=BASE,来源依据='旧status启动git_commit及逐文件code_sha256与冻结源码一致；checkpoint未内嵌commit',checkpoint内嵌源码=False,format_version=obj.get('format_version'),config_hash=obj['config_hash'],模型张量数=len(obj['model_state_dict']),Adam状态数=len(states),AdamStep=steps,完成批数依据=expected_steps,参数组参数数=sum(len(x['params']) for x in groups),Python_RNG=True,NumPy_RNG=True,Torch_CPU_RNG字节=obj['torch_cpu_rng_state'].numel(),CUDA_RNG设备数=len(cuda),CUDA_RNG字节=[v.numel() for v in cuda],Scheduler='无调度器，字段缺失合理',GlobalStep='未显式保存；完成批数由Epoch与确定性窗口批数推导；Adam是逐参数计数，不能一般冒充global step',DataLoader='无DataLoader或随机shuffle；窗口顺序由source.order_hash固定',历史='权重不含HistoryStore/目录；下一Epoch按协议清空',CPU_RNG实际恢复=True,CUDA_RNG本轮未应用=True,安全读取=loading,有限性=True,VAL_Type_CE=reference['val_type_ce'])
   rows.append(item);checkpoints[ds][str(path)]=item
   del obj
  selected=min(man['epochs'],key=lambda x:(x['val_type_ce'],x['epoch']));assert selected['checkpoint']==man['selection']['primary']
  launch=FORMAL/ds/'launcher';pid=int((launch/'python_pid').read_text());wrapper=int((launch/'pid').read_text())
  dataset=dict(旧合同=contract,合同文件SHA256=sha(folder/'experiment_contract.json'),配置ID=stable_config_hash(config),数据身份文件SHA256=sha(folder/'source_identity.json'),数据身份对象SHA256=plain_hash(identity),数据内容全量SHA重算=False,正常数据manifest_SHA=sha(manifests[0]),统计SHA=sha(stats),当前数据元数据核验=files,源码核验=src,跨版本合同差异={'code_sha256':diffs},manifest=man,最佳A=selected['checkpoint'],inventory=read(folder/'normal_inventory.json'),最终状态=read(folder/'status.json'),真实退出=int((launch/'exit_code').read_text()),退出时间=(launch/'finished_at').read_text().strip(),历史PID=pid,历史PID存活=Path(f'/proc/{pid}').exists(),wrapper=wrapper,wrapper存活=Path(f'/proc/{wrapper}').exists(),calibrator文件=list(map(str,folder.rglob('calibrator.pkl'))),raw或calibrated得分文件=list(map(str,folder.rglob('*predictions.csv'))),正常冻结记录=(folder/'frozen_evaluation.json').exists(),B_manifest=(folder/'B/training_manifest.json').exists(),B_checkpoints=list(map(str,(folder/'B').glob('epoch_*/checkpoint.pt'))))
  assert dataset['真实退出']==143 and not dataset['最终状态']['test_read']
  asset['数据集'][ds]=dataset
 with (a.output/'p522_checkpoint_inventory.csv').open('w',newline='') as handle:
  writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
 write(a.output/'p522_experiment_asset_manifest.json',asset);write(a.output/'p522_checkpoint_detail.json',checkpoints);write(a.output/'p522_progress.json',progress)
 assert protected_files()==before and not torch.cuda.is_initialized()
 write(a.output/'audit_runtime.json',dict(CUDA初始化=False,模型更新=0,完整回放=0,真实TEST=False,正式产物元数据未变=True,读取Checkpoint数=len(rows),受信加载路径='逐一SHA核验，先weights_only，格式不支持时仅对可信来源回退'))
 print('CPU只读核验完成：9个checkpoint的SHA、字段、Adam step、有限性及CPU RNG均通过；未初始化CUDA、未执行更新或回放。')
if __name__=='__main__':main()
