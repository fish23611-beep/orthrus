#!/usr/bin/env python3
"""Time actual CUDA production checkpoint serialization plus SHA256."""
import hashlib,json,os
from pathlib import Path
import statistics,sys,time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from profile_e3_e5_pipeline import no_labels
sys.addaudithook(no_labels)
import torch
torch.set_num_threads(1);torch.cuda.set_device(0)
from mstc.paired_data import PairedWindowSource
from mstc.paired_experiment import build,config_for
from data_utils import save_training_checkpoint,load_training_checkpoint
source=PairedWindowSource('THEIA_E3')
out=ROOT/'reports/stage2/runtime/checkpoint_timing';out.mkdir(exist_ok=False)
with patch('config._resolve_ground_truth_dir',return_value=str(out/'unused_labels')+'/'):
 cfg=config_for('THEIA_E3',out/'config','B',6,0)
model=build(source,cfg,torch.device('cuda:0'),source.nodes())
optimizer=torch.optim.Adam(model.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
old=ROOT.parent/'orthrus/artifacts/native_final_20261115/releases/E3/protected/THEIA_E3/seed_0/B/epoch_002/checkpoint.pt'
load_training_checkpoint(model,str(old),optimizer=optimizer,cfg=cfg,map_location='cpu',restore_rng=True)
rows=[]
for i in range(3):
 p=out/str(i);p.mkdir();torch.cuda.synchronize();mark=time.perf_counter()
 save_training_checkpoint(model,optimizer,2,str(p),cfg=cfg)
 sha=hashlib.sha256((p/'checkpoint.pt').read_bytes()).hexdigest();torch.cuda.synchronize()
 rows.append(dict(seconds=time.perf_counter()-mark,bytes=(p/'checkpoint.pt').stat().st_size,sha256=sha))
report=dict(status='PASS',device='cuda:0',rows=rows,mean_seconds=statistics.mean(x['seconds'] for x in rows),scope='CUDA production save_training_checkpoint + SHA256 on local NVMe; model/Adam/state shape identical for E3/E5, E5 filesystem cost not independently measured')
(ROOT/'reports/stage2/evidence/checkpoint_timing.json').write_text(json.dumps(report,indent=2)+'\n');print(report['mean_seconds'])
