import os,sys,json
from pathlib import Path
from unittest.mock import patch
r=Path(__file__).resolve().parents[1];sys.path[:0]=[str(r/'src'),str(r/'scripts'),str(r)]
from profile_e3_e5_pipeline import no_labels
sys.addaudithook(no_labels)
import torch
torch.set_num_threads(1);torch.cuda.set_device(0)
from mstc.paired_data import PairedWindowSource,MappedHistory
from mstc.paired_experiment import build,config_for
from mstc.native_migration import install_native_call_audit,runtime_identity
from data_utils import load_training_checkpoint
from p521_support import digest,rng_state
src=PairedWindowSource('THEIA_E3')
with patch('config._resolve_ground_truth_dir',return_value='/tmp/e3_release_unused_labels/'):
 cfg=config_for('THEIA_E3',Path('/tmp/e3_release_audit'),'B',6,0)
m=build(src,cfg,torch.device('cuda:0'),src.nodes());opt=torch.optim.Adam(m.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
checkpoint=r.parent/'orthrus/artifacts/native_final_20261115/releases/E3/protected/THEIA_E3/seed_0/B/epoch_002/checkpoint.pt'
loaded=load_training_checkpoint(m,str(checkpoint),optimizer=opt,cfg=cfg,map_location='cpu',restore_rng=True)
assert loaded['complete'] and loaded['epoch']==2
m.reset_state();m.train();counts=install_native_call_audit();full=MappedHistory(src,cfg)
for i,b in enumerate(src.batches('train',cfg)):
 if i<30:
  m.candidate_sampler.observe_batch(b);m.encoder.commit_history(b.edge_index,b.t,b.global_event_index);continue
 opt.zero_grad(set_to_none=True);out=m(b.to('cuda:0'),full);out['loss'].backward();opt.step();break
assert counts['catalogue_select']>0 and counts['project_rows']>0 and counts['accumulate_rows']>0 and counts['select']==0,counts
report=dict(status='PASS',runtime_native_calls=counts,loaded=loaded,artifacts=runtime_identity(),checkpoint_sha256=__import__('hashlib').sha256(checkpoint.read_bytes()).hexdigest())
(r/'reports/stage3/evidence/e3_native_calls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
