"""Strict CPU state-dict load of both components for every released run."""
from pathlib import Path
import sys,os,tempfile
import torch
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'src'),str(root/'experiments/paper2_recon/thesis_clear_trans_run')]
from paper2.streaming_model import RelationMLPFrontend
with tempfile.TemporaryDirectory() as tmp:
    os.environ['CAUSALITE_DATA']=tmp
    from causalite_trans_model import CausaLiteTransHeads
paths=sorted((root/'paper/P1/models/shared').glob('*/s*'))
for p in paths:
    f,t=[torch.load(p/name,map_location='cpu',weights_only=False)
         for name in ('best_checkpoint.pt','best_trans_ckpt.pt')]
    net=RelationMLPFrontend(static_dim=f['static_dim'],num_relations=f['num_relations'],
        use_history=True,use_interval_feats=False,state_proj_dim=32,hidden1=128,hidden2=64,dropout=.15,hist_drop=.35)
    net.load_state_dict(f['model_state_dict'])
    ctx=CausaLiteTransHeads(t['dir_vocab_size'],t['role_vocab_size'],t['cat_vocab_size'],hidden=t['hidden'],dropout=.1)
    ctx.load_state_dict(t['model_state_dict'])
    assert t['dataset']==p.parent.name and int(t['seed'])==int(p.name[1:])
print(len(paths),'checkpoint pairs loaded')
