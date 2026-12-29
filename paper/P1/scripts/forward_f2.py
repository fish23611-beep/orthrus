"""Restore the relation model and stream TRAIN, VAL and TEST in temporal order."""
import sys
from pathlib import Path
import torch
import numpy as np
from train_f2_cell import (_scan_split_into_ram, _infer_s2_from_pairs,
                            _stream_infer_test_s2_chunked, RelationMLPFrontend)
from common_p1_tc6 import get_win_pair_lib_isolated, CACHE_ROOT, MODELS_ROOT, read_json

@torch.no_grad()
def forward(ds, seed):
    c = CACHE_ROOT / ds
    p = MODELS_ROOT / ds / f's{seed}'
    state = torch.load(p/'best_checkpoint.pt', map_location='cpu', weights_only=False)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = RelationMLPFrontend(static_dim=state['static_dim'], num_relations=state['num_relations'],
        use_history=True, use_interval_feats=False, state_proj_dim=32,
        hidden1=128, hidden2=64, dropout=.15, hist_drop=.35)
    model.load_state_dict(state['model_state_dict'])
    model.to(dev).eval()
    log_w = torch.as_tensor(state['w_pos'],device=dev,dtype=torch.float32).clamp_min(1e-12).log()
    w2v = np.load(c/'tpl_w2v.npy')
    with np.load(c/'node_meta.npz') as meta:
        tpl = meta['node_tpl_id'].astype(np.int32)
        features = np.column_stack((np.eye(3,dtype=np.float32)[meta['tpl_types']],w2v))
    static = torch.from_numpy(features).to(dev)
    lib = get_win_pair_lib_isolated()
    ptr = lib.alloc_states(read_json(c/'cache_manifest.json')['duckdb_interval']['num_nodes'])
    try:
        _scan_split_into_ram(lib,ptr,c,'train',tpl,w2v,num_relations=10)
        val = _scan_split_into_ram(lib,ptr,c,'val',tpl,w2v,num_relations=10)
        scores = _infer_s2_from_pairs(model,static,log_w,dev,val,eval_batch_size=32768)
        np.save(p/'val_S2_mean.npy',scores)
        del val
        scores = _stream_infer_test_s2_chunked(lib,ptr,model,static,log_w,dev,c,tpl,w2v,
                                               num_relations=10,eval_batch_size=32768)[0]
        np.save(p/'test_S2_mean.npy',scores)
    finally:
        lib.free_states(ptr)

if __name__=='__main__':
    forward(sys.argv[1],int(sys.argv[2]))
