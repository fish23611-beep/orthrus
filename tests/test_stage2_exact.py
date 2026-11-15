"""Stage 2: frozen stage1 difference checks, independent cache returns and VAL sums."""
from copy import deepcopy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from test_p5_18_rcd_realdata import cache, cpu_only
from test_p5_19_paired import paired_cache
from benchmark_stage2 import frozen
from mstc.paired_data import PairedWindowSource, MappedHistory
from mstc.paired_experiment import build, config_for, replay, score_batches, val_objective, validation_objective
from p521_support import tree_errors, rng_state, restore_rng


@pytest.fixture(autouse=True)
def no_label_config(monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, '_resolve_ground_truth_dir', lambda: str(tmp_path/'unused_labels')+'/')


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_owned_mmap_rows_cache_and_fields(paired_cache,tmp_path,dataset):
    source=PairedWindowSource(dataset,paired_cache(dataset))
    old_source=frozen('paired_data').PairedWindowSource(dataset,source.root)
    cfg=config_for(dataset,tmp_path,'B',6)
    new=MappedHistory(source,cfg);old=frozen('paired_data').MappedHistory(old_source,cfg)
    for offset in range(10):
        ids=torch.tensor([53,1,53,14,2,70])+offset
        for field in ('src','dst','t','x_src','x_dst','edge_type','msg'):
            expected=old.get_event_values(field,ids)
            actual=new.get_event_values(field,ids)
            assert torch.equal(expected,actual)
            actual.zero_()
            assert torch.equal(expected,new.get_event_values(field,ids))
    assert len(source.raw_cache)<=source.raw_cache_limit
    for ids in [torch.tensor([-1]),torch.tensor([999]),torch.empty(0,dtype=torch.long)]:
        with pytest.raises(ValueError):new.get_event_values('src',ids)


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_full_cpu_model_and_val_bitwise(paired_cache,tmp_path,dataset):
    source=PairedWindowSource(dataset,paired_cache(dataset));cfg=config_for(dataset,tmp_path,'B',6)
    cfg.detection.gnn_training.encoder.batch_size=16
    nodes=source.nodes();device=torch.device('cpu')
    with patch('factory.MultiScaleOrthrusEncoder',frozen('multiscale_encoder').MultiScaleOrthrusEncoder):
        old=build(source,cfg,device,nodes)
    new=build(source,cfg,device,nodes)
    fulls=[frozen('paired_data').MappedHistory(source,cfg),MappedHistory(source,cfg)]
    opts=[torch.optim.Adam(m.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay) for m in (old,new)]
    for batch in source.batches('train',cfg):
        initial=rng_state();states=[]
        for m,opt,full in zip((old,new),opts,fulls):
            restore_rng(initial);m.train();opt.zero_grad(set_to_none=True)
            out=m(batch.clone(),full);out['loss'].backward();opt.step()
            states.append(deepcopy(dict(out={k:out[k].detach() for k in ('loss','loss_type','loss_rcd')},
                         params=m.state_dict(),grads={n:v.grad for n,v in m.named_parameters()},adam=opt.state_dict(),rng=rng_state(),history=m.encoder.history_state_dict())))
        tree_errors(*states)
    replay(old,source,cfg);replay(new,source,cfg)
    initial=rng_state();before=frozen('paired_experiment').val_objective(frozen('paired_experiment').score_batches(old,source,cfg,'val',fulls[0],device))
    restore_rng(initial);after=validation_objective(new,source,cfg,fulls[1],device)
    assert before==after
    tree_errors(old.encoder.history_state_dict(),new.encoder.history_state_dict())
    # Export API still constructs identical records, including NaNs/None handling.
    replay(old,source,cfg);replay(new,source,cfg)
    initial=rng_state();left=list(frozen('paired_experiment').score_batches(old,source,cfg,'val',fulls[0],device))
    restore_rng(initial);right=list(score_batches(new,source,cfg,'val',fulls[1],device))
    assert left==right


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('bias_present',[False,True])
@pytest.mark.parametrize('rows',[0,1,257])
def test_native_rows_identical_calls(dtype,bias_present,rows):
    from mstc import _exact_rows
    g=torch.Generator().manual_seed(78)
    # Noncontiguous feature views must preserve the one-dimensional ATen shape.
    x=torch.randn(rows,13,2,generator=g,dtype=dtype)[:,:,0]
    w=torch.randn(7,13,generator=g,dtype=dtype)
    b=torch.randn(7,generator=g,dtype=dtype) if bias_present else None
    expected=torch.empty(rows,7,dtype=dtype)
    for i in range(rows):expected[i]=torch.nn.functional.linear(x[i],w,b)
    assert torch.equal(expected,_exact_rows.project_rows(x,w,b))
    grads=torch.randn(rows,7,generator=g,dtype=dtype)
    a=torch.randn_like(w);c=a.clone()
    ba=None if b is None else torch.randn_like(b);bc=None if ba is None else ba.clone()
    for i in range(rows-1,-1,-1):
        a+=torch.outer(grads[i],x[i])
        if ba is not None:ba+=grads[i]
    _exact_rows.accumulate_rows(grads,x,c,bc)
    assert torch.equal(a,c)
    assert ba is bc is None or torch.equal(ba,bc)


def test_native_row_failure_restores_global_scope(monkeypatch):
    from mstc import _exact_rows
    from mstc.exact_row_linear import FusedSheetProjection
    before=torch.are_deterministic_algorithms_enabled()
    warn=torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('MSTC_EXACT_ROW_BACKEND','native')
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    def injected(*args):raise RuntimeError('injected native failure')
    monkeypatch.setattr(_exact_rows,'project_rows',injected)
    try:
        torch.use_deterministic_algorithms(True,warn_only=True)
        w=torch.nn.Parameter(torch.ones(3,4))
        with pytest.raises(RuntimeError,match='injected native failure'):
            FusedSheetProjection.apply(torch.ones(2,4),w,None,((torch.ones(1,4),torch.tensor([0]),1),))
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        assert w.grad is None
    finally:
        torch.use_deterministic_algorithms(before,warn_only=warn)
