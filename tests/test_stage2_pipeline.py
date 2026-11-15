"""Exact lookahead step/RNG and cancellation/rollback boundaries."""
from copy import deepcopy
import sys
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from test_p5_18_rcd_realdata import cache,cpu_only
from test_p5_19_paired import paired_cache
from mstc.paired_data import PairedWindowSource,MappedHistory
from mstc.paired_experiment import build,config_for
from mstc.train_pipeline import CandidatePrefetcher
from p521_support import tree_errors,rng_state,restore_rng,catalogue_state,digest


@pytest.fixture(autouse=True)
def no_label_config(monkeypatch,tmp_path):
    import config
    monkeypatch.setattr(config,'_resolve_ground_truth_dir',lambda: str(tmp_path/'unused_labels')+'/')


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
@pytest.mark.parametrize('stop_after',[1,4,6])
def test_pipeline_updates_and_abort(paired_cache,tmp_path,dataset,stop_after):
    with patch('config._resolve_ground_truth_dir',return_value=str(tmp_path/'unused_labels')+'/'):
        cfg=config_for(dataset,tmp_path,'B',6)
    cfg.detection.gnn_training.encoder.batch_size=16
    src=PairedWindowSource(dataset,paired_cache(dataset));nodes=src.nodes();device=torch.device('cpu')
    old=build(src,cfg,device,nodes);new=build(src,cfg,device,nodes)
    initial=rng_state();states=[]
    for pipelined,m in [(False,old),(True,new)]:
        restore_rng(initial);m.train();opt=torch.optim.Adam(m.parameters(),lr=cfg.detection.gnn_training.lr,weight_decay=cfg.detection.gnn_training.weight_decay)
        full=MappedHistory(src,cfg);iterator=src.batches('train',cfg)
        def step(batch):
            opt.zero_grad(set_to_none=True);out=m(batch,full)
            return out
        if pipelined:
            with CandidatePrefetcher(m,iterator,4) as batches:
                for i,b in enumerate(batches):
                    out=step(b);batches.prefetch_after_forward();out['loss'].backward();opt.step()
                    if i+1==stop_after:break
        else:
            for i,b in enumerate(iterator):
                out=step(b);out['loss'].backward();opt.step()
                if i+1==stop_after:break
        m.candidate_sampler.verify_native_catalogue()
        assert 'prepare_batch' not in m.candidate_sampler.__dict__
        states.append(deepcopy(dict(loss=out['loss'].detach(),parameters=m.state_dict(),gradients={n:p.grad for n,p in m.named_parameters()},adam=opt.state_dict(),rng=rng_state(),history=m.encoder.history_state_dict(),catalogue=digest(catalogue_state(m.candidate_sampler)))))
    tree_errors(*states)


def test_worker_failure_restores_sampler_and_state(paired_cache,tmp_path):
    with patch('config._resolve_ground_truth_dir',return_value=str(tmp_path/'unused_labels')+'/'):
        cfg=config_for('THEIA_E3',tmp_path,'B',6)
    cfg.detection.gnn_training.encoder.batch_size=16
    src=PairedWindowSource('THEIA_E3',paired_cache('THEIA_E3'));model=build(src,cfg,torch.device('cpu'),src.nodes())
    batch=next(src.batches('train',cfg));full=MappedHistory(src,cfg)
    before=None
    with pytest.raises(ValueError,match='严格递增'):
        # Repeated event IDs in the lookahead must fail, never silently commit.
        with CandidatePrefetcher(model,iter([batch.clone(),batch.clone()]),4) as batches:
            first=next(batches);model(first,full)
            before=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler)))
            batches.prefetch_after_forward()
            next(batches)
    assert 'prepare_batch' not in model.candidate_sampler.__dict__
    model.candidate_sampler.verify_native_catalogue()
    after=digest(dict(history=model.encoder.history_state_dict(),catalogue=catalogue_state(model.candidate_sampler)))
    assert before==after


@pytest.mark.parametrize('execution_device',['cpu','cuda'])
def test_production_training_flag_exact_across_epochs(paired_cache,tmp_path,monkeypatch,execution_device):
    if execution_device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA not exposed to this test process')
    import os
    from mstc.paired_experiment import train_model,paired_contract
    from mstc.experiment_utils import stable_config_hash
    with patch('config._resolve_ground_truth_dir',return_value=str(tmp_path/'unused_labels')+'/'):
        cfg=config_for('THEIA_E3',tmp_path,'B',6)
    cfg.detection.gnn_training.encoder.batch_size=16
    src=PairedWindowSource('THEIA_E3',paired_cache('THEIA_E3'));nodes=src.nodes();device=torch.device(execution_device)
    contract=paired_contract(src,tmp_path,6,0,device,nodes);states=[];metrics=[]
    for setting in ['0','1']:
        monkeypatch.setenv('MSTC_TRAIN_PIPELINE',setting)
        out=tmp_path/('run_'+setting);out.mkdir()
        receipt=train_model(src,out,'B',cfg,device,nodes,contract,lambda **kwargs:None)
        checkpoint=torch.load(receipt['epochs'][-1]['checkpoint']['path'],map_location='cpu',weights_only=False)
        states.append(checkpoint)
        metrics.append([{k:r[k] for k in ('epoch','val_type_ce','val_joint_loss','val_rcd','val_events','val_rcd_valid','train_events','train_batches','train_mean_objective')} for r in receipt['epochs']])
    from verify_e3_e5_model_equivalence import compare
    problems=[];count=[0];compare(states[0],states[1],'production_checkpoint_bytes',problems,count)
    assert not problems,problems
    assert metrics[0]==metrics[1]
