"""Exact TEST static-cache differential and score-vs-replay causal regressions."""
import json
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from test_p5_18_rcd_realdata import cache,cpu_only
from test_p5_19_paired import paired_cache
from mstc.paired_data import PairedWindowSource,MappedHistory
from mstc.paired_experiment import build,config_for,replay,score_batches
from mstc.paired_evaluation import TopNodes,HistoryCategories
from mstc.rcd_scoring import DualViewCalibrator


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr('config._resolve_ground_truth_dir',lambda:'/tmp/unused_labels/')
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','python')
    monkeypatch.setenv('MSTC_EXACT_ROW_BACKEND','aten')
    monkeypatch.setenv('MSTC_EXACT_ACCUM_BACKEND','aten')
    monkeypatch.setenv('MSTC_EXACT_PROJECT_BACKEND','aten')
    monkeypatch.setenv('MSTC_HISTORY_DENSE','1')
    monkeypatch.setenv('MSTC_HISTORY_DENSE_PARSE','1')
    torch.set_num_threads(1)


def source_with_test(paired_cache,dataset):
    source=PairedWindowSource(dataset,paired_cache(dataset))
    directory=source.cache/'test'
    (directory/'DO_NOT_READ').unlink()
    for i,path in enumerate(source.paths['val']):
        raw=source._open(path)
        raw.t=raw.t+20000
        torch.save(raw,directory/f'window_{i}.simple')
    frozen=dict(stage='FROZEN_EVALUATION',source_identity=source.identity(),profiles={'B':{}})
    return source,frozen


def golden():
    name='mstc._test_2h_golden_data'
    if name not in sys.modules:
        module=types.ModuleType(name);sys.modules[name]=module
        code=subprocess.check_output(['git','show','e1620245ece27cf0f2edf0cc9873d13068123498:src/mstc/paired_data.py'],cwd=ROOT,text=True)
        exec(compile(code,'golden_e162024/paired_data.py','exec'),module.__dict__)
    return sys.modules[name]


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_all_test_fields_exact_and_owned(paired_cache,tmp_path,monkeypatch,dataset):
    source,frozen=source_with_test(paired_cache,dataset);source.open_test(frozen)
    cfg=config_for(dataset,tmp_path/'B','B',6)
    with patch.dict('os.environ',MSTC_HISTORY_DENSE='0'):
        original=golden().MappedHistory(source,cfg)
    new=MappedHistory(source,cfg)
    assert new.dense_receipt['enabled']
    ids=torch.tensor([192,3,287,96,192,241,48])
    for field in ('src','dst','t','msg','x_src','x_dst','edge_type','src_type','dst_type','edge_type_index','local_event_index'):
        old=original.get_event_values(field,ids);value=new.get_event_values(field,ids)
        assert torch.equal(old.contiguous().view(torch.uint8),value.contiguous().view(torch.uint8)),field
        value.zero_()
        assert torch.equal(old,new.get_event_values(field,ids))
    for bad in (torch.tensor([-1]),torch.tensor([288]),torch.empty(0,dtype=torch.long)):
        with pytest.raises(ValueError):new.get_event_values('src',bad)


def test_normal_cache_not_reused_after_test_open(paired_cache,tmp_path):
    source,frozen=source_with_test(paired_cache,'THEIA_E5');cfg=config_for('THEIA_E5',tmp_path/'B','B',6)
    normal=MappedHistory(source,cfg)
    source.open_test(frozen)
    full=MappedHistory(source,cfg)
    assert full._dense is not normal._dense
    assert full.get_event_values('src',torch.tensor([200])).numel()==1
    assert full.dense_receipt['source_identity_sha256']!=normal.dense_receipt['source_identity_sha256']


def test_cache_capacity_and_file_identity(paired_cache,tmp_path,monkeypatch):
    source,frozen=source_with_test(paired_cache,'THEIA_E5');source.open_test(frozen)
    cfg=config_for('THEIA_E5',tmp_path/'B','B',6)
    old=MappedHistory(source,cfg)
    monkeypatch.setenv('MSTC_HISTORY_DENSE_MAX_BYTES','1')
    limited=MappedHistory(source,cfg)
    assert limited._dense is None
    monkeypatch.setenv('MSTC_HISTORY_DENSE_MAX_BYTES',str(1024**3))
    path=Path(source.headers[0]['path'])
    stamp=path.stat().st_mtime_ns
    import os
    os.utime(path,ns=(stamp,stamp+1000))
    changed=MappedHistory(source,cfg)
    assert changed._dense is not old._dense
    assert changed.dense_receipt['source_identity_sha256']!=old.dense_receipt['source_identity_sha256']


def test_corrupt_private_dense_cache_is_rejected(paired_cache,tmp_path):
    source,_=source_with_test(paired_cache,'THEIA_E5');cfg=config_for('THEIA_E5',tmp_path/'B','B',6)
    full=MappedHistory(source,cfg)
    full._dense['src'][0]+=1
    with pytest.raises(ValueError,match='integrity'):MappedHistory(source,cfg)


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_exact_scores_samples_and_commit_vs_prefix_replay(paired_cache,tmp_path,monkeypatch,dataset):
    source,frozen=source_with_test(paired_cache,dataset);source.open_test(frozen)
    cfg=config_for(dataset,tmp_path/'B','B',6);nodes=source.nodes();device=torch.device('cpu')
    model=build(source,cfg,device,nodes)
    state={k:v.clone() for k,v in model.state_dict().items()}
    replay(model,source,cfg,('train','val'))
    with patch.dict('os.environ',MSTC_HISTORY_DENSE='0'):
        original=golden().MappedHistory(source,cfg)
    tracker=HistoryCategories();tracker.replay(source,cfg)
    candidate_traces=[];neighbor_traces=[]
    prepare=model.candidate_sampler.prepare_batch
    loader_type=type(model.encoder.neighbor_loader);sample=loader_type.__call__
    def traced_prepare(*args,**kwargs):
        c,pending=prepare(*args,**kwargs)
        candidate_traces.append({k:getattr(c,k).clone() for k in ('edge_index','mask','x_src','x_dst')})
        return c,pending
    def traced_sample(self,*args,**kwargs):
        result=sample(self,*args,**kwargs)
        neighbor_traces.append({k:v.clone() for k,v in result.items()})
        return result
    with patch.object(model.candidate_sampler,'prepare_batch',side_effect=traced_prepare),patch.object(loader_type,'__call__',new=traced_sample):
        old=list(score_batches(model,source,cfg,'test',original,device,tracker))
    old_candidates=candidate_traces[:];old_neighbors=neighbor_traces[:]
    candidate_traces.clear();neighbor_traces.clear()
    history=model.encoder.history_state_dict()
    catalogue={n:{k:({side:x.numpy().tobytes() for side,x in v.items()} if k=='features' else v) for k,v in e.items()} for n,e in model.candidate_sampler.nodes.items()}
    replay(model,source,cfg,('train','val'))
    tracker=HistoryCategories();tracker.replay(source,cfg)
    with patch.object(model.candidate_sampler,'prepare_batch',side_effect=traced_prepare),patch.object(loader_type,'__call__',new=traced_sample):
        new=list(score_batches(model,source,cfg,'test',MappedHistory(source,cfg),device,tracker))
    assert old==new
    for before,after in ((old_candidates,candidate_traces),(old_neighbors,neighbor_traces)):
        assert len(before)==len(after)
        for x,y in zip(before,after):
            assert x.keys()==y.keys()
            assert all(torch.equal(x[k],y[k]) for k in x)
    def check(a,b):
        assert a.keys()==b.keys()
        for key in a:
            if isinstance(a[key],dict):check(a[key],b[key])
            elif isinstance(a[key],torch.Tensor):assert torch.equal(a[key],b[key]),key
            else:assert a[key]==b[key]
    check(history,model.encoder.history_state_dict())
    # Direct prefix commits must produce the same graph and candidate state.
    replay(model,source,cfg,('train','val','test'))
    check(history,model.encoder.history_state_dict())
    assert catalogue=={n:{k:({side:x.numpy().tobytes() for side,x in v.items()} if k=='features' else v) for k,v in e.items()} for n,e in model.candidate_sampler.nodes.items()}
    assert all(torch.equal(state[k],v) for k,v in model.state_dict().items())
    # Both LOO and TEST calibration, self-loop multiplicity and strict threshold.
    refs=[r for chunk in old for r in chunk]
    cal=DualViewCalibrator(min_triplet_samples=2,min_type_pair_samples=3).fit(refs)
    assert list(cal.iter_combined(refs,validation=True))==list(cal.iter_combined([r for chunk in new for r in chunk],validation=True))
    a,b=TopNodes(),TopNodes()
    for target,records in ((a,refs),(b,[r for chunk in new for r in chunk])):
        for r in cal.iter_combined(records):target.add(r['srcnode'],r['dstnode'],r['score_type_calibrated'])
    assert a.scores()==b.scores()
