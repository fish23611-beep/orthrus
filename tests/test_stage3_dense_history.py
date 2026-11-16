"""Dense raw storage keeps original parsing, ownership and causal ID bounds."""
from pathlib import Path
import sys
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from test_p5_19_paired import paired_cache
from test_p5_18_rcd_realdata import cache,cpu_only
from mstc.paired_data import PairedWindowSource,MappedHistory
from mstc.paired_experiment import config_for
from stage3_common import frozen


@pytest.fixture(autouse=True)
def config(monkeypatch):
    import config
    monkeypatch.setattr(config,'_resolve_ground_truth_dir',lambda:'/tmp/unused_labels/')
    torch.set_num_threads(1)


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_dense_fields_ownership_and_bounds(paired_cache,tmp_path,monkeypatch,dataset):
    source=PairedWindowSource(dataset,paired_cache(dataset));cfg=config_for(dataset,tmp_path,'B',6)
    old=frozen('paired_data').MappedHistory(source,cfg)
    monkeypatch.setenv('MSTC_HISTORY_DENSE','1');new=MappedHistory(source,cfg)
    assert new.dense_receipt['enabled']
    for offset in range(10):
        ids=torch.tensor([53,1,53,14,2,70])+offset
        for field in ('src','dst','t','msg','x_src','x_dst','edge_type','src_type','local_event_index'):
            left=old.get_event_values(field,ids);right=new.get_event_values(field,ids)
            assert torch.equal(left.reshape(-1).view(torch.uint8),right.reshape(-1).view(torch.uint8))
            right.zero_();assert torch.equal(left,new.get_event_values(field,ids))
    for ids in (torch.tensor([-1]),torch.tensor([999999]),torch.empty(0,dtype=torch.long)):
        with pytest.raises(ValueError):new.get_event_values('src',ids)
    reused=MappedHistory(source,cfg);assert reused._dense is new._dense


def test_capacity_fallback_and_future_gap(paired_cache,tmp_path,monkeypatch):
    source=PairedWindowSource('THEIA_E5',paired_cache('THEIA_E5'),max_events=16)
    cfg=config_for('THEIA_E5',tmp_path,'B',6)
    monkeypatch.setenv('MSTC_HISTORY_DENSE','1');monkeypatch.setenv('MSTC_HISTORY_DENSE_MAX_BYTES','0')
    limited=MappedHistory(source,cfg);assert limited._dense is None
    monkeypatch.setenv('MSTC_HISTORY_DENSE_MAX_BYTES',str(1024**3))
    new=MappedHistory(source,cfg)
    with pytest.raises(ValueError):new.get_event_values('src',torch.tensor([20]))
