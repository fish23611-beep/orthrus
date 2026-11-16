"""Large catalogue transactions avoid copying full node tables/activity sets."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from mstc.delta_set import DeltaSet
from mstc.rcd_sampler import RelationCandidateSampler
from stage3_common import reference_sampler
from p521_support import canonical_candidates,catalogue_state,digest
from tests.test_p5_21_long_history import data,batches


def test_delta_set_cancel_and_commit():
    base={1,2,3};d=DeltaSet(base);d.add(4);d.remove(2);d.add(2);d.discard(1);d.add(4)
    assert set(d)=={2,3,4} and len(d)==3 and base=={1,2,3}
    d.commit_into(base);assert base==set(d)=={2,3,4} and isinstance(base,set)
    with pytest.raises(KeyError):d.remove(100)


@pytest.mark.parametrize('size',[1,64,512])
def test_catalogue_state_before_abort_commit_and_reset(monkeypatch,size):
    torch.set_num_threads(1);monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native')
    monkeypatch.setenv('MSTC_RCD_CATALOGUE','1');monkeypatch.setenv('MSTC_RCD_DELTA_STATE','1')
    old=reference_sampler()(0);new=RelationCandidateSampler(0)
    for b in batches(data(640),size):
        before=digest(catalogue_state(new));a,pa=old.prepare_batch(b,4);c,pc=new.prepare_batch(b,4)
        assert digest(catalogue_state(new))==before
        assert digest(canonical_candidates(a))==digest(canonical_candidates(c))
        prepared=digest(catalogue_state(pc));new.abort_prepared()
        assert digest(catalogue_state(new))==before
        c,pc=new.prepare_batch(b,4);assert digest(catalogue_state(pc))==prepared
        old.commit_prepared(pa);new.commit_prepared(pc)
        assert digest(catalogue_state(old))==digest(catalogue_state(new))==digest(catalogue_state(pc))
        assert all(isinstance(x,set) for x in new.pools.values())
        assert all(isinstance(x,set) for x in new._activity_pools.values())
        new.verify_native_catalogue()
    new.reset_state();assert not new.nodes and not new.pools
