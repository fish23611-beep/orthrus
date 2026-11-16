"""Strict cache differential, complete-prefix identity and failure semantics."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT)]
from mstc.rcd_sampler import RelationCandidateSampler
from mstc.candidate_cache import ExactCandidateCache,PREFIX_ROOT,batch_fingerprint,next_prefix
from p521_support import canonical_candidates,catalogue_state,digest,rng_state
from tests.test_p5_21_long_history import data,batches
from benchmark_stage2 import frozen


@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(1)


def attach(sampler,path,capacity=1024**3,identity=None):
    cache=ExactCandidateCache(path,identity or dict(dataset='synthetic',seed=0),capacity)
    sampler._candidate_cache=cache
    return cache


@pytest.mark.parametrize('native',[False,True])
def test_miss_hit_full_stream_bytewise(tmp_path,monkeypatch,native):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native' if native else 'python')
    monkeypatch.setenv('MSTC_RCD_CATALOGUE','1')
    reference=frozen('rcd_sampler').RelationCandidateSampler(0)
    new=RelationCandidateSampler(0);cache=attach(new,tmp_path)
    inputs=list(batches(data(640),64));expected=[]
    initial=digest(rng_state())
    for b in inputs:
        a,pa=reference.prepare_batch(b,4);c,pc=new.prepare_batch(b,4)
        assert digest(canonical_candidates(a))==digest(canonical_candidates(c))
        reference.commit_prepared(pa);new.commit_prepared(pc)
        assert digest(catalogue_state(reference))==digest(catalogue_state(new))
        new.verify_native_catalogue();expected.append(digest(canonical_candidates(c)))
    assert cache.stats['writes']==len(inputs) and cache.stats['hits']==0
    new.reset_state()
    for b,wanted in zip(inputs,expected):
        c,pc=new.prepare_batch(b,4);assert digest(canonical_candidates(c))==wanted
        new.commit_prepared(pc);new.verify_native_catalogue()
    assert cache.stats['hits']==len(inputs)
    assert digest(rng_state())==initial


def test_aborted_prepare_does_not_publish_or_advance_prefix(tmp_path,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native');monkeypatch.setenv('MSTC_RCD_CATALOGUE','1')
    new=RelationCandidateSampler(0);cache=attach(new,tmp_path);b=next(batches(data(64),64))
    before=digest(catalogue_state(new));candidate,pending=new.prepare_batch(b,4)
    assert not list(cache.root.glob('*/*.json')) and new._cache_prefix==PREFIX_ROOT
    new.abort_prepared();assert digest(catalogue_state(new))==before
    other,pending=new.prepare_batch(b,4)
    assert digest(canonical_candidates(candidate))==digest(canonical_candidates(other))
    new.commit_prepared(pending)
    assert cache.stats['writes']==1 and new._cache_prefix!=PREFIX_ROOT


def test_observe_replay_and_prepare_prefixes_match(tmp_path):
    a,b=RelationCandidateSampler(),RelationCandidateSampler();ca=attach(a,tmp_path);cb=attach(b,tmp_path)
    for batch in batches(data(128),64):
        c,pending=a.prepare_batch(batch,4);a.commit_prepared(pending);b.observe_batch(batch)
        assert a._cache_prefix==b._cache_prefix
        assert digest(catalogue_state(a))==digest(catalogue_state(b))


def test_complete_prefix_inputs_config_seed_and_k_invalidate(tmp_path):
    b=next(batches(data(64),64));cache=ExactCandidateCache(tmp_path,dict(config_sha256='A'))
    session,following=cache.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',0);session.commit()
    same,_=cache.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',0);assert same.loaded is not None
    assert cache.begin(following,b,4,'rcd_sampler_v1',0)[0].loaded is None
    assert cache.begin(PREFIX_ROOT,b,3,'rcd_sampler_v1',0)[0].loaded is None
    assert cache.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',1)[0].loaded is None
    for field in ('x_src','x_dst','t','global_event_index','src_type','dst_type','edge_type','edge_index'):
        changed=b.clone();getattr(changed,field).reshape(-1)[0]+=1
        assert batch_fingerprint(changed)!=batch_fingerprint(b)
        assert cache.begin(PREFIX_ROOT,changed,4,'rcd_sampler_v1',0)[0].loaded is None
    other=ExactCandidateCache(tmp_path,dict(config_sha256='B'))
    assert other.namespace!=cache.namespace and other.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',0)[0].loaded is None


def test_corruption_and_capacity_fall_back_to_exact_path(tmp_path):
    b=next(batches(data(64),64));a=RelationCandidateSampler();cache=attach(a,tmp_path)
    result,pending=a.prepare_batch(b,4);a.commit_prepared(pending)
    body=next(cache.root.glob('*/*.npy'));body.write_bytes(b'corrupt')
    a.reset_state();actual,pending=a.prepare_batch(b,4)
    assert digest(canonical_candidates(result))==digest(canonical_candidates(actual))
    assert cache.stats['invalid']==1;a.commit_prepared(pending)
    limited=RelationCandidateSampler();small=attach(limited,tmp_path/'small',0)
    actual,pending=limited.prepare_batch(b,4);limited.commit_prepared(pending)
    assert digest(canonical_candidates(result))==digest(canonical_candidates(actual))
    assert small.stats['capacity_fallback']==1 and small.stats['writes']==0


def test_custom_rank_and_universe_audit_bypass_cache(tmp_path):
    a=RelationCandidateSampler();cache=attach(a,tmp_path);a._rank=lambda eid,node:b'tie'
    b=next(batches(data(64),64));actual,pending=a.prepare_batch(b,4);a.commit_prepared(pending)
    assert cache.stats['writes']==cache.stats['hits']==0
    assert a._cache_prefix!=PREFIX_ROOT


def test_payload_capacity_covers_all_namespaces(tmp_path):
    b=next(batches(data(64),64))
    first=ExactCandidateCache(tmp_path,dict(config='one'),5000)
    session,_=first.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',0);session.commit()
    assert first.stats['writes']==1
    second=ExactCandidateCache(tmp_path,dict(config='two'),5000)
    session,_=second.begin(PREFIX_ROOT,b,4,'rcd_sampler_v1',0);session.commit()
    assert second.stats['capacity_fallback']==1


def test_failed_cache_prepare_rolls_back_native_transaction(tmp_path,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native');monkeypatch.setenv('MSTC_RCD_CATALOGUE','1')
    sampler=RelationCandidateSampler();cache=attach(sampler,tmp_path)
    def fail(*a,**kw):
        sampler._catalogue_module.catalogue_add(sampler._catalogue,999,0,123,1)
        raise RuntimeError('cache failure')
    monkeypatch.setattr(cache,'begin',fail)
    with pytest.raises(RuntimeError,match='cache failure'):sampler.prepare_batch(next(batches(data(64),64)),4)
    # The frozen native protocol deliberately keeps the transaction open
    # after rollback; prove the mutations are undone rather than changing it.
    assert sampler._catalogue_module.catalogue_stats(sampler._catalogue)['entries']==0
    sampler.verify_native_catalogue()
    assert not sampler.nodes and sampler._cache_prefix==PREFIX_ROOT


def test_cache_io_failure_preserves_committed_forward_state(tmp_path,monkeypatch):
    sampler=RelationCandidateSampler();cache=attach(sampler,tmp_path)
    b=next(batches(data(64),64));_,pending=sampler.prepare_batch(b,4)
    monkeypatch.setattr(cache,'store',lambda *a:(_ for _ in ()).throw(OSError('disk full')))
    sampler.commit_prepared(pending)
    assert sampler.last_key is not None and sampler._cache_prefix!=PREFIX_ROOT
    assert cache.stats['io_failures']==1
