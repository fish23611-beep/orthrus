"""与冻结P5-20直接对照；不使用正式GPU或真实TEST。"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import pytest
import torch
from torch_geometric.data import TemporalData

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from mstc.rcd_sampler import RelationCandidateSampler
from scripts.p521_support import BASE_COMMIT,catalogue_state,restore_catalogue,tree_errors,index_bytes,digest
from scripts.benchmark_p5_21_long_history import parser,device_guard


def reference():
    name='mstc._p521_frozen_reference'
    module=types.ModuleType(name);sys.modules[name]=module
    code=subprocess.check_output(['git','show',BASE_COMMIT+':src/mstc/rcd_sampler.py'],cwd=ROOT,text=True)
    exec(compile(code,'p520_frozen_rcd_sampler.py','exec'),module.__dict__)
    return module.RelationCandidateSampler


def data(n=2048):
    generator=torch.Generator().manual_seed(521)
    src=torch.randint(0,128,(n,),generator=generator);dst=torch.randint(0,128,(n,),generator=generator)
    src[::3]=0;dst[::7]=1;dst[::11]=src[::11]
    rel=torch.randint(0,10,(n,),generator=generator)
    d=TemporalData(src=src,dst=dst,t=torch.arange(n)//8,src_type=src%3,dst_type=dst%3,
        global_event_index=torch.arange(n),edge_type=torch.nn.functional.one_hot(rel,10).float(),
        x_src=src[:,None].float().expand(-1,4).clone(),x_dst=dst[:,None].float().expand(-1,4).clone())
    return d


def batches(d,size):
    for left in range(0,d.num_events,size):
        b=d[left:left+size];b.edge_index=torch.stack((b.src,b.dst));yield b


def check_index(s):
    expected={};roles={}
    for role,pool in s.pools.items():
        for node in pool:
            key=(role,s.activity_bucket(s.nodes[node]['count']))
            expected.setdefault(key,set()).add(node);roles.setdefault(node,set()).add(role)
    actual={k:v for k,v in s._activity_pools.items() if v}
    assert expected==actual and roles==s._roles_by_node
    for role,bucket in actual:assert bucket in s._active_buckets[role]


@pytest.mark.parametrize('k',[1,4,32])
@pytest.mark.parametrize('size',[16,512])
@pytest.mark.parametrize('rank_ties',[False,True])
def test_incremental_exact_visible_prefix_and_rollback(k,size,rank_ties):
    old,new=reference()(17),RelationCandidateSampler(17)
    if rank_ties:old._rank=new._rank=lambda eid,node:b'tie'
    for i,b in enumerate(batches(data(),size)):
        before=digest(dict(canonical=catalogue_state(new),index=new._activity_pools,active=new._active_buckets,roles=new._roles_by_node))
        a,pa=old.prepare_batch(b,k);b_out,pb=new.prepare_batch(b,k)
        assert before==digest(dict(canonical=catalogue_state(new),index=new._activity_pools,active=new._active_buckets,roles=new._roles_by_node))
        for field in ('edge_index','mask','x_src','x_dst','reasons'):tree_errors(getattr(a,field),getattr(b_out,field))
        tree_errors({k:v for k,v in a.diagnostics.items() if k!='candidate_seconds'},
                    {k:v for k,v in b_out.diagnostics.items() if k!='candidate_seconds'})
        old.commit_prepared(pa);new.commit_prepared(pb)
        tree_errors(catalogue_state(old),catalogue_state(new));check_index(new)
        if i%7==0:
            restored=RelationCandidateSampler(17);restore_catalogue(restored,deepcopy(catalogue_state(new)))
            tree_errors(catalogue_state(restored),catalogue_state(new));check_index(restored)
    new.reset_state();assert not new.nodes and not new._activity_pools and not new._active_buckets and not new._roles_by_node


@pytest.mark.parametrize('size',[1,64,512])
def test_observe_replay_reset_and_serialization(size,tmp_path):
    old,new=reference()(0),RelationCandidateSampler(0)
    for b in batches(data(1024),size):old.observe_batch(b);new.observe_batch(b)
    tree_errors(catalogue_state(old),catalogue_state(new));check_index(new)
    path=tmp_path/'sampler.pt';torch.save(new,path)
    restored=torch.load(path,weights_only=False);tree_errors(catalogue_state(new),catalogue_state(restored));check_index(restored)
    # A next-epoch reset must remove every authoritative and derived entry.
    restored.reset_state();old.reset_state()
    b=next(batches(data(512),512))
    tree_errors(old.sample_batch(b,4).edge_index,restored.sample_batch(b,4).edge_index)
    check_index(restored)


def test_streaming_blake2b_exact_for_ids_seeds_versions():
    for seed in (0,17):
        sampler=RelationCandidateSampler(seed)
        for eid in (0,2,2**63-1):
            for node in range(500):
                expected=hashlib.blake2b(f'{sampler.version}|{seed}|{eid}|{node}'.encode(),digest_size=16).digest()
                assert sampler._rank(eid,node)==expected
    deepcopy(sampler)  # hash objects must never enter sampler state


def test_gpu_busy_refuses_before_cuda_initialization(tmp_path):
    args=parser().parse_args(['--repo',str(ROOT),'--dataset','THEIA_E3','--output',str(tmp_path/'out'),'--device','cuda','--physical-gpu-id','0'])
    with patch.dict(os.environ,dict(GPU_EXECUTION_AUTHORIZATION='1',CUDA_VISIBLE_DEVICES='0')), \
         patch('subprocess.check_output',return_value='2149724\n'),patch('torch.cuda.init',side_effect=AssertionError('CUDA touched')):
        with pytest.raises(RuntimeError,match='GPU 被占用'):device_guard(args)
    assert not (tmp_path/'out').exists()


def test_compact_catalogue_preserves_every_value_and_future_candidates():
    from scripts.p521_support import pack_catalogue,unpack_catalogue
    sampler=RelationCandidateSampler(0)
    d=data(1024);bs=list(batches(d,512));sampler.observe_batch(bs[0])
    state=catalogue_state(sampler);packed=pack_catalogue(state);restored=unpack_catalogue(packed)
    tree_errors(state,restored)
    old=reference()(0);new=RelationCandidateSampler(0)
    restore_catalogue(old,deepcopy(state));restore_catalogue(new,restored)
    a,pa=old.prepare_batch(bs[1],4);b,pb=new.prepare_batch(bs[1],4)
    tree_errors(a.edge_index,b.edge_index);tree_errors(a.x_src,b.x_src);tree_errors(a.x_dst,b.x_dst)
    old.commit_prepared(pa);new.commit_prepared(pb);tree_errors(catalogue_state(old),catalogue_state(new))


def test_cpu_resource_lock_prevents_overlapping_validation(tmp_path):
    from scripts.p521_resource_guard import acquire_validation_lock
    path=tmp_path/'private.lock'
    first=acquire_validation_lock(path=path)
    with pytest.raises(RuntimeError,match='拒绝并发'):acquire_validation_lock(path=path)
    first.close();second=acquire_validation_lock(path=path);second.close()
