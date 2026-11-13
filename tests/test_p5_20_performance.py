"""P5-20: compare actual optimized paths against the immutable P5-19 source."""
from copy import deepcopy
import subprocess
import sys
import types
from unittest.mock import patch

import pytest
import torch

from test_p5_18_rcd_realdata import cache, cpu_only
from test_p5_19_paired import paired_cache, ROOT
from mstc.paired_data import PairedWindowSource, MappedHistory
from mstc.paired_experiment import build, config_for, seed_all
from mstc.rcd_sampler import RelationCandidateSampler

BASE = 'ac6c1c98e9f6a22e05afcbf690031a4221f54316'


def reference(filename):
    name = 'mstc._p520_reference_' + filename
    module = types.ModuleType(name)
    sys.modules[name] = module
    code = subprocess.check_output(['git','show',f'{BASE}:src/mstc/{filename}.py'],cwd=ROOT,text=True)
    exec(compile(code,filename+'.py','exec'),module.__dict__)
    return module


@pytest.mark.parametrize('k',[1,4,32])
@pytest.mark.parametrize('rank_ties',[False,True])
def test_bucket_index_long_stream_roles_counts_ties_and_transactions(k,rank_ties):
    from torch_geometric.data import TemporalData
    generator=torch.Generator().manual_seed(73)
    n=2048
    src=torch.randint(0,128,(n,),generator=generator)
    dst=torch.randint(0,128,(n,),generator=generator)
    # High activity nodes, new roles, same-time positives, and self loops.
    src[::3]=0;dst[::7]=1;dst[::13]=src[::13]
    rel=torch.randint(0,10,(n,),generator=generator)
    data=TemporalData(src=src,dst=dst,t=torch.arange(n)//8,
        src_type=src%3,dst_type=dst%3,global_event_index=torch.arange(n),
        edge_type=torch.nn.functional.one_hot(rel,10).float(),
        x_src=src[:,None].float().expand(-1,4).clone(),
        x_dst=dst[:,None].float().expand(-1,4).clone())
    old=reference('rcd_sampler').RelationCandidateSampler(17)
    new=RelationCandidateSampler(17)
    if rank_ties:
        old._rank=lambda eid,node:b'equal'
        new._rank=lambda eid,node:b'equal'
    for left in range(0,n,64):
        batch=data[left:left+64];batch.edge_index=torch.stack((batch.src,batch.dst))
        before={node:entry['count'] for node,entry in new.nodes.items()}
        a,pa=old.prepare_batch(batch,k);b,pb=new.prepare_batch(batch,k)
        assert before=={node:entry['count'] for node,entry in new.nodes.items()}
        for field in ('edge_index','mask','x_src','x_dst'):assert torch.equal(getattr(a,field),getattr(b,field))
        assert a.reasons==b.reasons
        assert {key:value for key,value in a.diagnostics.items() if key!='candidate_seconds'}=={
            key:value for key,value in b.diagnostics.items() if key!='candidate_seconds'}
        old.commit_prepared(pa);new.commit_prepared(pb)
        assert old.pools==new.pools
        assert {node:entry['count'] for node,entry in old.nodes.items()}=={node:entry['count'] for node,entry in new.nodes.items()}


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_static_cache_exact_and_bounded_with_independent_return(paired_cache,tmp_path,dataset):
    source=PairedWindowSource(dataset,paired_cache(dataset))
    cfg=config_for(dataset,tmp_path,'B',6)
    old=reference('paired_data').MappedHistory(source,cfg)
    new=MappedHistory(source,cfg)
    for offset in range(10):
        ids=torch.tensor([53,1,53,14,2,70])+offset
        for field in ('src','dst','t','x_src','x_dst','edge_type','msg'):
            expected=old.get_event_values(field,ids)
            actual=new.get_event_values(field,ids)
            assert torch.equal(expected,actual)
            actual.zero_()
            assert torch.equal(expected,new.get_event_values(field,ids))
        assert len(new._row_cache)<=4
        assert new._row_cache_bytes<=new._row_cache_limit
    for ids in (torch.tensor([-1]),torch.tensor([999]),torch.empty(0,dtype=torch.long)):
        with pytest.raises(ValueError):new.get_event_values('src',ids)


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
@pytest.mark.parametrize('name',['A','B'])
def test_full_train_step_bitwise_reference(paired_cache,tmp_path,dataset,name):
    source=PairedWindowSource(dataset,paired_cache(dataset)); nodes=source.nodes()
    cfg=config_for(dataset,tmp_path,name,6); cfg.detection.gnn_training.encoder.batch_size=16
    old_encoder=reference('multiscale_encoder').MultiScaleOrthrusEncoder
    old_sampler=reference('rcd_sampler').RelationCandidateSampler
    with patch('factory.MultiScaleOrthrusEncoder',old_encoder):
        old=build(source,cfg,torch.device('cpu'),nodes)
    if name=='B':old.candidate_sampler=old_sampler(0)
    new=build(source,cfg,torch.device('cpu'),nodes)
    for key,value in old.state_dict().items(): assert torch.equal(value,new.state_dict()[key])
    old_full=reference('paired_data').MappedHistory(source,cfg); new_full=MappedHistory(source,cfg)
    optimizers=[torch.optim.Adam(m.parameters(),lr=1e-5,weight_decay=1e-5) for m in (old,new)]
    for batch in source.batches('train',cfg):
        if name=='B':
            ca,pa=old.candidate_sampler.prepare_batch(batch,4)
            cb,pb=new.candidate_sampler.prepare_batch(batch,4)
            for field in ('edge_index','mask','x_src','x_dst'): assert torch.equal(getattr(ca,field),getattr(cb,field))
            assert ca.reasons==cb.reasons
            for key in ca.diagnostics:
                if key!='candidate_seconds':assert ca.diagnostics[key]==cb.diagnostics[key]
        results=[]
        for m,full,opt in zip((old,new),(old_full,new_full),optimizers):
            seed_all(int(batch.global_event_index[0]),torch.device('cpu'))
            m.train();opt.zero_grad(set_to_none=True)
            out=m(batch.clone(),full);out['loss'].backward();opt.step();results.append(out)
        for key in ('loss','loss_type')+ (('loss_rcd',) if name=='B' else ()):
            assert torch.equal(results[0][key],results[1][key])
        for (ka,a),(kb,b) in zip(old.named_parameters(),new.named_parameters()):
            assert ka==kb and torch.equal(a,b)
            assert (a.grad is None and b.grad is None) or torch.equal(a.grad,b.grad)
        def equal(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:equal(a[key],b[key])
            elif isinstance(a,torch.Tensor):assert torch.equal(a,b)
            else:assert a==b
        equal(old.encoder.history_state_dict(),new.encoder.history_state_dict())
