"""Frozen 2195f9e oracle; CPU only, no real TEST or formal output access."""
from copy import deepcopy
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from mstc.rcd_sampler import RelationCandidateSampler
from scripts.p521_support import (canonical_candidates, catalogue_state, restore_catalogue,
                                 rng_state, tree_errors)
from tests.test_p5_21_long_history import data, batches, check_index

FROZEN = '2195f9e'


def frozen_sampler():
    name = 'mstc._e3b_frozen_reference'
    module = types.ModuleType(name)
    sys.modules[name] = module
    code = subprocess.check_output(['git', 'show', FROZEN + ':src/mstc/rcd_sampler.py'],
                                   cwd=ROOT, text=True)
    exec(compile(code, 'e3b_frozen_rcd_sampler.py', 'exec'), module.__dict__)
    return module.RelationCandidateSampler


def complete_state(sampler):
    return dict(catalogue=catalogue_state(sampler),
                activity=sampler._activity_pools, active=sampler._active_buckets,
                roles=sampler._roles_by_node)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize('size', [1, 64, 512])
@pytest.mark.parametrize('k', [1, 4, 32])
def test_frozen_differential_and_transaction_rollback(size, k):
    old, new = frozen_sampler()(17), RelationCandidateSampler(17)
    for b in batches(data(640), size):
        before = deepcopy(complete_state(new))
        rng_before = rng_state()
        a, pa = old.prepare_batch(b, k)
        tree_errors(rng_before, rng_state())
        c, pc = new.prepare_batch(b, k)
        tree_errors(rng_before, rng_state())
        tree_errors(before, complete_state(new))
        tree_errors(canonical_candidates(a), canonical_candidates(c))
        tree_errors(complete_state(pa), complete_state(pc))
        old.commit_prepared(pa)
        new.commit_prepared(pc)
        tree_errors(complete_state(old), complete_state(new))
        check_index(new)


def test_tied_custom_rank_and_restore_reset():
    old, new = frozen_sampler()(0), RelationCandidateSampler(0)
    old._rank = new._rank = lambda eid, node: b'tie'
    for b in batches(data(640), 64):
        a, pa = old.prepare_batch(b, 4)
        c, pc = new.prepare_batch(b, 4)
        tree_errors(canonical_candidates(a), canonical_candidates(c))
        old.commit_prepared(pa)
        new.commit_prepared(pc)
    restored = RelationCandidateSampler(0)
    restore_catalogue(restored, deepcopy(catalogue_state(new)))
    tree_errors(catalogue_state(new), catalogue_state(restored))
    check_index(restored)
    restored.reset_state()
    assert not restored.nodes and not restored._activity_pools


def native():
    if os.environ.get('MSTC_RCD_SAMPLER_BACKEND') == 'native':
        return importlib.import_module('mstc._rcd_native')
    return pytest.importorskip('mstc._rcd_native', reason='explicit native build required')


@pytest.mark.parametrize('length', [0, 1, 100, 107, 108, 109, 127, 128, 129, 255, 256, 300])
def test_native_blake2b_payload_and_signed_64bit_ids(length):
    mod = native()
    prefix = b'x' * length
    nodes = [-2**63, -2**53-1, -1, 0, 1, 2**53+1, 2**63-1]
    expected = [hashlib.blake2b(prefix + str(n).encode(), digest_size=16).digest() for n in nodes]
    assert mod.rank_many(prefix, nodes) == expected


def test_native_topk_tie_break_and_no_approximation():
    mod = native()
    values = [(b'\x00' * 16, n) for n in (2**63-1, -1, -2**63, 0, 2**53+1)]
    values += [(b'\x01' * 16, 2), (b'\xff' * 16, -3)]
    for k in (1, 4, 20):
        assert mod.topk(values, k) == sorted(values)[:k]


def test_native_enumeration_digest_order_visibility_and_relations():
    mod = native()
    original = mod.select
    old, new = frozen_sampler()(-2**63), RelationCandidateSampler(-2**63)
    # IDs above 2**53 must never pass through double or narrower integer types.
    d = data(1024)
    d.src = d.src + 2**53 + 7
    d.dst = d.dst + 2**53 + 7
    old_rank = old._rank
    old_stream, new_stream = hashlib.sha256(), hashlib.sha256()
    counts = [0, 0]
    def record(stream, node, rank):
        stream.update(node.to_bytes(8, 'little', signed=True))
        stream.update(rank)
    def oracle(eid, node):
        rank = old_rank(eid, node)
        record(old_stream, node, rank)
        counts[0] += 1
        return rank
    old._rank = oracle
    def select(*args):
        prefix = args[0]
        def audit(node, rank):
            assert rank == hashlib.blake2b(prefix + str(node).encode(), digest_size=16).digest()
            record(new_stream, node, rank)
            counts[1] += 1
        return original(*args, audit)
    with patch.object(mod, 'select', select), patch.dict(os.environ, MSTC_RCD_SAMPLER_BACKEND='native'):
        for b in batches(d, 64):
            a, pa = old.prepare_batch(b, 4)
            c, pc = new.prepare_batch(b, 4)
            tree_errors(canonical_candidates(a), canonical_candidates(c))
            tree_errors(complete_state(pa), complete_state(pc))
            old.commit_prepared(pa)
            new.commit_prepared(pc)
    assert counts[0] == counts[1] and counts[0] > 0
    assert old_stream.digest() == new_stream.digest()


def test_cpu_loss_gradients_adam_and_checkpoint_epoch_continuation(tmp_path):
    native()
    from scripts.smoke_mstc_rcd_cpu import configuration, synthetic_data, batch, model_for, replay
    from scripts.p521_support import restore_rng
    from data_utils import save_training_checkpoint, load_training_checkpoint
    with patch('config._resolve_ground_truth_dir', return_value=str(tmp_path/'unused_labels')+'/'):
        cfg = configuration(tmp_path)
    d = synthetic_data()
    torch.manual_seed(17)
    old = model_for(d, cfg)
    old.candidate_sampler = frozen_sampler()(cfg.rcd.seed)
    opt_old = torch.optim.Adam(old.parameters(), lr=1e-3)
    replay(old, d, end=24)
    for left in (24, 28):
        opt_old.zero_grad(set_to_none=True)
        loss = old(batch(d,left,left+4),d)['loss']
        loss.backward();opt_old.step()
    (tmp_path/'checkpoint').mkdir()
    save_training_checkpoint(old,opt_old,3,str(tmp_path/'checkpoint'),cfg=cfg)
    new = model_for(d,cfg)
    opt_new = torch.optim.Adam(new.parameters(),lr=1e-3)
    receipt=load_training_checkpoint(new,str(tmp_path/'checkpoint/checkpoint.pt'),
                                    optimizer=opt_new,cfg=cfg,restore_rng=True)
    assert receipt['complete'] and receipt['epoch']==3
    tree_errors(old.state_dict(),new.state_dict())
    tree_errors(opt_old.state_dict(),opt_new.state_dict())
    # Match the actual TRAIN epoch boundary: reset catalogue/history; no replay.
    old.reset_state();new.reset_state()
    valid_steps=0
    for left in range(0,36,4):
        before=rng_state()
        traces=[]
        for model,opt,backend in ((old,opt_old,'python'),(new,opt_new,'native')):
            restore_rng(before)
            model.train();opt.zero_grad(set_to_none=True)
            with patch.dict(os.environ,MSTC_RCD_SAMPLER_BACKEND=backend):
                out=model(batch(d,left,left+4),d)
            out['loss'].backward()
            grads={n:None if p.grad is None else p.grad.detach().clone()
                   for n,p in model.named_parameters()}
            opt.step()
            traces.append(dict(loss={k:out[k].detach().clone() for k in ('loss','loss_type','loss_rcd')},
                gradients=grads,parameters=deepcopy(model.state_dict()),adam=deepcopy(opt.state_dict()),
                rng=rng_state(),history=deepcopy(model.encoder.history_state_dict()),
                catalogue=deepcopy(catalogue_state(model.candidate_sampler))))
        tree_errors(traces[0],traces[1])
        valid_steps += int(old.last_rcd_diagnostics['effective_negative_count']>0)
    assert valid_steps>0


def test_real_resume_probe_refuses_busy_gpu_before_allocating_or_writing(tmp_path):
    from scripts.verify_e3b_sampler_resume import main
    argv=['verify_e3b_sampler_resume.py','--repo',str(ROOT),'--checkpoint',str(tmp_path/'unused.pt'),
          '--expected-epoch','3','--physical-gpu-id','0','--output',str(tmp_path/'probe')]
    with patch.object(sys,'argv',argv), \
         patch.dict(os.environ,GPU_EXECUTION_AUTHORIZATION='1',CUDA_VISIBLE_DEVICES='0'), \
         patch('subprocess.check_output',return_value='2531969\n'), \
         patch('torch.cuda.init',side_effect=AssertionError('CUDA touched')):
        with pytest.raises(RuntimeError,match='GPU 被占用'):
            main()
    assert not (tmp_path/'probe').exists()


def test_label_and_test_file_access_is_rejected():
    from scripts.probe_e3b_sampler_batches import no_labels
    for event,path in [('open','/x/Ground_Truth/labels.csv'),('open','/x/test/graph_10'),
                       ('os.scandir','/x/test')]:
        with pytest.raises(PermissionError):no_labels(event,(path,))
    no_labels('open',('/x/train/graph_2',))


def test_default_python_backend_does_not_load_extension():
    with patch.dict(os.environ,MSTC_RCD_SAMPLER_BACKEND='python'), \
         patch('mstc.native_sampler._extension',side_effect=AssertionError('native import')):
        RelationCandidateSampler().sample_batch(next(batches(data(1),1)),4)
