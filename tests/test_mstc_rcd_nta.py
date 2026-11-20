"""Numeric, causal and run-level regression tests for the NTA treatment."""

from copy import deepcopy
import csv
import gzip
import math

import pytest
import torch
from torch.nn import functional as F
from yacs.config import CfgNode

from data_utils import load_training_checkpoint, save_training_checkpoint
from mstc import nta_experiment, paired_experiment
from mstc.nta_experiment import OVERLAY, freeze_profile, read_json, score_test_profile, verify_profiles
from mstc.node_tail import CausalNodeTail, aligned_event_score
from mstc.paired_evaluation import TopNodes
from scripts.smoke_mstc_rcd_cpu import batch, configuration, grad_norm, model_for, synthetic_data


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def tail(size=8):
    return CausalNodeTail(16, size, 5, 1., .25)


def test_single_event_loss_and_gradient():
    value = torch.tensor([2.], requires_grad=True)
    loss, stats = tail(4)(value, torch.tensor([[1], [2]]))
    expected = .25 * F.softplus(torch.tensor(4.)) / 4
    assert torch.equal(loss, expected)
    assert stats['weight'].tolist() == [.5, .5]
    loss.backward()
    torch.testing.assert_close(value.grad, torch.sigmoid(torch.tensor([4.])) / 4)


def test_empty_no_state_or_gradient_failure():
    value = torch.empty(0, requires_grad=True)
    state = tail()
    loss, stats = state(value, torch.empty((2, 0), dtype=torch.long))
    assert loss.item() == 0.
    assert state.counts is None and not stats['nodes'].numel()
    loss.backward()
    assert value.grad.numel() == 0


def test_incremental_top5_matches_official_with_self_loops_and_short_nodes():
    state, oracle = tail(), TopNodes()
    for endpoints, values in [
        ([(0, 1), (0, 0), (0, 3), (3, 0)], [0., 3., 5., 6.]),
        ([(0, 3), (0, 6), (0, 1), (2, 0), (2, 4)], [7., 8., 1., 2., 3.]),
    ]:
        for (s, d), value in zip(endpoints, values):
            oracle.add(s, d, value)
        _, stats = state(torch.tensor(values), torch.tensor(endpoints).T)
        for node, value in zip(stats['nodes'].tolist(), stats['top'].tolist()):
            assert value == pytest.approx(oracle.scores()[node])
    assert state.counts[6] == 1
    assert state.counts[0] == 9


def test_tail_stable_ties_and_no_gradient_into_history():
    state = tail()
    before = torch.ones(5, requires_grad=True)
    state(before, torch.tensor([[0] * 5, [1] * 5]))
    values = torch.tensor([1., .5, 2.], requires_grad=True)
    objective, _ = state(values, torch.tensor([[0] * 3, [1] * 3]))
    objective.backward()
    assert before.grad is None and state.tops.grad_fn is None
    assert values.grad[:2].tolist() == [0., 0.]
    assert values.grad[2] > 0


def test_per_node_mass_telescopes_across_batch_sizes_and_activity():
    state = tail()
    total = torch.zeros(16)
    for endpoints in [((0,), (1,)), ((0, 0, 0), (2, 2, 3)), ((0, 0), (2, 4))]:
        _, stats = state(torch.ones(len(endpoints[0])), torch.tensor(endpoints))
        total[stats['nodes']] += stats['weight']
    counts = state.counts.float()
    torch.testing.assert_close(total, counts / (counts + 1))
    assert total[1] == .5
    assert total[0] < 2 * total[1]
    assert total[0] > total[2] > total[4]


def test_candidate_effective_count_and_nonfinite_fallback():
    ce = torch.tensor([1., 2., 3., 4., 5.], requires_grad=True)
    pos = torch.tensor([0., 0., 0., float('nan'), 0.], requires_grad=True)
    neg = torch.tensor([[1., float('nan')], [1., 1.], [1., 4.], [1., 1.], [1., 4.]], requires_grad=True)
    mask = torch.tensor([[True, True], [True, True], [True, True], [True, True], [False, False]])
    warm = torch.tensor([True, True, False, True, True])
    score, evidence, count = aligned_event_score(ce, pos, neg, mask, warm, .2, .1)
    assert count.tolist() == [1, 2, 0, 0, 0]
    assert evidence[0] == evidence[1]
    torch.testing.assert_close(score[2:], ce[2:])
    score.sum().backward()
    assert torch.isfinite(neg.grad).all() and torch.isfinite(pos.grad).all()
    assert neg.grad[0, 0] > 0 and pos.grad[0] < 0
    assert neg.grad[0, 1] == 0 and neg.grad[2:].count_nonzero() == 0
    assert ce.grad.tolist() == [1.] * 5


def treatment(tmp_path, *, dropout=0.):
    base = configuration(tmp_path)
    base.detection.gnn_training.encoder.graph_attention.dropout = dropout
    nta = base.clone()
    nta.nta = CfgNode.load_cfg(OVERLAY.read_text())
    nta.experiment_identity.semantics_version = nta.nta.version
    return base, nta


def test_model_gradient_paths_prefix_and_reset(tmp_path):
    _, cfg = treatment(tmp_path)
    model = model_for(data := synthetic_data(), cfg)
    first = batch(data, 0, 4)
    out = model(first, data, return_event_losses=True)
    expected = out['loss_joint'] + cfg.nta.node_tail.coefficient * out['loss_node_tail']
    torch.testing.assert_close(out['loss'], expected)
    out['loss_node_tail'].backward()
    assert grad_norm(model.encoder) > 0 and grad_norm(model.edge_decoder) > 0
    train_counts = model.node_tail.counts.clone()
    model.eval()
    scored = model(batch(data, 4, 8), data, inference=True)
    assert torch.equal(train_counts, model.node_tail.counts)
    assert scored['nta_candidate_count'].max() >= 1
    model.reset_state()
    assert not model.node_tail.counts.any()
    assert not model.candidate_sampler.nodes
    evaluated = model(first, data, inference=True)
    assert evaluated['nta_cold'].all()
    assert torch.equal(evaluated['score_nta'], evaluated['score_raw'])
    torch.testing.assert_close(evaluated['score_nta'], out['score_nta'])
    modified = deepcopy(data)
    modified.x_src[4:] += 10_000
    model.reset_state()
    result = model(batch(modified, 0, 4), modified, inference=True)
    torch.testing.assert_close(evaluated['score_nta'], result['score_nta'])


def test_baseline_scores_and_history_identical_with_optional_s1(tmp_path):
    base, cfg = treatment(tmp_path)
    data = synthetic_data()
    paired_experiment.seed_all(0, torch.device('cpu'))
    model = model_for(data, base)
    identity = model.checkpoint_identity()
    expected = []
    for start in range(0, 32, 4):
        expected.append(model(batch(data, start, start + 4), data, inference=True))
    model.reset_state()
    for start, old in zip(range(0, 32, 4), expected):
        new = model(batch(data, start, start + 4), data, inference=True, nta_scoring=cfg.nta.scoring)
        for field in ('score_raw', 'score_relation', 'loss_joint', 'candidate_ids', 'candidate_count'):
            torch.testing.assert_close(new[field], old[field], equal_nan=True, rtol=0., atol=0.)
    assert model.checkpoint_identity() == identity
    assert all(not name.startswith('node_tail') for name in model.state_dict())


def test_checkpoint_next_epoch_seed0_reproduces_exactly(tmp_path):
    base, cfg = treatment(tmp_path, dropout=.3)
    data = synthetic_data()
    device = torch.device('cpu')

    def init():
        paired_experiment.seed_all(0, device)
        model = model_for(data, cfg)
        return model, torch.optim.Adam(model.parameters())

    def epoch(model, adam):
        model.reset_state()
        model.train()
        for start in range(0, 24, 4):
            adam.zero_grad(set_to_none=True)
            model(batch(data, start, start + 4), data)['loss'].backward()
            adam.step()
        return paired_experiment.parameter_digests(model)

    model, adam = init()
    first = epoch(model, adam)
    save_training_checkpoint(model, adam, 1, str(tmp_path), cfg=cfg)
    expected = epoch(model, adam)
    restored, restored_adam = init()
    info = load_training_checkpoint(restored, str(tmp_path), optimizer=restored_adam, cfg=cfg, map_location='cpu')
    assert info['epoch'] == 1 and info['complete'] and restored.node_tail.counts is None
    assert paired_experiment.parameter_digests(restored) == first
    assert epoch(restored, restored_adam) == expected
    with pytest.raises(ValueError, match='identity'):
        load_training_checkpoint(model_for(data, base), str(tmp_path), map_location='cpu')


class SyntheticSource:
    dataset = 'THEIA_E3'
    active = [{'split': 'train', 'selected_events': 24}, {'split': 'val', 'selected_events': 12}]
    headers = [*active, {'split': 'test', 'events': 12}]

    def __init__(self, data):
        self.data = data
        self.test_allowed = False
        self.reads = []

    def identity(self):
        return {'fixture': True}

    def order_hash(self):
        return 'fixed'

    def batches(self, split, cfg):
        self.reads.append(split)
        assert split != 'test' or self.test_allowed
        start, stop = {'train': (0, 24), 'val': (24, 36), 'test': (36, 48)}[split]
        for index in range(start, stop, 4):
            yield batch(self.data, index, index + 4)


def test_normal_training_selection_freeze_and_score_export(tmp_path, monkeypatch):
    data = synthetic_data()
    source = SyntheticSource(data)
    _, cfg = treatment(tmp_path)
    cfg.detection.gnn_training.num_epochs = 2
    device, nodes = torch.device('cpu'), torch.arange(24)
    status = lambda **_: None

    def build_fixture(source, cfg, device, nodes):
        paired_experiment.seed_all(0, device)
        return model_for(data, cfg)

    monkeypatch.setattr(paired_experiment, 'build', build_fixture)
    monkeypatch.setattr(nta_experiment, 'build', build_fixture)
    monkeypatch.setattr(paired_experiment, 'MappedHistory', lambda *_: data)
    monkeypatch.setattr(nta_experiment, 'MappedHistory', lambda *_, **__: data)
    initial = paired_experiment.parameter_digests(build_fixture(source, cfg, device, nodes), True)
    trained = paired_experiment.train_model(
        source, tmp_path, 'M1', cfg, device, nodes, {'initial_shared_parameters': initial}, status
    )
    best = min(trained['epochs'], key=lambda r: (r['val_joint_loss'], r['epoch']))
    ref = trained['selection']['primary']
    assert ref == best['checkpoint'] and trained['complete']
    profile = freeze_profile(source, cfg, device, nodes, ref, cfg.nta.scoring,
                             tmp_path / 'normal', ('S0', 'S1'), status, audit=True)
    assert profile['val_events'] == 12
    s0 = read_json(tmp_path / 'normal/S0/node_threshold.json')
    s1 = read_json(tmp_path / 'normal/S1/node_threshold.json')
    assert s0['mode'] == 'S0' and s1['mode'] == 'S1'
    assert source.reads and set(source.reads) == {'train', 'val'}
    original = tmp_path / 'normal/normal_val_raw.npy'
    reused = freeze_profile(
        None, cfg, device, nodes, ref, cfg.nta.scoring, tmp_path / 'reused', ('S0', 'S1'), status,
        verified_val=(original, profile['raw_val_sha256']),
    )
    assert reused['normal_replay']['reused_frozen_normal_val']
    assert reused['modes'] == profile['modes']
    assert (tmp_path / 'reused/normal_val_raw.npy').read_bytes() == original.read_bytes()
    with pytest.raises(ValueError, match='SHA-256'):
        freeze_profile(None, cfg, device, nodes, ref, cfg.nta.scoring, tmp_path / 'invalid',
                       ('S0', 'S1'), status, verified_val=(original, '0' * 64))
    assert not (tmp_path / 'invalid/normal_val_raw.npy').exists()
    assert not (tmp_path / 'invalid/normal_val_raw.copying').exists()
    with pytest.raises(ValueError, match='full TEST'):
        verify_profiles({'stage': 'NORMAL_SMOKE_ONLY'}, tmp_path, source)
    source.test_allowed = True
    scores, counts, telemetry = score_test_profile(
        source, cfg, device, nodes, cfg.nta.scoring, tmp_path / 'normal', profile, tmp_path,
        {'S0': 'S0', 'S1': 'S1'}, status
    )
    assert telemetry['scored_events'] == 12
    assert scores['S0'].keys() == scores['S1'].keys() == counts.keys()
    for mode in ('S0', 'S1'):
        with gzip.open(tmp_path / mode / 'event_predictions.csv.gz', 'rt') as handle:
            rows = list(csv.DictReader(handle))
        assert [int(r['event_index']) for r in rows] == list(range(36, 48))
        assert all(math.isfinite(float(r['score_calibrated'])) for r in rows)
        agg = TopNodes()
        for r in rows:
            agg.add(int(r['srcnode']), int(r['dstnode']), float(r['score_calibrated']))
        assert agg.scores() == scores[mode]


@pytest.mark.parametrize('dataset', ['THEIA_E3', 'THEIA_E5'])
def test_frozen_test_window_verification(tmp_path, dataset):
    from types import SimpleNamespace
    from mstc.paired_data import sha256

    window = tmp_path / 'window'
    window.write_text('fixed TEST bytes')
    hashes = {str(window): sha256(window)}
    if dataset == 'THEIA_E3':
        receipt = 'test_source_sha256.json'
        body = hashes
    else:
        receipt = 'acceptance/data_audit.json'
        body = {'windows': [dict(path=str(window), sha256=hashes[str(window)], split='test')]}
    paired_experiment.write_json(tmp_path / receipt, body)
    paired_experiment.write_json(tmp_path / 'result_sha256.json', {receipt: sha256(tmp_path / receipt)})
    source = SimpleNamespace(dataset=dataset, paths={'test': [window]})
    model_b = {'historical': str(tmp_path)}
    nta_experiment.verify_test_windows(source, model_b, lambda **_: None)
    window.write_text('changed TEST bytes')
    with pytest.raises(ValueError, match='bytes changed'):
        nta_experiment.verify_test_windows(source, model_b, lambda **_: None)


def test_test_windows_hold_original_readonly_mmaps(tmp_path, monkeypatch):
    from collections import OrderedDict
    from pathlib import Path
    from types import SimpleNamespace

    from mstc.paired_data import PairedWindowSource

    source = object.__new__(PairedWindowSource)
    source.max_windows = source.max_events = None
    source.paths, source.headers = {}, []
    source.cache = tmp_path
    source.test_opened = False
    source.raw_cache = OrderedDict()
    source._test_maps = {}
    monkeypatch.setattr(source, 'identity', lambda: {'source': 'synthetic'})
    root = tmp_path / 'test'
    root.mkdir()
    expected = {}
    for index in range(17):
        path = root / f'{index:02d}'
        path.touch()
        expected[path] = SimpleNamespace(src=torch.tensor([0]), t=torch.tensor([index]))
    opened = []

    def open_window(path):
        opened.append(path)
        return expected[path]

    monkeypatch.setattr(source, '_open', open_window)
    source.open_test({'stage': 'FROZEN_EVALUATION', 'profiles': {'M0': {}},
                      'source_identity': {'source': 'synthetic'}})
    for header in source.headers:
        assert source._raw(header['path']) is expected[Path(header['path'])]
    assert opened == list(expected)
