"""P5-17：因果候选、真实模型 CPU 全链、no_time 冻结基线非回归验收。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from scripts.smoke_mstc_rcd_cpu import (configuration, synthetic_data, batch, model_for,
                                        replay, score_records, run, grad_norm)
from mstc.rcd_sampler import RelationCandidateSampler, replacement_endpoint
from mstc.rcd_loss import contrastive_loss, relation_score
from mstc.rcd_scoring import DualViewCalibrator, run_dual_calibration
from mstc.node_evaluation import get_mstc_node_predictions
from detection.checkpoint_policy import compute_validation_objective, validation_objective_field
from data_utils import save_model, load_model, load_training_checkpoint
from model import MSTCOrthrus, MSTCRCDOrthrus

BASE = '1aea60061500157a1ddfce0540366c18e7755d61'


@pytest.fixture(autouse=True)
def one_cpu_thread():
    torch.set_num_threads(1)


@pytest.fixture
def fixture(tmp_path):
    torch.manual_seed(17)
    cfg = configuration(tmp_path)
    data = synthetic_data()
    return cfg, data


def catalogue(data, end=24, size=4):
    sampler = RelationCandidateSampler(seed=11)
    for start in range(0, end, size):
        sampler.sample_batch(batch(data, start, min(start + size, end)), 4)
    return sampler


def test_branch_and_immutable_baseline():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    assert git('branch', '--show-current') in ('feat/p5-17-mstc-rcd-v1', 'perf/p5-20-rcd-fast-training', 'perf/p5-21-rcd-long-history-v1', 'perf/mstc-rcd-ab-fast-v1', 'perf/e3b-native-sampler-v1', 'e5-test-seed0-20261117', 'perf/e5-test-2h-20261117', 'perf/e5-test-v2-20261117')
    if git('branch', '--show-current') == 'e5-test-seed0-20261117':
        subprocess.run(['git', 'merge-base', '--is-ancestor', '44cea4c0731e2ed1468fa84b2edf18e22b4ce298', 'HEAD'], cwd=ROOT, check=True)
    # P5-20 is an authorized descendant; the original P5-19 branch is retained.
    assert git('rev-parse', 'feat/p5-17-mstc-rcd-v1') == 'ac6c1c98e9f6a22e05afcbf690031a4221f54316'
    subprocess.run(['git', 'merge-base', '--is-ancestor', 'ff1181ad9b51b55fb329d75edf80225f4c9d00bb', 'HEAD'], cwd=ROOT, check=True)
    assert git('rev-parse', 'fix/u4090-linux-test-contracts') == BASE
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, 'HEAD'], cwd=ROOT, check=True)


@pytest.mark.parametrize('relation,end', [(i, 0 if i in (1,2,3,4,5) else 1) for i in range(10)])
def test_theia_actual_direction(relation, end):
    # 冻结实际入库代码的方向合同，避免仅测试重复实现的常量。
    import config
    name = config.rel2id[relation + 1]
    assert replacement_endpoint(relation) == end
    assert (name in config.edge_reversed) == (end == 0)
    for source in ('theia_e3.py', 'theia_e5.py'):
        text = (ROOT / 'src/create_database' / source).read_text()
        assert 'if relation_type in reverse:' in text
        assert '[objectId, nodeid2msg[objectId], relation_type, subjectId,' in text


def test_candidate_type_role_positive_exclusion_and_unique(fixture):
    _, data = fixture
    sampler = catalogue(data)
    before = deepcopy(sampler.nodes)
    b = batch(data, 24, 28)
    candidates = sampler.sample_batch(b, 4)
    assert candidates.mask.any()
    for i in range(b.num_events):
        rel = int(b.edge_type_index[i])
        end = replacement_endpoint(rel)
        valid = candidates.edge_index[i, candidates.mask[i]]
        assert len(set(map(tuple, valid.tolist()))) == valid.size(0)
        for pair in valid.tolist():
            assert pair != [int(b.src[i]), int(b.dst[i])]
            node = pair[end]
            assert sampler.nodes[node]['type'] == int((b.src_type, b.dst_type)[end][i])
            assert node in sampler.pools[(sampler.nodes[node]['type'], rel, end)]
            assert sampler.nodes[node]['first_t'] < int(b.t[i])
    assert candidates.diagnostics['candidate_duplicate_rate'] == 0
    assert candidates.diagnostics['positive_collision_rate'] == 0


def test_known_same_timestamp_positive_conflict(fixture):
    _, data = fixture
    sampler = catalogue(data)
    first = batch(data, 24, 25)
    sampler.sample_batch(first, 4)
    b = batch(data, 25, 26)
    b.t[:] = first.t[0]  # 已知同刻真实 READ 对象10->进程0。
    b.dst[:] = first.dst[0]
    b.edge_index = torch.stack((b.src, b.dst))
    b.x_dst[:] = first.x_dst[0]
    c = sampler.sample_batch(b, 4)
    assert [int(first.src[0]), int(first.dst[0])] not in c.edge_index[c.mask].tolist()
    assert c.diagnostics['excluded_known_positive_count'] >= 1


def test_prefix_activity_and_future_invisible(fixture):
    _, data = fixture
    a, b = RelationCandidateSampler(11), RelationCandidateSampler(11)
    changed = deepcopy(data)
    changed.src[36:] = 23
    changed.x_src[36:] = 12345
    c1 = a.sample_batch(batch(data, 0, 24), 4)
    c2 = b.sample_batch(batch(changed, 0, 24), 4)
    assert torch.equal(c1.edge_index, c2.edge_index)
    assert 23 not in a.nodes
    expected = torch.bincount(torch.cat((data.src[:24], data.dst[:24])), minlength=24)
    assert all(entry['count'] == int(expected[node]) for node, entry in a.nodes.items())


def test_first_interaction_and_missing_masks(fixture):
    _, data = fixture
    c = RelationCandidateSampler().sample_batch(batch(data, 0, 1), 4)
    assert not c.mask.any()
    assert (c.edge_index == -1).all()
    assert c.reasons == ['cold_start_target']
    assert c.diagnostics['cold_start_ratio'] == 1.


@pytest.mark.parametrize('size', [1, 2, 7, 24])
def test_candidates_independent_of_batch_size_workers_and_global_rng(fixture, size):
    _, data = fixture
    def collect(width, worker_order):
        # 目录在主时序消费者中生成，不依赖 loader worker 的随机状态。
        sampler = RelationCandidateSampler(11)
        parts = []
        torch.manual_seed(worker_order)
        for start in range(0, 48, width):
            torch.rand(worker_order % 7 + 1)
            parts.append(sampler.sample_batch(batch(data, start, min(start + width, 48)), 4).edge_index)
        return torch.cat(parts)
    assert torch.equal(collect(size, 5), collect(4, 13))


def test_sampler_does_not_consume_global_rng(fixture):
    _, data = fixture
    before = torch.get_rng_state().clone()
    RelationCandidateSampler().sample_batch(batch(data, 0, 24), 4)
    assert torch.equal(before, torch.get_rng_state())


def test_sampler_rejects_replay_without_reset(fixture):
    _, data = fixture
    sampler = catalogue(data)
    with pytest.raises(ValueError, match='reset_state'):
        sampler.sample_batch(batch(data, 0, 4), 4)
    sampler.reset_state()
    sampler.sample_batch(batch(data, 0, 4), 4)


@pytest.mark.parametrize('extreme', [1e4, 1e30, 3e38])
def test_masked_infonce_extreme_logits_and_zero_candidate(extreme):
    pos = torch.tensor([extreme, -extreme, 0.], requires_grad=True)
    neg = torch.tensor([[-extreme, extreme], [extreme, -extreme], [extreme, -extreme]], requires_grad=True)
    mask = torch.tensor([[True, False], [True, True], [False, False]])
    loss, scores, valid = contrastive_loss(pos, neg, mask)
    assert torch.isfinite(loss) and torch.isfinite(scores).all()
    assert not valid[-1] and scores[-1] == 0
    loss.backward()
    assert torch.isfinite(pos.grad).all() and torch.isfinite(neg.grad).all()
    assert neg.grad[0, 1] == 0 and neg.grad[2].eq(0).all()
    zero, _, _ = contrastive_loss(pos, neg, torch.zeros_like(mask))
    assert zero == 0 and zero.requires_grad


def test_relation_score_direction_and_mathematical_definition():
    neg = torch.tensor([[.4, -.1]])
    mask = torch.ones_like(neg, dtype=torch.bool)
    low, _ = relation_score(torch.tensor([-1.]), neg, mask)
    high, _ = relation_score(torch.tensor([1.]), neg, mask)
    expected = torch.log1p(torch.exp((neg.double() + 1.) / .2).sum(-1))
    torch.testing.assert_close(low, expected)
    assert low > high


def test_snapshot_first_and_negative_never_inserted(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data, end=24)
    before = deepcopy(model.encoder.history_state_dict())
    catalogue_key = model.candidate_sampler.last_key
    b = batch(data, 24, 28)
    query_states, inserts = [], []
    original_query = model.encoder.encode_readonly
    original_insert = model.encoder.neighbor_loader.insert
    def query(**kwargs):
        assert model.candidate_sampler.last_key == catalogue_key
        query_states.append(deepcopy(model.encoder.history_state_dict()))
        return original_query(**kwargs)
    def insert(src, dst, **kwargs):
        inserts.append((src.clone(), dst.clone(), kwargs['global_event_index'].clone()))
        return original_insert(src, dst, **kwargs)
    with patch.object(model.encoder, 'encode_readonly', side_effect=query), patch.object(model.encoder.neighbor_loader, 'insert', side_effect=insert):
        out = model(b, data)
    assert len(query_states) == 2  # 一次正例和一次全部去重候选，不是逐候选 GNN。
    assert len(inserts) == 1
    def equal(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
    assert all(equal(state, before) for state in query_states)
    assert torch.equal(inserts[0][0], b.src) and torch.equal(inserts[0][1], b.dst)
    assert torch.equal(inserts[0][2], b.global_event_index)
    assert model.last_rcd_diagnostics['effective_negative_count'] > 0


def test_current_relation_not_passed_to_encoder(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    original = model.encoder.encode_readonly
    seen = []
    def query(**kwargs):
        assert 'edge_types' not in kwargs and kwargs['msg'] is None
        result = original(**kwargs)
        seen.append(tuple(h.detach().clone() for h in result))
        return result
    b = batch(data, 0, 4)
    with patch.object(model.encoder, 'encode_readonly', side_effect=query):
        model(b, data)
    positive = seen[0]
    seen.clear()
    model.reset_state()
    changed = deepcopy(b)
    changed.edge_type = changed.edge_type.roll(1, -1)
    with patch.object(model.encoder, 'encode_readonly', side_effect=query):
        model(changed, data)
    assert all(torch.equal(a, b) for a, b in zip(positive, seen[0]))


def test_rcd_only_gradients_reach_shared_encoder_and_head(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data, end=24)
    model.train()
    out = model(batch(data, 24, 28), data)
    out['loss_rcd'].backward()  # 排除 Type CE 梯度带来的伪通过。
    assert grad_norm(model.encoder.shared_graph_encoder) > 0
    assert grad_norm(model.rcd_head) > 0
    assert model.edge_decoder.lin_src.weight.grad is None


def test_joint_definition_and_safe_cpu_parameter_update(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data, end=24)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    old = model.rcd_head.mlp[0].weight.detach().clone()
    out = model(batch(data, 24, 28), data)
    torch.testing.assert_close(out['loss'], out['loss_type'].double() + .1 * out['loss_rcd'])
    out['loss'].backward()
    optimizer.step()
    assert not torch.equal(old, model.rcd_head.mlp[0].weight)
    assert all(torch.isfinite(p).all() and p.device.type == 'cpu' for p in model.parameters())


@pytest.mark.parametrize('control_mode', ['control', 'legacy_no_time'])
def test_disabled_rcd_exact_no_time_frozen_commit_regression(fixture, tmp_path, control_mode):
    _, data = fixture
    cfg = configuration(tmp_path / control_mode, control_mode)
    # 从用户指定冻结 commit 执行原始 encoder/model/factory，逐参数/梯度/更新/RNG 比较。
    frozen = {}
    for name, path in [('encoder', 'src/mstc/multiscale_encoder.py'), ('model', 'src/model.py'), ('factory', 'src/factory.py')]:
        source = subprocess.check_output(['git', 'show', f'{BASE}:{path}'], cwd=ROOT, text=True)
        namespace = {'__name__': 'p517_frozen_' + name}
        exec(compile(source, path, 'exec'), namespace)
        frozen[name] = namespace
    old_factory = frozen['factory']
    old_factory['MultiScaleOrthrusEncoder'] = frozen['encoder']['MultiScaleOrthrusEncoder']
    old_factory['MSTCOrthrus'] = frozen['model']['MSTCOrthrus']
    torch.manual_seed(71)
    current = model_for(data, cfg)
    rng_current = torch.get_rng_state().clone()
    torch.manual_seed(71)
    from mstc.time_gap import TimeGapStatistics
    stats = (TimeGapStatistics().fit([data[:36]]) if cfg.detection.gnn_training.decoder.time_gap.enabled
             else SimpleNamespace(scale_boundaries_seconds=[2e-8, 5e-8, 9e-8]))
    original = old_factory['build_model'](data, torch.device('cpu'), cfg, 24, time_gap_statistics=stats)
    assert torch.equal(rng_current, torch.get_rng_state())
    assert not hasattr(current, 'rcd_head') and not hasattr(current, 'candidate_sampler')
    old_opt, new_opt = torch.optim.SGD(original.parameters(), lr=.01), torch.optim.SGD(current.parameters(), lr=.01)
    for start in (0, 4, 8):
        a, b = original(batch(data, start, start + 4), data), current(batch(data, start, start + 4), data)
        assert a.keys() == b.keys()
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        a['loss'].backward(); b['loss'].backward()
        for p, q in zip(original.parameters(), current.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        old_opt.step(); new_opt.step()
        old_opt.zero_grad(); new_opt.zero_grad()
    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, current.state_dict()[key])
    assert current.last_seen_per_node == original.last_seen_per_node
    assert validation_objective_field(cfg) == ('score_raw' if control_mode == 'legacy_no_time' else 'loss_type')
    if control_mode == 'legacy_no_time':
        assert current.time_task_enabled and current.lambda_time == 0.
        assert not current.encoder.use_scale_embedding


def test_head_initialization_uses_independent_rng(fixture):
    cfg, data = fixture
    torch.manual_seed(9)
    model_for(data, cfg)
    after_rcd = torch.get_rng_state().clone()
    cfg.rcd.enabled = False
    torch.manual_seed(9)
    model_for(data, cfg)
    assert torch.equal(after_rcd, torch.get_rng_state())


def test_checkpoint_restore_shared_modes_and_fixed_val_candidates(fixture, tmp_path):
    cfg, data = fixture
    model = model_for(data, cfg)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / 'checkpoint'
    save_model(model, str(path), optimizer=optimizer, epoch=2, cfg=cfg)
    original_candidates = []
    for mode in ('aux', 'relation', 'fusion'):
        mode_cfg = configuration(tmp_path / mode, mode)
        restored = model_for(data, mode_cfg)
        load_model(restored, str(path))
        assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
        replay(restored, data, end=24)
        c = restored.candidate_sampler.sample_batch(batch(data, 24, 28), 4)
        original_candidates.append(c.edge_index)
    assert all(torch.equal(original_candidates[0], c) for c in original_candidates[1:])
    # 改变 checkpoint 权重不能改变 VAL 候选。
    other = model_for(data, cfg)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(.1)
    replay(other, data, end=24)
    assert torch.equal(original_candidates[0], other.candidate_sampler.sample_batch(batch(data, 24, 28), 4).edge_index)
    # 恢复优化器和 epoch；时序历史明确通过 replay 重建。
    restored = model_for(data, cfg)
    result = load_training_checkpoint(restored, str(path), optimizer=torch.optim.Adam(restored.parameters()), cfg=cfg)
    assert result['epoch'] == 2 and result['complete']


def test_checkpoint_rejects_candidate_contract_change(fixture, tmp_path):
    cfg, data = fixture
    model = model_for(data, cfg)
    save_model(model, str(tmp_path / 'ckpt'), optimizer=torch.optim.Adam(model.parameters()), epoch=1, cfg=cfg)
    cfg.rcd.temperature = .3
    incompatible = model_for(data, cfg)
    with pytest.raises(ValueError, match='identity'):
        load_model(incompatible, str(tmp_path / 'ckpt'))


def normal_records(count=12):
    return [dict(event_index=i, srcnode=i % 3, dstnode=10 + i % 4, src_type=0, dst_type=1,
                 edge_type_index=8, loss_type=float(i % 5), score_raw=float(i % 5),
                 score_relation=float((i * 3) % 7), relation_valid=True, candidate_count=4)
            for i in range(count)]


def test_calibration_loo_ties_tiny_unseen_and_missing():
    reference = normal_records()
    calibration = DualViewCalibrator(min_triplet_samples=2, min_type_pair_samples=2).fit(reference)
    val = calibration.transform(reference, validation=True)
    # tied score=0 的留一尾概率为 1；最大分数精确留掉一次。
    assert val['type'][0]['score_calibrated'] == 0
    query = [dict(reference[0], loss_type=99., score_relation=99., edge_type_index=999),
             dict(reference[1], score_relation=float('nan'), relation_valid=False)]
    output = calibration.transform(query)
    assert output['type'][0]['calibration_level'] == 'type_pair'
    assert output['fusion'][1]['fusion_fallback']
    assert output['fusion'][1]['score_calibrated'] == output['type'][1]['score_calibrated']
    assert output['fusion'][1]['score_relation_calibrated'] is None
    assert output['relation'][1]['relation_imputed']
    tiny = DualViewCalibrator().fit(normal_records(1)).transform(normal_records(1), validation=True)
    assert tiny['fusion'][0]['fusion_fallback']
    assert np.isfinite(tiny['relation'][0]['score_calibrated'])


def test_calibration_reference_isolated_from_query_scores_and_labels():
    reference = normal_records()
    query = [dict(r, y_true=0) for r in normal_records(4)]
    calibrator = DualViewCalibrator().fit(reference)
    before = calibrator.type_calibrator.global_scores.copy()
    original = calibrator.transform(query)
    changed_labels = calibrator.transform([dict(r, y_true=1, attack='synthetic') for r in query])
    for mode in original:
        assert [r['score_calibrated'] for r in original[mode]] == [r['score_calibrated'] for r in changed_labels[mode]]
    calibrator.transform([dict(query[0], loss_type=1e8, score_relation=1e9)])
    np.testing.assert_array_equal(before, calibrator.type_calibrator.global_scores)


def test_candidate_count_calibration_and_reference_shortage():
    ref = normal_records()
    calibration = DualViewCalibrator().fit(ref)
    query = [dict(ref[0], candidate_count=1)]
    result = calibration.transform(query)
    assert result['fusion'][0]['fusion_fallback']  # 不能跨 K 偷借参考。
    assert result['fusion'][0]['score_calibrated'] == result['type'][0]['score_calibrated']


def test_three_modes_thresholds_independent_and_all_nodes_preserved(tmp_path):
    ref = normal_records()
    query = [dict(r, srcnode=99+i, relation_valid=(i != 0)) for i, r in enumerate(normal_records(4))]
    run_dual_calibration(ref, query, tmp_path, min_triplet_samples=2, min_type_pair_samples=2)
    from mstc.calibration_runner import load_event_records_from_csv
    thresholds, node_sets = {}, []
    for mode in ('type', 'relation', 'fusion'):
        val = load_event_records_from_csv(tmp_path / mode / 'validation_calibrated.csv')
        qry = load_event_records_from_csv(tmp_path / mode / 'test_calibrated.csv')
        result = get_mstc_node_predictions(val, qry)
        thresholds[mode] = result['threshold']
        assert result['threshold'] == pytest.approx(np.quantile(list(result['validation_node_scores'].values()), .999))
        node_sets.append(set(result['test_node_scores']))
        assert 99 in node_sets[-1]  # 缺失关系的困难节点仍保留。
    assert node_sets[0] == node_sets[1] == node_sets[2]
    assert len(set(thresholds.values())) > 1
    summary = json.loads((tmp_path / 'calibration_summary.json').read_text())
    assert summary['query']['fusion_fallback_ratio'] == .25


def test_rcd_checkpoint_selection_is_joint_val_only_and_batch_invariant(tmp_path, fixture):
    cfg, _ = fixture
    import pandas as pd
    values = [dict(loss_joint=1., loss_type=1., loss_rcd=3., relation_valid=True),
              dict(loss_joint=2., loss_type=2., loss_rcd=0., relation_valid=False),
              dict(loss_joint=3., loss_type=3., loss_rcd=1., relation_valid=True)]
    pd.DataFrame(values[:1]).to_csv(tmp_path / 'a.csv', index=False)
    pd.DataFrame(values[1:]).to_csv(tmp_path / 'b.csv', index=False)
    assert compute_validation_objective(tmp_path, cfg) == (2.2, 'loss_joint')
    for mode in ('type', 'relation', 'fusion'):
        cfg.rcd.score_mode = mode
        assert compute_validation_objective(tmp_path, cfg) == (2.2, 'loss_joint')


def test_config_shared_training_paths_and_isolated_scoring(tmp_path):
    configs = [configuration(tmp_path, mode) for mode in ('aux', 'relation', 'fusion')]
    assert len({c.detection.gnn_training._task_path for c in configs}) == 1
    assert len({c.detection.gnn_testing._task_path for c in configs}) == 3
    assert not configs[0].rcd.inference_only and configs[1].rcd.inference_only and configs[2].rcd.inference_only
    for c in configs:
        assert c.experiment_identity.semantics_version == 'rcd_v1'
        assert c.detection.gnn_training.encoder.context.multiscale.neighbor_budgets == [8, 8, 8]
        assert c.node_threshold.quantile == .999 and c.node_aggregation.topk == 5
        assert c.node_aggregation.include_dst


def test_c_d_training_rejected_before_data_access(tmp_path):
    from detection.orthrus_gnn_training import main
    for mode in ('relation', 'fusion'):
        with pytest.raises(ValueError, match='C/D'):
            main(configuration(tmp_path / mode, mode))


def test_production_training_loop_logs_gradients(fixture):
    from detection.orthrus_gnn_training import train
    cfg, data = fixture
    model = model_for(data, cfg)
    value = train(data[:36], data, model, torch.optim.Adam(model.parameters()), cfg)
    assert np.isfinite(value)
    assert model.last_rcd_diagnostics['shared_encoder_grad_norm'] > 0
    assert model.last_rcd_diagnostics['rcd_head_grad_norm'] > 0
    assert model.last_rcd_diagnostics['valid_ratio'] > 0


def test_production_event_csv_exports_all_rcd_evidence(fixture, tmp_path):
    from detection.orthrus_gnn_testing import test as export_events
    from mstc.calibration_runner import load_event_records_from_csv_directory
    cfg, data = fixture
    cfg.detection.gnn_testing._edge_losses_dir = str(tmp_path / 'edge_scores')
    cfg.testing.include_node_messages = False
    model = model_for(data, cfg)
    replay(model, data)
    exported = export_events(data[36:44], data, model, {}, 'val', 'model_epoch_1', cfg, torch.device('cpu'))
    records = load_event_records_from_csv_directory(tmp_path / 'edge_scores/val/model_epoch_1')
    assert exported['processed_event_count'] == len(records) == 8
    assert all('candidate_ids' in r and 'score_relation' in r and 'loss_joint' in r for r in records)
    assert records[0]['sampler_version'] == 'rcd_sampler_v1'
    compute_validation_objective(tmp_path / 'edge_scores/val/model_epoch_1', cfg)


def test_real_cpu_complete_smoke_and_no_cuda(tmp_path):
    with patch('torch.cuda.init', side_effect=AssertionError('不允许启动 GPU')):
        summary = run(tmp_path / 'cpu_smoke')
    assert summary['status'] == 'PASS'
    assert summary['shared_encoder_grad_norm'] > 0 and summary['rcd_head_grad_norm'] > 0
    assert summary['added_parameters'] == 3361
    assert len({v['node_count'] for v in summary['node_modes'].values()}) == 1


def test_default_dimension_model_cpu_forward_backward(tmp_path):
    cfg, data = configuration(tmp_path, small=False), synthetic_data()
    model = model_for(data, cfg)
    replay(model, data, end=24)
    model.train()
    out = model(batch(data, 24, 28), data)
    out['loss_rcd'].backward()
    assert grad_norm(model.encoder.shared_graph_encoder) > 0 and grad_norm(model.rcd_head) > 0
    assert sum(p.numel() for p in model.rcd_head.parameters()) == 17697


def test_production_evaluation_writes_three_independent_node_artifacts(fixture, tmp_path):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data)
    val, query = score_records(model, data), score_records(model, data, 60, 72)
    from mstc.calibration_runner import _save_calibrated_csv
    from mstc import calibration_runner
    from mstc.evaluation_runner import run_mstc_epoch
    vpath, qpath = tmp_path / 'raw/val/model_epoch_1', tmp_path / 'raw/query/model_epoch_1'
    vpath.mkdir(parents=True); qpath.mkdir(parents=True)
    _save_calibrated_csv(val, vpath / 'window.csv')
    _save_calibrated_csv(query, qpath / 'window.csv')
    cfg.detection.evaluation._evaluation_results_dir = str(tmp_path / 'evaluation')
    calls = []
    def predict(v, q, config):
        calls.append((len(v), len(q)))
        return get_mstc_node_predictions(v, q)
    result, out, _ = run_mstc_epoch(vpath, qpath, 'model_epoch_1', cfg,
                  calibration_module=calibration_runner, node_prediction_fn=predict)
    assert len(calls) == 3
    for mode in ('type', 'relation', 'fusion'):
        assert (out / mode / 'node_scores.csv').is_file()
        threshold = json.loads((out / mode / 'node_threshold.json').read_text())
        assert threshold['score_mode'] == mode
    assert len(result['test_node_scores']) == 9


def test_failed_head_leaves_true_history_and_catalogue_unmodified(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data, end=24)
    before = model.candidate_sampler.last_key
    history = deepcopy(model.encoder.history_state_dict())
    with patch.object(model.rcd_head, 'forward', side_effect=RuntimeError('模拟评分故障')):
        with pytest.raises(RuntimeError, match='模拟评分故障'):
            model(batch(data, 24, 28), data)
    assert model.candidate_sampler.last_key == before
    def equal(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
    assert equal(history, model.encoder.history_state_dict())


def test_disabled_rcd_preserves_legacy_checkpoint_config_hash(fixture):
    cfg, _ = fixture
    from mstc.experiment_utils import stable_config_hash
    cfg.rcd.enabled = False
    legacy = deepcopy(cfg)
    del legacy['rcd']
    assert stable_config_hash(cfg) == stable_config_hash(legacy)


def test_new_target_with_populated_pool_skips_cold_start_shortcut(fixture):
    _, data = fixture
    sampler = catalogue(data)
    b = batch(data, 24, 25)
    b.src[:] = 20
    b.edge_index = torch.stack((b.src, b.dst))
    result = sampler.sample_batch(b, 4)
    assert not result.mask.any()
    assert result.reasons == ['cold_start_target']


@pytest.mark.parametrize('workers', [0, 2])
def test_real_dataloader_worker_counts_preserve_candidates(fixture, workers):
    _, data = fixture
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(torch.arange(48)), batch_size=6, num_workers=workers, shuffle=False)
    sampler, parts = RelationCandidateSampler(11), []
    for (indices,) in loader:
        b = batch(data, int(indices[0]), int(indices[-1]) + 1)
        parts.append(sampler.sample_batch(b, 4).edge_index)
    reference = RelationCandidateSampler(11).sample_batch(batch(data, 0, 48), 4).edge_index
    assert torch.equal(torch.cat(parts), reference)


def test_encoder_fetches_only_history_events_and_unknown_relations_fallback(fixture):
    cfg, data = fixture
    model = model_for(data, cfg)
    replay(model, data, end=24)
    calls = []
    class GuardedHistory:
        def __getattr__(self, name):
            return getattr(data, name)
        def get_event_values(self, field, indices):
            assert (indices < 24).all()  # 当前微批 24..27 和未来数据均不能访问。
            calls.append(indices.clone())
            return getattr(data, field)[indices.cpu()]
    model(batch(data, 24, 28), GuardedHistory())
    assert calls
    calibration = DualViewCalibrator().fit(normal_records())
    result = calibration.transform([dict(normal_records()[0], src_type=99, dst_type=98, edge_type_index=97)])
    assert result['type'][0]['calibration_level'] == 'global'


def test_a_control_rejects_b_parameters(fixture, tmp_path):
    cfg, data = fixture
    model = model_for(data, cfg)
    checkpoint = tmp_path / 'B'
    save_model(model, str(checkpoint), optimizer=torch.optim.Adam(model.parameters()), epoch=1, cfg=cfg)
    cfg.rcd.enabled = False
    cfg.experiment_identity.semantics_version = 'temporal_v2'
    control = model_for(data, cfg)
    with pytest.raises(RuntimeError, match='Unexpected key'):
        load_model(control, str(checkpoint))


def test_refit_discards_old_relation_reference():
    calibrator = DualViewCalibrator().fit(normal_records())
    assert 4 in calibrator.relation_calibrators
    calibrator.fit([dict(normal_records()[0], relation_valid=False)])
    assert not calibrator.relation_calibrators
    result = calibrator.transform(normal_records(1))
    assert result['fusion'][0]['fusion_fallback']


def test_paired_a_and_b_share_encoder_type_initialization_and_rng(tmp_path):
    data = synthetic_data()
    a_cfg, b_cfg = configuration(tmp_path / 'a', 'control'), configuration(tmp_path / 'b')
    assert not a_cfg.rcd.enabled and not a_cfg.detection.gnn_training.decoder.time_gap.enabled
    assert a_cfg.detection.gnn_training.encoder == b_cfg.detection.gnn_training.encoder
    torch.manual_seed(37)
    a = model_for(data, a_cfg)
    rng = torch.get_rng_state().clone()
    torch.manual_seed(37)
    b = model_for(data, b_cfg)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in a.state_dict().items():
        assert torch.equal(value, b.state_dict()[key])
