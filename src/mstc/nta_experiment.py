"""Frozen normal-VAL calibration, scoring and diagnostics for the NTA ablation."""

from collections import Counter
import csv
import errno
import gc
import gzip
import heapq
import json
import math
import os
from pathlib import Path
import pickle
import resource
import shutil
from time import perf_counter, process_time

import numpy as np
import torch
from yacs.config import CfgNode

from .nta_calibration import fit_normal_columns, query_nta_rows, validation_columns
from .nta_event_audit import audit_events, audit_nodes
from .experiment_utils import sanitized_config
from .paired_data import MappedHistory, PairedWindowSource, ScoringHistory, scoring_history, sha256
from .paired_evaluation import KS, TopNodes, node_metrics
from .paired_experiment import (NTA_RECORD_FIELDS, build, check_ref, config_for, nta_rows,
                                replay, score_nta_arrays, write_json)

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ROOT / 'config/experiments/mstc_rcd_nta.yml'
FIELDS = {'S0': 'loss_type', 'S1': 'score_nta'}
VAL_DTYPE = [(name, 'i8') for name in ('event_index', 'srcnode', 'dstnode')] + [
    ('src_type', 'i2'), ('dst_type', 'i2'), ('edge_type_index', 'i2'),
    ('loss_type', 'f4'), ('score_nta', 'f4'), ('nta_relation_evidence', 'f4'),
    ('nta_candidate_count', 'i1'), ('nta_cold', '?'),
]
ACTIVITY_BINS = ((1, 1), (2, 4), (5, 19), (20, 99), (100, None))
BASE = Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116')
RUNS = {
    'THEIA_E3': ('E3_formal_v2', 'E3_TEST_B_seed0_v1'),
    'THEIA_E5': ('E5_formal_seed0_v1', 'E5_TEST_B_seed0_optimized_v1'),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def configurations(dataset, output, epochs):
    options = CfgNode.load_cfg(OVERLAY.read_text())
    if options.version != 'rcd_nta_v1' or options.base_config != 'mstc_rcd_aux.yml':
        raise ValueError('unexpected NTA overlay identity')
    base = config_for(dataset, output, 'B', epochs)
    if options.node_tail.topk != base.node_aggregation.topk:
        raise ValueError('NTA Top-k must match node scoring')
    nta = base.clone()
    nta.nta = options
    nta.experiment_identity.semantics_version = options.version
    return base, nta


def formal_model_b(source, base, *, bounded=False):
    train, evaluation = RUNS[source.dataset]
    original_train = BASE / train / source.dataset / 'seed_0'
    official = read_json(original_train / 'experiment_contract.json')
    identity = dict(source.identity())
    identity['dry_run_max_events'] = None
    identity.pop('dry_run_max_windows', None)
    if identity != official['source_identity']:
        raise ValueError('source differs from formal Model B normal data')
    resolved = sanitized_config(base)
    expected = official['resolved']['B']
    gnn = dict(resolved['detection']['gnn_training'])
    if bounded:
        gnn['num_epochs'] = official['epochs']
    for key in ('rcd', 'calibration', 'node_aggregation', 'node_threshold', 'dataset_view'):
        if resolved[key] != expected[key]:
            raise ValueError(f'formal Model B configuration mismatch for {key}')
    if gnn != expected['detection']['gnn_training']:
        raise ValueError('formal Model B training budget or settings changed')
    checkpoint = read_json(original_train / 'B/training_manifest.json')['selection']['primary']
    historical = BASE / evaluation
    frozen = read_json(historical / 'frozen_evaluation.json')
    if checkpoint != frozen['primary_b_checkpoint']:
        raise ValueError('archived evaluation does not match the formal Model B checkpoint')
    check_ref(checkpoint)
    return dict(checkpoint=checkpoint, historical=str(historical),
                frozen_sha256=sha256(historical / 'frozen_evaluation.json'),
                original_contract_sha256=sha256(original_train / 'experiment_contract.json'),
                train_order_sha256=official['train_order_sha256'],
                initial_shared_parameters=official['initial_shared_parameters'])


def load_profile_model(source, cfg, device, nodes, checkpoint):
    from data_utils import load_training_checkpoint

    check_ref(checkpoint)
    model = build(source, cfg, device, nodes)
    receipt = load_training_checkpoint(model, checkpoint['path'], restore_rng=False, map_location='cpu')
    if not receipt['complete'] or receipt['epoch'] != checkpoint['epoch']:
        raise ValueError('structured checkpoint does not match its epoch receipt')
    return model


def scored_batches(source, split, cfg, history):
    if type(source) is PairedWindowSource and isinstance(history, ScoringHistory):
        yield from source.batches(split, cfg, profile=True, read_window=history._window)
    elif isinstance(source, PairedWindowSource):
        yield from source.batches(split, cfg, profile=True)
    else:
        yield from source.batches(split, cfg)


def record_scoring_window(handle, batch, totals, model, source_seconds, scoring_seconds, output_seconds):
    totals.update(batches=1, events=batch.num_events, source_seconds=source_seconds,
                  scoring_seconds=scoring_seconds, output_seconds=output_seconds)
    totals.update({k: v for k, v in model.last_rcd_diagnostics.items() if k.endswith('_seconds')})
    if getattr(batch, 'source_window_last', False):
        total = totals['source_seconds'] + totals['scoring_seconds'] + totals['output_seconds']
        handle.write(json.dumps(dict(window=batch.source_window,
                                     last_event_index=int(batch.global_event_index[-1]),
                                     wall_seconds=total, events_s=totals['events']/total, **totals)) + '\n')
        totals.clear()


def record_view(record, field):
    return dict(score_raw=record[field], src_type=record['src_type'], dst_type=record['dst_type'],
                edge_type_index=record['edge_type_index'])


def calibrated_score(calibrator, record, field, *, validation_index=None):
    event = calibrator._normalise_event(record_view(record, field))
    if validation_index is not None and event != calibrator._fit_events[validation_index]:
        raise ValueError('normal VAL LOO reference order changed')
    p, level = calibrator._transform_event(event, leave_one_out=validation_index is not None)
    return float(-math.log(max(p, calibrator.epsilon))), p, level


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size:
        return None
    return dict(count=int(x.size), mean=float(x.mean()), std=float(x.std()),
                distinct=int(np.unique(x).size), zero_fraction=float((x == 0).mean()),
                quantiles={str(q): float(v) for q, v in zip(
                    (0, .5, .9, .99, .999, 1), np.quantile(x, (0, .5, .9, .99, .999, 1)))})


def activity_group(count):
    return next(f'{lo}-{hi}' if hi not in (lo, None) else str(lo) if hi == lo else f'{lo}+'
                for lo, hi in ACTIVITY_BINS if hi is None or count <= hi)


class ContributionIds:
    """Only used in bounded runs to measure the overlap of raw and calibrated Top-5."""

    def __init__(self):
        self.heaps = {}

    def add(self, record, score):
        for side, field in enumerate(('srcnode', 'dstnode')):
            heap = self.heaps.setdefault(int(record[field]), [])
            item = (score, -2 * int(record['event_index']) - side)
            if len(heap) < 5:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    def overlap(self, other):
        return [len({i for _, i in heap} & {i for _, i in other.heaps[n]}) / len(heap)
                for n, heap in self.heaps.items()]


def write_normal_batch(block, batch, arrays):
    floats, _, nta_count, valid, cold = arrays
    loss_type, _, loss_rcd, score_nta, evidence = floats
    for key, value in zip(block.dtype.names, (
            batch.global_event_index, batch.src, batch.dst, batch.src_type, batch.dst_type,
            batch.edge_type_index, loss_type, score_nta, evidence, nta_count, cold)):
        block[key] = value
    # Keep fsum over exactly the same rows in each original microbatch.
    return math.fsum(loss_type.tolist()), math.fsum(loss_rcd[valid].tolist()), int(valid.sum())


def capture_normal_scores(source, cfg, model, full, device, scoring, path, status, *, strict, window_profile=None):
    size = sum(h['selected_events'] for h in source.active if h['split'] == 'val')
    raw = np.lib.format.open_memmap(path, mode='w+', dtype=VAL_DTYPE, shape=(size,))
    full = scoring_history(full)
    written = valid_count = 0
    type_sum = relation_sum = 0.
    model.eval()
    from contextlib import nullcontext

    log = window_profile.open('w', buffering=1) if window_profile is not None else nullcontext()
    totals = Counter()
    with log as handle, torch.no_grad():
        previous = perf_counter()
        for number, batch in enumerate(scored_batches(source, 'val', cfg, full), 1):
            started = perf_counter()
            arrays = score_nta_arrays(model, batch, full, device, scoring, strict=strict)
            scored = perf_counter()
            end = written + batch.num_events
            block = raw[written:end]
            types, relations, valid = write_normal_batch(block, batch, arrays)
            type_sum += types
            relation_sum += relations
            valid_count += valid
            written = end
            if handle is not None:
                record_scoring_window(handle, batch, totals, model, started-previous,
                                      scored-started, perf_counter()-scored)
            if number % 100 == 0:
                status(batch=number, scored_events=written, last_event_index=int(block['event_index'][-1]))
            previous = perf_counter()
    if not written:
        raise ValueError('empty VAL')
    if written != size:
        raise ValueError('incomplete normal VAL scoring stream')
    raw.flush()
    return dict(val_type_ce=type_sum/written,
                val_joint_loss=type_sum/written+.1*relation_sum/valid_count if valid_count else type_sum/written,
                val_rcd=relation_sum/valid_count if valid_count else None,
                val_events=written, val_rcd_valid=valid_count)


def freeze_profile(source, cfg, device, nodes, checkpoint, scoring, dest, modes, status, *,
                   audit=False, selected_val=None, verified_val=None):
    dest.mkdir(parents=True)
    check_ref(checkpoint)
    raw_path = dest / 'normal_val_raw.npy'
    started = perf_counter()
    if verified_val is not None:
        source_path, digest = verified_val
        temporary = raw_path.with_suffix('.copying')
        try:
            shutil.copyfile(source_path, temporary)
            if sha256(temporary) != digest:
                raise ValueError('复制的冻结 VAL 原始分数未通过 SHA-256 校验')
            os.replace(temporary, raw_path)
        finally:
            temporary.unlink(missing_ok=True)
        warmup = dict(reused_frozen_normal_val=True, raw_val_sha256=digest)
    elif selected_val is None:
        model = load_profile_model(source, cfg, device, nodes, checkpoint)
        warmup = replay(model, source, cfg)
        capture_normal_scores(source, cfg, model, MappedHistory(source, cfg, nta_inference=True), device, scoring,
                              raw_path, status, strict=False, window_profile=dest / 'val_windows.jsonl')
        del model
    else:
        try:
            os.link(selected_val, raw_path)
        except OSError as error:
            if error.errno not in {errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM}:
                raise
            expected_hash = sha256(selected_val)
            temporary = raw_path.with_suffix('.copying')
            try:
                shutil.copyfile(selected_val, temporary)
                if sha256(temporary) != expected_hash:
                    raise ValueError('复制的选中 VAL 原始分数未通过 SHA-256 校验')
                os.replace(temporary, raw_path)
            finally:
                temporary.unlink(missing_ok=True)
        warmup = dict(reused_selected_epoch_val=True)
    raw = np.load(raw_path, mmap_mode='r')
    written = len(raw)
    profile_stats = dict(score_preparation_seconds=perf_counter()-started)

    files = {}
    for mode in modes:
        field = FIELDS[mode]
        started = perf_counter()
        calibrator = fit_normal_columns(
            raw, field,
            **{k: cfg.calibration[k] for k in ('method', 'epsilon', 'min_triplet_samples', 'min_type_pair_samples')}
        )
        fit_seconds = perf_counter() - started
        started = perf_counter()
        event_scores, above_reference = validation_columns(calibrator, raw, field)
        loo_seconds = perf_counter() - started
        started = perf_counter()
        agg = TopNodes()
        raw_top = TopNodes() if audit else None
        raw_ids, cal_ids = (ContributionIds(), ContributionIds()) if audit else (None, None)
        counts = Counter()
        for offset in range(0, written, 65536):
            block = slice(offset, offset + 65536)
            for s, d, score in zip(raw['srcnode'][block].tolist(), raw['dstnode'][block].tolist(),
                                   event_scores[block].tolist()):
                agg.add(s, d, score)
                counts.update((s, d))
        if audit:
            for row, score in zip(raw, event_scores.tolist()):
                endpoints = (int(row['srcnode']), int(row['dstnode']))
                raw_top.add(*endpoints, float(row[field]))
                raw_ids.add(row, float(row[field]))
                cal_ids.add(row, score)
        scores = agg.scores()
        threshold = float(np.quantile(list(scores.values()), .999))
        profile_stats[mode] = dict(fit_seconds=fit_seconds, loo_seconds=loo_seconds,
                                   node_threshold_seconds=perf_counter()-started)
        artifact = dest / mode
        artifact.mkdir()
        # LOO is complete. Query inference only needs the sorted reference groups.
        calibrator._fit_events = ()
        with (artifact / 'calibrator.pkl').open('xb') as handle:
            pickle.dump(calibrator, handle, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(artifact / 'node_threshold.json', dict(threshold=threshold, mode=mode,
                   quantile=.999, reference='normal VAL event LOO', nodes=len(scores), events=written))
        report = dict(raw_event=distribution(raw[field]), calibrated_event=distribution(event_scores),
                      calibrated_node_top5=distribution(list(scores.values())),
                      calibrated_at_tail_ceiling=float(above_reference / written),
                      relation_coverage=float((raw['nta_candidate_count'] > 0).mean()),
                      relation_saturation=float((raw['nta_relation_evidence'] == 1).mean()),
                      cold_fraction=float(raw['nta_cold'].mean()),
                      candidate_counts=dict(Counter(map(int, raw['nta_candidate_count']))),
                      val_alerts=sum(s > threshold for s in scores.values()))
        if audit:
            raw_scores = raw_top.scores()
            by_event = dict(zip(raw['event_index'].tolist(), event_scores.tolist()))
            deficit = [
                max(0., scores[node] - math.fsum(by_event[(-i) // 2] for _, i in heap) / len(heap))
                for node, heap in raw_ids.heaps.items()
            ]
            report.update(raw_node_top5=distribution(list(raw_scores.values())),
                          raw_calibrated_support_overlap=distribution(raw_ids.overlap(cal_ids)),
                          raw_support_calibrated_deficit=distribution(deficit),
                          activity={activity_group(lo): distribution(
                              [score for n, score in scores.items() if lo <= counts[n] and (hi is None or counts[n] <= hi)]
                          ) for lo, hi in ACTIVITY_BINS})
        write_json(artifact / 'normal_val_audit.json', report)
        files[mode] = dict(threshold=threshold,
                           calibrator_sha256=sha256(artifact / 'calibrator.pkl'),
                           threshold_sha256=sha256(artifact / 'node_threshold.json'))
    profile = dict(checkpoint=checkpoint, modes=files, normal_replay=warmup,
                   val_events=written, performance=profile_stats, raw_val_sha256=sha256(dest / 'normal_val_raw.npy'))
    write_json(dest / 'profile.json', profile)
    return profile


def verify_profiles(frozen, frozen_dir, source):
    if (frozen['stage'] != 'FROZEN_EVALUATION' or frozen['source_identity'] != source.identity()
            or frozen['profiles'].keys() != {'M0', 'M1'}):
        raise ValueError('full TEST requires the frozen normal-only run')
    for model, profile in frozen['profiles'].items():
        check_ref(profile['checkpoint'])
        if profile['modes'].keys() != ({'S1'} if model == 'M0' else {'S0', 'S1'}):
            raise ValueError('frozen ablation profiles changed')
        for mode, values in profile['modes'].items():
            root = frozen_dir / model / mode
            if (sha256(root / 'calibrator.pkl') != values['calibrator_sha256']
                    or sha256(root / 'node_threshold.json') != values['threshold_sha256']
                    or read_json(root / 'node_threshold.json')['threshold'] != values['threshold']):
                raise ValueError('frozen normal-VAL calibration changed')


def verify_normal_freeze(run, source, model_b):
    frozen = read_json(run / 'frozen_evaluation.json')
    if (frozen['contract_sha256'] != sha256(run / 'experiment_contract.json')
            or frozen['model_b'] != model_b or frozen['test_read'] or source.test_opened):
        raise ValueError('normal freeze does not match its experiment contract')
    root = run / 'frozen'
    verify_profiles(frozen, root, source)
    if frozen['profiles']['M0']['checkpoint'] != model_b['checkpoint']:
        raise ValueError('M0 reference differs from formal Model B')
    val = [h for h in source.active if h['split'] == 'val']
    size = sum(h['selected_events'] for h in val)
    for name, profile in frozen['profiles'].items():
        path = root / name / 'normal_val_raw.npy'
        if (read_json(root / name / 'profile.json') != profile
                or profile['val_events'] != size
                or sha256(path) != profile['raw_val_sha256']):
            raise ValueError(f'{name} normal VAL artifact identity changed')
        raw = np.load(path, mmap_mode='r')
        if raw.dtype != np.dtype(VAL_DTYPE) or raw.shape != (size,):
            raise ValueError(f'{name} normal VAL schema or event count changed')
        offset = 0
        for header in val:
            start, length = header['global_offset'], header['selected_events']
            if not np.array_equal(raw['event_index'][offset:offset + length],
                                  np.arange(start, start + length, dtype=np.int64)):
                raise ValueError(f'{name} normal VAL event order changed')
            offset += length
    return frozen


def make_test_writers(files, fields):
    writers = {mode: csv.writer(handle) for mode, handle in files.items()}
    for writer in writers.values():
        writer.writerow((*fields, 'score_calibrated', 'score_mode', 'empirical_p', 'calibration_level'))
    return writers


def write_test_chunk(chunk, writers, fields, calibrators, references, aggs, counts):
    values = [tuple(row[key] for key in fields) for row in chunk]
    return write_test_rows(values, writers, fields, calibrators, references, aggs, counts)


def write_test_rows(values, writers, fields, calibrators, references, aggs, counts):
    src, dst = fields.index('srcnode'), fields.index('dstnode')
    roles = tuple(fields.index(key) for key in ('src_type', 'edge_type_index', 'dst_type'))
    raw_position = fields.index('score_raw')
    after_raw = raw_position + 1
    endpoints = [(row[src], row[dst]) for row in values]
    counts.update(node for pair in endpoints for node in pair)
    started = perf_counter()
    calibrated = {}
    score_positions = {mode: fields.index(FIELDS[mode]) for mode in aggs}
    st, relation, dt = roles
    for mode, cal in calibrators.items():
        position = score_positions[mode]
        arguments = ((row[st], row[relation], row[dt], row[position]) for row in values)
        calibrated[mode] = query_nta_rows(cal, references[mode], arguments, len(values))
    calibration_seconds = perf_counter() - started
    for mode, agg in aggs.items():
        field_position = score_positions[mode]

        def rows():
            for (srcnode, dstnode), row, (score, p, level) in zip(endpoints, values, calibrated[mode]):
                agg.add(srcnode, dstnode, score)
                yield (*row[:raw_position], row[field_position], *row[after_raw:], score, mode, p, level)

        writers[mode].writerows(rows())
    return calibration_seconds


def score_test_profile(source, cfg, device, nodes, scoring, frozen_dir, profile, dest, names, status):
    from contextlib import ExitStack

    started, started_cpu = perf_counter(), process_time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = load_profile_model(source, cfg, device, nodes, profile['checkpoint'])
    warmup = replay(model, source, cfg, ('train', 'val'))
    status(stage='TEST_SCORING', scored_events=0, replay=warmup)
    aggs = {mode: TopNodes() for mode in profile['modes']}
    calibrators, counts, window_totals = {}, Counter(), Counter()
    calibration_seconds = output_seconds = 0.
    with ExitStack() as stack, torch.no_grad():
        files = {}
        profile_log = stack.enter_context((dest / f"test_windows_{profile['checkpoint']['model']}.jsonl").open('w', buffering=1))
        for mode in aggs:
            artifact = dest / names[mode]
            artifact.mkdir()
            with (frozen_dir / mode / 'calibrator.pkl').open('rb') as handle:
                calibrators[mode] = pickle.load(handle)
            files[mode] = stack.enter_context(
                gzip.open(artifact / 'event_predictions.csv.gz', 'xt', compresslevel=3, newline='', encoding='utf-8')
            )
            write_json(artifact / 'node_threshold.json', read_json(frozen_dir / mode / 'node_threshold.json'))
            write_json(artifact / 'checkpoint_manifest.json', dict(profile['checkpoint'], replay=warmup,
                       **profile['modes'][mode], config=sanitized_config(cfg), event_score_mode=mode))
        n = 0
        refs = {mode: {} for mode in aggs}
        history = scoring_history(MappedHistory(source, cfg, nta_inference=True))
        writers = make_test_writers(files, NTA_RECORD_FIELDS)
        previous = perf_counter()
        for number, batch in enumerate(scored_batches(source, 'test', cfg, history), 1):
            batch_started = perf_counter()
            arrays = score_nta_arrays(model, batch, history, device, scoring)
            rows = nta_rows(batch, arrays)
            score_ready = perf_counter()
            calibration_seconds += write_test_rows(rows, writers, NTA_RECORD_FIELDS, calibrators, refs, aggs, counts)
            exported = perf_counter()
            output_seconds += exported - score_ready
            record_scoring_window(profile_log, batch, window_totals, model,
                                  batch_started-previous, score_ready-batch_started, exported-score_ready)
            n += len(rows)
            if number % 100 == 0:
                status(batch=number, last_event_index=int(batch.global_event_index[-1]), scored_events=n)
            previous = perf_counter()
    status(scored_events=n)
    if n != sum(h['events'] for h in source.headers if h['split'] == 'test'):
        raise ValueError('incomplete TEST scoring stream')
    telemetry = dict(scored_events=n, seconds=perf_counter() - started, replay=warmup,
                     process_cpu_seconds=process_time() - started_cpu, calibration_seconds=calibration_seconds,
                     calibration_and_export_seconds=output_seconds,
                     peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if device.type == 'cuda':
        telemetry.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                         peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    return {names[m]: agg.scores() for m, agg in aggs.items()}, counts, telemetry


def summarize_nodes(rows, counts):
    result = node_metrics(rows)
    ordered = sorted(rows, key=lambda r: (-r['score'], r['node_id']))
    prevalence = result['positives'] / len(rows)
    result['attack_node_fraction'] = prevalence
    result['predicted_anomaly_nodes'] = result['tp'] + result['fp']
    result['ap_lift'] = result['ap'] / prevalence if prevalence and result['ap'] is not None else None
    result['precision_at_k'] = {str(k): sum(r['y_true'] for r in ordered[:k]) / min(k, len(rows)) for k in KS}
    result['negative_occupancy_at_k'] = {str(k): sum(not r['y_true'] for r in ordered[:k]) for k in KS}
    groups = {activity_group(lo): Counter() for lo, _ in ACTIVITY_BINS}
    for row in rows:
        if not row['y_true']:
            group = groups[activity_group(counts[row['node_id']])]
            group['negatives'] += 1
            group['fp'] += row['y_hat']
    result['normal_activity'] = {k: dict(negatives=x['negatives'], fp=x['fp'],
                                 fpr=x['fp'] / x['negatives'] if x['negatives'] else None)
                                 for k, x in groups.items()}
    return result


def archived_results(model_b, counts, labels, destination):
    root = Path(model_b['historical'])
    artifacts = read_json(root / 'result_sha256.json')
    paths = ['evaluation/B/' + name for name in ('node_predictions.csv', 'metrics.json', 'node_threshold.json')]
    for path in paths:
        if sha256(root / path) != artifacts[path]:
            raise ValueError(f'archived Model B artifact changed: {path}')
    with (root / paths[0]).open(newline='', encoding='utf-8') as handle:
        rows = [dict(node_id=int(r['node_id']), score=float(r['score']),
                     y_hat=int(r['y_hat']), y_true=int(r['y_true'])) for r in csv.DictReader(handle)]
    if len(rows) != len(counts) or {r['node_id'] for r in rows} != counts.keys():
        raise ValueError('TEST node universe differs from the archived baseline')
    if any(r['y_true'] != int(r['node_id'] in labels) for r in rows):
        raise ValueError('TEST label mapping differs from the archived baseline')
    metrics = read_json(root / paths[1])
    recomputed = summarize_nodes(rows, counts)
    for key in ('tp', 'fp', 'tn', 'fn', 'ap', 'auroc', 'mcc'):
        if not math.isclose(recomputed[key], metrics[key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'archived Model B metric mismatch: {key}')
    destination.mkdir()
    write_json(destination / 'checkpoint_manifest.json', dict(model_b, published_artifacts={
        p: artifacts[p] for p in paths
    }))
    write_json(destination / 'node_threshold.json', read_json(root / paths[2]))
    return dict(recomputed, **metrics, provenance='archived Model B official scores')


def verify_test_windows(source, model_b, status):
    root = Path(model_b['historical'])
    if source.dataset == 'THEIA_E3':
        receipt = 'test_source_sha256.json'
    else:
        receipt = 'acceptance/data_audit.json'
    if sha256(root / receipt) != read_json(root / 'result_sha256.json')[receipt]:
        raise ValueError('archived TEST source receipt changed')
    saved = read_json(root / receipt)
    expected = saved if source.dataset == 'THEIA_E3' else {
        h['path']: h['sha256'] for h in saved['windows'] if h['split'] == 'test'
    }
    actual = {str(p) for p in source.paths['test']}
    if actual != expected.keys():
        raise ValueError('TEST windows differ from the archived Model B evaluation')
    for index, path in enumerate(sorted(actual), 1):
        if sha256(path) != expected[path]:
            raise ValueError(f'TEST input bytes changed: {path}')
        if index % 20 == 0:
            status(window=index, test_windows=len(actual))


def evaluate(source, base, nta, device, frozen_path, frozen, dest, status):
    eval_started, eval_cpu = perf_counter(), process_time()
    verify_profiles(frozen, frozen_path, source)
    status(stage='VERIFY_TEST_WINDOWS', test_read=True)
    source.open_test(frozen)
    hash_started = perf_counter()
    verify_test_windows(source, frozen['model_b'], status)
    input_hash_seconds = perf_counter() - hash_started
    nodes = source.nodes()
    scores, counts, runtime = {}, {}, {}
    for name, cfg, mapping in [('M0', base, {'S1': 'M0_S1'}), ('M1', nta, {'S0': 'M1', 'S1': 'M2'})]:
        status(stage='TEST_SCORES', model=name, test_read=True, batch=0, scored_events=0,
               test_events=sum(h['events'] for h in source.headers if h['split'] == 'test'),
               scoring_started_at=None)
        values, observed, telemetry = score_test_profile(
            source, cfg, device, nodes, nta.nta.scoring, frozen_path / name,
            frozen['profiles'][name], dest, mapping, status
        )
        if counts and counts != observed:
            raise ValueError('candidate profiles scored different TEST endpoint streams')
        counts = observed
        scores.update(values)
        runtime[name] = telemetry
    # The single label read occurs after every experimental score stream has closed.
    source.raw_cache.clear()
    source._test_maps.clear()
    gc.collect()
    status(stage='TEST_METRICS')
    label_file = source.manifest_path.parent / 'ground_truth_nodes.pkl'
    with label_file.open('rb') as handle:
        labels = {int(node) for node in pickle.load(handle)}
    model_b = frozen['model_b']
    results = {'M0': archived_results(model_b, counts, labels, dest / 'M0')}
    thresholds = {candidate: frozen['profiles'][model]['modes'][mode]['threshold']
                  for candidate, model, mode in [('M0_S1', 'M0', 'S1'), ('M1', 'M1', 'S0'), ('M2', 'M1', 'S1')]}
    for name, values in scores.items():
        if values.keys() != counts.keys():
            raise ValueError('score mode changed the observed node universe')
        threshold = thresholds[name]
        rows = [dict(node_id=n, score=s, y_hat=int(s > threshold), y_true=int(n in labels),
                     endpoint_contributions=counts[n]) for n, s in sorted(values.items())]
        with gzip.open(dest / name / 'node_predictions.csv.gz', 'xt', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        results[name] = dict(summarize_nodes(rows, counts), ground_truth_nodes_total=len(labels),
                             ground_truth_outside_test_universe=len(labels - values.keys()), threshold=threshold)
    status(stage='TEST_EXPORT_AUDIT')
    started = perf_counter()
    test_headers = [h for h in source.headers if h['split'] == 'test']
    expected_events = sum(h['events'] for h in test_headers)
    event_audits = {}
    for name, values in scores.items():
        artifact = dest / name
        audit = audit_events(artifact / 'event_predictions.csv.gz', mode='S0' if name == 'M1' else 'S1',
                             first_event=test_headers[0]['global_offset'], event_count=expected_events,
                             expected_scores=values)
        confusion = audit_nodes(artifact / 'node_predictions.csv.gz', values, counts, labels, thresholds[name])
        if any(results[name][key] != value for key, value in confusion.items()):
            raise ValueError('TEST readback confusion matrix differs from official metrics')
        event_audits[name] = dict(audit, confusion=confusion)
    write_json(dest / 'export_audit.json', dict(profiles=event_audits,
               input_hash_seconds=input_hash_seconds, independent_audit_seconds=perf_counter()-started))
    for name, result in results.items():
        write_json(dest / name / 'metrics.json', dict(result, test_status='EXPLORATORY_CONDITIONAL'))
    write_json(dest / 'evaluation_summary.json', dict(test_status='EXPLORATORY_CONDITIONAL',
               scores=results, runtime=runtime, ground_truth_sha256=sha256(label_file),
               evaluation_wall_seconds=perf_counter()-eval_started,
               evaluation_cpu_seconds=process_time()-eval_cpu))
