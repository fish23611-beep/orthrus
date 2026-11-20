"""P5-19 paired contract, epoch training, VAL selection and immutable references."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from datetime import datetime, timezone
from itertools import islice
from time import perf_counter

import numpy as np
import torch

from runtime.runtime_profiler import get_profiler

from .rcd_realdata import configuration
from .paired_data import MappedHistory, PairedWindowSource, scoring_history, sha256
from .experiment_utils import sanitized_config, stable_config_hash

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {'A': 'control', 'B': 'aux', 'C': 'relation', 'D': 'fusion'}
SELECTION = {'A': 'val_type_ce', 'B': 'val_joint_loss'}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def git_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def config_for(dataset, output, model, epochs, seed=0):
    if seed != 0:
        raise ValueError('P5-19 first round permits seed 0 only')
    cfg = configuration(dataset, output, seed, EXPERIMENTS[model])
    cfg.detection.gnn_training.num_epochs = epochs
    return cfg


def require_training(model):
    if model not in ('A', 'B', 'M1'):
        raise ValueError('C/D refuse independent training; reuse frozen B checkpoint')


def seed_all(seed, device):
    random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def parameter_digests(model, shared_only=False):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in model.state_dict().items()
            if not shared_only or k.startswith(('encoder.', 'edge_decoder.'))}


def build(source, cfg, device, nodes):
    from factory import build_model
    from .time_gap import TimeGapStatistics
    sample = next(source.batches('train', cfg))
    seed_all(cfg.rcd.seed, device)
    return build_model(sample, device, cfg, int(nodes.max())+1,
                       TimeGapStatistics.load(source.statistics_path), history_node_ids=nodes)


def validate_config(cfg, name):
    expected = dict(beta=.1, temperature=.2, k_train=4, k_eval=4, fusion_alpha=.5,
                    min_relation_reference=2, score_mode={'C':'relation','D':'fusion'}.get(name,'type'),
                    enabled=name != 'A', inference_only=name in ('C','D'))
    if any(getattr(cfg.rcd,k) != v for k,v in expected.items()):
        raise ValueError('P5-19 frozen RCD hyperparameters changed')
    if (cfg.node_aggregation.method, cfg.node_aggregation.topk, cfg.node_aggregation.include_dst,
        cfg.node_aggregation.score_field, cfg.node_threshold.method, cfg.node_threshold.quantile) != (
            'topk_mean',5,True,'score_calibrated','validation_quantile',.999):
        raise ValueError('P5-19 frozen node scoring contract changed')
    if cfg.detection.gnn_training.encoder.batch_size != 512:
        raise ValueError('P5-19 paired batch budget must remain 512')


def paired_contract(source, output, epochs, seed, device, nodes):
    a, b = (config_for(source.dataset, output/x, x, epochs, seed) for x in ('A', 'B'))
    validate_config(a,'A'); validate_config(b,'B')
    ca, cb = (sanitized_config(c) for c in (a, b))
    resolved = {'A':ca,'B':cb}
    for name in ('C','D'):
        cfg = config_for(source.dataset,output/name,name,epochs,seed)
        validate_config(cfg,name)
        plain = sanitized_config(cfg)
        if plain['detection']['gnn_training'] != cb['detection']['gnn_training'] or any(
            value != cb['rcd'][key] for key,value in plain['rcd'].items() if key not in ('score_mode','inference_only')
        ):
            raise ValueError('B/C/D shared training/checkpoint identity changed')
        resolved[name] = plain
    if ca['detection']['gnn_training'] != cb['detection']['gnn_training']:
        raise ValueError('A/B training architecture/budget differs')
    ma = build(source, a, device, nodes); da = parameter_digests(ma, True)
    del ma
    mb = build(source, b, device, nodes); db = parameter_digests(mb, True)
    del mb
    if da != db:
        raise ValueError('A/B initial shared parameters differ')
    return dict(version='p5_19_v1', dataset=source.dataset, seed=seed, epochs=epochs,
                batch_size=a.detection.gnn_training.encoder.batch_size,
                optimizer='Adam', lr=a.detection.gnn_training.lr,
                weight_decay=a.detection.gnn_training.weight_decay, scheduler=None,
                beta=.1, temperature=.2, k_train=4, k_eval=4, fusion_alpha=.5,
                node_aggregation='topk_mean', topk=5, include_dst=True,
                threshold='normal_VAL_quantile', quantile=.999,
                primary_selection=SELECTION, sensitivity='B val_type_ce (Type-only)',
                bcd_checkpoint='B minimum VAL joint loss, earliest epoch on ties',
                test_status='EXPLORATORY_CONDITIONAL',
                history='reset each epoch; no skipped warmup targets; reset + full TRAIN replay before VAL; TRAIN+VAL replay before TEST; same source-window batch boundaries',
                node_universe='all src/dst observed in fixed TEST events, include both endpoints; never filter missing relation evidence',
                train_order_sha256=source.order_hash(), initial_shared_parameters=da,
                initial_shared_parameters_match=True, source_identity=source.identity(),
                resolved=resolved,
                code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'src/mstc').glob('*.py'))} |
                            {str(ROOT.joinpath(p).relative_to(ROOT)):sha256(ROOT/p) for p in ('src/model.py','src/factory.py','src/data_utils.py','src/detection/checkpoint_policy.py',
                                'scripts/run_p5_19_paired.py','scripts/launch_p5_19_paired_training.sh')})


def replay(model, source, cfg, splits=('train',)):
    """Rebuild graph and candidate directory; no unused GNN computation."""
    started = perf_counter(); events = 0
    model.eval(); model.reset_state()
    for split in splits:
        # Replay has no forward pass or per-microbatch history consumer. The
        # original ordering and global IDs are preserved through each chunk.
        batches = (source.batches(split, cfg, rows_per_chunk=4096)
                   if type(source) is PairedWindowSource else source.batches(split, cfg))
        for batch in batches:
            if hasattr(model, 'candidate_sampler'):
                model.candidate_sampler.observe_batch(batch)
            model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
            events += batch.num_events
    return dict(events=events, seconds=perf_counter()-started)


def stage_rcd_batch(batch, device, *, inference=False):
    # Candidate sampling, graph history and event identities use the CPU batch.
    fields = ('x_src', 'x_dst', 'edge_type')
    if not inference:
        fields += ('edge_index',)  # Node Tail uses the endpoints on the model device.
    return copy(batch).to(device, *fields)


NTA_INPUTS = ('global_event_index', 't', 'src', 'dst', 'src_type', 'dst_type', 'edge_type_index')
NTA_FLOATS = ('loss_type', 'score_relation', 'loss_rcd', 'score_nta', 'nta_relation_evidence')
NTA_RECORD_FIELDS = ('event_index', 'time', 'srcnode', 'dstnode', 'src_type', 'dst_type',
                     'edge_type_index', 'score_raw', 'loss_type', 'score_relation',
                     'loss_rcd', 'relation_valid', 'candidate_count', 'loss_joint', 'score_nta',
                     'nta_relation_evidence', 'nta_candidate_count', 'nta_cold')


def score_nta_arrays(model, batch, full, device, scoring, *, strict=False):
    out = model(stage_rcd_batch(batch, device, inference=True), full, inference=True, nta_scoring=scoring,
                cpu_batch=batch, include_logits=False)
    floats = torch.stack([out[key] for key in NTA_FLOATS]).detach().cpu().numpy()
    counts = torch.stack([out[key] for key in ('candidate_count', 'nta_candidate_count',
                                               'relation_valid', 'nta_cold')]).detach().cpu().numpy()
    finite_relation = np.isfinite(floats[1])
    valid = counts[2] != 0
    if not np.isfinite(floats[0]).all() or (strict and np.any(valid & ~finite_relation)):
        raise ValueError('nonfinite scores')
    return floats, counts[0], counts[1], valid & finite_relation, counts[3] != 0


def score_nta_records(model, batch, full, device, scoring, *, strict=False):
    return nta_records_from_arrays(batch, score_nta_arrays(model, batch, full, device, scoring, strict=strict))


def nta_records_from_arrays(batch, arrays):
    return [dict(zip(NTA_RECORD_FIELDS, row)) for row in nta_rows(batch, arrays)]


def nta_rows(batch, arrays):
    floats, count, nta_count, valid, cold = arrays
    columns = [getattr(batch, key).tolist() for key in NTA_INPUTS]
    columns.extend(floats.tolist())
    columns.extend(col.tolist() for col in (count, nta_count, valid, cold))
    return [
        (index, time, src, dst, st, dt, edge, ce, ce, score_rel if valid else None,
         rcd if valid else None, valid, count if valid else 0, ce+.1*rcd if valid else ce,
         nta, evidence, nta_count, cold)
        for index, time, src, dst, st, dt, edge, ce, score_rel, rcd, nta, evidence,
        count, nta_count, valid, cold in zip(*columns)
    ]


def score_batches(model, source, cfg, split, full, device, tracker=None, *, nta_scoring=None, strict=False):
    model.eval()
    if nta_scoring is not None and tracker is None:
        full = scoring_history(full)
    with torch.no_grad():
        for batch in source.batches(split, cfg):
            if nta_scoring is not None and tracker is None:
                yield score_nta_records(model, batch, full, device, nta_scoring, strict=strict)
                continue
            kwargs = {'nta_scoring': nta_scoring} if nta_scoring is not None else {}
            out = model(batch.to(device), full, inference=True, **kwargs)
            out = {k: v.detach().cpu() for k, v in out.items() if isinstance(v, torch.Tensor)}
            batch = batch.cpu()
            n = batch.num_events
            records = []
            for i in range(n):
                valid = bool(out['relation_valid'][i]) if 'relation_valid' in out else False
                if nta_scoring is not None and valid:
                    valid = math.isfinite(float(out['score_relation'][i]))
                r = dict(event_index=int(batch.global_event_index[i]), time=int(batch.t[i]),
                         srcnode=int(batch.src[i]), dstnode=int(batch.dst[i]),
                         src_type=int(batch.src_type[i]), dst_type=int(batch.dst_type[i]),
                         edge_type_index=int(batch.edge_type_index[i]),
                         score_raw=float(out['score_raw'][i]), loss_type=float(out['loss_type'][i]),
                         score_relation=float(out['score_relation'][i]) if valid else None,
                         loss_rcd=float(out['loss_rcd'][i]) if valid else None,
                         relation_valid=valid, candidate_count=int(out['candidate_count'][i]) if valid else 0)
                r['loss_joint']=r['loss_type']+.1*r['loss_rcd'] if valid else r['loss_type']
                if not math.isfinite(r['loss_type']) or (valid and not math.isfinite(r['score_relation'])):
                    raise ValueError('nonfinite scores')
                if nta_scoring is not None:
                    r.update(score_nta=float(out['score_nta'][i]),
                             nta_relation_evidence=float(out['nta_relation_evidence'][i]),
                             nta_candidate_count=int(out['nta_candidate_count'][i]),
                             nta_cold=bool(out['nta_cold'][i]))
                if tracker is not None:
                    r.update(tracker.observe(r['srcnode'], r['edge_type_index'], r['dstnode']))
                records.append(r)
            yield records


def val_objective(chunks):
    types = relations = 0.; events = valid = 0
    for records in chunks:
        types += math.fsum(r['loss_type'] for r in records); events += len(records)
        rr = [r['loss_rcd'] for r in records if r['relation_valid']]
        relations += math.fsum(rr); valid += len(rr)
    if not events:
        raise ValueError('empty VAL')
    return dict(val_type_ce=types/events,
                val_joint_loss=types/events+.1*relations/valid if valid else types/events,
                val_rcd=relations/valid if valid else None, val_events=events, val_rcd_valid=valid)


def select_references(rows, model):
    require_training(model)
    if not rows or any(not math.isfinite(r[k]) for r in rows for k in ('val_type_ce','val_joint_loss')):
        raise ValueError('invalid VAL selection input')
    # Stable chronological order: earliest epoch wins ties, independent of filesystem ordering.
    ordered = sorted(rows, key=lambda r:r['epoch'])
    refs = {k:min(ordered, key=lambda r:r[k])['checkpoint'] for k in ('val_type_ce','val_joint_loss')}
    return dict(primary=refs[SELECTION.get(model, 'val_joint_loss')], **refs)


def check_ref(ref):
    if sha256(ref['path']) != ref['sha256']:
        raise ValueError('checkpoint hash mismatch')


def train_model(source, output, model_name, cfg, device, nodes, contract, status, resume=None,
                monitor=None, capture_val=None, stop_requested=None):
    from data_utils import save_training_checkpoint, load_training_checkpoint
    require_training(model_name)
    dest = output/model_name; dest.mkdir()
    write_json(dest/'config_resolved.json', sanitized_config(cfg))
    model = build(source, cfg, device, nodes)
    actual = parameter_digests(model, True)
    if actual != contract['initial_shared_parameters']:
        raise ValueError('initial parameters no longer match contract')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.detection.gnn_training.lr,
                                 weight_decay=cfg.detection.gnn_training.weight_decay)
    full = MappedHistory(source, cfg)
    rows = []
    pending = None
    recover = stop_requested is not None and model_name == 'M1' and isinstance(source, PairedWindowSource)
    if resume:
        manifest_path = Path(resume)/model_name/'training_manifest.json'
        if manifest_path.exists():
            prior = json.loads(manifest_path.read_text())
            if prior['model'] != model_name or prior['train_order_sha256'] != source.order_hash():
                raise ValueError('resume model/train order changed')
            rows = prior['epochs']
        if [r['epoch'] for r in rows] != list(range(1,len(rows)+1)) or len(rows) > cfg.detection.gnn_training.num_epochs:
            raise ValueError('resume receipt has an invalid epoch sequence/budget')
        for row in rows:
            check_ref(row['checkpoint'])
        if rows:
            restored = load_training_checkpoint(model, rows[-1]['checkpoint']['path'], optimizer=optimizer,
                                                cfg=cfg, map_location='cpu', restore_rng=True)
            if not restored['complete'] or restored['epoch'] != rows[-1]['epoch']:
                raise ValueError('resume requires a complete checkpoint for the last epoch')
        recovery_file = Path(resume)/model_name/'recovery.json'
        if recover and recovery_file.exists():
            candidate = json.loads(recovery_file.read_text())
            if candidate['epoch'] == len(rows) + 1 <= cfg.detection.gnn_training.num_epochs:
                if candidate['train_order_sha256'] != source.order_hash():
                    raise ValueError('恢复回执的 TRAIN 顺序不一致')
                pending = candidate

    for epoch in range(len(rows)+1, cfg.detection.gnn_training.num_epochs+1):
        started = perf_counter(); model.reset_state(); model.train()
        status(stage='TRAIN', model=model_name, epoch=epoch, batch=0, events=0)
        batches = events = 0; total = 0.
        node_tail_total = 0.
        collect = model_name == 'M1' and isinstance(source, PairedWindowSource)
        batch_stream = (source.training_batches(cfg, profile=True, device=device)
                        if collect else source.batches('train', cfg))
        window_times = defaultdict(Counter)
        profiler = get_profiler()
        profiling = profiler.timing_active
        recorded_train_seconds = 0.
        last_event_index = None

        def save_recovery(resume_stage):
            checkpoint_dir = dest/f'recovery_{epoch:03d}_{batches:06d}'
            checkpoint_dir.mkdir()
            save_training_checkpoint(model, optimizer, epoch, str(checkpoint_dir), cfg=cfg)
            checkpoint = checkpoint_dir/'checkpoint.pt'
            receipt = dict(epoch=epoch, resume_stage=resume_stage, batches=batches, events=events,
                           total=total, node_tail_total=node_tail_total, last_event_index=last_event_index,
                           train_seconds=recorded_train_seconds + perf_counter()-started,
                           train_order_sha256=source.order_hash(), window_times=dict(window_times),
                           checkpoint=dict(path=str(checkpoint.resolve()), sha256=sha256(checkpoint)))
            if resume_stage == 'TRAIN':
                tail = checkpoint_dir/'node_tail.pt'
                torch.save(dict(counts=model.node_tail.counts, tops=model.node_tail.tops), tail)
                receipt['tail'] = dict(path=str(tail.resolve()), sha256=sha256(tail))
            write_json(dest/'recovery.json', receipt)
            return receipt

        if pending is not None:
            batches, events = pending['batches'], pending['events']
            total, node_tail_total = pending['total'], pending['node_tail_total']
            last_event_index = pending['last_event_index']
            window_times.update({int(k): Counter(v) for k, v in pending['window_times'].items()})
            recorded_train_seconds = pending['train_seconds']
            check_ref(pending['checkpoint'])
            if pending['resume_stage'] == 'TRAIN':
                check_ref(pending['tail'])
                tail = torch.load(pending['tail']['path'], map_location=device, weights_only=True)
                restored_events = 0
                restored_last = None
                for batch in islice(batch_stream, batches):
                    model.candidate_sampler.observe_batch(batch)
                    model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
                    restored_events += batch.num_events
                    restored_last = int(batch.global_event_index[-1])
                if (restored_events, restored_last) != (events, last_event_index):
                    raise ValueError('恢复的 TRAIN 历史前缀不完整')
                model.node_tail.counts, model.node_tail.tops = tail['counts'], tail['tops']
            elif pending['resume_stage'] == 'VAL':
                train_headers = [h for h in source.active if h['split'] == 'train']
                size = cfg.detection.gnn_training.encoder.batch_size
                expected_events = sum(h['selected_events'] for h in train_headers)
                expected_batches = sum((h['selected_events'] + size - 1)//size for h in train_headers)
                last = train_headers[-1]
                if (events, batches, last_event_index) != (
                    expected_events, expected_batches, last['global_offset']+last['selected_events']-1
                ):
                    raise ValueError('恢复回执没有覆盖完整 TRAIN')
                batch_stream = iter(())
            else:
                raise ValueError('未知的恢复阶段')
            restored = load_training_checkpoint(model, pending['checkpoint']['path'], optimizer=optimizer,
                                                cfg=cfg, map_location='cpu', restore_rng=True)
            if not restored['complete'] or restored['epoch'] != epoch:
                raise ValueError('TRAIN 恢复 checkpoint 无效')
            write_json(dest/'recovery.json', pending)
            status(stage='TRAIN', model=model_name, epoch=epoch, batch=batches, events=events,
                   restored_boundary=pending['resume_stage'], recovery=pending)
            resumed_val = pending['resume_stage'] == 'VAL'
            pending = None
        else:
            resumed_val = False
        if profiling:
            stream = profiler.profile_batches(batch_stream)
        else:
            stream = ((batch, None) for batch in batch_stream)
        for batch, token in stream:
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            audit = monitor is not None and model_name == 'M1' and batches < 8
            if profiling:
                profiler.record_basic_batch_stat('epoch', epoch)
                profiler.record_basic_batch_stat('window_id', getattr(batch, 'source_window', -1))
                profiler.record_basic_batch_stat('event_count', batch.num_events)
                profiler.record_basic_batch_stat('cumulative_history_size', events)
            with profiler.timer('training.h2d', detail=True), profiler.cuda_timer('training.h2d_cuda'):
                staged = stage_rcd_batch(batch, device) if model_name == 'M1' else batch.to(device)
            with profiler.timer('training.forward', detail=True), profiler.cuda_timer('training.forward_cuda'):
                if model_name == 'M1':
                    result = model(staged, full, return_event_losses=audit, cpu_batch=batch)
                else:
                    result = model(staged, full)
            if audit:
                monitor(model, staged, result, epoch, batches)
            with profiler.timer('training.loss_read_wait', detail=True):
                loss = result['loss']
                if model_name == 'M1':
                    # Keep one D2H read and the original Python summation order.
                    value, tail = torch.stack((loss.detach(), result['loss_node_tail'].detach())).tolist()
                    node_tail_total += tail
                else:
                    value = float(loss.detach())
                if not math.isfinite(value):
                    raise ValueError('nonfinite training loss')
            backward_started = perf_counter()
            with profiler.timer('training.backward', detail=True), profiler.cuda_timer('training.backward_cuda'):
                loss.backward()
            adam_started = perf_counter()
            with profiler.timer('training.adam', detail=True), profiler.cuda_timer('training.adam_cuda'):
                optimizer.step()
            if collect:
                window = window_times[batch.source_window]
                window.update(batches=1, events=batch.num_events,
                              input_read_parse_seconds=batch.input_read_parse_seconds,
                              window_load_seconds=batch.source_window_load_seconds,
                              forward_and_value_read_wall=backward_started-step_started,
                              backward_host_seconds=adam_started-backward_started,
                              adam_host_seconds=perf_counter()-adam_started)
                window.update({k: t for k, t in result['rcd_diagnostics'].items() if k.endswith('_seconds')})
            if profiling and 'rcd_diagnostics' in result:
                for name, seconds in result['rcd_diagnostics'].items():
                    if profiler.detail_active and name.endswith('_seconds'):
                        profiler.record(f'training.rcd.{name}', seconds)
            events += batch.num_events; batches += 1; total += value*batch.num_events
            if recover:
                last_event_index = int(batch.global_event_index[-1])
                if stop_requested():
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    status(stage='TRAIN_SAFE_STOP', model=model_name, epoch=epoch, batch=batches,
                           events=events, recovery=save_recovery('TRAIN'))
                    raise InterruptedError('已保存可恢复 TRAIN 边界')
            if batches % 100 == 0 or (recover and batch.source_window_last):
                with profiler.timer('training.status_log'):
                    status(stage='TRAIN', model=model_name, epoch=epoch, batch=batches, events=events,
                           **({'window_id': batch.source_window} if collect else {}))
            if profiling:
                if profiler.detail_active and device.type == 'cuda':
                    profiler.record_batch_stat('cuda_allocated_bytes', torch.cuda.memory_allocated(device), unit='bytes')
                    profiler.record_batch_stat('cuda_reserved_bytes', torch.cuda.memory_reserved(device), unit='bytes')
                profiler.end_batch(token, 'training.T_total_batch')
            if collect and batch.source_window_last:
                window['window_wall_seconds'] = perf_counter() - batch.source_window_started
                if profiling:
                    with (dest / 'train_windows_profile.jsonl').open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(dict(dataset=source.dataset, epoch=epoch,
                                                     window_id=batch.source_window, batch_id=batches,
                                                     cumulative_history_size=events, **window)) + '\n')
        train_seconds = recorded_train_seconds if resumed_val else recorded_train_seconds + perf_counter()-started
        boundary = {}
        if recover:
            receipt = json.loads((dest/'recovery.json').read_text()) if resumed_val else save_recovery('VAL')
            boundary['recovery'] = receipt
        status(stage='TRAIN_COMPLETE', model=model_name, epoch=epoch, batch=batches, events=events, **boundary)
        status(stage='VAL', model=model_name, epoch=epoch, batch=0)
        replay_receipt = replay(model, source, cfg)
        val_started = perf_counter()
        if capture_val is None:
            metrics = val_objective(score_batches(model, source, cfg, 'val', full, device))
        else:
            metrics = capture_val(model, full, epoch, rows)
        val_seconds = perf_counter() - val_started
        status(stage='VAL_COMPLETE', model=model_name, epoch=epoch, val_events=metrics['val_events'])
        if model_name == 'A':
            metrics['val_joint_loss'] = metrics['val_type_ce']  # RCD not applicable for control
        metrics['val_joint_applicable'] = model_name in ('B', 'M1')
        checkpoint_dir = dest/f'epoch_{epoch:03d}'; checkpoint_dir.mkdir()
        checkpoint_started = perf_counter()
        save_training_checkpoint(model, optimizer, epoch, str(checkpoint_dir), cfg=cfg)
        checkpoint = checkpoint_dir/'checkpoint.pt'
        row = dict(epoch=epoch, **metrics, train_events=events, train_batches=batches,
                   train_mean_objective=total/events, train_seconds=train_seconds,
                   replay=replay_receipt, val_seconds=val_seconds,
                   checkpoint_save_seconds=perf_counter()-checkpoint_started, epoch_seconds=perf_counter()-started,
                   checkpoint=dict(path=str(checkpoint.resolve()),sha256=sha256(checkpoint),epoch=epoch,
                                   model=model_name,config_hash=stable_config_hash(cfg)))
        if model_name == 'M1':
            row['train_mean_node_tail'] = node_tail_total / batches
        if collect:
            profile_path = checkpoint_dir / 'train_windows_profile.json'
            write_json(profile_path, dict(window_times))
            row['train_windows_profile'] = str(profile_path)
        rows.append(row)
        receipt = dict(model=model_name, epochs=rows, selection=select_references(rows, model_name),
                       complete=epoch == cfg.detection.gnn_training.num_epochs,
                       train_order_sha256=source.order_hash())
        write_json(dest/'training_manifest.json', receipt)
        print(json.dumps(dict(model=model_name, **row), ensure_ascii=False), flush=True)
        status(stage='SELECT_CHECKPOINT', model=model_name, epoch=epoch, checkpoint=row['checkpoint'])
    receipt = dict(model=model_name, epochs=rows, selection=select_references(rows, model_name),
                   complete=len(rows) == cfg.detection.gnn_training.num_epochs,
                   train_order_sha256=source.order_hash())
    write_json(dest/'training_manifest.json', receipt)
    return receipt
