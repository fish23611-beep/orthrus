"""P5-19 paired contract, epoch training, VAL selection and immutable references."""
from __future__ import annotations

from contextlib import nullcontext

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import torch

from .rcd_realdata import configuration
from .paired_data import MappedHistory, sha256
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
    if model not in ('A', 'B'):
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
        for batch in source.batches(split, cfg):
            if hasattr(model, 'candidate_sampler'):
                model.candidate_sampler.observe_batch(batch)
            model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
            events += batch.num_events
    return dict(events=events, seconds=perf_counter()-started)


def score_batches(model, source, cfg, split, full, device, tracker=None):
    model.eval()
    with torch.no_grad():
        from .evaluation_runtime import phase
        for batch in source.batches(split, cfg):
            with phase('h2d'):
                batch = batch.to(device)
            with phase('forward_wall'):
                out = model(batch, full, inference=True)
            with phase('d2h_and_sync'):
                out = {k: v.detach().cpu() for k, v in out.items() if isinstance(v, torch.Tensor)}
                batch = batch.cpu()
            with phase('score_collection'):
                records = _score_records(batch, out, tracker)
            yield records


def _score_records(batch, out, tracker=None):
    """Materialize scalar columns once; preserve record order and Python floats."""
    columns = {name: getattr(batch, name).tolist() for name in
               ('global_event_index', 't', 'src', 'dst', 'src_type', 'dst_type', 'edge_type_index')}
    scores = {name: out[name].tolist() for name in
              ('score_raw', 'loss_type', 'score_relation', 'loss_rcd', 'relation_valid', 'candidate_count')
              if name in out}
    records = []
    for i in range(batch.num_events):
        valid = scores['relation_valid'][i] if 'relation_valid' in scores else False
        r = dict(event_index=columns['global_event_index'][i], time=columns['t'][i],
                 srcnode=columns['src'][i], dstnode=columns['dst'][i],
                 src_type=columns['src_type'][i], dst_type=columns['dst_type'][i],
                 edge_type_index=columns['edge_type_index'][i],
                 score_raw=scores['score_raw'][i], loss_type=scores['loss_type'][i],
                 score_relation=scores['score_relation'][i] if valid else None,
                 loss_rcd=scores['loss_rcd'][i] if valid else None,
                 relation_valid=valid, candidate_count=scores['candidate_count'][i] if valid else 0)
        r['loss_joint'] = r['loss_type']+.1*r['loss_rcd'] if valid else r['loss_type']
        if not math.isfinite(r['loss_type']) or (valid and not math.isfinite(r['score_relation'])):
            raise ValueError('nonfinite scores')
        if tracker is not None:
            r.update(tracker.observe(r['srcnode'], r['edge_type_index'], r['dstnode']))
        records.append(r)
    return records


def validation_objective(model, source, cfg, full, device):
    """Same per-batch math.fsum and cross-batch additions as val_objective.

    The training selector needs only losses/validity. Do not construct event
    export records or copy unused logits/candidate features back to the CPU.
    No changes to model forward, replay, or checkpoint selection.
    """
    model.eval()
    types = relations = 0.; events = valid = 0
    with torch.no_grad():
        for batch in source.batches('val', cfg):
            out = model(batch.to(device), full, inference=True)
            losses = out['loss_type'].detach().cpu().tolist()
            flags = out['relation_valid'].detach().cpu().tolist() if 'relation_valid' in out else [False]*len(losses)
            relation_losses = out['loss_rcd'].detach().cpu().tolist() if 'loss_rcd' in out else [None]*len(losses)
            scores = out['score_relation'].detach().cpu().tolist() if 'score_relation' in out else [None]*len(losses)
            if any(not math.isfinite(x) for x in losses) or any(
                    flag and not math.isfinite(score) for flag, score in zip(flags, scores)):
                raise ValueError('nonfinite scores')
            types += math.fsum(losses); events += len(losses)
            rr = [loss for flag, loss in zip(flags, relation_losses) if flag]
            relations += math.fsum(rr); valid += len(rr)
    if not events:
        raise ValueError('empty VAL')
    return dict(val_type_ce=types/events,
                val_joint_loss=types/events+.1*relations/valid if valid else types/events,
                val_rcd=relations/valid if valid else None, val_events=events, val_rcd_valid=valid)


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
    return dict(primary=refs[SELECTION[model]], **refs)


def check_ref(ref):
    if sha256(ref['path']) != ref['sha256']:
        raise ValueError('checkpoint hash mismatch')


def train_model(source, output, model_name, cfg, device, nodes, contract, status, resume=None):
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
    if resume:
        manifest_path = Path(resume)/model_name/'training_manifest.json'
        if manifest_path.exists():
            prior_manifest = json.loads(manifest_path.read_text())
            if prior_manifest['model'] != model_name or prior_manifest['train_order_sha256'] != source.order_hash():
                raise ValueError('resume model/train order changed')
            rows = prior_manifest['epochs']
        # No completed epoch receipt (including an unstarted B): restart this model
        # in the new destination; never consume orphan/partial checkpoint files.
        if [r['epoch'] for r in rows] != list(range(1,len(rows)+1)) or len(rows) > cfg.detection.gnn_training.num_epochs:
            raise ValueError('resume receipt has an invalid epoch sequence/budget')
        for row in rows:
            check_ref(row['checkpoint'])
            if row['checkpoint']['epoch'] != row['epoch'] or row['checkpoint']['model'] != model_name or row['checkpoint']['config_hash'] != stable_config_hash(cfg):
                raise ValueError('resume checkpoint metadata/config changed')
        if rows:
            restored = load_training_checkpoint(model, rows[-1]['checkpoint']['path'], optimizer=optimizer,
                                                cfg=cfg, map_location='cpu', restore_rng=True)
            if not restored['complete'] or restored['epoch'] != rows[-1]['epoch']:
                raise ValueError('resume requires complete matching epoch/Adam/RNG')
    cache = None
    cache_root = os.environ.get('MSTC_CANDIDATE_CACHE_DIR')
    if cache_root and model_name == 'B':
        from .candidate_cache import attach_candidate_cache
        cache = attach_candidate_cache(model.candidate_sampler, source, cfg, cache_root,
            max_bytes=int(os.environ.get('MSTC_CANDIDATE_CACHE_MAX_BYTES',str(4*1024**3))))
    write_json(dest/'static_input_receipt.json',dict(
        dense_history=getattr(full,'dense_receipt',{}),
        candidate_cache=None if cache is None else dict(namespace=cache.namespace,stats=cache.stats)))
    # Resume from a completed epoch into a fresh destination; no mid-epoch approximation.
    for epoch in range(len(rows)+1, cfg.detection.gnn_training.num_epochs+1):
        started = perf_counter(); model.reset_state(); model.train()
        status(stage='TRAIN', model=model_name, epoch=epoch, batch=0, events=0)
        batches = events = 0; total = 0.
        pipeline = None
        setting = os.environ.get('MSTC_TRAIN_PIPELINE', '0')
        if setting not in ('0', '1'):
            raise ValueError('MSTC_TRAIN_PIPELINE must be 0 or 1')
        batch_iterator = source.batches('train', cfg)
        if model_name == 'B' and setting == '1':
            from .train_pipeline import CandidatePrefetcher
            pipeline = CandidatePrefetcher(model, batch_iterator, cfg.rcd.k_train)
        with pipeline if pipeline is not None else nullcontext(batch_iterator) as epoch_batches:
            for batch in epoch_batches:
                optimizer.zero_grad(set_to_none=True)
                result = model(batch.to(device), full)
                loss = result['loss']
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite training loss')
                if pipeline is not None:
                    pipeline.prefetch_after_forward()
                loss.backward(); optimizer.step()
                events += batch.num_events; batches += 1; total += float(loss.detach())*batch.num_events
                if batches % 100 == 0:
                    status(stage='TRAIN', model=model_name, epoch=epoch, batch=batches, events=events,
                           cache_stats=None if cache is None else dict(cache.stats))
        train_seconds = perf_counter()-started
        status(stage='VAL', model=model_name, epoch=epoch)
        replay_receipt = replay(model, source, cfg)
        val_started = perf_counter()
        metrics = validation_objective(model, source, cfg, full, device)
        val_seconds = perf_counter()-val_started
        if model_name == 'A':
            metrics['val_joint_loss'] = metrics['val_type_ce']  # RCD not applicable for control
        metrics['val_joint_applicable'] = model_name == 'B'
        checkpoint_dir = dest/f'epoch_{epoch:03d}'; checkpoint_dir.mkdir()
        checkpoint_started = perf_counter()
        save_training_checkpoint(model, optimizer, epoch, str(checkpoint_dir), cfg=cfg)
        checkpoint = checkpoint_dir/'checkpoint.pt'
        checkpoint_sha256 = sha256(checkpoint)
        checkpoint_seconds = perf_counter()-checkpoint_started
        row = dict(epoch=epoch, **metrics, train_events=events, train_batches=batches,
                   train_mean_objective=total/events, train_seconds=train_seconds,
                   replay=replay_receipt, val_seconds=val_seconds, checkpoint_seconds=checkpoint_seconds, cache_stats=None if cache is None else dict(cache.stats), epoch_seconds=perf_counter()-started,
                   checkpoint=dict(path=str(checkpoint.resolve()),sha256=checkpoint_sha256,epoch=epoch,
                                   model=model_name,config_hash=stable_config_hash(cfg)))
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
