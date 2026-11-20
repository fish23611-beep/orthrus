#!/usr/bin/env python3
"""Run bounded normal verification, formal normal training or frozen TEST scoring."""

import argparse
import json
import os
from pathlib import Path
import resource
import signal
import shutil
import socket
import sys
import tempfile
from time import monotonic_ns, perf_counter, process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

import torch

from evidence.telemetry.device import cuda_mapping

from mstc.experiment_utils import sanitized_config, stable_config_hash
from mstc.nta_experiment import (OVERLAY, capture_normal_scores, configurations, distribution, evaluate, formal_model_b,
                                freeze_profile, read_json, verify_normal_freeze)
from mstc.paired_data import MappedHistory, PairedWindowSource, sha256
from mstc.paired_experiment import build, git_commit, now, parameter_digests, train_model, write_json
from runtime.runtime_profiler import TORCH_TRACE_MAX_ACTIVE_BATCHES, configure_profiler, finish_profiler


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight', 'smoke', 'train', 'refreeze', 'evaluate'))
    parser.add_argument('--dataset', choices=('THEIA_E3', 'THEIA_E5'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--one-epoch-pilot', action='store_true',
                        help='对完整正常数据运行单 Epoch 性能试运行')
    parser.add_argument('--max-events', type=int)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--frozen-run', type=Path)
    parser.add_argument('--reuse-b-freeze', type=Path, help='仅复用历史正式 B 的正常 VAL 分数')
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--paired-control', action='store_true', help='retrain vanilla B on the same smoke prefix')
    parser.add_argument('--profile-train-every', type=int, default=0, metavar='N',
                        help='record detailed TRAIN timings every N batches')
    parser.add_argument('--profile-kernel-batches', type=int, default=0,
                        help='collect a bounded Kineto trace of the first N TRAIN batches')
    args = parser.parse_args()
    if (args.profile_train_every < 0 or not 0 <= args.profile_kernel_batches <= TORCH_TRACE_MAX_ACTIVE_BATCHES or
            ((args.profile_train_every or args.profile_kernel_batches) and args.phase not in ('smoke', 'train'))):
        parser.error(f'TRAIN profiling requires smoke/train, nonnegative sample interval and up to {TORCH_TRACE_MAX_ACTIVE_BATCHES} kernel batches')
    if args.device == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.one_epoch_pilot and args.phase != 'train':
        parser.error('--one-epoch-pilot 仅用于 train')
    if args.phase == 'smoke':
        args.epochs = args.epochs if args.epochs is not None else 2
        args.max_events = args.max_events if args.max_events is not None else 4096
        args.max_windows = args.max_windows if args.max_windows is not None else 2
        if not (1 <= args.epochs <= 3 and 1 <= args.max_events <= 65536 and 1 <= args.max_windows <= 2):
            parser.error('smoke limits: 1–3 epochs, at most 65,536 events per split, at most two windows per split')
    elif any(x is not None for x in (args.epochs, args.max_events, args.max_windows)) or args.paired_control:
        parser.error('bounded settings are only available in smoke')
    else:
        args.epochs = 6
    if (args.phase in ('refreeze', 'evaluate')) != bool(args.frozen_run):
        parser.error('refreeze/evaluate require --frozen-run from a completed normal freeze')
    if args.reuse_b_freeze and args.phase not in ('train', 'preflight'):
        parser.error('--reuse-b-freeze is for full training and its preflight')
    if args.resume_run and args.phase not in ('train', 'smoke'):
        parser.error('--resume-run is for training')
    args.output = args.output.resolve()
    mount = Path('/mnt/datadisk')
    root = Path(os.environ.get('NTA_V3_ARTIFACT_ROOT',
                               '/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2')).resolve()
    if (not mount.is_mount() or not root.is_relative_to(mount)
            or not args.output.is_relative_to(root) or args.output == root):
        parser.error('Runtime-V3.2 输出必须放在已挂载的数据盘产物根目录下的独立跑次目录')
    return args


RESUME_CODE_MANIFEST = 'evidence/legacy-resume-code-sha256.json'
SCORING_COMPATIBILITY = 'evidence/frozen-scoring-compatibility.json'
VAL_TEST_COMPATIBILITY = 'evidence/val-test-scoring-compatibility.json'
P0_B_COMPATIBILITY = 'evidence/p0-b-val-compatibility.json'
RUNTIME_EVIDENCE = (
    'evidence/launch.sh', 'evidence/production-launch.sh', 'evidence/pilotctl.py',
    'evidence/joint.py', 'evidence/telemetry/device.py', 'evidence/telemetry/pilot_telemetry.py',
    'evidence/plans/THEIA_E3.json', 'evidence/plans/THEIA_E5.json',
)

# Exact hashes from fd3e1fb4. Every other file and every non-code contract field
# must still match, including the sampler binary, data, config and event order.
FROZEN_RUNTIME_SHA256 = {
    'scripts/run_mstc_rcd_nta.py': '985d1744716d3af7eea7816d92a4d5fd02d2c7af59328b9fa82b5187e7597b0b',
    'scripts/launch_mstc_rcd_nta.sh': '2ec8ca4ffe40246da57d26064fd358bc7dd80c76017b3cd678e0f07b5b328262',
    'scripts/supervise_nta_runtime.py': 'f3d4b1755fd6b5a6f7c57d75c67291047480b1017bee469bd6a5ed7a8b303561',
    'src/mstc/paired_experiment.py': '0afc43cebd22d60cf96159803feb241e4febb96442903c0f73b5efe7846934f8',
}


def matches_contract(prior, current):
    if prior == current:
        return True
    current_code = current['code_sha256']
    approved = read_json(ROOT / RESUME_CODE_MANIFEST)
    migrated_paths = set(RUNTIME_EVIDENCE) | (FROZEN_RUNTIME_SHA256.keys() & current_code.keys())
    if approved.keys() != migrated_paths or any(current_code.get(path) != digest for path, digest in approved.items()):
        return False
    frozen_code = dict(current_code)
    for path in (*RUNTIME_EVIDENCE, RESUME_CODE_MANIFEST):
        del frozen_code[path]
    frozen_code.update(FROZEN_RUNTIME_SHA256)
    return prior == dict(current, code_sha256=frozen_code)


def frozen_compatibility(prior, current):
    """Match scientific fields and an explicit, byte-pinned implementation pair."""
    if prior == current:
        return 'identical'
    transition = read_json(ROOT / VAL_TEST_COMPATIBILITY)
    code = current['code_sha256']
    if not all(code.get(path) == digest for path, digest in transition['optimized'].items()):
        raise ValueError('scoring implementation differs from the verified VAL/TEST optimization')
    previous_code = {path: digest for path, digest in code.items() if path != VAL_TEST_COMPATIBILITY}
    previous_code.update(transition['baseline'])
    current = dict(current, code_sha256=previous_code)
    if prior == current:
        return 'nta-inference-v1 to nta-val-test-v2'
    receipt = read_json(ROOT / SCORING_COMPATIBILITY)
    code = current['code_sha256']
    if not all(code.get(path) == digest for path, digest in receipt['optimized'].items()):
        raise ValueError('evaluation implementation differs from the verified optimization')
    baseline_code = {path: digest for path, digest in code.items()
                     if path != SCORING_COMPATIBILITY}
    baseline_code.update(receipt['baseline'])
    baseline = dict(current, code_sha256=baseline_code)
    if prior == baseline:
        return '221c913b to nta-inference-v1 to nta-val-test-v2'
    if matches_contract(prior, baseline):
        return 'fd3e1fb4 to 221c913b to nta-inference-v1 to nta-val-test-v2'
    raise ValueError('frozen run differs in source, config, runtime or unverified code')


def frozen_b_val_compatibility(prior, current):
    """Translate only the raw B VAL reuse contract, never an NTA resume."""
    if prior == current:
        return "identical"
    transition = read_json(ROOT / P0_B_COMPATIBILITY)
    code = current['code_sha256']
    runtime = current['sampler_runtime']
    if (runtime is None or runtime['binary_sha256'] != transition['optimized_native']
            or any(code.get(path) != digest for path, digest in transition['optimized'].items())):
        raise ValueError('B VAL 复用与已核验的 P0 实现不一致')
    baseline_code = {path: digest for path, digest in code.items() if path != P0_B_COMPATIBILITY}
    baseline_code.update(transition['baseline'])
    baseline_runtime = dict(runtime, binary_sha256=transition['baseline_native'])
    baseline = dict(current, code_sha256=baseline_code, sampler_runtime=baseline_runtime)
    return frozen_compatibility(prior, baseline) + ' to nta-p0-b-val'


def code_identity():
    roots = ('src', 'config/experiments')
    paths = [p for path in roots for p in (ROOT / path).rglob('*')
             if p.is_file() and p.suffix in {'.py', '.yml', '.yaml'}]
    paths.extend((OVERLAY, Path(__file__).resolve(), ROOT / 'scripts/launch_mstc_rcd_nta.sh'))
    paths.extend(ROOT / path for path in (*RUNTIME_EVIDENCE, RESUME_CODE_MANIFEST, SCORING_COMPATIBILITY, VAL_TEST_COMPATIBILITY, P0_B_COMPATIBILITY))
    if os.environ.get('MSTC_RCD_SAMPLER_BACKEND') == 'native':
        from mstc.native_sampler import backend

        paths += [Path(backend().__file__), *(ROOT / 'src/mstc/native').glob('rcd_*')]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}


def memory(device):
    values = {'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    if device.type == 'cuda' and torch.cuda.is_available():
        values.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                      cuda_device=torch.cuda.get_device_name(device),
                      **dict(zip(('cuda_free_mib', 'cuda_total_mib'),
                                 (n // 2**20 for n in torch.cuda.mem_get_info(device)))))
    return values


def gradient_audit(model, batch, out, epoch, batch_number, destination):
    groups = {'encoder': [], 'edge_decoder': [], 'rcd_head': []}
    for name, parameter in model.named_parameters():
        prefix = name.split('.')[0]
        if prefix in groups and parameter.requires_grad:
            groups[prefix].append(parameter)
    parameters = [p for values in groups.values() for p in values]

    def norms(grads):
        norms_by_group, start = {}, 0
        for name, values in groups.items():
            subset = grads[start:start + len(values)]
            norms_by_group[name] = sum(float(x.detach().double().square().sum())
                                       for x in subset if x is not None) ** .5
            start += len(values)
        return norms_by_group

    base_grad = torch.autograd.grad(out['loss_joint'], parameters, retain_graph=True, allow_unused=True)
    targets = [*parameters, out['score_nta']]
    tail_grad = torch.autograd.grad(out['loss_node_tail'], targets, retain_graph=True, allow_unused=True)
    sensitivity = tail_grad[-1].detach()
    # Pre-step count comes from the per-node causal state for either endpoint.
    stats = out['node_tail_stats']
    prior = stats['prior'][torch.searchsorted(stats['nodes'], batch.edge_index)]
    max_prior = prior.amax(dim=0)
    cohorts = {}
    for name, mask in [('both_new', max_prior == 0), ('prior_1_4', (max_prior > 0) & (max_prior < 5)),
                       ('prior_5_19', (max_prior >= 5) & (max_prior < 20)), ('prior_20_plus', max_prior >= 20)]:
        selected = sensitivity[mask]
        cohorts[name] = dict(events=int(mask.sum()), nonzero=int(selected.count_nonzero()),
                             grad_abs_sum=float(selected.abs().sum()),
                             distribution=distribution(selected.cpu().numpy()))
    row = dict(epoch=epoch, batch=batch_number + 1, loss_base=float(out['loss_joint'].detach()),
               loss_tail=float(out['loss_node_tail'].detach()), base_gradient=norms(base_grad),
               tail_gradient=norms(tail_grad[:-1]), sensitivity_by_prior_activity=cohorts,
               node_visit_weight=distribution(stats['weight'].cpu().numpy()))
    with destination.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, allow_nan=False) + '\n')


class SafeStop(RuntimeError):
    """在已提交的边界处理外部 SIGTERM 请求。"""


def main():
    args = parse_args()
    args.output.mkdir(parents=True)
    mount = Path('/mnt/datadisk')
    for variable, name in (('TMPDIR', 'temporary'), ('XDG_CACHE_HOME', 'cache'),
                           ('CUDA_CACHE_PATH', 'cache/cuda'), ('TORCHINDUCTOR_CACHE_DIR', 'cache/torchinductor')):
        path = Path(os.environ.get(variable, args.output / name)).resolve()
        if not path.is_relative_to(mount):
            path = args.output / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    tempfile.tempdir = os.environ['TMPDIR']
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    profiling = bool(args.profile_train_every or args.profile_kernel_batches)
    clock_started, cpu_started = perf_counter(), process_time()
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    plan_path = os.environ.get('NTA_PILOT_PLAN')
    progress = dict(stage='START', budget_phase='PREFLIGHT', stage_started_ns=monotonic_ns(), pid=os.getpid(), host=socket.gethostname(),
                    dataset=args.dataset, phase=args.phase, git_commit=git_commit(), test_read=False,
                    gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=str(device), started_at=now())

    def status(**changes):
        stage = changes.get('stage')
        phase = {'TRAIN': 'TRAIN', 'VAL': 'VAL', 'EVALUATE': 'TOTAL'}.get(stage)
        if stage == 'FREEZE_NORMAL_VAL':
            phase = 'M0_FREEZE' if changes.get('model') == 'M0' else 'M1_FREEZE'
        observed_ns = monotonic_ns()
        if phase is not None and phase != progress['budget_phase']:
            progress['completed_budget_phase'] = progress['budget_phase']
            progress['completed_phase_seconds'] = (observed_ns - progress['stage_started_ns']) / 1e9
            progress.update(budget_phase=phase, stage_started_ns=observed_ns)
        else:
            progress.pop('completed_budget_phase', None)
            progress.pop('completed_phase_seconds', None)
        if stage == 'TEST_SCORING':
            progress['scoring_started_at'] = now()
        progress.update(changes, updated_at=now(), elapsed_seconds=perf_counter()-clock_started,
                        observed_ns=observed_ns, process_cpu_seconds=process_time()-cpu_started)
        if stage != 'FAILED':
            progress.update(memory(device))
        write_json(args.output / 'status.json', progress)
        with (args.output / 'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(progress, allow_nan=False) + '\n')
        if stopping and progress['stage'] not in ('TRAIN', 'FAILED', 'STOPPED'):
            raise SafeStop('收到停止请求')

    try:
        mapping = None
        if device.type == 'cuda':
            mapping = cuda_mapping(torch)
            write_json(args.output / 'mapping.json', mapping)
            progress.update(gpu=mapping['uuid'])
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(1)
        status()
        plan = read_json(Path(plan_path)) if plan_path else None
        if plan and args.phase in ('train', 'smoke'):
            from evidence.telemetry.pilot_telemetry import install

            install(args.output.parent if args.output.name == 'model' else args.output,
                    plan['trace_batches'] if args.phase == 'train' else (2,), lambda: progress)
        expected = (read_json(args.frozen_run / 'experiment_contract.json')
                    if args.frozen_run else None)
        bounded = args.phase == 'smoke'
        source = PairedWindowSource(args.dataset, max_events=args.max_events, max_windows=args.max_windows)
        base, nta = configurations(args.dataset, args.output, args.epochs)
        if expected is not None:
            nta.detection.gnn_training.num_epochs = expected['config']['detection']['gnn_training']['num_epochs']
        elif args.one_epoch_pilot:
            nta.detection.gnn_training.num_epochs = 1
        model_b = formal_model_b(source, base, bounded=bounded)
        status(stage='NORMAL_PREFLIGHT')
        nodes = source.nodes()
        initial = build(source, nta, device, nodes)
        shared = parameter_digests(initial, shared_only=True)
        initial_full = parameter_digests(initial)
        del initial
        if shared != model_b['initial_shared_parameters'] or not bounded and source.order_hash() != model_b['train_order_sha256']:
            raise ValueError('formal Model B initialization or TRAIN event order changed')
        native = build(source, base, device, nodes)
        if parameter_digests(native) != initial_full:
            raise ValueError('NTA and Model B require identical initial weights')
        del native
        from mstc.native_sampler import backend

        sampler = backend()
        sampler_runtime = (dict(hash_backend=sampler.hash_backend(), threads=sampler.sampler_threads(),
                                binary_sha256=sha256(sampler.__file__)) if sampler is not None else None)
        if plan and (sampler_runtime is None or sampler_runtime['binary_sha256'] != plan['native_sha256']
                     or sampler_runtime['threads'] != plan['threads']):
            raise ValueError('实际 Native 二进制或线程配置与运行计划不符')
        if mapping is not None:
            write_json(args.output / 'mapping.json', dict(mapping, sampler_runtime=sampler_runtime))
        contract = dict(version=nta.nta.version, dataset=args.dataset, seed=0,
                        source_identity=source.identity(), code_sha256=code_identity(),
                        initial_shared_parameters=shared, initial_parameters=initial_full,
                        train_order_sha256=source.order_hash(), model_b=model_b,
                        bounded=bounded, paired_control=args.paired_control, float_dtype=str(torch.get_default_dtype()), device=str(device),
                        config_hash=stable_config_hash(nta), config=sanitized_config(nta),
                        profiles={'M0': 'B / S0 archived', 'M0_S1': 'B / S1',
                                  'M1': 'NTA / S0', 'M2': 'NTA / S1'},
                        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                        sampler_backend='native' if sampler is not None else 'python', sampler_runtime=sampler_runtime,
                        history_runtime=MappedHistory(source, nta).runtime_identity())
        write_json(args.output / 'experiment_contract.json', contract)
        write_json(args.output / 'inventory.json', source.inventory())
        status(normal_nodes=int(nodes.numel()),
               selected_normal_events={s: sum(h['selected_events'] for h in source.active if h['split'] == s)
                                       for s in ('train', 'val')},
               selected_normal_windows={s: sum(h['split'] == s for h in source.active) for s in ('train', 'val')})
        verified_b_val = None
        if args.reuse_b_freeze:
            old_contract = read_json(args.reuse_b_freeze / 'experiment_contract.json')
            old_nta_budget = old_contract['config']['detection']['gnn_training']['num_epochs']
            # B keeps its formal six-epoch configuration independently of M1.
            b_view = nta.clone()
            b_view.detection.gnn_training.num_epochs = old_nta_budget
            comparable = dict(contract, config=sanitized_config(b_view), config_hash=stable_config_hash(b_view))
            migration = frozen_b_val_compatibility(old_contract, comparable)
            old_freeze = verify_normal_freeze(args.reuse_b_freeze, source, model_b)
            raw = args.reuse_b_freeze / 'frozen/M0/normal_val_raw.npy'
            prior_b = old_freeze['profiles']['M0']
            verified_b_val = (raw, prior_b['raw_val_sha256'])
            write_json(args.output / 'm0_frozen_reuse.json',
                       dict(source=str(args.reuse_b_freeze.resolve()), compatibility=migration,
                            source_contract_sha256=old_freeze['contract_sha256'],
                            target_contract_sha256=sha256(args.output / 'experiment_contract.json'),
                            source_freeze_sha256=sha256(args.reuse_b_freeze / 'frozen_evaluation.json'),
                            checkpoint=prior_b['checkpoint'], score_modes=prior_b['modes'],
                            raw_val_sha256=prior_b['raw_val_sha256']))
        if args.phase == 'preflight':
            status(stage='COMPLETE', free_output_bytes=shutil.disk_usage(args.output).free)
            return
        if args.frozen_run:
            compatibility = frozen_compatibility(expected, contract)
            frozen = verify_normal_freeze(args.frozen_run, source, model_b)
            origin = dict(path=str(args.frozen_run.resolve()), compatibility=compatibility,
                          contract_sha256=frozen['contract_sha256'],
                          freeze_sha256=sha256(args.frozen_run / 'frozen_evaluation.json'),
                          target_contract_sha256=sha256(args.output / 'experiment_contract.json'),
                          raw_val_sha256={name: profile['raw_val_sha256']
                                          for name, profile in frozen['profiles'].items()})
            write_json(args.output / 'frozen_reuse.json', origin)
            if args.phase == 'evaluate':
                evaluate(source, base, nta, device, args.frozen_run / 'frozen', frozen, args.output, status)
            else:
                profiles = {}
                for name, cfg in (('M0', base), ('M1', nta)):
                    prior = frozen['profiles'][name]
                    status(stage='FREEZE_NORMAL_VAL', model=name, batch=0)
                    profiles[name] = freeze_profile(
                        source, cfg, device, nodes, prior['checkpoint'], nta.nta.scoring,
                        args.output / 'frozen' / name, prior['modes'], status,
                        verified_val=(args.frozen_run / 'frozen' / name / 'normal_val_raw.npy',
                                      prior['raw_val_sha256']))
                    if profiles[name]['modes'] != prior['modes']:
                        raise ValueError(f'{name} refreeze changed the calibrator or threshold')
                    status(stage=f'{name}_FREEZE_COMPLETE', profile_sha256=sha256(
                        args.output / 'frozen' / name / 'profile.json'))
                write_json(args.output / 'frozen_evaluation.json',
                           dict(frozen, profiles=profiles, frozen_at=now(),
                                contract_sha256=origin['target_contract_sha256']))
        else:
            if args.resume_run:
                frozen_compatibility(read_json(args.resume_run / 'experiment_contract.json'), contract)
            def monitor(model, batch, result, epoch, number):
                gradient_audit(model, batch, result, epoch, number, args.output / 'gradient_audit.jsonl')

            def capture(model, full, epoch, rows):
                root = args.output / 'M1'
                temporary = root / 'current_val.npy'
                result = capture_normal_scores(source, nta, model, full, device, nta.nta.scoring,
                                               temporary, status, strict=True, window_profile=root / f'val_windows_{epoch:03d}.jsonl')
                if not rows or result['val_joint_loss'] < min(r['val_joint_loss'] for r in rows):
                    temporary.replace(root / 'best_val.npy')
                    write_json(root / 'best_val.json', dict(epoch=epoch))
                else:
                    temporary.unlink()
                return result

            if profiling or plan:
                configure_profiler(enabled=True, run_root=args.output / 'train_profile',
                                   sample_every_n_batches=args.profile_train_every or 1,
                                   torch_trace_batches=args.profile_kernel_batches,
                                   metadata={'dataset': args.dataset, 'phase': 'TRAIN'})
            trial = train_model(source, args.output, 'M1', nta, device, nodes, contract, status,
                                resume=args.resume_run, monitor=monitor if bounded else None,
                                capture_val=capture, stop_requested=lambda: stopping)
            if profiling or plan:
                finish_profiler(status="completed")
                configure_profiler(enabled=False, run_root=None)

            def normal_profile(model, cfg, ref, modes):
                status(stage='FREEZE_NORMAL_VAL', model=model, batch=0)
                selected_val = None
                reuse = verified_b_val if model == 'M0' else None
                if model == 'M1' and ref['config_hash'] == stable_config_hash(cfg):
                    root = Path(ref['path']).parent.parent
                    if ((root / 'best_val.json').exists()
                            and read_json(root / 'best_val.json')['epoch'] == ref['epoch']):
                        selected_val = root / 'best_val.npy'
                profile = freeze_profile(source, cfg, device, nodes, ref, nta.nta.scoring,
                                         args.output / 'frozen' / model, modes, status, audit=bounded,
                                         selected_val=selected_val, verified_val=reuse)
                if reuse is not None and profile['modes'] != prior_b['modes']:
                    raise ValueError('formal B calibration changed during VAL reuse')
                status(stage=f'{model}_FREEZE_COMPLETE', profile_sha256=sha256(
                    args.output / 'frozen' / model / 'profile.json'))
                return profile

            profiles = {'M1': normal_profile('M1', nta, trial['selection']['primary'], ('S0', 'S1'))}
            if bounded and args.paired_control:
                control = train_model(source, args.output, 'B', base, device, nodes, contract, status,
                                      resume=args.resume_run)
                profiles['short_B'] = normal_profile('short_B', base, control['selection']['primary'], ('S0', 'S1'))
            if not bounded:
                profiles['M0'] = normal_profile('M0', base, model_b['checkpoint'], ('S1',))
            write_json(args.output / ('smoke_profiles.json' if bounded else 'frozen_evaluation.json'),
                       dict(stage='NORMAL_SMOKE_ONLY' if bounded else 'FROZEN_EVALUATION',
                            profiles=profiles, model_b=model_b, source_identity=source.identity(),
                            contract_sha256=sha256(args.output / 'experiment_contract.json'),
                            test_read=source.test_opened, frozen_at=now()))
        status(stage='COMPLETE')
    except SafeStop as error:
        if profiling:
            finish_profiler(status='stopped', error=str(error))
        status(stage='STOPPED', interrupted_stage=progress['stage'], error=str(error))
        raise SystemExit(90)
    except Exception as error:
        if profiling:
            finish_profiler(status='failed', error=repr(error))
        status(stage='FAILED', interrupted_stage=progress['stage'], error=repr(error))
        raise


if __name__ == '__main__':
    main()
