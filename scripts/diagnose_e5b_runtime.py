#!/usr/bin/env python3
"""E5 专项只读数据诊断；单核 CPU、有界预算，绝不运行模型或 CUDA。"""
import argparse
from collections import defaultdict
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
from time import perf_counter
import types
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT), str(ROOT / 'scripts')]
FROZEN = '2195f9eac85688e72c85bd29c2e9b080adfa64b9'


def no_labels(event, args):
    if event in ('open', 'os.listdir', 'os.scandir') and args:
        value = args[0]
        if isinstance(value, (str, bytes, os.PathLike)):
            parts = Path(os.fsdecode(value)).parts
            if 'Ground_Truth' in parts or 'test' in parts:
                raise PermissionError('诊断禁止访问标签或 TEST')


def module_from_code(name, code):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(code, name + '.py', 'exec'), module.__dict__)
    return module


def instrument(code):
    """只在私有诊断副本加入每事件/距离计时，不改变被测正式文件。"""
    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError('冻结源码插桩锚点不唯一: ' + old)
        code = code.replace(old, new)
    replace('        edges = batch.edge_index.detach().cpu().t().tolist()\n        relations',
            '        phase = perf_counter()\n        edges = batch.edge_index.detach().cpu().t().tolist()\n        relations')
    replace('        n, dim = len(edges), xs.size(-1)',
            "        METRICS['input_conversion'] += perf_counter()-phase\n        phase = perf_counter()\n        n, dim = len(edges), xs.size(-1)")
    replace('        for i, ((src, dst), rel, timestamp, eid, node_types) in enumerate(zip(edges, relations, times, ids, types)):',
            "        METRICS['output_allocation'] += perf_counter()-phase\n        for i, ((src, dst), rel, timestamp, eid, node_types) in enumerate(zip(edges, relations, times, ids, types)):")
    replace('            excluded = {a if end == 0 else b for a,r,b in self.positives',
            "            phase = perf_counter()\n            METRICS['positive_scan_rows'] += len(self.positives)\n            excluded = {a if end == 0 else b for a,r,b in self.positives")
    replace('            selected = []',
            "            METRICS['excluded_set_and_collisions'] += perf_counter()-phase\n            selected = []")
    replace('                distances = sorted({abs(bucket-target_bucket)',
            '                phase = perf_counter()\n                distances = sorted({abs(bucket-target_bucket)')
    replace('                for distance in distances:',
            "                METRICS['distance_index_and_sort'] += perf_counter()-phase\n                for distance in distances:\n                    phase = perf_counter()")
    replace('                        for node in self._activity_pools.get((pool_key, bucket), ()):',
            "                        METRICS['bucket_rows'] += len(self._activity_pools.get((pool_key, bucket), ()))\n                        for node in self._activity_pools.get((pool_key, bucket), ()):")
    replace('                    selected.extend(heapq.nsmallest(k-len(selected), eligible))',
            "                    METRICS['enumeration_with_rank'] += perf_counter()-phase\n                    METRICS['eligible_rows'] += len(eligible)\n                    phase = perf_counter()\n                    selected.extend(heapq.nsmallest(k-len(selected), eligible))\n                    METRICS['topk'] += perf_counter()-phase")
    replace('            for j, (distance, _, node) in enumerate(selected):',
            '            phase = perf_counter()\n            for j, (distance, _, node) in enumerate(selected):')
    replace('            if observer is not None:\n                observer(',
            "            METRICS['output_tensor_writes'] += perf_counter()-phase\n            if observer is not None:\n                observer(")
    replace('            self._observe_true(src, dst, rel, timestamp, node_types, xs[i], xd[i])\n            self.last_key = key',
            "            phase = perf_counter()\n            self._observe_true(src, dst, rel, timestamp, node_types, xs[i], xd[i])\n            self.last_key = key\n            METRICS['catalogue_update'] += perf_counter()-phase")
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['prefix', 'stage'], required=True)
    p.add_argument('--stage', choices=['Early', 'Middle', 'Late'], default='Early')
    p.add_argument('--snapshots', type=Path)
    p.add_argument('--candidate-repo', type=Path)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--hot-prefix-timing', action='store_true', help='只测真实零基批450的无插桩冻结/原生准备')
    p.add_argument('--cpu-seconds', type=int, default=180)
    p.add_argument('--wait-lock-seconds', type=int, default=0)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('必须显式禁用 CUDA')
    if not 1 <= a.rounds <= 3 or not 30 <= a.cpu_seconds <= 240:
        raise ValueError('超出轻量 CPU 预算')
    if len(os.sched_getaffinity(0)) != 1 or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError('要求 taskset 单核、nice 至少 10')
    from p521_resource_guard import acquire_validation_lock
    if not 0 <= a.wait_lock_seconds <= 1800:
        raise ValueError('资源锁等待预算超限')
    try:
        lease = acquire_validation_lock()
    except RuntimeError:
        if not a.wait_lock_seconds:
            raise
        # Queue on the same mutex instead of polling and losing every handoff.
        # Retain the acquired handle for the whole run; never unlock another process.
        import fcntl
        from p521_resource_guard import ValidationLease
        print('排队等待公共 CPU 验证锁；尚未导入 torch 或加载快照', flush=True)
        def timeout(signum, frame):
            raise TimeoutError('等待公共 CPU 验证锁超时')
        previous_handler = signal.signal(signal.SIGALRM, timeout)
        handle = Path('/tmp/p5_21_cpu_validation.lock').open('a')
        try:
            signal.alarm(a.wait_lock_seconds)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            lease = ValidationLease([handle])
        except BaseException:
            handle.close()
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_seconds, a.cpu_seconds + 5))
    resource.setrlimit(resource.RLIMIT_AS, (24 * 1024**3, 24 * 1024**3))
    signal.alarm(600)
    a.output.mkdir(parents=True, exist_ok=False)
    sys.addaudithook(no_labels)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from mstc.paired_data import PairedWindowSource
    from mstc.paired_experiment import config_for, validate_config
    from p521_support import (batch_at, specs_for, load_snapshot, restore_catalogue,
                             catalogue_state, canonical_candidates, tree_errors,
                             rng_state, digest)
    code = subprocess.check_output(['git', 'show', FROZEN + ':src/mstc/rcd_sampler.py'], cwd=ROOT, text=True)
    frozen = module_from_code('mstc._e5_frozen', code)
    source = PairedWindowSource('THEIA_E5')
    with patch('config._resolve_ground_truth_dir', return_value=str(a.output / 'unused_labels') + '/'):
        cfg = config_for('THEIA_E5', a.output / 'config', 'B', 6, 0)
    validate_config(cfg, 'B')
    specs = specs_for(source, cfg)
    report = dict(mode=a.mode, frozen_commit=FROZEN, dataset='THEIA_E5',
                  source_identity=source.identity(), threads=1, affinity=list(os.sched_getaffinity(0)),
                  nice=os.getpriority(os.PRIO_PROCESS, 0), cpu_budget=a.cpu_seconds,
                  cuda_initialized=torch.cuda.is_initialized(), test_or_labels_read=False,
                  train_batches=len(specs), results={})
    def write():
        (a.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    def stats(s):
        return dict(nodes=len(s.nodes), max_role=max(map(len, s.pools.values()), default=0),
                    max_activity_pool=max(map(len, s._activity_pools.values()), default=0),
                    positives=len(s.positives), roles=len(s.pools),
                    role_memberships=sum(map(len, s.pools.values())))
    def restored(cls, state):
        s = cls(0)
        restore_catalogue(s, {**state, 'nodes': state['nodes'].copy(),
                              'pools': state['pools'].copy(), 'positives': set(state['positives'])})
        return s
    def complete(s):
        return dict(catalogue=catalogue_state(s), activity=dict(s._activity_pools),
                    active=dict(s._active_buckets), roles=dict(s._roles_by_node))
    def compare_state(left, right):
        # Packed canonical hash checks every count/type/first_t/feature byte and role membership.
        assert digest(catalogue_state(left)) == digest(catalogue_state(right))
        for field in ('_activity_pools', '_active_buckets', '_roles_by_node'):
            assert dict(getattr(left, field)) == dict(getattr(right, field))
    # Instrumented component times are inclusive wall times; GC/scheduling may fall inside them.
    metrics = defaultdict(float)
    measured = module_from_code('mstc._e5_measured', instrument(code))
    measured.METRICS = metrics
    rank = measured.RelationCandidateSampler._rank
    def timed_rank(self, eid, node):
        start = perf_counter()
        out = rank(self, eid, node)
        metrics['rank_seconds'] += perf_counter()-start
        metrics['rank_calls'] += 1
        return out
    measured.RelationCandidateSampler._rank = timed_rank

    def profile_state(state, batches):
        s = restored(measured.RelationCandidateSampler, state)
        oracle = restored(frozen.RelationCandidateSampler, state)
        rows = []
        for b in batches:
            metrics.clear()
            before = stats(s)
            start = perf_counter(); c, pending = s.prepare_batch(b, 4); prepare = perf_counter()-start
            d, expected = oracle.prepare_batch(b, 4)
            tree_errors(canonical_candidates(c), canonical_candidates(d))
            start = perf_counter(); s.commit_prepared(pending); commit = perf_counter()-start
            oracle.commit_prepared(expected)
            # Full state compared below for stage audit; profile checks outputs and catalogue digest.
            row = dict(before=before, after=stats(s), events=b.num_events,
                       instrumented_prepare_seconds=prepare,
                       prepare_copy_and_call_overhead_seconds=prepare-c.diagnostics['candidate_seconds'],
                       commit_seconds=commit, components=dict(metrics))
            row['components']['enumeration_without_rank_estimate'] = metrics['enumeration_with_rank']-metrics['rank_seconds']
            rows.append(row)
        compare_state(s, oracle)
        return rows

    def load_candidate():
        # Pin a private, hash-recorded validation copy. Never import changing E3 working files.
        pinned = a.output / 'candidate_snapshot'
        pinned.mkdir()
        paths = ['src/mstc/rcd_sampler.py', 'src/mstc/native_sampler.py', 'src/mstc/native/rcd_native.cpp']
        paths += [str(f.relative_to(a.candidate_repo)) for f in (a.candidate_repo / 'src/mstc').glob('_rcd_native*.so')]
        if len(paths) != 4:
            raise ValueError('需要唯一预编译 CPU 扩展')
        hashes = {}
        for path in paths:
            raw = (a.candidate_repo / path).read_bytes()
            hashes[path] = hashlib.sha256(raw).hexdigest()
            (pinned / Path(path).name).write_bytes(raw)
            if hashlib.sha256((a.candidate_repo / path).read_bytes()).hexdigest() != hashes[path]:
                raise RuntimeError('E3 文件复制期间变化，请用新输出目录重试')
        report['candidate_sha256'] = hashes
        for name, filename in [('mstc._rcd_native', Path(paths[-1]).name), ('mstc.native_sampler', 'native_sampler.py')]:
            spec = importlib.util.spec_from_file_location(name, pinned / filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        native = sys.modules['mstc._rcd_native']
        candidate = module_from_code('mstc._e5_candidate', (pinned / 'rcd_sampler.py').read_text())
        os.environ['MSTC_RCD_SAMPLER_BACKEND'] = 'native'
        return candidate, native

    if a.mode == 'prefix':
        s = frozen.RelationCandidateSampler(0)
        if a.hot_prefix_timing:
            if a.candidate_repo is None:
                raise ValueError('热批次性能验证需要 candidate-repo')
            candidate, native = load_candidate()
        start = perf_counter()
        for i, spec in enumerate(specs[:501]):
            b = batch_at(source, cfg, spec)
            if a.hot_prefix_timing and i == 450:
                state = catalogue_state(s)
                trials = []
                for rnd in range(a.rounds):
                    trial = {}
                    outputs = {}
                    states = {}
                    order = [('frozen', frozen.RelationCandidateSampler), ('native', candidate.RelationCandidateSampler)]
                    if rnd % 2:
                        order.reverse()
                    for name, cls in order:
                        clone = restored(cls, state)
                        parent = digest(catalogue_state(clone))
                        rng = rng_state()
                        gc.collect()
                        tick = perf_counter(); c, pending = clone.prepare_batch(b, 4); elapsed = perf_counter()-tick
                        tree_errors(rng, rng_state())
                        assert parent == digest(catalogue_state(clone))
                        tick = perf_counter(); clone.commit_prepared(pending); commit = perf_counter()-tick
                        states[name] = digest(catalogue_state(clone))
                        outputs[name] = canonical_candidates(c)
                        trial[name] = dict(prepare_seconds=elapsed, commit_seconds=commit, events_per_second=b.num_events/elapsed)
                        del clone, pending, c
                        gc.collect()
                    tree_errors(outputs['frozen'], outputs['native'])
                    assert states['frozen'] == states['native']
                    trial['prepare_speedup'] = trial['frozen']['prepare_seconds']/trial['native']['prepare_seconds']
                    trials.append(trial)
                    report['results']['450'] = dict(stats=stats(s), events=b.num_events, performance=trials,
                        correctness='候选输出、全部权威目录字节、父事务隔离及CPU RNG严格一致；全候选顺序/Digest由阶段差分另验')
                    write()
                    print(json.dumps(dict(hot_prefix_round=rnd, **trial)), flush=True)
                report['prefix_replay_and_trials_seconds'] = perf_counter()-start
                write()
                return
            if not a.hot_prefix_timing and i in (32, 300, 399, 400, 410, 450, 499):
                report['results'][str(i)] = dict(batch_index_zero_based=i, window=spec[0]['index'],
                    first_event=int(b.global_event_index[0]), last_event=int(b.global_event_index[-1]),
                    distinct_timestamps=int(b.t.unique().numel()),
                    max_same_timestamp=int(torch.unique(b.t, return_counts=True)[1].max()),
                    profile=profile_state(catalogue_state(s), [b])[0])
                write()
                print(json.dumps(dict(prefix_batch=i, stats=stats(s))), flush=True)
            s.observe_batch(b)
        report['prefix_replay_seconds'] = perf_counter()-start
        report['results']['end'] = stats(s)
        write()
        return

    if a.snapshots is None or a.candidate_repo is None:
        raise ValueError('阶段验证需要 snapshots 和 candidate-repo')
    candidate, native = load_candidate()
    snap = load_snapshot(a.snapshots / (a.stage + '.pt'))
    if snap['source_identity'] != source.identity() or snap['dataset'] != 'THEIA_E5':
        raise ValueError('快照与完整正式数据身份不匹配')
    # Old snapshot commit is recorded; only catalogue/history are reused, never old model weights.
    report['snapshot'] = dict(stage=a.stage, base_commit=snap['base_commit'],
                              next_batch=snap['next_batch_index'], stats=stats(restored(frozen.RelationCandidateSampler, snap['catalogue'])))
    first = snap['next_batch_index']
    bs = [batch_at(source, cfg, spec) for spec in specs[first:first+2]]
    report['windows'] = [spec[0]['path'] for spec in specs[first:first+2]]
    report['boundary_crossed'] = report['windows'][0] != report['windows'][1]
    old, new = (restored(cls, snap['catalogue']) for cls in
                (frozen.RelationCandidateSampler, candidate.RelationCandidateSampler))
    streams = [hashlib.sha256(), hashlib.sha256()]
    counts = [0, 0]
    original_rank, original_select = frozen.RelationCandidateSampler._rank, native.select
    observations = [[], []]
    def record(index, eid, node, value):
        streams[index].update(str(eid).encode()+b'|' + node.to_bytes(8, 'little', signed=True)+value)
        counts[index] += 1
    def audit_rank(self, eid, node):
        value = original_rank(self, eid, node)
        # Independent full-message oracle for streaming digest semantics.
        assert value == hashlib.blake2b(f'{self.version}|{self.seed}|{eid}|{node}'.encode(), digest_size=16).digest()
        record(0, eid, node, value)
        return value
    def audit_select(*args):
        eid = int(args[0].split(b'|')[-2])
        return original_select(*args, lambda node, value: record(1, eid, node, value))
    old_method, new_method = frozen.RelationCandidateSampler.sample_batch, candidate.RelationCandidateSampler.sample_batch
    def observed_old(self, b, k):
        return old_method(self, b, k, observer=observations[0].append)
    def observed_new(self, b, k):
        return new_method(self, b, k, observer=observations[1].append)
    with patch.object(frozen.RelationCandidateSampler, '_rank', audit_rank), \
         patch.object(native, 'select', audit_select), \
         patch.object(frozen.RelationCandidateSampler, 'sample_batch', observed_old), \
         patch.object(candidate.RelationCandidateSampler, 'sample_batch', observed_new):
        for b in bs:
            before = [digest(complete(s)) for s in (old, new)]
            rng = rng_state()
            ca, pa = old.prepare_batch(b, 4)
            tree_errors(rng, rng_state())
            cb, pb = new.prepare_batch(b, 4)
            tree_errors(rng, rng_state())
            assert before == [digest(complete(s)) for s in (old, new)]
            tree_errors(canonical_candidates(ca), canonical_candidates(cb))
            compare_state(pa, pb)
            old.commit_prepared(pa); new.commit_prepared(pb)
            compare_state(old, new)
    for rows in observations:
        for row in rows:
            row.pop('event_candidate_seconds')
    tree_errors(observations[0], observations[1])
    assert counts[0] == counts[1] and streams[0].digest() == streams[1].digest()
    report['correctness'] = dict(status='PASS', enumerated_rank_count=counts[0],
        enumeration_order_and_all_digest_sha256=streams[0].hexdigest(),
        candidate_outputs_and_topk_exact=True, authoritative_and_derived_state_exact=True,
        parent_unchanged_before_commit=True, rng_unchanged=True, event_observer_exact=True,
        graph_history_update='未执行；共享实现无改动，CUDA 连续性待验收', max_absolute_error=0)
    del old, new, ca, pa, cb, pb, observations
    gc.collect(); write()
    report['performance'] = []
    for rnd in range(a.rounds):
        trial = {}
        order = [('frozen', frozen.RelationCandidateSampler), ('native', candidate.RelationCandidateSampler)]
        if rnd % 2:
            order.reverse()
        for name, cls in order:
            s = restored(cls, snap['catalogue']); gc.collect()
            times, commits = [], []
            for b in bs:
                start = perf_counter(); c, pending = s.prepare_batch(b, 4); times.append(perf_counter()-start)
                start = perf_counter(); s.commit_prepared(pending); commits.append(perf_counter()-start)
            trial[name] = dict(prepare_seconds=times, commit_seconds=commits,
                              events_per_second=sum(b.num_events for b in bs)/sum(times))
            del s, c, pending; gc.collect()
        trial['prepare_speedup'] = sum(trial['frozen']['prepare_seconds'])/sum(trial['native']['prepare_seconds'])
        report['performance'].append(trial); write()
    report['components_instrumented'] = profile_state(snap['catalogue'], bs)
    # Separate bounded lookup probe; no per-candidate timer added to production-like loops.
    nodes = snap['catalogue']['nodes']
    import itertools
    keys = list(itertools.islice(nodes, 4096))
    lookup_times = []
    checksum = 0
    for repeat in range(5):
        start = perf_counter()
        for node in keys:
            checksum += nodes[node]['first_t']
        lookup_times.append(perf_counter()-start)
    report['index_lookup_microprobe'] = dict(lookups_per_round=len(keys), seconds=lookup_times,
        checksum=checksum, scope='已见前缀的至多4096个节点；单独微测，不能当作实际枚举的独占耗时')
    report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['cuda_initialized'] = torch.cuda.is_initialized()
    write()
    print(json.dumps(dict(stage=a.stage, correctness=report['correctness'], performance=report['performance'])), flush=True)


if __name__ == '__main__':
    main()
