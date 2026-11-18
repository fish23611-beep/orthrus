"""Measure CPU replay and verify the exact boundary on normal E3/E5 sources."""
import argparse
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import torch

from benchmark_nta_stages import exact_digest
from mstc.native_sampler import backend
from mstc.nta_experiment import configurations
from mstc.paired_data import MappedHistory, PairedWindowSource, sha256
from mstc.paired_experiment import build, git_commit, replay, score_nta_records


def causal_fingerprint(model):
    sampler = model.candidate_sampler
    store = model.encoder.neighbor_loader.history_store
    inner = store.inner
    history = {key: getattr(inner, key) for key in
               ('_neighbor_id', '_event_id', '_timestamp_ns', '_direction', '_count')}
    directory = dict(nodes=sampler.nodes, last_key=sampler.last_key,
                     positive_time=sampler.positive_time, positives=sorted(sampler.positives))
    for key in ('pools', '_activity_pools', '_active_buckets', '_roles_by_node'):
        directory[key] = {k: sorted(v) for k, v in getattr(sampler, key).items()}
    sampler._native_catalogue(backend())
    sampler.verify_native_catalogue()
    return dict(catalogue=exact_digest(directory),
                history=exact_digest(history), mapping=exact_digest(store.node_ids),
                causal_watermark=sampler.last_key, torch_rng=exact_digest(torch.get_rng_state()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('THEIA_E3', 'THEIA_E5'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu',), required=True)
    parser.add_argument('--exact', action='store_true')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    started = perf_counter()
    source = PairedWindowSource(args.dataset)
    _, cfg = configurations(args.dataset, args.output, 6)
    nodes = source.nodes()
    preflight = perf_counter() - started
    model = build(source, cfg, torch.device('cpu'), nodes)
    store = model.encoder.neighbor_loader.history_store
    phases = {}

    def instrument(stack, owner, attribute, name):
        original = getattr(owner, attribute)

        @wraps(original)
        def timed(*params, **kwargs):
            start = perf_counter()
            result = original(*params, **kwargs)
            phases[name] = phases.get(name, 0) + perf_counter() - start
            return result

        setattr(owner, attribute, timed)
        stack.callback(setattr, owner, attribute, original)

    cpu = process_time()
    with ExitStack() as stack:
        if args.profile:
            for owner, attr, name in (
                (source, '_open', 'deserialize'),
                (source, 'rows', 'rows_total'),
                (source, 'adapt', 'parse_features'),
                (model, 'reset_state', 'reset'),
                (model.candidate_sampler, 'observe_batch', 'catalogue_total'),
                (model.candidate_sampler, '_observe_true', 'catalogue_update'),
                (store, 'local', 'node_mapping'),
                (store.inner, 'insert', 'history_insert'),
            ):
                instrument(stack, owner, attr, name)
        run = replay(model, source, cfg)
    native = backend()
    result = dict(dataset=args.dataset, runtime=git_commit(), source_id=exact_digest(source.identity()),
                  preflight_seconds=preflight, replay=run, cpu_seconds=process_time()-cpu,
                  events_per_second=run['events']/run['seconds'], stages=phases,
                  profiling=args.profile, native_sha256=sha256(native.__file__),
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(json.dumps(dict(stage='REPLAY', **result)), flush=True)
    if args.exact:
        result['boundary'] = causal_fingerprint(model)
        batch = next(source.batches('val', cfg))
        with torch.no_grad():
            result['next_score'] = exact_digest(
                score_nta_records(model, batch, MappedHistory(source, cfg), torch.device('cpu'), cfg.nta.scoring)
            )
        result['after_next'] = causal_fingerprint(model)
    (args.output/'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(stage='COMPLETE', **result)), flush=True)


if __name__ == '__main__':
    main()
