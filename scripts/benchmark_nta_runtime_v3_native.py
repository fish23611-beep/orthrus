"""Measure exact digest ranking across thread counts and signed node IDs."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from mstc.native_sampler import backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu',), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    native = backend()
    rows = []
    for size in (512, 8192, 32768, 65536, 100000):
        catalogue = native.catalogue_new()
        for node in range(-20, size-20):
            native.catalogue_add(catalogue, 0, 3, node, 0)
        prefixes = [f'rcd_sampler_v1|0|{event}|'.encode() for event in range(300000, 300064)]
        for threads in (1, 2, 4, 8):
            samples = []
            for _ in range(3):
                before = native.hash_vector_groups()
                started = perf_counter()
                answers = [native.catalogue_select(catalogue, prefix, 0, 3, 4, 1, 0, 1, (), threads)
                           for prefix in prefixes]
                seconds = perf_counter() - started
                samples.append(dict(seconds=seconds,
                                    digest=hashlib.sha256(repr(answers).encode()).hexdigest(),
                                    vector_groups=native.hash_vector_groups()-before))
            rows.append(dict(pool=size, threads=threads, samples=samples))
            print(json.dumps(rows[-1]), flush=True)
    result = dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  hash_backend=native.hash_backend(), rows=rows)
    (args.output/'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
