import csv
from collections import Counter
from copy import deepcopy
import io
import math

import pytest
import torch

from mstc.calibration import HierarchicalRelationCalibrator
from mstc.multiscale_encoder import MultiScaleOrthrusEncoder
from mstc.nta_experiment import make_test_writers, write_test_rows
from mstc.paired_evaluation import TopNodes
from mstc.paired_experiment import NTA_RECORD_FIELDS


@pytest.mark.parametrize("size", [0, 257])
def test_live_projection_writes_preserve_fp32_and_adam(size):
    generator = torch.Generator().manual_seed(71)
    features = torch.randn(530, 16, generator=generator)
    indices = torch.randperm(400, generator=generator)[:size].tolist()
    writes = list(zip(range(39, 39 + size), indices))
    first = torch.nn.Linear(16, 12)
    second = deepcopy(first)
    first_opt, second_opt = [torch.optim.Adam(layer.parameters()) for layer in (first, second)]

    for _ in range(2):
        expected = torch.zeros(400, 12)
        actual = expected.clone()
        for row, index in writes:
            expected[index] = first(features[row])
        MultiScaleOrthrusEncoder._write_live_history(actual, second, features, iter(writes))
        assert torch.equal(expected, actual)
        if size:
            for value, optimizer in ((expected, first_opt), (actual, second_opt)):
                optimizer.zero_grad(set_to_none=True)
                value.square().sum().backward()
                optimizer.step()
            for p, q in zip(first.parameters(), second.parameters()):
                assert torch.equal(p, q)
                assert torch.equal(p.grad, q.grad)
                for key, value in first_opt.state[p].items():
                    assert torch.equal(value, second_opt.state[q][key])


def test_columnar_test_writer_matches_scalar_calibration_and_endpoint_order():
    normal = [{"src_type": 1, "dst_type": 2, "edge_type_index": r, "score_raw": x}
              for r in (0, 1) for x in (.1, .2, .2, .8, 1.5)]
    calibrator = HierarchicalRelationCalibrator(min_triplet_samples=2, min_type_pair_samples=2).fit(normal)
    fields = NTA_RECORD_FIELDS
    source = [(i, 10, src, dst, 1, 2, rel, old, old, None, None,
               False, 0, old, aligned, .1, 0, False)
              for i, (src, dst, rel, old, aligned) in enumerate(
                  [(2, 2, 0, .2, .8), (2, 9, 3, .8, .2), (8, 2, 1, .1, 2.1)] * 3)]
    files = {mode: io.StringIO(newline="") for mode in ("S0", "S1")}
    counts = Counter()
    aggs = {mode: TopNodes() for mode in files}
    write_test_rows(source, make_test_writers(files, fields), fields,
                    dict.fromkeys(files, calibrator), {mode: {} for mode in files}, aggs, counts)

    assert counts == Counter(n for row in source for n in row[2:4])
    for mode, field in (("S0", "loss_type"), ("S1", "score_nta")):
        want = TopNodes()
        rows = list(csv.DictReader(io.StringIO(files[mode].getvalue())))
        assert [int(row["event_index"]) for row in rows] == list(range(len(source)))
        for old, observed in zip(source, rows):
            expected = dict(zip(fields, old))
            raw = expected[field]
            view = {key: expected[key] for key in ("src_type", "dst_type", "edge_type_index")}
            result = calibrator.calibrate([dict(view, score_raw=raw)])[0]
            assert float(observed["score_raw"]) == raw
            assert observed["score_mode"] == mode
            score = -math.log(max(result["empirical_p"], calibrator.epsilon))
            assert float(observed["score_calibrated"]) == score
            assert float(observed["empirical_p"]) == result["empirical_p"]
            want.add(expected["srcnode"], expected["dstnode"], score)
        assert want.scores() == aggs[mode].scores()


@pytest.mark.parametrize("prefix_size", [27, 28, 107, 108])
def test_dense_native_pool_retains_exact_digest_order(prefix_size):
    from hashlib import blake2b

    native = pytest.importorskip("mstc._rcd_native")
    if native.hash_backend() != "avx2":
        pytest.skip("需要 AVX2")
    catalogue = native.catalogue_new()
    nodes = [-(2**63), *range(16384), 2**63 - 1]
    prefix = b"n" * prefix_size
    excluded = {7, 12, 150, 8195}
    for node in nodes:
        native.catalogue_add(catalogue, 0, 0, node, 10 if node % 13 else 20)
    expected = sorted(
        (blake2b(prefix + str(node).encode(), digest_size=16).digest(), node, 0)
        for node in nodes if node % 13 and node not in excluded and node not in (3, 4)
    )[:4]
    for threads in (1, 2, 8):
        assert native.catalogue_select(catalogue, prefix, 0, 0, 4, 20, 3, 4,
                                       tuple(excluded), threads) == expected
