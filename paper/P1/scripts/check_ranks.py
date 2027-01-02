"""Validate emitted alert order, truth and complete tie-block budgets."""
import json
import sys
from pathlib import Path
import pandas as pd

p = Path(__file__).resolve().parents[1]
h = p.parents[1] / "experiments/v2_netflow_ab/v18_posthoc"
sys.path.insert(0, str(h))
from v18core import queue_stats

q = pd.read_csv(p / "results/queues.csv")
rows = pd.read_csv(h / "per_cell_v2.tsv", sep="\t").query("method == '11_k8'")
assert not q.duplicated(["dataset", "seed", "uuid"]).any()
for row in rows.itertuples():
    a = q[(q.dataset == row.dataset) & (q.seed == row.seed)]
    truth = json.loads((p / f"results/truth/truth_{row.dataset}.json").read_text())
    assert a["rank"].tolist() == list(range(1, len(a)+1))
    assert a.score.is_monotonic_decreasing
    assert a.uuid.isin(truth["positive"]).eq(a.positive).all()
    stats = queue_stats(a.uuid, a.score, a.positive)
    assert stats["native"] == (row.native_TP, row.native_FP)
    assert stats["topk_tp"] == (row.q50_tp_lo, row.q50_tp_hi)
    for limit, result in stats["at"].items():
        assert result["tp"] == getattr(row, f"at{limit}_TP")
        assert result["fp"] == getattr(row, f"at{limit}_FP")
assert len(q) == rows.native_TP.sum() + rows.native_FP.sum()
print(len(rows), "queues verified,", len(q), "alerts")
