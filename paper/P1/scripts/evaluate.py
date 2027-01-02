"""Recompute V2 aggregates from native cells and budget-constrained operating points."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[3]
v = root / "experiments/v2_netflow_ab"
h = v / "v18_posthoc"
tables = v / "batch1_causalite_full/tables"
out = Path(os.getenv("P1_OUT", str(Path(os.getenv("CAUSALITE_DATA", root / ".causalite")) / "v2_replay")))
keys = ["dataset", "seed"]


def compute():
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(h / "per_cell_v2.tsv", sep="\t")
    native = cells[cells.row_type != "ext_best_of_7"].copy()
    assert native.groupby(keys + ["method"]).size().eq(1).all()
    assert native.groupby(keys).size().tolist() == [8] * 30
    assert set(native.seed) == set(range(5))
    native.columns = native.columns.str.replace("^native_", "", regex=True)
    tp, fp, fn, tn = [native[k].astype(float) for k in ("TP", "FP", "FN", "TN")]
    assert (tp + fn == native.n_gt_active).all()
    assert (tp + fp + fn + tn == native.eval_universe).all()
    native["MCC"] = ((tp*tn - fp*fn) / np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))).fillna(0)
    native["F1"] = 2*tp / (2*tp+fp+fn)
    for k in ("MCC", "F1"):
        np.testing.assert_allclose(native[k], cells.loc[native.index, "native_"+k], atol=1e-6)
    cols = ["TP", "FP", "FN", "Hits", "MCC", "ADP", "F1"]
    grouped = native.groupby(["method", "seed"])
    seed = grouped[cols[:4]].sum().join(grouped[cols[4:]].mean())
    seed.to_csv(out / "per_seed.csv")
    macro = seed.groupby(level=0).mean()
    macro.to_csv(out / "macro.csv")
    ds = native.groupby(["dataset", "method"])[cols].mean()
    ds.to_csv(out / "datasets.csv")
    ref = pd.read_csv(h / "table2_main_tuned_v2_means.csv")
    for row in ref.itertuples():
        calc = macro.loc[row.method] if row.scope == "MACRO_6" else ds.loc[row.scope, row.method]
        np.testing.assert_allclose(calc, [row.TP_per_seed_mean, row.FP_per_seed_mean, row.FN_per_seed_mean,
                                         row.Hits_per_seed_mean, row.MCC_mean, row.ADP_mean, row.F1_mean], atol=2e-6)
    official = pd.read_csv(v / "final_v2_tables/table2_main_tuned_v2.csv")
    for row in official.itertuples():
        group = native[native.method == row.method]
        if row.scope != "MACRO_6":
            group = group[group.dataset == row.scope]
        np.testing.assert_array_equal(group[cols[:3]].sum(), [row.TP_sum, row.FP_sum, row.FN_sum])
        np.testing.assert_allclose(group[cols[4:]].mean(), [row.MCC_mean, row.ADP_mean, row.F1_mean], atol=2e-6)
    c = native[native.method == "11_k8"].set_index(keys)
    for row in pd.read_csv(v / "final_v2_tables/causalite_6ds_full_metrics_v2.csv").itertuples():
        group = c if row.dataset == "MACRO_6" else c.loc[row.dataset]
        np.testing.assert_array_equal(group[cols[:4]].sum(), [row.TP_sum, row.FP_sum, row.FN_sum, row.Hits_sum])
        np.testing.assert_allclose(group.ADP.mean(), row.ADP_FixedBG_mean, atol=2e-6)
    ext = native[native.row_type == "baseline"]
    assert (ext.atB_FP <= ext.B_causalite_FP).all()
    best = ext.groupby(keys).atB_TP.max()
    assert (ext.groupby(keys).B_causalite_FP.min() == c.FP.sort_index()).all()
    np.testing.assert_equal(best.values, cells[cells.row_type == "ext_best_of_7"].set_index(keys).sort_index().atB_TP.values)
    paired = c[["TP", "FP"]].join(best.rename("external"))
    paired.to_csv(out / "budget.csv")
    print(macro.to_string())
    t, f, n = c[cols[:3]].sum()
    print("TP FP FN, pooled P F1", t, f, n, t/(t+f), 2*t/(2*t+f+n), "scenarios/seed", c.n_scenarios_total.sum()/5)
    print("W/T/L", np.sign(paired.TP-paired.external).value_counts().to_dict())
    for frame in [paired, paired.drop("THEIA_E3", level="dataset")]:
        print(frame.groupby("seed")[["TP","external"]].sum().mean().to_dict())
    ab = pd.read_csv(tables / "ch3_ablation_v2.csv")
    full = ab[ab.method == "11_k8"].set_index(keys)
    np.testing.assert_array_equal(full[cols[:3]].sort_index().values, c[cols[:3]].sort_index().values)
    variants = ab.groupby("method")[["TP","FP"]].sum()/5
    backend = pd.read_csv(tables / "backend_cells_v2.csv")
    base = backend[backend.config == "C"].set_index(keys)
    np.testing.assert_array_equal(base[cols[:3]].sort_index().values,
                                  ab[ab.method == "C"].set_index(keys)[cols[:3]].sort_index().values)
    backend.groupby("config")[["TP", "FP", "MCC"]].mean().to_csv(out / "backend_cell_means.csv")
    controls = pd.read_csv(tables / "tab5_ablation_6ds_v2.csv").set_index("source_key")
    for label, method in [("Base-C", "C"), ("U2 (00)", "00"), ("11_sh", "11_sh"), ("11_k8", "11_k8")]:
        assert variants.loc[method, "FP"] == controls.loc[label, "V2_FP_per_seed"]
    variants.to_csv(out / "ablation.csv")
    print(variants.loc[["C","00","01","10_sh","11_sh","11_k8"],"FP"].tolist(),
          100*(1-variants.loc["11_k8","FP"]/variants.loc["00","FP"]))
    costs = pd.read_csv(tables / "tab4_overhead_v2.csv").query("dataset != 'TOTAL_PEAK'")
    runs = pd.read_csv(tables / "speed_v1_bench_runs_v2.csv").query("mode == 'Deploy'")
    timing = pd.read_csv(h / "table4b_overhead_v2.csv").set_index("method").loc["11_k8"]
    np.testing.assert_allclose([costs.V2_Total_s.sum(), runs.peak_rss_mb.max(), runs.peak_vram_smi_mb.max(),
                                runs.peak_vram_alloc_mb.max()],
                               timing[["Total_s","Peak_RAM_MiB","Peak_VRAM_smi_MiB","Peak_VRAM_MiB"]].astype(float), atol=.002)
    print("s, events/s, GiB, SMI MiB, allocated MiB", costs.V2_Total_s.sum(),
          runs.test_raw_events.sum()/runs.stream_infer_sec.sum(), runs.peak_rss_mb.max()/1024,
          runs.peak_vram_smi_mb.max(), runs.peak_vram_alloc_mb.max())


if __name__ == "__main__":
    compute()
