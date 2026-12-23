"""Recompute the two operating points from persisted predictions before scoring."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "phase2b_tc6_stage9g/20261221_stage9g_freeze"))
import freeze_9g as f

if __name__ == "__main__":
    f.phase1_merge_and_persist_preds()
    manifest = json.loads((f.STAGE7_DIR / "benchmark_manifest.json").read_text())
    truth, preds, scores, _ = f.phase2_evaluate_all_30(manifest)
    f.build_core_tables(truth, preds, scores)
    for name in ("cells.csv", "dataset.csv", "macro.csv", "overlap.csv"):
        print(name, "identical" if (root / "final" / name).read_bytes() ==
              (f.OUT_DIR / name).read_bytes() else "differs")
