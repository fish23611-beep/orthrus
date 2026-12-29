"""TC6 truth loader for scenario evaluation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

REPO = (Path(__file__).resolve().parents[3])
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")
STAGE7_MANIFEST = REPO / "experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json"
sys.path.insert(0,str(REPO / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"))
import stage9b_eval_and_adp as ev9  # noqa: E402
from src.recon.contracts import WINDOW_NS_DEFAULT, Anchor, TemporalGraph, TrainBgStats  # noqa: E402
EXPECTED_N_SCENARIOS: dict[str, int] = {
    "THEIA_E3": 2,
    "CADETS_E3": 3,
    "CLEARSCOPE_E3": 1,
    "THEIA_E5": 1,
    "CADETS_E5": 2,
    "CLEARSCOPE_E5": 3,
}

def load_dataset_truth_verified(ds: str) -> dict[str, Any]:
    """Load frozen dataset truth via `ev9.load_dataset_truth` and verify scenario count."""
    ds_u = ds.upper()
    manifest = json.loads(STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)
    assert truth["n_scenarios"] == EXPECTED_N_SCENARIOS[ds_u], (
        f"{ds_u}: expected {EXPECTED_N_SCENARIOS[ds_u]} scenarios, got {truth['n_scenarios']}"
    )
    return truth


