#!/usr/bin/env python3
"""Read-only protected zone inventory snapshot and verification helper."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

PROTECTED_DIRS = [
    "/tmp/orthrus-nta-p0-20261120",
    "/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_p0_seed0",
    "/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_v1",
    "/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1",
    "/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_2_v1",
    "/mnt/datadisk/yby/mstc/artifacts/mstc_paper_dual_protocol_v1",
]
SNAPSHOT_PATH = Path(
    "/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/readonly_preflight_snapshot.json"
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def scan_protected() -> dict:
    out = {}
    for root_str in PROTECTED_DIRS:
        root = Path(root_str)
        assert root.exists(), f"Missing protected dir: {root}"
        files = []
        manifest_hashes = {}
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                rel = str(fp.relative_to(root))
                st = fp.stat()
                files.append((rel, st.st_size, int(st.st_mtime_ns)))
                if fn in (
                    "frozen_val_manifest.json",
                    "frozen_evaluation.json",
                    "FROZEN_FRAMEWORK_SPEC.json",
                    "cache_manifest.json",
                    "dual_track_metrics.json",
                ):
                    manifest_hashes[rel] = _sha256(fp)
                    if fn in ("frozen_val_manifest.json", "frozen_evaluation.json"):
                        data = json.loads(fp.read_text(encoding="utf-8"))
                        assert data.get("test_read") is False, f"{fp} violated test_read=False"
        files.sort()
        digest = hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()
        out[root_str] = {
            "file_count": len(files),
            "tree_meta_sha256": digest,
            "manifest_hashes": manifest_hashes,
        }
    return out


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    cur = scan_protected()
    if mode == "snapshot":
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved pre-flight snapshot -> {SNAPSHOT_PATH}")
        for k, v in cur.items():
            print(f"  [SNAP] {k}: {v['file_count']} files, {len(v['manifest_hashes'])} manifests")
    elif mode == "verify":
        pre = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        assert set(pre.keys()) == set(cur.keys())
        for k in PROTECTED_DIRS:
            assert pre[k]["file_count"] == cur[k]["file_count"], (
                f"{k} file_count changed: {pre[k]['file_count']} -> {cur[k]['file_count']}"
            )
            assert pre[k]["tree_meta_sha256"] == cur[k]["tree_meta_sha256"], (
                f"{k} tree_meta_sha256 changed!"
            )
            assert pre[k]["manifest_hashes"] == cur[k]["manifest_hashes"], (
                f"{k} manifest_hashes changed!"
            )
            print(f"  [READ-ONLY VERIFIED] {k}: {cur[k]['file_count']} files intact, manifests identical")
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
