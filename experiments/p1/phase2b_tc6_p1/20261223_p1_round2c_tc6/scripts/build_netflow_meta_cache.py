#!/usr/bin/env python3
"""Read-only Netflow endpoint metadata extractor & field verification for Round 2C.

Run with DUCKDB_PYTHON (python)
so the main mstc-pids environment can load compact, exact per-dataset Netflow endpoint tables
without needing pyarrow/duckdb.

Writes ONLY inside experiments/p1/phase2b_tc6_p1/20261223_p1_round2c_tc6/netflow_meta_cache/.
"""
from __future__ import annotations

from collections import Counter
import datetime
import ipaddress
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import duckdb
import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

BASE_P1 = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1")
SRC_CACHE_ROOT = BASE_P1 / "20261222_p1_vs_9g" / "cache"
R2C_ROOT = BASE_P1 / "20261223_p1_round2c_tc6"
META_DIR = R2C_ROOT / "netflow_meta_cache"
PARQUET_ROOT = (Path(__file__).resolve().parents[5] / "experiments/stage9g/pidsmaker/datasets")

# Generic cross-OS ephemeral port boundary:
# Covers FreeBSD (10000..65535), Linux (32768..60999), IANA dynamic (49152..65535),
# cleanly separating all service ports (1..9999; verified 0 ports >= 10000 have count >= 50 across TC6).
EPHEM_PORT_MIN = 10000

DS_MAP = [
    ("CLEARSCOPE_E3", "clearscope_e3"),
    ("CADETS_E5", "cadets_e5"),
    ("THEIA_E3", "theia_e3"),
    ("THEIA_E5", "theia_e5"),
    ("CLEARSCOPE_E5", "clearscope_e5"),
    ("CADETS_E3", "cadets_e3"),
]

# Norm direction codes:
#   -1: invalid / unconstructible
#    0: local_client_to_remote_svc  (src_port >= EPHEM_PORT_MIN, dst_port < EPHEM_PORT_MIN)
#    1: remote_client_to_local_svc  (src_port < EPHEM_PORT_MIN, dst_port >= EPHEM_PORT_MIN)
#    2: symmetric_svc               (src_port == dst_port < EPHEM_PORT_MIN)


def norm_ip(raw: object) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "na", "n/a", "null", "0", "-1", "local", "<null>", "<unknown>"):
        return None
    if s.lower() == "localhost":
        return "127.0.0.1"
    if s.startswith("::ffff:"):
        s = s[7:]
    try:
        ip = ipaddress.ip_address(s)
        if ip.is_unspecified:
            return None
        return str(ip)
    except ValueError:
        return None


def norm_port(raw: object) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or not s.isdigit():
        return None
    v = int(s)
    if v <= 0 or v > 65535:
        return None
    return v


def classify_netflow_endpoint(sa: object, sp: object, da: object, dp: object) -> tuple[int, int, str | None, str]:
    """Return (norm_dir_code, service_port, peer_addr, status_tag).

    In DARPA TC CDM NetFlowObject (exported to PidsMaker netflow_node_table),
    (src_addr, src_port) is (localAddress, localPort) and (dst_addr, dst_port) is (remoteAddress, remotePort).
    Protocol (`proto`) is absent from all 6 datasets' parquet/cache schemas and is recorded as None.
    Any missing, non-IP, unspecified, out-of-range port, or ambiguous port pair returns (-1, -1, None, reason).
    """
    nsa = norm_ip(sa)
    nda = norm_ip(da)
    nsp = norm_port(sp)
    ndp = norm_port(dp)
    if nsa is None or nda is None or nsp is None or ndp is None:
        return -1, -1, None, "missing_ip_or_port"
    s_eph = nsp >= EPHEM_PORT_MIN
    d_eph = ndp >= EPHEM_PORT_MIN
    if s_eph and not d_eph:
        return 0, ndp, nda, "ok_out_to_remote_svc"
    if (not s_eph) and d_eph:
        return 1, nsp, nda, "ok_in_from_remote_client"
    if (not s_eph) and (not d_eph):
        if nsp == ndp:
            return 2, nsp, nda, "ok_sym_svc"
        return -1, -1, None, "ambiguous_both_svc"
    return -1, -1, None, "ambiguous_both_ephem"


def main() -> None:
    du_root = shutil.disk_usage("/")
    du_data = shutil.disk_usage(".")
    assert du_data.free / (1024**3) >= 15.0 and du_root.free / (1024**3) >= 3.0, "Disk redline!"

    META_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "schema_note": (
            "Raw endpoints (src_addr, src_port, dst_addr, dst_port) recovered 100% by index_id/UUID alignment "
            "from read-only PidsMaker netflow_node_table/*.parquet (also mirrored in P3 nodes_meta.tsv.gz). "
            "IP protocol (`proto`) is absent from all 6 TC6 parquet/cache/UUID schemas -> uniformly set to None."
        ),
        "ephem_port_min": EPHEM_PORT_MIN,
        "proto_recoverable": False,
        "proto_value": None,
        "datasets": {},
    }

    for ds_u, ds_l in DS_MAP:
        t0 = perf_counter()
        p_dir = PARQUET_ROOT / ds_l / "netflow_node_table"
        files = sorted(str(x) for x in p_dir.glob("*.parquet"))
        flist = ", ".join(repr(f) for f in files)
        cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet([{flist}])").fetchall()]
        assert "proto" not in [c.lower() for c in cols] and "protocol" not in [c.lower() for c in cols]

        rows = con.execute(
            f"SELECT CAST(index_id AS INTEGER) AS nid, src_addr, src_port, dst_addr, dst_port "
            f"FROM read_parquet([{flist}]) ORDER BY nid"
        ).fetchall()

        cdir = SRC_CACHE_ROOT / ds_u
        with np.load(cdir / "node_meta.npz") as nm:
            nt = np.asarray(nm["node_types"], dtype=np.int8)
        meta_nf_nids = np.flatnonzero(nt == 2).astype(np.int32)
        pq_nids = np.array([r[0] for r in rows], dtype=np.int32)
        assert np.array_equal(meta_nf_nids, pq_nids), f"Netflow nid mismatch on {ds_u}!"

        m = len(rows)
        norm_dir = np.full(m, -1, dtype=np.int8)
        svc_port = np.full(m, -1, dtype=np.int32)
        peer_ip_id = np.full(m, -1, dtype=np.int32)
        nf_key_id = np.full(m, -1, dtype=np.int32)

        ip_to_id: dict[str, int] = {}
        key_to_id: dict[tuple[int, int, int], int] = {}
        node_status = Counter()

        for i, (_nid, sa, sp, da, dp) in enumerate(rows):
            nd, pt, pip, tag = classify_netflow_endpoint(sa, sp, da, dp)
            node_status[tag] += 1
            if nd >= 0 and pip is not None:
                ipid = ip_to_id.get(pip)
                if ipid is None:
                    ipid = len(ip_to_id)
                    ip_to_id[pip] = ipid
                k = (nd, pt, ipid)
                kid = key_to_id.get(k)
                if kid is None:
                    kid = len(key_to_id)
                    key_to_id[k] = kid
                norm_dir[i] = nd
                svc_port[i] = pt
                peer_ip_id[i] = ipid
                nf_key_id[i] = kid

        # Compute edge-level constructible coverage on TRAIN / VAL / TEST
        nid_to_pos = np.full(int(nt.size), -1, dtype=np.int32)
        nid_to_pos[pq_nids] = np.arange(m, dtype=np.int32)
        split_cov = {}
        for sp_name in ("train", "val", "test"):
            with np.load(cdir / f"events_{sp_name}.npz") as ev:
                s = ev["src"]
                d = ev["dst"]
            nf_m = (nt[s] == 2) | (nt[d] == 2)
            n_tot = int(nf_m.sum())
            if n_tot > 0:
                nf_ep = np.where(nt[s[nf_m]] == 2, s[nf_m], d[nf_m])
                pos = nid_to_pos[nf_ep]
                n_ok = int((nf_key_id[pos] >= 0).sum())
            else:
                n_ok = 0
            split_cov[sp_name] = {
                "nf_edges": n_tot,
                "constructible_edges": n_ok,
                "coverage_pct": round(100.0 * n_ok / max(n_tot, 1), 2),
            }

        out_npz = META_DIR / f"{ds_u}_nf_meta.npz"
        np.savez_compressed(
            out_npz,
            nf_nids=pq_nids,
            norm_dir=norm_dir,
            svc_port=svc_port,
            peer_ip_id=peer_ip_id,
            nf_key_id=nf_key_id,
        )
        ip_vocab = [""] * len(ip_to_id)
        for ip_s, idx in ip_to_id.items():
            ip_vocab[idx] = ip_s
        (META_DIR / f"{ds_u}_nf_vocab.json").write_text(
            json.dumps({"peer_ip_vocab": ip_vocab, "num_unique_nf_keys": len(key_to_id)}),
            encoding="utf-8",
        )

        rec = {
            "parquet_columns": cols,
            "num_nf_nodes": m,
            "index_id_exact_match": True,
            "num_valid_nf_nodes": int((nf_key_id >= 0).sum()),
            "valid_node_pct": round(100.0 * int((nf_key_id >= 0).sum()) / max(m, 1), 2),
            "num_unique_peer_ips": len(ip_to_id),
            "num_unique_nf_keys": len(key_to_id),
            "node_status_counts": dict(node_status),
            "split_edge_coverage": split_cov,
            "cache_kib": round(out_npz.stat().st_size / 1024.0, 1),
            "wall_s": round(perf_counter() - t0, 3),
        }
        report["datasets"][ds_u] = rec
        print(
            f"[NF_META {ds_u:13s}] nodes={m:6d} valid={rec['valid_node_pct']:5.1f}% "
            f"uniq_keys={len(key_to_id):6d} | edge cov TR/VA/TE="
            f"{split_cov['train']['coverage_pct']:.1f}%/{split_cov['val']['coverage_pct']:.1f}%/{split_cov['test']['coverage_pct']:.1f}% "
            f"| {rec['cache_kib']:.0f} KiB ({rec['wall_s']:.2f}s)",
            flush=True,
        )

    (META_DIR / "field_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {META_DIR / 'field_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
