"""DARPA TC 6-dataset protocol loader, nested GT resolver, and neutral metadata/cache I/O.

Enforces:
- Strict US/Eastern (EDT) protocol dates from `mstc_phase2b_tc6_forward_v1`.
- Bijective entity indexing via `(dataset, entity_type, canonical_uuid) <-> index_id`.
- Neutral cross-environment exchange (NPZ / Parquet / JSON / TSV.GZ only; ZERO pickle).
- Deterministic TRAIN-only 67-dim feature caching compatible with `Phase2FastHistory`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

# Exact 0-based `rel2id - 1` ordering from `src/config.py:1168-1189` and `relation_mapping.json`
REL10_ORDER: tuple[str, ...] = (
    "EVENT_CONNECT",   # 0 (rel2id=1)
    "EVENT_EXECUTE",   # 1 (rel2id=2)
    "EVENT_OPEN",      # 2 (rel2id=3)
    "EVENT_READ",      # 3 (rel2id=4)
    "EVENT_RECVFROM",  # 4 (rel2id=5)
    "EVENT_RECVMSG",   # 5 (rel2id=6)
    "EVENT_SENDMSG",   # 6 (rel2id=7)
    "EVENT_SENDTO",    # 7 (rel2id=8)
    "EVENT_WRITE",     # 8 (rel2id=9)
    "EVENT_CLONE",     # 9 (rel2id=10)
)
REL10_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(REL10_ORDER)}
ID_TO_REL10: dict[int, str] = {idx: name for idx, name in enumerate(REL10_ORDER)}

# R10-M maps FreeBSD EVENT_FORK -> unified process-creation slot EVENT_CLONE (id=9)
# while preserving original raw operation provenance in a dedicated array (`orig_rel_code`).
R10M_EXTRA_MAP: dict[str, str] = {"EVENT_FORK": "EVENT_CLONE"}
ORIG_REL_CODE: dict[str, int] = {name: idx for idx, name in enumerate(REL10_ORDER)}
ORIG_REL_CODE["EVENT_FORK"] = 10

NODE_TYPE_NAME_TO_ID: dict[str, int] = {"subject": 0, "file": 1, "netflow": 2}
NODE_TYPE_ID_TO_NAME: dict[int, str] = {0: "subject", 1: "file", 2: "netflow"}

DEFAULT_PREFLIGHT_SPLITS = Path(
    "experiments/stage9g/phase2b_tc6_v1/preflight/20261218_160900_tc6_preflight_v1/resolved_splits.json"
)
DEFAULT_GT_ROOT = Path("./Ground_Truth/darpa").resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_protocol(splits_json: Path | str = DEFAULT_PREFLIGHT_SPLITS) -> dict[str, Any]:
    path = Path(splits_json)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "datasets" not in data:
        raise ValueError(f"Invalid protocol file (missing 'datasets'): {path}")
    return data


def resolve_gt_path(rel_path: str, gt_root: Path | str = DEFAULT_GT_ROOT) -> Path:
    root = Path(gt_root)
    for cand in (root / "darpa" / rel_path, root / rel_path):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Ground truth CSV not found for {rel_path!r} under {root}")


def load_gt_uuids(gt_files_rel: Sequence[str], gt_root: Path | str = DEFAULT_GT_ROOT) -> dict[str, list[str]]:
    """Read GT CSVs and return scenario -> deduplicated list of raw UUID strings (preserving order)."""
    out: dict[str, list[str]] = {}
    for rel in gt_files_rel:
        p = resolve_gt_path(rel, gt_root=gt_root)
        seen: set[str] = set()
        uuids: list[str] = []
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                tok = s.split(",")[0].strip().strip('"').strip("'")
                if not tok or tok.lower() in {"uuid", "node_uuid", "id"}:
                    continue
                if tok not in seen:
                    seen.add(tok)
                    uuids.append(tok)
        out[rel] = uuids
    return out


def escape_tsv_field(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def unescape_tsv_field(val: str) -> str:
    # Fast single-pass unescape matching escape_tsv_field
    if "\\" not in val:
        return val
    out: list[str] = []
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if ch == "\\" and i + 1 < n:
            nxt = val[i + 1]
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def read_neutral_node_metadata(
    meta_tsv_gz: Path | str,
    num_nodes: int | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Load neutral gzipped TSV (`index_id\\tnode_type\\tcanonical_uuid\\traw_msg`) without pickle.

    Returns
    -------
    node_types : np.ndarray[int8] of length N
    uuids : list[str] of length N
    msgs : list[str] of length N
    """
    path = Path(meta_tsv_gz)
    if num_nodes is not None:
        node_types = np.full(int(num_nodes), -1, dtype=np.int8)
        uuids = [""] * int(num_nodes)
        msgs = [""] * int(num_nodes)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            header = fh.readline()
            if not header.startswith("index_id\t"):
                fh.seek(0)
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                nid = int(parts[0])
                node_types[nid] = int(parts[1])
                uuids[nid] = parts[2]
                msgs[nid] = unescape_tsv_field(parts[3])
        return node_types, uuids, msgs

    rows: list[tuple[int, int, str, str]] = []
    max_id = -1
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            if nid > max_id:
                max_id = nid
            rows.append((nid, int(parts[1]), parts[2], unescape_tsv_field(parts[3])))
    n = max_id + 1
    node_types = np.full(n, -1, dtype=np.int8)
    uuids = [""] * n
    msgs = [""] * n
    for nid, nt, u, m in rows:
        node_types[nid] = nt
        uuids[nid] = u
        msgs[nid] = m
    return node_types, uuids, msgs


def build_phase2_features_from_neutral(
    dataset: str,
    cache_dir: Path | str,
    *,
    meta_tsv_gz: Path | str | None = None,
    emb_dim: int = 64,
    seed: int = 0,
    w2v_epochs: int = 20,
    w2v_window: int = 5,
    w2v_workers: int = 1,
    save_redundant_node_w2v: bool = False,
    normalization_mode: str = "p0_legacy",
) -> dict[str, Any]:
    """Build deterministic TRAIN-only 67-dim features in `mstc-pids` from neutral files.

    Reads `compact_train.npz`, `compact_val.npz`, `compact_test.npz` and `nodes_meta.tsv.gz`
    (zero pickle!). Produces `node_features.npy`, `node_types.npy`, `word2vec.model`,
    `node_template_ids.npy`, `templates_vocab.json`, `train_template_counts.json`, and
    `cache_manifest.json` compatible with `Phase2FastHistory`.

    Parameters
    ----------
    normalization_mode : {"p0_legacy", "p3_v1"}
        - "p0_legacy": original `semantic_normalization.normalize_entity_text`.
        - "p3_v1": audited Stage 3.5 P3 generic normalizer (`// -> /`, valid IPv4-mapped IPv6
          `::ffff:a.b.c.d` -> IPv4 `/16` classifier, `<UNNAMED fd:...>` -> `ip_unnamed_fd`),
          applied consistently across tokens, Word2Vec, templates, and TRAIN template counts.
    """
    from gensim.models import Word2Vec
    from mstc.norm_trial import trial_normalize_entity_text
    from mstc.semantic_normalization import (
        _embed_unique_entities,
        _stable_hash,
        normalize_entity_text,
        tokenize_normalized_entity,
    )

    if normalization_mode not in ("p0_legacy", "p3_v1"):
        raise ValueError(f"Unsupported normalization_mode={normalization_mode!r}; expected 'p0_legacy' or 'p3_v1'")
    norm_fn = trial_normalize_entity_text if normalization_mode == "p3_v1" else normalize_entity_text

    started = perf_counter()
    cdir = Path(cache_dir)
    meta_path = Path(meta_tsv_gz) if meta_tsv_gz is not None else (cdir / "nodes_meta.tsv.gz")

    with np.load(cdir / "compact_train.npz") as tr:
        tr_src = tr["src"]
        tr_dst = tr["dst"]
        train_cnt = int(tr_src.size)
        train_unique_nodes = np.unique(np.concatenate([tr_src, tr_dst]))
    with np.load(cdir / "compact_val.npz") as va:
        val_cnt = int(va["src"].size)
    with np.load(cdir / "compact_test.npz") as te:
        test_cnt = int(te["src"].size)

    # First read conversion_manifest if present for exact num_nodes
    conv_mf_path = cdir / "conversion_manifest.json"
    expected_n = None
    if conv_mf_path.exists():
        conv_mf = json.loads(conv_mf_path.read_text(encoding="utf-8"))
        expected_n = int(conv_mf["num_nodes"])

    # Stream metadata once to populate node_types, normalized template IDs, and TRAIN template frequencies
    if expected_n is None:
        node_types, _, msgs = read_neutral_node_metadata(meta_path, num_nodes=None)
        num_nodes = int(node_types.size)
        is_train = np.zeros(num_nodes, dtype=bool)
        is_train[train_unique_nodes] = True

        unique_norm_to_id: dict[tuple[int, str], int] = {}
        unique_norm_list: list[tuple[int, str]] = []
        node_to_norm_id = np.empty(num_nodes, dtype=np.int32)
        train_norm_to_freq: dict[tuple[int, str], int] = {}
        for nid in range(num_nodes):
            nt = int(node_types[nid])
            norm = norm_fn(nt, msgs[nid])
            key = (nt, norm)
            uid = unique_norm_to_id.get(key)
            if uid is None:
                uid = len(unique_norm_list)
                unique_norm_to_id[key] = uid
                unique_norm_list.append(key)
            node_to_norm_id[nid] = uid
            if is_train[nid]:
                train_norm_to_freq[key] = train_norm_to_freq.get(key, 0) + 1
        del msgs
    else:
        num_nodes = expected_n
        node_types = np.full(num_nodes, -1, dtype=np.int8)
        is_train = np.zeros(num_nodes, dtype=bool)
        is_train[train_unique_nodes] = True
        unique_norm_to_id = {}
        unique_norm_list = []
        node_to_norm_id = np.empty(num_nodes, dtype=np.int32)
        train_norm_to_freq = {}
        with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
            header = fh.readline()
            if not header.startswith("index_id\t"):
                fh.seek(0)
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                nid = int(parts[0])
                nt = int(parts[1])
                raw_msg = unescape_tsv_field(parts[3])
                node_types[nid] = nt
                norm = norm_fn(nt, raw_msg)
                key = (nt, norm)
                uid = unique_norm_to_id.get(key)
                if uid is None:
                    uid = len(unique_norm_list)
                    unique_norm_to_id[key] = uid
                    unique_norm_list.append(key)
                node_to_norm_id[nid] = uid
                if is_train[nid]:
                    train_norm_to_freq[key] = train_norm_to_freq.get(key, 0) + 1

    if np.any(node_types < 0):
        missing = int(np.sum(node_types < 0))
        raise RuntimeError(f"{dataset}: {missing} nodes missing from neutral metadata {meta_path}")

    # Exact deterministic sorted corpus order matching semantic_normalization.py:559-581
    corpus_sentences: list[list[str]] = []
    for (nt, norm_str), freq in sorted(train_norm_to_freq.items()):
        toks = tokenize_normalized_entity(nt, norm_str)
        reps = 1 + int(np.log2(max(1, freq)))
        for _ in range(reps):
            corpus_sentences.append(toks)
    if not corpus_sentences:
        corpus_sentences = [["type:subject", "<EMPTY>"]]

    w2v_model = Word2Vec(
        sentences=corpus_sentences,
        vector_size=int(emb_dim),
        window=int(w2v_window),
        min_count=1,
        sg=1,
        workers=int(w2v_workers),
        epochs=int(w2v_epochs),
        negative=5,
        seed=int(seed),
        hashfxn=_stable_hash,
    )
    w2v_path = cdir / "word2vec.model"
    w2v_model.save(str(w2v_path))

    unique_embs = _embed_unique_entities(
        w2v_model, unique_norm_list, int(emb_dim), use_normalization=True
    )

    # Stream-write node_features.npy without holding an extra redundant node_w2v copy for 15M nodes
    nf_path = cdir / "node_features.npy"
    node_features = np.zeros((num_nodes, 3 + int(emb_dim)), dtype=np.float32)
    node_features[np.arange(num_nodes), node_types] = 1.0
    chunk = 500_000
    for s0 in range(0, num_nodes, chunk):
        s1 = min(num_nodes, s0 + chunk)
        node_features[s0:s1, 3:] = unique_embs[node_to_norm_id[s0:s1]]
    np.save(nf_path, node_features)

    sha_map: dict[str, str] = {
        "compact_train.npz": sha256_file(cdir / "compact_train.npz"),
        "compact_val.npz": sha256_file(cdir / "compact_val.npz"),
        "compact_test.npz": sha256_file(cdir / "compact_test.npz"),
        "node_features.npy": sha256_file(nf_path),
    }

    if save_redundant_node_w2v:
        w2v_arr_path = cdir / "node_w2v.npy"
        np.save(w2v_arr_path, np.ascontiguousarray(node_features[:, 3:]))
        sha_map["node_w2v.npy"] = sha256_file(w2v_arr_path)

    del node_features

    nt_path = cdir / "node_types.npy"
    np.save(nt_path, node_types)
    sha_map["node_types.npy"] = sha256_file(nt_path)

    # Save neutral template IDs & template vocab (avoids pickle for Stage 3!)
    tpl_ids_path = cdir / "node_template_ids.npy"
    np.save(tpl_ids_path, node_to_norm_id)
    tpl_vocab_path = cdir / "templates_vocab.json"
    tpl_vocab = {
        "templates": [{"id": i, "node_type": int(nt), "text": txt} for i, (nt, txt) in enumerate(unique_norm_list)],
    }
    tpl_vocab_path.write_text(json.dumps(tpl_vocab, ensure_ascii=False), encoding="utf-8")
    sha_map["node_template_ids.npy"] = sha256_file(tpl_ids_path)
    sha_map["templates_vocab.json"] = sha256_file(tpl_vocab_path)

    # Compute & persist exact TRAIN endpoint-occurrence template counts (matches CoAnomalyDetector.fit_train_familiarity)
    all_tr_nodes = np.concatenate([tr_src.astype(np.int64, copy=False), tr_dst.astype(np.int64, copy=False)])
    uniq_tr_nids, tr_node_cnts = np.unique(all_tr_nodes, return_counts=True)
    tr_tpl_ids = node_to_norm_id[uniq_tr_nids].astype(np.int64, copy=False)
    uniq_tr_tpls, inv_tr = np.unique(tr_tpl_ids, return_inverse=True)
    tr_tpl_totals = np.bincount(inv_tr, weights=tr_node_cnts.astype(np.float64))
    train_tpl_counts_map = {
        str(int(tid)): int(round(tot)) for tid, tot in zip(uniq_tr_tpls.tolist(), tr_tpl_totals.tolist())
    }
    tr_tpl_counts_path = cdir / "train_template_counts.json"
    tr_tpl_counts_path.write_text(
        json.dumps(
            {
                "normalization_mode": normalization_mode,
                "train_events": int(train_cnt),
                "num_seen_templates": len(train_tpl_counts_map),
                "counts": train_tpl_counts_map,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sha_map["train_template_counts.json"] = sha256_file(tr_tpl_counts_path)

    vocab_tokens = sorted(w2v_model.wv.key_to_index.keys())
    vocab_hash = hashlib.sha256("\n".join(vocab_tokens).encode("utf-8")).hexdigest()

    import gensim
    manifest = {
        "version": "mstc_phase2_1_semantic_cache_v1",
        "stage35_neutral_exchange": True,
        "normalization_mode": normalization_mode,
        "dataset": dataset,
        "corpus_scope": "train_only",
        "w2v_corpus_scope": "train_only",
        "use_normalization": True,
        "num_nodes": int(num_nodes),
        "emb_dim": int(emb_dim),
        "feature_dim": int(3 + emb_dim),
        "seed": int(seed),
        "w2v_epochs": int(w2v_epochs),
        "w2v_window": int(w2v_window),
        "w2v_workers": int(w2v_workers),
        "gensim_version": str(gensim.__version__),
        "numpy_version": str(np.__version__),
        "w2v_vocab_size": len(vocab_tokens),
        "w2v_vocab_sha256": vocab_hash,
        "train_limit": None,
        "val_limit": None,
        "test_limit": None,
        "train_events": int(train_cnt),
        "val_events": int(val_cnt),
        "test_events": int(test_cnt),
        "train_unique_nodes": int(train_unique_nodes.size),
        "train_unique_normalized_entities": int(len(train_norm_to_freq)),
        "w2v_corpus_unique_nodes": int(train_unique_nodes.size),
        "w2v_corpus_unique_normalized_entities": int(len(train_norm_to_freq)),
        "all_unique_normalized_entities": int(len(unique_norm_list)),
        "redundant_node_w2v_saved": bool(save_redundant_node_w2v),
        "build_seconds": round(perf_counter() - started, 3),
        "sha256": sha_map,
    }
    (cdir / "cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest["cache_dir"] = str(cdir)
    return manifest
