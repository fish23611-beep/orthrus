"""Generic static entity text normalization, TRAIN-only Word2Vec, and feature caching.

Phase 2 Module 1 (`mstc_phase2_semantic_v1`).

Constraints enforced here:
1. Normalization rules are completely generic (OS/path/IPC/network patterns only;
   zero dataset-specific or attack-label hardcoding).
2. Word2Vec embeddings are trained strictly on unique nodes observed in TRAIN
   (`split == 0`), never reading VAL/TEST events or labels.
3. Offline cache stores separate `compact_{train,val,test}.npz` split files so
   training/validation never need to read TEST events.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import re
from time import perf_counter
from typing import Any, Mapping, Sequence

from gensim.models import Word2Vec
import numpy as np
import torch

NODE_TYPE_NAME_TO_ID = {"subject": 0, "file": 1, "netflow": 2}
NODE_TYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

DEFAULT_SOURCE_ROOTS = {
    "THEIA_E3": Path("/mnt/datadisk/yby/mstc/artifacts/u4090_e3"),
    "THEIA_E5": Path("/mnt/datadisk/yby/mstc/artifacts/u4090_e5"),
}

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX_LONG_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_PROC_PID_RE = re.compile(r"(/proc/)\d+(?=/|$)")
_DEV_PTS_RE = re.compile(r"(/dev/pts/)\d+(?=/|$)")
_CHROMIUM_SHM_RE = re.compile(r"(org\.chromium\.)[A-Za-z0-9_-]{4,}")
_MOZ_TMP_PROFILE_RE = re.compile(r"(/tmp/mozilla_)[^/\s]+")
_FIREFOX_PROFILE_RE = re.compile(
    r"(/(?:\.cache/)?(?:\.?mozilla/firefox|\.?thunderbird)/)[A-Za-z0-9_-]+\.([^/\s]+)"
)
_TMP_RANDOM_BASENAME_RE = re.compile(
    r"(/(?:tmp|var/tmp|run/shm|dev/shm)/)(?=[^/\s]*[A-Z0-9])(?=[^/\s]*[a-z])[A-Za-z0-9._-]{8,}$"
)
_TMP_BIN_PART_RE = re.compile(
    r"(/(?:tmp|var/tmp|run/shm|dev/shm)/(?:[^/\s]+/)?)[A-Za-z0-9_-]{6,}(\.bin\.part|\.part|\.tmp)$"
)
_DOT_RAND_SUFFIX_RE = re.compile(r"(\.[A-Za-z0-9_-]{12,})$")

# Phase 2.1 generic browser/cache/URL/temp-PID normalization rules (zero attack hardcoding)
_URL_HTTPS_RE = re.compile(r"https://[^\s'\"<>]+", re.IGNORECASE)
_URL_HTTP_RE = re.compile(r"http://[^\s'\"<>]+", re.IGNORECASE)
_WWW_DOMAIN_RE = re.compile(
    r"(?<![/\w])www\.[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/[^\s'\"<>]*)?",
    re.IGNORECASE,
)
_CACHE_SUBDIR_ENTRY_RE = re.compile(
    r"(/(?:cache2/entries|cache2/doomed|safebrowsing(?:-updating)?|startupCache)/)[^/\s]+"
)
_CACHE_SUFFIX_BASENAME_RE = re.compile(
    r"(^|/)[^/\s]+(\.(?:cache|pset|sbstore|sqlite-wal|sqlite-shm|sqlite-journal))$"
)
_TMP_EMBEDDED_NUM_RE = re.compile(r"(/(?:tmp|var/tmp)/[^/\s]*?)\d{3,}")

# Firefox / browser dynamic IPC flags stripped generically
_STR_PREFS_RE = re.compile(
    r"-stringPrefs\s+.*?(?=\s+-(?:greomni|appomni|appdir|profile|parentBuildID|appBuildID|ipcChannelFd|childID)\b|$)"
)
_INT_PREFS_RE = re.compile(r"-intPrefs\s+\S+")
_BOOL_PREFS_RE = re.compile(r"-boolPrefs\s+\S+")
_CHILD_ID_RE = re.compile(r"-childID\s+\d+")
_CONTENTPROC_TAIL_RE = re.compile(r"\b\d+\s+(?:true|false)\s+(\w+)\s*$")
_SSH_USER_TTY_RE = re.compile(r"sshd:\s*[^\s@]+@(?:pts/\d+|tty\d+|notty)\b")
_TTY_SUFFIX_RE = re.compile(r"@(?:pts/\d+|tty\d+|notty)\b")
_PURE_NUM_TOK_RE = re.compile(r"^\d+$")
_NUM_PATH_SEG_RE = re.compile(r"/\d+(?=/|$)")
_TOKEN_SPLIT_RE = re.compile(r"[\s/:,=;|()\[\]{}<>]+")
_EPHEMERAL_PORT_MIN = 32768


def _coerce_node_type(node_type: int | str) -> int:
    if isinstance(node_type, (int, np.integer)):
        t = int(node_type)
        if t in NODE_TYPE_ID_TO_NAME:
            return t
    text = str(node_type).strip().lower()
    if text in NODE_TYPE_NAME_TO_ID:
        return NODE_TYPE_NAME_TO_ID[text]
    if text.isdigit() and int(text) in NODE_TYPE_ID_TO_NAME:
        return int(text)
    raise ValueError(f"Unsupported node_type: {node_type!r}")


def _strip_type_prefix(msg: str, type_name: str) -> str:
    prefix = f"{type_name}:"
    if msg.startswith(prefix):
        return msg[len(prefix) :].strip()
    for pfx in ("subject:", "file:", "netflow:"):
        if msg.startswith(pfx):
            return msg[len(pfx) :].strip()
    return msg.strip()


def _normalize_subject(body: str) -> str:
    if not body:
        return "<empty>"
    s = _INT_PREFS_RE.sub("-intPrefs <PREFS>", body)
    s = _BOOL_PREFS_RE.sub("-boolPrefs <PREFS>", s)
    s = _STR_PREFS_RE.sub("-stringPrefs <PREFS>", s)
    s = _CHILD_ID_RE.sub("-childID <N>", s)
    s = _CONTENTPROC_TAIL_RE.sub(r"<PID> <BOOL> \1", s)
    s = _SSH_USER_TTY_RE.sub("sshd: <USER>@<TTY>", s)
    s = _TTY_SUFFIX_RE.sub("@<TTY>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _HEX_LONG_RE.sub("<HEX>", s)
    s = _PROC_PID_RE.sub(r"\1<PID>", s)
    s = _DEV_PTS_RE.sub(r"\1<N>", s)
    s = _MOZ_TMP_PROFILE_RE.sub(r"\1<USER>", s)
    s = _FIREFOX_PROFILE_RE.sub(r"\1<PROFILE>.\2", s)
    s = _URL_HTTPS_RE.sub("url_https", s)
    s = _URL_HTTP_RE.sub("url_http", s)
    s = _WWW_DOMAIN_RE.sub("url_web", s)

    tokens = s.split()
    if not tokens:
        return "<empty>"

    # Preserve executable path (token 0) and collapse redundant exact duplicate exe / N/A
    exe = tokens[0]
    cleaned: list[str] = [exe]
    for tok in tokens[1:]:
        if tok == exe or tok == "N/A":
            continue
        if _PURE_NUM_TOK_RE.match(tok):
            cleaned.append("<NUM>")
            continue
        tok_norm = _NUM_PATH_SEG_RE.sub("/<NUM>", tok)
        cleaned.append(tok_norm)
    return " ".join(cleaned)


def _normalize_file(body: str) -> str:
    if not body:
        return "<empty>"
    s = body.strip()
    s = _UUID_RE.sub("<UUID>", s)
    s = _HEX_LONG_RE.sub("<HEX>", s)
    s = _PROC_PID_RE.sub(r"\1<PID>", s)
    s = _DEV_PTS_RE.sub(r"\1<N>", s)
    s = _MOZ_TMP_PROFILE_RE.sub(r"\1<USER>", s)
    s = _FIREFOX_PROFILE_RE.sub(r"\1<PROFILE>.\2", s)
    s = _CHROMIUM_SHM_RE.sub(r"\1<TMP>", s)
    s = _CACHE_SUBDIR_ENTRY_RE.sub(r"\1<CACHE>", s)
    if not s.startswith("/etc/"):
        s = _CACHE_SUFFIX_BASENAME_RE.sub(r"\1<CACHE_FILE>\2", s)
    s = _TMP_BIN_PART_RE.sub(r"\1<TMP>\2", s)
    # Only replace clearly random temp filenames in ephemeral shm/tmp directories
    s = _TMP_RANDOM_BASENAME_RE.sub(r"\1<TMP>", s)
    if s.startswith(("/tmp/", "/var/tmp/")):
        s = _TMP_EMBEDDED_NUM_RE.sub(r"\1<NUM>", s)
    if s.startswith(("/tmp/", "/var/tmp/", "/run/shm/", "/dev/shm/")):
        s = _DOT_RAND_SUFFIX_RE.sub(".<RAND>", s)
    s = _NUM_PATH_SEG_RE.sub("/<NUM>", s)
    return s


def _classify_ip_and_prefix(ip: str) -> str:
    ip_s = ip.strip()
    upper = ip_s.upper()
    if not ip_s or upper in {"NA", "NONE", "NULL"} or ip_s in {"0.0.0.0", "::"}:
        return "ip_unspec"
    if upper == "LOCAL" or ip_s.lower() == "local":
        return "ip_local"
    if ip_s.startswith("127.") or ip_s == "::1":
        return "ip_loopback"
    if ip_s.startswith("169.254."):
        return "ip_linklocal"
    if ":" in ip_s:
        # Generic IPv6 prefix grouping
        return "ip_v6_" + ip_s.split(":")[0]
    parts = ip_s.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        a, b = int(parts[0]), int(parts[1])
        is_priv = (a == 10) or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31)
        scope = "priv" if is_priv else "pub"
        return f"ip_{scope}_{a}_{b}"
    return f"ip_other_{ip_s[:16]}"


def _normalize_port(port_str: str) -> str:
    p_s = port_str.strip()
    if not p_s or not p_s.isdigit():
        return "port_unk"
    p = int(p_s)
    if p == 0:
        return "port_0"
    if p >= _EPHEMERAL_PORT_MIN:
        return "port_EPHEM"
    return f"port_{p}"


def _split_host_port(endpoint: str) -> tuple[str, str]:
    ep = endpoint.strip()
    if ep.startswith("[") and "]:" in ep:
        host, port = ep[1:].split("]:", 1)
        return host, port
    if ":" in ep:
        host, port = ep.rsplit(":", 1)
        return host, port
    return ep, ""


def _normalize_netflow(body: str) -> str:
    if not body:
        return "<empty>"
    if "->" in body:
        left, right = body.split("->", 1)
        sip, sport = _split_host_port(left)
        dip, dport = _split_host_port(right)
        s_cls = _classify_ip_and_prefix(sip)
        d_cls = _classify_ip_and_prefix(dip)
        if (sip.strip() == dip.strip() or (s_cls == "ip_loopback" and d_cls == "ip_loopback")) and s_cls != "ip_unspec":
            return (
                f"ip_self_loopback:{_normalize_port(sport)}"
                f"->ip_self_loopback:{_normalize_port(dport)}"
            )
        return f"{s_cls}:{_normalize_port(sport)}->{d_cls}:{_normalize_port(dport)}"
    ip, port = _split_host_port(body)
    return f"{_classify_ip_and_prefix(ip)}:{_normalize_port(port)}"


def normalize_entity_text(node_type: int | str, raw_msg: Any) -> str:
    """Generically normalize raw node description into a low-noise static string."""
    t_id = _coerce_node_type(node_type)
    t_name = NODE_TYPE_ID_TO_NAME[t_id]
    if not isinstance(raw_msg, str):
        return f"{t_name}:<non_str>"
    body = _strip_type_prefix(raw_msg, t_name)
    if t_id == 0:
        norm = _normalize_subject(body)
    elif t_id == 1:
        norm = _normalize_file(body)
    else:
        norm = _normalize_netflow(body)
    return f"{t_name}:{norm}"


def tokenize_normalized_entity(node_type: int | str, normalized_text: str) -> list[str]:
    """Tokenize a normalized entity string into Word2Vec tokens."""
    t_id = _coerce_node_type(node_type)
    t_name = NODE_TYPE_ID_TO_NAME[t_id]
    text = str(normalized_text or "").strip()
    prefix = f"{t_name}:"
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    tokens = [f"type:{t_name}"]
    if not text or text == "<empty>":
        tokens.append("<EMPTY>")
        return tokens
    if t_id == 2 and "->" in text:
        left, right = text.split("->", 1)
        for role, part in (("src", left), ("dst", right)):
            for sub in _TOKEN_SPLIT_RE.split(part):
                if sub:
                    tokens.append(f"{role}_{sub}")
                    tokens.append(sub)
        return tokens

    parts = [tok for tok in _TOKEN_SPLIT_RE.split(text) if tok]
    if not parts:
        tokens.append("<EMPTY>")
        return tokens
    tokens.extend(parts)
    if t_id == 0:
        first_tok = text.split()[0]
        exe_base = first_tok.rsplit("/", 1)[-1]
        if exe_base:
            tokens.append(f"exe_{exe_base}")
    elif t_id == 1 and parts:
        tokens.append(f"base_{parts[-1]}")
    return tokens


def _stable_hash(value: str) -> int:
    digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _infer_node_types_from_sources(
    num_nodes: int,
    nodeid2msg: Mapping[int, Any],
    compact: Mapping[str, torch.Tensor],
) -> np.ndarray:
    node_types = np.full(num_nodes, -1, dtype=np.int8)
    # 1. Populate from edge endpoints first (fast vectorized scatter)
    for id_key, type_key in (("src", "src_type"), ("dst", "dst_type")):
        nids = compact[id_key].numpy().astype(np.int64, copy=False)
        nts = compact[type_key].numpy().astype(np.int8, copy=False)
        node_types[nids] = nts
    # 2. Fill / verify from nodeid2msg prefix for any isolated nodes
    missing = np.flatnonzero(node_types < 0)
    for nid in missing.tolist():
        msg = str(nodeid2msg.get(nid, ""))
        if msg.startswith("file:"):
            node_types[nid] = 1
        elif msg.startswith("netflow:"):
            node_types[nid] = 2
        else:
            node_types[nid] = 0
    return node_types


def _raw_entity_text(node_type: int | str, raw_msg: Any) -> str:
    """Return unnormalized raw entity body (only stripping leading type prefix)."""
    t_id = _coerce_node_type(node_type)
    t_name = NODE_TYPE_ID_TO_NAME[t_id]
    if not isinstance(raw_msg, str):
        return f"{t_name}:<non_str>"
    body = _strip_type_prefix(raw_msg, t_name)
    return f"{t_name}:{body if body else '<empty>'}"


def _tokenize_raw_entity(node_type: int | str, raw_text: str) -> list[str]:
    """Tokenize unnormalized entity string using simple separator splitting."""
    t_id = _coerce_node_type(node_type)
    t_name = NODE_TYPE_ID_TO_NAME[t_id]
    text = str(raw_text or "").strip()
    prefix = f"{t_name}:"
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    tokens = [f"type:{t_name}"]
    if not text or text == "<empty>":
        tokens.append("<EMPTY>")
        return tokens
    parts = [tok for tok in _TOKEN_SPLIT_RE.split(text) if tok]
    if not parts:
        tokens.append("<EMPTY>")
        return tokens
    tokens.extend(parts)
    return tokens


def _embed_unique_entities(
    model: Word2Vec,
    unique_texts: Sequence[tuple[int, str]],
    emb_dim: int,
    *,
    use_normalization: bool = True,
) -> np.ndarray:
    wv = model.wv
    tok_fn = tokenize_normalized_entity if use_normalization else _tokenize_raw_entity
    out = np.zeros((len(unique_texts), emb_dim), dtype=np.float32)
    for idx, (t_id, txt_str) in enumerate(unique_texts):
        toks = tok_fn(t_id, txt_str)
        vecs = [wv[tok] for tok in toks if tok in wv]
        if not vecs:
            type_tok = f"type:{NODE_TYPE_ID_TO_NAME[int(t_id)]}"
            if type_tok in wv:
                vecs = [wv[type_tok]]
        if vecs:
            vec = np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
            out[idx] = vec
    return out


def _save_split_npz(
    path: Path,
    compact: Mapping[str, torch.Tensor],
    mask: np.ndarray,
    event_indices: np.ndarray,
) -> int:
    count = int(mask.sum())
    idx = np.flatnonzero(mask)
    np.savez(
        path,
        src=compact["src"].numpy()[idx].astype(np.int64, copy=False),
        dst=compact["dst"].numpy()[idx].astype(np.int64, copy=False),
        t=compact["t"].numpy()[idx].astype(np.int64, copy=False),
        src_type=compact["src_type"].numpy()[idx].astype(np.int8, copy=False),
        dst_type=compact["dst_type"].numpy()[idx].astype(np.int8, copy=False),
        edge_type_index=compact["edge_type_index"].numpy()[idx].astype(np.int8, copy=False),
        event_index=event_indices[idx].astype(np.int64, copy=False),
    )
    return count


SUPPORTED_W2V_CORPUS_SCOPES = ("train_only", "full_attributes")


def build_or_load_phase2_cache(
    dataset: str,
    cache_root: str | Path,
    *,
    emb_dim: int = 64,
    seed: int = 0,
    w2v_epochs: int = 20,
    w2v_window: int = 5,
    w2v_workers: int = 1,
    w2v_corpus_scope: str = "train_only",
    use_normalization: bool = True,
    source_root: str | Path | None = None,
    compact_override: Mapping[str, np.ndarray] | None = None,
    nodeid2msg_override: Mapping[int, str] | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load cached normalized (or raw ablation) features & train/val/test split arrays.

    When `w2v_corpus_scope="train_only"` (default), fits Word2Vec strictly on unique
    nodes in `split == 0` (TRAIN). When `w2v_corpus_scope="full_attributes"`
    (ORTHRUS Sec. 4.2 vocabulary alignment), fits static Word2Vec across all entity
    attribute texts while keeping split arrays, GNN training, clustering, and VAL
    thresholds strictly free of TEST edges/labels.
    When `use_normalization=False`, disables generic static entity normalization
    for the `w/o Norm & Cold-Drop` and `Vanilla` ablations while retaining strict split isolation.
    """
    if w2v_corpus_scope not in SUPPORTED_W2V_CORPUS_SCOPES:
        raise ValueError(
            f"Unsupported w2v_corpus_scope={w2v_corpus_scope!r}; expected {SUPPORTED_W2V_CORPUS_SCOPES}"
        )
    use_norm = bool(use_normalization)
    text_fn = normalize_entity_text if use_norm else _raw_entity_text
    tok_fn = tokenize_normalized_entity if use_norm else _tokenize_raw_entity
    cache_dir = Path(cache_root) / dataset
    manifest_path = cache_dir / "cache_manifest.json"
    required_files = (
        "compact_train.npz",
        "compact_val.npz",
        "compact_test.npz",
        "node_w2v.npy",
        "node_features.npy",
        "node_types.npy",
        "word2vec.model",
        "cache_manifest.json",
    )
    if (
        not force_rebuild
        and manifest_path.exists()
        and all((cache_dir / f).exists() for f in required_files)
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached_scope = manifest.get("w2v_corpus_scope", manifest.get("corpus_scope", "train_only"))
        if (
            manifest.get("dataset") == dataset
            and cached_scope == w2v_corpus_scope
            and bool(manifest.get("use_normalization", True)) == use_norm
            and manifest.get("emb_dim") == int(emb_dim)
            and manifest.get("train_limit") == train_limit
            and manifest.get("val_limit") == val_limit
            and manifest.get("test_limit") == test_limit
        ):
            manifest["cache_dir"] = str(cache_dir)
            return manifest

    started = perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if compact_override is not None and nodeid2msg_override is not None:
        compact = {k: torch.as_tensor(v) for k, v in compact_override.items()}
        nodeid2msg = nodeid2msg_override
    else:
        src_root = Path(source_root) if source_root is not None else DEFAULT_SOURCE_ROOTS[dataset]
        ci_dir = next(src_root.rglob("_compact_index_v2"))
        compact_mf = json.loads(next(ci_dir.glob("manifest__*.json")).read_text(encoding="utf-8"))
        compact = torch.load(ci_dir / compact_mf["compact_file"], map_location="cpu", weights_only=False)
        n2m_path = next(src_root.rglob("nodeid2msg.pkl"))
        with n2m_path.open("rb") as fh:
            nodeid2msg = pickle.load(fh)

    num_nodes = max(
        int(max(nodeid2msg.keys(), default=-1)) + 1,
        int(compact["src"].max().item()) + 1 if compact["src"].numel() else 0,
        int(compact["dst"].max().item()) + 1 if compact["dst"].numel() else 0,
    )
    node_types = _infer_node_types_from_sources(num_nodes, nodeid2msg, compact)
    split_arr = compact["split"].numpy()
    total_events = int(split_arr.size)
    event_indices = np.arange(total_events, dtype=np.int64)

    train_mask = split_arr == 0
    val_mask = split_arr == 1
    test_mask = split_arr == 2

    if train_limit is not None:
        idx = np.flatnonzero(train_mask)[: int(train_limit)]
        train_mask = np.zeros_like(train_mask)
        train_mask[idx] = True
    if val_limit is not None:
        idx = np.flatnonzero(val_mask)[: int(val_limit)]
        val_mask = np.zeros_like(val_mask)
        val_mask[idx] = True
    if test_limit is not None:
        idx = np.flatnonzero(test_mask)[: int(test_limit)]
        test_mask = np.zeros_like(test_mask)
        test_mask[idx] = True

    train_cnt = _save_split_npz(cache_dir / "compact_train.npz", compact, train_mask, event_indices)
    val_cnt = _save_split_npz(cache_dir / "compact_val.npz", compact, val_mask, event_indices)
    test_cnt = _save_split_npz(cache_dir / "compact_test.npz", compact, test_mask, event_indices)

    # Identify TRAIN nodes and Word2Vec corpus node set according to `w2v_corpus_scope`
    train_idx = np.flatnonzero(train_mask)
    train_src = compact["src"].numpy()[train_idx]
    train_dst = compact["dst"].numpy()[train_idx]
    train_unique_nodes = np.unique(np.concatenate([train_src, train_dst]))

    train_norm_to_freq: dict[tuple[int, str], int] = {}
    for nid in train_unique_nodes.tolist():
        nt = int(node_types[nid])
        norm = text_fn(nt, nodeid2msg.get(nid, ""))
        key = (nt, norm)
        train_norm_to_freq[key] = train_norm_to_freq.get(key, 0) + 1

    if w2v_corpus_scope == "train_only":
        corpus_unique_nodes = train_unique_nodes
        corpus_norm_to_freq = train_norm_to_freq
    else:
        if train_limit is None and val_limit is None and test_limit is None:
            msg_ids = (
                np.fromiter((int(k) for k in nodeid2msg.keys() if 0 <= int(k) < num_nodes), dtype=np.int64)
                if nodeid2msg
                else np.empty(0, dtype=np.int64)
            )
            corpus_unique_nodes = np.unique(
                np.concatenate([compact["src"].numpy(), compact["dst"].numpy(), msg_ids])
            )
        else:
            all_idx = np.flatnonzero(train_mask | val_mask | test_mask)
            corpus_unique_nodes = np.unique(
                np.concatenate([compact["src"].numpy()[all_idx], compact["dst"].numpy()[all_idx]])
            )
        corpus_norm_to_freq = {}
        for nid in corpus_unique_nodes.tolist():
            nt = int(node_types[nid])
            norm = text_fn(nt, nodeid2msg.get(nid, ""))
            key = (nt, norm)
            corpus_norm_to_freq[key] = corpus_norm_to_freq.get(key, 0) + 1

    # Cap repetition per identical normalized string slightly (sqrt frequency) OR build weighted corpus
    # Deterministic sorted order across identical platforms/runs
    corpus_sentences: list[list[str]] = []
    for (nt, norm_str), freq in sorted(corpus_norm_to_freq.items()):
        toks = tok_fn(nt, norm_str)
        # Log-scaled multiplicity keeps both diversity (unique templates) and prior prevalence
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
    w2v_path = cache_dir / "word2vec.model"
    w2v_model.save(str(w2v_path))

    # Map all static node descriptors N -> unique normalized tuples -> fast batched embedding lookup
    unique_norm_to_id: dict[tuple[int, str], int] = {}
    unique_norm_list: list[tuple[int, str]] = []
    node_to_norm_id = np.empty(num_nodes, dtype=np.int32)
    for nid in range(num_nodes):
        nt = int(node_types[nid])
        norm = text_fn(nt, nodeid2msg.get(nid, ""))
        key = (nt, norm)
        uid = unique_norm_to_id.get(key)
        if uid is None:
            uid = len(unique_norm_list)
            unique_norm_to_id[key] = uid
            unique_norm_list.append(key)
        node_to_norm_id[nid] = uid

    unique_embs = _embed_unique_entities(w2v_model, unique_norm_list, int(emb_dim), use_normalization=use_norm)
    node_w2v = unique_embs[node_to_norm_id]

    # Concatenate [one_hot(node_type, 3), node_w2v(emb_dim)] -> [N, 3 + emb_dim] (67 for emb_dim=64)
    node_features = np.zeros((num_nodes, 3 + int(emb_dim)), dtype=np.float32)
    node_features[np.arange(num_nodes), node_types] = 1.0
    node_features[:, 3:] = node_w2v

    np.save(cache_dir / "node_w2v.npy", node_w2v)
    np.save(cache_dir / "node_features.npy", node_features)
    np.save(cache_dir / "node_types.npy", node_types)

    manifest = {
        "version": "mstc_phase2_1_semantic_cache_v1",
        "dataset": dataset,
        "corpus_scope": w2v_corpus_scope,
        "w2v_corpus_scope": w2v_corpus_scope,
        "use_normalization": use_norm,
        "num_nodes": int(num_nodes),
        "emb_dim": int(emb_dim),
        "feature_dim": int(3 + emb_dim),
        "seed": int(seed),
        "train_limit": train_limit,
        "val_limit": val_limit,
        "test_limit": test_limit,
        "train_events": int(train_cnt),
        "val_events": int(val_cnt),
        "test_events": int(test_cnt),
        "train_unique_nodes": int(train_unique_nodes.size),
        "train_unique_normalized_entities": int(len(train_norm_to_freq)),
        "w2v_corpus_unique_nodes": int(corpus_unique_nodes.size),
        "w2v_corpus_unique_normalized_entities": int(len(corpus_norm_to_freq)),
        "all_unique_normalized_entities": int(len(unique_norm_list)),
        "build_seconds": round(perf_counter() - started, 3),
        "sha256": {
            "compact_train.npz": _sha256_file(cache_dir / "compact_train.npz"),
            "compact_val.npz": _sha256_file(cache_dir / "compact_val.npz"),
            "compact_test.npz": _sha256_file(cache_dir / "compact_test.npz"),
            "node_w2v.npy": _sha256_file(cache_dir / "node_w2v.npy"),
            "node_features.npy": _sha256_file(cache_dir / "node_features.npy"),
            "node_types.npy": _sha256_file(cache_dir / "node_types.npy"),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["cache_dir"] = str(cache_dir)
    return manifest
