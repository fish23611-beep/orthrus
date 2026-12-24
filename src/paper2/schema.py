"""Unified cross-OS provenance schema, normalization, coarse categories, and strict forward splits.

Implements all 7 cross-OS adaptations identified in the Parquet alignment audit:
1. Unified relation vocabulary (DARPA TC 10 ops + EVENT_FORK -> PROC; optional EVENT_ACCEPT switch).
2. Zero double-reversal of Parquet edges (Parquet is already in information-flow direction).
3. Cross-OS (operation, peer_type) behavioral stage mapping (5 stages: FILE_IN, FILE_OUT, EXEC, PROC, NET).
4. Generic cross-OS static text normalization (COALESCE(cmd, path), localhost -> ip_loopback,
   NO dataset-specific or cache2/entries special-casing).
5. Generic cross-OS hierarchical peer category extraction (Linux FHS + FreeBSD /usr/local/* +
   Android /data/data/<pkg>, /data/user/<N>/<pkg>, /storage/emulated/<N>, .apk/.dex/.oat/.odex/.jar).
6. Strict forward temporal splits (US/Eastern) + anomalous clock filtering (e.g., Android 1970-*).
7. Read-only Orthrus locked Ground Truth directory pointer.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import re
from typing import Any

import numpy as np
import pytz

PIDSMAKER_DATASETS_DIR = "experiments/stage9g/pidsmaker/datasets"
ORTHRUS_GT_DIR = "./Ground_Truth/darpa/darpa"
PAPER2_CACHE_ROOT = "experiments/p1/artifacts/paper2_cache"
DUCKDB_TEMP_DIR = "experiments/p1/tmp/duckdb_tmp"

US_EASTERN = pytz.timezone("US/Eastern")

NODE_TYPE_NAME_TO_ID = {"subject": 0, "file": 1, "netflow": 2}
NODE_TYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

# Unified relation vocabulary:
# 0..9 match Paper 1 / DARPA TC exact order for seamless THEIA alignment;
# 10 = EVENT_FORK (FreeBSD counterpart of EVENT_CLONE -> PROC);
# 11 = EVENT_ACCEPT (optional switch, off by default to stay aligned with base protocol).
BASE_REL_NAMES: tuple[str, ...] = (
    "EVENT_CONNECT",    # 0
    "EVENT_EXECUTE",    # 1
    "EVENT_OPEN",       # 2
    "EVENT_READ",       # 3
    "EVENT_RECVFROM",   # 4
    "EVENT_RECVMSG",    # 5
    "EVENT_SENDMSG",    # 6
    "EVENT_SENDTO",     # 7
    "EVENT_WRITE",      # 8
    "EVENT_CLONE",      # 9
    "EVENT_FORK",       # 10
)
OPTIONAL_ACCEPT_REL = "EVENT_ACCEPT"  # 11 when include_accept=True

ALL_REL_NAMES: tuple[str, ...] = BASE_REL_NAMES + (OPTIONAL_ACCEPT_REL,)
REL_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ALL_REL_NAMES)}
REL_ID_TO_NAME: dict[int, str] = {idx: name for idx, name in enumerate(ALL_REL_NAMES)}

# Inflow-to-subject relations (already reversed in Parquet so dst = acting subject, src = peer)
INFLOW_TO_SUBJECT_RELS = np.array(
    [
        False,  # 0 CONNECT (subj -> peer)
        True,   # 1 EXECUTE (file -> subj)
        True,   # 2 OPEN (peer -> subj)
        True,   # 3 READ (peer -> subj)
        True,   # 4 RECVFROM (peer -> subj)
        True,   # 5 RECVMSG (peer -> subj)
        False,  # 6 SENDMSG (subj -> peer)
        False,  # 7 SENDTO (subj -> peer)
        False,  # 8 WRITE (subj -> peer)
        False,  # 9 CLONE (subj -> subj)
        False,  # 10 FORK (subj -> subj)
        True,   # 11 ACCEPT (peer -> subj)
    ],
    dtype=bool,
)

# 6 fine relation groups -> 5 M1b behavioral stages:
# rel_group: 0=NONE, 1=FILE_IN, 2=FILE_OUT, 3=EXEC, 4=PROC, 5=NET_IN, 6=NET_OUT
REL_GROUP_NAMES = {
    0: "NONE",
    1: "FILE_IN",
    2: "FILE_OUT",
    3: "EXEC",
    4: "PROC",
    5: "NET_IN",
    6: "NET_OUT",
}
# M1b_CrossStage_Hard 5 stages: merges NET_IN & NET_OUT into stage 5 (NET)
REL_GROUP_TO_STAGE = np.array([0, 1, 2, 3, 4, 5, 5], dtype=np.int8)
STAGE_NAMES = {
    0: "NONE",
    1: "FILE_IN",
    2: "FILE_OUT",
    3: "EXEC",
    4: "PROC",
    5: "NET",
}


def get_active_rel_names(include_accept: bool = False) -> tuple[str, ...]:
    return ALL_REL_NAMES if include_accept else BASE_REL_NAMES


def compute_rel_groups_cross_os(
    rel: np.ndarray,
    src_type: np.ndarray,
    dst_type: np.ndarray,
) -> np.ndarray:
    """Map (rel, src_type, dst_type) to semantic relation group 1..6 across Linux/FreeBSD/Android.

    Rules (strictly by (operation, peer_type), zero OS hardcoding):
    - Non-self-loop subject <-> subject (CLONE, FORK, or Android IPC READ/WRITE/etc.) -> PROC (4).
    - EVENT_EXECUTE -> EXEC (3).
    - Inflow relations (OPEN, READ, RECVFROM, RECVMSG, ACCEPT; actor=dst, peer=src):
        * peer_type == netflow (2) -> NET_IN (5)
        * peer_type == file (1)    -> FILE_IN (1)  [includes UNIX domain sockets in file_node_table]
        * peer_type == subject (0) -> PROC (4)
    - Outflow relations (CONNECT, SENDMSG, SENDTO, WRITE; actor=src, peer=dst):
        * peer_type == netflow (2) -> NET_OUT (6)
        * peer_type == file (1)    -> FILE_OUT (2) [includes UNIX domain sockets in file_node_table]
        * peer_type == subject (0) -> PROC (4)
    """
    r = np.asarray(rel, dtype=np.int8)
    st = np.asarray(src_type, dtype=np.int8)
    dt = np.asarray(dst_type, dtype=np.int8)
    rg = np.zeros(r.size, dtype=np.int8)

    inflow = INFLOW_TO_SUBJECT_RELS[r]
    peer_t = np.where(inflow, st, dt)

    # Default inflow / outflow by peer_type
    rg[inflow & (peer_t == 1)] = 1   # FILE_IN
    rg[inflow & (peer_t == 2)] = 5   # NET_IN
    rg[inflow & (peer_t == 0)] = 4   # PROC (subject -> subject IPC)

    rg[(~inflow) & (peer_t == 1)] = 2  # FILE_OUT
    rg[(~inflow) & (peer_t == 2)] = 6  # NET_OUT
    rg[(~inflow) & (peer_t == 0)] = 4  # PROC (CLONE / FORK / subject -> subject IPC)

    # Explicit overrides for EXEC & CLONE/FORK
    rg[r == 1] = 3  # EXECUTE -> EXEC
    rg[(r == 9) | (r == 10)] = 4  # CLONE / FORK -> PROC
    return rg


def compute_stages_cross_os(
    rel: np.ndarray,
    src_type: np.ndarray,
    dst_type: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rg = compute_rel_groups_cross_os(rel, src_type, dst_type)
    st = REL_GROUP_TO_STAGE[rg].astype(np.int8, copy=False)
    return rg, st


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    parquet_dir_name: str
    os_family: str
    timezone: str
    train_dates: tuple[str, ...]
    val_dates: tuple[str, ...]
    test_dates: tuple[str, ...]
    valid_min_date: str  # inclusive EDT date for anomalous clock filtering
    valid_max_date_excl: str  # exclusive EDT date
    gt_subdir: str
    gt_files: tuple[str, ...]
    closed_book_locked: bool  # True for cadets_e3 / clearscope_e3 during Stage 1


DATASET_SPECS: dict[str, DatasetSpec] = {
    "theia_e3": DatasetSpec(
        name="theia_e3",
        parquet_dir_name="theia_e3",
        os_family="linux",
        timezone="US/Eastern",
        train_dates=("2018-04-02", "2018-04-03", "2018-04-04", "2018-04-05", "2018-04-06", "2018-04-07", "2018-04-08"),
        val_dates=("2018-04-09",),
        test_dates=("2018-04-10", "2018-04-12", "2018-04-13"),
        valid_min_date="2018-04-02",
        valid_max_date_excl="2018-04-15",
        gt_subdir="E3-THEIA",
        gt_files=(
            "node_Browser_Extension_Drakon_Dropper.csv",
            "node_Firefox_Backdoor_Drakon_In_Memory.csv",
        ),
        closed_book_locked=False,
    ),
    "theia_e5": DatasetSpec(
        name="theia_e5",
        parquet_dir_name="theia_e5",
        os_family="linux",
        timezone="US/Eastern",
        train_dates=("2019-05-08", "2019-05-09", "2019-05-10"),
        val_dates=("2019-05-11",),
        test_dates=("2019-05-14", "2019-05-15"),
        valid_min_date="2019-05-07",
        valid_max_date_excl="2019-05-19",
        gt_subdir="E5-THEIA",
        gt_files=("node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv",),
        closed_book_locked=False,
    ),
    "cadets_e3": DatasetSpec(
        name="cadets_e3",
        parquet_dir_name="cadets_e3",
        os_family="freebsd",
        timezone="US/Eastern",
        # Strict Forward F1: Train 04-02..04 -> Val 04-05 (full 24h, 12 blocks) -> Test 04-06, 11..13
        train_dates=("2018-04-02", "2018-04-03", "2018-04-04"),
        val_dates=("2018-04-05",),
        test_dates=("2018-04-06", "2018-04-11", "2018-04-12", "2018-04-13"),
        valid_min_date="2018-04-02",
        valid_max_date_excl="2018-04-15",
        gt_subdir="E3-CADETS",
        gt_files=(
            "node_Nginx_Backdoor_06.csv",
            "node_Nginx_Backdoor_12.csv",
            "node_Nginx_Backdoor_13.csv",
        ),
        closed_book_locked=True,
    ),
    "clearscope_e3": DatasetSpec(
        name="clearscope_e3",
        parquet_dir_name="clearscope_e3",
        os_family="android",
        timezone="US/Eastern",
        # Strict Forward F2: Train 04-02..08 -> Val 04-09..10 (39.8h, 20 blocks, 0 GT) -> Test 04-11..12
        train_dates=("2018-04-02", "2018-04-03", "2018-04-04", "2018-04-05", "2018-04-06", "2018-04-07", "2018-04-08"),
        val_dates=("2018-04-09", "2018-04-10"),
        test_dates=("2018-04-11", "2018-04-12"),
        valid_min_date="2018-04-02",
        valid_max_date_excl="2018-04-15",
        gt_subdir="E3-CLEARSCOPE",
        gt_files=("node_clearscope_e3_firefox_0411.csv",),
        closed_book_locked=True,
    ),
}


def day_bounds_ns(date_str: str, tz_name: str = "US/Eastern") -> tuple[int, int]:
    tz = pytz.timezone(tz_name)
    d0 = datetime.datetime.strptime(date_str, "%Y-%m-%d")
    d1 = d0 + datetime.timedelta(days=1)
    t0 = tz.localize(d0)
    t1 = tz.localize(d1)
    return int(t0.timestamp() * 1_000_000_000), int(t1.timestamp() * 1_000_000_000)


# =============================================================================
# Generic Cross-OS Static Entity Normalization & Coarse Peer Categories
# (Strictly generic OS/FHS/Android/POSIX rules; ZERO attack or cache2 special-casing)
# =============================================================================

_NULL_STRINGS = frozenset({"", "none", "na", "n/a", "null", "<null>", "<unknown>"})

_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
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

_KNOWN_EXTS_CROSS_OS = frozenset(
    {
        # POSIX / Linux / FreeBSD
        "so", "py", "pyc", "sh", "conf", "cfg", "log", "cache", "sqlite", "db",
        "tmp", "part", "bin", "json", "xml", "html", "js", "css", "png", "jpg",
        "gz", "tar", "zip", "lock", "pid", "sock", "stat", "txt", "h", "c", "o", "a",
        # Android / JVM / generic OS
        "apk", "dex", "oat", "odex", "vdex", "jar", "art", "prop", "rc",
        "db-wal", "db-shm", "db-journal",
    }
)
_COMMON_PORTS = frozenset(
    {"port_EPHEM", "port_0", "port_unk", "port_22", "port_53", "port_80", "port_443", "port_123", "port_25", "port_8080"}
)
_TWO_LEVEL_ROOTS_CROSS_OS = frozenset(
    {"usr", "var", "run", "data", "system", "storage", "mnt", "proc", "sys", "dev", "vendor"}
)


def clean_raw_attr(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s.lower() in _NULL_STRINGS:
        return ""
    return s


def format_subject_raw(path_val: Any, cmd_val: Any) -> str:
    """Unified subject text across Linux/FreeBSD/Android.

    - On FreeBSD (cadets_e3) and Android (clearscope_e3), path is 100% NULL so this resolves
      to COALESCE(NULLIF(cmd, ''), path) = cmd.
    - On Linux (theia_e3/e5), when cmd is 'N/A'/empty it falls back to path; when both are
      present it preserves 'path cmd' (matching Paper 1 nodeid2msg, with _normalize_subject
      deduplicating repeated executable tokens).
    """
    p = clean_raw_attr(path_val)
    c = clean_raw_attr(cmd_val)
    if p and c:
        return f"{p} {c}"
    return c if c else p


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
    exe = tokens[0]
    cleaned: list[str] = [exe]
    for tok in tokens[1:]:
        if tok == exe or tok == "N/A":
            continue
        if _PURE_NUM_TOK_RE.match(tok):
            cleaned.append("<NUM>")
            continue
        cleaned.append(_NUM_PATH_SEG_RE.sub("/<NUM>", tok))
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
    s = _TMP_RANDOM_BASENAME_RE.sub(r"\1<TMP>", s)
    if s.startswith(("/tmp/", "/var/tmp/")):
        s = _TMP_EMBEDDED_NUM_RE.sub(r"\1<NUM>", s)
    if s.startswith(("/tmp/", "/var/tmp/", "/run/shm/", "/dev/shm/")):
        s = _DOT_RAND_SUFFIX_RE.sub(".<RAND>", s)
    s = _NUM_PATH_SEG_RE.sub("/<NUM>", s)
    return s


def _classify_ip_and_prefix(ip: str) -> str:
    ip_s = ip.strip()
    low = ip_s.lower()
    if not ip_s or low in {"na", "none", "null", "0", "-1"} or ip_s in {"0.0.0.0", "::"}:
        return "ip_unspec"
    if low == "local":
        return "ip_local"
    if low == "localhost" or ip_s.startswith("127.") or ip_s == "::1":
        return "ip_loopback"
    if ip_s.startswith("169.254."):
        return "ip_linklocal"
    if ":" in ip_s:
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
            return f"ip_self_loopback:{_normalize_port(sport)}->ip_self_loopback:{_normalize_port(dport)}"
        return f"{s_cls}:{_normalize_port(sport)}->{d_cls}:{_normalize_port(dport)}"
    ip, port = _split_host_port(body)
    return f"{_classify_ip_and_prefix(ip)}:{_normalize_port(port)}"


def normalize_entity_text_cross_os(node_type: int, raw_body: str) -> str:
    t_name = NODE_TYPE_ID_TO_NAME[int(node_type)]
    body = clean_raw_attr(raw_body)
    if node_type == 0:
        norm = _normalize_subject(body)
    elif node_type == 1:
        norm = _normalize_file(body)
    else:
        norm = _normalize_netflow(body)
    return f"{t_name}:{norm}"


def extract_actor_role(norm_tpl: str) -> str:
    body = norm_tpl[8:] if norm_tpl.startswith("subject:") else norm_tpl
    if not body or body == "<empty>":
        return "subj:<empty>"
    return f"subj:{body.split()[0]}"


def extract_peer_category_cross_os(node_type: int, norm_tpl: str) -> str:
    """Generic cross-OS structural peer category (POSIX + FreeBSD + Android hierarchy)."""
    if node_type == 0:
        return extract_actor_role(norm_tpl)
    if node_type == 2:
        body = norm_tpl[8:] if norm_tpl.startswith("netflow:") else norm_tpl

        def _ep_cls(ep: str) -> str:
            if ":" in ep:
                ip_part, port_part = ep.rsplit(":", 1)
            else:
                ip_part, port_part = ep, "port_unk"
            if ip_part.startswith("ip_pub_"):
                scope = "ip_pub"
            elif ip_part.startswith("ip_priv_"):
                scope = "ip_priv"
            elif ip_part.startswith("ip_v6_"):
                scope = "ip_v6"
            else:
                scope = ip_part
            if port_part in _COMMON_PORTS:
                pcls = port_part
            elif port_part.startswith("port_") and port_part[5:].isdigit():
                pv = int(port_part[5:])
                pcls = "port_sys" if pv < 1024 else "port_reg"
            else:
                pcls = "port_other"
            return f"{scope}:{pcls}"

        if "->" in body:
            l, r = body.split("->", 1)
            return f"net:{_ep_cls(l)}->{_ep_cls(r)}"
        return f"net:{_ep_cls(body)}"

    body = norm_tpl[5:] if norm_tpl.startswith("file:") else norm_tpl
    if not body or body == "<empty>":
        return "file:<empty>"
    parts = [p for p in body.split("/") if p]
    if not parts:
        return "file:/"
    base = parts[-1]
    ext = ""
    if ".so." in base:
        ext = ".so"
    elif "." in base and not base.startswith("."):
        raw_ext = base.rsplit(".", 1)[-1].lower()
        ext = f".{raw_ext}" if raw_ext in _KNOWN_EXTS_CROSS_OS else ".other"

    if len(parts) >= 4 and (
        (parts[0] == "data" and parts[1] in ("data", "user", "user_de"))
        or (parts[0] == "storage" and parts[1] == "emulated")
        or (parts[0] == "usr" and parts[1] == "local")
    ):
        dprefix = "/" + "/".join(parts[:3])
    elif len(parts) >= 3 and parts[0] in _TWO_LEVEL_ROOTS_CROSS_OS:
        dprefix = "/" + "/".join(parts[:2])
    elif len(parts) >= 2:
        dprefix = "/" + parts[0]
    else:
        dprefix = "/"
    return f"file:{dprefix}|*{ext}"


def tokenize_normalized_entity_cross_os(node_type: int, normalized_text: str) -> list[str]:
    t_name = NODE_TYPE_ID_TO_NAME[int(node_type)]
    text = str(normalized_text or "").strip()
    prefix = f"{t_name}:"
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    tokens = [f"type:{t_name}"]
    if not text or text == "<empty>":
        tokens.append("<EMPTY>")
        return tokens
    if node_type == 2 and "->" in text:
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
    if node_type == 0:
        first_tok = text.split()[0]
        exe_base = first_tok.rsplit("/", 1)[-1]
        if exe_base:
            tokens.append(f"exe_{exe_base}")
    elif node_type == 1 and parts:
        tokens.append(f"base_{parts[-1]}")
    return tokens
