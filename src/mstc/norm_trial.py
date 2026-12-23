"""Isolated normalization trial (Section 2.5): NEVER modifies production R10 cache or `semantic_normalization.py`.

Tests three strictly generic cross-OS fixes:
1. Collapse duplicate internal slashes `//` -> `/` in file & subject paths BEFORE temp-path regexes.
2. Parse valid IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`, case-insensitive, strict 0..255 octets)
   through the IPv4 `/16` scope classifier instead of collapsing all of them to `"ip_v6_"`.
3. Parse `<UNNAMED fd:N>` (and `<UNNAMED ...>`) placeholders explicitly into `ip_unnamed_fd` instead
   of misrouting them into the IPv6 `":"` branch.
"""
from __future__ import annotations

import ipaddress
import re
from typing import Any

from mstc.semantic_normalization import (
    NODE_TYPE_ID_TO_NAME,
    _coerce_node_type,
    _normalize_file as _orig_normalize_file,
    _normalize_netflow as _orig_normalize_netflow,
    _normalize_port,
    _normalize_subject as _orig_normalize_subject,
    _split_host_port,
    _strip_type_prefix,
    _classify_ip_and_prefix as _orig_classify_ip,
    normalize_entity_text as orig_normalize_entity_text,
    tokenize_normalized_entity,
)

_MULTI_SLASH_RE = re.compile(r"/{2,}")
_IPV4_MAPPED_V6_RE = re.compile(r"^::ffff:(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$", re.IGNORECASE)
_UNNAMED_FD_RE = re.compile(r"^<UNNAMED\s+fd:[^>]*>$", re.IGNORECASE)
_UNNAMED_FD_ENDPOINT_RE = re.compile(r"^(<UNNAMED\s+fd:[^>]*>)(?::(.*))?$", re.IGNORECASE)


def _trial_normalize_file(body: str) -> str:
    if not body:
        return "<empty>"
    collapsed = _MULTI_SLASH_RE.sub("/", body.strip())
    return _orig_normalize_file(collapsed)


def _trial_normalize_subject(body: str) -> str:
    if not body:
        return "<empty>"
    # Collapse repeated internal slashes in paths while preserving protocol schemes like http://
    parts = body.split()
    fixed = []
    for tok in parts:
        if "://" in tok:
            fixed.append(tok)
        else:
            fixed.append(_MULTI_SLASH_RE.sub("/", tok))
    return _orig_normalize_subject(" ".join(fixed))


def _trial_split_host_port(endpoint: str) -> tuple[str, str]:
    ep = endpoint.strip()
    m_ufd = _UNNAMED_FD_ENDPOINT_RE.match(ep)
    if m_ufd:
        return m_ufd.group(1), (m_ufd.group(2) or "")
    return _split_host_port(ep)


def _trial_classify_ip(ip: str) -> str:
    ip_s = ip.strip()
    if _UNNAMED_FD_RE.match(ip_s):
        return "ip_unnamed_fd"
    m_v4m = _IPV4_MAPPED_V6_RE.match(ip_s)
    if m_v4m:
        v4_str = m_v4m.group(1)
        try:
            addr = ipaddress.IPv4Address(v4_str)
            # Re-route validated IPv4-mapped IPv6 address through IPv4 classifier
            return _orig_classify_ip(str(addr))
        except ipaddress.AddressValueError:
            pass
    return _orig_classify_ip(ip_s)


def _trial_normalize_netflow(body: str) -> str:
    if not body:
        return "<empty>"
    if "->" in body:
        left, right = body.split("->", 1)
        sip, sport = _trial_split_host_port(left)
        dip, dport = _trial_split_host_port(right)
        s_cls = _trial_classify_ip(sip)
        d_cls = _trial_classify_ip(dip)
        if (
            (sip.strip() == dip.strip() or (s_cls == "ip_loopback" and d_cls == "ip_loopback"))
            and s_cls not in {"ip_unspec", "ip_unnamed_fd"}
        ):
            return (
                f"ip_self_loopback:{_normalize_port(sport)}"
                f"->ip_self_loopback:{_normalize_port(dport)}"
            )
        return f"{s_cls}:{_normalize_port(sport)}->{d_cls}:{_normalize_port(dport)}"
    ip, port = _trial_split_host_port(body)
    return f"{_trial_classify_ip(ip)}:{_normalize_port(port)}"


def trial_normalize_entity_text(node_type: int | str, raw_msg: Any) -> str:
    """Isolated trial normalizer with `//`, `::ffff:a.b.c.d`, and `<UNNAMED fd:N>` fixes."""
    t_id = _coerce_node_type(node_type)
    t_name = NODE_TYPE_ID_TO_NAME[t_id]
    if not isinstance(raw_msg, str):
        return f"{t_name}:<non_str>"
    body = _strip_type_prefix(raw_msg, t_name)
    if t_id == 0:
        norm = _trial_normalize_subject(body)
    elif t_id == 1:
        norm = _trial_normalize_file(body)
    else:
        norm = _trial_normalize_netflow(body)
    return f"{t_name}:{norm}"


def trial_tokenize_normalized_entity(node_type: int | str, normalized_text: str) -> list[str]:
    return tokenize_normalized_entity(node_type, normalized_text)


def compare_single_entity(node_type: int | str, raw_msg: Any) -> dict[str, Any]:
    orig_txt = orig_normalize_entity_text(node_type, raw_msg)
    trial_txt = trial_normalize_entity_text(node_type, raw_msg)
    orig_toks = tokenize_normalized_entity(node_type, orig_txt)
    trial_toks = trial_tokenize_normalized_entity(node_type, trial_txt)
    return {
        "orig_text": orig_txt,
        "trial_text": trial_txt,
        "text_changed": orig_txt != trial_txt,
        "orig_tokens": orig_toks,
        "trial_tokens": trial_toks,
        "tokens_changed": orig_toks != trial_toks,
    }
