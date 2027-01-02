import numpy as np

def blocks(score, label, ordered=False):
    # Includes the empty prefix. The input contains only eligible finite scores.
    s, y = np.asarray(score), np.asarray(label)
    if s.ndim != 1 or y.shape != s.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("align scores and binary labels")
    if not np.isfinite(s).all():
        raise ValueError("resolve missing scores using original evaluation protocol")
    if not ordered:
        j = np.argsort(s, kind="stable")[::-1]
        s, y = s[j], y[j]
    elif np.any(s[1:] > s[:-1]):
        raise ValueError("scores must descend")
    if len(y) == 0:
        t = np.zeros(1, dtype=np.int64)
        return s, t, t.copy(), t.copy()
    e = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)]
    t = np.r_[0, np.cumsum(y, dtype=np.int64)[e[1:] - 1]]
    return s, e, t, e - t

def summarize(z, limits, mode, P=None, N=None):
    # full = all scored eval nodes, prefix = truncated ranking, queue = all emitted alerts.
    s, e, t, f = z
    if mode not in ('full', 'prefix', 'queue'):
        raise ValueError("unknown mode")
    if mode == 'full':
        if (P is not None and P != t[-1]) or (N is not None and N != f[-1]):
            raise ValueError("full requires complete evaluation support")
    def row(i):
        return dict(tp=int(t[i]), fp=int(f[i]), cut=s[e[i] - 1].item() if i else None)
    out = dict(at={}, oracle=None)
    for b in limits:
        if b < 0 or int(b) != b:
            raise ValueError("invalid FP cap")
        if mode == 'prefix' and f[-1] <= b:
            out['at'][int(b)] = None
            continue
        i = np.searchsorted(f, b, side='right') - 1
        out['at'][int(b)] = row(np.searchsorted(t, t[i], side='left'))
    if mode == 'full' and t[-1] and f[-1]:
        p, n = float(t[-1]), float(f[-1])
        den = np.sqrt(p * n * e * (p + n - e))
        m = np.divide(n * t - p * f, den, out=np.zeros(len(den)), where=den > 0)
        i = int(np.argmax(m))
        out['oracle'] = dict(**row(i), mcc=float(m[i]))
    return out

def scan_scores(score, label, limits, *, mode, ordered=False, P=None, N=None):
    return summarize(blocks(score, label, ordered), limits, mode, P, N)

def queue_stats(uid, priority, label, limits=(10, 30, 50), k=50):
    # uid are unique within a deduplicated (method, dataset, seed) queue.
    # priority is higher first. For tie_block numbered from 0 use -int64(tie_block).
    u, s, y = map(np.asarray, (uid, priority, label))
    if u.shape != s.shape or k < 0 or int(k) != k:
        raise ValueError("bad uid or k")
    if np.any(s[1:] > s[:-1]):
        j = np.argsort(s, kind='stable')[::-1]
        u, s, y = u[j], s[j], y[j]
    z = blocks(s, y, True)
    _, e, t, f = z
    a = summarize(z, limits, 'queue')
    q = min(int(k), len(y))
    i = int(np.searchsorted(e, q, side='left'))
    if i == 0:
        lo = hi = 0
    else:
        r = q - e[i - 1]
        lo = int(t[i - 1] + max(0, r - (f[i] - f[i - 1])))
        hi = int(t[i - 1] + min(r, t[i] - t[i - 1]))
    a['topk_tp'] = (lo, hi)
    a['native'] = (int(t[-1]), int(f[-1]))
    hits = np.flatnonzero(y)
    idx = np.searchsorted(e, hits, side='right')
    a['ahead'] = {u[j]: (int(f[h - 1]), int(f[h])) for j, h in zip(hits, idx)}
    return a

def pair_counts(c, b):
    x, y = c['ahead'], b['ahead']
    common = x.keys() & y.keys()
    cw = sum(x[k][1] < y[k][0] for k in common)
    bw = sum(y[k][1] < x[k][0] for k in common)
    return dict(
        common=len(common), c_less=cw, b_less=bw,
        unresolved=len(common) - cw - bw,
        c_only=len(x) - len(common), b_only=len(y) - len(common),
    )
