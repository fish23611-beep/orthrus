"""MSTC Stage 7. NumPy kernels for pre-aggregated node/window arrays, no model dependencies.
Run python mstc_stage7_probe.py for self-tests. See MSTC_Stage7_CPU_v2.md for integration.
"""
import numpy as np


def js_rows(h, counts, q):
    """Rows are node windows. Columns = common behavior vocabulary including UNK.
    h: window histograms after deduplication; counts: TRAIN counts by context,
    aligned row-wise; q: strictly positive TRAIN type probabilities. Broadcast OK.
    Chunk inputs to bound RAM. Natural-log divergence, not square-root distance.
    """
    h, counts, q = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64)
                                         for a in (h, counts, q)))
    if h.ndim != 2 or np.any(h < 0) or np.any(counts < 0) or np.any(q <= 0):
        raise ValueError("invalid histogram or reference")
    mass = h.sum(axis=1, keepdims=True)
    if np.any(mass <= 0) or not np.allclose(q.sum(axis=1), 1.0):
        raise ValueError("skip empty windows and normalize q")
    p = (counts + 10.0*q) / (counts.sum(axis=1, keepdims=True) + 10.0)
    r = (h + q) / (mass + 1.0)
    mid = 0.5*(p+r)
    val = 0.5*np.sum(p*np.log(p/mid) + r*np.log(r/mid), axis=1)
    if not np.isfinite(val).all():
        raise ValueError("non-finite JS divergence")
    return np.maximum(0, val)


def robust_pair(xv, tv, wv, xt, tt, wt, min_n=100):
    """Fit once on VAL, return VAL and TEST z scores plus group audit.
    t = integer type, w = number of active windows. Use only at split end.
    Continuous signed scores preserve ordering below median. Constant groups
    borrow the parent scale and location. A constant global channel is neutral.
    """
    def arrays(x, t, w):
        x, t, w = np.asarray(x,float), np.asarray(t), np.asarray(w)
        if (x.ndim != 1 or x.shape != t.shape or x.shape != w.shape
                or not np.isfinite(x).all() or np.any(w < 1)):
            raise ValueError("expect finite aligned active node vectors")
        return x, t, np.searchsorted([1,4], w, side="left")
    v, tv, bv = arrays(xv, tv, wv)
    x, tt, bt = arrays(xt, tt, wt)
    if not v.size:
        raise ValueError("empty VAL")
    def fit(a):
        if not a.size:
            return None
        lo, med, hi, tail = np.percentile(a,[25,50,75,99])
        scale = max(hi-lo,tail-med)
        if scale <= 1.e-12*max(1.,abs(med)):
            return None
        return med,scale
    global_fit = fit(v)
    zv, zt, audit = np.zeros_like(v), np.zeros_like(x), []
    for t in np.union1d(tv,tt):
        iv, it = np.flatnonzero(tv==t), np.flatnonzero(tt==t)
        parent = fit(v[iv]) if len(iv)>=min_n else None
        for b in range(3):
            i, j = iv[bv[iv]==b], it[bt[it]==b]
            if not (i.size or j.size):
                continue
            local = fit(v[i]) if len(i)>=min_n else None
            ref = local or parent or global_fit
            level = 'group' if local else 'type' if parent else 'global' if ref else 'inactive'
            m, s = ref or (None,None)
            if ref:
                zv[i], zt[j] = (v[i]-m)/s, (x[j]-m)/s
            audit.append(dict(node_type=int(t),bucket=b,n_val=len(i),n_test=len(j),
                              source=level,median=m,scale=s))
    return zv, zt, audit


def val_cut(scores, k):
    """A conservative VAL operating point. Use score > threshold on TEST too."""
    a = np.asarray(scores, float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or k<0 or int(k)!=k:
        raise ValueError("invalid VAL vector or k")
    k = int(k)
    if k == 0:
        return np.inf, 0
    if k >= len(a):
        return -np.inf, len(a)
    threshold = float(np.partition(a, len(a)-k-1)[len(a)-k-1])
    return threshold, int((a>threshold).sum())


def mcc(tp, fp, n, positives):
    """Vectorized. n and positives always refer to the complete test universe."""
    t, f = np.asarray(tp,float), np.asarray(fp,float)
    k = t+f
    den = np.sqrt(k * (n-k) * float(positives) * (n-positives))
    return np.divide(t*n-k*positives, den, out=np.zeros_like(den), where=den>0)


def rank_report(scores, gt, candidate=None, new_gt=None, ks=(20,50,100)):
    """Evaluation only. Full-universe MCC, pool and coverage-weighted AP,
    expected TP at a tied cutoff, and tie-respecting hindsight best MCC.
    new_gt=True denotes positives missed by the old union in the SAME seed.
    """
    a, g = np.asarray(scores,float), np.asarray(gt,bool)
    c = np.ones_like(g) if candidate is None else np.asarray(candidate,bool)
    u = np.zeros_like(g) if new_gt is None else np.asarray(new_gt,bool)
    if a.ndim!=1 or a.shape!=g.shape or g.shape!=c.shape or u.shape!=g.shape:
        raise ValueError("unaligned arrays")
    if not np.isfinite(a[c]).all() or np.any(u & ~g):
        raise ValueError("invalid score or new_gt mask")
    n, p = len(g), int(g.sum())
    idx = np.flatnonzero(c)
    idx = idx[np.argsort(a[idx],kind="stable")[::-1]]
    s, y, extra = a[idx], g[idx], u[idx]
    pos, size = int(y.sum()),len(y)
    out = dict(size=size,covered=pos,non_gt=size-pos,ideal_mcc=float(mcc(pos,0,n,p)),
               ap_pool=0.,ap_full_denom=0.,oracle_mcc=0.,oracle_alerts=0)
    if size:
        ends = np.r_[np.flatnonzero(s[:-1]!=s[1:])+1, size]
        t = np.cumsum(y)[ends-1]
        numer = np.sum(np.diff(np.r_[0,t]) * (t/ends))
        out.update(ap_pool=float(numer/max(1,pos)),ap_full_denom=float(numer/max(1,p)))
        mm = mcc(t, ends-t, n, p)
        b = int(mm.argmax())
        if mm[b] > 0:
            out.update(oracle_mcc=float(mm[b]),oracle_alerts=int(ends[b]))
    for k in ks:
        if k < 1:
            raise ValueError("K must be positive")
        used = min(k,size)
        if used:
            j = int(np.searchsorted(ends,used))
            l, r = (int(ends[j-1]) if j else 0), int(ends[j])
            def expected(z):
                return float(z[:l].sum() + (used-l)/(r-l)*z[l:r].sum())
            out.update({f'tp{k}':expected(y),f'new{k}':expected(extra),
                        f'tie{k}':r-l, f'used{k}':used})
        else:
            out.update({f'tp{k}':0.,f'new{k}':0.,f'tie{k}':0,f'used{k}':0})
    return out


def _test():
    q = np.array([.4,.4,.2])
    assert np.allclose(js_rows([[2,2,1]], np.zeros(3), q),0.)
    j = js_rows([[2,0,0],[0,2,0]], [100,0,0], q)
    assert 0 <= j[0] < j[1] < np.log(2)
    assert val_cut([4,3,2,1],2)==(2.,2)
    assert val_cut([4,3,3,1],2)==(3.,1)
    assert val_cut([4,3],0)==(np.inf,0)
    assert val_cut([4,3],2)==(-np.inf,2)
    r=rank_report([5,4,4,1],[1,0,1,0],new_gt=[0,0,1,0],ks=[2])
    assert r['tp2']==1.5 and r['new2']==.5 and np.isclose(r['ap_pool'],5/6)
    assert np.isclose(r['oracle_mcc'],1/np.sqrt(3))
    r=rank_report([5,4,4,1],[1,0,1,0],[1,0,0,0])
    assert r['ap_pool']==1 and r['ap_full_denom']==.5
    assert np.isclose(r['ideal_mcc'],1/np.sqrt(3))
    assert rank_report([1,1],[1,0],[0,0])['tp20']==0
    _,t,a=robust_pair(np.arange(101),np.ones(101),np.ones(101),[110],[2],[1])
    assert a[-1]['source']=='global' and t[0]>1
    _,t,a=robust_pair([1,1],[1,1],[1,1],[2],[1],[1])
    assert not t[0] and a[0]['source']=='inactive'
    print('PASS: JS / robust scale / VAL budgets / tied ranks / full-universe MCC')


if __name__ == '__main__':
    _test()
