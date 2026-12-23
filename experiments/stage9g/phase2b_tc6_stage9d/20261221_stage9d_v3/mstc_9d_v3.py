"""MSTC Stage 9D. Dependency-free in-memory adapter for small candidate sets.
Use the server's existing node keys, scene membership, masks and scores.
Ranking diagnostics use labels, prediction functions never do.
"""
from itertools import groupby
from math import isfinite, sqrt, log
from collections import Counter


def _groups(keys, scores):
    def score(v):
        x = float(scores[v])
        if not isfinite(x):
            raise ValueError('nonfinite score for %r' % (v,))
        return x
    for x, group in groupby(sorted(set(keys), key=score, reverse=True), score):
        yield x, set(group)


def top_complete(pool, scores, limit=9):
    """Offline alarm-count budget. Never break a tie by node ID."""
    out = set()
    for _, group in _groups(pool, scores):
        if len(out) + len(group) > limit:
            break
        out.update(group)
    return out


def val_cut(values, k):
    """Strict threshold, ≤ k selected on the benign calibration pool.
    values = iterable of eligible scores. k is a VAL count, not a TEST guarantee.
    With insufficient calibration support, apply no extra filter and flag it.
    """
    if k < 0 or int(k) != k:
        raise ValueError('k must be a nonnegative integer')
    import heapq
    def checked():
        for value in values:
            x = float(value)
            if not isfinite(x):
                raise ValueError('nonfinite VAL score')
            yield x
    head = heapq.nlargest(int(k) + 1, checked())
    return head[-1] if len(head) > k else None


def apply_cut(pool, scores, threshold):
    if threshold is None:
        return set(pool)
    out = set()
    for v in pool:
        x = float(scores[v])
        if not isfinite(x):
            raise ValueError('nonfinite TEST score')
        if x > threshold:
            out.add(v)
    return out


def evaluate(pred, base, gt, n, scenes):
    """scenes is a list of sets of GT keys. Include missed scenes."""
    n = int(n)
    pred, base, gt = set(pred), set(base), set(gt)
    tp = pred & gt
    old = base & gt
    t, b, g = len(tp), len(pred), len(gt)
    f = b - t
    if n < len(pred | base | gt) or n <= 0:
        raise ValueError('invalid universe size')
    d = b * (n-b) * g * (n-g)
    return dict(tp=t, fp=f, f1=2*t/(b+g) if b+g else 0., tn=n-g-f, fn=g-t, alarms=b,
                precision=t/b if b else 0., recall=t/g if g else 0.,
                mcc=(n*t-b*g)/sqrt(d) if d else 0.,
                scenes=sum(not tp.isdisjoint(ids) for ids in scenes),
                kept=len(tp & old), new=len(tp-old), lost=len(old-tp),
                fp9_hit=int(t > 0 and f <= 9), empty=int(not b))


def frontier(pool, scores, base, gt, n, scenes, budgets=(0, 5, 9, 15, 20, 25)):
    """Oracle diagnostics ONLY. Earliest tie-complete prefix achieving maximal TP.
    Also compute maximal MCC separately, plus costs to keep original TP identities.
    Use on small pools. For full scores use 9A's existing vectorized routines.
    """
    gt, base, scenes = set(gt), set(base), list(scenes)
    old = len(gt & base)
    costs = {r: None for r in (80, 90, 100)}
    current = set()
    empty = evaluate(current, base, gt, n, scenes)
    best = {b: dict(empty) for b in budgets}
    maxm = {b: dict(empty) for b in budgets}
    for _, group in _groups(pool, scores):
        current.update(group)
        row = evaluate(current, base, gt, n, scenes)
        for r in costs:
            if old and costs[r] is None and row['kept']*100 >= old*r:
                costs[r] = row['fp']
        for b in best:
            if row['fp'] <= b:
                if row['tp'] > best[b]['tp']:
                    best[b] = row
                if row['mcc'] > maxm[b]['mcc']:
                    maxm[b] = row
        if row['fp'] > max(budgets) and (not old or costs[100] is not None):
            break
    return dict(max_tp=best, max_mcc=maxm, min_fp_keep_pct=costs, old_tp=old)


def source_counts(channels, gt):
    """Pass exactly the four final masks whose union is P."""
    gt = set(gt)
    mask = {}
    for name in 'CDWG':
        for key in set(channels[name]):
            mask[key] = mask.get(key, '') + name
    return Counter((name, 'tp' if key in gt else 'fp') for key, name in mask.items())


def policies(channels, A, J, tau_high_A):
    """Evaluate on end-state masks, or call once per causal prefix and union alerts."""
    c,d,w,g = (set(channels[k]) for k in 'CDWG')
    p = c | d | w | g
    votes = Counter(v for col in (c,d,w,g) for v in col)

    hi = float(tau_high_A)
    if not isfinite(hi) or hi < 0:
        raise ValueError('expected finite nonnegative threshold')
    if any(not isfinite(float(A[v])) or not isfinite(float(J[v])) for v in p):
        raise ValueError('missing/nonfinite A or J')
    ext15 = {v for v in p if float(A[v]) > 1.5*hi}
    ext12 = {v for v in p if float(A[v]) > 1.2*hi}
    vote = {v for v in p if votes[v] >= 2}
    dual = vote | {v for v in p if float(J[v]) >= log(200)}
    mild = vote | {v for v in p if float(J[v]) >= log(150)}
    keep = w | dual | ext15
    g_only = g - (c | d | w)
    return dict(P=p, CG_only=c & g, CG_keep_W=w | (c & g) | ext15,
                dual_strict=dual | ext15, dual_keep_W=keep,
                soft_A=w | dual | ext12, soft_J=w | mild | ext15,
                dual_keep_W_soft=w | mild | ext12,
                soft_G_only=keep | (g_only & (mild | ext12)))


def rank_variants(u_A_ext, J, log_core, log_activity):
    '''Scalars or aligned NumPy arrays. Pass the exact 9C transformed terms.'''
    base = u_A_ext + 0.5 * J
    for name, wc, wl in [('R',2.,1.),('R_core1',1.,1.),('R_core05',.5,1.),
                         ('R_core0',0.,1.),('R_activity05',2.,.5),('R_bal2',.5,.5)]:
        yield name, (base + wc * log_core if wc else base) + wl * log_activity


def blocks(hours):
    '''Contiguous slices in actual time-bin order. Supply all bins including empty ones.'''
    hours = tuple(hours)
    if len(hours) < 2 or len(set(hours)) != len(hours) or tuple(sorted(hours)) != hours:
        raise ValueError('expected increasing unique validation bin ids')
    k = 5 if len(hours) == 10 else min(4,len(hours))
    return tuple(hours[len(hours)*j//k:len(hours)*(j+1)//k] for j in range(k))


def block_cuts(hours, replay_fold):
    '''replay_fold(fit_ids, held_ids) computes eligible held candidates from raw
    cached inputs with training statistics refit on fit_ids. Return a dict mapping
    score names (prefix by mode if needed) to iterables of (node key, score).
    Include all score names for every fold, even if a fold yields no candidates.
    '''
    hours = tuple(hours)
    split = blocks(hours)
    peaks, counts = {}, {}
    for i, held in enumerate(split):
        held_set = set(held)
        fold = replay_fold(tuple(h for h in hours if h not in held_set), held)
        if not fold or (i and set(fold) != set(peaks)):
            raise ValueError('inconsistent score names across folds')
        for name, pairs in fold.items():
            by_node = peaks.setdefault(name, {})
            count = 0
            for key, raw in pairs:
                x = float(raw)
                if not isfinite(x):
                    raise ValueError('nonfinite held score')
                by_node[key] = max(by_node.get(key, x), x)
                count += 1
            counts.setdefault(name, []).append(count)
    return {name: dict(n_nodes=len(vals), fold_rows=counts[name], blocks=split,
                       top1=val_cut(vals.values(),0), top2=val_cut(vals.values(),1))
            for name, vals in peaks.items()}


def rank_audit(pool, score, gt, target):
    pool, gt = set(pool), set(gt)
    if target not in pool:
        return {'present': False}
    x = float(score[target])
    if not isfinite(x) or any(not isfinite(float(score[v])) for v in pool):
        raise ValueError('nonfinite score')
    prefix = {v for v in pool if float(score[v]) >= x}
    tie = sum(float(score[v]) == x for v in prefix)
    return dict(present=True, rank_first=len(prefix)-tie+1, rank_last=len(prefix),
                tie_size=tie, min_fp=len(prefix-gt), top9=len(prefix)<=9,
                fp9=len(prefix-gt)<=9)


def small_cell(channels, q, A, J, tau_high_A, scores, gt, n, scenes, target=None):
    """Small-pool diagnostics. Per-node scores must cover P union Q.
    Use policies() separately to persist predictions before reading test labels.
    """
    masks = {k:set(channels[k]) for k in 'CDWG'}
    q,gt,scenes = set(q),set(gt),list(map(set,scenes))
    pred = policies(masks,A,J,tau_high_A)
    p = pred['P']
    pred['Q'] = q
    counts = source_counts(masks,gt)
    src = {}
    for i in range(1,16):
        name = ''.join(k for bit,k in enumerate('CDWG') if i & (1<<bit))
        src[name] = {t:counts[name,t] for t in ('tp','fp')}
    out = {'source':src, 'actual':{}, 'frontier':{}, 'target':{}, 'budget_only':{}}
    for name, keys in pred.items():
        out['actual'][name] = evaluate(keys,p,gt,n,scenes)
    for name, s in scores.items():
        out['frontier'][name] = {k:frontier(keys,s,p,gt,n,scenes)
            for k,keys in [('P',p),('Q',q),('union',p|q)]}
        if target is not None:
            out['target'][name] = rank_audit(q,s,gt,target)
        out['budget_only'][name] = evaluate(top_complete(p,s,9),p,gt,n,scenes)
    return out


def jsonl(source, dest):
    """Each line: small_cell keyword args plus dataset,seed. JSON node IDs are strings."""
    import json
    with open(source, encoding='utf-8') as src, open(dest,'x',encoding='utf-8') as dst:
        for line in src:
            if not line.strip():
                continue
            args = json.loads(line)
            dataset,seed = args.pop('dataset'),args.pop('seed')
            ids = list(args['gt']) + list(args['q'])
            for keys in list(args['channels'].values()) + args['scenes']:
                ids.extend(keys)
            if args.get('target') is not None:
                ids.append(args['target'])
            if not all(isinstance(k,str) for k in ids):
                raise ValueError('JSONL node IDs must all be strings')
            data = small_cell(**args)
            dst.write(json.dumps(dict(dataset=dataset,seed=seed,**data),allow_nan=False)+'\n')
            dst.flush()


def test():
    assert len(blocks(range(24))) == 4 and len(blocks(range(10))) == 5
    assert all(len(x)==6 for x in blocks(range(24)))
    def fold(fit, held):
        assert not set(fit)&set(held) and len(fit)==18 and len(held)==6
        return {'R':[('x',held[0]+20),('y',1)],'empty':[]}
    cuts = block_cuts(range(24),fold)
    assert cuts['R']['top1']==38 and cuts['R']['top2']==1
    assert cuts['empty']['top1'] is None and val_cut([5,5],1)==5
    a={1:1.,2:13.,3:2.,4:1.,5:1.}
    j={1:0.,2:0.,3:0.,4:5.1,5:0.}
    ch={'C':[1,3],'G':[1,2,4],'W':[5],'D':[]}
    z=policies(ch,a,j,10.)
    assert z['dual_keep_W']=={1,5} and z['soft_A']=={1,2,5}
    assert z['soft_J']=={1,4,5} and z['soft_G_only']=={1,2,4,5}
    assert z['dual_keep_W_soft']=={1,2,4,5}
    assert dict(rank_variants(1.,2.,2.,1.))['R_bal2']==3.5
    x=small_cell(ch,[2],a,j,10.,{'A':a},{1,2},20,[{1},{2}],2)
    assert len(x['source'])==15 and x['target']['A']['min_fp']==0
    assert x['actual']['soft_A']['tp']==2 and x['actual']['P']['fp']==3
    assert x['frontier']['A']['Q']['min_fp_keep_pct'][100] is None
    assert x['frontier']['A']['P']['max_tp'][25]['tp']==2
    assert not top_complete(range(10),dict.fromkeys(range(10),1),9)
    assert apply_cut(a,a,13.)==set()
    print('Stage 9D v3 self-tests passed')


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--test',action='store_true')
    cli.add_argument('--jsonl',nargs=2,metavar=('INPUT','OUTPUT'))
    opt=cli.parse_args()
    if opt.test or not opt.jsonl:
        test()
    if opt.jsonl:
        jsonl(*opt.jsonl)
