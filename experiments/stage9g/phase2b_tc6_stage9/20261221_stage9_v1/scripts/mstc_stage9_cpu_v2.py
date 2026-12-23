"""Stage 9 offline ablations. One cell per call. Keys are canonical node IDs.
Prediction APIs take no ground truth. Evaluation uses the full universe size.
Python 3.9+, standard library only.
"""
from math import sqrt, log, isfinite
from itertools import groupby


def component_score(r3, n, mode):
    x = max(3, n) / 3.0
    if mode == 'R4':
        return r3 / sqrt(x)
    if mode == 'R4_log':
        return r3 / (1.0 + 0.25 * log(x))
    if mode == 'R3':
        return r3
    raise ValueError(mode)


def component_prune(test_groups, val_groups, mode='R4', core=False):
    """Each record = (R3, {node: unsmoothed self-attribution peak in this group}).
    TEST records = groups already approved by original R3. VAL = all eligible
    pre-decision groups. Empty VAL disables only the component score filter.
    """
    cut = max((component_score(r,len(d),mode) for r,d in val_groups if d),default=None)
    keep = set()
    for r,d in test_groups:
        if not d or (cut is not None and component_score(r,len(d),mode)<=cut):
            continue
        peak=max(d.values())
        if core and len(d)>3 and peak>0:
            keep.update(v for v in d if d[v]>=0.5*peak)
        else:
            keep.update(d)
    return keep,cut


def tail_score(val_a,val_b,a,b,ids):
    """Two empirical ranks, referenced to ALL VAL nodes. No subgroup scaling.
    Return raw-A negative log tail score and geometric mean of negative log tail probabilities.
    """
    va,vb=sorted(map(float,val_a)),sorted(map(float,val_b))
    if not va or len(va)!=len(vb) or not all(map(isfinite,va)) or not all(map(isfinite,vb)):
        raise ValueError("supply finite paired full VAL scores")
    def score(ref,x):
        if not isfinite(x):
            raise ValueError('nonfinite node score')
        # Reverse rank with ties counted in the upper tail.
        from bisect import bisect_left
        m=len(ref)+1
        return -log((m-bisect_left(ref,x))/m)
    ua,ab={},{}
    for v in ids:
        x,y=score(va,a[v]),score(vb,b[v])
        ua[v]=x
        ab[v]=sqrt(x*y)
    return ua,ab


def variants(test_groups,val_groups,direct,weak,supp,ua,ab):
    """Feed original, overlapping D_A, gated-W and G2 alert sets.
    Freeze Stage-8 trigger history. Never reassign an alert to a single source.
    """
    test_groups,val_groups=list(test_groups),list(val_groups)
    c=set().union(*(set(x) for _,x in test_groups))
    d,w,g=map(set,(direct,weak,supp))
    base=c|d|w|g
    cr,thr=component_prune(test_groups,val_groups,'R4')
    cl,_=component_prune(test_groups,val_groups,'R4_log')
    cc,_=component_prune(test_groups,[],'R3',True)
    crc,_=component_prune(test_groups,val_groups,'R4',True)
    # Rank cutoffs are fixed development hypotheses, not FP guarantees.
    aonly={v for v in w|g if ua[v]>=log(1000)}
    both={v for v in w|g if ab[v]>=log(100)}
    passed={v for v in w|g if ua[v]>=log(1000) or ab[v]>=log(100)}
    runs={'reference':base,'component_R4':cr|d|w|g,'component_R4_log':cl|d|w|g,
          'component_core':cc|d|w|g,'component_R4_core':crc|d|w|g,
          'weak_only':c|d|(w&passed)|g,'supp_only':c|d|w|(g&passed),
          'joint_A':crc|d|aonly,'joint_AB':crc|d|passed,'joint_agree':crc|d|both}
    return runs,thr


def weak_residual(contributions):
    """One eligible update. Values are positive, time-decayed and deduplicated
    per template pair. Do not combine contributions from different windows.
    """
    x=[float(v) for v in contributions]
    if any(not isfinite(v) or v<0 for v in x):
        raise ValueError('expected finite nonnegative template contributions')
    x=[v for v in x if v>0]
    return (sum(x)-max(x))/sqrt(len(x)-1) if len(x)>1 else 0.0


def weak_extra(test_groups,val_groups,direct,weak,supp,ua,ab,val_residual,test_residual):
    """One-shot period-end masks. Inputs are sets of node keys and maps of
    peak residual per node; VAL reference includes all eligible updates.
    Empty VAL leaves W unchanged, retaining ranking diagnostics.
    """
    test_groups,val_groups=list(test_groups),list(val_groups)
    c=set().union(*(set(nodes) for _,nodes in test_groups))
    d,w,g=map(set,(direct,weak,supp))
    threshold=max(val_residual.values(),default=None)
    wr=w.copy() if threshold is None else {v for v in w if test_residual[v]>threshold}
    cr,_=component_prune(test_groups,val_groups,'R4')
    crc,_=component_prune(test_groups,val_groups,'R4',True)
    gp={v for v in g if ua[v]>=log(1000) or ab[v]>=log(100)}
    return {'W_residual':c|d|wr|g,'R4_W_residual_G':cr|d|wr|gp,
            'R4_core_W_residual_G':crc|d|wr|gp},threshold


def evaluate(pred,gt,n,scenes):
    pred,gt=set(pred),set(gt)
    p=len(gt); t=len(pred & gt); f=len(pred)-t; k=t+f
    den=k*(n-k)*p*(n-p)
    if n<len(pred|gt):
        raise ValueError('universe too small')
    return dict(TP=t,FP=f,FN=p-t,TN=n-p-f,precision=t/k if k else 0,
                recall=t/p if p else 0,MCC=(n*t-k*p)/sqrt(den) if den else 0,
                scenes=sum(not pred.isdisjoint(ids) for ids in scenes),
                nonempty_fp9=int(t>0 and f<=9))


def diagnostic(scores,gt,budgets=(0,5,9,20)):
    """TEST labels for ranking diagnostics ONLY. Accept all tied nodes together."""
    gt=set(gt); ordered=sorted(scores,key=scores.get,reverse=True)
    if any(not isfinite(scores[v]) for v in ordered):
        raise ValueError("nonfinite candidate score")
    best={k:(0,0) for k in budgets}
    t=f=0
    for _,group in groupby(ordered,key=scores.get):
        for v in group:
            t+=int(v in gt)
            f+=int(v not in gt)
        if f>max(budgets):
            break
        for k in best:
            if f<=k and t>best[k][0]:
                best[k]=(t,f)
    return best


if __name__=='__main__':
    groups=[(6.,{1:4.,2:1.,3:0.,4:2.}),(2.,{1:2.,5:1.})]
    val=[(3.,{6:3.})]
    a,b=tail_score(range(2000),range(2000),{2:0,3:0,7:2001},{2:4,3:1,7:0},[2,3,7])
    out,_=variants(groups,val,{5},{2,7},{3,7},a,b)
    assert out['reference']=={1,2,3,4,5,7}
    assert out['joint_AB']=={1,4,5,7}
    assert evaluate(out['joint_AB'],{1,4},10,[{1},{4}])['FP']==2
    assert diagnostic({1:4,2:3,3:3},{1,2},(0,1))=={0:(1,0),1:(2,1)}
    assert weak_residual([3,1])==1 and weak_residual([4])==0
    assert weak_residual([100,2,2])==weak_residual([3,2,2])
    added,cut=weak_extra(groups,val,{5},{2,7},{3,7},a,b,{6:1.},{2:2.,7:0.})
    assert cut==1 and added['W_residual']==out['reference']
    assert added['R4_core_W_residual_G']=={1,2,4,5,7}
    print('PASS: source overlap, VAL scoring, core, ties and counts')
