"""MSTC 9E v2. Small-pool, pure Python functions. Predictions take no GT.
All IDs must use the original canonical namespace. Run with --test for a smoke test.
"""
from collections import Counter
from itertools import groupby
from math import sqrt, isfinite


def groups(pool, score):
    def key(v):
        x=float(score[v])
        if not isfinite(x):
            raise ValueError('nonfinite score')
        return x
    for _, it in groupby(sorted(set(pool), key=key, reverse=True), key):
        yield set(it)


def top(pool, score, k):
    out=set()
    for tied in groups(pool,score):
        if len(out)+len(tied)>k:
            break
        out.update(tied)
    return out


def source_rules(ch):
    c,d,w,g=(set(ch[x]) for x in 'CDWG')
    p=c|d|w|g
    return {'P':p, 'no_D_only':c|w|g, 'no_C':d|w|g,
            'D':d,'G':g,'DG':d&g,'WG':w&g,'CG':c&g,
            'two_sources':{v for v,k in Counter(v for s in (c,d,w,g) for v in s).items() if k>=2}}


def offline_rescue(p,q,R,L):
    """Offline, per evaluation period. No use of final P emptiness in streaming."""
    p,q=set(p),set(q)
    return {'empty_R15': p or top(q,R,15), 'empty_R9': p or top(q,R,9),
            'empty_L9': p or top(q,L,9)}


def component_rules(ch, components):
    """components iterable of (C emitters, active members, event template counts).
    Provide all constituents incl. overlapping components. Use closed groups only.
    For streaming pass all groups known so far and accumulate alarms externally.
    """
    c,d,w,g=(set(ch[x]) for x in 'CDWG')
    anchor=(d&g)|w
    support=w|g|d
    seen=set()
    good1,good2,good3=set(),set(),set()
    for emitted,members,templates in components:
        e,m=set(emitted), set(members)
        if not e<=m or not e<=c:
            raise ValueError('emitted IDs must belong to both members and C')
        seen.update(e)
        ct=[int(x) for x in templates.values() if x>0]
        if not ct:
            raise ValueError('missing template counts')
        corroborated=m & support
        diverse=len(ct)>=2 and 5*max(ct)<=4*sum(ct)
        if corroborated:
            good1.update(e)
        if diverse:
            good2.update(e)
        if len(corroborated)>=2 or diverse:
            good3.update(e)
    if seen!=c:
        raise ValueError('incomplete C membership')
    # Removing only a C trigger leaves any other trigger untouched.
    rest=d|w|g
    # Veto overlaps only when no other accepted component emits the node.
    bad=c-good3
    return {'C_support':rest|good1, 'C_diverse':rest|good2,
            'C_either':rest|good3,'joint_veto':anchor|good3|(g-bad),
            'anchor_component':anchor|good3, 'DG_plus_C':(d&g)|good3}


def source_deltas(pred,baseline,gt):
    p,b,y=map(set,(pred,baseline,gt))
    return dict(tp=len(p&y),fp=len(p-y),kept=len(p&b&y),lost=len((b-p)&y),
                new=len((p-b)&y),removed_fp=len((b-p)-y),added_fp=len((p-b)-y))


def options(pool,score,original_tp,gt,cap=None):
    """Oracle ONLY. Minimum FP for each attainable count of old TP in a cell."""
    y=set(gt)
    old=y&set(original_tp)
    t=f=0
    out={0:0}
    for tied in groups(pool,score):
        f+=len(tied-y)
        if cap is not None and f>cap:
            break
        t+=len(tied&old)
        out.setdefault(t,f)
    return out


def global_cost(cells,target=216):
    """Minimum total FP for aggregate kept >= target. One options dict per cell."""
    dp={0:0}
    for cell in cells:
        nxt={}
        for prev,x in dp.items():
            for add,y in cell.items():
                k=min(target,prev+add)
                nxt[k]=min(nxt.get(k,float('inf')),x+y)
        dp=nxt
    return dp.get(target)


def paper_arithmetic():
    # Input constants from Stage 9D Tables 1.1, 1.2, 4.3. Recheck against raw masks.
    te_dg_fp=8-6
    print('THEIA_E5 inferred DG (TP,FP)',(8,te_dg_fp))
    print('CADETS_E5 optimistic residual mean FP, veto only C on zero-GT groups:',(402-247)/5)
    print('Additional net FP savings needed for means 25,20:', [402-247-5*b for b in [25,20]])
    ranks=[7,4,14,11,5]
    sizes=[53,14,144,113,20]
    assert all(r<=15 for r in ranks)
    f=[min(15,s)-1 for s in sizes]
    n,g=111394,41
    mcc=[(n-g*(v+1))/sqrt((v+1)*(n-1-v)*g*(n-g)) for v in f]
    print('CLEARSCOPE_E3 offline R15 FP upper bounds, mean',f,sum(f)/5)
    print('CLEARSCOPE_E3 offline R15 macro MCC lower bound',sum(mcc)/5)
    print('If only these five cells empty: offline TP, FP upper, scenes, macro MCC lower approx',
          240+5,721+sum(f),47+5,0.152829+sum(mcc)/30)


def test():
    ch=dict(C={1,2,3},D={4,5},W={6},G={1,4,7})
    comps=[({1,2},{1,2},{'x':9,'y':1}),({2,3},{2,3},{'y':3,'z':1})]
    assert source_rules(ch)['DG']=={4}
    v=component_rules(ch,comps)
    assert v['C_either']=={1,2,3,4,5,6,7}
    assert v['joint_veto']=={2,3,4,6,7}
    assert top(range(20),dict.fromkeys(range(20),1.),15)==set()
    s={x:x for x in range(20)}
    assert len(offline_rescue([],s,s,s)['empty_R15'])==15
    assert options(range(4),s,{1,2},{1,2})=={0:0,1:1,2:1}
    assert global_cost([{0:0,1:2,2:3},{0:0,1:9}],2)==3
    assert global_cost([{0:0,1:2}],2) is None
    assert source_deltas({1,3},{1,2},{1})['removed_fp']==1
    print('9E tests passed')


# Additions to the original 9E module. Count tables below are diagnostics only.
MASKS='C D W G CW CG DW DG WG CWG DWG'.split()


def subset_bounds(tp, fp, target=216):
    """tp,fp map mutually exclusive source names to counts in all 30 cells.
    Optional per-dataset objectives are handled by using the same global tp with
    that dataset's fp. Only the final source pattern may affect the decision.
    """
    names=sorted(set(tp)|set(fp))
    feasible=[]
    for mask in range(1<<len(names)):
        ks=tuple(v for i,v in enumerate(names) if mask & (1<<i))
        t=sum(tp.get(v,0) for v in ks)
        if t>=target:
            feasible.append((sum(fp.get(v,0) for v in ks),-t,ks))
    if not feasible:
        return None
    f,t,keys=min(feasible)
    return dict(min_fp=f, kept=-t, keep_classes=keys, n_rules=1<<len(names))


def report_bounds():
    # Stage 9D section 1, inclusive C/G split and exclusive categories.
    tp=dict(zip(MASKS,[46,0,44,70,1,24,0,4,17,30,4]))
    fp=dict(zip(MASKS,[332,11,93,145,20,38,4,8,37,33,0]))
    te=dict(zip(MASKS,[49,2,13,42,4,8,4,2,9,4,0]))
    ca=dict(zip(MASKS,[273,9,14,32,3,27,0,0,20,24,0]))
    assert (sum(tp.values()),sum(fp.values()),sum(te.values()),sum(ca.values()))==(240,721,137,402)
    return {k:subset_bounds(tp,v,n) for k,v,n in
            [('all_keep240',fp,240),('all_keep216',fp,216),
             ('THEIA_E5_keep216_global',te,216),('CADETS_E5_keep216_global',ca,216)]}


def mask_groups(ch):
    """Input is the four final masks, using canonical keys. Return exclusive sets."""
    masks={k:set(ch[k]) for k in 'CDWG'}
    out={}
    for v in set().union(*masks.values()):
        name=''.join(k for k in 'CDWG' if v in masks[k])
        out.setdefault(name,set()).add(v)
    return out


def net_rules(ch):
    """Diagnostic controls, based on final offline masks. Streaming must union
    predictions across legal prefixes, because the DW exclusion is nonmonotone.
    """
    pred=source_rules(ch)
    parts=mask_groups(ch)
    pred['omit_D_DW']=pred['no_D_only']-parts.get('DW',set())
    return pred


def stratified_cost(ch, scores, gt, cap=None):
    """Oracle only. Separate tie-complete prefix per exclusive class.
    Sum min costs via DP for a single cell, then use global_cost on the 30 outputs.
    This computes a ceiling for the given score, never a deployed threshold.
    """
    y=set(gt)
    result={0:0}
    for pool in mask_groups(ch).values():
        possible=options(pool,scores,pool,y,cap)
        nxt={}
        for ka,fa in result.items():
            for kb,fb in possible.items():
                cost=fa+fb
                if cap is None or cost<=cap:
                    key=ka+kb
                    nxt[key]=min(nxt.get(key,float('inf')),cost)
        result=nxt
    return result


def confirmed_components(ch, components, repeat_nodes):
    """New single-source controls. Use prefix-only history for repeat_nodes.
    Test whether a C emitter has OTHER nodes' support in its component and/or
    evidence from a previous, disjoint, closed window. Keep overlapping positives.
    """
    c,d,w,g=(set(ch[x]) for x in 'CDWG')
    keep=w|g
    support=d|keep
    peer=set()
    diverse=set()
    seen=set()
    for emit,members,templates in components:
        emit,members=set(emit),set(members)
        if not emit<=members or not emit<=c:
            raise ValueError('misaligned C components')
        seen.update(emit)
        aux=members&support
        if len(aux)>=2:
            peer.update(emit)
        elif aux:
            peer.update(emit-aux)
        ct=[int(x) for x in templates.values() if x>0]
        if not ct:
            raise ValueError('provide event template histogram')
        if len(ct)>=2 and 5*max(ct)<=4*sum(ct):
            diverse.update(emit)
    if seen!=c:
        raise ValueError('missing C component')
    repeat=c & set(repeat_nodes)
    two=(peer&diverse)|(peer&repeat)|(diverse&repeat)
    return {'peer':keep|peer,'repeat':keep|repeat,'peer_or_repeat':keep|peer|repeat,
            'two_of_three':keep|two,'peer_or_diverse':keep|peer|diverse}


def files_after_alert(alerts, events, horizon=900, burst=60, min_files=3):
    """Offline replay of causal file evidence. Seconds, same clock for all inputs.
    alerts: subject -> first ACTUAL alert emission time, including false positives.
    events, nondecreasing time: (time,subject,file,relation,template,weak,strong).
    weak/strong are precomputed causal file evidence flags, with strong implying
    weak. Evidence windows are evaluated at event arrival. An alert is emitted
    no earlier than the event completing the required burst. No GT inputs.
    """
    from collections import defaultdict, deque
    histories=defaultdict(deque)
    out={'linked':{},'weak':{},'burst':{},'burst_strong':{}}
    prev=-float('inf')
    for t,s,f,r,template,weak,strong in events:
        if t<prev:
            raise ValueError('events out of order')
        prev=t
        if s not in alerts or not (alerts[s]<t<=alerts[s]+horizon):
            continue
        out['linked'].setdefault(f,t)
        if strong and not weak:
            raise ValueError('strong must imply weak')
        if not weak:
            continue
        out['weak'].setdefault(f,t)
        q=histories[(s,r,template)]
        q.append((t,f,strong))
        while q and q[0][0]<t-burst:
            q.popleft()
        if len(q)<min_files or len({x[1] for x in q})<min_files:
            continue
        for _,node,ok in q:
            out['burst'].setdefault(node,t)
            if ok:
                out['burst_strong'].setdefault(node,t)
    return out


def test_v2():
    b=report_bounds()
    assert [x['min_fp'] for x in b.values()]==[706,641,116,366]
    ch={'C':{1,2},'D':{3,4},'W':{4},'G':{2,5}}
    assert net_rules(ch)['omit_D_DW']=={1,2,5}
    comps=[({1,2},{1,2},{'a':1,'b':1})]
    assert confirmed_components(ch,comps,{1})['two_of_three']=={1,2,4,5}
    assert stratified_cost(ch,{k:1 for k in range(1,6)},{1,4},0)[2]==0
    events=[(t,'s',str(t),1,2,True,t==3) for t in (0,1,2,3,901)]
    a=files_after_alert({'s':0},events)
    assert a['burst']=={'1':3,'2':3,'3':3} and a['burst_strong']=={'3':3}
    assert files_after_alert({},events)['linked']=={}
    print('9E v2 tests passed. Conditional bounds from report summaries:')
    for name,row in b.items():
        print(name,row)


if __name__=='__main__':
    test()
    paper_arithmetic()
    test_v2()
