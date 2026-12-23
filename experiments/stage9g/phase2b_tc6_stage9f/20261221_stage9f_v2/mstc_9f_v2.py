"""9F v2: small-pool streaming decisions and separate oracle diagnostics.
No third-party dependencies. Use one instance per dataset/seed.
"""
from itertools import groupby
from math import isfinite
from collections import defaultdict


def finite(x):
    x = float(x)
    if not isfinite(x):
        raise ValueError("nonfinite score")
    return x


def ordered(values, k):
    data = sorted((finite(x) for x in values), reverse=True)
    return data[k-1] if len(data) >= k else None


def within(values):
    """Return score/peak and negative competition rank. Ties are unsplit."""
    if not values:
        return {}, {}
    peak = max(max(values.values()), 0.0)
    ratio = {v: max(x, 0.0) / peak if peak > 0 else 0.0 for v,x in values.items()}
    rank, start = {}, 1
    get = values.__getitem__
    for _, nodes in groupby(sorted(values, key=get, reverse=True), get):
        group = list(nodes)
        for v in group:
            rank[v] = -start
        start += len(group)
    return ratio, rank


def rules(tau_high_A, val=None):
    """val maps each score name to a reusable sequence of VAL node peaks."""
    tau = finite(tau_high_A)
    if tau <= 0:
        raise ValueError("expected positive tau_high_A")
    val = {s:list(xs) for s,xs in (val or {}).items()}
    tests = {'all': ('all',1,False)}
    for s in ('a','A'):
        for c in (.75,1.0):
            tests['%s_abs_%g'%(s,c)] = (s,c*tau,True)
    for s in ('a','R'):
        for rho in (.70,.85):
            tests['%s_rel_%g'%(s,rho)] = (s+'_rel',rho,False)
        for m in (2,3):
            tests['%s_top%d'%(s,m)] = (s+'_rank',-m,False)
    for s in ('a','A','R'):
        if s in val:
            for k in (1,2,5):
                tests['%s_val%d'%(s,k)] = (s,ordered(val[s],k),True)
    return tests


class Replay:
    """Pass closed-component snapshots in timestamp order. Supply each whole
    current eligible C pool, not only nodes changed since the last snapshot.
    base_times is merged at the end without affecting eligibility.
    """
    def __init__(self,tau_high_A,val=None):
        self.tau = finite(tau_high_A)
        self.tests = rules(tau_high_A,val)
        self.joint = {
            'abs075_and_Rrel85': (('a', 0.75 * self.tau, True), ('R_rel', 0.85, False)),
            'abs075_and_Rtop2': (('a', 0.75 * self.tau, True), ('R_rank', -2, False)),
        }
        all_rules = list(self.tests) + list(self.joint)
        self.first = {(p,r):{} for p in ('C','peer') for r in all_rules}
        self.peak = defaultdict(dict)
        self.last = None
        self.pool_size = []
        self.top_overflow = defaultdict(int)

    def add(self, t, rows):
        """rows: {canonical_node: (a_v,A,R_activity05,peer_ok)} at time t."""
        if self.last is not None and t<self.last:
            raise ValueError("out-of-order window")
        self.last = t
        all_ids = list(rows)
        if all_ids:
            f = {s:{v:finite(rows[v][j]) for v in all_ids} for j,s in enumerate(('a','A','R'))}
            for s in ('a','R'):
                f[s+'_rel'],f[s+'_rank'] = within(f[s])
            f['all'] = dict.fromkeys(all_ids,1)
        else:
            f = {}
        for pool in ('C','peer'):
            ids = all_ids if pool=='C' else [v for v in all_ids if rows[v][3]]
            self.pool_size.append((pool,len(ids)))
            if not ids:
                continue
            for s,vals in f.items():
                peak = self.peak[pool,s]
                for v in ids:
                    x = vals[v]
                    if v not in peak or x>peak[v]:
                        peak[v] = x
            for rule,(s,cut,strict) in self.tests.items():
                selected = self.first[pool,rule]
                vals = f[s]
                count = 0
                for v in ids:
                    x = vals[v]
                    if cut is None or (x>cut if strict else x>=cut):
                        selected.setdefault(v,t)
                        count += 1
                if s.endswith('_rank') and count > -cut:
                    self.top_overflow[pool,rule] += 1
            for rule,clauses in self.joint.items():
                selected = self.first[pool,rule]
                count = 0
                for v in ids:
                    if all(cut is None or (f[s][v]>cut if strict else f[s][v]>=cut)
                           for s,cut,strict in clauses):
                        selected.setdefault(v,t)
                        count += 1
                rank_cuts = [-cut for s,cut,_ in clauses if s.endswith('_rank') and cut is not None]
                if rank_cuts and count > min(rank_cuts):
                    self.top_overflow[pool,rule] += 1

    def predictions(self,base_times):
        """Yield ((pool,rule),{node:first_time}). Missing VAL cut uses full pool."""
        yield ('B','base'),dict(base_times)
        for key,ts in self.first.items():
            out = dict(base_times)
            for v,t in ts.items():
                out[v] = min(t,out.get(v,t))
            yield key,out


def cell(base,peak,gt,old=None,scenes=()):
    """Oracle input. Each supplied scene is a collection of GT keys to cover.
    old=None counts any TP, otherwise count retained old TP identities only.
    """
    y=set(gt)
    return (set(base),dict(peak),y,y if old is None else y & set(old),
            [set(x)&y for x in scenes])


def prefixes(data,cap=None):
    """Return (kept, FP, inclusive_cut), including B alone (cut=None).
    Requiring all supplied scenes works since all prefixes are nested.
    """
    b,score,gt,old,scenes=data
    fp,hit=len(b-gt),len(b&old)
    if cap is not None and fp>cap:
        return
    missing=[g for g in scenes if b.isdisjoint(g)]
    if not missing:
        yield hit,fp,None
    def key(v):
        return finite(score[v])
    for x,nodes in groupby(sorted(set(score)-b,key=key,reverse=True),key):
        nodes=set(nodes)
        fp+=len(nodes-gt)
        if cap is not None and fp>cap:
            break
        hit+=len(nodes&old)
        missing=[g for g in missing if nodes.isdisjoint(g)]
        if not missing:
            yield hit,fp,x


def best(cells,target,cap=None):
    """Independent per-seed oracle. Lexicographic objectives: total FP then max FP.
    Returns (total FP, worst FP, per-seed list of prefix rows) or None.
    cap limits total cell FP including B.
    """
    dp={0:(0,0,[])}
    for data in cells:
        cheapest={}
        for row in prefixes(data,cap):
            cheapest.setdefault(min(target,row[0]),row)
        nxt={}
        for k,(total,worst,path) in dp.items():
            for j,row in cheapest.items():
                state=min(k+j,target)
                cand=(total+row[1],max(worst,row[1]),path+[row])
                if state not in nxt or cand[:2]<nxt[state][:2]:
                    nxt[state]=cand
        dp=nxt
    return dp.get(target)


def shared(cells,target,cap=None):
    """One shared inclusive threshold; select earliest feasible complete tie.
    Output (total FP, max FP, inclusive_cut, per-seed list of (kept,FP)).
    """
    cells=list(cells)
    hit,fp,missing,events=[],[],[],[]
    for i,(base,peak,y,old,scenes) in enumerate(cells):
        hit.append(len(base&old))
        fp.append(len(base-y))
        missing.append([g for g in scenes if g.isdisjoint(base)])
        events.extend((finite(peak[v]),i,v) for v in set(peak)-base)
    def done():
        return sum(hit)>=target and not any(missing)
    def result(cut):
        return sum(fp),max(fp,default=0),cut,list(zip(hit,fp))
    if cap is not None and any(x>cap for x in fp):
        return None
    if done():
        return result(None)
    for cut,group in groupby(sorted(events,key=lambda x:x[0],reverse=True),lambda x:x[0]):
        for _,i,v in group:
            hit[i]+=int(v in cells[i][3])
            fp[i]+=int(v not in cells[i][2])
            missing[i]=[g for g in missing[i] if v not in g]
        if cap is not None and any(x>cap for x in fp):
            return None
        if done():
            return result(cut)
    return None


def test():
    z=Replay(4,{'a':[3,2]})
    z.add(1,{1:(3,5,6,True),2:(2,2,5,True),3:(2,6,2,False)})
    z.add(2,{2:(3,4,6,True),4:(5,6,2,True)})
    out=dict(z.predictions({1:5,5:0}))
    assert z.top_overflow['C','a_top2']==1
    assert out['C','a_val5']==out['C','all']
    assert out['C','a_abs_0.75']=={1:5,4:2,5:0}
    assert out['C','a_rel_0.85']=={1:1,4:2,5:0}
    assert z.peak['C','a_rel'][2]==2/3
    a=cell({1},{2:9,3:9,4:8},{1,2,4},{1,2},[{4}])
    assert best([a],2)[:2]==(1,1)
    assert shared([a],2,0) is None
    assert best([a],2)[2][0][2]==8
    b=cell(set(),{1:2,2:1},{1})
    c=cell(set(),{1:.5},{1})
    assert best([b,c],2)[:2]==(0,0) and shared([b,c],2)[:2]==(1,1)

    # 1) within() with negative values (mixed & all-negative)
    r_mix, rk_mix = within({1: 4.0, 2: -2.0, 3: 0.0})
    assert r_mix == {1: 1.0, 2: 0.0, 3: 0.0}
    assert rk_mix == {1: -1, 3: -2, 2: -3}
    r_neg, rk_neg = within({1: -1.0, 2: -3.0, 3: -3.0})
    assert r_neg == {1: 0.0, 2: 0.0, 3: 0.0}
    assert rk_neg == {1: -1, 2: -2, 3: -2}

    # 2) Replay.add() peer non-renormalization (strict peer <= C) & 3) joint rules
    z2 = Replay(4.0)  # 0.75 * tau = 3.0
    z2.add(1, {
        1: (10.0, 10.0, 10.0, False),
        2: (3.5, 4.0, 8.5, True),
        3: (3.0, 3.0, 9.0, True),
        4: (3.5, 3.5, -1.0, True),
    })
    assert z2.peak['peer', 'a_rel'][2] == 0.35
    assert z2.peak['peer', 'R_rel'][2] == 0.85
    assert z2.peak['peer', 'R_rel'][4] == 0.0
    assert z2.peak['peer', 'R_rank'][3] == -2
    assert z2.peak['peer', 'R_rank'][2] == -3
    out2 = dict(z2.predictions({}))
    assert out2['C', 'abs075_and_Rrel85'] == {1: 1, 2: 1}
    assert out2['peer', 'abs075_and_Rrel85'] == {2: 1}
    assert out2['C', 'abs075_and_Rtop2'] == {1: 1}
    assert out2['peer', 'abs075_and_Rtop2'] == {}
    # Tie overflow & rank >= -2 check on t=2
    z2.add(2, {
        5: (5.0, 5.0, 8.0, True),
        6: (4.0, 4.0, 6.0, True),
        7: (4.0, 4.0, 6.0, True),
    })
    out2b = dict(z2.predictions({}))
    assert out2b['C', 'abs075_and_Rtop2'] == {1: 1, 5: 2, 6: 2, 7: 2}
    assert out2b['peer', 'abs075_and_Rtop2'] == {5: 2, 6: 2, 7: 2}
    assert z2.top_overflow['C', 'abs075_and_Rtop2'] == 1
    assert z2.top_overflow['peer', 'abs075_and_Rtop2'] == 1
    for r in list(z2.tests) + list(z2.joint):
        assert set(out2b['peer', r]) <= set(out2b['C', r])
        for v, tp in out2b['peer', r].items():
            assert out2b['C', r][v] <= tp
    print('9F v2 tests passed')


if __name__=='__main__':
    test()
