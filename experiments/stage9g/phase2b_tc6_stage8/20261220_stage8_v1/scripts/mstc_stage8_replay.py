"""Python 3.9+. Audit Stage-7 probe_30.csv or a pasted report containing it.
python mstc_stage8_replay.py probe_30.csv --out MSTC_Stage8_audit30.csv
For node-level replay import replay_masks, passing the Stage-7 masks, no labels.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path


def replay_masks(s, h, filtered, g2, raw_a, keys, k=20):
    """All arrays in one TEST universe. filtered is S_plus_HmS_filter_valH_max.
    Stable keys already canonicalized (type:uuid). Equal A scores use key order.
    Raw budget applies to the whole pool *before* union; do not refill duplicates.
    """
    import numpy as np
    s,h,filtered,g2 = [np.asarray(x,bool) for x in (s,h,filtered,g2)]
    a = np.asarray(raw_a,float)
    if a.ndim!=1 or any(x.shape!=a.shape for x in (s,h,filtered,g2)) or len(keys)!=len(a):
        raise ValueError("unaligned node vectors")
    if (s & ~filtered).any() or (filtered & ~h).any() or not np.isfinite(a[g2]).all():
        raise ValueError("expected S subset filtered subset H and finite candidate scores")
    base = filtered if s.any() else h
    ids = np.flatnonzero(g2)
    tie_keys = np.asarray([str(keys[i]) for i in ids],dtype=str)
    if len(set(tie_keys))!=len(ids):
        raise ValueError("duplicate candidate keys")
    picked = ids[np.lexsort((tie_keys, -a[ids]))[:k]]
    top = np.zeros_like(h)
    top[picked] = True
    return base.copy(), top, base | top


def worst_new(expected, tie, k=20):
    """Lower bound for any ordering of the boundary tie, given expected new hits.
    m slots in a tie of size d, j new GTs in the tie, b sure new GTs above it.
    E = b + m*j/d. Minimum possible hit count = b + max(0, m+j-d).
    """
    d=int(tie)
    if not 1 <= d or d!=tie:
        raise ValueError("expected the complete size of boundary tie")
    values=[]
    for m in range(1,min(k,d)+1):
        for j in range(d+1):
            b=round(expected-m*j/d)
            if 0<=b<=k-m and abs(b+m*j/d-expected)<1e-5:
                values.append(b+max(0,m+j-d))
    if not values:
        raise ValueError("inconsistent expected count / tie size")
    return min(values)


def mcc(t,f,n,p):
    d=(t+f)*(n-t-f)*p*(n-p)
    return (n*t-p*(t+f))/math.sqrt(d) if d else 0.


def number(r,k):
    x=float(r[k])
    if not x.is_integer():
        raise ValueError(k)
    return int(x)


def audit(src, dest):
    content=Path(src).read_text(encoding='utf-8-sig').splitlines()
    first=next(i for i,line in enumerate(content) if line.startswith('row_type,experiment,'))
    rows=csv.DictReader(content[first:])
    by={}
    for row in rows:
        if row['row_type']!='cell':
            continue
        key=(row['dataset'],int(row['seed']),row['pool_or_budget'],row['score_name'])
        if key in by:
            raise ValueError('duplicate cell')
        by[key]=row
    output=[]
    for ds,seed in sorted(set(k[:2] for k in by)):
        def pick(pool,name):
            return by[ds,seed,pool,name]
        s,h=pick('ref_6c','S'),pick('ref_6c','H')
        n,p=number(s,'eval_universe'),number(s,'n_gt_active')
        use=bool(number(s,'TP')+number(s,'FP'))
        data=dict(dataset=ds,seed=seed,N=n,GT=p,S_nonempty=int(use))
        for name in ('H','ZA','F','ZB','F_log'):
            v=pick('S_plus_HmS_filter_valH_max',name) if use and name!='H' else h
            t,f=number(v,'TP'),number(v,'FP')
            assert t+number(v,'FN')==p and t+f+number(v,'FN')+number(v,'TN')==n
            value=mcc(t,f,n,p)
            assert abs(value-float(v['MCC']))<1e-6
            data.update({name+'_TP':t,name+'_FP':f,name+'_MCC':value,
                         name+'_scenarios':number(v,'n_scenarios_detected')})
        r=pick('cand_g2','A')
        assert number(r,'pool_size')>=20
        e,d=float(r['new20']),number(r,'tie20')
        assert 0<=e<=float(r['tp20'])<=20
        low=worst_new(e,d)
        t,f=data['ZA_TP'],data['ZA_FP']
        data.update(A_top20_expected_TP=float(r['tp20']),A_top20_tie=d,
                    new20_expected=e,new20_lower=low,union_TP_lower=t+low,
                    union_FP_upper=f+20-low,union_MCC_lower=mcc(t+low,f+20-low,n,p))
        output.append(data)
    assert len(output)==30 and all(sum(v['seed']==i for v in output)==6 for i in range(5))
    with open(dest,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    def total(key):
        return sum(v[key] for v in output)
    for name in ('H','ZA','F','ZB','F_log'):
        ms=[statistics.mean(v[name+'_MCC'] for v in output if v['seed']==i) for i in range(5)]
        print(name,*(total(name+'_'+m) for m in ('TP','FP','scenarios')),
              round(statistics.mean(ms),8),round(statistics.stdev(ms),8))
    print('G2 + ZA bounds (not measurements):',total('new20_lower'),total('union_TP_lower'),
          total('union_FP_upper'),round(total('union_MCC_lower')/30,8))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('probe')
    ap.add_argument('--out',default='MSTC_Stage8_audit30.csv')
    args=ap.parse_args()
    audit(args.probe,args.out)
