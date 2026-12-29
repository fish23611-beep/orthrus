"""Exact TC6 review costs from frozen orders. Python >=3.9, NumPy. All rates are fractions.
Example: python review_tc6.py manifest.csv out_dir  |  python review_tc6.py --self-test
Manifest: method,track,dataset,seed,path. Per cell either ordered NPZ (v1 format)
or JSON from summarize(). Lower and upper scenario bounds are coordinatewise.
Only distinct canonical nodes. Metadata sizes refer to the full, common GT.
"""
import argparse,csv,itertools,json,math,tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
FIXED = (0,1,5,10,20,30,50,100,200,500,1000,5000,10000,100000)
GOALS=(30,45,48,50,54,55,60)
def summarize(key,truth,subject,mask,names,sizes,nsubject,ordered=False):
    x,y,s,m=map(np.asarray,(key,truth,subject,mask))
    n=len(x)
    if x.ndim!=1 or x.dtype.kind not in 'ifub' or not np.isfinite(x).all():raise ValueError('key')
    if any(a.shape!=(n,) or a.dtype.kind not in 'biu' for a in (y,s,m)):raise ValueError('integer node vectors')
    if np.any((y!=0)&(y!=1)) or np.any((s!=0)&(s!=1)):raise ValueError('binary flags')
    names=list(map(str,names));sizes=list(map(int,sizes));nsubject=list(map(int,nsubject))
    if len(set(names))!=len(names) or not 1<=len(names)<=12 or len(names)!=len(sizes) or len(names)!=len(nsubject):raise ValueError('metadata')
    if np.any(m<0) or np.any(m>=(1<<len(names))) or np.any((m!=0)&(y==0)):raise ValueError('membership')
    p=np.flatnonzero(y)
    if ordered:
        if np.any(x[1:]<x[:-1]):raise ValueError('block order')
        left=np.searchsorted(x,x[p])
        right=np.searchsorted(x,x[p],side='right')
    else:
        cuts,idx=np.unique(x[p],return_inverse=True)
        def above(side):
            hist=np.zeros(len(cuts)+1,np.int64)
            for j in range(0,n,262144):
                t=np.searchsorted(cuts,x[j:j+262144],side=side)
                hist+=np.bincount(t,minlength=len(hist))
            return (n-np.cumsum(hist))[idx]
        left,right=above('left'),above('right')
        if len(p):
            prior=np.zeros(len(cuts),np.int64); off=np.zeros(len(p),np.int64)
            for j in range(0,n,262144):
                z=x[j:j+262144]
                i=np.searchsorted(cuts,z)
                ok=i<len(cuts)
                ok[ok]=z[ok]==cuts[i[ok]]
                lo,hi=np.searchsorted(p,[j,j+len(z)])
                if hi>lo:
                    ix=idx[lo:hi]
                    eqpos=np.flatnonzero(ok)
                    group=i[eqpos]
                    sel=np.unique(ix)
                    for a in sel:
                        loc=np.flatnonzero(ix==a)+lo
                        off[loc]=prior[a]+np.searchsorted(eqpos[group==a],p[loc]-j)
                prior+=np.bincount(i[ok],minlength=len(cuts))
    pos=p if ordered else left+off if len(p) else p
    records=sorted([int(a),int(b),int(k),int(m[u]),int(s[u])] for a,b,k,u in zip(left,right,pos,p))
    return dict(n=n,names=names,sizes=sizes,nsubject=nsubject,positive=records)
def cell(z):
    ordered='block' in z
    return summarize(z['block' if ordered else 'score'],*[z[k] for k in ('truth','subject','mask','names','sizes','nsubject')],ordered=ordered)
def target(rows,k):
    if len(rows)<k:return None
    a,b,j,_,_=rows[k-1]
    return (a,b,sum(v[0]==a for v in rows),k-sum(v[0]<a for v in rows),j+1)
def bounds(t):
    if t is None:return (None,None,None)
    a,b,g,h,j=t
    return a+h,j,b-g+h
def chance(t,K):
    if t is None:return 0.
    a,b,g,h,j=t
    if K<a+h:return 0.
    if K>=b-g+h:return 1.
    d=K-a
    den=math.comb(b-a,g)
    bad=sum(math.comb(d,i)*math.comb(b-a-d,g-i) for i in range(h))
    return (den-bad)/den
def prep(c):
    n=int(c['n']);p=c['positive']
    if n<0 or len(p)!=len(set(x[2] for x in p)) or p!=sorted(p):raise ValueError('positive order')
    r=[];prev=-1;last=None
    for a,b,j,m,s in p:
        if not 0<=a<=j<b<=n or m<0 or m>=1<<len(c['names']) or s not in (0,1):raise ValueError('block')
        if (a,b)!=last:
            if a<prev:raise ValueError('overlap')
            prev=b;last=(a,b)
    groups=[(a,b,len(list(g))) for (a,b),g in itertools.groupby(p,lambda x:(x[0],x[1]))]
    for i,name in enumerate(c['names']):
        ix=[v for v in p if v[3]&(1<<i)];sx=[v for v in ix if v[4]]
        size,ns=c['sizes'][i],c['nsubject'][i]
        if size<1 or not 0<=len(sx)<=ns<=size or len(ix)-len(sx)>size-ns:raise ValueError('GT counts')
        r.append(dict(scenario=name,gt=size,gt_subject=ns,found=len(ix),shared_hits=sum(v[3].bit_count()>1 for v in ix) if hasattr(int,'bit_count') else sum(bin(v[3]).count('1')>1 for v in ix),
                      SC=target(ix,1),SC3=target(ix,3),Subject=target(sx,1)))
    return (n,[v[2]+1 for v in p],groups,r)
def rate(rows,field,K,mode):
    if not rows:return None
    if mode=='expected':return math.fsum(chance(r[field],K) for r in rows)/len(rows)
    idx={'possible':0,'stored':1,'guaranteed':2}[mode]
    return sum(r[field] is not None and bounds(r[field])[idx]<=K for r in rows)/len(rows)
def metrics(cells,K,mode):
    rows=[r for c in cells for r in c[3]]
    checked=sum(min(K,c[0]) for c in cells)
    if mode=='stored':tp=sum(j<=K for c in cells for j in c[1])
    else:
        def count(a,b,g):
            if K<=a:return 0
            if K>=b:return g
            return {'possible':min(g,K-a),'expected':g*(K-a)/(b-a),'guaranteed':max(0,g+K-b)}[mode]
        tp=math.fsum(count(*v) for c in cells for v in c[2])
    tri=[r for r in rows if r['gt']>=3];sub=[r for r in rows if r['gt_subject']>0]
    return dict(K=K,SC=rate(rows,'SC',K,mode),SC3=rate(tri,'SC3',K,mode),SC3_den=len(tri),
                Subject_SC=rate(sub,'Subject',K,mode),Subject_den=len(sub),
                checked=checked,checked_per_cell=checked/len(cells),TP=tp,FP=checked-tp,
                TP_per_cell=tp/len(cells),precision=tp/checked if checked else None)
def inverse(cells,mode,goal):
    ts=[r['SC'] for c in cells for r in c[3] if r['SC'] is not None]
    if len(ts)<goal:return None
    if mode!='expected':
        i={'possible':0,'stored':1,'guaranteed':2}[mode]
        return sorted(bounds(t)[i] for t in ts)[goal-1]
    if len(ts)==goal:return max(bounds(t)[2] for t in ts)
    lo=0;hi=max(bounds(t)[2] for t in ts)
    from fractions import Fraction
    def enough(k):
        total=Fraction(0)
        for a,b,g,h,j in ts:
            if k<=a:continue
            if k>b-g:total+=1
            else:total+=1-Fraction(math.comb(b-k,g),math.comb(b-a,g))
        return total>=goal
    while lo<hi:
        mid=(lo+hi)//2
        if enough(mid):hi=mid
        else:lo=mid+1
    return hi
def dump(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
        for r in rows:w.writerow({k:('NA' if v is None else v) for k,v in r.items()})
def paired(summary, out):
    result=[]
    for track,grp in summary.items():
        reference=next((m for m in ('11_k8','CausaLite') if m in grp),None)
        if not reference:continue
        base=grp[reference]
        def available(mapping):
            return {(d,s,r['scenario']):r['SC'] for (d,s),c in mapping.items() for r in c[3] if r['SC'] is not None}
        left=available(base)
        for method,other in grp.items():
            if reference==method:continue
            if set(base)!=set(other):raise ValueError('different dataset or seed keys')
            right=available(other)
            joint=set(left)&set(right)
            for label,ix in [('stored',1),('guaranteed',2)]:
                for name,data,ranks in [(reference,base,left),(method,other,right)]:
                    k=max((bounds(ranks[key])[ix] for key in joint),default=None)
                    m=metrics(list(data.values()),k,label) if k is not None else {}
                    result.append(dict(track=track,reference=reference,comparator=method,method=name,mode=label,
                      common=len(joint),reference_only=len(left)-len(joint),comparator_only=len(right)-len(joint),
                      neither=60-len(set(left)|set(right)),K_all_common=k,
                      checked_per_seed=m['checked']/5 if m else None,all_SC_at_K=m.get('SC')))
    if result:dump(out/'pair_cost.csv',result)

def run(manifest,out):
    manifest,out=Path(manifest),Path(out)
    g=defaultdict(dict)
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=(row['dataset'],row['seed']);grp=g[row['method'],row['track']]
            if key in grp:raise ValueError('duplicate cell')
            grp[key]=manifest.parent/row['path']
    if not g:raise ValueError('empty manifest')
    out.mkdir(parents=True,exist_ok=True)
    detail=[];points=[];cost=[];perseed=[];canonical=None;summary=defaultdict(dict)
    for (method,track),paths in sorted(g.items()):
        seeds=sorted({k[1] for k in paths});ds=sorted({k[0] for k in paths})
        if len(seeds)!=5 or len(ds)!=6 or len(paths)!=30:raise ValueError((method,track,'provide 30 cells per complete track'))
        head=dict(method=method,track=track);scores={}
        for (d,s),path in sorted(paths.items()):
            if path.suffix=='.json':c=json.loads(path.read_text())
            else:
                with np.load(path,allow_pickle=False) as z:c=cell(z)
            cc=prep(c);scores[d,s]=cc
            for r in cc[3]:
                rec=dict(**head,dataset=d,seed=s,N=cc[0],**{k:r[k] for k in ('scenario','gt','gt_subject','found','shared_hits')})
                for f in ('SC','SC3','Subject'):
                    for label,v in zip(('min','stored','max'),bounds(r[f])):rec[f+'_'+label]=v
                detail.append(rec)
        summary[track][method]=scores
        cells=list(scores.values())
        end=max(c[0] for c in cells)
        knots={x for c in cells for r in c[3] for f in ('SC','SC3','Subject') for x in bounds(r[f]) if x is not None}
        grid=sorted(set(FIXED)|knots|{end})
        for s in seeds:
            subset=[scores[d,s] for d in ds]
            sign=sorted((d,r['scenario'],r['gt'],r['gt_subject']) for d in ds for r in scores[d,s][3])
            if canonical is None:canonical=sign
            if len(sign)!=12 or sign!=canonical:raise ValueError((method,track,s,'inconsistent scenarios'))
            for mode in ('stored','guaranteed','possible','expected'):
                for goal in (6,9,10,11,12):
                    k=inverse(subset,mode,goal)
                    perseed.append(dict(**head,mode=mode,seed=s,goal=goal,K=k,checked=sum(min(k,c[0]) for c in subset) if k is not None else None))
        for mode in ('stored','guaranteed','possible','expected'):
            for K in grid:points.append(dict(**head,mode=mode,**metrics(cells,K,mode)))
            for goal in GOALS:
                k=inverse(cells,mode,goal)
                m=metrics(cells,k,mode) if k is not None else {}
                cost.append(dict(**head,mode=mode,goal=goal,coverage=goal/60,K=k,achieved=m.get('SC'),
                                 checked=m.get('checked'),checked_per_seed=m['checked']/5 if m else None,
                                 TP=m.get('TP'),FP=m.get('FP'),FP_per_seed=m['FP']/5 if m else None))
    for file,rows in [('ranks',detail),('curves',points),('inverse',cost),('seed_cost',perseed)]:dump(out/(file+'.csv'),rows)
    paired(summary,out)
def test():
    for n in range(1,9):
        for g in range(1,n+1):
            ix=list(itertools.combinations(range(n),g))
            for h in range(1,min(3,g)+1):
                t=(0,n,g,h,h)
                for K in range(n+1):
                    assert abs(chance(t,K)-sum(a[h-1]<K for a in ix)/len(ix))<1e-12
    rng=np.random.default_rng(421)
    for n in (0,1,2,100,300001):
        key=rng.integers(-3,6,n);y=(rng.random(n)<.0003).astype(int);s=y.copy();m=y*3
        sort=np.argsort(-key,kind='stable')
        args=(['A','B'],[1000]*2,[1000]*2)
        a=summarize(key,y,s,m,*args)
        assert a==summarize(-key[sort],y[sort],s[sort],m[sort],*args,ordered=True)
    z=np.zeros(10,dtype=int);y=z.copy();y[:4]=1
    c=prep(summarize(z,y,y,3*y,['A','B'],[4,4],[4,4]))
    assert bounds(c[3][0]['SC'])==(1,1,7)
    assert bounds(c[3][1]['SC3'])==(3,3,9)
    assert inverse([c],'expected',2)==7
    assert metrics([c],5,'expected')['TP']==2
    assert metrics([c],5,'guaranteed')['TP']==0
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);rows=[]
        for n in (0,10):
            info=summarize(z[:n],y[:n],y[:n],3*y[:n],['A','B'],[4,4],[4,4])
            (p/f'{n}.json').write_text(json.dumps(info))
            for d in range(6):
                for j in range(5):rows.append(dict(method=('11_k8' if n else 'toy0'),track='queue',dataset=d,seed=j,path=f'{n}.json'))
        dump(p/'manifest.csv',rows);run(p/'manifest.csv',p/'out')
        with (p/'out/inverse.csv').open() as f:rr=list(csv.DictReader(f))
        assert all(r['K']=='NA' for r in rr if r['method']=='toy0')
        assert next(r['K'] for r in rr if r['method']=='11_k8' and r['goal']=='60' and r['mode']=='expected')=='7'
        with (p/'out/pair_cost.csv').open() as f:
            assert all(a['common']=='0' and a['reference_only']=='60' and a['K_all_common']=='NA' for a in csv.DictReader(f))
        rows += [dict(a,method='copy') for a in rows if a['method']=='11_k8']
        dump(p/'manifest.csv',rows);run(p/'manifest.csv',p/'out')
        with (p/'out/pair_cost.csv').open() as f:
            z=[a for a in csv.DictReader(f) if a['comparator']=='copy' and a['mode']=='guaranteed']
            assert len(z)==2 and all(a['common']=='60' and a['K_all_common']=='7' and float(a['checked_per_seed'])==42 for a in z)
    print('OK: exact tie probabilities, ordered vs unsorted, chunking, overlapping GT, empty queues, 60-opportunity inverse')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('manifest',nargs='?');ap.add_argument('out',nargs='?')
    a=ap.parse_args()
    if a.self_test:test()
    elif a.manifest and a.out:run(a.manifest,a.out)
    else:ap.error('manifest.csv out_dir or --self-test')
