"""Python 3.9+, NumPy. Input rows are prefiltered by the original TC6 role predicate."""
import math
import numpy as np

def atomic(actor, peer, cat, q):
    """Return actor -> (peak, second template peak). One COMPLETE window per call."""
    a,p,c,s = (np.asarray(v,dtype=d) for v,d in
               zip((actor,peer,cat,q),(np.int64,np.int64,np.int64,np.float64)))
    valid = (a != p) & (a >= 0) & (p >= 0) & np.isfinite(s) & (s > 0)
    a,p,c,s = (x[valid] for x in (a,p,c,s))
    if not len(a):
        return {}
    ix = np.lexsort((-s,a))
    a,p,c,s = (x[ix] for x in (a,p,c,s))
    first = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    group = np.cumsum(np.r_[True,a[1:] != a[:-1]]) - 1
    known = np.flatnonzero(c >= 0)
    second = np.full(len(first), -np.inf)
    if known.size:
        g = group[known]
        lead = known[np.flatnonzero(np.r_[True,g[1:] != g[:-1]])]
        rep = np.zeros(len(first),dtype=np.int64)
        rep[group[lead]] = lead
        j = rep[g]
        other = known[(c[known] != c[j]) & (p[known] != p[j])]
        np.maximum.at(second,group[other],s[other])
    return dict(zip(a[first].tolist(),zip(s[first].tolist(),second.tolist())))

class Pairs:
    def __init__(self):
        self.last = None
        self.prev = {}

    def step(self,segment,bucket,cur,tw):
        now = {}
        if self.last == (segment, int(bucket)-1):
            for v in self.prev.keys() & cur.keys():
                x,u = self.prev[v]
                y,w = cur[v]
                now['T0',v] = min(x,y)
                if max(x,y) < tw:
                    continue
                if min(x,y) >= tw:
                    now['T1',v] = min(x,y)
                if min(u,w) > 0:
                    now['T2',v] = min(u,w)
                if min(x,y) > 0:
                    now['T3',v] = math.sqrt(x*y)
        self.last = segment, int(bucket)
        self.prev = cur
        return now

class Cal:
    def __init__(self):
        self.by_node = {}

    def add(self, scores):
        for key,x in scores.items():
            if math.isfinite(x):
                self.by_node[key] = max(x,self.by_node.get(key,-math.inf))

    def finish(self,tw_deploy):
        th,counts = {},{}
        for (k,_),x in self.by_node.items():
            floor = tw_deploy if k in ('T1','T2','T3') else 0.0
            th[k] = max(th.get(k,floor),x)
            counts[k] = counts.get(k,0) + 1
        return th,counts

def emit(scores, threshold, close_ns, book):
    for (k,v),score in scores.items():
        if score > threshold.get(k,math.inf):
            dst = book.setdefault(k,{})
            dst[v] = min(close_ns,dst.get(v,close_ns))

def earliest(*maps):
    result = {}
    for m in maps:
        for v,t in m.items():
            result[v] = min(t,result.get(v,t))
    return result

def delta(base, new, gt):
    added, lost = new.keys()-base.keys(), base.keys()-new.keys()
    return dict(add_tp=len(added & gt),add_fp=len(added-gt),
                lost_tp=len(lost & gt),lost_fp=len(lost-gt),
                later=sum(new[v]>base[v] for v in base.keys() & new.keys()))

def fit_context(rows):
    first, repeated = {}, set()
    for key,bucket in rows:
        if key is not None and key not in repeated:
            if first.setdefault(key,bucket) != bucket:
                repeated.add(key)
                del first[key]
    return repeated

def familiar(winners, repeated):
    return bool(winners) and all(k is not None and k in repeated for k in winners)

def adjust(co,net,seen,ratio):
    co = np.asarray(co)
    out = co.copy()
    m = np.asarray(net,bool) & np.asarray(seen,bool) & np.isfinite(ratio)
    out[m] = co[m]*np.clip(np.asarray(ratio)[m],0.,1.)
    return out

class OOF:
    def __init__(self,n,dtype=np.float64):
        self.c = np.zeros(n,dtype=dtype)
        self.n = np.zeros(n,dtype=dtype)
        self.tau = 0.

    def add(self,pos,co,co_n,si):
        np.maximum.at(self.c,pos,np.maximum(co,si))
        np.maximum.at(self.n,pos,np.maximum(co_n,si))
        if len(si):
            self.tau = max(self.tau,float(np.max(si)))

    def finish(self):
        def rank6(x):
            return float(np.partition(x,-6)[-6])
        return rank6(self.c),rank6(self.n),self.tau

def aux_r(node,peer,si_edge):
    stats = atomic(node,peer,peer,si_edge)
    return {('R',v):d for v,(_,d) in stats.items() if d>0}

def classify(co,co_n,si,cold,independent,second,tw,thresholds):
    h,n,tau = thresholds
    a = (co>h)&(co>0)
    b = cold & (si>tau) & (si>0)
    d = b & (independent | (second>=tw))
    return {'C':a|b, 'N_frz':((co_n>h)&(co_n>0))|b,
            'N_sym':((co_n>n)&(co_n>0))|b,'D':a|d}

def join(book):
    c=book.get('C',{})
    n=book.get('N_sym',{})
    configs = {k:book.get(k,{}) for k in ('C','N_frz','N_sym','D')}
    for k in ('T0','T1','T2','T3','R'):
        configs['C+'+k] = earliest(c,book.get(k,{}))
    configs['N_sym+T3'] = earliest(n,book.get('T3',{}))
    return configs

if __name__ == '__main__':
    ctx=fit_context([('x',3),('x',3),('y',3),('y',4),(None,4)])
    assert ctx=={'y'} and familiar(['y'],ctx) and not familiar(['y',None],ctx)
    assert not familiar([],ctx)
    m=atomic([1,1,1,1,2,2],[1,3,4,5,4,6],[1,2,2,3,7,7],[9,5,4,3,5,4])
    assert m=={1:(5.,3.),2:(5.,-math.inf)}
    p=Pairs()
    assert not p.step('a',0,m,2)
    z=p.step('a',1,m,2)
    assert z['T2',1]==3 and ('T2',2) not in z and z['T1',2]==5
    assert not p.step('b',2,m,2) and not p.step('b',4,m,2)
    assert p.step('b',5,{1:(1.,-math.inf)},2)=={('T0',1):1.,('T3',1):math.sqrt(5)}
    assert p.step('b',6,{1:(.5,-math.inf)},2)=={('T0',1):.5}
    assert aux_r([1,1,1],[2,2,3],[3.,2.,1.])=={('R',1):1.}
    c=Cal()
    c.add({('T0',1):.5, ('T3',1):1., ('R',2):1.})
    th,counts=c.finish(2.)
    assert th=={'T0':.5,'T3':2.,'R':1.}
    out={}
    emit({('T0',1):.5,('T2',1):6},th,20,out)
    assert not out
    emit({('T3',1):6},th,30,out)
    out['C']={1:40,2:40}
    out['N_sym']={2:40}
    cfg=join(out)
    assert len(cfg)==10 and cfg['N_sym+T3']=={1:30,2:40}
    o=OOF(7)
    ar=np.array
    co=ar([7.,6.,5.,4.,3.,2.,1.,1.5])
    cn=adjust(co,[1]*8,[1]+[0]*7,ar([.1]*8))
    o.add(ar([0,1,2,3,4,5,6,6]),co,cn,ar([0.]*7+[1.6]))
    assert o.finish()==(2.,1.6,1.6)
    masks=classify(ar([6.,0.,0.,3.]),ar([1.,0.,0.,3.]),ar([0.,7.,7.,0.]),
                   ar([0,1,1,0],bool),ar([0,0,1,0],bool),ar([0.,0.,0.,0.]),2.,(4.,2.,5.))
    assert masks['D'].tolist()==[True,False,True,False]
    assert masks['N_sym'].tolist()==[False,True,True,True]
    assert delta({1:2,2:3},{1:3,3:1},{1,3})==dict(add_tp=1,add_fp=0,lost_tp=0,lost_fp=1,later=1)
    print('Round 2C v2 self-test OK')
