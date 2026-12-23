"""Stage 9G CPU helper, Python 3.9+. Server adapter supplies native prefix data."""
from math import isfinite, log, sqrt, fsum
from itertools import groupby
from typing import NamedTuple
J0=log(100.)
BUDGETS=(0,30,60,100,150)
def mcc(n,g,t,f):
    n,g,t,f=map(int,(n,g,t,f))
    if not (0<=t<=g<=n and 0<=f<=n-g):
        raise ValueError("bad confusion matrix")
    k=t+f
    den=g*(n-g)*k*(n-k)
    return (n*t-g*k)/sqrt(den) if den else 0.

def merge(*maps):
    out={}
    for d in maps:
        for v,t in d.items():
            out[v]=min(t,out.get(v,t))
    return out

def diff(left,right,gt):
    x,y,z=set(left),set(right),set(gt)
    def count(s):
        return len(s & z),len(s-z)
    return dict(left_only=count(x-y),right_only=count(y-x),both=count(x & y))

def high(j):
    return j is not None and isfinite(j) and j>=J0

class Replay:
    """One cell, one base. Time units must match width (default seconds).
    Base maps keys to first actual alert times. Events in [start,end).
    No propagation from added nodes. Closed-window emissions only.
    """
    def __init__(self,base,tau_ev,tau_high_A,val_L_max,width=900):
        self.base=dict(base)
        self.ev,self.hi,self.lm,self.width=tau_ev,tau_high_A,val_L_max,width
        self.end=None
        if not (width>0 and isfinite(tau_ev) and isfinite(tau_high_A)):
            raise ValueError("bad time or threshold")
        self.paths={f"G1_{timing}_{level}{suffix}":{}
                    for timing in ("same","post")
                    for level in ("raw","x1","x15","x2","halfA")
                    for suffix in ("","_J")}
        for name in ("G2_multi","G2_multi_J","G2_A_high","G2_AJ_high",
                     "G3_A","G3_Ja","G3_L",
                     "G4_node","G4_mean","G4_pair","G4_pool"):
            self.paths[name]={}

    def window(self,start,end,rows,J,A,L,av,channels,wq1,components):
        """rows: (time,u,v,b,a_u,a_v). J,A,L,av are causal key maps.
        channels: node -> distinct raw 8A paths triggered to date.
        wq1: current qualifying nodes. components: iterable of
        (R3,actual_R4,actual_cut,{active_node:prefix_J}), pre-R4.
        """
        if not (0<end-start<=self.width) or (self.end is not None and start<self.end):
            raise ValueError("invalid window order")
        self.end=end
        def emit(name,v):
            if self.base.get(v,float("inf"))>end:
                self.paths[name].setdefault(v,end)
        for t,u,v,b,au,av2 in rows:
            if not start<=t<end:
                raise ValueError("edge outside window")
            if u==v or not isfinite(b) or b<=self.ev:
                continue
            for x,y,a in ((u,v,av2),(v,u,au)):
                anchor=self.base.get(x)
                if anchor is None or anchor>end:
                    continue
                for mode,ok in (("same",start<anchor<=end),("post",anchor<=t<anchor+self.width)):
                    if not ok:
                        continue
                    for level,cut in (("raw",None),("x1",self.ev),("x15",1.5*self.ev),
                                      ("x2",2*self.ev),("halfA",.5*self.hi)):
                        if cut is not None and not (a is not None and isfinite(a) and a>cut):
                            continue
                        name=f"G1_{mode}_{level}"
                        emit(name,y)
                        if high(J.get(y)):
                            emit(name+"_J",y)
        def above(d,v,c):
            z=d.get(v)
            return z is not None and isfinite(z) and z>c
        for v,paths in channels.items():
            n_paths=len(set(paths))
            if n_paths>=1:
                if above(A,v,self.hi):
                    emit("G2_A_high",v)
                if above(A,v,.75*self.hi) and high(J.get(v)):
                    emit("G2_AJ_high",v)
            if n_paths>=2:
                emit("G2_multi",v)
                if high(J.get(v)):
                    emit("G2_multi_J",v)
        for v in wq1:
            if above(A,v,.75*self.hi):
                emit("G3_A",v)
            if high(J.get(v)) and above(av,v,2*self.ev):
                emit("G3_Ja",v)
            if self.lm is not None and isfinite(self.lm) and self.lm>0 and above(L,v,.5*self.lm):
                emit("G3_L",v)
        for r3,r4,cut,jmap in components:
            if not (3<=len(jmap)<=6 and r4<=cut<r3):
                continue
            hits=[v for v,j in jmap.items() if high(j)]
            full=all(j is not None and isfinite(j) for j in jmap.values())
            avg=full and fsum(jmap.values())>=len(jmap)*J0
            for v in jmap:
                emit("G4_pool",v)
                if v in hits:
                    emit("G4_node",v)
                if len(hits)>=2:
                    emit("G4_pair",v)
                if avg:
                    emit("G4_mean",v)

    def results(self):
        rules=dict(self.paths)
        rules["G1_both_x1_J"]=merge(rules["G1_same_x1_J"],rules["G1_post_x1_J"])
        rules["combo14"]=merge(rules["G1_both_x1_J"],rules["G4_node"])
        rules["combo1234"]=merge(rules["combo14"],rules["G2_multi_J"],rules["G3_Ja"])
        rules["combo14_pair"]=merge(rules["G1_both_x1_J"],rules["G4_pair"])
        rules["combo1234_pair"]=merge(rules["combo14_pair"],rules["G2_multi_J"],rules["G3_Ja"])
        for name,extras in rules.items():
            yield name,merge(self.base,extras)

class Cell(NamedTuple):
    n:int
    gt:set
    base:set
    scenes:tuple  # sets of GT keys
    scores:dict   # node to max legal prefix score for ONE pool and ranking

class Point(NamedTuple):
    fp:int  # incremental FP
    tp:int  # incremental TP
    total_mcc:float  # sum of final cell MCCs; divide by number of cells
    scenes:int  # total hit scenes, not incremental
    cuts:tuple  # one inclusive cut per group, None = no additions

def curve(cells,cap=150):
    """All cells in one group share an inclusive cut. Ties not split."""
    rows=[]
    states=[]
    for i,c in enumerate(cells):
        b=set(c.base)
        hit=b & c.gt
        missed=[set(s)&c.gt for s in c.scenes if hit.isdisjoint(s)]
        states.append([int(c.n),len(c.gt),len(hit),len(b)-len(hit),missed,len(c.scenes)])
        for v,s in c.scores.items():
            if v not in b:
                if not isfinite(s):
                    raise ValueError("nonfinite score")
                rows.append((s,i,v))
    f=t=0
    def snap(cut):
        return Point(f,t,fsum(mcc(*st[:4]) for st in states),
                     sum(st[5]-len(st[4]) for st in states),(cut,))
    yield snap(None)
    rows.sort(key=lambda x:x[0],reverse=True)
    for cut,group in groupby(rows,key=lambda x:x[0]):
        for _,i,v in group:
            st=states[i]
            if v in cells[i].gt:
                t+=1
                st[2]+=1
                st[4]=[s for s in st[4] if v not in s]
            else:
                f+=1
                st[3]+=1
                if f>cap:
                    return
        yield snap(cut)

def budgets(curves,limits=BUDGETS,objective="tp"):
    """Exact multiple-choice DP. Materialize curves before reuse."""
    limits=tuple(limits)
    if not limits or min(limits)<0 or objective not in ("tp","mcc","scenes"):
        raise ValueError("bad objective/budget")
    def key(p):
        if objective=="tp":
            return p.tp,-p.fp,p.total_mcc,p.scenes
        if objective=="mcc":
            return p.total_mcc,p.tp,-p.fp,p.scenes
        return p.scenes,p.tp,-p.fp,p.total_mcc
    def put(d,p):
        if p.fp not in d or key(p)>key(d[p.fp]):
            d[p.fp]=p
    dp={0:Point(0,0,0.,0,())}
    cap=max(limits)
    for choices in curves:
        local={}
        for p in choices:
            if p.fp<=cap:
                put(local,p)
        nxt={}
        for a in dp.values():
            for b in local.values():
                if a.fp+b.fp<=cap:
                    put(nxt,Point(a.fp+b.fp,a.tp+b.tp,a.total_mcc+b.total_mcc,
                                  a.scenes+b.scenes,a.cuts+b.cuts))
        dp=nxt
    return {k:max((p for f,p in dp.items() if f<=k),key=key,default=None) for k in limits}

def selftest():
    r=Replay({"a":900,"later":2700},1,4,10)
    r.window(0,900,[(1,"a","b",2,0,2),(2,"b","c",3,2,2),
                    (3,"later","x",3,2,2),(4,"a","later",2,2,2)],
             {"b":6,"g2a":1.0,"g2aj":5.0,"g2b":5.0,"g2m":6.0,"g3n":5.0},
             {"g2a":4.1,"g2aj":3.1,"g2b":3.0,"g2eq":4.0,"g2empty":9.0},
             {},
             {"g3n":2.5},
             {"g2a":["C"],"g2aj":["W"],"g2b":["W"],"g2eq":["G"],"g2empty":[],"g2m":["C","G"]},
             ["g3n"],
             [(4,3,3.5,{"p":6,"q":7,"z":None,"w":1})])
    r.window(900,1800,[(900,"d","a",2,2,0),(901,"a","e",2,1,1)],{},{},{},{},{},[],[])
    r.window(1800,2700,[(1800,"a","f",3,4,4)],{},{},{},{},{},[],[])
    assert r.paths["G1_same_x1"]=={"b":900,"later":900}
    assert r.paths["G1_post_x1"]=={"d":1800}
    assert r.paths["G2_A_high"]=={"g2a":900}
    assert r.paths["G2_AJ_high"]=={"g2aj":900}
    assert r.paths["G2_multi"]=={"g2m":900} and r.paths["G2_multi_J"]=={"g2m":900}
    assert r.paths["G3_Ja"]=={"g3n":900}
    assert set(r.paths["G4_node"])=={"p","q"} and not r.paths["G4_mean"]
    assert len(r.paths["G4_pair"])==4
    res=dict(r.results())
    assert res["combo14"]["later"]==2700
    assert set(res["combo14_pair"])=={"a","later","b","p","q","z","w"}
    assert set(res["combo1234_pair"])=={"a","later","b","p","q","z","w","g2m","g3n"}
    a=Cell(100,{1,2},{1},({1},{2}),{2:9,3:9})
    b=Cell(100,{1},set(),({1},),{1:8})
    for mode in ("tp","mcc","scenes"):
        x=budgets([list(curve([a,b]))],(0,1),mode)
        assert x[0].tp==0 and x[1].tp==2 and x[1].scenes==3
        assert budgets([curve([a]),curve([b])],(0,),mode)[0].tp==1
    assert mcc(10,2,0,0)==mcc(10,2,2,8)==0 and mcc(10,2,2,0)==1
    print("9G self-tests passed")
if __name__=="__main__":
    selftest()
