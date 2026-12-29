"""Python 3.9+. No dependencies. Counts and sample SDs from ch3_paper.csv, 11_k8.
python check_k50.py
python check_k50.py --curves path/to/curves.csv --track queue_offline
"""
import argparse, csv, math
from pathlib import Path
ROWS=[
 ('THEIA_E3',383,163,7.056912,11.013628,10),
 ('CADETS_E3',123,19,5.458938,1.643168,15),
 ('CLEARSCOPE_E3',4,135,0.447214,10.723805,4),
 ('THEIA_E5',54,53,0.447214,12.581733,5),
 ('CADETS_E5',30,182,0.,4.560702,10),
 ('CLEARSCOPE_E5',40,141,0.,7.190271,10)]
K=50
def require(x,msg):
    if not x:raise ValueError(msg)
def stats():
    n=5; f=(n-1)/math.sqrt(n)
    rest_tp=rest_hits=total=0
    for name,tp,fp,sd_t,sd_f,hits in ROWS:
        for v,s in ((tp,sd_t),(fp,sd_f)):
            sq=(n-1)*s*s+v*v/n
            require(abs(sq-round(sq))<0.0001,'SD is inconsistent with integer counts')
        width=f*(sd_t+sd_f+0.0000011)
        lo=max(0,math.ceil((tp+fp)/n-width))
        hi=math.floor((tp+fp)/n+width)
        if name!='THEIA_E3':
            require(hi<=K,name);rest_hits+=hits;rest_tp+=tp
            checked=tp+fp
        else:
            require(lo>K and hits==10,name)
            checked=K*n; main_tp=tp; main_fp=fp; mu=fp/n
            ss=(n-1)*(sd_f+0.00000055)**2
            max_fp=math.floor(mu+f*(sd_f+0.00000055))
        total+=checked
        print(f'{name:16} queue-length bounds [{lo:3},{hi:3}]   checked={checked}')
    possible_zero=math.floor(ss/(K-mu)**2)
    low=rest_tp+max(0,n*K-main_fp)
    high=rest_tp+min(n*K,main_tp)
    sc_min=rest_hits+max(0,n-possible_zero)
    upper90=max(K,max_fp+(118-58)+1)
    require((total,low,high,sc_min,upper90)==(1031,338,501,48,113),'unexpected result')
    print(f'K={K} checked={total}, per seed={total/n:.1f} TP=[{low},{high}] precision=[{low/total:.2%},{high/total:.2%}]')
    print(f'SC >= {sc_min}/60. K80 <= 50. K90 <= {upper90}.')
    return total,low,high,sc_min
def check(path,track,method,values):
    total,lo,hi,sc=values
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['track']==track and r['method']==method and int(r['K'])==K]
    require(len(rows)>0,'No matching method, track and K')
    for r in rows:
        print('cross-check:',r['mode'],r['checked'],r['TP'],r['SC'])
        require(float(r['checked'])==total,'Check deduplication or eligibility')
        require(lo-1e-8<=float(r['TP'])<=hi+1e-8,'Check rank or truth alignment')
        require(sc-1e-8<=60*float(r['SC'])<=54+1e-8,'Check scene membership or prefix handling')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--curves',type=Path)
    p.add_argument('--track',default='queue_offline')
    p.add_argument('--method',default='11_k8')
    args=p.parse_args();values=stats()
    if args.curves:check(args.curves,args.track,args.method,values)
