import hashlib, time, random
from functools import lru_cache
version='rcd_sampler_v1'; seed=0; eid=123456
prefix=hashlib.blake2b(f'{version}|{seed}|{eid}|'.encode(), digest_size=16)
nodes=[random.randrange(0,10_000_000) for _ in range(200_000)]
def current():
    out=[]
    for node in nodes:
        s=prefix.copy(); s.update(str(node).encode()); out.append(s.digest())
    return out
@lru_cache(maxsize=None)
def nbytes(n): return str(n).encode()
def cached():
    out=[]
    for node in nodes:
        s=prefix.copy(); s.update(nbytes(node)); out.append(s.digest())
    return out
def bench(fn,n=3):
    fn(); t=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t)/n/len(nodes)*1e9
print('current ns/rank', bench(current))
print('cached  ns/rank', bench(cached))
print('digest match', current()[:100]==cached()[:100])
