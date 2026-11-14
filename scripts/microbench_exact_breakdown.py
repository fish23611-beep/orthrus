import torch, time
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'
class _NoDet:
    def __enter__(self):
        self.prev=torch.are_deterministic_algorithms_enabled(); torch.use_deterministic_algorithms(False)
    def __exit__(self,*a): torch.use_deterministic_algorithms(self.prev)
R=8000;D=O=100
g=torch.Generator(device='cpu').manual_seed(3)
x=torch.randn(R,D,generator=g).to(dev).requires_grad_(True); w=torch.randn(O,D,generator=g).to(dev).requires_grad_(True); b=torch.randn(O,generator=g).to(dev).requires_grad_(True)
dy=torch.randn(R,O,device=dev)
def tm(fn,n=1):
    fn(); torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n
with _NoDet():
    t=time.perf_counter()
    out=[torch.nn.functional.linear(x[i],w,b) for i in range(R)]
    print('fwd list no_grad?', time.perf_counter()-t)
    t=time.perf_counter(); ys=torch.stack(out); print('stack',time.perf_counter()-t)
with _NoDet(), torch.no_grad():
    t=time.perf_counter(); o2=torch.empty(R,O,device=dev)
    for i in range(R): o2[i]=torch.nn.functional.linear(x[i],w,b)
    print('fwd assign no_grad', time.perf_counter()-t)
with _NoDet(), torch.no_grad():
    t=time.perf_counter(); gx=torch.empty_like(x)
    for i in range(R): gx[i]=torch.mv(w.t(),dy[i])
    print('bwd gx loop',time.perf_counter()-t)
    t=time.perf_counter(); gw=torch.zeros_like(w)
    for i in range(R-1,-1,-1): gw+=torch.outer(dy[i],x[i])
    print('bwd gw loop',time.perf_counter()-t)
    t=time.perf_counter(); gb=torch.zeros_like(b)
    for i in range(R-1,-1,-1): gb+=dy[i]
    print('bwd gb loop',time.perf_counter()-t)
# no toggling, contrast
with torch.no_grad():
    t=time.perf_counter()
    for i in range(R): gb+=dy[i]
    print('gb loop det on',time.perf_counter()-t)
