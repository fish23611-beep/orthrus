import os, time, torch
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; din=dout=100; R=2000
W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev); x=torch.randn(R,din,device=dev)

def bench(label, fn, n=2):
    fn(); torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f'{label:45s} {(time.perf_counter()-t)/n/R*1e6:8.2f} us/row')

bench('baseline (env set, det on)', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)], 1)

class FastEnv:
    def __enter__(self):
        self.prev_det=torch.are_deterministic_algorithms_enabled(); self.prev_env=os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        torch.use_deterministic_algorithms(False); return self
    def __exit__(self,*a):
        if self.prev_env is not None: os.environ['CUBLAS_WORKSPACE_CONFIG']=self.prev_env
        torch.use_deterministic_algorithms(self.prev_det)

with FastEnv():
    bench('env popped+det off linear loop', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)])
    bench('env popped+det off stack', lambda: torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(R)]))
print('env restored?', os.environ.get('CUBLAS_WORKSPACE_CONFIG'), 'det', torch.are_deterministic_algorithms_enabled())
bench('after restore baseline', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)], 1)

# exactness check within FastEnv vs normal, same inputs
xv=x[:64].clone(); 
with torch.no_grad():
    ref=torch.stack([torch.nn.functional.linear(xv[i],W,b) for i in range(64)])
    with FastEnv():
        fast=torch.stack([torch.nn.functional.linear(xv[i],W,b) for i in range(64)])
print('fast exact', torch.equal(ref,fast))
