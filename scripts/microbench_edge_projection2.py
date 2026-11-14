import time, torch
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; din,dout=100,100; R=200
W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev); x=torch.randn(R,din,device=dev)

def bench(label, fn, n=1):
    fn(); torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f'{label:40s} {(time.perf_counter()-t)/n/R*1e6:8.1f} us/row')

bench('no_grad F.linear 1d loop', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)], 1)
bench('grad F.linear 1d loop fwd only', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)], 1)
bench('no_grad mv loop', lambda: [torch.mv(W,x[i]) for i in range(R)], 1)
bench('no_grad addmv loop', lambda: [torch.addmv(b,W,x[i]) for i in range(R)], 1)
bench('no_grad outer loop', lambda: [torch.outer(x[i],x[i]) for i in range(R)], 1)
bench('batched fwd', lambda: torch.nn.functional.linear(x,W,b), 20)
bench('batched fwd no grad', lambda: torch.nn.functional.linear(x,W,b), 20)

# backward-only cost with precomputed grads
y=[torch.nn.functional.linear(x[i],W,b) for i in range(R)]
ys=torch.stack(y)
def bwd():
    ys2=torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(R)])
    ys2.sum().backward()
bench('fwd+bwd list+stack', bwd, 1)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    ys2=torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(50)])
    ys2.sum().backward(); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=12))
print(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=12))
