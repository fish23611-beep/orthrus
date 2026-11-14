import time, torch
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; din,dout=100,100; R=50
W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev); x=torch.randn(R,din,device=dev,requires_grad=True)
def run():
    ys=torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(R)])
    ys.sum().backward()
run(); torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(3): run()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=15))
print(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=15))
