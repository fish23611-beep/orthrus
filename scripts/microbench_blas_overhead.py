import os, time, torch
torch.manual_seed(0)
if os.environ.get('DET','1')=='1': torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
dev='cuda'; din,dout=100,100; R=1000
W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev); x=torch.randn(R,din,device=dev)
def bench(label, fn, n=3):
    fn(); torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f'{label:42s} {(time.perf_counter()-t)/n/R*1e6:8.1f} us/row')
bench('linear 1d loop', lambda: [torch.nn.functional.linear(x[i],W,b) for i in range(R)])
bench('mv loop', lambda: [torch.mv(W,x[i]) for i in range(R)])
bench('batched linear', lambda: torch.nn.functional.linear(x,W,b), n=50)
bench('mm 512x100x100', lambda: torch.mm(x[:512],W.t()), n=50)
print('caption', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0),
      'det', os.environ.get('DET'), 'ws', os.environ.get('CUBLAS_WORKSPACE_CONFIG','unset'))
