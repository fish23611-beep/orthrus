import time, torch
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'
din,dout=100,100
R=8000
W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev)
x=torch.randn(R,din,device=dev)
# exactness of addmv vs linear 1d
y0=torch.nn.functional.linear(x[7],W,b); y1=torch.addmv(b,W,x[7])
print('addmv exact',torch.equal(y0,y1))
y2=torch.mv(W,x[7]); y2=y2+b
print('mv+b exact',torch.equal(y0,y2))

def timeit(fn,n=2):
    for _ in range(1): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n

def variant_loop_assign():
    xr=x.clone().requires_grad_(True); Wr=W.clone().requires_grad_(True); br=b.clone().requires_grad_(True)
    out=torch.zeros(R,dout,device=dev)
    for i in range(R):
        out[i]=torch.nn.functional.linear(xr[i],Wr,br)
    out.sum().backward(); return out, xr.grad, Wr.grad

def variant_list_stack():
    xr=x.clone().requires_grad_(True); Wr=W.clone().requires_grad_(True); br=b.clone().requires_grad_(True)
    ys=[torch.nn.functional.linear(xr[i],Wr,br) for i in range(R)]
    out=torch.stack(ys)
    out.sum().backward(); return out, xr.grad, Wr.grad

def variant_list_stack_assign():
    xr=x.clone().requires_grad_(True); Wr=W.clone().requires_grad_(True); br=b.clone().requires_grad_(True)
    ys=[torch.nn.functional.linear(xr[i],Wr,br) for i in range(R)]
    stacked=torch.stack(ys)
    out=torch.zeros(R,dout,device=dev)
    out[:]=stacked
    out.sum().backward(); return out, xr.grad, Wr.grad

def variant_batched():
    xr=x.clone().requires_grad_(True); Wr=W.clone().requires_grad_(True); br=b.clone().requires_grad_(True)
    out=torch.nn.functional.linear(xr,Wr,br)
    out.sum().backward(); return out, xr.grad, Wr.grad

ref=variant_loop_assign()
for name,fn in [('loop_assign',variant_loop_assign),('list_stack',variant_list_stack),('list_stack_assign',variant_list_stack_assign),('batched',variant_batched)]:
    sec=timeit(fn,1)
    out,gx,gw=fn()
    print(f'{name:20s} {sec*1000:8.1f} ms  out_eq={torch.equal(out,ref[0])} gx_eq={torch.equal(gx,ref[1])} gw_eq={torch.equal(gw,ref[2])}')
