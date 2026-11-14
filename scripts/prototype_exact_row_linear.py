import torch, time
torch.manual_seed(0); torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'

class _NoDet:
    def __enter__(self):
        self.prev=torch.are_deterministic_algorithms_enabled(); torch.use_deterministic_algorithms(False)
    def __exit__(self,*a):
        torch.use_deterministic_algorithms(self.prev)

class ExactRowLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        ctx.save_for_backward(x,w,b)
        with _NoDet(), torch.no_grad():
            out=torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=x.dtype)
            for i in range(x.shape[0]):
                out[i]=torch.nn.functional.linear(x[i],w,b)
        return out
    @staticmethod
    def backward(ctx,dy):
        x,w,b=ctx.saved_tensors
        with _NoDet():
            gx=torch.empty_like(x)
            for i in range(x.shape[0]):
                gx[i]=torch.mv(w.t(),dy[i])
            gw=torch.zeros_like(w); gb=torch.zeros_like(b)
            for i in range(x.shape[0]-1,-1,-1):
                gw+=torch.outer(dy[i],x[i]); gb+=dy[i]
        return gx,gw,gb

def last_rows(local,R):
    # last occurrence of each local index in row order
    last=torch.full((int(local.max())+1,),-1,dtype=torch.long,device=local.device)
    last.scatter_reduce_(0,local,torch.arange(R,device=local.device),reduce='amax')
    keep=(last>=0).nonzero().squeeze(1)
    return keep, last

def ref(x,w,b,local,cur_idx,cur_vals,seed):
    out=torch.zeros((int(local.max())+1,x.shape[1]),device=x.device,dtype=x.dtype)
    for i in range(x.shape[0]):
        out[local[i]]=torch.nn.functional.linear(x[i],w,b)
    out[cur_idx]=cur_vals
    g=torch.Generator(device=x.device).manual_seed(seed)
    go=torch.randn(out.shape,generator=g,device=x.device)
    (out*go).sum().backward()
    return out,x.grad,w.grad,b.grad

def new(x,w,b,local,cur_idx,cur_vals,seed):
    R=x.shape[0]
    row=ExactRowLinear.apply(x,w,b)
    keep,last=last_rows(local,R)
    out=torch.zeros((int(local.max())+1,x.shape[1]),device=x.device,dtype=x.dtype)
    out=out.index_copy(0,keep,row.index_select(0,last[keep]))
    out[cur_idx]=cur_vals
    g=torch.Generator(device=x.device).manual_seed(seed)
    go=torch.randn(out.shape,generator=g,device=x.device)
    (out*go).sum().backward()
    return out,x.grad,w.grad,b.grad

for R in [17, 2048]:
    D=O=100; N=R//2
    g=torch.Generator(device='cpu').manual_seed(3)
    x0=torch.randn(R,D,generator=g).to(dev); w0=torch.randn(O,D,generator=g).to(dev); b0=torch.randn(O,generator=g).to(dev)
    local=torch.randint(0,N,(R,),generator=g).to(dev)
    cur_idx=torch.unique(torch.randint(0,N,(N//3,),generator=g)).to(dev)
    cur_vals=torch.randn(cur_idx.numel(),D,generator=g).to(dev)
    def prep():
        return x0.clone().requires_grad_(True),w0.clone().requires_grad_(True),b0.clone().requires_grad_(True)
    a=ref(*prep(),local,cur_idx,cur_vals,11)
    c=new(*prep(),local,cur_idx,cur_vals,11)
    print(f'R={R} out={torch.equal(a[0],c[0])} gx={torch.equal(a[1],c[1])} gw={torch.equal(a[2],c[2])} gb={torch.equal(a[3],c[3])}',
          'maxdiff', max((a[i]-c[i]).abs().max().item() for i in range(4)))
# timing on realistic R
R=8000;D=O=100;N=R
g=torch.Generator(device='cpu').manual_seed(3)
x0=torch.randn(R,D,generator=g).to(dev).requires_grad_(True); w0=torch.randn(O,D,generator=g).to(dev).requires_grad_(True); b0=torch.randn(O,generator=g).to(dev).requires_grad_(True)
def tm(fn,n=1):
    fn(); torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n
local=torch.randint(0,N,(R,),generator=g).to(dev); cur_idx=torch.arange(0,N,3,device=dev); cur_vals=torch.randn(cur_idx.numel(),D,generator=g).to(dev)
def run_new():
    x,w,b=x0.clone().requires_grad_(True),w0.clone().requires_grad_(True),b0.clone().requires_grad_(True)
    row=ExactRowLinear.apply(x,w,b)
    keep,last=last_rows(local,R)
    out=torch.zeros((N,D),device=dev).index_copy(0,keep,row.index_select(0,last[keep])); out[cur_idx]=cur_vals
    (out*torch.ones_like(out)).sum().backward()
print('new fwd+bwd R=8000', tm(run_new), 's')
