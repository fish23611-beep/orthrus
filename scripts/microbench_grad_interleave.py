import sys, torch
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
from mstc.exact_row_linear import ExactRowLinear
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'
D=O=100; R=500; B=64
g=torch.Generator(device='cpu').manual_seed(5)
x=torch.randn(R,D,generator=g).to(dev); xc=torch.randn(B,D,generator=g).to(dev)
W0=torch.randn(O,D,generator=g).to(dev); b0=torch.randn(O,generator=g).to(dev)
def ref():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b)
    rows=torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(R)])
    (rows.sum(0).sum()+cur.sum()).backward()
    return W.grad.clone(), b.grad.clone()
def new():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b)
    rows=ExactRowLinear.apply(x,W,b)
    (rows.sum(0).sum()+cur.sum()).backward()
    return W.grad.clone(), b.grad.clone()
def new2():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    rows=ExactRowLinear.apply(x,W,b)
    cur=torch.nn.functional.linear(xc,W,b)
    (rows.sum(0).sum()+cur.sum()).backward()
    return W.grad.clone(), b.grad.clone()
a=ref(); c=new(); d=new2()
print('ref vs new  W',torch.equal(a[0],c[0]),(a[0]-c[0]).abs().max().item(),'b',torch.equal(a[1],c[1]),(a[1]-c[1]).abs().max().item())
print('ref vs new2 W',torch.equal(a[0],d[0]),(a[0]-d[0]).abs().max().item(),'b',torch.equal(a[1],d[1]),(a[1]-d[1]).abs().max().item())
