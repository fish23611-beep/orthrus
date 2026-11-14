import sys, torch
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
from mstc.exact_row_linear import ExactRowLinear, last_write_rows
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=1500; R=4000
g=torch.Generator(device='cpu').manual_seed(9)
W0=torch.randn(O,D,generator=g).to(dev); b0=torch.randn(O,generator=g).to(dev)
xc=torch.randn(512,D,generator=g).to(dev)
scales=[]
for s in range(3):
    x=torch.randn(R,D,generator=g).to(dev)
    local=torch.randint(0,N,(R,),generator=g).to(dev)
    go=torch.randn(N,D,generator=g).to(dev)
    scales.append((x,local,go))

def ref():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b)
    total=(cur*scales[0][2][:512]).sum()
    for x,local,go in scales:
        dest=torch.zeros(N,D,device=dev)
        for row in range(x.shape[0]):
            dest[local[row]]=torch.nn.functional.linear(x[row],W,b)
        total=total+(dest*go).sum()
    total.backward()
    return cur.detach().clone(), W.grad.clone(), b.grad.clone()

def fast():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b)
    total=(cur*scales[0][2][:512]).sum()
    for x,local,go in scales:
        kept,rows=last_write_rows(local.cpu())
        row=ExactRowLinear.apply(x,W,b)
        dest=torch.zeros(N,D,device=dev).index_copy(0,kept.to(dev),row.index_select(0,rows.to(dev)))
        total=total+(dest*go).sum()
    total.backward()
    return cur.detach().clone(), W.grad.clone(), b.grad.clone()

a=ref(); c=fast()
print('cur', torch.equal(a[0],c[0]))
print('gW', torch.equal(a[1],c[1]), (a[1]-c[1]).abs().max().item(), int((a[1]!=c[1]).sum()))
print('gb', torch.equal(a[2],c[2]), (a[2]-c[2]).abs().max().item(), int((a[2]!=c[2]).sum()))
