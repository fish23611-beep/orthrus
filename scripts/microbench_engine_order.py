import torch
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=60; R=120
torch.manual_seed(4)
W0=torch.randn(O,D,device=dev); b0=torch.randn(O,device=dev)
x=torch.randn(R,D,device=dev); local=torch.randint(0,N,(R,),device=dev); go=torch.randn(N,D,device=dev)
log=[]
class LogLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xr, W, b, row):
        ctx.save_for_backward(xr, W, b); ctx.row=row
        return torch.nn.functional.linear(xr, W, b)
    @staticmethod
    def backward(ctx, dy):
        xr, W, b = ctx.saved_tensors
        log.append((ctx.row, dy.detach().clone()))
        return torch.mv(W.t(), dy), torch.outer(dy, xr), dy, None
def run(wrap):
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    dest=torch.zeros(N,D,device=dev)
    for row in range(R):
        val = LogLinear.apply(x[row],W,b,row) if wrap else torch.nn.functional.linear(x[row],W,b)
        dest[local[row]]=val
    (dest*go).sum().backward()
    return W.grad.clone(), b.grad.clone()
plain=run(False); wrapped=run(True)
print('wrapper exact', torch.equal(plain[0],wrapped[0]), torch.equal(plain[1],wrapped[1]))
# manual accumulation using logged dy in logged order
gW=torch.zeros_like(W0); gb=torch.zeros_like(b0)
for row,dy in log:
    gW+=torch.outer(dy,x[row]); gb+=dy
print('manual logged order', torch.equal(gW,wrapped[0]), (gW-wrapped[0]).abs().max().item())
print('log order head', [r for r,_ in log[:12]], 'tail', [r for r,_ in log[-6:]])
# manual using dy from go at local positions (surviving) in reverse row order
gW2=torch.zeros_like(W0); gb2=torch.zeros_like(b0)
for row in range(R-1,-1,-1):
    dy=log[[r for r,_ in log].index(row)][1]
    gW2+=torch.outer(dy,x[row]); gb2+=dy
print('manual reverse order', torch.equal(gW2,wrapped[0]), (gW2-wrapped[0]).abs().max().item())
