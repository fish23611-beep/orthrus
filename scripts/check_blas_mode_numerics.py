import os, torch, hashlib, sys
torch.manual_seed(1234)
if os.environ.get('DET','1')=='1': torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
dev='cuda'; din,dout=100,100; R=257
g=torch.Generator(device='cpu').manual_seed(7)
W=torch.randn(dout,din,generator=g,device='cpu').to(dev)
b=torch.randn(dout,generator=g,device='cpu').to(dev)
x=torch.randn(R,din,generator=g,device='cpu').to(dev)
def h(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
# row loop grads
xr=x.clone().requires_grad_(True); Wr=W.clone().requires_grad_(True); br=b.clone().requires_grad_(True)
ys=[torch.nn.functional.linear(xr[i],Wr,br) for i in range(R)]
torch.stack(ys).sum().backward()
print('rows  y',h(torch.stack(ys)),'gx',h(xr.grad),'gW',h(Wr.grad),'gb',h(br.grad))
# batch grads
xb=x.clone().requires_grad_(True); Wb=W.clone().requires_grad_(True); bb=b.clone().requires_grad_(True)
yb=torch.nn.functional.linear(xb,Wb,bb); yb.sum().backward()
print('batch y',h(yb),'gx',h(xb.grad),'gW',h(Wb.grad),'gb',h(bb.grad))
# candidate grad formulas for one row
i=13
xi=x[i].clone().requires_grad_(True); Wi=W.clone().requires_grad_(True); bi=b.clone().requires_grad_(True)
yi=torch.nn.functional.linear(xi,Wi,bi); dy=torch.randn(dout,generator=g).to(dev); yi.backward(dy)
print('row13 gx',h(xi.grad),'mv',h(torch.mv(W.t(),dy)),'matmul',h(torch.matmul(W.t(),dy)))
print('row13 gW',h(Wi.grad),'outer',h(torch.outer(dy,xi.detach())),'ger',h(torch.ger(dy,xi.detach())))
print('row13 gb',h(bi.grad),'dy',h(dy))
