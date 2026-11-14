import sys, torch
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
from mstc.exact_row_linear import ExactRowLinear, last_write_rows
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=200; R=300
torch.manual_seed(4)
W0=torch.randn(O,D,device=dev); b0=torch.randn(O,device=dev)
xc=torch.randn(64,D,device=dev); go_cur=torch.randn(64,O,device=dev)
scales=[]
for s in range(3):
    x=torch.randn(R,D,device=dev); local=torch.randint(0,N,(R,),device=dev); go=torch.randn(N,O,device=dev)
    scales.append((x,local,go))
log=[]
class LogExact(ExactRowLinear):
    tag=0
    @staticmethod
    def forward(ctx,x,w,b):
        out=ExactRowLinear.forward(ctx,x,w,b); ctx.tag=LogExact.tag; LogExact.tag+=1; return out
    @staticmethod
    def backward(ctx,dy):
        log.append(('rows',ctx.tag)); return ExactRowLinear.backward(ctx,dy)
class LogCur(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b): ctx.save_for_backward(x,w,b); return torch.nn.functional.linear(x,w,b)
    @staticmethod
    def backward(ctx,dy):
        log.append(('current',None)); x,w,b=ctx.saved_tensors
        return torch.mm(dy,w), torch.mm(dy.t(),x), dy.sum(0)
W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
cur=LogCur.apply(xc,W,b); total=(cur*go_cur).sum()
for s,(x,local,go) in enumerate(scales):
    kept,rows=last_write_rows(local)
    row=LogExact.apply(x,W,b)
    dest=torch.zeros(N,D,device=dev).index_copy(0,kept,row.index_select(0,rows))
    total=total+(dest*go).sum()
total.backward()
print('order',log)
print('gW shape',W.grad.shape)
