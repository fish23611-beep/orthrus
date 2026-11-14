import sys, torch
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
from mstc.exact_row_linear import ExactRowLinear, last_write_rows
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=150; R=200
g=torch.Generator(device='cpu').manual_seed(9)
W0=torch.randn(O,D,generator=g).to(dev); b0=torch.randn(O,generator=g).to(dev)
xc=torch.randn(64,D,generator=g).to(dev); go_cur=torch.randn(64,O,generator=g).to(dev)
scales=[]
for s in range(3):
    x=torch.randn(R,D,generator=g).to(dev); local=torch.randint(0,N,(R,),generator=g).to(dev)
    go=torch.randn(N,O,generator=g).to(dev); scales.append((x,local,go))
blocks=[]
class LogExact(ExactRowLinear):
    tag=0
    @staticmethod
    def forward(ctx,x,w,b):
        out=ExactRowLinear.forward(ctx,x,w,b); ctx.tag=LogExact.tag; LogExact.tag+=1; return out
    @staticmethod
    def backward(ctx,dy):
        gx,gw,gb=ExactRowLinear.backward(ctx,dy); blocks.append((ctx.tag,gw.clone(),gb.clone())); return gx,gw,gb
def ref():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b); total=(cur*go_cur).sum()
    for x,local,go in scales:
        dest=torch.zeros(N,D,device=dev)
        for row in range(R): dest[local[row]]=torch.nn.functional.linear(x[row],W,b)
        total=total+(dest*go).sum()
    total.backward(); return W.grad.clone(), b.grad.clone()
def fast():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b); total=(cur*go_cur).sum()
    for x,local,go in scales:
        kept,rows=last_write_rows(local.cpu())
        row=LogExact.apply(x,W,b)
        dest=torch.zeros(N,D,device=dev).index_copy(0,kept.to(dev),row.index_select(0,rows.to(dev)))
        total=total+(dest*go).sum()
    total.backward(); return W.grad.clone(), b.grad.clone()
gW_ref,gb_ref=ref()
gW_fast,gb_fast=fast()
print('fast eq',torch.equal(gW_fast,gW_ref),(gW_fast-gW_ref).abs().max().item())
# manual ref per scale block
def manual_block(s):
    x,local,go=scales[s]
    last=torch.full((N,),-1,dtype=torch.long,device=dev); last.scatter_reduce_(0,local,torch.arange(R,device=dev),reduce='amax')
    gw=torch.zeros_like(W0); gb=torch.zeros_like(b0)
    for row in range(R-1,-1,-1):
        idx=int(local[row])
        if int(last[idx])==row: gw+=torch.outer(go[idx],x[row]); gb+=go[idx]
    return gw,gb
print('block tags',[t for t,_,_ in blocks])
by_tag={t:(gw,gb) for t,gw,gb in blocks}
for s in range(3):
    gw,gb=manual_block(s)
    tag_gw,tag_gb=by_tag[s]
    print('scale',s,'custom vs manual',torch.equal(tag_gw,gw),(tag_gw-gw).abs().max().item(),torch.equal(tag_gb,gb))
# total manual: blocks repo order 2,1,0 then current
gWm=torch.zeros_like(W0); gbm=torch.zeros_like(b0)
for s in (2,1,0): gWm+=by_tag[s][0]; gbm+=by_tag[s][1]
gWm+=torch.mm(go_cur.t(),xc); gbm+=go_cur.sum(0)
print('manual from custom blocks eq ref',torch.equal(gWm,gW_ref),(gWm-gW_ref).abs().max().item(),torch.equal(gbm,gb_ref))
