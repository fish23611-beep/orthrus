import sys, torch
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=1500; R=1200
g=torch.Generator(device='cpu').manual_seed(9)
W0=torch.randn(O,D,generator=g).to(dev); b0=torch.randn(O,generator=g).to(dev)
xc=torch.randn(512,D,generator=g).to(dev); go_cur=torch.randn(512,O,generator=g).to(dev)
scales=[]
for s in range(3):
    x=torch.randn(R,D,generator=g).to(dev)
    local=torch.randint(0,N,(R,),generator=g).to(dev)
    go=torch.randn(N,O,generator=g).to(dev)
    last=torch.full((N,),-1,dtype=torch.long,device=dev)
    last.scatter_reduce_(0,local,torch.arange(R,device=dev),reduce='amax')
    scales.append((x,local,go,last))

def ref():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    cur=torch.nn.functional.linear(xc,W,b)
    total=(cur*go_cur).sum()
    for x,local,go,last in scales:
        dest=torch.zeros(N,D,device=dev)
        for row in range(R):
            dest[local[row]]=torch.nn.functional.linear(x[row],W,b)
        total=total+(dest*go).sum()
    total.backward()
    return W.grad.clone(), b.grad.clone()

def row_contribs(W,b):
    out=[]
    for s,(x,local,go,last) in enumerate(scales):
        for row in range(R-1,-1,-1):
            idx=int(local[row])
            if int(last[idx])==row:
                out.append((s,row,torch.outer(go[idx],x[row]),go[idx].clone()))
    return out

def cur_contrib():
    # candidate formulas for a 2D linear backward
    return dict(mm_t=torch.mm(go_cur.t(),xc), mm=torch.mm(xc.t(),go_cur))

gW_ref,gb_ref=ref()
contribs=row_contribs(W0,b0)
cur=cur_contrib()
print('cur formulas equal',torch.equal(cur['mm_t'],cur['mm']))
for name,order in [('scales_rev_rows_rev_then_cur', 'rows_then_cur'), ('cur_then_rows','cur_then_rows')]:
    gW=torch.zeros_like(W0); gb=torch.zeros_like(b0)
    if order=='rows_then_cur':
        for _,_,o,gv in contribs: gW+=o; gb+=gv
        gW+=cur['mm_t']; gb+=go_cur.sum(0)
    else:
        gW+=cur['mm_t']; gb+=go_cur.sum(0)
        for _,_,o,gv in contribs: gW+=o; gb+=gv
    print(name,'gW eq',torch.equal(gW,gW_ref),(gW-gW_ref).abs().max().item(),'gb eq',torch.equal(gb,gb_ref),(gb-gb_ref).abs().max().item())
