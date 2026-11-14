import torch
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev='cuda'; D=O=100; N=200; R=300
torch.manual_seed(11)
W0=torch.randn(O,D,device=dev); b0=torch.randn(O,device=dev)
def make(seed):
    g=torch.Generator(device='cpu').manual_seed(seed)
    x=torch.randn(R,D,generator=g).to(dev); local=torch.randint(0,N,(R,),generator=g).to(dev)
    go=torch.randn(N,O,generator=g).to(dev)
    return x,local,go
pos=make(1); cand=make(2)
class FusedAcc(torch.autograd.Function):
    @staticmethod
    def forward(ctx,cur_x,W,b,specs):
        cur=torch.nn.functional.linear(cur_x,W,b); nodes=[]
        with torch.no_grad():
            for x,kept,n in specs:
                out=torch.stack([torch.nn.functional.linear(x[i],W,b) for i in range(x.shape[0])]) if x.shape[0] else torch.empty(0,O,device=dev)
                nodes.append(torch.zeros(n,O,device=dev).index_copy(0,kept,out))
        ctx.save_for_backward(cur_x,W,b,*[s[0] for s in specs],*[s[1] for s in specs]); ctx.n=len(specs)
        return (cur,*nodes)
    @staticmethod
    def backward(ctx,*grads):
        gc,*gn=grads; saved=ctx.saved_tensors; n=ctx.n
        cur_x,W,b=saved[:3]; feats=saved[3:3+n]; kepts=saved[3+n:3+2*n]
        gw=torch.zeros_like(W); gb=torch.zeros_like(b)
        for i in range(n-1,-1,-1):
            if gn[i] is None: continue
            gr=gn[i].index_select(0,kepts[i])
            for j in range(gr.shape[0]-1,-1,-1):
                gw+=torch.outer(gr[j],feats[i][j]); gb+=gr[j]
        if gc is not None:
            gw+=torch.mm(gc.t(),cur_x); gb+=gc.sum(0)
        if torch.is_grad_enabled():
            return None,gw,gb,None
        with torch.no_grad():
            if W.grad is None: W.grad=torch.zeros_like(W)
            if b.grad is None: b.grad=torch.zeros_like(b)
            for i in range(n-1,-1,-1):
                if gn[i] is None: continue
                gr=gn[i].index_select(0,kepts[i])
                for j in range(gr.shape[0]-1,-1,-1):
                    W.grad+=torch.outer(gr[j],feats[i][j]); b.grad+=gr[j]
            if gc is not None:
                W.grad+=torch.mm(gc.t(),cur_x); b.grad+=gc.sum(0)
        return None,None,None,None
def specs_of(x,local):
    last=torch.full((N,),-1,dtype=torch.long,device=dev); last.scatter_reduce_(0,local,torch.arange(R,device=dev),reduce='amax')
    keep=(last>=0).nonzero().squeeze(1); rows=last[keep]; order=rows.argsort(); keep=keep[order]; rows=rows[order]
    return [(x.index_select(0,rows),keep,N)]
def ref():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    total=0
    for x,local,go in (pos,cand):
        dest=torch.zeros(N,D,device=dev)
        for row in range(R): dest[local[row]]=torch.nn.functional.linear(x[row],W,b)
        total=total+(dest*go).sum()
    total.backward(); return W.grad.clone(),b.grad.clone()
def fast():
    W=W0.clone().requires_grad_(True); b=b0.clone().requires_grad_(True)
    total=0
    for x,local,go in (pos,cand):
        xc=torch.randn(64,D,device=dev)
        cur,*nodes=FusedAcc.apply(xc,W,b,specs_of(x,local))
        total=total+(nodes[0]*go).sum()+(cur*0).sum()
    total.backward(); return W.grad.clone(),b.grad.clone()
a=ref(); c=fast()
print('manual .grad exact',torch.equal(a[0],c[0]),torch.equal(a[1],c[1]),(a[0]-c[0]).abs().max().item())
