import torch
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
    cur=torch.nn.functional.linear(xc,W,b); total=(cur*go_cur).sum()
    for x,local,go,last in scales:
        dest=torch.zeros(N,D,device=dev)
        for row in range(R): dest[local[row]]=torch.nn.functional.linear(x[row],W,b)
        total=total+(dest*go).sum()
    total.backward(); return W.grad.clone(), b.grad.clone()
gW_ref,gb_ref=ref()
def manual(scale_order, cur_pos, cur_formula):
    gW=torch.zeros_like(W0); gb=torch.zeros_like(b0)
    cur_grad = torch.mm(go_cur.t(), xc) if cur_formula=='t' else torch.mm(xc.t(), go_cur)
    cur_bias = go_cur.sum(0)
    def rows(s):
        nonlocal gW,gb
        x,local,go,last=scales[s]
        for row in range(R-1,-1,-1):
            idx=int(local[row])
            if int(last[idx])==row:
                gW+=torch.outer(go[idx],x[row]); gb+=go[idx]
    if cur_pos=='first': gW+=cur_grad; gb+=cur_bias
    for s in scale_order: rows(s)
    if cur_pos=='last': gW+=cur_grad; gb+=cur_bias
    return gW,gb
for order_name,order in [('0,1,2',[0,1,2]),('2,1,0',[2,1,0])]:
    for pos in ('first','last'):
        for formula in ('t','n'):
            gW,gb=manual(order,pos,formula)
            print(order_name,pos,formula,'gW',torch.equal(gW,gW_ref),(gW-gW_ref).abs().max().item(),'gb',torch.equal(gb,gb_ref))
