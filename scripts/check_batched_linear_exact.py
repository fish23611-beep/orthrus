import os, torch
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
dev='cuda'
for (din,dout) in [(100,100),(100,64)]:
    for R in [997, 4993, 20011]:
        W=torch.randn(dout,din,device=dev); b=torch.randn(dout,device=dev)
        x=torch.randn(R,din,device=dev)
        # row loop
        rows=torch.empty(R,dout,device=dev)
        for i in range(R):
            rows[i]=torch.nn.functional.linear(x[i],W,b)
        batch=torch.nn.functional.linear(x,W,b)
        same=torch.equal(rows,batch)
        md=(rows-batch).abs().max().item()
        nz=(rows!=batch).sum().item()
        print(f'din={din} dout={dout} R={R} forward bitwise={same} maxdiff={md} n_diff={nz}')
        # backward through sum
        x1=x.clone().requires_grad_(True); W1=W.clone().requires_grad_(True); b1=b.clone().requires_grad_(True)
        out1=torch.empty(R,dout,device=dev)
        for i in range(R):
            out1[i]=torch.nn.functional.linear(x1[i],W1,b1)
        out1.sum().backward()
        gx1,gW1,gb1=x1.grad.clone(),W1.grad.clone(),b1.grad.clone()
        x2=x.clone().requires_grad_(True); W2=W.clone().requires_grad_(True); b2=b.clone().requires_grad_(True)
        torch.nn.functional.linear(x2,W2,b2).sum().backward()
        print(f'  grad x equal={torch.equal(gx1,x2.grad)} W equal={torch.equal(gW1,W2.grad)} b equal={torch.equal(gb1,b2.grad)}')
