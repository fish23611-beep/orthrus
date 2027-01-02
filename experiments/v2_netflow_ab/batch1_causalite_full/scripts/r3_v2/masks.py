import torch
from torch.nn import functional as F

def install(model,v):
    if v=="A1":
        def mask(m,x):
            a,b,h,p,e=x
            def static(z):return torch.cat([z[:,:3],z[:,3:]*0],1)
            return static(a),static(b),h,p,e*0
        model.register_forward_pre_hook(mask)
        dev=next(model.parameters()).device
        with torch.random.fork_rng(devices=[0] if dev.type=="cuda" else []):
            a,b,e=[torch.randn(8,k,requires_grad=True,device=dev) for k in (67,67,128)]
            out=model(a,b,torch.ones(8,64,device=dev),torch.zeros(8,2,device=dev),e)
            g,h,j=torch.autograd.grad(out.sum(),(a,b,e))
            assert not any(x.count_nonzero().item() for x in (g[:,3:],h[:,3:],j))
            print("A1 masked semantic gradients = 0")
    if v=="A2":
        model.state_proj.register_forward_hook(lambda m,x,y:y*0)
        model.mlp.register_forward_pre_hook(lambda m,x:(torch.cat([x[0][:,:-130],x[0][:,-130:]*0],1),))
    if v=="A3":
        def mask(m,x):
            a,b,h,p,e=x
            h=h.clone().view(-1,2,32)
            h[:,:,:10]=0
            h[:,:,20:30]=0
            return a,b,h.flatten(1),p,e
        model.register_forward_pre_hook(mask)

def ce(logits,y,w):
    # Each pair contributes all actual labels with equal within-pair mass.
    mass=y*w/y.sum(1,keepdim=True).clamp_min(1)
    return -(mass*F.log_softmax(logits,dim=-1)).sum(),mass.sum()
