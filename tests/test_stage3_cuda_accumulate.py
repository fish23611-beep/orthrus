"""Bitwise CUDA reduction in the original row order, including subnormal inputs."""
import os
from pathlib import Path
import sys
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mstc import _exact_rows,_exact_accum_cuda


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('rows',[0,1,17,257,2049])
@pytest.mark.parametrize('bias',[False,True])
def test_ordered_accumulation_bytes(dtype,rows,bias):
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(20261116)
    # Both input matrices are strided to verify the general memory layout.
    gradients=torch.randn(rows,13,2,generator=g,dtype=dtype)[:,:,0].to('cuda')
    features=torch.randn(rows,29,2,generator=g,dtype=dtype)[:,:,0].to('cuda')
    gradients=gradients.repeat_interleave(2,1)[:,::2]
    features=features.repeat_interleave(2,1)[:,::2]
    a=torch.randn(13,29,generator=g,dtype=dtype).to('cuda');b=a.clone()
    ba=torch.randn(13,generator=g,dtype=dtype).to('cuda') if bias else None
    bb=None if ba is None else ba.clone()
    _exact_rows.accumulate_rows(gradients,features,a,ba)
    _exact_accum_cuda.accumulate_rows(gradients,features,b,bb)
    assert torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8))
    if bias:assert torch.equal(ba.view(torch.uint8),bb.view(torch.uint8))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_subnormal_signed_zero_and_cancellation(dtype):
    tiny=torch.finfo(dtype).tiny
    grads=torch.tensor([[tiny,0.,-0.],[tiny/2,-tiny,1.],[-tiny/4,tiny,-1.],[1.,-1.,tiny]],dtype=dtype,device='cuda')
    features=torch.tensor([[.5,-.5,0.,1.],[1.,-1.,tiny,.5],[-.5,.25,1.,tiny],[tiny,-tiny,1.,-1.]],dtype=dtype,device='cuda')
    a=torch.zeros(3,4,dtype=dtype,device='cuda');b=a.clone();ba=torch.zeros(3,dtype=dtype,device='cuda');bb=ba.clone()
    _exact_rows.accumulate_rows(grads,features,a,ba)
    _exact_accum_cuda.accumulate_rows(grads,features,b,bb)
    assert torch.equal(a.view(torch.uint8),b.view(torch.uint8))
    assert torch.equal(ba.view(torch.uint8),bb.view(torch.uint8))


def test_shape_and_dtype_fail_before_mutation():
    a=torch.ones(3,4,device='cuda');before=a.clone()
    with pytest.raises(RuntimeError):_exact_accum_cuda.accumulate_rows(torch.ones(7,3,device='cuda'),torch.ones(6,4,device='cuda'),a,None)
    assert torch.equal(a,before)


@pytest.mark.parametrize('rows',[1,63,64,65,257,1031])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_graph_recomputes_current_rows_and_live_weights(rows,dtype):
    from mstc.graph_rows import project_rows
    from mstc.exact_row_linear import _plain_blas_scope
    g=torch.Generator().manual_seed(456)
    x=torch.randn(rows,131,generator=g,dtype=dtype,device='cpu').to('cuda')
    w=torch.randn(32,131,generator=g,dtype=dtype,device='cpu').to('cuda')
    b=torch.randn(32,generator=g,dtype=dtype,device='cpu').to('cuda')
    rng=torch.cuda.get_rng_state().clone()
    with _plain_blas_scope():
        expected=_exact_rows.project_rows(x,w,b)
        actual=project_rows(_exact_rows,x,w,b)
        assert torch.equal(expected.view(torch.uint8),actual.view(torch.uint8))
        saved=actual.clone();w.add_(.125);b.mul_(.75);x.mul_(.5)
        expected2=_exact_rows.project_rows(x,w,b)
        actual2=project_rows(_exact_rows,x,w,b)
        assert torch.equal(expected2.view(torch.uint8),actual2.view(torch.uint8))
        assert torch.equal(saved.view(torch.uint8),actual.view(torch.uint8))
    assert torch.equal(rng,torch.cuda.get_rng_state())
