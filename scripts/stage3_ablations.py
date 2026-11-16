"""Paired component measurements; separate from end-to-end timing/ETA."""
from statistics import median
import time
from unittest.mock import patch


def measure_gpu(model):
    import torch
    from mstc import _exact_rows,_exact_accum_cuda
    from mstc.graph_rows import project_rows
    from mstc.exact_row_linear import _plain_blas_scope
    generator=torch.Generator().manual_seed(20261116)
    outputs=model.encoder.src_linear.weight.size(0);inputs=model.encoder.src_linear.weight.size(1)
    rows=[]
    for count in (16,256,1024,4096):
        features=torch.randn(count,inputs,generator=generator).cuda()
        gradients=torch.randn(count,outputs,generator=generator).cuda()
        weight=torch.randn(outputs,inputs,generator=generator).cuda();bias=torch.randn(outputs,generator=generator).cuda()
        result={}
        for task in ('projection','accumulation'):
            values={};times={}
            for backend in ('stage2','stage3'):
                a=torch.zeros_like(weight);b=torch.zeros_like(bias);measurements=[]
                for repeat in range(6):
                    torch.cuda.synchronize();mark=time.perf_counter()
                    if task=='projection':
                        with _plain_blas_scope():
                            value=_exact_rows.project_rows(features,weight,bias) if backend=='stage2' else project_rows(_exact_rows,features,weight,bias)
                    else:
                        fn=_exact_rows.accumulate_rows if backend=='stage2' else _exact_accum_cuda.accumulate_rows
                        fn(gradients,features,a,b);value=torch.cat((a.reshape(-1),b))
                    torch.cuda.synchronize()
                    if repeat:measurements.append(time.perf_counter()-mark)
                values[backend]=value;times[backend]=median(measurements)
            assert torch.equal(values['stage2'].reshape(-1).view(torch.uint8),values['stage3'].reshape(-1).view(torch.uint8))
            result[task]=dict(stage2_ms=times['stage2']*1000,stage3_ms=times['stage3']*1000,speedup=times['stage2']/times['stage3'])
        rows.append(dict(rows=count,inputs=inputs,outputs=outputs,**result))
    return dict(status='PASS',rows=rows,scope='warmed function-level wall, median of five; synthetic values at actual model dimensions, not TRAIN throughput')


def measure_delta(model,batch):
    from p521_support import canonical_candidates,catalogue_state,digest
    sampler=model.candidate_sampler;before=digest(catalogue_state(sampler));rows=[];expected=None
    cache=sampler._candidate_cache;hits_before=cache.stats['hits']
    for repeat in range(6):
        for value in ('0','1') if repeat%2==0 else ('1','0'):
            with patch.dict('os.environ',MSTC_RCD_DELTA_STATE=value):
                mark=time.perf_counter();candidate,pending=sampler.prepare_batch(batch,4);seconds=time.perf_counter()-mark
                sampler.abort_prepared()
            actual=digest(canonical_candidates(candidate))
            if expected is None:expected=actual
            assert actual==expected
            rows.append(dict(repeat=repeat,delta_state=value,seconds=seconds))
    assert cache.stats['hits']==hits_before+len(rows),'every delta probe must use a validated cache hit'
    assert digest(catalogue_state(sampler))==before
    sampler.verify_native_catalogue()
    medians={key:median(r['seconds'] for r in rows if r['delta_state']==key) for key in ('0','1')}
    return dict(status='PASS',cache_hits=len(rows),rows=rows,medians=medians,speedup=medians['0']/medians['1'],scope='paired exact-cache-hit candidate prepare, same real prefix/input; abort each probe')
