#!/usr/bin/env python3
"""持正式GPU锁执行既有385项回归，逐项记录真实CUDA分配与跳过原因。"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from benchmark_p5_21_long_history import device_guard
from p521_resource_guard import acquire_validation_lock

FILES=['test_p5_21_long_history','test_p5_20_performance','test_p5_19_paired','test_p5_18_rcd_realdata','test_mstc_rcd','test_multiscale_encoder','test_p1_4a_current_assign','test_p1_4b_multiscale_sampler_vectorized','test_p1_4c_scan_scale_vectorized','test_multiscale_sampler','test_no_future_leakage','test_checkpoint_resume','test_checkpoint_cuda_lifecycle','test_final_temporal_semantics','test_test_replay_protocol','test_val_test_data_flow']

def main():
    p=argparse.ArgumentParser();p.add_argument('--physical-gpu-id',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    guard=SimpleNamespace(device='cuda',physical_gpu_id=a.physical_gpu_id)
    device_guard(guard);lease=acquire_validation_lock('cuda',a.physical_gpu_id);device_guard(guard)
    import torch
    import pytest
    torch.set_num_threads(1);assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_device(0);assert torch.empty(1,device='cuda').is_cuda
    a.output.mkdir(exist_ok=False,parents=True)
    class Evidence:
        def __init__(self):self.items=[];self.reports=[];self.allocations={}
        def pytest_collection_finish(self,session):
            self.items=[item.nodeid for item in session.items]
        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self,item):
            cuda='cuda' in item.nodeid.lower() and ('[cuda' in item.nodeid or '-cuda]' in item.nodeid or item.name.startswith('test_cuda'))
            before=torch.cuda.memory_stats().get('allocation.all.allocated',0) if cuda else 0
            yield
            if cuda:self.allocations[item.nodeid]=torch.cuda.memory_stats().get('allocation.all.allocated',0)-before
        def pytest_runtest_logreport(self,report):
            if report.when=='call' or report.outcome=='skipped' or (report.when=='setup' and report.failed):
                self.reports.append(dict(nodeid=report.nodeid,when=report.when,outcome=report.outcome,reason=str(report.longrepr) if report.outcome!='passed' else None))
    evidence=Evidence()
    rc=pytest.main(['-q','-rs','--junitxml='+str(a.output/'junit.xml'),*[f'tests/{x}.py' for x in FILES]],plugins=[evidence])
    payload=dict(pid=os.getpid(),device=torch.cuda.get_device_name(0),visible=os.environ['CUDA_VISIBLE_DEVICES'],torch_version=torch.__version__,cuda_version=torch.version.cuda,collected=len(evidence.items),items=evidence.items,reports=evidence.reports,cuda_allocations=evidence.allocations,exit_code=int(rc))
    payload['counts']={key:sum(r['outcome']==key for r in evidence.reports) for key in ('passed','failed','skipped')}
    payload['cuda_executed']=len(evidence.allocations)
    payload['cuda_all_allocated']=all(v>0 for v in evidence.allocations.values())
    (a.output/'evidence.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:payload[k] for k in ('collected','counts','cuda_executed','cuda_all_allocated')},ensure_ascii=False),flush=True)
    return int(rc) if rc else (0 if payload['cuda_executed']==51 and payload['cuda_all_allocated'] else 2)
if __name__=='__main__':sys.exit(main())
