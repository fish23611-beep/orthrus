"""验证任务资源互斥；不向正式进程发送信号，不是执行授权机制。"""
import fcntl
from pathlib import Path


class ValidationLease:
    def __init__(self,handles):self.handles=handles
    def close(self):
        for handle in reversed(self.handles):handle.close()
        self.handles=[]
    def __del__(self):self.close()


def acquire_validation_lock(device='cpu',physical_gpu_id=None,path=None):
    # All memory-heavy replay/CPU/CUDA validation serializes. CUDA additionally
    # shares the formal launcher's mutex, preventing the import/allocation race.
    targets=[Path(path)] if path is not None else [Path('/tmp/p5_21_cpu_validation.lock')]
    if path is None and device=='cuda':targets.append(Path(f'/tmp/p5_19_gpu_{physical_gpu_id}.lock'))
    handles=[]
    try:
        for target in targets:
            handle=target.open('a');handles.append(handle)
            try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('已有验证或正式任务持有资源锁，拒绝并发：'+str(target))
    except BaseException:
        for handle in handles:handle.close()
        raise
    return ValidationLease(handles)
