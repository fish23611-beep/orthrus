"""Verify the CUDA driver mapping before the model allocates on cuda:0."""
import ctypes
import os
import subprocess
import uuid


def cuda_mapping(torch):
    if 'NTA_GPU_INDEX' not in os.environ:
        target = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        row = subprocess.check_output(
            ['nvidia-smi', '-i', target, '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader,nounits'],
            text=True, timeout=5)
        index, gpu_uuid, bus = (field.strip() for field in row.strip().split(','))
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu_uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                          NTA_GPU_INDEX=index, NTA_GPU_BUS=bus)
    expected = os.environ['CUDA_VISIBLE_DEVICES']
    driver = ctypes.CDLL('libcuda.so.1')

    def checked(code):
        if code:
            raise RuntimeError(f'CUDA driver error {code}')

    checked(driver.cuInit(0))
    count = ctypes.c_int()
    checked(driver.cuDeviceGetCount(ctypes.byref(count)))
    if count.value != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError('CUDA 必须只暴露一块设备')
    handle = ctypes.c_int()
    checked(driver.cuDeviceGet(ctypes.byref(handle), 0))
    raw = (ctypes.c_ubyte * 16)()
    checked(driver.cuDeviceGetUuid_v2(ctypes.byref(raw), handle))
    actual = 'GPU-' + str(uuid.UUID(bytes=bytes(raw)))
    if actual.lower() != expected.lower():
        raise RuntimeError(f'逻辑 cuda:0 映射到 {actual}，预期 {expected}')
    torch.cuda.set_device(0)
    return dict(physical_index=int(os.environ['NTA_GPU_INDEX']), uuid=actual,
                pci_bus=os.environ['NTA_GPU_BUS'], torch_logical='cuda:0', pid=os.getpid(),
                cuda_visible_devices=expected)
