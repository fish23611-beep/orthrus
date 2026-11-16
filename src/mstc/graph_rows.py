"""Bounded CUDA graphs of the original per-row ATen linear calls.

Each replay recomputes from current input values and the live parameter storage.
Only execution graphs and scratch buffers persist; no encoded row is reused.
Fixed 64-row tiles bound graph count; at most 63 discarded tail rows avoid an
unbounded graph per possible row count. Results are copied to owned outputs.
"""
from collections import OrderedDict
from dataclasses import dataclass
import threading
import time
import torch

_TILE=64
_LIMIT=16
_CACHE=OrderedDict()
_LOCK=threading.RLock()
STATS=dict(captures=0,replays=0,capture_seconds=0.,padded_rows=0,active_rows=0)


@dataclass
class GraphRows:
    graph:object
    features:torch.Tensor
    output:torch.Tensor
    weight_storage:torch.Tensor
    bias_storage:object


def project_rows(native,features,weight,bias):
    if (not features.is_cuda or not features.is_contiguous() or not weight.is_contiguous()
            or features.ndim!=2 or weight.ndim!=2 or features.size(0)<2*_TILE
            or features.storage_offset()!=0 or weight.storage_offset()!=0
            or (bias is not None and (not bias.is_contiguous() or bias.storage_offset()!=0 or bias.ndim!=1 or bias.numel()!=weight.size(0)))):
        return native.project_rows(features,weight,bias)
    if torch.cuda.is_current_stream_capturing():
        return native.project_rows(features,weight,bias)
    key=(str(features.device),features.dtype,features.size(1),tuple(weight.shape),weight.dtype,
         weight.data_ptr(),None if bias is None else bias.data_ptr())
    with _LOCK,torch.cuda.device(features.device),torch.no_grad():
        entry=_CACHE.pop(key,None)
        if entry is None:
            mark=time.perf_counter()
            staging=torch.zeros((_TILE,features.size(1)),dtype=features.dtype,device=features.device)
            # Warm the exact same ATen/cuBLAS operations before capture.
            capture_stream=torch.cuda.Stream(device=features.device)
            capture_stream.wait_stream(torch.cuda.current_stream(features.device))
            with torch.cuda.stream(capture_stream):
                native.project_rows(staging,weight,bias)
            torch.cuda.synchronize(features.device)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=capture_stream):
                output=native.project_rows(staging,weight,bias)
            entry=GraphRows(graph,staging,output,weight.detach(),None if bias is None else bias.detach())
            STATS['captures']+=1;STATS['capture_seconds']+=time.perf_counter()-mark
        _CACHE[key]=entry
        while len(_CACHE)>_LIMIT:_CACHE.popitem(last=False)
        result=torch.empty((features.size(0),weight.size(0)),dtype=features.dtype,device=features.device)
        for left in range(0,features.size(0),_TILE):
            take=min(_TILE,features.size(0)-left)
            entry.features[:take].copy_(features[left:left+take])
            if take<_TILE:entry.features[take:].zero_()
            entry.graph.replay()
            result[left:left+take].copy_(entry.output[:take])
            STATS['replays']+=1;STATS['padded_rows']+=_TILE-take;STATS['active_rows']+=take
        return result
