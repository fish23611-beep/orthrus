import sys, torch, os
sys.path[:0]=['/home/yby/mstc/code/orthrus-ab-fast/src','/home/yby/mstc/code/orthrus-ab-fast']
from mstc.paired_data import PairedWindowSource, MappedHistory
from mstc.paired_experiment import build, config_for
from mstc.exact_row_linear import _plain_blas_scope
torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
dev=torch.device('cuda:0'); torch.cuda.set_device(dev)
source=PairedWindowSource('THEIA_E3'); out='/tmp/iso'; cfg=config_for('THEIA_E3', out, 'A', 6, 0)
nodes=source.nodes(); model=build(source,cfg,dev,nodes); full=MappedHistory(source,cfg)
b=next(source.batches('val',cfg)).to(dev)
model.eval()
with torch.no_grad(): y1=model(b,full,inference=True)['loss_type'].clone()
print('det after first', torch.are_deterministic_algorithms_enabled(), os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
with _plain_blas_scope():
    pass
print('det after empty scope', torch.are_deterministic_algorithms_enabled(), os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
model.reset_state()
with torch.no_grad(): y2=model(b,full,inference=True)['loss_type'].clone()
print('empty scope exact', torch.equal(y1,y2), (y1-y2).abs().max().item() if not torch.equal(y1,y2) else 0)
# now run a real row-linear scope on dummy tensors
import torch.nn as nn
lin=nn.Linear(100,100).cuda()
x=torch.randn(500,100,device=dev)
from mstc.exact_row_linear import ExactRowLinear
z=ExactRowLinear.apply(x,lin.weight,lin.bias); z.sum().backward()
model.reset_state()
with torch.no_grad(): y3=model(b,full,inference=True)['loss_type'].clone()
print('after row-linear exact', torch.equal(y1,y3), (y1-y3).abs().max().item() if not torch.equal(y1,y3) else 0)
print('det final', torch.are_deterministic_algorithms_enabled(), os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
