"""P5-21 隔离验证公共函数；不被正式训练导入。"""
from collections import defaultdict
import hashlib
import random
import sys

import numpy as np
import torch

BASE_COMMIT='ff1181ad9b51b55fb329d75edf80225f4c9d00bb'
CATALOGUE_FIELDS=('nodes','pools','last_key','positive_time','positives')


def digest(value):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            x=v.detach().cpu().contiguous();h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict) and set(v)==set(CATALOGUE_FIELDS):
            # Hash fixed-width catalogue data in bounded chunks, avoiding one
            # numpy conversion per tiny feature tensor in long-history traces.
            h.update(b'catalogue-packed-v1')
            ids=sorted(v['nodes'])
            for left in range(0,len(ids),4096):
                chunk=ids[left:left+4096]
                meta=np.asarray([(node,v['nodes'][node]['type'],v['nodes'][node]['count'],v['nodes'][node]['first_t']) for node in chunk],dtype=np.int64)
                h.update(meta.tobytes())
                for side in (0,1):
                    present=[node for node in chunk if side in v['nodes'][node]['features']]
                    h.update(np.asarray(present,dtype=np.int64).tobytes())
                    if present:visit(torch.stack([v['nodes'][node]['features'][side] for node in present]))
            for role in sorted(v['pools']):
                visit(role);h.update(np.asarray(sorted(v['pools'][role]),dtype=np.int64).tobytes())
            visit(v['last_key']);visit(v['positive_time']);visit(v['positives'])
        elif isinstance(v,dict):
            for key in sorted(v,key=repr):visit(key);visit(v[key])
        elif isinstance(v,(set,frozenset)):
            for x in sorted(v,key=repr):visit(x)
        elif isinstance(v,(tuple,list)):
            for x in v:visit(x)
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()


def rng_state(device='cpu'):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [])


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def catalogue_state(sampler):return {name:getattr(sampler,name) for name in CATALOGUE_FIELDS}


def restore_catalogue(sampler,state):
    # Authoritative fields only. Derived optimized indices must be rebuilt from
    # exactly this visible prefix; no future event or previous epoch can leak.
    sampler.reset_state()
    for name in CATALOGUE_FIELDS:setattr(sampler,name,state[name])
    if hasattr(sampler,'rebuild_activity_index'):sampler.rebuild_activity_index()


def specs_for(source,cfg,split='train'):
    size=cfg.detection.gnn_training.encoder.batch_size
    return [(h,left,min(left+size,h['selected_events'])) for h in source.active if h['split']==split
            for left in range(0,h['selected_events'],size)]


def batch_at(source,cfg,spec):
    h,left,right=spec;b=source.rows(h,slice(left,right),cfg)
    b.edge_index=torch.stack((b.src,b.dst));return b


def canonical_history(model):return model.encoder.history_state_dict()


def canonical_candidates(candidate):
    return dict(edge_index=candidate.edge_index,mask=candidate.mask,x_src=candidate.x_src,
                x_dst=candidate.x_dst,reasons=candidate.reasons,
                diagnostics={k:v for k,v in candidate.diagnostics.items() if k!='candidate_seconds'})


def tree_errors(a,b,path='root'):
    """Discrete structures and floating values both require exact equality."""
    maximum=dict(max_absolute_error=0.,max_relative_error=0.,tensors=0)
    def compare(x,y,key):
        if isinstance(x,torch.Tensor):
            if not isinstance(y,torch.Tensor) or x.shape!=y.shape or x.dtype!=y.dtype:raise AssertionError(key+' tensor metadata')
            xx,yy=x.detach().cpu(),y.detach().cpu()
            if xx.is_floating_point() and xx.numel():
                delta=(xx.double()-yy.double()).abs()
                maximum['max_absolute_error']=max(maximum['max_absolute_error'],float(delta.max()))
                rel=delta/xx.double().abs().clamp_min(torch.finfo(torch.float64).tiny)
                maximum['max_relative_error']=max(maximum['max_relative_error'],float(rel.max()))
            maximum['tensors']+=1
            if not torch.equal(xx,yy):raise AssertionError(key+' 非零误差 '+str(maximum))
        elif isinstance(x,np.ndarray):
            if not np.array_equal(x,y):raise AssertionError(key+' RNG array')
        elif isinstance(x,dict):
            if x.keys()!=y.keys():raise AssertionError(key+' keys')
            for k in x:compare(x[k],y[k],key+'/'+str(k))
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):raise AssertionError(key+' length')
            for i,(xx,yy) in enumerate(zip(x,y)):compare(xx,yy,key+'/'+str(i))
        elif isinstance(x,(set,frozenset)):
            if x!=y:raise AssertionError(key+' set')
        elif x!=y:raise AssertionError(key+' value')
    compare(a,b,path);return maximum


def index_bytes(sampler):
    seen=set()
    def size(v):
        if id(v) in seen:return 0
        seen.add(id(v));s=sys.getsizeof(v)
        if isinstance(v,dict):s+=sum(size(k)+size(x) for k,x in v.items())
        elif isinstance(v,(set,list,tuple)):s+=sum(size(x) for x in v)
        return s
    return sum(size(getattr(sampler,name)) for name in ('_activity_pools','_active_buckets','_roles_by_node') if hasattr(sampler,name))


def pack_catalogue(state):
    """Copy exact catalogue values into a few tensors; no tiny-storage ZIP storm."""
    ids=sorted(state['nodes']);metadata=torch.empty((len(ids),4),dtype=torch.int64)
    for left in range(0,len(ids),4096):
        chunk=ids[left:left+4096]
        metadata[left:left+len(chunk)]=torch.tensor([(node,state['nodes'][node]['type'],state['nodes'][node]['count'],state['nodes'][node]['first_t']) for node in chunk],dtype=torch.int64)
    features={}
    for side in (0,1):
        indices=[i for i,node in enumerate(ids) if side in state['nodes'][node]['features']]
        if not indices:continue
        first=state['nodes'][ids[indices[0]]]['features'][side]
        values=torch.empty((len(indices),*first.shape),dtype=first.dtype)
        for left in range(0,len(indices),4096):
            chunk=indices[left:left+4096]
            values[left:left+len(chunk)]=torch.stack([state['nodes'][ids[i]]['features'][side] for i in chunk])
        features[side]=dict(indices=torch.tensor(indices,dtype=torch.long),values=values)
    return dict(version=1,metadata=metadata,features=features,
                pools={role:torch.tensor(sorted(nodes),dtype=torch.long) for role,nodes in state['pools'].items()},
                last_key=state['last_key'],positive_time=state['positive_time'],positives=state['positives'])


def unpack_catalogue(packed):
    nodes={};ids=[]
    for left in range(0,packed['metadata'].size(0),4096):
        for node,kind,count,first in packed['metadata'][left:left+4096].tolist():
            ids.append(node);nodes[node]=dict(type=kind,count=count,first_t=first,features={})
    for side,block in packed['features'].items():
        for row,index in enumerate(block['indices'].tolist()):nodes[ids[index]]['features'][side]=block['values'][row]
    return dict(nodes=nodes,pools=defaultdict(set,{role:set(pool.tolist()) for role,pool in packed['pools'].items()}),
                last_key=packed['last_key'],positive_time=packed['positive_time'],positives=packed['positives'])


def load_snapshot(path):
    snapshot=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if 'catalogue_packed' in snapshot:snapshot['catalogue']=unpack_catalogue(snapshot.pop('catalogue_packed'))
    return snapshot
