"""Opt-in exact selection cache, keyed by complete causal input prefix.

Only (distance,node) is persisted. Features, masks, graph history, model outputs,
losses and gradients are rebuilt by the original sampler/model on every call.
A cache entry becomes visible only after the prepared transaction commits.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

PREFIX_ROOT = hashlib.sha256(b'mstc-rcd-exact-prefix-v1').digest()
FIELDS = ('edge_index','edge_type','t','global_event_index','src_type','dst_type','x_src','x_dst')


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def batch_fingerprint(batch):
    h=hashlib.sha256(b'candidate-input-v1')
    for name in FIELDS:
        value=getattr(batch,name).detach().cpu().contiguous()
        h.update(name.encode());h.update(str((value.dtype,tuple(value.shape))).encode());h.update(value.numpy().tobytes())
    return h.digest()


def next_prefix(previous,batch_digest):
    return hashlib.sha256(previous+batch_digest).digest()


class SelectionSession:
    def __init__(self,cache,key,metadata,n,k,loaded):
        self.cache,self.key,self.metadata=cache,key,metadata
        self.n,self.k,self.loaded=n,k,loaded
        self.rows=None if loaded is not None else np.full((n,k,2),-1,dtype=np.int64)

    def selection(self,index,sampler,eid):
        if self.loaded is None:return None
        row=self.loaded[index]
        # BLAKE2b is recomputed only for the selected IDs. This is exact, with
        # original input bytes; no quantized hashes or reused representations.
        return [(int(distance),sampler._rank(eid,int(node)),int(node))
                for distance,node in row.tolist() if node>=0]

    def record(self,index,selected):
        if self.rows is not None:
            for slot,(distance,rank,node) in enumerate(selected):
                self.rows[index,slot]=(distance,node)

    def commit(self):
        if self.rows is not None:self.cache.store(self.key,self.metadata,self.rows)


class ExactCandidateCache:
    def __init__(self,root,identity,max_bytes=4*1024**3):
        if max_bytes<0:raise ValueError('cache capacity must be nonnegative')
        self.identity=identity;self.namespace=object_sha256(identity)
        self.base=Path(root)
        self.root=self.base/self.namespace;self.root.mkdir(parents=True,exist_ok=True)
        self.max_bytes=max_bytes
        self.stats=dict(hits=0,misses=0,invalid=0,writes=0,capacity_fallback=0,read_seconds=0.,write_seconds=0.)
        path=self.root/'identity.json'
        encoded=json.dumps(identity,sort_keys=True,ensure_ascii=False,indent=2)+'\n'
        if path.exists() and path.read_text()!=encoded:raise ValueError('cache namespace identity mismatch')
        if not path.exists():self._atomic_text(path,encoded)

    @staticmethod
    def _atomic_text(path,text):
        fd,temp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
        try:
            with os.fdopen(fd,'w') as f:f.write(text);f.flush();os.fsync(f.fileno())
            os.replace(temp,path)
        finally:
            if os.path.exists(temp):os.unlink(temp)

    def begin(self,prefix,batch,k,version,seed):
        fingerprint=batch_fingerprint(batch)
        following=next_prefix(prefix,fingerprint)
        metadata=dict(namespace=self.namespace,prefix=prefix.hex(),input_sha256=fingerprint.hex(),k=int(k),
                      version=version,seed=int(seed),events=int(batch.edge_index.shape[1]))
        key=object_sha256(metadata);directory=self.root/key[:2]
        header=directory/(key+'.json');body=directory/(key+'.npy');loaded=None
        mark=time.perf_counter()
        if header.exists():
            try:
                recorded=json.loads(header.read_text())
                if recorded['metadata']!=metadata or file_sha256(body)!=recorded['body_sha256']:
                    raise ValueError('cache body/metadata mismatch')
                loaded=np.load(body,mmap_mode='r',allow_pickle=False)
                if loaded.dtype!=np.int64 or loaded.shape!=(metadata['events'],k,2):raise ValueError('cache layout')
                distances,nodes=loaded[:,:,0],loaded[:,:,1]
                valid=nodes>=0
                if ((distances<0)!=~valid).any() or ((nodes<0)&(nodes!=-1)).any():raise ValueError('cache sentinel')
                if valid.shape[1]>1 and ((~valid[:,:-1])&valid[:,1:]).any():raise ValueError('cache slot order')
            except (OSError,ValueError,KeyError,TypeError,EOFError):
                self.stats['invalid']+=1;loaded=None
        self.stats['read_seconds']+=time.perf_counter()-mark
        self.stats['hits' if loaded is not None else 'misses']+=1
        return SelectionSession(self,key,metadata,metadata['events'],k,loaded),following

    def store(self,key,metadata,rows):
        mark=time.perf_counter();directory=self.root/key[:2];directory.mkdir(exist_ok=True)
        body=directory/(key+'.npy');header=directory/(key+'.json')
        with (self.base/'writer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            usage=self.base/'usage.json'
            # Account committed bodies and any orphan produced by a crashed
            # writer. Scanning is needed only for a new namespace/process.
            if not hasattr(self,'_disk_bytes'):
                self._disk_bytes=sum(p.stat().st_size for p in self.base.glob('*/*/*.npy'))
            if usage.exists():
                self._disk_bytes=max(self._disk_bytes,json.loads(usage.read_text())['bytes'])
            old=body.stat().st_size if body.exists() else 0
            if self._disk_bytes-old+rows.nbytes+512>self.max_bytes:
                self.stats['capacity_fallback']+=1;return
            fd,temp=tempfile.mkstemp(prefix='.pending-',dir=directory)
            try:
                with os.fdopen(fd,'wb') as f:np.save(f,rows,allow_pickle=False);f.flush();os.fsync(f.fileno())
                digest=file_sha256(temp);size=Path(temp).stat().st_size
                os.replace(temp,body)
                self._atomic_text(header,json.dumps(dict(metadata=metadata,body_sha256=digest),sort_keys=True)+'\n')
                self._disk_bytes+=size-old
                self._atomic_text(usage,json.dumps(dict(bytes=self._disk_bytes))+'\n')
                self.stats['writes']+=1
            finally:
                if os.path.exists(temp):os.unlink(temp)
        self.stats['write_seconds']+=time.perf_counter()-mark


def attach_candidate_cache(sampler,source,cfg,root,split=None,max_bytes=4*1024**3):
    """Hash actual normal data once per attachment, never infer content from mtime.

    This one-time I/O is intentionally measurable and must be included in ETA.
    Configuration and numerical sampler source bytes invalidate old namespaces.
    """
    from .experiment_utils import sanitized_config
    if sampler.last_key is not None or sampler.nodes or sampler.pools:
        raise ValueError('attach cache before reset/replay, never after an unhashed prefix')
    started=time.perf_counter()
    identity=dict(version='exact-selection-cache-v1',sampler_version=sampler.version,seed=sampler.seed,
                  configuration=sanitized_config(cfg),dataset=source.identity(),
                  dataset_sha256={h['path']:file_sha256(h['path']) for h in source.headers},
                  sampler_sha256=file_sha256(Path(__file__).with_name('rcd_sampler.py')),
                  native_source_sha256=file_sha256(Path(__file__).parent/'native/rcd_native.cpp'),
                  cache_source_sha256=file_sha256(Path(__file__)),
                  delta_source_sha256=file_sha256(Path(__file__).with_name('delta_set.py')),
                  native_headers_sha256={p.name:file_sha256(p) for p in (Path(__file__).parent/'native').glob('rcd_*.h')})
    cache=ExactCandidateCache(root,identity,max_bytes=max_bytes)
    sampler._candidate_cache=cache
    # Attachment is permitted only before consuming the first event. A replay
    # prefix must be hashed while it is observed; last_key alone is insufficient.
    cache.stats['identity_build_seconds']=time.perf_counter()-started
    return cache
