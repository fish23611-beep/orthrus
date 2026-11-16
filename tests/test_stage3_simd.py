"""AVX2 digests match hashlib for full signed-ID range and block boundaries."""
import hashlib
import os
from pathlib import Path
import random
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mstc import _rcd_native as native


@pytest.mark.parametrize('length',[0,1,28,85,106,107,108,109,110,127,128,129,235,256,1024])
def test_fourway_payloads_and_scalar_fallback(monkeypatch,length):
    r=random.Random(320+length)
    ids=[-(2**63),2**63-1,-1,0,1,9,10,99,100,*[r.randrange(-(2**63),2**63) for _ in range(137)]]
    prefix=bytes(r.randrange(256) for _ in range(length))
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','avx2')
    assert native.hash_backend()=='avx2'
    actual=native.rank_many(prefix,ids)
    expected=[hashlib.blake2b(prefix+str(n).encode(),digest_size=16).digest() for n in ids]
    assert actual==expected
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','scalar')
    assert actual==native.rank_many(prefix,ids)


def test_topk_exact_across_vector_tail_threads_and_ties(monkeypatch):
    cat=native.catalogue_new()
    for i in range(18001):native.catalogue_add(cat,0,4,i,10)
    for i in range(100):native.catalogue_add(cat,0,3,i+20000,10)
    baseline=None
    for backend in ('scalar','avx2'):
        monkeypatch.setenv('MSTC_RCD_HASH_BACKEND',backend)
        for threads in (1,2,8):
            out=native.catalogue_select(cat,b'rcd_sampler_v1|0|12345|',0,4,4,100,-1,-2,(13,14,15),threads,None)
            if baseline is None:baseline=out
            assert out==baseline
    expected=sorted((hashlib.blake2b(b'rcd_sampler_v1|0|12345|'+str(i).encode(),digest_size=16).digest(),i,0) for i in range(18001) if i not in (13,14,15))[:4]
    assert baseline==expected


def test_invalid_backend_rejected(monkeypatch):
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','approximate')
    with pytest.raises(RuntimeError,match='must be scalar or avx2'):native.hash_backend()
