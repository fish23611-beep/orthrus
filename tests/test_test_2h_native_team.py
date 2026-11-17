"""Native exact-reduction differential, including visibility and transactions."""
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mstc.native_sampler import _extension,_fixed_team_extension


@pytest.mark.parametrize('threads',[1,4,8,16])
def test_native_team_exact_selection_and_rollback(threads,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','avx2')
    modules=(_extension(),_fixed_team_extension())
    outputs=[]
    for native in modules:
        cat=native.catalogue_new()
        for node in range(17000):native.catalogue_add(cat,0,3,node,node%17)
        for node in range(17000,19000):native.catalogue_add(cat,0,4,node,node%19)
        def query(timestamp=100,excluded=()):
            return native.catalogue_select(cat,b'rcd_sampler_v1|0|16363410|',0,3,4,timestamp,3,4,excluded,threads,None)
        initial=query();native.catalogue_txn_begin(cat)
        for node in range(0,17000,103):
            native.catalogue_remove(cat,0,3,node);native.catalogue_add(cat,0,4,node,node%17)
        during=query(excluded=(0,2,6,12,18,21,30,31,32))
        invisible=query(timestamp=0)
        native.catalogue_txn_rollback(cat)
        restored=query();assert initial==restored
        outputs.append((initial,during,invisible,restored))
    assert outputs[0]==outputs[1]


def test_fixed_team_keeps_audit_enumeration_order():
    results=[]
    for native in (_extension(),_fixed_team_extension()):
        cat=native.catalogue_new()
        for node in range(9000):native.catalogue_add(cat,0,2,node,0)
        observed=[]
        selected=native.catalogue_select(cat,b'rcd_sampler_v1|0|16363410|',0,2,4,1,-1,-2,(),16,
                                         lambda node,digest:observed.append((node,digest)))
        results.append((selected,observed))
    assert results[0]==results[1]
