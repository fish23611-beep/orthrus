"""Exact SIMD byte permutations against frozen fixed-team hashing and hashlib."""
import hashlib,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mstc.native_sampler import _fixed_team_extension,_rotate_extension


@pytest.mark.parametrize('prefix',[b'',b'rcd_sampler_v1|0|16363410|',b'x'*27,b'x'*28,b'x'*107,b'x'*108,b'x'*255])
def test_all_vectorized_digests_exact(prefix,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','avx2')
    nodes=list(range(17000))+[-2**63,-1,2**53+1,2**63-1]
    outputs=[]
    for native in (_fixed_team_extension(),_rotate_extension()):
        cat=native.catalogue_new()
        for node in nodes:native.catalogue_add(cat,0,3,node,0)
        result=native.catalogue_select(cat,prefix,0,3,len(nodes),1,-2,-3,(),4,None)
        assert len(result)==len(nodes)
        for digest,node,_ in result:assert digest==hashlib.blake2b(prefix+str(node).encode(),digest_size=16).digest()
        outputs.append(result)
    assert outputs[0]==outputs[1]


@pytest.mark.parametrize('threads',[1,4,8,16,32])
def test_visibility_layers_and_transaction_exact(threads,monkeypatch):
    monkeypatch.setenv('MSTC_RCD_HASH_BACKEND','avx2')
    outputs=[]
    for native in (_fixed_team_extension(),_rotate_extension()):
        cat=native.catalogue_new()
        for node in range(20000):native.catalogue_add(cat,0,3+node%3,node,node%17)
        def query(timestamp=15):return native.catalogue_select(cat,b'rcd_sampler_v1|0|16363410|',0,3,4,timestamp,3,4,(0,1,2,6,7,8,9,10,11,12),threads,None)
        initial=query();native.catalogue_txn_begin(cat)
        for node in range(0,20000,101):native.catalogue_remove(cat,0,3+node%3,node);native.catalogue_add(cat,0,2,node,node%17)
        during=query();native.catalogue_txn_rollback(cat);restored=query();assert initial==restored
        outputs.append((initial,during,restored,query(0)))
    assert outputs[0]==outputs[1]


def test_explicit_optin_keeps_frozen_backend_default(monkeypatch):
    from mstc.native_sampler import backend
    monkeypatch.setenv('MSTC_RCD_SAMPLER_BACKEND','native');monkeypatch.setenv('MSTC_RCD_TEST_FIXED_TEAM','1')
    monkeypatch.setenv('MSTC_RCD_TEST_ROTATE_SHUFFLE','0');assert backend() is _fixed_team_extension()
    monkeypatch.setenv('MSTC_RCD_TEST_ROTATE_SHUFFLE','1');assert backend() is _rotate_extension()


def test_qualified_test_policy_has_no_numeric_changes(tmp_path,monkeypatch):
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'scripts/launch_e5_test_optimized.py'
    spec=importlib.util.spec_from_file_location('rotate_policy_launch',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def read(path):
        if Path(path).name=='optimization_qualification.json':return dict(fixed_team=True,rotate_shuffle=True,openmp_wait_policy='passive',sampler_threads=16)
        return dict(MSTC_EXACT_PROJECT_BACKEND='graph',MSTC_EXACT_ACCUM_BACKEND='cuda',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    monkeypatch.setattr(module,'read',read);env=module.environment(tmp_path)
    assert env['MSTC_RCD_TEST_ROTATE_SHUFFLE']=='1' and env['MSTC_RCD_TEST_FIXED_TEAM']=='1'
    assert env['OMP_WAIT_POLICY']=='PASSIVE' and env['GOMP_SPINCOUNT']=='0'
    assert env['MSTC_EXACT_PROJECT_BACKEND']=='graph' and env['MSTC_EXACT_ACCUM_BACKEND']=='cuda' and env['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
