"""Fail-closed source/build qualification for the E3-only stage2 release."""
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from mstc import native_migration as m

ORIGINAL = Path('/home/yby/mstc/code/orthrus/artifacts/native_final_20261115/releases/E3/protected/THEIA_E3/seed_0/experiment_contract.json')


def contracts():
    old = json.loads(ORIGINAL.read_text())
    new = copy.deepcopy(old)
    new['code_sha256'] = {str(p.relative_to(m.ROOT)):m.file_hash(p)
                          for p in (m.ROOT/'src/mstc').glob('*.py')}
    for path in old['code_sha256']:
        if path not in new['code_sha256']:
            new['code_sha256'][path] = m.file_hash(m.ROOT/path)
    return old, new


def test_qualified_stage2_sources():
    old, new = contracts()
    assert set(m.check_compatibility(old,new)) & m.STAGE2_PATHS


@pytest.mark.parametrize('path', sorted(m.STAGE2_PATHS))
def test_reject_changed_numerical_source(path):
    old, new = contracts()
    new['code_sha256'][path] = '0'*64
    with pytest.raises(ValueError, match='numerical source'):
        m.check_compatibility(old,new)


def test_reject_optimizer_budget_or_original_origin_changes():
    for key,value in [('epochs',5),('seed',1),('lr',.123)]:
        old,new=contracts();new[key]=value
        with pytest.raises(ValueError):m.check_compatibility(old,new)
    old,new=contracts();old['code_sha256']['src/model.py']='0'*64
    with pytest.raises(ValueError,match='source contract'):m.check_compatibility(old,new)


def test_both_binaries_and_build_receipts_are_bound():
    identity=m.runtime_identity()
    assert any('_exact_rows.cpython' in p for p in identity)
    assert any('_rcd_native.cpython' in p for p in identity)
    original=m.file_hash
    with patch.object(m,'file_hash',side_effect=lambda p:'0'*64 if str(p).endswith('exact_rows.cpp') else original(p)):
        with pytest.raises(ValueError,match='build receipt'):m.runtime_identity()


def test_native_audit_counts_actual_calls(monkeypatch):
    from mstc import _exact_rows
    monkeypatch.setenv('MSTC_RUNTIME_NATIVE_AUDIT','1')
    previous=_exact_rows.project_rows
    monkeypatch.setattr(_exact_rows,'project_rows',lambda *a:None)
    counts=m.install_native_call_audit()
    assert counts['project_rows']==0
    _exact_rows.project_rows(None,None,None)
    assert counts['project_rows']==1
