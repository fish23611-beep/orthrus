from copy import deepcopy
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from migrate_verified_e5_a import validate_contract, ALLOWED


def contracts():
    old = dict(dataset='THEIA_E5',seed=0,epochs=6,batch_size=512,
               code_sha256={p:'old' for p in ALLOWED if not p.endswith('exact_row_linear.py')})
    new = deepcopy(old)
    new['code_sha256'] = {p:'new' for p in ALLOWED}
    return old,new


def test_exact_source_delta_only():
    old,new = contracts()
    assert set(validate_contract(old,new)) == ALLOWED


@pytest.mark.parametrize('field,value',[('dataset','THEIA_E3'),('seed',1),('epochs',3),('batch_size',256)])
def test_configuration_or_dataset_change_refused(field,value):
    old,new = contracts();new[field]=value
    with pytest.raises(ValueError,match='non-code'):
        validate_contract(old,new)


def test_unvalidated_source_change_refused():
    old,new=contracts();new['code_sha256']['src/model.py']='unvalidated'
    with pytest.raises(ValueError,match='unexpected code'):
        validate_contract(old,new)
