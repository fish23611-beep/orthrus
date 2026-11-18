"""Reuse the frozen VAL/Inference protocol with a verified V3 Native build."""
import json
import os
from pathlib import Path
import sys

from mstc.native_sampler import backend
from mstc.paired_experiment import git_commit

audit = Path(os.environ.get('NTA_VAL_AUDIT_TREE', '/tmp/orthrus-nta-val-infer-benchmark-20261118'))
sys.path.append(str(audit / 'scripts'))
import benchmark_nta_val_inference as protocol

native = Path(backend().__file__)
receipt = native.with_name('_rcd_native.build.json')
if git_commit() not in protocol.BINARIES:
    protocol.BINARIES[git_commit()] = json.loads(receipt.read_text())['binary_sha256']
sys.exit(protocol.main())
