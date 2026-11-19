import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('THEIA_E3', 'THEIA_E5')
PLANS = {dataset: json.loads((ROOT / 'evidence/plans' / f'{dataset}.json').read_text())
         for dataset in DATASETS}
OVERRUNS = {'TRAIN', 'VAL', 'M1', 'M0', 'TOTAL'}
ALERTS = {'GPU_SHARED_COMPUTE', 'HOST_MEMORY_LOW', 'WORKER_RSS_WARNING', 'WORKER_RSS_HIGH',
          'GPU_MEMORY_LOW', 'DATA_DISK_LOW', 'IO_PRESSURE', 'CPU_PRESSURE'}


@pytest.fixture
def mock_runtime(tmp_path):
    def executable(name, body):
        path = tmp_path / name
        path.write_text(f'#!{sys.executable}\n' + body)
        path.chmod(0o755)
        return path

    executable('findmnt', "print('/mnt/datadisk')\n")
    executable('nvidia-smi', f"""
import sys
gpus = {[(p['gpu_index'], p['gpu_uuid'], p['pci_bus']) for p in PLANS.values()]!r}
if any('query-compute-apps' in arg for arg in sys.argv):
    for index, uuid, _ in gpus:
        print(f'{{900000 + index}}, {{uuid}}, 23000')
else:
    target = sys.argv[sys.argv.index('-i') + 1]
    index, uuid, bus = next(gpu for gpu in gpus if target in (str(gpu[0]), gpu[1]))
    row = f'{{index}}, {{uuid}}, {{bus}}'
    if any('memory.free' in arg for arg in sys.argv):
        row += ', 32, 23968, 100, 100'
    print(row)
""")
    observer = executable('observer', """
from pathlib import Path
import subprocess
import sys
from time import sleep
if sys.argv[1] == "-c":
    raise SystemExit(subprocess.call([sys.executable, *sys.argv[1:]]))
script = Path(sys.argv.pop(1))
sys.path.insert(0, str(script.parent))
import pilotctl
def high_pressure(_):
    return dict(mem_available_mib=64, disk_free_gib=1, swap_total_mib=1024, swap_free_mib=0,
                pressure=dict(cpu=dict(some=dict(avg10=99)), io=dict(full=dict(avg10=99))))
real_worker = pilotctl.worker
def worker(pid, stat):
    return dict(real_worker(pid, stat), rss_mib=64000, elapsed_seconds=100000)
pilotctl.host = high_pressure
pilotctl.worker = worker
pilotctl.sleep = lambda _: sleep(.02)
if script.stem == 'joint':
    import joint
    joint.sleep = lambda _: sleep(.03)
    joint.main()
else:
    raise SystemExit(pilotctl.main())
""")
    runner = executable('runner', """
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns, sleep

out = Path(sys.argv[sys.argv.index('--output') + 1])
out.mkdir()
plan = json.loads(Path(os.environ['NTA_PILOT_PLAN']).read_text())
dataset = sys.argv[sys.argv.index('--dataset') + 1]
epoch_count = 1 if '--one-epoch-pilot' in sys.argv else 6

def put(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item))
    return hashlib.sha256(path.read_bytes()).hexdigest()

def status(stage, budget, **kw):
    phases = {'M1_FREEZE': 'M1', 'M0_FREEZE': 'M0'}
    began = monotonic_ns() - (plan['budget_s'].get(phases.get(budget, budget), 0) + 100) * 10**9
    row = dict(stage=stage, budget_phase=budget, stage_started_ns=began,
               observed_ns=monotonic_ns(), elapsed_seconds=plan['budget_s']['TOTAL'] + 100, **kw)
    put(out / 'status.tmp', row)
    (out / 'status.tmp').replace(out / 'status.json')
    with (out / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\\n')
    sleep(.27)

put(out / 'mapping.json', dict(uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                               physical_index=int(os.environ['NTA_GPU_INDEX']), pid=os.getpid()))
status('TRAIN', 'TRAIN')
if os.environ.get('MOCK_FAILURE_DATASET') == dataset:
    error = OSError(5, 'synthetic unreadable input')
    status('FAILED', 'TRAIN', interrupted_stage='TRAIN', error=repr(error))
    raise error
status('VAL', 'VAL')
status('M1_FREEZE_COMPLETE', 'M1_FREEZE')
status('M0_FREEZE_COMPLETE', 'M0_FREEZE')
contract = dict(dataset=dataset, seed=0, bounded=False, device='cuda:0',
                sampler_runtime=dict(binary_sha256=plan['native_sha256'], threads=plan['threads']),
                config_hash=plan['m1_config_hash'], config=dict(detection=dict(gnn_training=dict(num_epochs=epoch_count))))
contract_sha = put(out / 'experiment_contract.json', contract)
train, val = (plan['events'][key] for key in ('train', 'val'))
put(out / 'M1/training_manifest.json', dict(complete=True, epochs=[
    dict(epoch=epoch, train_events=train, train_batches=plan['batches'], val_events=val)
    for epoch in range(1, epoch_count + 1)]))
profiles = {}
for tag in ('M0', 'M1'):
    checkpoint = out / 'frozen' / tag / 'checkpoint.pt'
    digest = put(checkpoint, dict(synthetic=True))
    raw_digest = put(checkpoint.parent / 'normal_val_raw.npy', [])
    profiles[tag] = dict(val_events=val, checkpoint=dict(path=str(checkpoint), sha256=digest),
                         raw_val_sha256=raw_digest, modes={})
put(out / 'frozen_evaluation.json', dict(stage='FROZEN_EVALUATION', test_read=False,
                                        contract_sha256=contract_sha, profiles=profiles))
status('COMPLETE', 'M0_FREEZE')
""")
    return dict(os.environ, PATH=str(tmp_path) + ':' + os.environ['PATH'], NTA_PYTHON=str(runner),
                NTA_MONITOR_PYTHON=str(observer), NTA_V3_ARTIFACT_ROOT=str(tmp_path),
                DUAL_START_GATE=str(tmp_path / 'missing-old-start-gate'), NTA_TRAIN_SECONDS='0.001',
                NTA_VAL_SECONDS='0.001', NTA_M1_FREEZE_SECONDS='0.001', NTA_M0_FREEZE_SECONDS='0.001',
                NTA_TOTAL_SECONDS='0.001')


def acceptance(receipt):
    limit = time.monotonic() + 15
    while not (receipt / 'acceptance.exit').exists():
        assert time.monotonic() < limit, (receipt / 'run.log').read_text()
        time.sleep(.05)
    report = json.loads((receipt / 'acceptance.json').read_text())
    assert report['shell_exit'] == int((receipt / 'exit_code').read_text())
    assert report['resource_monitor_ok']
    assert ALERTS <= set(report['resource_alerts'])
    assert all(not (receipt / name).exists() for name in ('timeout.json', 'resource-stop.json', 'joint-stop.json'))
    samples = [json.loads(row) for row in (receipt / 'gpu-host.jsonl').read_text().splitlines()]
    assert any(row.get('gpu', {}).get('compute_util_pct') == 100 and row['worker']['threads'] > 0 for row in samples)
    return report


@pytest.mark.parametrize('dataset,mode,launcher', [
    ('THEIA_E3', '--one-epoch-pilot', 'evidence/production-launch.sh'),
    ('THEIA_E5', '--one-epoch-pilot', 'evidence/production-launch.sh'),
    ('THEIA_E5', '--one-epoch-pilot', 'scripts/launch_mstc_rcd_nta.sh'),
])
def test_single_card_keeps_running_under_pressure(tmp_path, mock_runtime, dataset, mode, launcher):
    mock_runtime['NTA_PILOT_PLAN'] = str(ROOT / 'evidence/plans' / f'{dataset}.json')
    output = tmp_path / dataset
    subprocess.run(['bash', ROOT / launcher, 'train', dataset, '0', output, mode],
                   env=mock_runtime, check=True, capture_output=True, timeout=10)
    report = acceptance(output.with_suffix('.launcher'))
    assert report['complete'] and report['shell_exit'] == 0
    assert OVERRUNS == set(report['budget_overruns_s'])
    assert report['bound']['uuid'] == PLANS['THEIA_E3']['gpu_uuid']
    print(dataset, 'single GPU', report['shell_exit'], report['resource_alerts'], sorted(report['budget_overruns_s']))


@pytest.mark.parametrize('mode,failing', [('pilot', None), ('train', None), ('pilot', 'THEIA_E5')])
def test_dual_workers_are_independent(tmp_path, mock_runtime, mode, failing):
    output = tmp_path / 'dual'
    if failing:
        mock_runtime['MOCK_FAILURE_DATASET'] = failing
    run = subprocess.run(['bash', ROOT / 'evidence/launch.sh', mode, output], env=mock_runtime,
                         capture_output=True, text=True, timeout=15)
    assert run.returncode == (1 if failing else 0), run.stderr
    for dataset in DATASETS:
        receipt = output / f'{dataset}.launcher'
        report = acceptance(receipt)
        assert report['bound']['uuid'] == PLANS[dataset]['gpu_uuid']
        if dataset == failing:
            assert not report['complete']
            assert report['shell_exit'] == 1 and report['interrupted_stage'] == 'TRAIN'
            assert 'synthetic unreadable input' in report['failure_reason']
            assert 'Traceback' in (receipt / 'run.log').read_text()
        else:
            assert report['complete'] and report['shell_exit'] == 0
            assert OVERRUNS == set(report['budget_overruns_s'])
        print(dataset, mode, report['shell_exit'], report['resource_alerts'], sorted(report['budget_overruns_s']))
    shared = [json.loads(row) for row in (output / 'shared-host.jsonl').read_text().splitlines()]
    assert any(set(row['workers']) == set(DATASETS) and row['sum_rss_mib'] == 128000
               and {'JOINT_MEM_CRITICAL', 'JOINT_DISK_LOW', 'JOINT_IO_STALL'} <= set(row['alerts'])
               for row in shared)
    print('dual shared sample', next(row for row in shared if len(row['workers']) == 2))
