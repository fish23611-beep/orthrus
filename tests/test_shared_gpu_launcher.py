"""仅用替身测试启动资源策略；不访问 GPU，不运行训练。"""
import os
from pathlib import Path
import subprocess
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/launch_p5_19_paired_training.sh'


@pytest.fixture
def launch(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    scripts = {
        'nvidia-smi': '''case "$*" in
*query-compute-apps*) printf '%s' "${TEST_BUSY:-}";;
*memory.free*) printf '%s\\n' "${TEST_FREE:-1000}";;
*) echo mock-gpu;;
esac''',
        'flock': 'echo "$*" >> "$TEST_FLOCK_LOG"; exit "${TEST_LOCK_RC:-0}"',
        'df': '''if [[ "$1" == -PB1 ]]; then
printf 'Filesystem 1B-blocks Used Available Use%% Mounted\\nmock 999999999999 0 %s 0 /\\n' "${TEST_DISK:-999999999999}"
else echo mock-disk; fi''',
        'awk': '''case "$*" in
*/MemAvailable:/*) echo "${TEST_MEM:-999999999}";;
*) /usr/bin/awk "$@";;
esac''',
        'fake-python': 'printf "%s\\n" "$@"; exit 7',
    }
    for name, body in scripts.items():
        path = bin_dir / name
        path.write_text('#!/usr/bin/env bash\n' + body + '\n')
        path.chmod(0o755)

    def run(shared='1', dataset='THEIA_E3', gpu='0', mode='B', conflict=False, **env):
        root = tmp_path / 'output'
        if conflict:
            (root / dataset / 'seed_0').mkdir(parents=True)
        result = subprocess.run(
            ['bash', str(SCRIPT), '--dataset', dataset, '--physical-gpu-id', gpu,
             '--mode', mode, '--output-root', str(root), '--epochs', '6',
             '--resume-run', '/protected', '--migration-receipt', '/receipt',
             '--expected-contract-sha256', 'expected'],
            env={**os.environ, 'PATH': str(bin_dir) + ':' + os.environ['PATH'],
                 'GPU_EXECUTION_AUTHORIZATION': '1', 'MSTC_ALLOW_SHARED_GPU_E3': shared,
                 'P519_PYTHON': str(bin_dir / 'fake-python'),
                 'TEST_FLOCK_LOG': str(tmp_path / 'flock.log'), **env},
            capture_output=True, text=True, check=False)
        return result, root / dataset / 'launcher'
    return run


def test_shared_busy_low_memory_launches_with_receipts(launch):
    result, receipt = launch(TEST_BUSY='12345', TEST_FREE='512')
    assert result.returncode == 0, result.stderr
    assert '512 MiB' in result.stdout and 'CUDA OOM risk' in result.stderr
    for _ in range(100):
        if (receipt / 'exit_code').exists():
            break
        time.sleep(0.02)
    assert (receipt / 'exit_code').read_text().strip() == '7'
    assert all((receipt / name).exists() for name in ('pid', 'python_pid', 'finished_at'))
    assert 'MSTC_ALLOW_SHARED_GPU_E3=1' in (receipt / 'preflight.log').read_text()
    command = (receipt / 'command.sh').read_text()
    assert '--epochs 6' in command and '--resume-run /protected' in command
    assert '--migration-receipt /receipt' in command
    assert '--expected-contract-sha256 expected' in command
    assert (receipt.parents[2] / 'flock.log').read_text().strip() == '-n 9'


@pytest.mark.parametrize('env,message', [
    ({'TEST_BUSY': '12345'}, 'GPU busy'),
    ({'TEST_FREE': '19999'}, 'Less than 20000'),
])
def test_exclusive_checks_remain(launch, env, message):
    result, _ = launch(shared='0', **env)
    assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize('kwargs', [
    {'dataset': 'THEIA_E5', 'gpu': '1'}, {'gpu': '1'},
    {'mode': 'A'}, {'mode': 'paired'}, {'mode': 'evaluate'}, {'shared': 'yes'},
])
def test_shared_exception_is_narrow(launch, kwargs):
    result, _ = launch(**kwargs)
    assert result.returncode != 0


@pytest.mark.parametrize('env,message', [
    ({'TEST_LOCK_RC': '1'}, 'Existing P5-19 task'),
    ({'TEST_DISK': '1'}, 'Need >=32 GiB'),
    ({'TEST_MEM': '1'}, 'Need >=32 GiB'),
    ({'GPU_EXECUTION_AUTHORIZATION': '0'}, 'GPU_EXECUTION_AUTHORIZATION required'),
])
def test_shared_keeps_other_guards(launch, env, message):
    result, _ = launch(**env)
    assert result.returncode != 0 and message in result.stderr


def test_shared_output_conflict_still_rejected(launch):
    result, _ = launch(conflict=True)
    assert result.returncode != 0 and 'Output conflict' in result.stderr
