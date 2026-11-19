"""Sample one NTA run and report its results."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic_ns, sleep, time


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def kv_file(path, delimiter):
    return dict(line.split(delimiter, 1) for line in path.read_text().splitlines() if delimiter in line)


def pressure(name):
    return {row[0]: {key: float(value) for key, value in (item.split('=') for item in row[1:])}
            for row in (line.split() for line in Path(f'/proc/pressure/{name}').read_text().splitlines())}


def host(root):
    memory = kv_file(Path('/proc/meminfo'), ':')
    return dict(unix=time(), mem_available_mib=int(memory['MemAvailable'].split()[0]) // 1024,
                swap_total_mib=int(memory['SwapTotal'].split()[0]) // 1024,
                swap_free_mib=int(memory['SwapFree'].split()[0]) // 1024,
                disk_free_gib=shutil.disk_usage(root).free / 2**30,
                pressure={name: pressure(name) for name in ('cpu', 'memory', 'io')},
                loadavg=Path('/proc/loadavg').read_text().strip(),
                diskstats=Path('/proc/diskstats').read_text().splitlines())


def smi(table, fields, *options):
    # This timeout applies only to a short-lived nvidia-smi query.
    output = subprocess.check_output(
        ['nvidia-smi', *options, f'--query-{table}={",".join(fields)}', '--format=csv,noheader,nounits'],
        text=True, timeout=5)
    return [dict(zip(fields, (item.strip() for item in row))) for row in csv.reader(output.splitlines())]


def gpu_sample(uuid):
    gpu, = smi('gpu', ('index', 'uuid', 'pci.bus_id', 'memory.free', 'memory.used',
                       'utilization.gpu', 'utilization.memory'), '-i', uuid)
    all_processes = smi('compute-apps', ('pid', 'gpu_uuid', 'used_gpu_memory'))
    return dict(index=int(gpu['index']), uuid=gpu['uuid'], pci_bus=gpu['pci.bus_id'],
                free_mib=int(gpu['memory.free']), used_mib=int(gpu['memory.used']),
                compute_util_pct=int(gpu['utilization.gpu']), memory_util_pct=int(gpu['utilization.memory']),
                processes=[entry for entry in all_processes if entry['gpu_uuid'] == uuid],
                all_processes=all_processes)


def proc_stat(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()


def worker(pid, stat):
    fields = kv_file(Path(f'/proc/{pid}/status'), ':')
    ticks_per_second = os.sysconf('SC_CLK_TCK')
    return dict(pid=pid, rss_mib=int(fields.get('VmRSS', '0').split()[0]) / 1024,
                swap_mib=int(fields.get('VmSwap', '0').split()[0]) / 1024, threads=int(fields['Threads']),
                cpu_seconds=(int(stat[11]) + int(stat[12])) / ticks_per_second,
                elapsed_seconds=float(Path('/proc/uptime').read_text().split()[0])
                - int(stat[19]) / ticks_per_second)


def resource_alerts(sample, limits):
    worker_row = sample.get('worker', {})
    gpu = sample.get('gpu', {})
    pid = worker_row.get('pid')
    conditions = {
        'GPU_SHARED_COMPUTE': any(int(entry['pid']) != pid for entry in gpu.get('processes', ())),
        'WORKER_GPU_MAPPING': any(int(entry['pid']) == pid and entry['gpu_uuid'] != gpu['uuid']
                                  for entry in gpu.get('all_processes', ())),
        'HOST_MEMORY_LOW': sample['mem_available_mib'] < limits['host_available_mib'],
        'WORKER_RSS_WARNING': worker_row.get('rss_mib', 0) >= limits['rss_warning_mib'],
        'WORKER_RSS_HIGH': worker_row.get('rss_mib', 0) >= limits['rss_high_mib'],
        'GPU_MEMORY_LOW': gpu.get('free_mib', float('inf')) < limits['gpu_free_mib'],
        'DATA_DISK_LOW': sample['disk_free_gib'] < limits['disk_free_gib'],
        'IO_PRESSURE': sample['pressure']['io']['full']['avg10'] >= limits['io_full_avg10'],
        'CPU_PRESSURE': sample['pressure']['cpu']['some']['avg10'] >= limits['cpu_some_avg10'],
    }
    return [name for name, observed in conditions.items() if observed]


def budget_overruns(status, budgets, elapsed, now_ns):
    phase = status.get('budget_phase')
    aliases = {'M1_FREEZE': 'M1', 'M0_FREEZE': 'M0'}
    budget_key = aliases.get(phase, phase)
    durations = {'TOTAL': elapsed}
    if budget_key in budgets and budget_key != 'TOTAL':
        durations[budget_key] = (now_ns - status['stage_started_ns']) / 1e9
    previous = status.get('completed_budget_phase')
    if previous is not None:
        durations[aliases.get(previous, previous)] = status['completed_phase_seconds']
    return {key: seconds - budgets[key] for key, seconds in durations.items()
            if key in budgets and seconds > budgets[key]}


def monitor(receipt, output, pid, argv):
    plan = read(receipt / 'plan.json')
    exit_path = receipt / 'exit_code'
    status_path = output / 'status.json'
    try:
        stat = proc_stat(pid)
        actual = Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:
        return
    start_ticks = int(stat[19])
    identity = dict(pid=pid, start_ticks=start_ticks, argv=argv,
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], physical_index=int(os.environ['NTA_GPU_INDEX']),
                    pci_bus=os.environ['NTA_GPU_BUS'],
                    observed_argv=os.fsdecode(actual.rstrip(b'\0')).split('\0'))
    dump(receipt / 'identity.json', identity)
    with (receipt / 'gpu-host.jsonl').open('a', buffering=1) as log:
        while not exit_path.exists():
            row = dict(unix=time(), pid=pid)
            try:
                stat = proc_stat(pid)
                if int(stat[19]) != start_ticks or stat[0] == 'Z':
                    return
                row.update(host(receipt))
                row['worker'] = worker(pid, stat)
                try:
                    row['gpu'] = gpu_sample(identity['gpu_uuid'])
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    row['gpu_sample_error'] = str(error)
                row['alerts'] = resource_alerts(row, plan['alerts'])
                status = read(status_path) if status_path.exists() else {}
                row['stage'] = status.get('stage')
                row['budget_overruns_s'] = budget_overruns(
                    status, plan['budget_s'], row['worker']['elapsed_seconds'], monotonic_ns())
            except (OSError, ValueError, KeyError) as error:
                row['monitor_error'] = str(error)
            log.write(json.dumps(row, ensure_ascii=False) + '\n')
            for _ in range(10):
                if exit_path.exists():
                    return
                sleep(.2)


def finish(receipt, output, phase, rc):
    status_file = output / 'status.json'
    report_errors = []
    try:
        status = read(status_file) if status_file.exists() else {}
    except (OSError, ValueError) as error:
        status = {}
        report_errors.append(f'{status_file.name}: {error}')
    plan = read(receipt / 'plan.json')
    monitor_log = receipt / 'gpu-host.jsonl'
    progress = output / 'progress.jsonl'
    monitor_exit = (receipt / 'monitor.exit').read_text().strip()

    def records(path):
        if path.exists():
            try:
                with path.open() as handle:
                    for line in handle:
                        yield json.loads(line)
            except (OSError, ValueError) as error:
                report_errors.append(f'{path.name}: {error}')

    overruns = {}

    def merge_overruns(values):
        for key, seconds in values.items():
            overruns[key] = max(overruns.get(key, 0), seconds)

    count = useful_samples = 0
    alerts = set()
    for row in records(monitor_log):
        count += 1
        useful_samples += 'worker' in row and 'gpu' in row
        alerts.update(row.get('alerts', ()))
        merge_overruns(row.get('budget_overruns_s', {}))
    stages = set()
    for row in records(progress):
        stages.add(row['stage'])
        if 'observed_ns' in row:
            merge_overruns(budget_overruns(row, plan['budget_s'], row['elapsed_seconds'], row['observed_ns']))
    mapping_file = output / 'mapping.json'
    try:
        mapping = read(mapping_file) if mapping_file.exists() else None
    except (OSError, ValueError) as error:
        mapping = None
        report_errors.append(f'{mapping_file.name}: {error}')
    result = dict(shell_exit=rc, status=status.get('stage'), interrupted_stage=status.get('interrupted_stage'),
                  failure_reason=status.get('error') or (f'worker shell exit {rc}; see run.log' if rc else None),
                  complete=rc == 0 and status.get('stage') == 'COMPLETE',
                  resource_monitor_ok=monitor_exit == '0' and useful_samples > 0,
                  resource_samples=count, resource_alerts=sorted(alerts),
                  budget_overruns_s=overruns, bound=mapping)
    if report_errors:
        result['report_errors'] = report_errors
    if result['complete'] and phase == 'train' and os.environ.get('NTA_PILOT_PLAN'):
        try:
            verify_training(output, plan, stages, mapping)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            result.update(complete=False, completion_error=str(error))
    dump(receipt / 'acceptance.json', result)
    return rc or (0 if result['complete'] else 78)


def verify_training(output, plan, stages, mapping):
    import hashlib

    def sha(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024**2), b''):
                digest.update(chunk)
        return digest.hexdigest()

    contract_file = output / 'experiment_contract.json'
    contract = read(contract_file)
    freeze = read(output / 'frozen_evaluation.json')
    manifest = read(output / 'M1/training_manifest.json')
    epoch_count = contract['config']['detection']['gnn_training']['num_epochs']
    expected = plan['events']
    if (not manifest['complete'] or [row['epoch'] for row in manifest['epochs']] != list(range(1, epoch_count + 1))
            or any((row['train_events'], row['train_batches'], row['val_events']) !=
                   (expected['train'], plan['batches'], expected['val']) for row in manifest['epochs'])
            or not {'M1_FREEZE_COMPLETE', 'M0_FREEZE_COMPLETE'} <= stages
            or contract['dataset'] != plan['dataset'] or contract['seed'] != 0 or contract['bounded']
            or contract['device'] != 'cuda:0' or mapping is None or mapping['uuid'] != plan['gpu_uuid']
            or contract['sampler_runtime']['binary_sha256'] != plan['native_sha256']
            or contract['sampler_runtime']['threads'] != plan['threads']
            or (epoch_count == 1 and contract['config_hash'] != plan['m1_config_hash'])
            or freeze['stage'] != 'FROZEN_EVALUATION' or freeze['test_read']
            or freeze['contract_sha256'] != sha(contract_file) or set(freeze['profiles']) != {'M0', 'M1'}):
        raise RuntimeError('完整事件、冻结阶段或运行合同检查失败')
    for tag, profile in freeze['profiles'].items():
        folder = output / 'frozen' / tag
        if (profile['val_events'] != expected['val']
                or sha(profile['checkpoint']['path']) != profile['checkpoint']['sha256']
                or sha(folder / 'normal_val_raw.npy') != profile['raw_val_sha256']):
            raise RuntimeError(f'{tag} 冻结完整性检查失败')
        for kind, mode in profile['modes'].items():
            if (sha(folder / kind / 'calibrator.pkl') != mode['calibrator_sha256']
                    or sha(folder / kind / 'node_threshold.json') != mode['threshold_sha256']):
                raise RuntimeError(f'{tag}/{kind} 校准产物完整性检查失败')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    validate = actions.add_parser('plan')
    validate.add_argument('plan', type=Path)
    validate.add_argument('snapshot', type=Path)
    for name in ('dataset', 'index', 'uuid', 'bus'):
        validate.add_argument(name)
    watcher = actions.add_parser('monitor')
    for action in (watcher, report := actions.add_parser('finish')):
        action.add_argument('receipt', type=Path)
        action.add_argument('output', type=Path)
    watcher.add_argument('pid', type=int)
    watcher.add_argument('argv', nargs=argparse.REMAINDER)
    report.add_argument('phase')
    report.add_argument('code', type=int)
    args = parser.parse_args()
    if args.action == 'plan':
        plan = read(args.plan)
        if plan['dataset'] != args.dataset:
            parser.error('数据集与运行计划不符')
        dump(args.snapshot, dict(plan, gpu_index=int(args.index), gpu_uuid=args.uuid, pci_bus=args.bus))
        print(plan['threads'])
    elif args.action == 'monitor':
        monitor(args.receipt, args.output, args.pid, args.argv)
    else:
        return finish(args.receipt, args.output, args.phase, args.code)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
