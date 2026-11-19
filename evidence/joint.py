"""Record shared host pressure and aggregate RSS while runs are active."""
import argparse
import json
from pathlib import Path
from time import sleep, time

from pilotctl import host, proc_stat, read, worker


def sample(root, receipts, host_plan_mib, rss_plan_mib):
    row = host(root)
    workers = {}
    for receipt in receipts:
        identity_file = receipt / 'identity.json'
        if (receipt / 'exit_code').exists() or not identity_file.exists():
            continue
        try:
            identity = read(identity_file)
            pid = identity['pid']
            stat = proc_stat(pid)
            if int(stat[19]) == identity['start_ticks'] and stat[0] != 'Z':
                workers[receipt.stem] = worker(pid, stat)
        except FileNotFoundError:
            continue
    row['workers'] = workers
    row['sum_rss_mib'] = sum(run['rss_mib'] for run in workers.values())
    row['alerts'] = [alert for alert, active in {
        'JOINT_MEM_BELOW_PLAN': row['mem_available_mib'] < host_plan_mib,
        'JOINT_RSS_HIGH': row['sum_rss_mib'] >= rss_plan_mib,
        'JOINT_DISK_BELOW_PLAN': row['disk_free_gib'] < 128,
        'JOINT_MEM_CRITICAL': row['mem_available_mib'] <= 6144,
        'JOINT_MEM_LOW': row['mem_available_mib'] <= 12288,
        'JOINT_DISK_LOW': row['disk_free_gib'] <= 32,
        'JOINT_IO_STALL': row['pressure']['io']['full']['avg10'] >= 60,
    }.items() if active]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('receipts', type=Path, nargs='+')
    args = parser.parse_args()
    limits = [read(receipt / 'plan.json')['alerts'] for receipt in args.receipts]
    host_plan_mib = sum(limit['host_available_mib'] for limit in limits)
    rss_plan_mib = sum(limit['rss_high_mib'] for limit in limits)
    with (args.root / 'shared-host.jsonl').open('a', buffering=1) as log:
        while True:
            try:
                row = sample(args.root, args.receipts, host_plan_mib, rss_plan_mib)
            except (OSError, ValueError, KeyError) as error:
                row = dict(unix=time(), monitor_error=str(error))
            log.write(json.dumps(row, ensure_ascii=False) + '\n')
            if all((receipt / 'exit_code').exists() for receipt in args.receipts):
                break
            sleep(2)


if __name__ == '__main__':
    main()
