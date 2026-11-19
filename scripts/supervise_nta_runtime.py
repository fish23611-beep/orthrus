#!/usr/bin/env python3
"""用独立阶段期限监督已经启动的 NTA 工作进程。"""

import argparse
import json
import os
from pathlib import Path
import select
import signal
import time


def write(path, value):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def read(path):
    return json.loads(path.read_text())


def start_ticks(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])


def register(args):
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    write(args.dir/'identity.json', dict(pid=args.pid, start_ticks=start_ticks(args.pid),
          boot_id=boot_id, argv=args.argv, budgets=dict(
              PREFLIGHT=args.preflight, TRAIN=args.train, VAL=args.val,
              M1_FREEZE=args.m1, M0_FREEZE=args.m0, TOTAL=args.total),
          started_ns=time.monotonic_ns(), grace_s=args.grace))


def watch(folder, status_path, abort=False):
    identity = read(folder/'identity.json')
    pid = identity['pid']
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != identity['boot_id']:
        raise RuntimeError('运行跨越主机重启，无法继续监督原进程')
    try:
        fd = os.pidfd_open(pid)
        if start_ticks(pid) != identity['start_ticks']:
            os.close(fd)
            return 0
    except (FileNotFoundError, ProcessLookupError):
        return 0
    try:
        return enforce(fd, identity, folder, status_path, abort)
    except ProcessLookupError:
        return 0
    finally:
        os.close(fd)


def enforce(fd, identity, folder, status_path, abort):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    argv = Path(f"/proc/{identity['pid']}/cmdline")
    encoded = b''.join(os.fsencode(arg) + b'\0' for arg in identity['argv'])
    request = folder/'timeout.json'
    existing = read(request) if request.exists() else None
    sent_term = False
    budgets = identity['budgets']
    while not poll.poll(250):
        try:
            actual = argv.read_bytes()
        except FileNotFoundError:
            return 0
        # Exact argv boundaries prevent a launcher command containing the
        # runner's name or options from impersonating the worker.
        if actual != encoded:
            if not actual or time.monotonic_ns()-identity['started_ns'] <= 2_000_000_000:
                continue
            raise RuntimeError('工作进程的 argv 与登记值不符')
        now = time.monotonic_ns()
        if existing is not None:
            if now >= existing['kill_ns']:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
                return 0
            if not sent_term:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                sent_term = True
            poll.poll(min(1000, max(1, (existing['kill_ns']-now)//1_000_000)))
            continue
        status = read(status_path) if not abort and status_path.exists() else {}
        phase = status.get('budget_phase', 'PREFLIGHT')
        stage_started = status.get('stage_started_ns', identity['started_ns'])
        deadline = identity['started_ns'] + int(budgets['TOTAL'] * 1e9)
        reason = 'TOTAL'
        if phase in budgets:
            stage_deadline = stage_started + int(budgets[phase] * 1e9)
            if stage_deadline < deadline:
                deadline, reason = stage_deadline, phase
        if abort:
            deadline, reason = now, 'WATCHDOG_FAILURE'
        if now >= deadline:
            existing = dict(reason=reason, stage=status.get('stage', 'START'),
                            model=status.get('model'), epoch=status.get('epoch'),
                            batch=status.get('batch'), deadline_ns=deadline,
                            requested_ns=now, kill_ns=now + int(identity['grace_s'] * 1e9))
            write(request, existing)
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            sent_term = True
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    registration = actions.add_parser('register')
    registration.add_argument('dir', type=Path)
    registration.add_argument('pid', type=int)
    for name in ('preflight', 'train', 'val', 'm1', 'm0', 'total', 'grace'):
        registration.add_argument(name, type=float)
    registration.add_argument('argv', nargs=argparse.REMAINDER)
    watcher = actions.add_parser('watch')
    watcher.add_argument('dir', type=Path)
    watcher.add_argument('status', type=Path)
    watcher.add_argument('--abort', action='store_true')
    args = parser.parse_args()
    if args.action == 'register':
        if min(args.preflight, args.train, args.val, args.m1, args.m0, args.total, args.grace) <= 0:
            parser.error('时间预算必须为正数')
        register(args)
        return 0
    return watch(args.dir, args.status, args.abort)


if __name__ == '__main__':
    raise SystemExit(main())
