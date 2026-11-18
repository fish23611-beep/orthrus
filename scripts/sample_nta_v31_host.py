"""Sample runnable wait, sleep channel, and memory of benchmark processes."""
import csv
from pathlib import Path
import sys
from time import monotonic, sleep, time_ns


def fields(path, keys):
    return {key: value.strip() for line in path.read_text().splitlines()
            for key, _, value in [line.partition(':')] if key in keys}


def pressure(resource):
    return [int(row.rpartition('total=')[2]) for row in Path('/proc/pressure', resource).read_text().splitlines()]


def sample(proc):
    status = fields(proc/'status', {'VmRSS', 'RssAnon', 'RssFile', 'Threads', 'voluntary_ctxt_switches',
                                    'nonvoluntary_ctxt_switches', 'State'})
    sched = list(map(int, (proc/'schedstat').read_text().split()))
    stat = list(map(int, (proc/'stat').read_text().rpartition(') ')[2].split()[7:10]))
    return [status[k].split()[0] for k in ('State','VmRSS','RssAnon','RssFile','Threads',
            'voluntary_ctxt_switches','nonvoluntary_ctxt_switches')] + [
        sched[0], sched[1], stat[0], stat[2], (proc/'wchan').read_text().strip()]


def main():
    root = Path(sys.argv[1])
    deadline = monotonic()+3600
    with (root/'evidence'/'host-samples.csv').open('x', newline='') as handle:
        output = csv.writer(handle, lineterminator='\n')
        output.writerow(('timestamp_ns', 'case', 'pid', 'state', 'rss_kib', 'anon_kib', 'file_kib', 'threads',
                         'voluntary', 'involuntary', 'cpu_ns', 'runnable_ns', 'minflt', 'majflt', 'wchan',
                         'io_pressure_us', 'cpu_pressure_us', 'memory_pressure_us', 'disk_sectors_read', 'disk_ms_read'))
        active = {}
        tick = 0
        while monotonic() < deadline and not (root/'progress'/'stop-host-samples').exists():
            if tick % 15 == 0:
                active = {f.parent.name: int(f.read_text()) for f in (root/'progress').glob('*/python.pid')
                          if not (f.parent/'exit').exists() and f.stat().st_size}
            for label, pid in active.items():
                try:
                    proc = Path('/proc', str(pid))
                    metrics = sample(proc)
                    io, cpu, memory = [pressure(x)[0] for x in ('io','cpu','memory')]
                    disk = (Path('/sys/class/block/sda/stat').read_text().split())
                    output.writerow([time_ns(), label, pid, *metrics, io, cpu, memory, disk[2], disk[3]])
                except (OSError, KeyError, ValueError):
                    continue
            if tick % 15 == 0:
                handle.flush()
            tick += 1
            sleep(.08)


if __name__ == '__main__':
    main()
