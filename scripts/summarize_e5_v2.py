#!/usr/bin/env python3
"""Summarize recorded counters without attributing system-wide I/O/swap to one PID."""
import argparse,json,os
from pathlib import Path
import numpy as np


def resources(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)<2:return dict(samples=len(rows))
    def memory(row,field):
        return int(next(x.split()[1] for x in row['self_status'].splitlines() if x.startswith(field+':')))*1024
    def ticks(row):
        f=row['self_stat'].split(')',1)[1].split();return int(f[11])+int(f[12])
    cpu=[];iowait=[];read_rates=[];write_rates=[];gpu=[];vram=[]
    def disk(row):
        for line in row['diskstats'].splitlines():
            f=line.split()
            if f[2]=='sda':return int(f[5])*512,int(f[9])*512
        return (0,0)
    for a,b in zip(rows,rows[1:]):
        seconds=b['wall_time']-a['wall_time']
        if seconds<=0:continue
        cpu.append(100.*(ticks(b)-ticks(a))/os.sysconf('SC_CLK_TCK')/seconds)
        ca=list(map(int,a['system_stat'].split()[1:9]));cb=list(map(int,b['system_stat'].split()[1:9]));total=sum(cb)-sum(ca)
        if total>0:iowait.append(100.*(cb[4]-ca[4])/total)
        da,db=disk(a),disk(b);read_rates.append((db[0]-da[0])/seconds);write_rates.append((db[1]-da[1])/seconds)
    for r in rows:
        try:
            f=r['gpu'].split(',');gpu.append(float(f[1]));vram.append(float(f[3])*1024**2)
        except (KeyError,ValueError,IndexError):pass
    stats=lambda xs:dict(mean=float(np.mean(xs)),p50=float(np.quantile(xs,.5)),p95=float(np.quantile(xs,.95)),maximum=float(max(xs))) if xs else None
    a,b=rows[0],rows[-1]
    return dict(samples=len(rows),duration=b['wall_time']-a['wall_time'],rss_peak_bytes=max(memory(r,'VmRSS') for r in rows),rss_anon_peak_bytes=max(memory(r,'RssAnon') for r in rows),rss_file_peak_bytes=max(memory(r,'RssFile') for r in rows),task_swap_peak_bytes=max(memory(r,'VmSwap') for r in rows),cpu_percent_one_core_100=stats(cpu),gpu_system_util_percent=stats(gpu),gpu_system_memory_bytes=stats(vram),system_iowait_percent=stats(iowait),system_sda_read_bytes_per_second=stats(read_rates),system_sda_write_bytes_per_second=stats(write_rates),system_swap_in_pages=b['vmstat']['pswpin']-a['vmstat']['pswpin'],system_swap_out_pages=b['vmstat']['pswpout']-a['vmstat']['pswpout'],system_sda_read_bytes=disk(b)[0]-disk(a)[0],system_sda_write_bytes=disk(b)[1]-disk(a)[1],attribution='GPU/disk/iowait/swap counters are system/device-wide and include unrelated workloads; FUSE reads may be charged to daemon rather than worker')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();summary={}
    for job in ('long_baseline_r2','long_compact_passive','long_rotate','postprocess'):
        root=a.root/job/'result'
        if not (root/'report.json').exists():continue
        result=json.loads((root/'report.json').read_text());entry=dict(report=str(root/'report.json'))
        res=root/'profile/resources.jsonl'
        if res.exists():entry['resources']=resources(res)
        if 'batch_metrics' in result:
            batch=result['batch_metrics'];entry.update(windows=result['windows'],events=result['events'],measured_seconds=result['measured_seconds'],events_per_second=result['events']/result['measured_seconds'],phase_seconds={k:sum(b['phases'].get(k,0.) for b in batch) for k in {k for b in batch for k in b['phases']}},gc_seconds_in_measured_batches=sum(b['gc_seconds'] for b in batch),initialization_seconds=result['initialization_seconds'])
        summary[job]=entry
    if 'long_baseline_r2' in summary and 'long_compact_passive' in summary:
        old,new=summary['long_baseline_r2'],summary['long_compact_passive']
        baseline=json.loads((a.root/'long_baseline_r2/result/report.json').read_text())
        optimized=json.loads((a.root/'long_compact_passive/result/report.json').read_text())
        keys={(b['window'],b['batch']) for b in baseline['batch_metrics']}
        common=[b for b in optimized['batch_metrics'] if (b['window'],b['batch']) in keys]
        assert sum(b['events'] for b in common)==baseline['events']
        common_seconds=sum(b['seconds'] for b in common)
        summary['measured_scoring_speedup']=old['measured_seconds']/common_seconds
        summary['matched_events']=baseline['events'];summary['optimized_matched_seconds']=common_seconds
        summary['same_window_speedups']=[dict(window=x['window'],events=x['events'],old_seconds=x['seconds'],new_seconds=sum(b['seconds'] for b in common if b['window']==x['window']),speedup=x['seconds']/sum(b['seconds'] for b in common if b['window']==x['window'])) for x in old['windows']]
    if 'long_rotate' in summary and 'long_baseline_r2' in summary:
        baseline=json.loads((a.root/'long_baseline_r2/result/report.json').read_text());final=json.loads((a.root/'long_rotate/result/report.json').read_text())
        keys={(b['window'],b['batch']) for b in baseline['batch_metrics']};common=[b for b in final['batch_metrics'] if (b['window'],b['batch']) in keys]
        assert sum(b['events'] for b in common)==baseline['events']
        summary['final_matched_speedup']=baseline['measured_seconds']/sum(b['seconds'] for b in common)
        summary['final_optimized_matched_seconds']=sum(b['seconds'] for b in common)
        summary['final_same_window_speedups']=[dict(window=w['window'],events=w['events'],old_seconds=w['seconds'],new_seconds=sum(b['seconds'] for b in common if b['window']==w['window']),speedup=w['seconds']/sum(b['seconds'] for b in common if b['window']==w['window'])) for w in baseline['windows']]
        if 'long_compact_passive' in summary:
            control=json.loads((a.root/'long_compact_passive/result/report.json').read_text());control_keys={(b['window'],b['batch']) for b in control['batch_metrics']};selected=[b for b in final['batch_metrics'] if (b['window'],b['batch']) in control_keys]
            assert sum(b['events'] for b in selected)==control['events']
            summary['native_actual_pipeline_ablation']=dict(events=control['events'],control_seconds=control['measured_seconds'],rotate_seconds=sum(b['seconds'] for b in selected),speedup=control['measured_seconds']/sum(b['seconds'] for b in selected))
    if 'long_rotate' in summary:
        final=json.loads((a.root/'long_rotate/result/report.json').read_text())
        baseline=json.loads((a.root/'long_baseline_r2/result/report.json').read_text())
        base_keys={(b['window'],b['batch']) for b in baseline['batch_metrics'] if b['batch'] not in (2,100)}
        clean_old=[b for b in baseline['batch_metrics'] if (b['window'],b['batch']) in base_keys];clean_new=[b for b in final['batch_metrics'] if (b['window'],b['batch']) in base_keys]
        summary['exclude_profiled_matched']=dict(events=sum(b['events'] for b in clean_old),old_seconds=sum(b['seconds'] for b in clean_old),new_seconds=sum(b['seconds'] for b in clean_new),speedup=sum(b['seconds'] for b in clean_old)/sum(b['seconds'] for b in clean_new),excluded_indices_per_window=[2,100])
        summary['uninstrumented_window_latencies']={}
        for label,data in [('baseline',baseline),('rotate',final)]:
            summary['uninstrumented_window_latencies'][label]=[{**{k:w[k] for k in ('window','events')},**{('p'+str(int(q*100))):float(np.quantile([b['seconds'] for b in data['batch_metrics'] if b['window']==w['window'] and b['batch'] not in(2,100)],q)) for q in (.5,.95,.99)}} for w in data['windows']]
    # Dataset workload evidence uses predictions/features only, never TEST labels.
    scored=a.root/('long_rotate' if 'long_rotate' in summary else 'long_compact_passive')/'result/event_predictions.csv'
    if scored.exists() and 'long_compact_passive' in summary:
        import csv,bisect,collections
        audit=json.loads(Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1/acceptance/data_audit.json').read_text())
        headers=[h for h in audit['windows'] if h['split']=='test'];starts=[h['global_offset'] for h in headers];stats=collections.defaultdict(collections.Counter)
        with scored.open(newline='') as handle:
            for row in csv.DictReader(handle):
                index=headers[bisect.bisect_right(starts,int(row['event_index']))-1]['index'];x=stats[index]
                x['events']+=1;x['valid_relation']+=int(row['relation_valid']=='True');x['candidate_slots']+=int(row['candidate_count']);x['cold_start_events']+=int(row['cold_start']=='True');x['first_relation_events']+=int(row['first_relation']=='True')
        summary['workload_stats']={str(k):dict(v,valid_relation_ratio=v['valid_relation']/v['events'],mean_effective_candidates=v['candidate_slots']/v['events'],cold_start_fraction=v['cold_start_events']/v['events']) for k,v in stats.items()}
    (a.root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
