#!/usr/bin/env python3
"""Archive closed bounded measurements and summarize real resource/cache costs."""
from pathlib import Path
import hashlib,json,statistics,subprocess
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'reports/stage3/runtime';OUT=ROOT/'reports/stage3/evidence'
DATA=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116')


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def command(args):return subprocess.check_output(args,text=True).strip()
def percentile(values,q):
    values=sorted(values);index=(len(values)-1)*q;low=int(index)
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(index-low)


def main():
    outputs={'full_val_stage2':DATA/'e5_full_val_stage2','gpu_qualification':RUN/'gpu_qualification',
             'stratified':RUN/'stratified','sustained':RUN/'sustained','paired_full_val':DATA/'e5_paired_val',
             'final_profile':RUN/'final_profile_warm','prefix_cold_profile':RUN/'final_profile'}
    receipts={};resources={};identities={}
    for name,path in outputs.items():
        launcher=Path(str(path)+'.launcher');report=path/'report.json'
        assert (launcher/'exit_code').read_text().strip()=='0',(name,'not closed successfully')
        assert read(report)['status']=='PASS',name
        receipts[name]=dict(report=str(report),sha256=sha(report),launcher=str(launcher),
                            launcher_files={p.name:dict(sha256=sha(p),text=p.read_text()) for p in launcher.iterdir()
                                            if p.name in ('git','pid','python_pid','started_at','python_started_at','finished_at','exit_code','command.json')})
        for filename in ('report.json','startup_identity.json','precision.json','kernel_tests.json','gpu_ablations.json','delta_ablation.json','kernel_summary.json'):
            source=path/filename
            if source.exists():
                destination=OUT/(name+('' if filename=='report.json' else '_'+source.stem)+'.json')
                destination.write_bytes(source.read_bytes())
        for filename in ('cprofile.txt','torch_profile.txt','torch_profile_cuda.txt'):
            source=path/filename
            if source.exists():(OUT/(name+'_'+filename)).write_bytes(source.read_bytes())
        if (path/'startup_identity.json').exists():
            identity=read(path/'startup_identity.json')
            checks={relative:sha(ROOT/relative)==expected for relative,expected in identity['source_sha256'].items()
                    if relative.startswith('src/mstc/')}
            assert checks and all(checks.values()),(name,'final numerical identity mismatch')
            identities[name]=checks
        if (path/'resources.jsonl').exists():
            samples=[json.loads(line) for line in (path/'resources.jsonl').read_text().splitlines()]
            pid=(launcher/'python_pid').read_text().strip();memory=[];thread_counts=[]
            for row in samples:
                thread_counts.append(len(row.get('threads',[])))
                if row.get('compute_processes'):
                    for entry in row['compute_processes'].splitlines():
                        parts=entry.replace(',',' ').split()
                        if len(parts)>1 and parts[0]==pid:memory.append(float(parts[1]))
                elif row.get('pmon'):
                    for entry in row['pmon'].splitlines():
                        parts=entry.split()
                        if len(parts)>9 and parts[1]==pid and parts[9]!='-':memory.append(float(parts[9]))
            resources[name+'_sampled']=dict(samples=len(samples),
                 peak_process_gpu_mib=max(memory,default=None),max_os_threads=max(thread_counts,default=None),
                 peak_rss_kib=max((r.get('rss_kib',0) for r in samples),default=0),
                 scope='sampled process GPU footprint includes reservations; distinct from Torch peak allocated')
        if (path/'gc_samples.jsonl').exists():
            samples=[json.loads(line) for line in (path/'gc_samples.jsonl').read_text().splitlines()]
            resources[name+'_gc']=dict(count=len(samples),seconds=sum(x['seconds'] for x in samples),
                                      max_seconds=max((x['seconds'] for x in samples),default=0),
                                      total_collected=sum(x['collected'] for x in samples),
                                      top=sorted(samples,key=lambda x:x['seconds'],reverse=True)[:10])
    sustained=read(outputs['sustained']/'report.json')
    for name,run in sustained['runs'].items():
        walls=[r['wall_seconds']*1000 for r in sustained['rows'] if r['variant']==name]
        resources['sustained_'+name]=dict(process_cpu_percent=100*run['process_cpu_seconds']/run['seconds'],
                                        p50_ms=percentile(walls,.5),p90_ms=percentile(walls,.9),p99_ms=percentile(walls,.99))
    caches={}
    for name,path in outputs.items():
        cache=path/'cache'
        if cache.exists():
            caches[name]=dict(path=str(cache),logical_bytes=int(command(['du','-sb',str(cache)]).split()[0]),
                              allocated_bytes=int(command(['du','-s','--block-size=1',str(cache)]).split()[0]),
                              usage=read(cache/'usage.json') if (cache/'usage.json').exists() else None,
                              scope='actually measured subset; only paired VAL cache covers its entire split')
    e3=DATA/'E3_formal_v2/THEIA_E3'
    samples=[json.loads(line) for line in (e3/'launcher/resource_monitor.jsonl').read_text().splitlines()]
    cpu=[];rss=[];memory=[];cards=[];by_epoch={}
    for row in samples:
        process=row.get('process','').splitlines()
        if len(process)>1:
            parts=process[-1].split()
            if len(parts)>7:cpu.append(float(parts[5]));rss.append(int(parts[7]))
        card=row.get('gpu','').split(',')
        if len(card)>2:
            use=float(card[1].replace('%',''));memory.append(float(card[2].replace('MiB','')));cards.append(use)
            progress=row.get('progress',{})
            if progress.get('stage')=='TRAIN':by_epoch.setdefault(str(progress['epoch']),[]).append(use)
    sample_times=[datetime.fromisoformat(row['time'].replace('Z','+00:00')).timestamp() for row in samples]
    intervals=[b-a for a,b in zip(sample_times,sample_times[1:])]
    resources['e3_formal_sampled']=dict(samples=len(samples),actual_interval_median_seconds=statistics.median(intervals),peak_sampled_rss_kib=max(rss),
         peak_whole_card_gpu_mib=max(memory),last_ps_cpu_percent=cpu[-1],
         whole_card_util_mean=statistics.mean(cards),
         train_card_util_mean_by_epoch={key:statistics.mean(value) for key,value in by_epoch.items()},
         scope='periodic monitoring; intervals are recorded in timestamps; ps CPU is cumulative since process start; GPU is whole-card sample, not own SM')
    write(OUT/'final_numerical_source_identity.json',dict(status='PASS',runs=identities,
          scope='all recorded src/mstc Python/native sources, binaries and build receipts match final delivery'))
    write(OUT/'closed_measurement_artifacts.json',receipts)
    write(OUT/'final_resources.json',dict(time=datetime.now(timezone.utc).isoformat(),measurements=resources,caches=caches,
          host=dict(free=command(['free','-h']),disk=command(['df','-h','/','/mnt/datadisk']),
                    gpu=command(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader']))))
    write(OUT/'worktree_audit_snapshot.json',{
        str(path):dict(head=command(['git','-C',str(path),'rev-parse','HEAD']),
                       tracked_status=command(['git','-C',str(path),'status','--porcelain','--untracked-files=no']))
        for path in (ROOT,ROOT.parent/'orthrus',ROOT.parent/'orthrus-stage2-20261115',ROOT.parent/'orthrus-stage2-e3-release-20261116',
                     ROOT.parent/'orthrus-extreme-20261115',ROOT.parent/'orthrus-native-final-20261115')})
    print(json.dumps(dict(status='PASS',closed=list(outputs),caches=caches),ensure_ascii=False))


if __name__=='__main__':main()
