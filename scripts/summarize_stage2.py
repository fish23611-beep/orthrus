#!/usr/bin/env python3
"""Collect existing evidence only. Never impute a missing run as a measurement."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/stage2/runtime';E=ROOT/'reports/stage2/evidence'


def percentile(xs,p):
    if not xs:return None
    xs=sorted(xs);q=(len(xs)-1)*p;i=int(q);j=min(i+1,len(xs)-1)
    return xs[i]+(xs[j]-xs[i])*(q-i)


def stats(rows):
    times=[r['wall_seconds'] for r in rows]
    return dict(batches=len(rows),mean_seconds=statistics.mean(times),p50_seconds=percentile(times,.5),p90_seconds=percentile(times,.9),p99_seconds=percentile(times,.99),events_per_second=sum(r.get('events',512) for r in rows)/sum(times),
                **{(name if name.endswith('_seconds') else name+'_seconds'):statistics.mean([r[name] for r in rows]) for name in ['encoder','history','prepare','process_cpu_seconds','load_seconds'] if rows and name in rows[0]})


def p0():
    runs=[]
    for path in sorted(R.glob('p0_*/summary.json')):
        s=json.loads(path.read_text());out=E/path.parent.name;out.mkdir(exist_ok=True)
        for file in ['cprofile.txt','torch_profile.txt']:(out/file).write_text((path.parent/file).read_text())
        trace=path.parent/'trace.json'
        events=json.loads(trace.read_text())['traceEvents']
        kernels=[x for x in events if x.get('cat')=='kernel' and 'dur' in x]
        copies=[x for x in events if x.get('cat')=='gpu_memcpy' and 'dur' in x]
        runtime=[x for x in events if x.get('cat')=='cuda_runtime' and 'dur' in x]
        intervals=sorted((x['ts'],x['ts']+x['dur']) for x in kernels+copies)
        active=0;end=-float('inf')
        for lo,hi in intervals:
            active+=max(0,hi-max(lo,end));end=max(end,hi)
        names={}
        for x in kernels:
            name=x['name'];d=names.setdefault(name,dict(calls=0,microseconds=0));d['calls']+=1;d['microseconds']+=x['dur']
        item=dict(dataset=s['dataset'],start_batch=s['start_batch'],unprofiled_batches=s['batch_rows'][1:],
                  profile_instrumented_batch=s['batch_rows'][0],replay_seconds=s['replay_seconds'],peak_cuda_bytes=s['peak_cuda_allocated_bytes'],shared_pids=s['shared_gpu_pids'],
                  trace=dict(path=str(trace),sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),bytes=trace.stat().st_size,kernel_calls=len(kernels),kernel_seconds=sum(x['dur'] for x in kernels)/1e6,copy_seconds=sum(x['dur'] for x in copies)/1e6,
                             active_union_seconds=active/1e6,device_span_seconds=(intervals[-1][1]-intervals[0][0])/1e6 if intervals else 0,
                             cpu_cuda_sync_seconds=sum(x['dur'] for x in runtime if 'Synchronize' in x['name'])/1e6,
                             top_kernels=sorted(names.items(),key=lambda p:p[1]['microseconds'],reverse=True)[:15]))
        (out/'summary.json').write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n');runs.append(item)
    (E/'p0_summary.json').write_text(json.dumps(runs,ensure_ascii=False,indent=2)+'\n')
    lines=['# P0 全链路性能基线','', '基线：4247e2b。两项有限剖析同时运行，各占一张 4090、采样8线程、Torch单线程。无其他计算进程。第一批同时开启 cProfile 和 torch.profiler(CPU/CUDA, shapes, memory)，其耗时含剖析/导出成本，明确排除出性能均值。下表每点仅3批，是定位证据；P50/P90/P99及最终ETA另用预注册分层窗口测量。','', '|数据集/起点|wall ms|prepare ms|forward减prepare ms|backward ms|CPU秒/wall秒|本进程GPU kernel数/活跃ms（剖析批）|','|---|---:|---:|---:|---:|---:|---:|']
    for s in runs:
        rows=s['unprofiled_batches'];avg=lambda k:statistics.mean(x[k] for x in rows)
        lines.append(f"|{s['dataset']}/{s['start_batch']}|{avg('wall_seconds')*1e3:.1f}|{avg('prepare_seconds')*1e3:.1f}|{avg('forward_without_prepare_seconds')*1e3:.1f}|{avg('backward_seconds')*1e3:.1f}|{avg('process_cpu_seconds')/avg('wall_seconds'):.2f}|{s['trace']['kernel_calls']}/{s['trace']['active_union_seconds']*1e3:.1f}|")
    lines+=['','## 归因与优先级','', '1. **只读窗口mmap复用（高收益、低正确性风险、低成本）**：E3中段5次 `_select_rows` 对78组窗口取行，75次 `torch.load`；E5中段58组取行、50次 `torch.load`。4窗口LRU反复淘汰历史查询仍需的窗口。增加到已声明manifest窗口数，只缓存源文件映射，不缓存模型表示，不改变事件可见性。','2. **原生ATen逐行循环（中收益、中风险、中成本）**：E3中段5117次linear，逐行Python分派和反向顺序outer/add占用CPU；替换循环语言，保留原ATen运算、输入形状、逆序累加。禁止改成矩阵乘加归约以凑数值等价。需零容差验收及独立消融。','3. **消除索引H2D后立即D2H（小收益、低风险、低成本）**：图端点和历史event_ids可一直留在CPU；仅将最终局部索引和特征传到GPU。','4. **VAL汇总与导出列物化（小到中收益、低风险、低成本）**：训练选模只需type/RCD有效事件均值，保留逐批math.fsum及跨批加法顺序，去掉无需导出的记录/张量复制。','5. **继续优化采样器（热点有效、总体收益受分布限制）**：E5/451仍为catalogue_select主导，不能据其它位置Encoder占比宣称采样器全面消失。本阶段先保留第一阶段精确实现。','', '## 测量解释与限制','', '- `encoder.current_projection` 原计时覆盖采样与图准备，不能与 `T_scale_prepare` 相加或直接称为投影纯成本。','- CUDA kernel与memcpy时间由本进程trace统计。活跃区间并集与设备span差值可反映本进程GPU空档，但剖析本身会放大分派成本；不能视为无剖析的GPU等待CPU精确值。','- cudaStreamSynchronize/cudaDeviceSynchronize累计为CPU在CUDA同步API内的耗时，不能简单加到wall，也不能代表全部CPU等待。','- 数据准备/encoder/prepare为嵌套计时，历史查询包含在encoder内。P5完整batch包含source.rows、H2D、finite检查、backward、Adam和scalar同步。','- 单进程CPU总时间与墙钟比反映线程使用；未采集硬件性能计数器或逐核调度时间，不能声称完成精确CPU线程利用率分析。','- 详细cProfile、算子内存分配/复制表、Top CUDA kernels见 `reports/stage2/evidence/p0_*/`；原始Chrome trace保留于 `reports/stage2/runtime/`，其绝对路径、SHA256及字节数在summary中。']
    target=ROOT/'reports/evidence/P0_全链路性能基线.md';target.write_text('\n'.join(lines)+'\n')


def measurements():
    data={}
    for label in ['verify_e3','verify_e5','stratified_e3','stratified_e5','continuous_e3','continuous_e5','val_e3','val_e5','rows_micro','historical_checkpoint_e3','sustained_e3','sustained_e5','async_e3','async_e5','async_e3_reverse','async_e5_reverse','candidate_audit_e3','candidate_audit_e5','candidate_audit_norm_e3','candidate_audit_norm_e5','bitwise_e3','bitwise_e5','rows_bitwise']:
        path=R/label/'report.json'
        if not path.exists():continue
        value=json.loads(path.read_text())
        archived=dict(value)
        if label.startswith(('sustained','async')):
            archived.pop('rows',None)
            archived['raw_report']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
            gpu_path=path.parent/'gpu_samples.jsonl'
            samples=[json.loads(x) for x in gpu_path.read_text().splitlines()]
            metrics={}
            for key,run in value['runs'].items():
                rs=[x for x in samples if x['variant']==key and x['start_unix']>=run['start_unix'] and x['end_unix']<=run['end_unix']]
                gpu=[float(x['card'].split(',')[0]) for x in rs if x['card']]
                sm=[y['sm_percent'] for x in rs for y in x['pmon_own'] if y['sm_percent'] is not None]
                other=[]
                for x in rs:
                    for line in x['compute_processes'].splitlines():
                        if line.split(',')[0].strip()!=str(value['pid']):other.append(line)
                metrics[key]=dict(samples=len(rs),gpu_util_mean=statistics.mean(gpu) if gpu else None,process_sm_mean_observed=statistics.mean(sm) if sm else None,sm_valid_samples=len(sm),other_compute_processes=sorted(set(other)),
                                  card_idle_equivalent_seconds=run['seconds']*(1-statistics.mean(gpu)/100) if gpu else None,
                                  explicit_sync_seconds=sum(r['explicit_sync_seconds'] for r in value['rows'] if r['variant']==key),effective_cpu_cores=run['process_cpu_seconds']/run['seconds'],
                                  batch_stats=stats([r for r in value['rows'] if r['variant']==key]))
            archived['gpu_metrics']=metrics
            archived['gpu_samples']=dict(path=str(gpu_path),sha256=hashlib.sha256(gpu_path.read_bytes()).hexdigest())
        (E/f'{label}.json').write_text(json.dumps(archived,ensure_ascii=False,indent=2)+'\n')
        data[label]=dict(status=value.get('status'))
        if label.startswith(('verify','stratified','continuous')):
            data[label]['variants']={k:stats([r for r in value['rows'] if r['variant']==k]) for k in ['baseline','candidate']}
            b=data[label]['variants'];data[label]['speedup']=b['baseline']['mean_seconds']/b['candidate']['mean_seconds']
        if label.startswith('stratified'):
            plan=json.loads((E/(label[-2:]+'_sampling_plan.json')).read_text());weighted={}
            for key in ['baseline','candidate']:
                weighted[key]=sum(row['weight']*statistics.mean(r['wall_seconds'] for r in value['rows'] if r['variant']==key and r['window']==row['start']) for row in plan)
            data[label]['weighted_train_seconds']=weighted
        if label.startswith('val'):
            estimates={}
            for key,result in value['results'].items():
                if value['full']:
                    estimates[key]=result['val_seconds']
                else:
                    estimates[key]=sum(row['weight']*statistics.mean(r['wall_seconds'] for r in value['rows'] if r['variant']==key and r['window']==row['start']) for row in value['plan'])
            data[label]['val_seconds']=estimates
            data[label]['replay_seconds']={k:v['replay']['seconds'] for k,v in value['results'].items()}
            data[label]['full']=value['full']
    (E/'measurement_summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    E.mkdir(exist_ok=True)
    if '--p0' in sys.argv:p0()
    measurements()
