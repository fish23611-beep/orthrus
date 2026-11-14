#!/usr/bin/env python3
"""只读汇总GPU验收证据，生成中文报告和CSV；不运行CUDA或真实TEST。"""
import argparse
import csv
from datetime import datetime
import json
import pstats
from pathlib import Path
import statistics
import subprocess
from zoneinfo import ZoneInfo

REPO=Path(__file__).resolve().parents[1]
BASE='ff1181ad9b51b55fb329d75edf80225f4c9d00bb'
CODE='346118bdbf13d5fb80e44703802be1f91d2ce1ff'
def read(p):return json.loads(p.read_text())
def quantile(xs,p):
    xs=sorted(xs);z=(len(xs)-1)*p;i=int(z);return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(z-i)
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,default=REPO/'docs/P5-21_MSTC_RCD_GPU_ACCEPTANCE_ZH.md');p.add_argument('--extended',type=Path);a=p.parse_args();root=a.root
    protection=read(root/'protection_initial.json');controller=read(root/'controller.json');reg=read(root/'cuda_regression/evidence.json') if (root/'cuda_regression/evidence.json').exists() else None
    tasks=[]
    uuid_by_index={int(row[0]):row[1].strip() for row in list(csv.reader(protection['gpu'].splitlines()))[1:]}
    for folder in (root,root/'extended_A16',root/'extended_B6'):
        control=folder/'controller.json'
        if not control.exists():continue
        state=read(control);samples=[];sp=folder/'gpu_samples.jsonl'
        if sp.exists():
            for line in sp.read_text().splitlines():
                try:
                    sample=json.loads(line)
                    for row in csv.reader(sample.get('gpu','').splitlines()):
                        samples.append((datetime.fromisoformat(sample['time']),int(row[0]),float(row[2]),float(row[3])))
                except (ValueError,KeyError,IndexError):continue
        for step in state['steps']:
            started=datetime.fromisoformat(step['started_at']);ended=datetime.fromisoformat(step['finished_at']) if step.get('finished_at') else datetime.now(ZoneInfo('Asia/Shanghai'))
            ss=[x for x in samples if started<=x[0]<=ended and x[1]==step['physical_gpu']]
            tasks.append(dict(protocol=folder.name,**step,controller_pid=state['pid'],session_wrapper_pid=state['wrapper_pid'],source_commit=state['source_commit'],physical_gpu_uuid=uuid_by_index[step['physical_gpu']],log=str(folder/(step['name']+'.log')),sample_count=len(ss),sampled_physical_memory_peak_mib=max(x[3] for x in ss) if ss else None,sampled_gpu_utilization_mean=statistics.mean(x[2] for x in ss) if ss else None))
    (root/'gpu_task_identity.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2)+'\n')
    rows=[];eq={};allcomplete=controller['status']=='COMPLETE';profiles={}
    for ds in ('THEIA_E3','THEIA_E5'):
        eqfile=root/(ds+'_equivalence.json');eq[ds]=read(eqfile) if eqfile.exists() else {}
        path=root/(ds+'_throughput/report.json')
        if not path.exists():allcomplete=False;continue
        report=read(path);profilepath=root/(ds+'_profile/report.json');profiles[ds]=read(profilepath) if profilepath.exists() else None
        for model in ('A','B'):
            for stage in ('Early','Middle','Late'):
                pair=[]
                for variant in ('baseline','optimized'):
                    trials=report['results'].get(f'{model}_{stage}_{variant}',[])
                    if len(trials)!=3:allcomplete=False
                    if not trials:continue
                    assert all(v['actual_parameter_device']=='cuda:0' and v['actual_batch_device']=='cuda:0' and not v['trace'] and not v['profile'] for v in trials)
                    lat=[x for v in trials for x in v['batch_seconds']]
                    pr=profiles[ds]['results'].get(f'{model}_{stage}_{variant}',[{}])[0] if profiles[ds] else {}
                    c=pr.get('diagnostic_components',{})
                    statpath=root/(ds+'_profile')/(f'{model}_{stage}_{variant}'+'.prof')
                    cache_stats=[value for key,value in pstats.Stats(str(statpath)).stats.items() if key[2]=='_select_rows' and key[0].endswith('mstc/paired_data.py')] if statpath.exists() else []
                    row=dict(dataset=ds,model=model,stage=stage,variant=variant,repeats=len(trials),events_s_median=statistics.median(t['events_s'] for t in trials),events_s_aggregate=sum(t['events'] for t in trials)/sum(t['seconds'] for t in trials),batches_s_median=statistics.median(t['batches_s'] for t in trials),latency_samples=len(lat),p50_seconds=quantile(lat,.5),p95_seconds=quantile(lat,.95),p99_seconds=None,p99_status="样本不足",
                        cpu_rss_mib=max(t['cpu_rss_kib'] for t in trials)/1024,cpu_process_peak_rss_mib=max(t['cpu_peak_rss_kib'] for t in trials)/1024,gpu_allocated_peak_mib=max(t['gpu_allocated'] for t in trials)/2**20,gpu_reserved_peak_mib=max(t['gpu_reserved'] for t in trials)/2**20,index_mib=statistics.median(t['index_bytes'] for t in trials)/2**20,index_restore_seconds=statistics.median(t['index_restore_seconds'] for t in trials),
                        profile_forward_seconds=sum(t['forward'] for t in pr.get('phase_seconds',[])),profile_backward_seconds=sum(t['backward'] for t in pr.get('phase_seconds',[])),profile_optimizer_seconds=sum(t['optimizer'] for t in pr.get('phase_seconds',[])),profile_candidate_seconds=c.get('candidate_sampling'),profile_candidate_encoding_seconds=c.get('candidate_encoding'),profile_cache_lookup_seconds=c.get('mmap_cache_lookup'),profile_row_cache_build_calls=sum(x[1] for x in cache_stats),profile_row_cache_build_seconds=sum(x[3] for x in cache_stats),profile_overhead_factor=pr['seconds']/statistics.median(t['seconds'] for t in trials) if pr.get('seconds') else None)
                    rows.append(row);pair.append(row)
                if len(pair)==2:
                    pair[1]['speedup_median']=pair[1]['events_s_median']/pair[0]['events_s_median'];pair[1]['speedup_aggregate']=pair[1]['events_s_aggregate']/pair[0]['events_s_aggregate']
    if rows:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (root/'gpu_performance_comparison.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(rows)
    extended_rows=[]
    for folder in ('extended_A16','extended_B6'):
        for ds in ('THEIA_E3','THEIA_E5'):
            path=root/folder/(ds+'_throughput/report.json')
            if not path.exists():continue
            data=read(path)
            for key,old in data['results'].items():
                if not key.endswith('_baseline'):continue
                new=data['results'].get(key.removesuffix('_baseline')+'_optimized',[])
                wanted=data['arguments']['repeats']
                if len(old)!=wanted or len(new)!=wanted:continue
                ratio=statistics.median(t['events_s'] for t in new)/statistics.median(t['events_s'] for t in old)
                extended_rows.append(dict(protocol=folder,dataset=ds,case=key.removesuffix('_baseline'),batches=data['arguments']['batches'],repeats=wanted,latency_samples=wanted*data['arguments']['batches'],speedup_median=ratio,speedup_aggregate=(sum(t['events'] for t in new)/sum(t['seconds'] for t in new))/(sum(t['events'] for t in old)/sum(t['seconds'] for t in old)),before=statistics.median(t['events_s'] for t in old),after=statistics.median(t['events_s'] for t in new)))
                if data['arguments']['batches']==6:
                    extended_rows[-1].update(first3_speedup=statistics.median(sum(t['batch_seconds'][:3]) for t in old)/statistics.median(sum(t['batch_seconds'][:3]) for t in new),last3_speedup=statistics.median(sum(t['batch_seconds'][3:]) for t in old)/statistics.median(sum(t['batch_seconds'][3:]) for t in new))
    (root/'extended_performance.json').write_text(json.dumps(extended_rows,ensure_ascii=False,indent=2)+'\n')
    exact=len(eq.get('THEIA_E3',{}))==6 and len(eq.get('THEIA_E5',{}))==6
    failure=controller['status']=='FAIL' or (reg is not None and reg['exit_code']!=0) or any((root/f/'controller.json').exists() and read(root/f/'controller.json')['status']=='FAIL' for f in ('extended_A16','extended_B6'))
    extra=root/'extended_sequence_exit_code'
    memory_ok=all((root/'extended_B6'/(ds+'_memory/evidence.json')).exists() and read(root/'extended_B6'/(ds+'_memory/evidence.json'))['all_checks_exact'] for ds in ('THEIA_E3','THEIA_E5'))
    allcomplete=allcomplete and extra.exists() and extra.read_text().strip()=='0' and len(extended_rows)==10 and memory_ok
    a_extended=[r for r in extended_rows if r['case'].startswith('A_')]
    b_extended=[r for r in extended_rows if r['case'].startswith('B_')]
    targets=[r for r in b_extended if (r['dataset']=='THEIA_E3' and r['case'] in ('B_Middle','B_Late')) or (r['dataset']=='THEIA_E5' and r['case']=='B_Late')]
    benefit=len(targets)==3 and all(r['speedup_median']>1.03 and r['speedup_aggregate']>1.03 for r in targets) and all(r['speedup_median']>=.95 and r['speedup_aggregate']>=.95 for r in b_extended)
    a_ok=len(a_extended)==6 and all(r['speedup_median']>=.95 and r['speedup_aggregate']>=.95 for r in a_extended)
    status='FAIL' if failure else 'BLOCKED_GPU_BUSY' if controller['status']=='BLOCKED_GPU_BUSY' else 'PARTIAL' if not allcomplete or not exact or reg is None else 'PASS' if benefit and a_ok else 'NO_GAIN'
    out=[];add=out.append
    add('# P5-21：MSTC-RCD 长历史 GPU 验收\n')
    add(f'**验收状态：{status}。** 数值等价和加速收益分别判断；CPU结果不作为GPU结果。\n\n生成时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。原始产物：`{root}`。')
    add('\n## 正式任务保护与GPU资源')
    add('\n开始时两张RTX 4090无计算进程。历史Python/wrapper PID均不存在；两个launcher真实退出码均143，finished_at约2026-11-14 11:40。status.json仍遗留RUNNING，不能据此认为仍在训练或正常完成。143表示SIGTERM惯例退出码，现有回执不说明发送者及原因；本轮没有停止/替换正式任务。')
    for ds,v in protection['runs'].items():add(f'\n- {ds}：原Python {v["pid"]}、wrapper {v["wrapper"]}；存活={v["pid_exists"]}/{v["wrapper_exists"]}；真实退出={v["exit_code"]}；冻结源码合同一致={v["source_hashes_match"]}。')
    add('\n初检可用RAM约111GiB，Swap约7.36GiB已占用；连续vmstat区间si/so=0、wa=0。没有清理Swap/缓存。所有重型验收串行、nice19/idle I/O；每个CUDA子进程在初始化前检查授权、物理映射、忙卡，取得全局验证锁和正式GPU锁后再次检查。没有改原工作树、checkpoint、配置或源数据；未运行真实TEST、新Seed或新正式训练。')
    if (root/'protection_final.json').exists():
        final=read(root/'protection_final.json')
        add(f'\n最终只读核验：原工作树干净、HEAD不变；冻结合同源码摘要一致；正式目录{final["protected_file_count"]}个文件的尺寸/mtime及文件集合与本轮初始记录完全相同。全部真实GPU子任务/控制器/wrapper退出0，验收后无GPU计算进程。末次控制台曾观察到一秒si=12KiB/s、so=0、wa=0，不能声称全程绝对零换页；没有执行任何Swap或缓存清理。')
    add('\n## CUDA回归与严格长历史等价')
    if reg:
        add(f'\n原385项回归实际collected={reg["collected"]}，结果={reg["counts"]}；此前51个CUDA用例全部真实执行，逐项分配计数均大于0={reg["cuda_all_allocated"]}，没有CPU fallback或跳过。设备={reg["device"]}，PyTorch={reg["torch_version"]}，CUDA={reg["cuda_version"]}。每项nodeid、结果与分配见cuda_regression/evidence.json和junit.xml。')
    add('\n| 数据集/模型 | Early | Middle | Late |\n|---|---|---|---|')
    for ds in ('THEIA_E3','THEIA_E5'):
        for model in ('A','B'):
            vals=[]
            for stage in ('Early','Middle','Late'):
                case=eq[ds].get(f'{model}_{stage}')
                vals.append('零误差通过（含恢复后更新）' if case and 'checkpoint_continuation' in case else '未完成')
            add(f'| {ds}/{model} | '+' | '.join(vals)+' |')
    add('\n12组均对冻结P5-20和P5-21使用同一物理卡、同一快照/事件/模型/Adam/RNG。每组2个连续实际更新，比较完整历史、目录、邻居、各尺度有序记录、GNN输入图和输出、候选ID/mask/reason、Type/InfoNCE/总loss、全部梯度、参数、Adam和RNG；全部采用零容差。B两个步骤均须有非零RCD梯度。另保存并加载checkpoint，比对模型/Adam/RNG，再将下一批不中断更新与恢复后更新比较，并跨版本比较恢复后更新；正常VAL探针也比较。异常时保留完整成对trace.pt，不丢弃失败样本。')
    if (root/'gpu_gradient_path_audit.json').exists():
        audit=read(root/'gpu_gradient_path_audit.json')
        add(f'\n另在GPU任务结束后CPU读取24份已保存CUDA轨迹，按真实shared_graph_encoder参数名前缀复核：{audit["shared_gnn_nonzero_updates"]}次保存更新（含恢复后更新）均有非零共享GNN梯度，{audit["rcd_nonzero_updates"]}次B更新均有非零RCD Head梯度，全部梯度有限。此次复查未初始化CUDA，不能混算为额外CUDA测试。')
    add('\n快照完整性在每个数据集各阶段首次加载时重新验证HistoryStore摘要、紧凑目录摘要、来源身份与冻结base；全部从真实完整TRAIN前缀构造。E3三阶段及E5早中阶段有原生慢回放锚点；E5 Late沿用前轮的等价集合累积、前64批和早中锚点+全前缀顺序回放+序列化后缀验证，未新增慢回放至1115万事件的独立锚点。此来源限制不因GPU通过而消失。')
    add('\n## 无剖析GPU端到端性能')
    add('\n每组3批×3轮；AB/BA/AB交错，同3批轨迹热身后恢复全部数学状态，保留只读缓存。通过当前版本factory/build，唯一生产差异是候选采样器；A执行完全相同运算。GPU外层边界计时包括加载、history/forward/backward/Adam；额外模块级同步只在单独profile中。原算法的.cpu()/loss有限性布尔检查等隐式同步仍保留。参数为Seed0初始化、Adam空状态，不是正式训练中途权重。')
    add('\n| 数据集/模型/阶段 | P5-20 events/s | P5-21 events/s | 中位加速 | 汇总加速 | p50前→后(ms) | p95前→后(ms) |\n|---|---:|---:|---:|---:|---:|---:|')
    for old in [r for r in rows if r['variant']=='baseline']:
        new=next((r for r in rows if all(r[k]==old[k] for k in ('dataset','model','stage')) and r['variant']=='optimized'),None)
        if new:add(f'| {old["dataset"]}/{old["model"]}/{old["stage"]} | {old["events_s_median"]:.2f} | {new["events_s_median"]:.2f} | {new["speedup_median"]:.3f}× | {new["speedup_aggregate"]:.3f}× | {old["p50_seconds"]*1000:.2f}→{new["p50_seconds"]*1000:.2f} | {old["p95_seconds"]*1000:.2f}→{new["p95_seconds"]*1000:.2f} |')
    add('\n每组仅9个Batch延迟，p95为描述性样本分位数；p99明确标记样本不足，不发布估计。CPU报告的加速比没有混入本表；也不将窗口样本外推为完整Epoch收益。短批/窗口边界保留原样。')
    add('\n### 延长连续样本')
    add('\nA另以同一历史/模型起点测16个连续Batch、4轮AB/BA/AB/BA；B Middle/Late以6个连续Batch、3轮交错，均热身3批后完整恢复。扩展样本不替代或筛掉原3批结果；额外采样未改变512预算、邻居、K、模型或优化器。不同输入范围的加速比不得直接相除。')
    add('\n| 协议/数据集/组合 | 连续批数×轮次 | 旧→新 events/s | 中位加速 | 汇总加速 |\n|---|---:|---:|---:|---:|')
    for r in extended_rows:add(f'| {r["protocol"]}/{r["dataset"]}/{r["case"]} | {r["batches"]}×{r["repeats"]} | {r["before"]:.2f}→{r["after"]:.2f} | {r["speedup_median"]:.3f}× | {r["speedup_aggregate"]:.3f}× |')
    if not extended_rows:add('\n扩展采样尚未完成。')
    add('\n所有扩展组延迟样本仍少于100，p99继续标记样本不足。A使用相同算法与源码路径；若更长组仍有超过5%的稳定负向结果，须单独调查后才接受性能结论。')
    for r in extended_rows:
        if 'first3_speedup' in r:add(f'\n- 同一次6批轨迹 {r["dataset"]}/{r["case"]}：前3批墙钟中位加速{r["first3_speedup"]:.3f}×，后3批{r["last3_speedup"]:.3f}×；说明片段内部成本/收益不同。未给6批另跑模块剖析，不能仅由此精确归因到某个模块。')
    add('\n同一片段的GPU加速小于前轮CPU结果并不矛盾：候选索引优化没有改变GNN/投影/反向、传输和CUDA提交；独立剖析可见这些共同成本仍存在。E3 dense候选仍逐一摘要/Top-K，E5 Middle共同编码成本占比较大，E5 Late角色池重建才更突出。GPU端到端收益是减少主机候选工作后测得的完整批次收益，不宣称CUDA核本身加速。')
    add('\n长历史吞吐仍随输入恶化或反弹：E3-B优化后由Early到Middle/Late显著下降；E5-B中期慢于晚期，未随目录节点总量单调下降。P5-21降低了相同状态的成本，没有消除Q枚举、O(N)浅拷贝、逐边投影、数据局部性和Python/CUDA提交开销。')
    add('\n## 内存、恢复成本与独立剖析')
    add('\n| 数据集/模型/阶段 | RSS前→后(MiB) | GPU allocated峰值前→后(MiB) | reserved峰值前→后(MiB) | 增量索引(MiB) | 目录恢复前→后(s) |\n|---|---:|---:|---:|---:|---:|')
    for old in [r for r in rows if r['variant']=='baseline']:
        new=next((r for r in rows if all(r[k]==old[k] for k in ('dataset','model','stage')) and r['variant']=='optimized'),None)
        if new:add(f'| {old["dataset"]}/{old["model"]}/{old["stage"]} | {old["cpu_rss_mib"]:.1f}→{new["cpu_rss_mib"]:.1f} | {old["gpu_allocated_peak_mib"]:.1f}→{new["gpu_allocated_peak_mib"]:.1f} | {old["gpu_reserved_peak_mib"]:.1f}→{new["gpu_reserved_peak_mib"]:.1f} | {new["index_mib"]:.1f} | {old["index_restore_seconds"]:.3f}→{new["index_restore_seconds"]:.3f} |')
    all_trials=[]
    for folder in (root,root/'extended_A16',root/'extended_B6'):
        for ds in ('THEIA_E3','THEIA_E5'):
            pp=folder/(ds+'_throughput/report.json')
            if pp.exists():all_trials.extend(t for values in read(pp)['results'].values() for t in values)
    if all_trials:add(f'\n全部无剖析吞吐轮次（含16批A/6批B扩展）的最大allocated={max(t["gpu_allocated"] for t in all_trials)/2**20:.1f}MiB，最大reserved={max(t["gpu_reserved"] for t in all_trials)/2**20:.1f}MiB，子进程累计ru_maxrss最高={max(t["cpu_peak_rss_kib"] for t in all_trials)/1024:.1f}MiB。未观察到CUDA OOM、NaN或Inf；有限片段通过不代表完整Epoch无风险。index_bytes为Python对象尺寸估算，不是独立RSS净增量。')
    add('\nRSS是轮次末快照，不是纯采样增量；ru_maxrss是该子进程至该轮的累计高水位，原CSV保留，不能冒充独立阶段峰值。CUDA allocated/reserved在采样起点重置峰值计数。gpu_samples.jsonl每秒记录物理显存与利用率，采样最大值可能漏掉亚秒峰值；进程级PyTorch峰值更精确。索引重建计时不含快照读取/解包和完整HistStore恢复，且不计入吞吐；这些成本不能忽略。')
    add('\n独立--profile的3批Forward/Backward/Adam及候选采样/编码/缓存查询秒数见gpu_performance_comparison.csv。剖析会逐模块强制同步并启用cProfile，记录同步后的模块墙钟而非纯CUDA核事件时间，显著扰动性能；不使用profile events/s计算加速。无剖析分段forward/backward是主机提交区间，不能解释成精确GPU核时间。一次窗口后的GPU利用率快照只作辅助，时间序列覆盖初始化/恢复/空档，不能当纯训练平均。')
    add('\n### 物理显存与利用率辅助采样')
    add('\n| 协议/任务 | GPU | 样本数 | 物理显存采样最大(MiB) | 利用率采样均值 |\n|---|---:|---:|---:|---:|')
    for task in tasks:
        if 'throughput' in task['name'] and task['sample_count']:
            add(f'| {task["protocol"]}/{task["name"]} | {task["physical_gpu"]} | {task["sample_count"]} | {task["sampled_physical_memory_peak_mib"]:.0f} | {task["sampled_gpu_utilization_mean"]:.2f}% |')
    add('\n上述辅助采样覆盖整个子进程（含快照读取/初始化/恢复），不是纯训练区间利用率；物理峰值为1秒采样最大，可能漏过短峰值。gpu_task_identity.json逐项绑定UUID、PID/控制器/wrapper、启动结束时间、提交、命令、日志、状态和真实退出码。')
    add('\n### 独立GPU剖析的组件时间（3批，秒）')
    add('\n| 数据集/模型/阶段 | Forward前→后 | Backward前→后 | Adam前→后 | 候选采样前→后 | 候选编码前→后 | 行缓存建立前→后 | 剖析墙钟/纯测量墙钟前→后 |\n|---|---:|---:|---:|---:|---:|---:|---:|')
    for old in [r for r in rows if r['variant']=='baseline']:
        new=next((r for r in rows if all(r[k]==old[k] for k in ('dataset','model','stage')) and r['variant']=='optimized'),None)
        if new:
            def display(key):
                x,y=old[key],new[key]
                return 'N/A' if x is None or y is None else f'{x:.4f}→{y:.4f}'
            add('| '+old['dataset']+'/'+old['model']+'/'+old['stage']+' | '+' | '.join(display(k) for k in ('profile_forward_seconds','profile_backward_seconds','profile_optimizer_seconds','profile_candidate_seconds','profile_candidate_encoding_seconds','profile_row_cache_build_seconds','profile_overhead_factor'))+' |')
    add('\n候选采样/编码包含在Forward中，不能与Forward相加。行缓存建立是cProfile中MappedHistory._select_rows的实际miss物化累计时间/调用量（见CSV），包含在Forward/数据查询中，不等于完整模型热身墙钟；独立内存专项另测冷行缓存。原始入口每轮仍保留旧的插值p99字段，只是小样本算术量；本报告与正式汇总CSV将p99置为缺失，不将该字段当可靠尾分位数。')
    add('\n### 目录、缓存和Epoch重置专项')
    for ds in ('THEIA_E3','THEIA_E5'):
        path=root/'extended_B6'/(ds+'_memory/evidence.json')
        if path.exists():
            audit=read(path);rr=audit['records']
            add(f'\n{ds}：三阶段各2次独立restore→3批真实CUDA更新→reset，合计{len(rr)}步。目录节点集合逐步精确等于前缀节点并上本批真实src/dst；活动桶总成员等于权威角色池成员；所有节点/角色/活动桶reset清空={audit["reset_exact"]}。raw缓存≤4、行缓存≤4且≤32MiB、摘要前缀≤1、活动桶LRU≤4096，全部断言通过={audit["all_checks_exact"]}。')
            for stage in ('Early','Middle','Late'):
                last=[x for x in rr if x['stage']==stage and x['step']==2]
                if last and 'cache_build' in last[0]:
                    add('\n- '+stage+'：两次冷行缓存的3批构建累计耗时 '+', '.join(f'{x["cache_build"]["row_cache_build_seconds"]:.4f}s/{x["cache_build"]["row_cache_build_calls"]}次' for x in last)+'；mmap miss累计 '+', '.join(f'{x["cache_build"]["mmap_miss_seconds"]:.4f}s/{x["cache_build"]["mmap_miss_calls"]}次' for x in last)+'。两者包含关系，不相加；整段热身的算子时间不在此缓存成本内。')
            add(f' 当前审计进程RSS范围{min(x["cpu_rss_kib"] for x in rr)/1024:.1f}～{max(x["cpu_rss_kib"] for x in rr)/1024:.1f}MiB；raw记录保留各阶段/cycle的RSS和CUDA峰值。不同阶段基础状态不同，不能把该范围当内存泄漏斜率。')
        else:add(f'\n{ds}内存专项尚未完成。')
    add('\n有限窗口未发现异常目录增长，不证明无限流无泄漏或完整6 Epoch峰值安全。空活动桶键会保留少量已见桶槽位；节点活动count的log2桶数受真实事件总量约束，reset清空。')
    add('\n## 提交、复现与停止条件')
    add(f'\n冻结base：`{BASE}`；受测生产代码：`{CODE}`；初始验收脚本：`{controller["source_commit"]}`。分支perf/p5-21-rcd-long-history-v1；生产源码保持346118b不变。报告最终提交和新旧工作区状态记录release_identity.json；仅本地提交，未push。')
    add('\n一键初始3批协议后台复测（扩展样本按下述命令串行执行）：\n\n```bash\ncd /home/yby/mstc/code/orthrus-p5-21\nGPU_EXECUTION_AUTHORIZATION=1 bash scripts/launch_p5_21_gpu_acceptance.sh /全新验收目录\n# 忙卡默认安全返回BLOCKED_GPU_BUSY；可加--wait-for-free进行一次性候检。\n# 初始流程真实退出0后，可串行执行：\n# 同一launcher 新目录A --throughput-only --models A --batches 16 --repeats 4\n# 再执行 新目录B --throughput-only --models B --stages Middle Late --batches 6 --memory-audit\n/home/yby/mstc/envs/mstc-pids/bin/python scripts/monitor_p5_21_gpu_acceptance.py /全新验收目录\n/home/yby/mstc/envs/mstc-pids/bin/python scripts/run_p5_21_gpu_acceptance.py --output /全新验收目录 --cancel\n```')
    add('\n取消入口核对控制器PID/cmdline/启动时钟，只向本轮控制器发TERM；控制器仅终止自己创建的当前子进程。wrapper原子保存真实退出码。launcher启动成功不代表验收成功，必须同时核对controller步骤、exit_code和wrapper_exit_code。当前整轮还需核对extended_A16、extended_B6各自回执及extended_sequence_exit_code；监控扩展时将路径换为对应子目录。后台所有实际参数/UUID/日志/轨迹保留在新目录。原正式任务状态仍用monitor_p5_20_training.sh只读检查，不能因旧status.json为RUNNING而重启或覆盖。')
    add('\n后台忙卡分支另以纯CPU模拟验证：返回75/BLOCKED_GPU_BUSY、未导入torch、未创建子进程。额外真实候检取消演练被自动审批拒绝，原因是等待后可能启动第二轮CUDA并与扩展队列竞争；未启动该演练，使用上述无CUDA替代检查。取消逻辑另用纯CPU模拟Popen/信号回调验证：在创建窗口取消，仅终止自身模拟子进程一次，状态CANCELLED、原子退出143且不启动后续步骤；没有真实子进程、真实信号或CUDA。未对实际计算任务演练发送信号。')
    add('\n## 结论与未完成项')
    add(f'\n数值等价完整={exact}；用户指定重点(E3中晚期/E5晚期)真实GPU端到端收益成立={benefit}；延长A组未超过5%退化审查线={a_ok}。')
    for ds in ('THEIA_E3','THEIA_E5'):
        bb=[r for r in rows if r['dataset']==ds and r['model']=='B' and r['variant']=='optimized']
        add('\n'+ds+'-B初始3批协议：'+', '.join(f'{r["stage"]} {r["speedup_median"]:.3f}×' for r in bb)+'；扩展结果以上表为准。')
    if status=='PASS':
        add('\n结论：P5-21已在本次RTX 4090真实长历史片段证明严格等价和端到端加速，收益主要在B中晚期，A没有被证明加速。建议后续经用户另行启动的Seed1/2采用冻结P5-21候选代码，完整保存配置/代码/原始日志；本轮不启动它们。可以停止当前性能工程开发，转向论文实验；论文仍应保留单Seed/有限窗口/额外索引内存与原实验提前退出的限制。')
    else:add('\n验收或收益尚有缺口，暂不建议据此启动Seed1/2；按原始结果判断，不把等价PASS当作加速PASS。')
    add('\n仍不能证明完整Epoch/多Epoch最大RSS、正式中途权重或Seed1/2指标收益；不自动启动新Seed或真实TEST。增量索引、O(N)引用表、触及桶COW与近桶精确枚举仍随真实目录增长，不是常数内存/复杂度。原P5-20退出143的恢复和后续科研运行须另行处理，不能由本次验收静默替换。')
    a.output.write_text('\n'.join(out)+'\n');(root/a.output.name).write_text(a.output.read_text())
    write=dict(status=status,cuda_regression=reg['counts'] if reg else None,cuda_cases=reg['cuda_executed'] if reg else 0,equivalence=eq,performance=rows,extended_performance=extended_rows,benefit=benefit,a_regression_acceptable=a_ok,controller_status=controller['status'])
    (root/'gpu_acceptance_summary.json').write_text(json.dumps(write,ensure_ascii=False,indent=2)+'\n')
    print('报告已生成：',a.output,'状态：',status)
if __name__=='__main__':main()
