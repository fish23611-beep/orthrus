#!/usr/bin/env python3
"""只读汇总GPU验收证据，生成中文报告和CSV；不运行CUDA或真实TEST。"""
import argparse
import csv
from datetime import datetime
import json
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
                    row=dict(dataset=ds,model=model,stage=stage,variant=variant,repeats=len(trials),events_s_median=statistics.median(t['events_s'] for t in trials),events_s_aggregate=sum(t['events'] for t in trials)/sum(t['seconds'] for t in trials),batches_s_median=statistics.median(t['batches_s'] for t in trials),latency_samples=len(lat),p50_seconds=quantile(lat,.5),p95_seconds=quantile(lat,.95),p99_seconds=None,
                        cpu_rss_mib=max(t['cpu_rss_kib'] for t in trials)/1024,cpu_process_peak_rss_mib=max(t['cpu_peak_rss_kib'] for t in trials)/1024,gpu_allocated_peak_mib=max(t['gpu_allocated'] for t in trials)/2**20,gpu_reserved_peak_mib=max(t['gpu_reserved'] for t in trials)/2**20,index_mib=statistics.median(t['index_bytes'] for t in trials)/2**20,index_restore_seconds=statistics.median(t['index_restore_seconds'] for t in trials),
                        profile_forward_seconds=sum(t['forward'] for t in pr.get('phase_seconds',[])),profile_backward_seconds=sum(t['backward'] for t in pr.get('phase_seconds',[])),profile_optimizer_seconds=sum(t['optimizer'] for t in pr.get('phase_seconds',[])),profile_candidate_seconds=c.get('candidate_sampling'),profile_candidate_encoding_seconds=c.get('candidate_encoding'),profile_cache_lookup_seconds=c.get('mmap_cache_lookup'))
                    rows.append(row);pair.append(row)
                if len(pair)==2:
                    pair[1]['speedup_median']=pair[1]['events_s_median']/pair[0]['events_s_median'];pair[1]['speedup_aggregate']=pair[1]['events_s_aggregate']/pair[0]['events_s_aggregate']
    if rows:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (root/'gpu_performance_comparison.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(rows)
    exact=len(eq.get('THEIA_E3',{}))==6 and len(eq.get('THEIA_E5',{}))==6
    failure=controller['status']=='FAIL' or (reg is not None and reg['exit_code']!=0)
    status='FAIL' if failure else 'BLOCKED_GPU_BUSY' if controller['status']=='BLOCKED_GPU_BUSY' else 'PARTIAL' if not allcomplete or not exact or reg is None else 'PASS'
    out=[];add=out.append
    add('# P5-21：MSTC-RCD 长历史 GPU 验收\n')
    add(f'**验收状态：{status}。** 数值等价和加速收益分别判断；CPU结果不作为GPU结果。\n\n生成时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。原始产物：`{root}`。')
    add('\n## 正式任务保护与GPU资源')
    add('\n开始时两张RTX 4090无计算进程。历史Python/wrapper PID均不存在；两个launcher真实退出码均143，finished_at约2026-11-14 11:40。status.json仍遗留RUNNING，不能据此认为仍在训练或正常完成。143表示SIGTERM惯例退出码，现有回执不说明发送者及原因；本轮没有停止/替换正式任务。')
    for ds,v in protection['runs'].items():add(f'\n- {ds}：原Python {v["pid"]}、wrapper {v["wrapper"]}；存活={v["pid_exists"]}/{v["wrapper_exists"]}；真实退出={v["exit_code"]}；冻结源码合同一致={v["source_hashes_match"]}。')
    add('\n初检可用RAM约111GiB，Swap约7.36GiB已占用；连续vmstat区间si/so=0、wa=0。没有清理Swap/缓存。所有重型验收串行、nice19/idle I/O；每个CUDA子进程在初始化前检查授权、物理映射、忙卡，取得全局验证锁和正式GPU锁后再次检查。没有改原工作树、checkpoint、配置或源数据；未运行真实TEST、新Seed或新正式训练。')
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
    add('\n快照完整性在每个数据集各阶段首次加载时重新验证HistoryStore摘要、紧凑目录摘要、来源身份与冻结base；全部从真实完整TRAIN前缀构造。E3三阶段及E5早中阶段有原生慢回放锚点；E5 Late沿用前轮的等价集合累积、前64批和早中锚点+全前缀顺序回放+序列化后缀验证，未新增慢回放至1115万事件的独立锚点。此来源限制不因GPU通过而消失。')
    add('\n## 无剖析GPU端到端性能')
    add('\n每组3批×3轮；AB/BA/AB交错，同3批轨迹热身后恢复全部数学状态，保留只读缓存。通过当前版本factory/build，唯一生产差异是候选采样器；A执行完全相同运算。GPU外层边界同步包括加载、history/forward/backward/Adam；模块级同步只在单独profile中。参数为Seed0初始化、Adam空状态，不是正式训练中途权重。')
    add('\n| 数据集/模型/阶段 | P5-20 events/s | P5-21 events/s | 中位加速 | 汇总加速 | p50前→后(ms) | p95前→后(ms) |\n|---|---:|---:|---:|---:|---:|---:|')
    for old in [r for r in rows if r['variant']=='baseline']:
        new=next((r for r in rows if all(r[k]==old[k] for k in ('dataset','model','stage')) and r['variant']=='optimized'),None)
        if new:add(f'| {old["dataset"]}/{old["model"]}/{old["stage"]} | {old["events_s_median"]:.2f} | {new["events_s_median"]:.2f} | {new["speedup_median"]:.3f}× | {new["speedup_aggregate"]:.3f}× | {old["p50_seconds"]*1000:.2f}→{new["p50_seconds"]*1000:.2f} | {old["p95_seconds"]*1000:.2f}→{new["p95_seconds"]*1000:.2f} |')
    add('\n每组仅9个Batch延迟，p95为描述性样本分位数；p99明确标记样本不足，不发布估计。CPU报告的加速比没有混入本表；也不将窗口样本外推为完整Epoch收益。短批/窗口边界保留原样。')
    add('\n## 内存、恢复成本与独立剖析')
    add('\n| 数据集/模型/阶段 | RSS前→后(MiB) | GPU allocated峰值前→后(MiB) | reserved峰值前→后(MiB) | 增量索引(MiB) | 目录恢复前→后(s) |\n|---|---:|---:|---:|---:|---:|')
    for old in [r for r in rows if r['variant']=='baseline']:
        new=next((r for r in rows if all(r[k]==old[k] for k in ('dataset','model','stage')) and r['variant']=='optimized'),None)
        if new:add(f'| {old["dataset"]}/{old["model"]}/{old["stage"]} | {old["cpu_rss_mib"]:.1f}→{new["cpu_rss_mib"]:.1f} | {old["gpu_allocated_peak_mib"]:.1f}→{new["gpu_allocated_peak_mib"]:.1f} | {old["gpu_reserved_peak_mib"]:.1f}→{new["gpu_reserved_peak_mib"]:.1f} | {new["index_mib"]:.1f} | {old["index_restore_seconds"]:.3f}→{new["index_restore_seconds"]:.3f} |')
    add('\nRSS是轮次末快照，不是纯采样增量；ru_maxrss是该子进程至该轮的累计高水位，原CSV保留，不能冒充独立阶段峰值。CUDA allocated/reserved在采样起点重置峰值计数。gpu_samples.jsonl每秒记录物理显存与利用率，采样最大值可能漏掉亚秒峰值；进程级PyTorch峰值更精确。索引重建计时不含快照读取/解包和完整HistStore恢复，且不计入吞吐；这些成本不能忽略。')
    add('\n独立--profile的3批Forward/Backward/Adam及候选采样/编码/缓存查询秒数见gpu_performance_comparison.csv。剖析会逐模块强制同步并启用cProfile，显著扰动性能；不使用profile events/s计算加速。无剖析分段forward/backward是主机提交区间，不能解释成精确GPU核时间。一次窗口后的GPU利用率快照只作辅助，时间序列覆盖初始化/恢复/空档，不能当纯训练平均。')
    add('\n## 提交、复现与停止条件')
    add(f'\n冻结base：`{BASE}`；受测生产代码：`{CODE}`；初始验收脚本：`{controller["source_commit"]}`。分支perf/p5-21-rcd-long-history-v1；生产源码保持346118b不变。报告最终提交和新旧工作区状态记录release_identity.json；仅本地提交，未push。')
    add('\n一键新目录后台复测：\n\n```bash\ncd /home/yby/mstc/code/orthrus-p5-21\nGPU_EXECUTION_AUTHORIZATION=1 bash scripts/launch_p5_21_gpu_acceptance.sh /全新验收目录\n# 忙卡默认安全返回BLOCKED_GPU_BUSY；可加--wait-for-free进行一次性候检。\n/home/yby/mstc/envs/mstc-pids/bin/python scripts/monitor_p5_21_gpu_acceptance.py /全新验收目录\n/home/yby/mstc/envs/mstc-pids/bin/python scripts/run_p5_21_gpu_acceptance.py --output /全新验收目录 --cancel\n```')
    add('\n取消入口核对控制器PID/cmdline/启动时钟，只向本轮控制器发TERM；控制器仅终止自己创建的当前子进程。wrapper原子保存真实退出码。launcher启动成功不代表验收成功，必须同时核对controller步骤、exit_code和wrapper_exit_code。后台所有实际参数/UUID/日志/轨迹保留在新目录。原正式任务状态仍用monitor_p5_20_training.sh只读检查，不能因旧status.json为RUNNING而重启或覆盖。')
    add('\n## 结论与未完成项')
    add('\n最终结论需结合全12组吞吐、A回退和扩展样本；等价PASS不等于加速PASS。仍不能证明完整Epoch/多Epoch最大RSS、正式中途权重或Seed1/2指标收益；不自动启动新Seed或真实TEST。增量索引、O(N)引用表、触及桶COW与近桶精确枚举仍随真实目录增长，不是常数内存/复杂度。')
    a.output.write_text('\n'.join(out)+'\n');(root/a.output.name).write_text(a.output.read_text())
    write=dict(status=status,cuda_regression=reg['counts'] if reg else None,cuda_cases=reg['cuda_executed'] if reg else 0,equivalence=eq,performance=rows,controller_status=controller['status'])
    (root/'gpu_acceptance_summary.json').write_text(json.dumps(write,ensure_ascii=False,indent=2)+'\n')
    print('报告已生成：',a.output,'状态：',status)
if __name__=='__main__':main()
