#!/usr/bin/env python3
"""从原始CPU/取证JSON生成中文审计报告；不修改正式训练。"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import pstats
import statistics
import subprocess
from zoneinfo import ZoneInfo

BASE='ff1181ad9b51b55fb329d75edf80225f4c9d00bb'
REPO=Path(__file__).resolve().parents[1]


def read(path):return json.loads(path.read_text())

def quantile(xs,p):
    xs=sorted(xs);position=(len(xs)-1)*p;left=int(position);right=min(left+1,len(xs)-1)
    return xs[left]+(xs[right]-xs[left])*(position-left)

def function_stats(path,name,filename=None):
    rows=[v for k,v in pstats.Stats(str(path)).stats.items() if k[2]==name and (filename is None or filename in k[0])]
    return dict(calls=sum(x[1] for x in rows),self_seconds=sum(x[2] for x in rows),cumulative_seconds=sum(x[3] for x in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.validation_root
    reports={d:read(root/f'matched_warm_cpu_E{d}/report.json') for d in (3,5)}
    equivalence={d:read(root/f'release_equivalence_E{d}.json') for d in (3,5)}
    protected=read(root/'protection_final.json') if (root/'protection_final.json').exists() else read(root/'protection_initial.json')
    old=read(root/'p0_initial/p521_runtime_diagnosis.json')
    current=read(root/'p521_runtime_diagnosis.json')
    metrics=[]
    for d,r in reports.items():
        assert r['device']=='cpu' and r['gpu_validation_complete'] is False
        assert r['arguments']['warmup']==3 and r['arguments']['batches']==3 and r['arguments']['repeats']==3
        for model in ('A','B'):
            for stage in ('Early','Middle','Late'):
                before=r['results'][f'{model}_{stage}_baseline'];after=r['results'][f'{model}_{stage}_optimized']
                assert len(before)==len(after)==3
                assert all(x['initial_identity']==y['initial_identity'] and x['events']==y['events'] and x['start_batch_index']==y['start_batch_index'] for x,y in zip(sorted(before,key=lambda x:x['rep']),sorted(after,key=lambda x:x['rep'])))
                row=dict(dataset='THEIA_E'+str(d),model=model,stage=stage,events_per_trial=before[0]['events'],batches_per_trial=3,repeats=3)
                for name,trials in (('before',before),('after',after)):
                    latency=[t for trial in trials for t in trial['batch_seconds']]
                    row[name+'_events_s']=statistics.median(t['events_s'] for t in trials)
                    row[name+'_aggregate_events_s']=sum(t['events'] for t in trials)/sum(t['seconds'] for t in trials)
                    row[name+'_batches_s']=statistics.median(t['batches_s'] for t in trials)
                    for percentile in (50,90,95,99):row[f'{name}_p{percentile}_ms']=quantile(latency,percentile/100)*1000
                    row[name+'_rss_mib']=statistics.median(t['cpu_rss_kib'] for t in trials)/1024
                    row[name+'_peak_rss_mib']=max(t['cpu_peak_rss_kib'] for t in trials)/1024
                    row[name+'_cpu_user_seconds']=statistics.median(t['cpu_user_seconds'] for t in trials)
                    row[name+'_cpu_system_seconds']=statistics.median(t['cpu_system_seconds'] for t in trials)
                row['median_speedup']=row['after_events_s']/row['before_events_s']
                row['aggregate_speedup']=row['after_aggregate_events_s']/row['before_aggregate_events_s']
                row['index_mib']=max(t['index_bytes'] for t in after)/2**20
                row['transient_node_reference_mib']=max(t.get('node_reference_table_bytes',0) for t in after)/2**20
                row['index_restore_seconds']=statistics.median(t['index_restore_seconds'] for t in after)
                metrics.append(row)
                eq=equivalence[d][f'{model}_{stage}'];assert eq['discrete_exact'] and eq['checkpoint_exact']
                for group in ('loss','gradients','parameters','optimizer','rng'):
                    assert eq[group]['max_absolute_error']==eq[group]['max_relative_error']==0
    with (root/'p521_performance_comparison.csv').open('w',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    (root/'p521_acceptance_summary.json').write_text(json.dumps(dict(status='PARTIAL',gpu_validation_complete=False,cpu_metrics=metrics,equivalence=equivalence),ensure_ascii=False,indent=2))
    lines=[]
    def add(text=''):lines.append(text)
    add('# P5-21：MSTC-RCD 长历史性能诊断、严格等价优化与验证')
    add('\n**结论：PARTIAL：代码优化完成，但 GPU 验收未完成。** 保留 P5-20 正式训练，不替换、不重启。以下端到端吞吐均为隔离 CPU 验证，不是正式 GPU 加速比。')
    add(f'\n报告生成时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。原始证据：`{root}`。')
    add('\n## A. 正式运行保护与资源影响')
    add('\n正式目录：`/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944`。只读核验 PID 文件、/proc/cmdline、cwd、父进程/会话、dataset、output_root、CUDA_VISIBLE_DEVICES、GPU UUID、wrapper 和退出回执。原工作树 `/home/yby/mstc/code/orthrus` 保持干净，HEAD 仍为 99a544390625084a70af53891b960910bdafe391；训练文件摘要与冻结 ff1181ad 合同一致。')
    add('\n| 任务 | Python / wrapper PID | GPU | 最近只读状态 |\n|---|---|---|---|')
    for name,v in protected['runs'].items():
        s=v['status'];add(f'| {name} | {v["pid"]} / {v["wrapper"]} | {s.get("physical_gpu_id")} | {s.get("status")}/{s.get("stage")}，{s.get("model")}，Epoch {s.get("epoch")}，Batch {s.get("batch")} |')
    add('\n没有停止、暂停或向正式 PID 发送信号；没有修改其源码、配置、数据源、checkpoint、状态或日志，没有运行真实 TEST、新 Seed 或新的正式训练；没有新增 GPU 计算进程。两张卡一直被正式训练占用，实际调用 CUDA 验证入口时在创建输出/初始化 CUDA 前因计算 PID 2149724 被拒绝，见 gpu_busy_guard.log。')
    add('\n**不能声称完全无间接影响。** 初期多份大快照并发构建/读取期间，正式进程 VmSwap 从 0 变为约 266/63 MiB，并观察到 I/O 等待；当时全机可用内存仍较多，无法唯一确认因果，但不能排除验证负载的影响。已终止两个经过命令/验证目录/nice=15核验的本轮 CPU 验证任务（仅 snapshots_E5 与 interleaved_E5_partial；不是正式进程），保留其产物。随后所有重型验证串行，nice=19、idle I/O、紧凑快照/mmap；新增全局验证互斥，未来 CUDA 另复用正式 GPU 锁，不增加授权门禁。原始日志及 validation_concurrency_reduced.json、online_cpu_samples.json、protection_*.json 记录事实。已有换出页不会因任务结束立刻消失，不进行 drop_caches、强制换入或内核调参。')
    add('\n开始验证之后的在线区间已在 p521_runtime_timeline.csv 标记 overlaps_p521_validation；这些区间不能冒充无扰动基线，也不用于计算 P5-21 加速比。')
    add('\n## B. P0：计时口径、在线趋势与根因证据')
    add('\n1. Batch=512、Seed=0、模型/优化器超参数一致，但早期基准和正式训练不是相同事件范围：P5-20只回放前32批、训练4批后测12批；正式训练从首事件连续训练，且模型/Adam已更新很多次。不能直接用两个events/s相除宣布优化失效。\n2. 32批仅约1.6万事件历史；本次中后期前缀达到数百万/一千余万事件，前缀基准不足以代表它们。\n3. 正式train_seconds包含数据加载、历史读写、B候选、forward、finite检查、backward、Adam、loss标量同步及每100批日志，不含VAL/replay/checkpoint。P5-20基准额外同步GPU计时边界，初始化/预热/剖析不计入采样。\n4. 时间线仅使用相邻且同模型同Epoch的TRAIN点；不跨VAL/checkpoint。100批区间可以跨普通源窗口或缓存加载，CSV给出窗口索引与跨越数量。\n5. 按每个源窗口ceil(N/512)重建累计事件数，所有已读TRAIN进度点均匹配；Epoch重置计数准确。短尾批保留。\n6. 最近区间是两个进度点之间的平均，不是瞬时速率；CSV记录末点年龄。初次E3末点已约7分钟，不能用旧末点断言当前停滞。')
    add('\n7. 验证前 E3-B 的十等分区间中位数由约239→147→118→107 events/s，下降不只是一两个复杂窗口；仍有窗口间波动。8. E5-A不含候选采样：首个完整Epoch为688.59 events/s，其早/中/后十等分中位数约852/604/790，并不随累计历史单调下降。E3-A六个完整Epoch为1394.79～1505.06 events/s。窗口输入、历史占用、子图大小和访存局部性共同变化，不能将A下降归因RCD或仅归因目录节点总量。')
    add('\n直接事实：cgroup cpu.max=max 100000、nr_throttled=0；用户/会话内存限制为max（见cgroup_resource_observation.json）。入口torch.set_num_threads(1)、OMP/OPENBLAS=1；正式进程实际5个线程，但累计CPU约一个核心。验证入口同时记录intra/inter-op。CPU空闲本身不证明扩大线程有效。未改变线程设置或引入异步历史更新/预取。')
    add('\n### 实际CPU热点')
    add('\n冻结P5-20的桶缓存每Batch重新创建，每个被查询角色首次访问时Python遍历该角色池；不是每次都扫描所有角色。候选热点还包括ChainMap、近活动桶完整枚举、逐候选摘要、tuple/列表分配与Top-K。固定事件的新摘要不同，不能跨事件缓存排名结果。')
    add('\nE3中期最初独立剖析3批：约1108万次_rank、1223万次ChainMap查询（累计约5.47s），buckets_for约1.44s。具体调用量与源码行见原始.prof及*_profile.txt；剖析扰动很大，不将其events/s当作吞吐。')
    add('\n| 匹配剖析状态/实现 | _rank调用 | 选中负例 | 未进入Top-K摘要 | ChainMap查询调用 | candidate采样秒 | GC秒 | mmap/cache秒 |\n|---|---:|---:|---:|---:|---:|---:|---:|')
    for d,stage,folder in ((3,'Middle','matched_profile_E3_middle'),(5,'Late','matched_profile_E5_late')):
        pr=read(root/folder/'report.json')
        for variant in ('baseline','optimized'):
            case=f'B_{stage}_{variant}';value=pr['results'][case][0]
            rank=function_stats(root/folder/f'{case}.prof','_rank')
            lookup=function_stats(root/folder/f'{case}.prof','__getitem__','collections')
            selected=sum(x['effective_negative_count'] for x in value['graph_diagnostic'] if x['kind']=='candidates')
            add(f'| E{d}-{stage}/{variant} | {rank["calls"]} | {selected} | {rank["calls"]-selected} | {lookup["calls"]} | {value["diagnostic_components"].get("candidate_sampling",0):.3f} | {value["gc_diagnostic"]["seconds"]:.3f} | {value["diagnostic_components"].get("mmap_cache_lookup",0):.3f} |')
    add('\n仍须区分：所选CPU长历史片段证明候选路径是真实热点，不证明在线GPU每阶段占比相同。A/B共同路径保留逐历史边GEMV、当前节点最后写入、GNN和CopySlices反向图；HistoryStore每节点保留64槽，查询/insert通常远小于候选与编码/反向成本。对这些共同路径未使用批量GEMM或改变归约顺序来制造加速。')
    add('\n直接事实、推断与未证实假设分别记录在p521_runtime_diagnosis.json。CPU匹配实验支持候选目录维护/查询是真实热点；正式GPU份额、全Epoch收益及最初未插桩尾延迟的唯一原因仍未证实。E3中期约1304万摘要/3批属于枚举密集状态，E5晚期仅约2.1万摘要/3批属于较稀疏状态，说明总节点量不能单独决定每批成本。')
    add('\n### 阶段占比与共享路径审计')
    add('\n下表为独立CPU剖析中各项占采样墙钟百分比，前→后；包含项有重叠，不能相加。中期E3/晚期E5为同3批轨迹预热的匹配剖析，其他为1批热身诊断；不据它们计算发布加速比。A不执行RCD。')
    add('\n| 实验/阶段 | 加载 | 历史query+insert | 子图/投影(含GNN/特征) | GNN | 候选采样 | 候选编码 | Forward/Backward/Adam |\n|---|---:|---:|---:|---:|---:|---:|---|')
    component_rows=[]
    for d in (3,5):
        for model in ('A','B'):
            for stage in ('Early','Middle','Late'):
                folder='matched_profile_E3_middle' if d==3 and stage=='Middle' else 'matched_profile_E5_late' if d==5 and stage=='Late' else f'release_profile_E{d}'
                profile=read(root/folder/'report.json');pair=[]
                for var in ('baseline','optimized'):
                    value=profile['results'][f'{model}_{stage}_{var}'][0];total=value['seconds'];c=value['diagnostic_components']
                    sums={k:sum(row[k] for row in value['phase_seconds']) for k in ('load','forward','backward','optimizer')}
                    pc=lambda seconds:100*seconds/total
                    one=dict(dataset=f'E{d}',model=model,stage=stage,variant=var,profile_folder=folder,
                        load=pc(sums['load']),history=pc(c.get('history_query',0)+c.get('history_update',0)),
                        subgraph=pc(c.get('subgraph_and_projection',0)),gnn=pc(c.get('gnn',0)),candidate=pc(c.get('candidate_sampling',0)),
                        candidate_encoding=pc(c.get('candidate_encoding',0)),forward=pc(sums['forward']),backward=pc(sums['backward']),optimizer=pc(sums['optimizer']))
                    component_rows.append(one);pair.append(one)
                display=lambda key:f'{pair[0][key]:.1f}→{pair[1][key]:.1f}%'
                fb=lambda v:f'{v["forward"]:.1f}/{v["backward"]:.1f}/{v["optimizer"]:.1f}%'
                add(f'| E{d}-{model}/{stage} | '+ ' | '.join(display(k) for k in ('load','history','subgraph','gnn','candidate','candidate_encoding'))+' | '+fb(pair[0])+'→'+fb(pair[1])+' |')
    with (root/'p521_component_profile.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(component_rows[0]));writer.writeheader();writer.writerows(component_rows)
    add('\n所有已执行B剖析均核对为3批/6次只读编码，因此正负编码分类有效；入口另外按批重置分类计数，以兼容全冷启动无负例分支。静态查询、传输、去重和逐边投影仍未改造；不使用会改变浮点归约或RNG的批量GEMM。')
    add('\n## C. 实际优化、等价性与复杂度')
    add('\n唯一生产算法实现差异是 src/mstc/rcd_sampler.py：\n\n- 跨Batch维护(type,relation,side,bucket)成员、节点已见角色和活动桶；只在真实事件观察后移动桶，未提交事务对父目录和三个索引均不可见。set在每个事务首次触及时复制一次，避免逐新节点复制完整角色池。\n- 节点目录事务浅拷贝引用表，使大量候选读取走原生dict，固定属性/条目仍COW；只提交本批写集。不复制Tensor特征，不缓存可训练表示。\n- BLAKE2b用相同字节串的事件前缀状态copy/update，完整digest逐字节相同；纯函数缓存仅1个前缀，原活动桶缓存仍有界。\n- reset清空全部索引；权重checkpoint依旧不含历史/目录。恢复按原协议reset/replay；独立快照仅从权威可见前缀rebuild索引。')
    add('\n没有改src/model.py、共享encoder/sampler/HistoryStore/数据加载与正式配置，没有合并GEMM、AMP/FP16/BF16、TF32、compile或近似候选。A代码路径完全不变，新逻辑仅B实例化。C/D继续复用B，VAL选择/校准/阈值和TEST隔离不变。')
    add('\n设N为已见节点、P为被查询角色池总成员、Q为近距离桶实际枚举候选、R为每节点角色数。P5-20每批有Python O(P)重建和大量Python ChainMap查询；新版本减少重建，更新随本批真实事件与跨桶移动发生，但仍有原生dict O(N)引用表浅拷贝、触及桶的COW集合复制及O(Q log4)精确Top-K。最坏Q仍随历史增长；摘要调用数没有通过减少候选分布而下降。持久索引随节点/角色线性增长，不是常数成本。')
    add('\n### 快照与代表性输入')
    add('\n| 数据集 | 阶段 | 完整前缀批数/事件 | 已见目录节点 | 原生慢回放交叉锚点 |\n|---|---|---:|---:|---|')
    for d in (3,5):
        sr=read(root/f'snapshots_fast_E{d}/report.json')
        for stage in ('Early','Middle','Late'):
            v=sr['snapshots'][stage];add(f'| E{d} | {stage} | {v["prefix_batches"]} / {v["prefix_events"]} | {v["catalogue_nodes"]} | {"精确一致" if v["frozen_replay_anchor_exact"] else "未完整慢回放至此点，见下述证明与限制"} |')
    add('\n快照不是截取晚期事件后从空历史开始。所有前缀事件都顺序登记/insert；快路径仅在单所有者observe中把集合S|{x}复制替换为S.add(x)，计数、first_t、固定属性、角色与顺序仍是冻结代码。前64批逐步核对、E3三阶段/E5早中期完整慢回放锚点逐字段相同；序列化恢复与后续两批邻居/候选/历史更新相同。E5 Late使用该等价逐事件累积完整前缀，未把昂贵的独立慢版回放到Late，不能声称该项也实测完成。')
    add('\n紧凑化仅复制元数据与固定属性到少量Tensor，逐值哈希、恢复和未来候选检查通过；原始快照仍保留。不同早期快照曾使用不同目录哈希编码，锚点比较用实际字段而非比较不同编码的哈希字符串。最终紧凑文件使用一致格式。')
    add('\n## D. 真实CPU端到端对照')
    add('\n每组3轮交错baseline→optimized、optimized→baseline、baseline→optimized；每轮实际测3个连续批，共9个延迟点。应用缓存统一从空开始，先对完整3批轨迹预热，再恢复全部模型/Adam/RNG/HistoryStore/目录，保留合法只读静态缓存，从快照边界重新测同3批。中晚期包含上一窗口尾批及下一窗口批，保留真实短尾批。参数为同Seed初始化，**不是正式中途已训练权重**；两实现初始模型/Adam/RNG摘要相同。所有训练工作量与输入一致，没有缩K/邻居/批大小。')
    add('\n采样包含加载/传输、历史查询更新、候选、forward/backward/Adam；模型构建、快照恢复、索引重建和预热另计。CPU执行同步，未包含Profiler。GPU数据全部未执行：allocated/reserved/利用率/CPU-GPU同步均为N/A，不能把正式GPU利用率贴到这些CPU样本上。')
    add('\n| 实验/阶段 | events/s 前→后 | 中位/合计加速 | batches/s 前→后 | p50/p95/p99 ms 前→后 |\n|---|---:|---:|---:|---|')
    for v in metrics:
        fmt=lambda prefix:'/'.join(f'{v[prefix+"_p"+str(p)+"_ms"]:.1f}' for p in (50,95,99))
        add(f'| {v["dataset"][-2:]}-{v["model"]}/{v["stage"]} | {v["before_events_s"]:.2f}→{v["after_events_s"]:.2f} | {v["median_speedup"]:.3f}× / {v["aggregate_speedup"]:.3f}× | {v["before_batches_s"]:.3f}→{v["after_batches_s"]:.3f} | {fmt("before")}→{fmt("after")} |')
    add('\np90与每轮全部样本见p521_performance_comparison.csv和原始report.json。9个样本不足以可靠估计长期p99。A无任何实现差异，仍观察到约几个百分点的负向短样本结果，不宣称A加速，也不据此证明GPU无回归；采用B分路径候选，后续应更长窗口复测A。')
    add('\n首轮只预热1批时E5-B Late中位数2.458×、合计1.570×，存在forward尾延迟；独立剖析显示历史读取缓存差异，不能把整段差值都归功于候选优化。该轮保留在release_cpu_*，最终性能只使用matched_warm_cpu_*的完整轨迹热身结果。')
    add('\n### 内存与额外成本')
    add('\nRSS是同进程轮后值，受Python/torch高水位与mmap页影响，不能把两个RSS差直接当纯索引开销；索引列是Python可达容器/对象估算上界，引用表是瞬时浅拷贝容量。CPU用户/内核秒涵盖该轮热身及状态恢复，不能与纯采样墙钟相除求利用率。')
    add('\n| 实验/阶段 | RSS MiB 前→后 | 索引/瞬时引用表 MiB | 索引恢复秒 | CPU用户/内核秒 前→后（含热身恢复） |\n|---|---:|---:|---:|---|')
    for v in metrics:
        add(f'| {v["dataset"][-2:]}-{v["model"]}/{v["stage"]} | {v["before_rss_mib"]:.1f}→{v["after_rss_mib"]:.1f} | {v["index_mib"]:.1f}/{v["transient_node_reference_mib"]:.1f} | {v["index_restore_seconds"]:.3f} | {v["before_cpu_user_seconds"]:.3f}/{v["before_cpu_system_seconds"]:.3f}→{v["after_cpu_user_seconds"]:.3f}/{v["after_cpu_system_seconds"]:.3f} |')
    add('\n### 独立剖析与扰动')
    add('\n| 状态/实现 | Profiler墙钟 / 同输入无剖析中位墙钟 | 倍数 |\n|---|---:|---:|')
    for d,stage,folder in ((3,'Middle','matched_profile_E3_middle'),(5,'Late','matched_profile_E5_late')):
        pr=read(root/folder/'report.json')
        for m in ('A','B'):
            for var in ('baseline','optimized'):
                key=f'{m}_{stage}_{var}';pt=pr['results'][key][0]['seconds'];normal=statistics.median(x['seconds'] for x in reports[d]['results'][key])
                add(f'| E{d}-{m}/{stage}/{var} | {pt:.3f}s / {normal:.3f}s | {pt/normal:.3f}× |')
    add('\n更全的Early/Middle/Late组件、图节点/边/历史记录数、GC次数、缺页、mmap、正负编码和cProfile原始数据见release_profile_E*/；这组使用1批预热，只作诊断。matched_profile_*使用与最终性能相同3批热身，才用于上表扰动对照。Profiler可以显著改变甚至反转相对速度，不能以剖析events/s判断收益。默认GPU非剖析phase中Backward/Optimizer为主机区间，精确模块GPU时间仅独立同步剖析可解释。')
    add('\n## E. 严格数值、因果与恢复验收')
    add('\n最终相关CPU回归 **334 passed，51 skipped，0 failed**。51个跳过项为真实CUDA参数用例，本轮没有执行它们；不能沿用P5-20的GPU测试冒充P5-21。新增冻结源码差分覆盖K=1/4/32、16/512微批、摘要强制并列、自环、同时间正例、跨活动桶、新角色、未提交事务三个索引/目录不变、Epoch重置、重建/序列化、锁互斥与繁忙GPU拒绝。')
    add('\nE3/E5 × A/B × Early/Middle/Late共12个真实历史案例，各2个连续实际更新（含窗口边界）；初始全部参数、事件序列、各尺度邻居、事件记录顺序、GNN输入图边序与特征、候选ID/顺序/mask/reason、每步完整历史/目录一致。Type CE、InfoNCE、总损失、全部共享GNN/RCD梯度、全部参数、Adam状态与RNG的最大绝对/相对误差均 **0/0**，没有放宽容差。每个B案例2步均存在非零RCD梯度。checkpoint模型/Adam/RNG恢复精确，正常VAL代码探针一致；完整reset+TRAIN replay→VAL选择协议由既有回归覆盖，探针不是正式VAL指标。')
    add('\n标准权重checkpoint排除历史与派生索引，C/D共享与VAL双选择、正常校准、评分/阈值和真实TEST隔离均保留。严格证据见release_equivalence_E*.json和release_traces_E*/。性能完整轨迹预热与数值取证预热长度不同，但均恢复同一数学起点；静态缓存无编码表示，采样输入相同。')
    add('\n开发中保留的失败/中止：初次回归1项旧分支名断言失败，随后仅扩展允许的隔离分支并加强ff1181ad祖先检查，未改数值断言；验证入口曾有1处引号SyntaxError，已修复并保存日志，未执行训练；两个自建任务为减负主动停止；繁忙GPU拒绝是预期保护行为。旧试测/剖析不混入最终加速统计。最后仅校正prepare_batch文档字符串，benchmark代码与最终核心可执行AST完全一致，见documentation_only_source_delta.json。')
    add('\n## F. Git与可复现命令')
    commit=(root/'code_commit.txt').read_text().strip() if (root/'code_commit.txt').exists() else '待本地提交，最终SHA写入验证目录code_commit.txt'
    add(f'\nBase：`{BASE}`；独立分支：`perf/p5-21-rcd-long-history-v1`；工作树：`{REPO}`；代码Commit：`{commit}`。原分支/正式工作树保留；仅本地提交，不push。完整提交与工作区状态另记录release_identity.json，报告提交仅补文档/汇总表与剖析元数据，不改候选或训练实现。')
    add(f'\nCPU复测（全局验证互斥，输出必须全新）：\n\n```bash\ncd {REPO}\nCUDA_VISIBLE_DEVICES=\'\' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\\n nice -n 19 ionice -c 3 /home/yby/mstc/envs/mstc-pids/bin/python scripts/benchmark_p5_21_long_history.py \\\n --repo {REPO} --dataset THEIA_E3 --device cpu \\\n --snapshots {root}/compact_E3 --output /全新验证目录 \\\n --compare-reference --warmup 3 --batches 3 --repeats 3\n# E5改dataset为THEIA_E5、快照为compact_E5。\n```')
    add(f'\n仅独占空闲GPU时使用以下入口；忙卡自动拒绝，不停止其他任务：\n\n```bash\nGPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\\n PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\\n /home/yby/mstc/envs/mstc-pids/bin/python scripts/benchmark_p5_21_long_history.py \\\n --repo {REPO} --dataset THEIA_E3 --device cuda --physical-gpu-id 0 \\\n --snapshots {root}/compact_E3 --output /全新GPU吞吐目录 \\\n --compare-reference --warmup 3 --batches 3 --repeats 3\n# 另用--trace写全新取证目录，并运行compare_p5_21_traces.py；\n# --profile另写全新目录，不能混入吞吐；E5对应GPU1/compact_E5。\n```')
    add('\n快照可用冻结Git源码重建：benchmark入口--prepare-snapshots --compare-reference --fast-catalogue-replay；完整前缀逐事件登记，禁止用晚期片段+空历史替代。compact_p5_21_snapshots.py完成紧凑化；compare_p5_21_traces.py执行零容差比较。所有入口只写新验证目录，不是正式训练launcher。')
    add('\n正式任务只读状态命令：\n\n```bash\nbash /home/yby/mstc/code/orthrus/scripts/monitor_p5_20_training.sh \\\n /mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944\n```')
    add('\n## G. 结论、未解决风险与替换建议')
    add('\n**建议继续P5-20，暂不替换。** 已得到跨阶段严格CPU等价与B的真实CPU端到端收益，但没有证明正式GPU端到端加速；也没有在GPU上核对长历史梯度/Adam/RNG与尾延迟。不得将PARTIAL写为PASS，不启动新正式训练。')
    add('\n- 近桶枚举、事件摘要和O(N)引用表浅拷贝仍随目录增长；COW触及大桶也有复制成本。额外索引最高约数百MiB，长期GPU训练/多Epoch RSS未完成实测。\n- 所选窗口不是完整Epoch分布，CPU参数为匹配的Seed初始化，未复现正式中途训练权重；完整Epoch/VAL/replay收益不能用这几个加速比外推。\n- E5 Late没有独立慢回放到末期的全程实测锚点；快路径集合等价、前64批/早中锚点、完整顺序前缀与恢复后后缀支撑其状态，限制已明确列出。\n- CPU/GPU热点占比可能不同；A共同逐边投影/反向图未优化，A没有被证明加速，短样本少量负向结果需更长GPU窗口确认。\n- Python对象、GC、mmap页和源窗口局部性仍可造成抖动；只读预取/增线程未实施，不能仅凭全机空闲推荐它们。\n- 批量GEMM、融合、不同归约顺序、低精度/近似采样均未纳入等价候选；未来采用必须单独验收。\n- 本轮验证曾伴随正式进程换出/IO变化，已降低并发；不保证完全无资源扰动。\n- 研究规范固定L_type+0.1L_rcd，Batch512/Epoch6/Seed0/[8,8,8]/K4/temp.2；C/D复用B，A选VAL Type CE，B选VAL Joint且保留Type补充，topk_mean5/include_dst/VAL q=.999均不变。未读取真实TEST或攻击标签，单Seed与既有评估限制继续成立。')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(lines)+'\n')
    (root/a.output.name).write_text(a.output.read_text());print('中文报告与原始比较CSV已生成：'+str(a.output))


if __name__=='__main__':main()
