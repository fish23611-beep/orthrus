#!/usr/bin/env python3
"""Build Chinese delivery from completed, local evidence. No benchmarks launched."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())
def fmt(n):return f'{n:,.3f}'


def trace_summary(path):
    events=read(path)['traceEvents'];sync=[];kernels=[];copies=[];intervals=[]
    for e in events:
        if e.get('ph')!='X':continue
        if e.get('name')=='cudaStreamSynchronize':sync.append(e['dur'])
        if e.get('cat')=='kernel':kernels.append(e['dur'])
        if e.get('cat')=='gpu_memcpy':copies.append(e['dur'])
        if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset'):intervals.append((e['ts'],e['ts']+e['dur']))
    merged=[]
    for l,r in sorted(intervals):
        if merged and l<=merged[-1][1]:merged[-1]=(merged[-1][0],max(r,merged[-1][1]))
        else:merged.append((l,r))
    return dict(stream_sync_count=len(sync),stream_sync_cpu_ms=sum(sync)/1000,
                kernel_ms=sum(kernels)/1000,copy_ms=sum(copies)/1000,gpu_busy_union_ms=sum(r-l for l,r in merged)/1000)


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'docs/perf/test_2h');a=p.parse_args();e=a.evidence;o=a.output
    def result(name):
        assert (e/name/'exit_code').read_text().strip()=='0',name
        return read(e/name/'result/report.json')
    pilot=result('baseline_profile_final' if (e/'baseline_profile_final/exit_code').exists() else 'baseline_profile_v3')
    dense=result('dense_profile');first=result('optimized_early')
    base=result('baseline_early');late=result('optimized_late')
    fixed=(e/'optimized_fixed_early/result/report.json').exists()
    best=result('optimized_fixed_early') if fixed else first
    threads=16;extra_policies=[]
    if (e/'optimized_32_early/result/report.json').exists() and (e/'optimized_32_late/result/report.json').exists():
        early32=result('optimized_32_early');late32=result('optimized_32_late')
        assert early32['event_csv_sha256']==best['event_csv_sha256']
        assert late32['event_csv_sha256']==late['event_csv_sha256']
        assert late32['history_sha256']==late['history_sha256']
        extra_policies=[('32线程早段',early32),('32线程晚段',late32)]
        cost16=sum(r['scoring_seconds']+r['warm']['seconds'] for r in (best,late))
        cost32=sum(r['scoring_seconds']+r['warm']['seconds'] for r in (early32,late32))
        if cost32<cost16:best=early32;late=late32;threads=32
    assert base['events']==best['events']==235427 and base['batches']==best['batches']==461
    assert base['event_csv_sha256']==best['event_csv_sha256']==first['event_csv_sha256']
    assert base['node_scores_sha256']==best['node_scores_sha256']==first['node_scores_sha256']
    assert base['history_sha256']==best['history_sha256']==first['history_sha256']
    assert pilot['event_csv_sha256']==dense['event_csv_sha256'] and pilot['history_sha256']==dense['history_sha256']
    assert best['warm']['cold_warm_exact'] and late['warm']['cold_warm_exact']
    assert (e/'regression_final/exit_code').read_text().strip()=='0'
    e3=result('e3_saved_audit');probe=result('fixed_team_probe')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tests=(e/'regression_final/tests.log').read_text().splitlines()[-1]
    assert (e/'launcher_final_v3/exit_code').read_text().strip()=='0'
    tests+='；启动器最终 '+(e/'launcher_final_v3/tests.log').read_text().splitlines()[-1]
    if (e/'cuda_sampler_regression_v2/exit_code').exists():
        assert (e/'cuda_sampler_regression_v2/exit_code').read_text().strip()=='0'
        tests+='；原CPU套件中唯一条件跳过的CUDA采样器已单独补跑 '+(e/'cuda_sampler_regression_v2/tests.log').read_text().splitlines()[-1]
    scoring_rate=(best['events']+late['events'])/(best['scoring_seconds']+late['scoring_seconds'])
    warm_rate=(best['events']+late['events'])/(best['warm']['seconds']+late['warm']['seconds'])
    min_rate=min(scoring_rate,warm_rate)
    weakest_block=min(best['events_per_second'],best['warm']['events_per_second'],late['events_per_second'],late['warm']['events_per_second'])
    gate=min_rate>=3000
    status='PASS' if gate else 'TARGET_NOT_MET'
    predicted_score=14605144/scoring_rate
    initialization=best['initialization_seconds']
    forecast=initialization+predicted_score+900
    forecast_relation=('低于' if forecast<7200 else '高于')+f'7200秒上限{abs(forecast-7200):.3f}秒'
    speed=best['events_per_second']/base['events_per_second']
    cold_rows=''
    for name,r in [('Golden，同窗口',base),('缓存+16线程，第一轮',first),('最终候选，早段',best),('最终候选，晚段',late)]+extra_policies:
        cold_rows+=f"|{name}|{r['events']:,}|{r['batches']}|{fmt(r['scoring_seconds'])}|{fmt(r['events_per_second'])}|"
        cold_rows+=(f"{fmt(r['warm']['seconds'])}|{fmt(r['warm']['events_per_second'])}|\n" if 'warm' in r else '未测|未测|\n')
    table='|样本/实现|事件|原始微批|冷评分秒|冷 events/s|热评分秒|热 events/s|\n|---|---:|---:|---:|---:|---:|---:|\n'+cold_rows
    identity=f"""冻结 Golden：`e1620245ece27cf0f2edf0cc9873d13068123498`；训练发布：`44cea4c0731e2ed1468fa84b2edf18e22b4ce298`。

checkpoint SHA256：`{best['checkpoint']['sha256']}`。

正式阈值：`7.4787770767369395`。冻结清单与文件实算的校准器 SHA256：`{best['calibrator_sha256']}`。附件中的校准器字符串仅 59 位，缺少 5 个字符；本轮没有替换文件或重新拟合，使用现有冻结清单的完整 64 位值。后续正式授权应以该实算身份为准。

环境：u4090，物理 GPU 1 / worker `cuda:0`，RTX 4090；Python `/home/yby/mstc/envs/mstc-pids/bin/python`。batch=512、原浮点精度、微批/窗口边界、三尺度邻居预算、因果查询后提交、Type-only 正式分数、VAL LOO、src/dst Top-5（自环重复计端点）、q=.999 和全部评估宇宙均保持不变。
"""
    common=f"""性能条件：`{status}`。完整 7200 秒验收：`NOT_YET_VERIFIED`。本轮没有运行 Gate 3、没有运行 Seed 1/2。

证据目录：`{e}`。代码提交：`{head}`，分支 `perf/e5-test-2h-20261117`，工作树 `{ROOT}`。最终运行策略为{threads}个整数排名线程，固定团队{'开启' if fixed else '关闭'}；全部浮点后端保持冻结配置。所有基准通过 nohup 监督进程后台执行，日志、PID、命令和退出码保留；原正式结果与冻结树只读。
"""
    o.mkdir(parents=True,exist_ok=True)
    def write(name,text): (o/name).write_text(text.strip()+'\n')
    coverage_table=''
    if (e/'representative_window_stats.json').exists():
        coverage_table='|窗口|事件数|原175窗口规模分位|不同端点节点|端点复用率|最大单节点端点出现次数|\n|---|---:|---:|---:|---:|---:|\n'
        for r in read(e/'representative_window_stats.json'):
            coverage_table+=f"|{r['window']}|{r['events']:,}|{r['size_percentile']:.2f}%|{r['unique_nodes']:,}|{r['endpoint_reuse_fraction']*100:.3f}%|{r['largest_endpoint_frequency']:,}|\n"
    write('TEST_PERFORMANCE_BASELINE.md',f"""# TEST 原始性能基线

{identity}
原 E3 完整正式流程 8,001.451 秒（2:13:21），4,977,126 TEST 事件，状态 COMPLETED。该时间包括正常 VAL 冻结等原流程，不能除以 TEST 事件数后冒充纯评分吞吐。原指标 TP=6、FP=1947、TN=697230、FN=112；本轮只读全保存事件/节点复算见等价报告。

原 E5：TRAIN 12,385,364 / VAL 3,965,758 / TEST 14,605,144，TEST 175 窗口、28,609 微批。任务提供历史评分约 706 events/s；全部评分外推 {14605144/706:.1f} 秒（约5.75小时），未含其余阶段。原日志完整 TRAIN+VAL replay 137.354 秒，原 worker/wrapper 均 -15；原中断目录未覆盖。

本轮 Golden 真历史 profile：完整 replay {pilot['replay']['seconds']:.3f} 秒，初始化 {pilot['initialization_seconds']:.3f} 秒；24批12,288事件。此运行启用 PyTorch Profiler/cProfile，{pilot['events_per_second']:.3f} events/s 包含取 trace、序列化及冷启动干扰，不用于正式吞吐比较。

无 profiler、同一完整连续窗口对照如下。早段窗口为 0/1/2，146,467 / 38,903 / 50,057 事件；同时覆盖重复端点密集段与窗口切换。晚段为113/114/115，起点前额外完整重放 {late['prefix_events']:,} 个 TEST 前缀事件，以保留大历史状态。它们是有界 benchmark，不能替代全量正式评估。

{table}

{coverage_table}

复用率定义为1-unique(src∪dst)/(2N)，不使用标签。窗口0位于原窗口大小约P85，1/2端点复用率超过95%，115接近最小窗口；晚段在25,997,861条完整先行真实事件上下文后开始，覆盖大小窗口、重复节点、跨窗口及大历史。极端最大568,543事件窗口未做完整forward，因此不把这些代表样本当全量压力保证。
“冷”指新 worker 内静态缓存/CUDA graph 尚未复用；“热”在同一进程保留不可变缓存和 graph，先 reset 并完整重建相同起始历史后评分。OS page cache 未全局清空，不声称是冷磁盘实验；没有只展示最快窗口。重放、缓存构建和校准器加载成本单列，不计作评分吞吐分母；完整耗时预测必须再加回。

{common}
""")
    stages=[('01_deserialize','1 数据加载/反序列化'),('02_batch_prepare','2 Python准备及历史行适配'),('03_history_query','3 历史查询'),('04_neighbor_sampling','4a 邻居采样'),('04_rcd_sampling','4b RCD候选排名'),('05_feature_index','5a 特征索引'),('05_graph_scan','5b 图记录扫描'),('05_feature_assembly','5c 特征组装'),('06_h2d','6 CPU→GPU'),('07_gnn_forward','7a GNN forward'),('07_encoder_other','7b 编码其余/冷graph'),('07_model_other','7c 模型其他'),('08_type_loss','8 Type loss'),('09_d2h','9 GPU→CPU'),('10_score_collection','10 分数收集'),('11_calibration_aggregation_csv','11 校准/聚合/CSV'),('12_history_update','12a 历史更新'),('12_catalogue_commit','12b 目录提交'),('13_gpu_scalar_sync','13a 显式GPU标量同步')]
    def phase_table(r):
        total=r['timings']['batch_wall']['seconds'];rows=[]
        for key,title in stages:
            v=r['timings'].get(key,dict(seconds=0,p50=0,p95=0,p99=0))
            rows.append(f"|{title}|{v['seconds']:.6f}|{v['seconds']/total*100:.2f}%|{v['p50']*1000:.3f}|{v['p95']*1000:.3f}|{v['p99']*1000:.3f}|")
        residual=max(0,r['scoring_seconds']-sum(v['seconds'] for k,v in r['timings'].items() if k!='batch_wall' and not k.endswith('.inclusive')))
        raw=r.get('batch_metrics',[])
        if raw:
            values=sorted(max(0,b['batch_wall']-sum(v for k,v in b.items() if k not in ('batch','events','batch_wall') and not k.endswith('.inclusive'))) for b in raw)
            def percentile(q):
                x=(len(values)-1)*q;i=int(x);j=min(i+1,len(values)-1)
                return values[i]+(values[j]-values[i])*(x-i)
            quantiles='|'.join(f'{percentile(q)*1000:.3f}' for q in (.5,.95,.99))
        else:quantiles='未记录逐批残差|未记录逐批残差|未记录逐批残差'
        rows.append(f'|13 其他/trace/循环/等待|{residual:.6f}|按整段残差|{quantiles}|')
        return '|阶段（CPU wall，自耗时）|累计秒|占batch wall|每批P50 ms|P95 ms|P99 ms|\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(rows)
    fast=trace_summary(e/'dense_profile/result/trace_3.json');slow=trace_summary(e/'dense_profile/result/trace_21.json')
    latency='|无PyTorch/cProfile插桩，512事件完整微批|批数|P50 ms|P95 ms|P99 ms|\n|---|---:|---:|---:|---:|\n'
    for label,r in [('Golden早段',base),('第一轮早段',first),('最终早段',best),('最终晚段',late)]:
        values=sorted(b['batch_wall'] for b in r['batch_metrics'] if b['events']==512)
        def q(p):
            x=(len(values)-1)*p;i=int(x);j=min(i+1,len(values)-1)
            return (values[i]+(values[j]-values[i])*(x-i))*1000
        latency+=f'|{label}|{len(values)}|{q(.5):.3f}|{q(.95):.3f}|{q(.99):.3f}|\n'
    write('TEST_HOTSPOT_AUDIT.md',f"""# TEST 性能热点审计

先只读检查 E3/E5 worker、launcher、paired_evaluation→paired_experiment.score_batches→MSTCRCDOrthrus.forward→candidate_sampler / encoder / history / MappedHistory，完成 Golden profile 后才修改独立树。

真实路径并非仅一次 Type head：B forward 仍准备精确 RCD 候选，分别编码正例和去重候选，计算关系诊断；只在最终 event_score 选 Type。原 CSV 保留关系字段，不能直接删掉这条路径。输出端为 csv.DictWriter 逐事件追加，原程序没有逐事件 flush/DataFrame。

主热点：①候选 BLAKE2b 精确排名随关系/桶规模剧烈变化；②原24GiB上限不足以容纳34,454,324,058字节静态行，回退路径反复分组/适配；③大量小 H2D/D2H 及 CUDA stream 同步；④模型冷 graph/小kernel launch；⑤校准/完整CSV持续开销。它们由 cProfile、Kineto CPU/CUDA trace 和持续 benchmark 共同支持，不能仅凭GPU利用率推断。

Golden 24批（含profile开销）：

{phase_table(pilot)}

稠密缓存对照24批（含profile开销）：

{phase_table(dense)}

用于Gate1延迟参考的常规完整微批（含准备、收集、校准及CSV）如下，不能把前述含trace停止/导出的P95当生产延迟：

{latency}

注意：表中 self 与 `.inclusive` 未重复相加；历史行适配归到2而不是当成当前batch准备。Golden补采通过私有进程内Tensor.to/cpu/item等价包装，将模型内部的传输也归入6/9/13a；稠密首轮profile仍仅对外层batch传输单列，内部传输包含在装配/forward wall，不能把这两表的6/9当成独立加速倍数。全模型GPU传输/同步另有trace证据。13残差累计包含profiler停止/导出；分位数按逐批wall扣除全部互斥阶段的残差计算，batch外导出不能伪造成逐批分位数。无法将CPU等待和GPU设备时间相加。源码已有mmap缓存，所测评分段反序列化0不表示初始化I/O为0。

快批 trace：`{json.dumps(fast,ensure_ascii=False)}`；纯关系2慢批：`{json.dumps(slow,ensure_ascii=False)}`。单位ms，GPU busy为kernel/copy/memset区间并集，排除嵌套GPU annotation。慢批 CPU 约700ms，其中候选准备约570ms；GPU工作只占很短区间，且在候选准备后才启动。cProfile 慢/快混合4批里 catalogue_select累计1.383秒，不能用最初两条快trace解释所有微批。

Golden RSS峰值 {pilot['rss_peak_kib']/1024**2:.3f}GiB / GPU分配峰值 {pilot['gpu_peak_bytes']/1024**3:.3f}GiB；稠密profile RSS {dense['rss_peak_kib']/1024**2:.3f}GiB；最终早段 RSS {best['rss_peak_kib']/1024**2:.3f}GiB / GPU {best['gpu_peak_bytes']/1024**3:.3f}GiB。这是进程RSS/torch分配峰值，包含文件映射，不等同GPU总reserved或全机内存。

证据：各任务 result/operator*.txt、trace_*.json、cpu_profile.pstats/txt、report.json 的 timings/batch_metrics。profile限24批、其中最多4批CUDA trace、4批cProfile；Gate2无这两类profiler。常规轻量阶段计时仍开启，真实吞吐包含它及全部收集/CSV开销。

{common}
""")
    candidate_rows=[]
    for r in probe['trials']:
        left=statistics.median(r['variants']['frozen']['seconds'][1:]);right=statistics.median(r['variants']['fixed_team']['seconds'][1:])
        candidate_rows.append(f"|{r['batch']}|{left:.6f}|{right:.6f}|{left/right:.3f}|")
    native_table='|真实TEST微批（零基）|原团队16线程秒|固定团队16线程秒|局部倍数|\n|---|---:|---:|---:|\n'+'\n'.join(candidate_rows)
    thread_note=''
    if (e/'thread32_probe/result/report.json').exists():
        screen=read(e/'thread_screen_status.json');probe32=result('thread32_probe')
        rows=[]
        for r in probe32['trials']:
            values=r['variants']['fixed_team']['seconds']
            rows.append(f"|{r['batch']}|{', '.join(f'{x:.6f}' for x in values)}|{statistics.median(values[1:]):.6f}|")
        thread_note='\n最后检查32线程，全部候选摘要仍精确一致。相对16线程，三个上下文累计候选速度比为'+fmt(screen.get('candidate_speedup',0))+'，未达到预声明1.1倍门槛，因此没有选择最快的0.285秒单点，也没有启动32线程整窗口。完整四次耗时（含首次构建）如下：\n\n|微批|32线程固定团队四次秒|后三次中位秒|\n|---|---|---:|\n'+'\n'.join(rows)+'\n'
    write('TEST_OPTIMIZATION_PLAN.md',f"""# TEST 优化方案与收益预算

目标为全流程＜7200秒，内部初始化/replay≤600、评分≤5400、后处理≤900，总目标≤6900；持续完整评分≥3000 events/s。706→3000需要约4.249倍，不预设一定可达。

第一轮：将只读稠密静态缓存上限由24提高至48GiB，实际仍只分配32.088GiB。保留原adapter及所有校验，按原事件ID gather；加入schema、完整源身份/范围/config、内容SHA256及重用完整性检查。进程入口要求至少90GiB可用RAM、150GiB输出空间。不能缓存未来邻居/候选/模型表示，HistoryStore仍是可见性唯一依据。

第一轮微批样本中历史特征查询累计提速约38.57倍，但原候选排名已占约一半CPU wall；按Amdahl，仅消除这一部分I/O/适配也不可能自动得到3倍端到端收益。扩大缓存的54秒左右构建/校验成本必须加入初始化。

第二轮：实测8线程候选0.8728秒左右、16线程0.7133秒，1线程约2.88秒。只改变整数精确摘要/Top-K的工作分片。再针对每事件按桶规模改变OpenMP团队的问题，构建独立可选固定团队库，先跑三个真实前缀上下文（完整TRAIN+VAL及TEST前缀），再进入整窗口。以下中位数排除各自首次派生目录构建，首次成本保留在原始JSON，不用于冒充完整评分。

{native_table}

{thread_note}

预声明筛选：已知热点≥1.2倍、三个上下文累计候选时间≥1.1倍、任一上下文退化不超过10%，且输出/特征/原因摘要严格相同。固定团队{'通过筛选并完成整窗口' if fixed else '未选入最终候选'}。所有浮点模型算子不改；审计callback仍强制串行枚举原顺序。

第三轮候选及上限：CPU哈希在慢批仍有明显下界；进一步考虑混合CPU调度、GPU整数BLAKE2b及精确Top-K、受控输入准备重叠。GPU方案须处理逐事件目录可见性、桶移动/事务回滚、byte序和摘要比较，不能先采未来目录；工程估计原型3～5天、再2～3天进行因果/事务/位级差分和持续基准，仍不保证两小时。未把这些估计当作已实现收益。只优化CSV/同步无法单独消除约80%的慢批候选成本。原始训练协议与全部输出保持。

{common}
""")
    windows='|块/窗口|事件|秒|events/s|\n|---|---:|---:|---:|\n'
    for label,r in [('早段冷',best),('晚段冷',late)]:
        for w in r['windows']:windows+=f"|{label}/{w['index']}|{w['events']:,}|{w['seconds']:.3f}|{w['events']/w['seconds']:.3f}|\n"
    write('TEST_OPTIMIZATION_REPORT.md',f"""# TEST 优化实测报告

{common}
{identity}
{table}

同窗口、同事件、同checkpoint的冷评分实际加速：**{speed:.3f}倍**。相对用户提供的历史706 events/s，早段最终候选为{best['events_per_second']/706:.3f}倍；后者跨采样范围，不能称为全量E5实测加速。原706及优化后上述吞吐均明确保留，未把forward吞吐当端到端评分。

{windows}

最终早段初始化 {initialization:.3f}秒，含TRAIN+VAL replay {best['replay']['seconds']:.3f}秒、诊断tracker replay {best['tracker_replay_seconds']:.3f}秒、静态缓存构建/内容校验 {best['history_build_seconds']:.3f}秒、校准器反序列化 {best['calibration_load_seconds']:.3f}秒。late额外前缀重放 {late['prefix_events']:,}事件 / {late['prefix_seconds']:.3f}秒，是benchmark起始上下文恢复成本，不能冒充正式流程必需的重复重放。

本轮相关回归：`{tests}`。部分早期工具启动/测试失败已保留并修复：工作树GT只读路径初始化、压缩历史表审计接口、新增测试的features字典序列化及原有分支白名单。本轮自建v2工具在评分前以-15停止并重启，原正式E5的-15证据从未修改。初始profile数据含插桩，未拿其wall比值作为最终加速。

实施文件：paired_data.py（缓存身份/完整性）、native_sampler.py与native/rcd_native.cpp（独立可选整数线程团队）、build_e3b_native_sampler.py（隔离构建）；新增bounded benchmark/监督队列、原始E3结果复核、正式新输出launcher、精确回归、报告生成脚本。tests/test_mstc_rcd.py仅增加本隔离分支合法名称，原不可变提交断言保留。默认冻结动态库未覆盖，固定团队库以独立路径/构建清单隔离。完整文件清单用 `git diff --name-status e1620245ece27cf0f2edf0cc9873d13068123498 HEAD`。

{rollback_text(e)}
""")
    write('TEST_EQUIVALENCE_REPORT.md',f"""# TEST 严格等价验证

{identity}
Gate1真实GPU：Golden与稠密缓存8线程均12,288事件，完整原字段CSV SHA256一致：`{pilot['event_csv_sha256']}`；Top-5摘要及邻居/事件ID/时间/方向/计数五组最终历史SHA256一致。16线程及固定团队的真实候选ID/mask/feature/reason摘要严格一致，具体三上下文见fixed_team_probe，线程改变只改变精确全序Top-K的分片。

Gate2真实GPU：早段完整235,427事件 / 461原始微批，Golden、缓存16线程、最终候选的CSV逐字节完全一致：`{best['event_csv_sha256']}`。因此事件ID/顺序、时间、raw Type score、全部RCD诊断字段、calibrated score与原格式均精确一致；并比较Top-5摘要及完整五组历史数组SHA。各冷/热CSV也逐字节一致。不是仅用混淆矩阵判等。

CPU回归显式比较E3/E5所有静态读取字段、重复/乱序ID、返回值所有权、未来缺口/越界、normal→TEST缓存隔离、文件身份变化、内容损坏拒绝；同一权重比较全部事件记录、候选索引/特征、所有三尺度邻居索引/掩码、全部历史状态、参数不变、score+commit与完整prefix replay。LOO正常参考与Top-5端点重复语义保持。原生差分覆盖1/4/8/16线程、可见性、排除、自环相关端点、事务回滚及审核callback枚举顺序。`{tests}`。

E3已有正式结果：只读验证原result_sha256清单，重算全部4,977,126保存事件的src/dst Top-5，逐节点精确对比699,295节点分数/阈值预测，重新计算原指标并完全一致；耗时{e3['seconds']:.3f}秒。没有把它表述为一次新的全量E3模型推理，新增实现全量E3 forward未重跑。E3/E5合成真实格式链路均有分数/索引精确差分。

E5全量覆盖协议：原source.open_test仍固定175窗口、14,605,144事件、28,609微批；所有bench source.nodes使用完整宇宙，缩短的只有获准的Gate1/2目标评分范围。正式新launcher仍调用原worker的独立全事件顺序/Top-5/阈值/节点宇宙/指标复算及最终原始输入SHA审计；未执行全量，因此不能声称这些运行时覆盖断言本轮已全量通过。TEST标签在性能benchmark/probe中由audit hook禁止打开；E3指标检查是独立结果复核，不向优化选择提供标签/指标，线程策略只由运行时间和严格输出差分选择。

Gate1/2：`PASS`（上述已测范围的严格等价），完整E5：`NOT_YET_VERIFIED`。无浮点容差放宽、无模型/精度/batch/阈值改动。
""")
    write('TEST_2H_FEASIBILITY.md',f"""# E5 两小时可行性与正式运行门禁

**性能条件 `{status}`；完整7200秒验收 `NOT_YET_VERIFIED`。**

|项目|实测/口径|
|---|---|
|原E5 TEST吞吐|任务/原日志约706 events/s|
|优化后早段冷/热|{best['events_per_second']:.3f} / {best['warm']['events_per_second']:.3f} events/s|
|优化后晚段冷/热|{late['events_per_second']:.3f} / {late['warm']['events_per_second']:.3f} events/s|
|同窗口冷实际加速|{speed:.3f}倍|
|完整TRAIN+VAL replay|{best['replay']['seconds']:.3f}秒，16,351,122事件|
|初始化合计|{initialization:.3f}秒（包含上述replay与缓存/校准器加载）|
|有界TEST实测|{best['scoring_seconds']:.3f}秒 / 235,427事件；晚段{late['scoring_seconds']:.3f}秒 / {late['events']:,}事件|
|E5全量评分耗时|未实测；下述外推不能验收|
|E5完整后处理耗时|未实测；预算900秒，不能当作实测|
|进入完整正式验收性能条件|{'已通过本轮代表窗口性能门槛，仍须用户授权' if gate else '未通过；不得以此结果启动正式验收'}|
|完整7200秒验收|NOT_YET_VERIFIED|

仅作容量规划的外推：早/晚样本按事件数和实际wall加权吞吐{scoring_rate:.3f} events/s；14,605,144/该吞吐={predicted_score:.3f}秒；加实测早段初始化{initialization:.3f}秒与假设后处理预算900秒，总计**{forecast:.3f}秒**，{forecast_relation}。后处理0～900秒时为{initialization+predicted_score:.3f}～{forecast:.3f}秒。该区间不是统计置信区间或最坏情况保证；样本只占全量事件{(best['events']+late['events'])/14605144*100:.3f}%，175窗口分布、极大568,543事件窗口、OS真冷I/O、完整CSV/指标/输入最终SHA尚未全量覆盖。总预测即使低于7200，也不等于通过预算门槛；预测评分相对5400秒预算差{predicted_score-5400:.3f}秒，完整目标仍只可标记NOT_YET_VERIFIED。

持续3000 events/s对应全部评分约4868.381秒（普通512事件批约170.667ms）。全部代表块按真实事件数/评分wall加权，冷/热为{scoring_rate:.3f}/{warm_rate:.3f} events/s；Gate2使用二者较低值{min_rate:.3f}，距3000需{3000/min_rate:.3f}倍。最弱单块为{weakest_block:.3f}，单列负载差异，不擅自要求每个窗口均达3000。慢批候选精确哈希仍是主要差距，进一步降低CPU/GPU传输或改CSV不能单独抹平它；后续GPU整数哈希/精确Top-K需要新的独立正确性与因果事务验证，不能以换近似采样来达标。

正式方案已提供：`scripts/launch_e5_test_optimized.py`，只支持E5-B Seed0，使用新目录，复用冻结校准/阈值及原完整worker审计；从Python child Popen前计时到最终SHA256/结果及状态持久化，启动/导入/checkpoint/重放/收集/I/O/指标均在内。预留1秒末尾receipt写入余量，记录原始elapsed与保守runtime；只有保守runtime<7200才可PASS，否则TARGET_NOT_MET。正式使用前仍应检查文件系统最终写入延迟是否落在余量内。

当前qualification为`{status}`；`--prepare`会拒绝未达标资格，不会创建/启动正式输出。用户未来授权也不替代性能门禁。本轮未调用prepare/start/worker/wrapper正式路径。

{rollback_text(e)}

{common}
""")
    qualification=dict(status=status,git=head,checkpoint_sha256=best['checkpoint']['sha256'],calibrator_sha256=best['calibrator_sha256'],
        gate1_equivalence='PASS',gate2_equivalence='PASS',gate2_min_events_per_second=min_rate,fixed_team=fixed,sampler_threads=threads,formal_7200_status='NOT_YET_VERIFIED',
        representative_weighted_events_per_second=scoring_rate,estimated_total_with_900s_postprocess=forecast,
        evidence=str(e),tests=tests)
    (e/'qualification.json').write_text(json.dumps(qualification,ensure_ascii=False,indent=2))
    (o/'RESULTS.json').write_text(json.dumps(qualification,ensure_ascii=False,indent=2))
    print(json.dumps(qualification,ensure_ascii=False,indent=2))


def rollback_text(e):
    return f"""## 运行与安全回滚（全部命令环境为u4090）

本轮监控证据：`tail -f {e}/<job>/worker.log`，`cat {e}/<job>/exit_code`，`cat {e}/<job>/worker_pid`，`nvidia-smi -i 1`。每个job保存command.json、监督/worker PID与退出状态；matrix_status.json保存队列状态。

未来只有资格PASS、用户审阅并授权后，才执行（当前禁止启动）：

```bash
# u4090 / bash
cd {ROOT}
/home/yby/mstc/envs/mstc-pids/bin/python scripts/launch_e5_test_optimized.py --prepare --output /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_perf2h_v2 --qualification {e}/qualification.json
# 仅在用户后续明确授权后：
/home/yby/mstc/envs/mstc-pids/bin/python scripts/launch_e5_test_optimized.py --start-authorized-full-e5-seed0 --output /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_perf2h_v2
```

默认调用不带正式授权开关会拒绝。launcher检测GPU1占用、RAM/磁盘、清洁Git与逐文件封存、资格Git/模型/校准器，写入新路径；后台nohup、worker/监督PID、日志、退出码、最终SHA/coverage/状态持久化。原中断目录永不复用。

回滚不需改原树：停止采用此分支即可。若后续新正式运行需安全终止，先核对新输出launcher/worker_pid在/proc的cmdline确实指向本树及新输出，再仅对该worker发送SIGTERM，让监督器持久化失败状态；保留全部输出/日志。诊断回退可在新job使用`run_test_2h_job.py --job <新路径> --windows 3 --golden`，固定团队关闭、24GiB缓存上限、8线程；这仍是有界benchmark，不会复活已中断正式运行。任何正式重跑必须另行授权且使用新输出。不得终止其他用户进程或删除原始结果。
"""


if __name__=='__main__':main()
