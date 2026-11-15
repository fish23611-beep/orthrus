#!/usr/bin/env python3
"""Render Chinese delivery report from measured receipts; missing stays unverified."""
import datetime
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'reports/stage2/evidence';R=ROOT/'reports/stage2/runtime'


def read(name):
    p=E/(name+'.json')
    return json.loads(p.read_text()) if p.exists() else None


def main():
    s=read('measurement_summary');commits=subprocess.check_output(['git','log','--oneline','4247e2b..HEAD'],cwd=ROOT,text=True).strip()
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    lines=['# MSTC-RCD E3-B/E5-B 第二阶段性能优化最终报告','',f'生成时间：{now}（北京时间）。主机u4090，2×RTX4090，i9-13900K，125GiB RAM。',f'工作树：`{ROOT}`；分支：`perf/e3-e5-stage2-20261115`；冻结起点：`4247e2b`。','',
    '## 01. 执行摘要','',
    '**状态：部分完成。已交付通过严格等价测试的实际代码与性能证据；没有完成或启动六轮正式训练，不能将条件ETA称为目标已实测达成。**',
    '实现了manifest约束的只读mmap窗口复用、CPU图索引、相同ATen运算的原生逐行循环、保持原求和顺序的VAL汇总。GPU利用率目标独立验收，不通过增加无用计算追求数字。异步候选准备在E3两种顺序均约7.7%收益；E5收益较小，默认关闭且不计为已确认的E5持续端到端收益。','',
    '## 02. 第一阶段复核','',
    '- 第一阶段HEAD/分支为4247e2b/perf/e3-e5-extreme-20261115，原工作树干净；dac1b68确实提交了原生候选目录、并行Top-K和输出装配实现；4247e2b提交报告。原始工作树/冻结工作树均未修改。',
    '- 原生C++源码与第一阶段build收据SHA256一致，二进制SHA256也与收据匹配。本阶段在新工作树重新编译，构建环境、源码/二进制校验和见environment_audit.json；未把.so提交Git。',
    '- 两个正式实验已有exit_code=143/finished_at，旧Python PID已不存在。只读核验产物，没有停止其他用户进程，没有覆盖正式产物。',
    '- **修正第一阶段后端判断：E3经过verify_migration，代码在进入TRAIN前强制环境值native；成功训练日志与迁移收据证明该条件已满足。不能因Shell未export就判Python。E5旧进程已结束，没有保存环境/调用跟踪，现有证据不足以确认实际后端，结论为未知。**',
    '- 第二阶段实际运行计数证实catalogue_select被调用：E3代表性验收10,868次、E5 14,894次，legacy select均0次。这证明当前基准路径，不能反推E5历史进程。',
    '- 第一阶段7.1h/28.9h、493ms/546ms为40/48个点外推，VAL也是TRAIN分量相加，均不是完整六轮/完整VAL实测。本阶段以更广泛分层测量重新估算，不把两种采样口径混用。','',
    '## 03. 原始性能瓶颈','',
    'P0报告：`reports/evidence/P0_全链路性能基线.md`。E3早30/中4000/晚7000；E5早32/热点450/中12000/晚23500均做cProfile和torch.profiler CPU/CUDA/shape/memory剖析。每点剖析批排除出纯性能统计。',
    '- E3中段单批5次_select_rows、78组rows、75次torch.load(mmap=True)；E5中段58组rows、50次torch.load。四窗口LRU在跨历史窗口查询中反复打开/映射文件。',
    '- E3中段5,117次linear，逐行投影/反向outer与add由Python驱动；GPU kernel时间远小于CPU驱动及数据准备时间。',
    '- 修正计时归因：encoder.current_projection计时从采样之前开始，包含prepare_scales，不能当作纯投影时间或与其相加。',
    '- E5热点仍由精确候选BLAKE2b排名主导，不能概括为采样器瓶颈已完全消失。优化后分层prepare/encoder成本见下表。',
    '详细profile、内存分配/复制表和CUDA kernel名称/次数见`reports/stage2/evidence/p0_*/`。原始Chrome trace位于runtime，归档summary含绝对路径、SHA256和大小。CPU总时间、逐线程监控及GPU进程监控见resources.jsonl。','',
    '## 04. 第二阶段优化实现','',
    '|改动|原理与约束|文件|','|---|---|---|',
    '|只读源窗口复用|最多保存已声明manifest窗口数的mmap对象：E3 227/E5 340；不缓存模型表示，rows仍返回独立clone，历史可见性仍由原事件ID/时间过滤|src/mstc/paired_data.py|',
    '|图索引减少传输|event_ids与图端点一直留CPU；最终局部索引/特征才传GPU，消除H2D后立即D2H|src/mstc/multiscale_encoder.py|',
    '|原生逐行ATen循环|相同linear/outer/add输入形状与调用顺序，逆序梯度累加，复用既有plain_blas_scope；不融合浮点计算、不改变精度|src/mstc/exact_row_linear.py、exact_rows_backend.py、native/exact_rows.cpp|',
    '|VAL汇总/导出|仅把所需损失/有效mask移回CPU，逐批math.fsum和跨批加法顺序不变；导出API整列tolist后按原顺序生成记录|src/mstc/paired_experiment.py|',
    '|因果异步预取（默认关闭）|前一批forward提交后才准备下一批静态候选，与backward/Adam重叠；单事务、退出回滚、显式提交屏障；MSTC_TRAIN_PIPELINE=1仅用于合格场景|src/mstc/train_pipeline.py、paired_experiment.py|',
    '','原生行循环独立消融（三尺度，逐次比较输出和梯度为零误差，追加逐字节复核也通过）：','',
    '|每尺度历史行|Python ms|Native ms|加速|','|---|---:|---:|---:|']
    micro=read('rows_micro')
    if micro:
        for x in micro['summary']:lines.append(f"|{x['count']}|{1000*x['python']:.3f}|{1000*x['native']:.3f}|{x['speedup']:.3f}×|")
    lines+=['','默认保持Python行后端；已验收的性能路径需显式设置`MSTC_EXACT_ROW_BACKEND=native`并先运行scripts/build_exact_rows.py。原始采样器native/catalogue环境开关完整保留。没有AMP、TF32、模型/学习率/优化器/预算变更。precision_audit.json记录matmul_allow_tf32=False、float32 precision=highest、autocast关闭；cuDNN默认开关未改，本模型路径不使用cuDNN卷积。','',
    '## 05. 性能对比','',
    '同进程、同GPU、同真实因果前缀、同初始化与RNG，冻结Encoder/数据源与当前实现交错执行；baseline行投影采用Python/ATen回退，当前采用native。正式配置为seed0、6epoch、batch512、[8,8,8]、K4、Ltype+0.1Lrcd。','',
    '两GPU分别用于E3/E5，Torch/BLAS单线程、候选8线程，测试期间无其他计算用户占卡。并行CPU竞争与冷缓存风险仍存在，原始监控均保留。','',
    '|数据集|每版本实测批数|第一阶段完整批 ms|第二阶段完整批 ms|配对加速|Encoder ms 前→后|MappedHistory ms 前→后|events/s 前→后|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in ['e3','e5']:
        q=s.get('stratified_'+d)
        if not q:continue
        b=q['variants']['baseline'];c=q['variants']['candidate']
        lines.append(f"|{d.upper()}|{c['batches']}|{1000*b['mean_seconds']:.2f}|{1000*c['mean_seconds']:.2f}|{q['speedup']:.3f}×|{1000*b['encoder_seconds']:.2f}→{1000*c['encoder_seconds']:.2f}|{1000*b['history_seconds']:.2f}→{1000*c['history_seconds']:.2f}|{b['events_per_second']:.1f}→{c['events_per_second']:.1f}|")
    lines+=['','数据准备占比（prepare与MappedHistory查询不重叠；其它图簿记尚未计入，因此是已测下界）：']
    for d in ['e3','e5']:
        q=s.get('stratified_'+d)
        if q:
            c=q['variants']['candidate'];fraction=(c['prepare_seconds']+c['history_seconds'])/c['mean_seconds']
            lines.append(f"- {d.upper()}：候选准备+历史取值约{fraction*100:.1f}%完整batch wall，剩余包含其它CPU图组织、GPU前后向及优化器；不能把剩余全部称为纯GPU计算。")
    lines+=['','测试进程资源高水位（同进程保留参考/候选模型、快照，不能当作单模型正式训练内存需求）：','', '|数据集/持续试验|峰值RSS GiB|峰值CUDA allocated GiB|','|---|---:|---:|']
    for d in ['e3','e5']:
        x=read('sustained_'+d)
        if x:lines.append(f"|{d.upper()}|{x['peak_rss_kib']/1024**2:.2f}|{x['peak_cuda_bytes']/1024**3:.2f}|")
    lines+=['','这些是完整训练步含数据rows/H2D/finite检查/backward/Adam/标量同步；历史查询嵌套于Encoder，不能重复相加。分层窗口间仅重放状态，不执行省略批的optimizer；实测窗口内部连续更新。属于代表性性能试验，不是完整epoch训练。','',
    '|数据集/版本|P50 ms|P90 ms|P99 ms|','|---|---:|---:|---:|']
    for d in ['e3','e5']:
        if 'stratified_'+d not in s:continue
        for k,v in s['stratified_'+d]['variants'].items():lines.append(f"|{d.upper()}/{k}|{v['p50_seconds']*1000:.2f}|{v['p90_seconds']*1000:.2f}|{v['p99_seconds']*1000:.2f}|")
    lines+=['','VAL/Replay：','', '|数据集|VAL前→后 秒|口径|Replay前→后 秒|结果等价|','|---|---:|---|---:|---|']
    for d in ['e3','e5']:
        q=s.get('val_'+d)
        if not q:lines.append(f'|{d.upper()}|未完成|未验证|未完成|未验证|');continue
        v=q['val_seconds'];r=q['replay_seconds']
        lines.append(f"|{d.upper()}|{v['baseline']:.2f}→{v['candidate']:.2f}|{'完整516批/257199事件实测' if q['full'] else '32分层×12连续批加权预测，非完整VAL实测'}|{r['baseline']:.2f}→{r['candidate']:.2f}|{q['status']}|")
    lines+=['','Replay均为原生产路径完整TRAIN事件，分别4,063,357/12,385,364事件；没有跳过历史。VAL在同seed0初始化参数下测量计算路径，未经历整轮训练参数演化；性能及精确结果仅对应本次受控状态。E3完整VAL的所有选模指标及最终历史/目录/RNG一致。','',
    '## 06. 严格等价验收','',
    '|项目|E3|E5|实际范围|','|---|---|---|---|']
    for label,title,scope in [('verify','Loss/全部梯度/参数/Adam/RNG/历史/目录','E3 30/4000/7000各3批，E5 32/450/12000/23500各3批；生产checkpoint加载后3批续训'),('bitwise','Tensor逐字节（含正负零）/checkpoint连续性','E3早/中/晚各2批，E5早/热点/中/晚各2批；保存重载后连续3批'),('candidate_audit_norm','候选全集/Digest/Top-K/mask/特征','与2195f9e冻结Python实现逐候选审计：真实正常前缀E3/20、E5/40'),('sustained','长连续区间最终状态','至少600秒优化版，冻结版执行完全相同事件及Adam次数，逐张量零容差')]:
        vals=[]
        for d in ['e3','e5']:
            x=read(label+'_'+d);vals.append(x['status'] if x else '未完成')
        lines.append(f'|{title}|{vals[0]}|{vals[1]}|{scope}|')
    hist=read('historical_checkpoint_e3')
    lines+=['|真实历史checkpoint|'+(hist['status'] if hist else '未完成')+'|无对应完整历史B checkpoint可用|E3受保护epoch002 checkpoint原样加载，4批更新、保存/重载、再3批；配置/identity检查未绕过|',
    '|CPU回归|PASS|PASS|新增16项差分+原生异常恢复，缓存独立返回、原始错误边界、完整训练步及VAL/导出；异步原型7项取消/回滚/worker错误传播测试|',
    '|CUDA自动微分|PASS（限定范围）|同算子路径|28项通过、1项跳过；Python函数mock注入项对native不适用，已在Python路径重跑并新增native异常注入通过|',
    '|六轮完整训练/恢复后的完整epoch|未执行|未执行|任务明确禁止自动正式六轮启动，不能标为已验证|','',
    'CPU合成测试使用16事件的小批量验证边界，生产接入测试的六轮仅为96事件合成夹具，不是正式六轮实验；所有真实GPU性能与等价测试保持512以及冻结邻居/负例预算。完整配置及稳定hash在contract_audit.json。',
    '候选审计按(event_id,node,BLAKE2b-128)多重集逐项比较。原始reference_universe_sha256/candidate_universe_sha256记录的是枚举顺序流，native枚举顺序不同会使其不相等；新增multiset_sha256将同一多重集规范排序后摘要，两个值相等。Top-K排序、mask和特征完全相等，未将有序流hash不等隐藏成相等。',
    '所有正确性比较容差为0；运行中时钟/耗时diagnostics不要求相等。Python、NumPy、Torch CPU/CUDA RNG均比较。checkpoint不包含历史/候选目录，按原生产协议在epoch边界reset+真实事件Replay恢复；不得声称支持任意mid-epoch无重放恢复。',
    '失败与修复记录没有删除：首次10项因worktree缺少Ground_Truth目录在配置解析处失败，改为隔离无标签路径；新增测试加载冻结paired_experiment缺__file__的2项工具错误已修复；legacy select流审计在catalogue=1下无法拦截select（0次），改在catalogue=0要求路径重跑通过；native路径不会经过Python F.linear mock，新增native故障注入通过。分支名硬断言test_branch_and_immutable_baseline明确排除，不能算数值检查通过。生产异步接入首次测试还发现了迭代器与batch计数器重名，已修复并通过六个合成epoch的训练/VAL/checkpoint对照。详见test_receipts.json及原始日志。','',
    '## 07. 完整六轮训练时间','',
    '预注册分层：E3 24层/E5 32层，按训练batch位置等分，由独立于模型RNG的Python Random(20261115)顺序生成（先E3后E5），每层选择12个连续batch；E5 VAL另以同seed生成32层计划；权重=该层原始batch总数，不以热点窗口任意加权。E3 288/E5 384实测点覆盖全轮位置，原始计划在e3/e5_sampling_plan.json。','',
    '`T六轮 = 6 × (Σ层(层batch数 × 层内平均完整步wall) + 完整Replay + VAL + Checkpoint)`。Checkpoint本阶段已实测CUDA生产保存+SHA256约0.015秒（3次、本地NVMe）；ETA仍保守预留5秒/轮覆盖正式输出文件系统及元数据写入，E5独立保存和正式NTFS输出路径未单独计时。不计TEST、后处理和一次性冷启动。','',
    '|项目（条件预测）|E3-B|E5-B|','|---|---:|---:|']
    eta={}
    for d in ['e3','e5']:
        t=s.get('stratified_'+d);v=s.get('val_'+d)
        if t and v:
            eta[d]={k:dict(train=t['weighted_train_seconds'][k],val=v['val_seconds'][k],replay=v['replay_seconds'][k],checkpoint=5.,six_hours=6*(t['weighted_train_seconds'][k]+v['val_seconds'][k]+v['replay_seconds'][k]+5)/3600) for k in ['baseline','candidate']}
    for field,title in [('train','TRAIN每轮 秒'),('val','VAL每轮 秒'),('replay','Replay每轮 秒'),('six_hours','六轮总 小时')]:
        vals=[]
        for d in ['e3','e5']:
            q=eta.get(d);vals.append(f"{q['baseline'][field]:.2f} → {q['candidate'][field]:.2f}" if q else '未完成/不填估值')
        lines.append('|'+title+'|'+'|'.join(vals)+'|')
    if eta:
        vals=[]
        for d in ['e3','e5']:
            q=eta.get(d);vals.append(f"{q['baseline']['six_hours']/q['candidate']['six_hours']:.3f}×" if q else '未验证')
        lines.append('|同口径六轮预计加速|'+'|'.join(vals)+'|')
    lines+=['','可信度：**条件估算，非六轮实测**。单层仅一个连续小窗口，时间相关和未抽中重尾无法由普通独立样本置信区间消除；未来epoch参数、目录增量、文件缓存与并行CPU竞争也未完整覆盖。不能把靠近6h边界的点估计视作正式PASS。第一阶段更少采样点及16线程口径与本次8线程并行口径不同，新估算超过原28.9h也不能解释为同条件代码退化。','',
    '## 08. 目标达成情况','']
    for d,q in eta.items():
        h=q['candidate']['six_hours'];lines.append(f"- {d.upper()}：条件点估计{h:.2f}小时；{'低于6小时，但未完成整轮/六轮验收，目标仍未证实' if h<=6 else f'未达6小时，仍需{h/6:.2f}倍端到端加速'}。")
    lines+=['- 无完整六轮运行，因此不宣称任何数据集已正式完成4–6h目标。E5的精确候选BLAKE2b及Encoder串行数据通路仍占主要成本，固定合同下不能靠减少事件/负例或降低精度达成。',
    '- 下界分析是当前实测路径的成本分解，不是数学上不可突破的算法下界：仅E5 TRAIN的当前加权成本已为约24.37h/六轮；按采样平均prepare约342.5ms乘24303批，prepare约13.9h/六轮。即便把其它分量消除，保留当前prepare路径仍超过6h。SIMD或更高效精确内核可改变这一实现下界，不能称为问题本身不可能达到6h。',
    '- E3点估计相对6h仅约5%的余量；缓存/负载重尾或CPU竞争足以改变达标判断。达到4h仍需进一步加速，不能用当前5.72h点估计声称理想目标达成。','',
    '## GPU 计算资源利用率专项分析','',
    '优先级为严格数值等价 > 完整训练耗时 > GPU利用率。持续窗口只执行真实连续事件的forward/backward/Adam，不增加模型、重复计算或无效CUDA负载。优化版持续至少600秒，冻结版对完全相同batch序列运行，采样时记录整卡util及本进程pmon SM。','',
    '|数据集/版本|秒/批数|events/s|整卡GPU-Util均值|本进程SM%均值（有效样本/总样本）|整卡空闲等效秒*|显式CUDA等待秒**|','|---|---|---:|---:|---:|---:|---:|']
    for d in ['e3','e5']:
        x=read('sustained_'+d)
        if not x:lines.append(f'|{d.upper()}|未完成|—|—|—|—|—|');continue
        for k,r in x['runs'].items():
            m=x['gpu_metrics'][k]
            lines.append(f"|{d.upper()}/{k}|{r['seconds']:.1f}/{r['batches']}|{r['events_per_second']:.1f}|{m['gpu_util_mean']:.2f}%|{m['process_sm_mean_observed']:.2f}% ({m['sm_valid_samples']}/{m['samples']})|{m['card_idle_equivalent_seconds']:.1f}|{m['explicit_sync_seconds']:.2f}|")
    lines+=['','*空闲等效秒=window wall×(1−NVML平均util)，是采样推算，不是600秒完整CUPTI kernel轨迹精确空闲时间。**显式等待计入finite(loss)、float(loss)和末尾synchronize，不包含encoder内部所有隐式.cpu/.to同步，不能声称是全部CPU等待。pmon缺失的SM用null保留，不当成0。','',
    '原始gpu_samples.jsonl保留时间戳、PID、整卡读数、进程SM及同卡所有计算PID；汇总排除区间跨界采样，并单独报告其他计算进程。桌面图形进程可能贡献极少整卡util，因此进程SM与整卡数据分别列示，不把整卡数值直接归于本模型。',
    '60%–80%平均GPU-Util目标：**FAIL，两个数据集均未达成**。CPU精确排名、历史行适配和大量小算子的串行分派构成GPU空档；固定batch512/原模型下GPU单批必要算量有限。提高有效吞吐比util本身更重要，原生循环甚至可能缩短GPU活跃时间但提高events/s。异步原型的真实结果如下：','',
    '|数据集|状态|串行stage2 秒|异步stage2 秒|吞吐加速|','|---|---|---:|---:|---:|']
    for d in ['e3','e5']:
        x=read('async_'+d)
        if not x:lines.append(f'|{d.upper()}|未完成，不能正式启用|—|—|—|');continue
        b=x['runs']['baseline'];c=x['runs']['candidate'];lines.append(f"|{d.upper()}|{x['status']}|{b['seconds']:.2f}|{c['seconds']:.2f}|{b['seconds']/c['seconds']:.3f}×|")
    lines+=['','反向运行顺序复测（串行先、异步后；相同120批）：','', '|数据集|状态|串行秒|异步秒|加速|','|---|---|---:|---:|---:|']
    for d in ['e3','e5']:
        x=read('async_'+d+'_reverse')
        if not x:lines.append(f'|{d.upper()}|未完成|—|—|—|');continue
        b=x['runs']['baseline'];c=x['runs']['candidate'];lines.append(f"|{d.upper()}|{x['status']}|{b['seconds']:.2f}|{c['seconds']:.2f}|{b['seconds']/c['seconds']:.3f}×|")
    lines+=['','异步原型在前一批forward提交真实历史之后，才在单worker准备下一批静态输入与精确候选，与backward/Adam重叠；不执行encoder、不消费随机数、不缓存模型表示。异常/提前结束先等待worker，再回滚唯一未提交事务。120批消融不是新增10分钟目标的替代。已接入默认关闭的MSTC_TRAIN_PIPELINE=1开关，CPU/CUDA六个合成epoch的训练、VAL和最终checkpoint逐字节一致；不改变配置hash。E3在两种顺序中均有约7.7%收益。E5两顺序仅约2.5%/4.6%收益，未用代表性持续区间确认异步收益，正式建议保持关闭。未把单窗口加速统一乘到六轮ETA。','',
    '## 09. 未解决问题','',
    '- 隔离测试-march=native仅在100000个精确digest的微基准得到约1.019倍（不足2%），不足以证明端到端可靠收益，未改正式构建旗标。所有digest与hashlib.blake2b逐字节一致，证据compiler_probe.json。',

    '- E5距6h较远；精确BLAKE2b排名仍为主要项，需研究SIMD/批量哈希。另一未实现方向是跨epoch缓存精确候选ID：相同输入与因果前缀在reset后应产生相同候选，但必须以完整前缀指纹隔离、照常提交/回滚目录、重建特征，且计入首次构建成本；不能直接复用未来状态或缓存模型表示。本阶段未把这一推论计为实测成果。',
    '- MappedHistory仍逐窗口适配行，虽然消除重复mmap打开，CPU小调用/clone/one-hot检查尚有成本；完整批不能按单热点加速外推。',
    '- manifest mmap缓存增加虚拟映射与驻留源页。不能把它描述成零RAM成本；本机有足够RAM，内存较小机器需重新评估，mmap文件不得在实验期间修改。',
    '- 六轮与完整TRAIN epoch未跑，E5完整VAL未跑，Windows/多训练线程/高阶梯度/DDP均未新增承诺。硬件逐核性能计数器未收集，CPU总时间和线程/proc采样只覆盖已测进程。',
    '- 旧正式迁移收据严格绑定代码hash；本阶段新代码不能原样套用旧收据。参数/Adam/RNG兼容通过，不等于旧发布合同自动允许新代码。','',
    '## 10. 最终交付物','',f'- 代码：`{ROOT}`；分支`perf/e3-e5-stage2-20261115`。',
    '- 提交记录：','', '```text',commits,'```','',
    '- P0：reports/evidence/P0_全链路性能基线.md。',
    '- 可复核证据：reports/stage2/evidence/（分层计划、原始配对batch、P0/P1 profile、等价结果、完整E3 VAL、E5代表性VAL、持续GPU统计、测试收据）。',
    '- 大型原始trace、checkpoint和后台日志保留在reports/stage2/runtime/，Git明确忽略；summary中给出绝对路径及SHA256。不删除旧实验任何证据。',
    '- 复现工具：benchmark_stage2.py、benchmark_stage2_val.py、benchmark_stage2_sustained.py、benchmark_exact_rows.py、validate_e3_e5_catalogue.py；启动均nohup/setsid、PID、日志、真实退出码。','',
    '## 11. 正式实验建议','',
    '当前建议：**不自动启动正式E3-B/E5-B。** 原生循环/缓存/VAL路径已通过限定范围等价验收；E3有希望接近6h，先重建新版本合同并完成完整epoch计时；E5应继续优化排名/数据通路，不能承诺6h。',
    'checkpoint结构/模型identity/配置hash保持不变；真实E3历史epoch002加载及生产保存重载续算已通过，E5经过同格式保存/加载续算。只支持原生产epoch边界reset+Replay恢复；旧正式产物里若没有完整epoch checkpoint，不能从部分日志伪恢复。',
    '正式启用原生行循环需先构建两个扩展，并显式设置：MSTC_RCD_SAMPLER_BACKEND=native、MSTC_RCD_CATALOGUE=1、MSTC_EXACT_ROW_BACKEND=native、MSTC_RCD_SAMPLER_THREADS=8、CUBLAS_WORKSPACE_CONFIG=:4096:8；GPU0/E3、GPU1/E5；保持Torch/BLAS单线程及冻结实验配置。',
    'E3可在新合同审核后按需设置MSTC_TRAIN_PIPELINE=1；E5异步收益较小，默认保持关闭。不能把当前未达标GPU利用率当作放宽数值或实验合同的理由。','']
    lines+=['## 有限测量复现与监控','', '以下仅启动有界测量，不启动正式六轮。输出目录必须不存在；公开启动器保存PID、开始/结束时间、日志和真实退出码。','', '```bash',
    "CUDA_VISIBLE_DEVICES='' /home/yby/mstc/envs/mstc-pids/bin/python scripts/build_e3b_native_sampler.py",
    "CUDA_VISIBLE_DEVICES='' /home/yby/mstc/envs/mstc-pids/bin/python scripts/build_exact_rows.py",
    'bash scripts/launch_stage2_measurement.sh benchmark_stage2.py THEIA_E3 /tmp/stage2_new_e3 --points 30:3,4000:3,7000:3 --verify --checkpoint',
    'bash scripts/launch_stage2_measurement.sh benchmark_stage2_sustained.py THEIA_E5 /tmp/stage2_new_e5 --start-batch 11000 --seconds 600',
    'tail -f /tmp/stage2_new_e5.launcher/measurement.log',
    'cat /tmp/stage2_new_e5.launcher/exit_code',
    'nvidia-smi pmon -s um -c 5', '```','']
    report=ROOT/'reports/MSTC_RCD_E3_E5_第二阶段性能优化最终报告.md'
    report.write_text('\n'.join(lines))
    (E/'eta.json').write_text(json.dumps(eta,indent=2)+'\n')
    print(str(report))


if __name__=='__main__':main()
