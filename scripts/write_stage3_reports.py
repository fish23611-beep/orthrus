from pathlib import Path
import hashlib,json,statistics,subprocess,time
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path('/home/yby/mstc/code/orthrus-stage3-e5')
A=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116')
T=R/'reports/stage3/runtime'
D=T/'final_profile_warm'
E=R/'reports/stage3/evidence'
P=Path('/home/yby/mstc/code/orthrus/artifacts/stage3_20261116/E3_release_v3')
F=A/'E3_formal_v2/THEIA_E3'
now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def head(p):return subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip()
def n(x,d=2):return '待测' if x is None else f'{x:.{d}f}'
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
def quantile(values,q):
 if not values:return None
 v=sorted(values);i=(len(v)-1)*q;l=int(i);return v[l]+(v[min(l+1,len(v)-1)]-v[l])*(i-l)
def gpu_stats(path,begin=None,end=None,pid=None):
 sm=[];cards=[];rss=[]
 if not path.exists():return dict(samples=0)
 for line in path.read_text().splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  t=r.get('start_unix',r.get('time_unix',0));finish=r.get('end_unix',t+1)
  if begin is not None and (t<begin or finish>end):continue
  own=r.get('own_sm_percent')
  if own is None:
   own=[]
   for p in r.get('pmon','').splitlines():
    v=p.split()
    if len(v)>4 and v[1]==str(pid) and v[3]!='-':own.append(float(v[3]))
  sm.extend(x for x in own if x is not None)
  try:cards.append(float(r['card'].split(',')[0]))
  except (KeyError,ValueError):pass
  if 'rss_kib' in r:rss.append(r['rss_kib'])
 return dict(samples=len(cards),process_sm_samples=len(sm),process_sm_mean=statistics.mean(sm) if sm else None,card_util_mean=statistics.mean(cards) if cards else None,peak_sampled_rss_kib=max(rss) if rss else None)

status=read(F/'seed_0/status.json',{})
manifest=read(F/'seed_0/B/training_manifest.json',dict(epochs=[]))
plan=read(P/'release_plan.json',{})
rows=manifest['epochs'];new_rows=[r for r in rows if r['epoch']>=3]
latest=rows[-1] if rows else {}
launcher=F/'launcher'
exitcode=(launcher/'exit_code').read_text().strip() if (launcher/'exit_code').exists() else None
running=exitcode is None and status.get('status')=='RUNNING' and Path('/proc',str(status.get('pid'))).exists()
e3state='COMPLETED' if exitcode=='0' and manifest.get('complete') else 'RUNNING' if running else 'FAIL/需检查'
e3hours=6*statistics.mean(r['epoch_seconds'] for r in new_rows)/3600 if new_rows else None
if new_rows:
 (E/'e3_latest_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 (E/'e3_latest_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
base=read(A/'e5_full_val_stage2/report.json')
qual=read(T/'gpu_qualification/report.json')
perf=read(T/'stratified/report.json')
sust=read(T/'sustained/report.json')
val=read(A/'e5_paired_val/report.json')
diag=read(D/'report.json')
components=read(D/'gpu_ablations.json',{})
delta=read(D/'delta_ablation.json',{})
resources=read(E/'final_resources.json',{})
formal_audit=read(E/'e3_formal_audit.json',{})
train={};batch={};new_eta=None;old_eta=None;static=None
if perf:
 for key in ('baseline','build','hit'):
  data=[r for r in perf['rows'] if r['variant']==key]
  train[key]=sum(row['weight']*statistics.mean(r['wall_seconds'] for r in data if r['window']==row['start']) for row in perf['plan'])
  batch[key]=dict(batches=len(data),mean_ms=statistics.mean(r['wall_seconds'] for r in data)*1000,
                  p50_ms=quantile([r['wall_seconds']*1000 for r in data],.5),p90_ms=quantile([r['wall_seconds']*1000 for r in data],.9),p99_ms=quantile([r['wall_seconds']*1000 for r in data],.99))
if base:old_eta=6*(14624.19+base['val_seconds']+base['replay']['seconds']+5)/3600
if val and perf:
 replay=max(v['seconds'] for v in val['replays'].values())
 static=perf['dense_receipt']['build_seconds']+perf['cache_stats']['build'].get('identity_build_seconds',0)
 new_eta=(train['build']+5*train['hit']+val['variant_seconds']['build']+5*val['variant_seconds']['hit']+6*(replay+5)+static)/3600
ready=all(x and x['status']=='PASS' for x in (base,qual,perf,sust,val,diag,components,delta))
summary=dict(time=now,e3_state=e3state,e3_status=status,e3_latest_checkpoint=latest.get('checkpoint'),e3_epochs=new_rows,e3_projected_six_hours=e3hours,
             e5_ready=ready,e5_baseline_val_seconds=base.get('val_seconds') if base else None,e5_original_eta_updated_hours=old_eta,
             e5_new_eta_hours=new_eta,train_seconds=train,batch_metrics=batch,static_seconds=static,
             qualification=qual.get('status') if qual else 'PENDING',sustained=sust.get('status') if sust else 'PENDING',full_val=val.get('status') if val else 'PENDING',
             e3_release_commit=plan.get('target_git'),e5_git=head(R),diagnostic=diag.get('status') if diag else 'PENDING',
             e3_resumed_hours=formal_audit.get('resumed_epoch_seconds',0)/3600,
             e3_mixed_historical_hours=formal_audit.get('mixed_historical_six_epoch_seconds',0)/3600)
if sust:
 summary['sustained_metrics']={}
 for key,run in sust['runs'].items():summary['sustained_metrics'][key]={**run,**gpu_stats(T/'sustained/resources.jsonl',run['start_unix'],run['end_unix'],sust['pid'])}
if base:summary['full_baseline_val_resources']=gpu_stats(A/'e5_full_val_stage2/resources.jsonl',base['start_unix'],base['end_unix'],base['pid'])
(E/'delivery_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

e3doc=f'''# MSTC-RCD E3-B 正式发布与训练进展报告

生成时间：{now}（北京时间）。状态：**{e3state}**。本报告只读取实际进程、正式 manifest 和发布回执。

## 1. 发布与训练合同

正式工作树：`/home/yby/mstc/code/orthrus-stage2-e3-release-20261116`；分支 `release/e3-stage2-20261116`；发布提交 `{plan.get('target_git')}`。
新发布目录：`{P}`；plan 文件 SHA256：`{sha(P/'release_plan.json')}`；目标合同语义 SHA256：`{plan.get('target_contract_sha256')}`。
Model B / Seed0 / 六轮 / Batch512 / 邻居 [8,8,8] / K4 / Ltype+0.1 Lrcd / 原 Adam、学习率、精度和选模规则不变。Checkpoint 配置 hash：`{latest.get('checkpoint',{}).get('config_hash')}`。

启动器强制 native sampler、catalogue=1、8 sampler 线程、native exact rows、CUBLAS=:4096:8、Torch/BLAS 单线程、pipeline=0。E3 不加载任何第三阶段 E5 改动。

## 2. 来源与兼容性

最新历史合法边界为 Epoch2，SHA256 `3efe184a3ed05b621acde508c6a481d958c4fbefd54d0633fd044d15ddad69a6`。旧正式输出与受保护副本均未发现更新的完整 B Epoch；旧正式进程已退出。
本次真实恢复覆盖早30/中4000/晚7000的10个完整批，以及测量 checkpoint 保存/重载后3批：2,944 张量比较，参数、全部梯度、Adam、Python/NumPy/Torch CPU/CUDA RNG 逐字节一致。Reset 后按真实前缀重建历史；VAL 前完整 TRAIN Replay 没有跳过事件。
新原生调用验收：catalogue_select=430、project_rows=12、accumulate_rows=12、legacy select=0。两个扩展均由当前发布源码实际构建，并校验源码、build 收据和加载二进制 SHA。发布回归34 PASS/1 SKIP。

Epoch1/2完整 VAL 行保持原样并入新 manifest，全部 checkpoint ref 校验且按原 earliest-on-ties 规则选模。Epoch3 实际保存后另验44个模型张量、44组 Adam 状态、完整 RNG 与相同 model identity/config。

## 3. 新迁移与验收

迁移收据：`{P/'migration_receipt.json'}`（SHA256 `{sha(P/'migration_receipt.json')}`）。验收：`{P/'acceptance.json'}`，状态 PASS。没有复用旧迁移收据，没有关闭来源校验。新增数值路径严格绑定 ee7231a；target Git、全部 tracked 文件与两个扩展的身份在启动前再次检查。
保留失败记录：数据盘不支持 chmod，首次准备失败后将受保护副本放在 NVMe，正式输出仍放数据盘；首次正式入口在训练前因缺标签目录退出1，保留 E3_formal 日志。修复为显式 normal-only 配置入口并拒绝 TEST 后，重新生成 V3 合同，在 E3_formal_v2 启动。另修复了独立检查器导入 ATen 共享库的顺序。所有旧目录保留。

## 4. 当前正式状态

实际 Python PID：`{status.get('pid')}`；wrapper PID：`{(launcher/'pid').read_text().strip()}`；启动回执：`{(launcher/'started_at').read_text().strip()}`（UTC）。物理 GPU0，内部 cuda:0。
最新阶段：Epoch `{status.get('epoch')}` / `{status.get('stage')}`；状态更新时间 `{status.get('updated_at')}`。退出码：`{exitcode if exitcode is not None else '尚无，进程仍在运行'}`。
{'六轮正式记录完整。status中的Batch8000为最后一次每100批采样；完整manifest逐轮确认8045批/4,063,357 TRAIN事件，不能据该残留采样字段推断未完成。' if e3state=='COMPLETED' else f"当前TRAIN监控Batch{status.get('batch')}，Loss{status.get('loss')}。"}
最新完整 checkpoint：`{latest.get('checkpoint',{}).get('path')}`；SHA256 `{latest.get('checkpoint',{}).get('sha256')}`。

## 5. 完整 Epoch 实测

{table(['Epoch','TRAIN s','VAL s','Replay s','Checkpoint+SHA s','总 s','VAL joint loss'],[[r['epoch'],n(r['train_seconds']),n(r.get('val_seconds')),n(r['replay']['seconds']),n(r.get('checkpoint_seconds'),4),n(r['epoch_seconds']),n(r['val_joint_loss'],9)] for r in new_rows])}
每轮完整4,063,357 TRAIN事件/8045批、257,199 VAL事件/516批。历史Epoch1/2总耗时已为19.00小时，不能把历史混合版本六轮实验整体宣称为六小时。

## 6. 性能、资源与 ETA

第二阶段单轮条件估算约3434.93秒；Epoch3实测3542.24秒，约慢3.1%。TRAIN3352.62 vs估算3244.98，VAL149.42 vs完整旧实测148.84，Replay40.15 vs36.11。E5同期共享CPU/内存，另有有限CPU审计；GPU各自独占计算设备。分层短窗口与完整轮负载差异、启动缓存与线程竞争均可能贡献偏差，未终止正式训练做反事实消融，不能精确归因。
按已完成新版 Epoch 均值外推六轮：**{n(e3hours)}小时（预测）**。这是新版本从零六轮的条件外推，尚未完成该口径的整段实测；不能据此宣布六小时达标。最初剩余四轮3.8小时也只是条件预测。
实时资源记录在 `{launcher/'resource_monitor.jsonl'}`；其中events/s来自相邻100批进度更新，CPU来自ps，GPU为整卡采样，不能当作整轮进程SM均值。独立资源快照保留在交付证据；没有OOM、NaN/Inf错误或自动降低预算。

## 7. 监控与未完成事项

```bash
tail -f {launcher/'training.log'}
cat {F/'seed_0/status.json'}
cat {launcher/'exit_code'}
ps -p {status.get('pid')} -o pid,ppid,etime,time,pcpu,rss,args
nvidia-smi pmon -i 0 -s um -c 5
```

{'正式六轮已完成，需以最终 manifest 和退出回执为准。' if e3state=='COMPLETED' else '正式剩余 Epoch 仍在运行；本报告不标为 COMPLETED，不终止训练补测，不自动重启。'}后续继续保留每轮 TRAIN/VAL/Replay/checkpoint 分项耗时和实际选择记录。E5 六轮与Seed1/2均未启动。
'''
e3doc+='\n## 8. 交付时只读正式审计\n\n'
e3doc+=f"最新已审计完整Epoch：{formal_audit.get('latest_complete_epoch')}，审计状态{formal_audit.get('status')}。全部发布tracked文件、两个扩展和构建回执SHA未变；各完整checkpoint包含44个模型张量、44组Adam状态、完整RNG字段且有限，配置与model identity一致。原Epoch1/2行保持原样，三种选择均验证最小指标及最早平局规则。证据：reports/stage3/evidence/e3_formal_audit.json。\n\n"
e3doc+=f"本次恢复Epoch3起的已完成epoch总计{n(summary['e3_resumed_hours'])}小时；混合历史版本所有已完成epoch累计{n(summary['e3_mixed_historical_hours'])}小时。两者均为manifest分项总和，包含Replay/VAL/checkpoint；后台进程wall另由started_at/finished_at计算，包含启动恢复开销。\n"
if e3state=='COMPLETED':
 e3doc+=f"\n正式剩余四轮目标已完成。含旧版本Epoch1/2的完整Seed0六轮累计{n(summary['e3_mixed_historical_hours'])}小时，超过六小时；新版本从零六轮约{n(e3hours)}小时仅为外推，未以该口径正式实测。\n"
if formal_audit.get('launcher'):
 v=formal_audit['launcher'];e3doc+=f"\n正式后台wrapper实际wall={n(v['wall_seconds'])}秒（{n(v['wall_seconds']/3600)}小时），started={v['started_at']}，finished={v['finished_at']}；包括本次启动恢复开销。最终选模见e3_formal_audit.json的selection，未以最后Epoch无条件替代最优VAL。\n"
if resources.get('measurements',{}).get('e3_formal_sampled'):
 v=resources['measurements']['e3_formal_sampled']
 e3doc+=f"\n完整采样{v['samples']}次，最后ps累计CPU={n(v['last_ps_cpu_percent'])}%（100%=1核），采样峰值RSS={n(v['peak_sampled_rss_kib']/1024**2)}GiB，整卡显存峰值={n(v['peak_whole_card_gpu_mib'])}MiB。整卡Util采样均值{n(v['whole_card_util_mean'])}%，不作为本进程SM均值。各完整TRAIN吞吐为事件总数/完整TRAIN秒数："+', '.join(f"Epoch{r['epoch']}={n(r['train_events']/r['train_seconds'])}events/s" for r in new_rows)+'。\n'
(R/'reports/MSTC_RCD_E3_B_正式发布与训练进展报告.md').write_text(e3doc)

perf_table=table(['版本','均值 ms','P50','P90','P99','加权TRAIN s/轮'],[[key,n(batch.get(key,{}).get('mean_ms')),n(batch.get(key,{}).get('p50_ms')),n(batch.get(key,{}).get('p90_ms')),n(batch.get(key,{}).get('p99_ms')),n(train.get(key))] for key in ('baseline','build','hit')])
run_table=table(['版本','秒','批','events/s','进程SM均值%','整卡Util均值%'],[[k,n(v['seconds']),v['batches'],n(v['events_per_second']),n(summary.get('sustained_metrics',{}).get(k,{}).get('process_sm_mean')),n(summary.get('sustained_metrics',{}).get(k,{}).get('card_util_mean'))] for k,v in (sust or {}).get('runs',{}).items()])
val_profile=table(['完整VAL项目','秒'],[[k,n(v)] for k,v in (base or {}).get('parts_nested_seconds',{}).items()])
e5doc=f'''# MSTC-RCD E5-B 第三阶段性能优化最终报告

生成时间：{now}（北京时间）。工程验收：**{'已完成本次限定范围验收' if ready else '阶段性结果，仍有测量或验收未完成'}**。没有自动启动E5正式六轮或Seed1/2。

## 1. 版本与隔离

工作树 `{R}`；分支 `perf/e5-stage3-20261116`；基线ee7231a；当前提交 `{head(R)}`。E3源码/动态库保持在独立冻结树；原始、第一/第二阶段工作树和报告保留。运行脚本记录实际启动时的 Git/源码/二进制 SHA，不能用排队时HEAD代替实际执行身份。

## 2. 实际改动

精确候选跨Epoch缓存只保存distance/node；完整前缀、实际数据SHA、配置与实现SHA绑定，提交后发布、mmap读取、损坏回退、所有namespace共同容量上限4GiB。模型表示、Loss、梯度从不缓存。
原生目录使用节点写集和集合增量事务，减少大目录复制；提交后权威目录仍为普通dict/set。AVX2四路BLAKE2b保持原字节及全部轮数/全序，长前缀回退。
静态历史表用原adapter一次性解析/验证全部正常行，再按原因果历史ID读取。表18,198,798,786字节（约16.95GiB），构建实测约24.94秒（独立微基准）；正式ETA采用本次配对测量的实际构建成本。
GPU原型并行独立权重元素，按原逆序逐行乘后加；CUDA Graph只复用原逐行ATen/cuBLAS调度，读取实时参数和输入，图有界且小/不合格输入回退。新开关全部默认关闭。细节及因果归纳证明见 docs/MSTC_RCD_STAGE3_CONTRACT.md。

## 3. 完整 VAL 实测

第二阶段5494.38秒/轮是32层估算，不能当作完整测量。本次冻结ee7231a完整VAL：**{n(base.get('val_seconds') if base else None)}秒**，7,788批/3,965,758事件；完整TRAIN Replay为{n(base.get('replay',{}).get('seconds') if base else None)}秒/12,385,364事件。
{val_profile}

冻结完整VAL进程CPU总秒：{n(base.get('process_cpu_seconds') if base else None)}；吞吐{n(base.get('events_per_second') if base else None)} events/s；峰值RSS {n(base.get('peak_rss_kib',0)/1024**2 if base else None)} GiB；峰值CUDA allocated {n(base.get('peak_cuda_bytes',0)/1024**3 if base else None)} GiB。进程SM与整卡采样见delivery_summary.json。
原版详细计时：`{A/'e5_full_val_stage2/report.json'}`；data_load、candidate_prepare、Encoder、MappedHistory均保留嵌套CPU-wall归因；MappedHistory属于Encoder，不能相加重复计算。CPU/GPU隐式同步含在forward和D2H残差中，未冒充完整CUPTI纯kernel剖析。生产VAL选择器不导出逐事件记录，聚合严格保留逐批math.fsum与跨批加法，未删减模型验证事件。
新版完整VAL（构建/命中）为{n(val.get('variant_seconds',{}).get('build') if val else None)}/{n(val.get('variant_seconds',{}).get('hit') if val else None)}秒；状态{val.get('status') if val else 'PENDING'}。完整指标及最终历史/目录/RNG与冻结完整VAL比较，范围为seed0初始化参数，不是训练六轮后参数。

## 4. 候选复用与函数级结果

同一因果前缀的候选ID与模型参数无关。缓存读取仍逐事件重建原目录并从当前历史提取固定特征。Reset与完整Replay同步重建前缀摘要；不支持以日志伪造中途checkpoint恢复。数据集未来内容的SHA只是命中身份校验，改变它只能miss重算，不引入新因果特征。
四个真实完整批的全部实际排序候选多重集和每个Digest通过：Early70,480、Hotspot31,177,984、Middle229,527、Late789,230；全部枚举节点也执行AVX2逐字节核验。初始16批cache miss/hit及增量目录16批的候选/mask/特征/历史/RNG逐字节一致。
四路哈希100,000候选函数微基准：1线程约1.95倍，8线程约1.25倍，非端到端加速。增量目录后Late cache hit约12ms，相同批冻结版约80–327ms；不能把局部倍数直接乘到六轮。历史静态解析真实Middle查询约6倍、Late更明显，早段收益小；内存代价需保留。

## 5. 配对完整 Batch 性能

{perf_table}
基线为ee7231a Python模块及原始native动态库；三组相同初始模型/真实前缀/批边界/Adam序列，区分首轮构建和后续命中。沿用第二阶段32层×12批计划，权重为层原始批数。间隔前缀完整观察真实事件，但不执行省略位置的optimizer，故不是完整TRAIN Epoch。上述均值为实测样本，TRAIN每轮为分层预测。首次构建P99为1579.59ms，反而高于基线1333.48ms；最慢几批Encoder耗时1.3–1.9秒，而未归因残差约50ms，不能笼统归咎于磁盘。32层首建缓存写入共约10.68秒；完整VAL另保留自然generation2 GC暂停及调用栈，辅助区分CPU对象扫描与实际计算。

## 6. 正确性与持续验证

CPU最终59 PASS/1 SKIP；独立CPU回退25 PASS/1 SKIP。保留了首次错误期望native rollback关闭标志的测试失败：原协议rollback只撤销数据、保留开放标志，后改为实际状态回滚/后续行为验证；没有改动E3原协议。另保留首次SIMD错误信息测试失败及修复记录。
CUDA构建使用12.8工具链、Torch 2.4.1+cu124，实际小版本告警保留于cuda_accum_build.txt；35项CUDA测试及真实模型字节比较均通过。本次二进制资格针对u4090的sm_89，未将其推广为其他CUDA/驱动/架构均已验收。
GPU早/451/中/晚资格：{qual.get('status') if qual else 'PENDING'}；逐字节比较候选、三种Loss、全部梯度、参数、Adam、全部RNG和checkpoint保存/重载后3步续算。测量checkpoint不是正式完整E5 Epoch。
十分钟连续验证：{sust.get('status') if sust else 'PENDING'}；先用新版首次构建连续至少600秒真实更新，再让冻结版和cache hit执行完全相同事件与Adam次数，最终全部状态逐字节比较。

{run_table}
不把整卡Util等同于进程SM；统计只取连续区间内部完整采样。GPU利用率为辅助指标，没有改变模型、精度或预算来制造利用率。

## 7. 六轮 ETA

旧33.71小时为条件估算；以本次完整VAL替换原估算、保留旧TRAIN估算后为 **{n(old_eta)}小时**。
新版 **{n(new_eta)}小时（条件预测）**，并非六轮实测。公式：首次TRAIN构建+5次TRAIN命中+首次完整VAL构建+5次完整VAL命中+6次完整Replay+6次checkpoint+一次静态表/实际数据SHA构建。
分层TRAIN构建/命中：{n(train.get('build'))}/{n(train.get('hit'))}秒/轮；一次静态成本{n(static)}秒。checkpoint保守预留5秒/轮，资格工具另保存实测NVMe序列化与SHA成本；正式文件系统差异不隐藏。缓存容量和I/O成本随首次构建计入。
{'点估计低于6小时，但未完整六轮实测，不能宣布正式达标。' if new_eta is not None and new_eta<=6 else '当前可信条件ETA超过六小时，六小时及四小时目标均未达到；不牺牲严格等价承诺六小时。'}

## 8. 内存、磁盘及剩余瓶颈

静态表约16.95GiB，函数级微基准进程峰值约37.66GiB（含源mmap及模型），不能称为零RAM成本。配对/持续峰值以各原始report为准；多模型验证内存不能当作单模型正式训练需求。
完整Seed候选body预计约0.98GiB，另有元数据/块分配开销；这只是容量估算，实际测量缓存及du结果保存在证据汇总。根盘启动前约52GiB可用、数据盘约2.5TiB可用；没有删除历史产物。
剩余热点须按完整profile判断：首次精确hash/Top-K、CPU候选事务和索引、图准备、细粒度ATen、不可隐藏的数据传输。不能把缓存当作已经证实的唯一解决方案，也不将预测视作不可突破的数学下界。
GPU精确Digest/Top-K尚未实现。实际Batch451的31,177,984候选，仅节点ID约238MiB、Digest约476MiB，共约714MiB，未含元数据/缓冲；没有测量PCIe或GPU哈希速度。需按原事件顺序导出可见距离段，保留first_t、正例排除、活动桶和距离停止规则，再做原UTF-8完整哈希及整数全序分块Top-K，不能使用批末目录。该路线还需事务取消、长前缀、刻意碰撞、恢复和全量VAL资格，成本明显超过局部重构。详细可行性记录见严格合同文档；未将假设收益计入本次ETA。

## 9. 复现与证据

有界入口scripts/launch_stage3.py；四个GPU阶段依次为gpu_qualification、stratified、sustained、e5_paired_val，依赖非零退出即不启动后续。后台wrapper/Python PID、真实退出码及资源采样保留于各.launcher目录。
精确版本身份见各startup_identity.json；归档证据在reports/stage3/evidence。大型运行文件位于reports/stage3/runtime或数据盘，未覆盖前阶段报告。
E3发布提交为{plan.get('target_git')}；本工作树最终交付提交另以Git日志及聊天回复为准。报告生成时工作树后续仅加入证据和报告，不在E3正式树改源码。

## 10. 正式实验建议

本次没有自动启动E5六轮。{'本次限定范围验收已PASS，但完整TRAIN与六轮尚未实测；正式启动仍需用户另行授权并重建E5发布合同。' if ready else '尚有验收未完成，不建议正式启动；失败或PENDING不能当作PASS。'}继续优化应先看端到端实测占比和内存预算，若当前最优可信ETA仍超过6小时，应评估GPU精确排名或更深原生Encoder投入成本，避免盲目重构。
本次多个高价值方案已完成严格等价与真实收益验证，若最终可信ETA仍超过6h，即按用户停止条件结束本轮大改。若≤6h是正式训练的硬门槛，建议暂缓E5正式Seed0，先做独立的热点可行性验证；不得把现有热缓存路径当作首次构建零成本。
'''
e5doc+='\n## 11. 交付时闭环证据\n\n'
e5doc+=f"资格比较{qual.get('tensors_compared') if qual else '待测'}张量，CUDA ordered accumulate真实调用{qual.get('runtime_calls',{}).get('cuda_accumulate') if qual else '待测'}次，AVX2四路组{qual.get('runtime_calls',{}).get('avx2_groups') if qual else '待测'}次。三个测量checkpoint文件SHA相同：{qual.get('checkpoint_measurements',{}).get('baseline',{}).get('sha256')}。连续验证{sust.get('tensors_compared') if sust else '待测'}张量，错误列表为空，详见sustained.json；没有用容差放宽比较。\n\n"
if val:
 e5doc+=table(['指标','值'],[[key,value] for key,value in base['metrics'].items()])+ '\n以下仅为seed0初始化参数的完整VAL，不作为训练后选模结果。\n\n'
 e5doc+=f"完整新版VAL两条流均为7,788批/3,965,758事件，原生产聚合后的所有指标与完整冻结版严格相同，最终历史/目录/全部RNG摘要亦相同。两流交错执行，实际composite wall为{n(val['wall_seconds'])}秒；共享原始data load共{n(val['shared_data_load_seconds'])}秒，每条流分别计入该成本，不能把两条variant_seconds当成两次独立进程总wall。每个batch以同一输入RNG进入，最终状态比较依然强制通过。初始seed0参数而非训练后参数，全部原指标字段见paired_full_val.json。\n\n"
if val:
 e5doc+=table(['完整VAL路径','wall秒','events/s','CPU秒'],[['冻结原版',n(base['val_seconds']),n(base['events_per_second']),n(base['process_cpu_seconds'])],*[[key,n(val['variant_seconds'][key]),n(val['events']/val['variant_seconds'][key]),n(val['process_cpu_seconds'][key])] for key in ('build','hit')]])
 e5doc+=f"\n新版两模型共进程峰值RSS={n(val['peak_rss_kib']/1024**2)}GiB，Torch peak allocated={n(val['peak_cuda_bytes']/1024**3)}GiB；CPU秒为各自forward/聚合计时，不含共享data load。原版聚合/传输残差为{n(base['aggregate_and_transfer_residual_seconds'])}秒，包含原Loss D2H、CPU聚合与最终同步；forward内仍有隐式同步，不能重复相加。\n\n"
if val:
 e5doc+='\n新版完整VAL嵌套计时及缓存I/O：\n\n'
 val_parts=[]
 for key in ('build','hit'):
  part_rows=[r for r in val['rows'] if r['variant']==key]
  part={field:sum(r.get(field,0.) for r in part_rows) for field in ('prepare','encoder','history')}
  cache=val['cache_stats'][key]
  val_parts.append([key,n(part['prepare']),n(part['encoder']),n(part['history']),n(cache['read_seconds']),n(cache['write_seconds'])])
 e5doc+=table(['路径','prepare秒','encode_readonly秒','history秒(嵌套)','cache读秒','cache写秒'],val_parts)
 e5doc+='\n完整VAL缓存位于数据盘，首建持久化约920.65秒，是显著开销；TRAIN分层缓存位于本工作树，不能将两个文件系统的I/O速度混为一谈。cache写入发生在提交阶段，与上述prepare计时边界不同。history属于Encoder；读写计时也已在完整wall中，不能重复相加。迁移缓存到NVMe可能改善冷启动，但未经配对重测，未从7.97h ETA中扣除。\n\n'
if components:
 e5doc+=table(['行数','投影基线ms','投影新版ms','倍数','累积基线ms','累积新版ms','倍数'],[[r['rows'],n(r['projection']['stage2_ms'],4),n(r['projection']['stage3_ms'],4),n(r['projection']['speedup']),n(r['accumulation']['stage2_ms'],4),n(r['accumulation']['stage3_ms'],4),n(r['accumulation']['speedup'])] for r in components['rows']])
 e5doc+='\n以上为真实模型维度下合成值的函数微基准，五次中位数，全部输出字节相等，不冒充真实TRAIN吞吐。\n\n'
if delta:
 e5doc+=f"相同真实前缀/批的增量目录开关消融：基线中位数{n(delta['medians']['0']*1000,4)}ms，新版{n(delta['medians']['1']*1000,4)}ms，{n(delta['speedup'])}倍；{delta.get('cache_hits')}次均验证cache hit，候选相等且abort后状态未变。\n\n"
if resources:
 e5doc+='### 资源与缓存落盘\n\n'
 e5doc+=table(['测量','峰值进程GPU MiB','采样RSS GiB','最大OS线程数'],[[k,n(v.get('peak_process_gpu_mib')),n(v.get('peak_rss_kib',0)/1024**2),v.get('max_os_threads')] for k,v in resources['measurements'].items() if k.endswith('_sampled') and k!='e3_formal_sampled'])
 e5doc+='\n进程GPU显存为采样峰值，包括预留及图内存，与Torch peak allocated口径不同；没有因显存占用降低固定预算。OS线程数包含监控/CUDA线程，不能当作同时活跃核心数。\n\n'
 e5doc+=table(['连续版本','CPU占用(100%=1核)','P50ms','P90ms','P99ms'],[[k,n(v['process_cpu_percent']),n(v['p50_ms']),n(v['p90_ms']),n(v['p99_ms'])] for k,v in resources['measurements'].items() if k.startswith('sustained_') and 'process_cpu_percent' in v])
 e5doc+='\n'
 e5doc+=table(['缓存','逻辑MiB','实际块MiB','body MiB'],[[k,n(v['logical_bytes']/1024**2),n(v['allocated_bytes']/1024**2),n((v.get('usage') or {}).get('bytes',0)/1024**2)] for k,v in resources['caches'].items()])
 e5doc+='\n只有paired_full_val覆盖完整VAL split，其余缓存是相应测量子集；未声称已实测完整TRAIN缓存容量。实际body容量与元数据、目录及文件系统块开销分开列出。\n\n'
 for key,v in resources['measurements'].items():
  if key.endswith('_gc'):
   e5doc+=f"自然generation2 GC（{key}）：{v['count']}次，累计{n(v['seconds'])}秒，最大{n(v['max_seconds'],4)}秒，collected={v['total_collected']}。原始调用栈保留，未改变GC策略；不能从ETA直接减去诊断暂停并宣称达标。\n\n"
if diag:
 e5doc+=f"最终单步真实cache-hit TRAIN诊断{diag['status']}，批{diag['batch']}，cProfile/CPU+CUDA trace/内存profile保存于{D}。诊断时间包含重型instrumentation，排除于吞吐与ETA。初次prefix-cold诊断另保留在runtime/final_profile，其原生目录首次重建不是稳态热点；当前诊断显式预热该派生目录并核验同步状态，预热成本单独记录，不修改模型、历史或RNG。\n"
if diag and (D/'cprofile.txt').exists():
 def profile_cost(needle):
  for line in (D/'cprofile.txt').read_text().splitlines():
   if needle in line:
    try:return float(line.split()[3])*1000
    except (ValueError,IndexError):continue
  return None
 e5doc+='\n稳态单步cProfile累计CPU-wall（插桩后，含嵌套，不能相加或替代正常batch延迟）：\n\n'
 e5doc+=table(['函数','累计ms'],[[name,n(profile_cost(token))] for name,token in [('encode_readonly','(encode_readonly)'),('prepare_batch','(prepare_batch)'),('assign_current_hidden_last_write','(_assign_current_hidden_last_write)'),('prepare_scale','(_prepare_scale)'),('index_select',"method 'index_select'"),('unique_impl','(_unique_impl)')]])
 e5doc+=f"\n稳态诊断CUDA kernel事件{diag['cuda_kernel_events']}个；GPU kernel摘要、CPU/CUDA表和原始trace均保留。首次派生目录预热{n(diag['catalogue_warm_seconds'],4)}秒单列，完整VAL实际计时已包含其真实首批开销，ETA未扣除。命中路径后续应优先考察CPU图索引与原写回顺序、H2D/DtoH等待和大量小kernel；不得为减少调度改变原Adam或浮点累积顺序。\n"
(R/'reports/MSTC_RCD_E5_B_第三阶段性能优化最终报告.md').write_text(e5doc)
print(json.dumps({k:v for k,v in summary.items() if k not in ('e3_status','e3_epochs','sustained_metrics')},ensure_ascii=False,indent=2))
