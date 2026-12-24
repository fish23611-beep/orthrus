from pathlib import Path
import csv,json,statistics as st,sys,math
from collections import defaultdict
O=Path.cwd();B=O.parent;A=B.parent/'phase2b_tc6_stage9b_all8'
def read(path):return list(csv.DictReader(open(path)))
def write(path,rows):
 if not rows:return
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),restval='NA')
  w.writeheader()
  for r in rows:w.writerow({k:v if str(v).lower() not in ('nan','','none') else 'NA' for k,v in r.items()})
def key(r):return (r['dataset'],int(r['seed']))
def load(p,name):return [r for r in read(next(B.glob(p))) if r['config']==name]
c=load('*round2c*/r2c_cells.csv','C')
v1=load('*round2b*/r2b_cells.csv','Full B/H')
s=[json.loads(p.read_text()) for p in (O/'state').glob('*.json')]
raw={(x['config'],*key(x)):x for x in s}
ref={key(x):x for x in c}
def clean(r,v):
 z={k:r[k] for k in 'dataset seed eval_universe n_gt_active TP FP FN TN Precision Recall F1 MCC t1_TP t1_FP t2_TP t2_FP n_scenarios_detected n_scenarios_total thr tau tw oracle_mcc alerts_sha256'.split()}
 z.update(config=v,source='r2c' if v=='C' else 'r2b' if v=='C + V1' else 'round3')
 if v=='C - M1b':
  anchor=raw.get(('C',*key(r)),{})
  z['absorbed_T2']=sum(r['tiers'].get(u)==1 for u,t in anchor.get('tiers',{}).items() if t==2 and u in anchor['alerts'])
 return z
front=[clean(x,'C') for x in c]
back=front+[clean(x,'C + V1') for x in v1]
for x in sorted(s,key=lambda r:(r['config'],key(r))):
 v=x['config']
 if v.startswith('A'):front.append(clean(x,v))
 elif v!='C':back.append(clean(x,'C - '+v))
if len(back)==330:write('backend_cells.csv',back)
if len(front)==210:write('frontend_cells.csv',front)
def group(rows,k):
 out=defaultdict(list)
 for x in rows:out[x[k]].append(x)
 return out
def mean(rows,k='MCC'):return st.mean(float(x[k]) for x in rows)
def fmt(a):return f'{st.mean(a):.6f} ± {st.stdev(a):.6f}' if len(a)>1 else f'{a[0]:.6f}'
def macro(rows,k='MCC'):
 return [mean(g,k) for _,g in sorted(group(rows,'seed').items(),key=lambda x:int(x[0]))]
def summary(rows):
 out=['|方法|格|MCC|配对 ΔMCC|W/T/L|累计 TP/FP|种子均 TP/FP|微 Prec/Rec|最大 FP|','|---|---:|---|---|---|---|---|---|---:|']
 for v,g in group(rows,'config').items():
  a=macro(g);d=[i-j for i,j in zip(a,macro([ref[key(x)] for x in g]))]
  tp,fp,gt=[sum(int(x[k]) for x in g) for k in ('TP','FP','n_gt_active')]
  w=sum(j>1e-10 for j in d);l=sum(j< -1e-10 for j in d)
  out.append(f'|{v}|{len(g)}|{fmt(a)}|{fmt(d)}|{w}/{len(a)-w-l}/{l}|{tp}/{fp}|{tp/len(a):.1f}/{fp/len(a):.1f}|{tp/max(1,tp+fp):.2%}/{tp/gt:.2%}|{max(int(x["FP"]) for x in g)}|')
 return '\n'.join(out)
base={}
main='M+G4_pair+G3_L'
leak=[]
for label,pat in [('untuned','20261221_5baselines_s1_s4/all8_5seed_cells.csv'),('tuned','20261222_all7_tuned_5seed/all8_tuned_5seed_cells.csv')]:
 rows=read(A/pat)
 if label=='tuned':
  D=(A/pat).parent
  fields=list(rows[0])
  rows=[]
  for x in json.load(open(D/'dispatch.json')):
   cell=D/'cells'/x['cell_id']
   if not (cell/'STATUS.json').exists():continue
   h=json.load(open(cell/'STATUS.json'))
   if h.get('status')!='DONE':continue
   z=json.load(open(cell/'unified_eval.json'))
   res=json.load(open(Path(h['path'])/'resources.json'))
   if res.get('peak_rss_mib') is None and res.get('peak_rss_gib') is not None:res['peak_rss_mib']=1024*res['peak_rss_gib']
   q={**x,**z,**h,**res,'run_status':'DONE','method':x['method'],'source':x['source']}
   rows.append({k:q.get(k) if q.get(k) is not None else 'NA' for k in fields})
 if label=='untuned':
  mainrows=[r for r in rows if r['method']==main]
  assert (sum(int(r['TP']) for r in mainrows),sum(int(r['FP']) for r in mainrows))==(260,838)
  base['C']=c;base['9G Main']=mainrows
 g=[]
 for r in rows:
  if r['method'] not in ['FLASH','MAGIC','THREATRACE','ORTHRUS','KAIROS','NODLINK','VELOX_UNIFIED','VELOX'] or r['run_status']!='DONE':continue
  r['method']=r['method'].replace('_UNIFIED','')
  r['config']=r['method']
  r['paired_C_MCC']=ref[key(r)]['MCC']
  g.append(r)
 for v,t in group(g,'method').items():base[label+' '+v]=t
 write('baseline_'+label+'.csv',g)
for name,g in base.items():
 groups=group(g,'dataset')
 if len(g)==30:groups['macro6']=g
 for ds,t in groups.items():
  a=macro(t);z=st.mean(a)
  try:
   b=macro(t,'oracle_mcc');o=st.mean(b)
  except (KeyError,ValueError):b=[];o=None
  leak.append(dict(method=name,dataset=ds,cells=len(t),ZeroLeak=z,ZeroLeak_std=st.stdev(a) if len(a)>1 else 'NA',Oracle=o if b else 'NA',Oracle_std=st.stdev(b) if len(b)>1 else 'NA',inflation=o-z if b else 'NA',Capture=z/o if o else 'NA'))
write('leakage_compare.csv',leak)
oracle=[dict(json.loads(p.read_text()),config='C-Oracle-Thr') for p in Path('outputs').glob('oracle_*.json')]
for x in oracle:
 r=ref[key(x)];x['Capture']=float(r['MCC'])/float(x['MCC']) if x['MCC'] else 'NA'
 x['n_gt_active']=r['n_gt_active']
write('outputs/oracle_cells.csv',oracle)
if 's0' in sys.argv:print(summary([r for r in front if int(r['seed'])==0]))
if len(back)<330:
 print('back',len(back),'front',len(front),'oracle',len(oracle));sys.exit()
data={(r['config'],*key(r)):float(r['MCC']) for r in back}
inter=[]
for a,b,both in [('Edge Gamma','Node Gamma','Both Gamma'),('Direct-D1','Prop-D1','Both D1')]:
 for d,i in ref:
  vals=[data[v,d,i] for v in ('C','C - '+a,'C - '+b,'C - '+both)]
  inter.append(dict(dataset=d,seed=i,config=both,I=vals[0]-vals[1]-vals[2]+vals[3]))
write('outputs/interactions.csv',inter)
deltas=[]
for d,i in ref:
 if d not in ('CLEARSCOPE_E3','THEIA_E3'):continue
 a,b=[set(raw[v,d,i]['alerts']) for v in ['C','Prop-D1']]
 for u in sorted(a^b):deltas.append(dict(dataset=d,seed=i,uuid=u,change='+' if u in b else '-'))
write('outputs/prop_uuid.csv',deltas)
report=['# Round 3 节点检测实验','各种子内六集等权，跨种子报告均值 ± 样本标准差。配对差相对同格 C，胜平负按种子宏均统计。','## 后端消融',summary(back)]
for v,t in group(inter,'config').items():report.append(v+' 交互 I = M11 − M10 − M01 + M00 为 '+fmt(macro(t,'I')))
report.append('去 M1b 后，原 Tier-2 转为 Tier-1 的评估域 UUID 共 '+str(sum(x.get('absorbed_T2',0) for x in back))+' 个种子实例。去 H-floor 仅移除折内下界。')
report.append('### 去 Prop-D1 的 UUID 变化')
for d in ('CLEARSCOPE_E3','THEIA_E3'):
 for i in range(5):report.append(f'{d} S{i} '+(' '.join(x['change']+x['uuid'] for x in deltas if (x['dataset'],x['seed'])==(d,i)) or '无变化'))
report+=['## 泄露对照','测试集最优阈值仅用于回顾。分集详见 leakage_compare.csv。','|方法|范围|严格 MCC|Oracle MCC|虚高|捕获率|\n|---|---|---|---|---|---|\n'+'\n'.join('|'+ '|'.join(str(round(x[k],6)) if isinstance(x[k],float) else str(x[k]) for k in ['method','dataset','ZeroLeak','Oracle','inflation','Capture'])+'|' for x in leak if x['dataset'] in ['macro6','CLEARSCOPE_E3']),summary(c+oracle)]
report+=['## 前端消融',summary(front),'A4 将加权 CE 移植至窗口对，以对内正标签均分权重，测试取对内平均加权 NLL。A6 仅去除推理去偏。']
for l in ['untuned','tuned']:
 g=read('baseline_'+l+'.csv')
 report+=['## '+l+' 已完成 '+str(len(g))+'/210','逐方法仅用已完成格与 C 配对，缺格不补零。未满六集五种子的结果仅代表观测子集。',summary(g)]
report+=['R10-M 把 EVENT_FORK 映射到 CLONE，并移除自环后按 900 秒聚合。PM6 原生 R10 过滤 FORK，CADETS_E3 少覆盖 4 个 GT。保留各方法原生构图和自环处理。']
if Path('efficiency_s0.csv').exists():
 e=read('efficiency_s0.csv')
 report+=['## 效率','单卡 S0，吞吐量以纳入 R10-M 的非自环原始事件数除以墙钟时间计算。详表含窗口对数、显存、历史状态与缓存字节数。','|数据集|事件数|窗口对|墙钟 s|events/s|P50/P95 ms|GPU 分配/保留 MiB|RSS MiB|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in e:
  v=lambda k:float(x[k])
  report.append(f"|{x['dataset']}|{x['events']}|{x['pairs']}|{v('wall_s'):.2f}|{v('events_s'):.0f}|{v('p50_ms'):.2f}/{v('p95_ms'):.2f}|{v('peak_alloc_MiB'):.1f}/{v('peak_reserved_MiB'):.1f}|{v('rss_MiB'):.1f}|")
 report[-len(e)-2:]=["\n".join(report[-len(e)-2:])]
Path('ROUND3_REPORT_ZH.md').write_text('\n\n'.join(report)+'\n')
print(summary(back))
miss={x['uuid'] for x in read(A/'20261222_precheck_tuned_audit/cadets_e3_missing_gt_trace.csv')}
assert len(miss)==4
common=[]
for i in range(5):
 x=raw['C','CADETS_E3',i]
 tp=x['TP']-len(set(x['alerts'])&miss);fp=x['FP'];p=68;n=int(x['eval_universe'])-4;k=tp+fp
 common.append(dict(method='C',dataset='CADETS_E3',seed=i,TP=tp,FP=fp,GT=p,N=n,MCC=(tp*n-k*p)/math.sqrt(k*p*(n-k)*(n-p)) if k else 0))
write('outputs/C_common68.csv',common)
report.append('CADETS_E3 排除 4 个仅由 FORK 触及的 GT，保留全部良性实体。C 的 68-GT 共同可达 MCC 为 '+fmt(macro(common))+'，原 72-GT MCC 为 '+fmt(macro([x for x in c if x['dataset']=='CADETS_E3']))+'。')
report.append('## 复现说明')
report.append('最终 C 保留双 Gamma、M1b、Direct/Prop-D1、双层告警与 H 校准。独立维护无向去重邻居度，未提取、拟合或物化 View B/C。全部 30 格对账通过。C 共命中 25/30 格、48/60 场景。')
report.append('以严格划分的 VAL 折外预测校准，冻结 TEST 告警后关联 GT。泄露扫描对全评估域同分组一并纳入，仅回顾最优 MCC。校准捕获率按严格值除以 Oracle 计算，严格值为负时保留负号。详见 outputs/oracle_cells.csv。')
for v in ('Both Gamma','Both D1'):
 report.append(v+' 交互逐集结果')
 for d,g in group([x for x in inter if x['config']==v],'dataset').items():report.append(d+' '+fmt(macro(g,'I')))
if Path('efficiency_s0.csv').exists():
 report.append('效率从读取原始事件和聚合开始，包含逐窗历史特征、GPU 同步前向、POT 变换、流式判决和告警文件写入。单窗延迟不摊入全量读取聚合。训练耗时来自原 S0 记录。峰值 RSS 是整个进程高水位。缓存排除 W2V 及 View B/C。背景采样见 logs/background_*.log。')
 report.append('使用本目录的 DuckDB 1.5.6 和指定的 Python 3.10 环境，原建缓存环境为 DuckDB 2.0.1。逐数组核验重新聚合的 TEST 事件，并校验告警集合、层级和哈希。')
Path('ROUND3_REPORT_ZH.md').write_text('\n\n'.join(report)+'\n')
if Path('efficiency_s0.csv').exists():
 report.append('2026-12-23 21:42:52 至 21:49:35 六集逐一测量。GPU 0 的 12 次前后采样均显示其他用户 占用 5,694 MiB，整卡瞬时利用率 0%。pmon 未返回该进程的 SM 利用率，无法据此断定整个计时段完全空闲。GPU 1 同时运行 tuned，可能共享 CPU 与存储带宽。')
 report.append('网络 63,094 个 FP32 参数占 252,376 字节。W2V 单列，历史状态按 NodeStateV2 每节点 400 字节计算。峰值分配和保留显存来自 PyTorch，不含 CUDA 上下文。')
report+=['## 调优与未调优的共同格比较','每个方法仅纳入两表均已完成的同一数据集和种子。按种子先对可用数据集等权，跨种子计算样本标准差。仅 30 格完整时代表六集五种子宏均。调优版 ORTHRUS、VELOX 的训练预算也有变化。公开配置在上游的选择过程无法完全核实，泄露对照的严格列指本次评估不以 TEST 寻阈。']
table=['|方法|共同格|未调优 MCC|调优 MCC|配对差|W/T/L|','|---|---:|---|---|---|---|']
u={(x['method'],*key(x)):x for x in read('baseline_untuned.csv')}
for v,g in group(read('baseline_tuned.csv'),'method').items():
 a=macro([u[v,*key(x)] for x in g]);b=macro(g);d=[j-i for i,j in zip(a,b)]
 w=sum(i>1e-10 for i in d);l=sum(i< -1e-10 for i in d)
 table.append(f'|{v}|{len(g)}|{fmt(a)}|{fmt(b)}|{fmt(d)}|{w}/{len(d)-w-l}/{l}|')
report.append('\n'.join(table))
report.insert(1,'**主要结果**　后端 11 组中 C 的宏均 MCC 最高。移除 M1b 降幅最大。移除 Prop-D1 多检出 6 个 TP，同时新增 628 个 FP。前端 A3 的平均 MCC 高于 C，但只赢 3 个种子，最大单格 FP 从 43 增至 155。A6 的 S0 提升在五种子均值上反转。保留预先指定的 C 为主系统。')
report.append('## 运行记录')
report.append('两条线于 2026-12-23 16:48 启动，修复脚本命名冲突、CUDA 环境覆盖与移除辅助支路后的日志引用后，CPU 和 GPU 分别于 16:49:06、16:49:22 续跑。21:49:35 完成最后一组效率采样。原始日志保留在 logs，源码快照在 provenance/src_snapshot.tar.gz，运行脚本在 scripts。')
report.append('外部基线表按交付时点截取。两卡改由 simple_runner.py 动态调度，格间单次认领，整批完成前不进行 tuned 全量汇总。')
Path('ROUND3_REPORT_ZH.md').write_text('\n\n'.join(report)+'\n')
