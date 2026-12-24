from pathlib import Path
import json,importlib.util
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parent
R=O.parent
root=R.parents[1]
A=root/'phase2b_tc6_stage9b_all8'
T=A/'20261222_all7_tuned_5seed'
read=pd.read_csv
D='THEIA_E3 CADETS_E3 CLEARSCOPE_E3 THEIA_E5 CADETS_E5 CLEARSCOPE_E5'.split()
gt=dict(zip(D,[118,72,41,69,123,51]))
names='FLASH KAIROS MAGIC NODLINK ORTHRUS THREATRACE VELOX'.split()
def load(f):return json.loads(f.read_text())
rows=[]
for x in load(T/'dispatch.json'):
 p=T/'cells'/x['cell_id']
 h=load(p/'STATUS.json')
 z=load(p/'unified_eval.json')
 assert h['status']=='DONE' and (z['dataset'],z['seed'])==(x['dataset'],x['seed']),p
 rows.append(dict(z,method=x['method'],source=x['source'],run_status=h['status']))
t=pd.DataFrame(rows)
print(t.run_status.value_counts(),t.source.value_counts())
K=['method','dataset','seed']
cols=['TP','FP','MCC','oracle_mcc','adp_pidsmaker','n_scenarios_detected','n_gt_active']
def ext(a):return a[a.method.isin(names)].set_index(K).sort_index()
def match(a,b,c=cols):
 assert a.index.equals(b.index)
 for k in c:
  bad=~np.isclose(a[k],b[k],atol=1e-6,rtol=0)
  assert not bad.any(),(k,a[k][bad].head(),b[k][bad].head())
q=ext(read(T/'all8_tuned_5seed_cells.csv'))
if len(q)==210:
 match(ext(t),q)
 t=q.reset_index()
u=read(A/'20261221_5baselines_s1_s4/all8_5seed_cells.csv').replace({'method':{'VELOX_UNIFIED':'VELOX'}})
match(ext(u),ext(read(R/'baseline_untuned.csv')))
g=read(root/'phase2b_tc6_stage9g/20261221_stage9g_freeze/cells.csv')
def groups(a,k='config'):
 return {i:x.sort_values(K[1:]).reset_index(drop=True) for i,x in a.groupby(k,sort=False)}
B=groups(read(R/'backend_cells.csv'))
F=groups(read(R/'frontend_cells.csv'))
H=groups(read(R.parent/'20261222_p1_cpu_ablation/opt_cells.csv'))
C=B['C']
o=read(R/'outputs/oracle_cells.csv').sort_values(K[1:]).reset_index(drop=True)
L=read(R/'leakage_compare.csv')
M={'C':C}
for tag,m in zip(['9G Main','9G LowFP'],['M+G4_pair+G3_L','B+G4_pair+G3_L']):
 a=groups(u,'method')[m]
 match(a.set_index(K).sort_index(),g[g.method==m].set_index(K).sort_index(),cols[:3])
 M[tag]=a
for tag,a in [('U',u),('T',t)]:
 for m in names:M[tag+' '+m]=groups(a,'method')[m]
for n,a in [*M.items(),*B.items(),*F.items(),*H.items(),('Oracle',o)]:
 assert len(a)==30 and set(zip(a.dataset,a.seed))=={(d,s) for d in D for s in range(5)},n
 assert (a.n_gt_active==a.dataset.map(gt)).all() and np.isfinite(a[cols[:3]]).all().all(),n
 if 'run_status' in a:assert a.run_status.eq('DONE').all()
 if 'Precision' in a and a.Precision.isna().any():print(n,a.loc[a.Precision.isna(),['dataset','seed','TP','FP']])
match(C,F['C'],cols[:3])
match(C.rename(columns={'MCC':'strict','oracle_mcc':'MCC'}),o,['MCC'])
def macro(a,k='MCC'):return a.groupby('seed')[k].mean()
def ms(v):return f'{v.mean():.6f}±{v.std(ddof=1):.6f}'
def avg(a):return f'{a.TP.sum()/5:.1f}/{a.FP.sum()/5:.1f}'
def prec(a):
 t=a.TP.sum();z=t+a.FP.sum()
 return f'{t/z:.2%}' if z else 'NA'
def pair(a,b):
 v=macro(a)-macro(b);w=sum(v>1e-10);l=sum(v< -1e-10)
 return [f'{v.mean():+.6f}',f'{w}/{5-w-l}/{l}']
def adp(a):
 if 'adp_pidsmaker' not in a:return 'NA'
 assert a.adp_pidsmaker.notna().all()
 return f'{a.adp_pidsmaker.mean():.6f}'
def overall(n,a):
 return [n,len(a),ms(macro(a)),*pair(a,C),avg(a),f'{a.TP.sum()}/{a.FP.sum()}',prec(a)+f'/{a.TP.sum()/2370:.2%}',a.FP.max(),sum(a.TP>0),a.n_scenarios_detected.sum(),adp(a)]
r=overall('C',C);j=overall('9G',M['9G Main'])
print(r,j)
assert r[2]=='0.278558±0.017050' and r[6:11]==['547/578','48.62%/23.08%',43,25,48] and j[6]=='260/838' and j[2].startswith('0.161268')
doc=['# TC6 论文终表','逐格核验 tuned DONE 210/210，FAILED 0。170 调优重跑、25 默认回退、15 同配置复用。C 和 9G Main 锚点一致。U 为 untuned，T 为 tuned。宏均先按种子等权平均六集，再取五种子均值±样本标准差。Δ 和胜平负以行方法减 C，表3用 T 减 U。每种子 GT 474。均数均为五种子总数除以 5。Prec 按总计计算，零告警记 NA。ADP 取 adp_pidsmaker，C 系列无该字段。','原始 Precision 缺失均因零告警，涉及 C - H-floor 的 THEIA_E5 全种子、A1 的 CADETS_E3 S4、A4 的 CADETS_E3 S0/S4、A5 的 CLEARSCOPE_E5 S2。']
doc.append('9G LowFP 的逐格六位 MCC 算得标准差 0.019154，由混淆矩阵全精度复算为 0.019153，与历史报告一致。全表统一使用逐格 MCC。tuned 的 56 个零告警格 Precision 记 NA，180 个 num_submodels 空值沿用源表。')
t.loc[t.TP+t.FP==0,'Precision']=np.nan
book={'tuned_cells_210':t}
def table(key,title,header,rows,split=False):
 a=pd.DataFrame(rows,columns=header.split())
 book[key]=a
 doc.append('## '+title)
 for d in D if split else [None]:
  b=a if not d else a[a.iloc[:,0]==d].iloc[:,1:]
  if d:doc.append('### '+d)
  doc.append('\n'.join('|'+'|'.join(map(str,v))+'|' for v in [b.columns,['---']*len(b.columns),*b.values.tolist()]))
  if d==D[1] and key.startswith('t2'):doc.append('Round 3 敏感性分析中，C 排除 4 个 EVENT_FORK 差异 GT 后，68-GT MCC 为 0.497860±0.146006，72-GT 为 0.483829±0.141890。')
def sub(a,d):return a if d=='macro6' else a[a.dataset==d]
def total(key,title,data):
 table(key,title,'方法 格 MCC±std ΔMCC W/T/L 均TP/FP 累计TP/FP Prec/Rec 最大FP 命中/30 场景/60 ADP',[overall(n,a) for n,a in data.items()])
def detail(key,title,data,front=False):
 table(key,title,'集 方法 均TP 均FP Prec MCC±std '+('最大FP' if front else 'ADP'),[[d,n,a.TP.mean(),a.FP.mean(),prec(a),ms(a.MCC),a.FP.max() if front else adp(a)] for d in D for n,x in data.items() for a in [sub(x,d)]],True)
total('t1_main_overall','1 主结果',M)
detail('t2_main_by_dataset','2 分集主结果',M)
table('t3_tuned_vs_untuned_210','3 调优对比','方法 共同格 U_MCC T_MCC ΔMCC W/T/L 均TP/FP变化',[[n,30,ms(macro(a)),ms(macro(b)),*pair(b,a),avg(a)+'→'+avg(b)] for n in names for a,b in [(M['U '+n],M['T '+n])]])
total('t4_backend_ablation','4 后端消融',B)
def inter(d,x,y,z):
 def v(n):return macro(sub(B[n],d))
 return ms(v('C')-v('C - '+x)-v('C - '+y)+v('C - Both '+z))
table('t4_interactions','4 交互 I = M11 − M10 − M01 + M00，1 表示启用','集 Edge×Node_Gamma Direct×Prop-D1',[[d,inter(d,'Edge Gamma','Node Gamma','Gamma'),inter(d,'Direct-D1','Prop-D1','D1')] for d in ['macro6']+D])
p=B['C - Prop-D1']
doc.append(f"去 M1b 后 {int(B['C - M1b'].absorbed_T2.sum())} 个 Tier-2 UUID 种子实例转入 Tier-1。去 Prop-D1 后累计 TP {p.TP.sum()-547:+}，FP {p.FP.sum()-578:+}。")
F={n:F[n] for n in ['C']+sorted(set(F)-{'C'})}
total('t5a_frontend_overall','5A 前端消融',F)
detail('t5b_frontend_by_dataset','5B 前端逐集',F,True)
table('t5_seeds','5B 逐种子','方法 种子 宏MCC 最大FP来源 FP THEIA_E3_MCC CLEARSCOPE_E5_MCC',[[n,s,f'{a.MCC.mean():.6f}',','.join(a[a.FP==a.FP.max()].dataset),a.FP.max(),*[f'{sub(a,d).MCC.iloc[0]:.6f}' for d in [D[0],D[-1]]]] for n in ['A3','A5'] for s,a in F[n].groupby('seed')])
doc.append('A5 在 THEIA_E3 S0–S1 偏低，CLEARSCOPE_E5 S2 零告警。')
leak=[]
for n,a in M.items():
 if n=='9G LowFP':continue
 assert a.oracle_mcc.notna().all()
 for d in ['macro6',D[2]]+(D[:2]+D[3:] if n=='C' else []):
  x=sub(a,d);y=sub(o,d) if n=='C' else x
  l=macro(x).mean();h=macro(y,'MCC' if n=='C' else 'oracle_mcc').mean()
  old=L[(L.method==n.replace('U ','untuned ').replace('T ','tuned '))&(L.dataset==d)&(L.cells==len(x))]
  if len(old):assert np.allclose(old[['ZeroLeak','Oracle']],[l,h],atol=1e-6),(n,d)
  leak.append([n,d,f'{l:.6f}',f'{h:.6f}',f'{h-l:.6f}',f'{l/h:.2%}' if h else 'NA',avg(x),prec(x),avg(y) if n=='C' else 'NA',prec(y) if n=='C' else 'NA'])
header='方法 范围 严格MCC OracleMCC 虚高 捕获率 均TP/FP Prec Oracle均TP/FP OraclePrec'
table('t6a','6A 本轮严格阈值与测试集 Oracle，C 对应 C-Oracle-Thr',' '.join(header.split()[:6]),[v[:6] for v in leak if v[1] in ['macro6',D[2]]])
table('t6b','6B C 与 C-Oracle-Thr',header,[next(v for v in leak if v[:2]==['C',d]) for d in D])
book['t6_leakage_210']=pd.DataFrame(leak,columns=header.split())
doc.append('严格指本轮阈值选择。上游公开配置的调参独立性未获确认。Oracle 仅用于回顾。')
e=read(R/'efficiency_s0.csv').set_index('dataset').loc[D]
table('t7_efficiency_s0','7 S0 效率和存储，时间为秒，延迟为毫秒，内存为 MiB，存储为字节','数据集 事件 pairs 窗口 墙钟 吞吐 P50 P95 allocated reserved RSS 参数 W2V NodeStateV2 缓存',[[d,int(v.events),int(v.pairs),int(v.windows),*[round(v[k],3) for k in 'wall_s events_s p50_ms p95_ms peak_alloc_MiB peak_reserved_MiB rss_MiB'.split()],*[int(v[k]) for k in 'network_bytes w2v_bytes history_bytes cache_bytes_excl_w2v'.split()]] for d,v in e.iterrows()])
doc.append(f'合计 {e.events.sum()} 个原始非自环事件，{e.wall_s.sum():.3f} 秒，综合吞吐 {e.events.sum()/e.wall_s.sum():.3f} events/s。')
def ratio(v):return 'NA' if pd.isna(v) else f'{v:.3f}'
table('t8_calib_d1_ref','8 本表基于升级前含 V1 的 P1/H 口径，仅用于校准策略对比与 D1 阈值迁移机理展示，不与表 1/4 的 C 混用','配置 MCC±std 均TP/FP 累计TP/FP Prec 最大FP OOF均倍 OOF最大倍 Netflow累计TP',[[n,ms(macro(a)),avg(a),f'{a.TP.sum()}/{a.FP.sum()}',prec(a),a.FP.max(),ratio(a.oof_exceed_ratio.mean()),ratio(a.oof_exceed_ratio.max()),a.net_TP.sum()] for n in sorted(k for k in H if k.startswith('S4_'))+['P1/H-no-floor','P0/H','P1/H(frozen-P0-H-thr)','P1/H','P1/H+G3'] for a in [H[n]]])
doc.append('前六行为 2×3 矩阵。no-floor 的 OOF 倍数原表未记录。P0/H → 冻结 P0 阈值 → P1/H 依次反映固定阈值与重校准的变化。')
for k,a in book.items():
 if k not in ['t6a','t6b']:a.to_csv(O/(k+'.csv'),index=False,na_rep='NA')
(O/'PAPER_ALL_DATA_ZH.md').write_text('\n\n'.join(doc)+'\n')
for lib in ['openpyxl','xlsxwriter']:
 if importlib.util.find_spec(lib):
  with pd.ExcelWriter(O/'PAPER_ALL_TABLES.xlsx',engine=lib) as w:
   for k,a in book.items():a.to_excel(w,index=False,sheet_name=k,freeze_panes=(1,1))
  break
