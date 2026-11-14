#!/usr/bin/env python3
"""用正式日志和匹配GPU片段建立显式条件成本情景；不加载Tensor或运行模型。"""
import argparse
import csv
from datetime import datetime
import itertools
import json
from pathlib import Path
import statistics
from audit_p5_22_recovery import read,write

GPU=Path('/mnt/datadisk/yby/mstc/artifacts/p5_21_gpu_acceptance_20261114_114605')
STAGES=('Early','Middle','Late')
def dt(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
def interp(x,knots,values):
 if x<=knots[0]:return values[0]
 if x>=knots[-1]:return values[-1]
 for i in range(2):
  if knots[i]<=x<=knots[i+1]:return values[i]+(values[i+1]-values[i])*(x-knots[i])/(knots[i+1]-knots[i])
def intervals(progress,model,epoch,total_batches):
 seq=[r for r in progress if r.get('model')==model and r.get('epoch')==epoch and r['stage']=='TRAIN']
 end=next((r for r in progress if r.get('model')==model and r.get('epoch')==epoch and r['stage']=='VAL'),None)
 if end is None:return []
 points=[(r['batch'],r['updated_at']) for r in seq]+[(total_batches,end['updated_at'])]
 return [dict(left=a[0],right=b[0],seconds=dt(a[1],b[1]),fraction=(a[0]+b[0])/2/total_batches,from_time=a[1],to_time=b[1]) for a,b in zip(points,points[1:]) if b[0]>a[0]]
def main():
 p=argparse.ArgumentParser();p.add_argument('--audit-root',type=Path,required=True);a=p.parse_args();root=a.audit_root;assets=read(root/'p522_experiment_asset_manifest.json');progress=read(root/'p522_progress.json');gpu=read(GPU/'gpu_acceptance_summary.json')
 assumptions=dict(状态='条件成本模型，不是完整B Epoch实测',GPU小时定义='独占GPU进程墙钟，包含持卡的CPU采样/回放/IO等待；不是SM活跃小时',完整TEST成本='未执行/未估，所有数值另加U_TEST_GPUh；排队另加Q，不能声称以下就是含TEST的完整结果',公式={'E3_B_TRAIN':'Σ旧B完整Epoch的相邻进度区间秒数 / s(f)，按三个GPU实测加速锚点线性插值；跨窗口计入实际旧耗时','E5_B_TRAIN':'Σ旧A完整Epoch的进度区间秒数 × m(f)，m为同一GPU3批同历史B/A耗时比；三Epoch结果取中位再乘情景系数','B_VAL':'A实际(VAL+保存等残差减去保存预留) × B/A同片段forward墙钟倍率 × 情景系数；这是推理代价代理，不是VAL实测','replay':'A实测回放秒数 × B观察目录预留倍率；新索引在线维护已包含，不再重复加快照rebuild时间','单卡总小时':'Σ所有剩余训练/VAL/replay/checkpoint/冷启动/正常冻结校准成本','固定双卡历时':'max(E3任务链,E5任务链)×并发IO预留；另加GPU1排队Q1','灵活双卡下界':'对A/B独立任务两卡分配穷举最小max；忽略依赖且要求跨物理卡恢复验证，不能当已可执行的严格方案'},来源=[],未识别的分项=['旧日志没有单独VAL结束或保存开始计时，VAL+save+hash只有合计可测；分拆为显式预留','B尚无完整VAL/新代码完整Epoch/正常校准实测；没有用短片段比直接宣称Epoch收益','完整缓存冷启动与未来竞争IO不可辨识；情景另加预留，不据内存空闲保证零IO'],场景={})
 perf=gpu['performance'];extended=gpu['extended_performance'];data={};all_rows=[]
 def per(ds,model,stage,variant='optimized'):return next(r for r in perf if (r['dataset'],r['model'],r['stage'],r['variant'])==(ds,model,stage,variant))
 for ds in ('THEIA_E3','THEIA_E5'):
  dsasset=assets['数据集'][ds];n=dsasset['inventory']['train']['batches'];man=dsasset['manifest']['epochs'];pieces=intervals(progress[ds],'B',1,n) if ds=='THEIA_E3' else None
  a_times=[r['train_seconds'] for r in man];replay=statistics.median(r['replay']['seconds'] for r in man);resid=statistics.median(r['epoch_seconds']-r['train_seconds']-r['replay']['seconds'] for r in man)
  primary=read(GPU/(ds+'_throughput/report.json'));b_rates=[];b_forward=[];a_forward=[];knots=[]
  for stage in STAGES:
   aa=primary['results'][f'A_{stage}_baseline'];bb=primary['results'][f'B_{stage}_optimized']
   b_rates.append(statistics.median(x['events_s'] for x in bb));b_forward.append(statistics.median(sum(t['forward'] for t in x['phase_seconds'])/x['events'] for x in bb));a_forward.append(statistics.median(sum(t['forward'] for t in x['phase_seconds'])/x['events'] for x in aa))
   # 每个锚点采用真实恢复批位置；Early点不是整个前1/3的测量。
   knots.append(primary['results'][f'B_{stage}_baseline'][0]['start_batch_index']/n)
  ratios=[per(ds,'A',s,'baseline')['events_s_median']/per(ds,'B',s)['events_s_median'] for s in STAGES]
  forward_ratios=[b/a for b,a in zip(b_forward,a_forward)]
  proxy=[]
  for r in man:
   bins=intervals(progress[ds],'A',r['epoch'],n);proxy.append(sum(x['seconds']*interp(x['fraction'],knots,ratios) for x in bins))
  info=dict(已完成A轮数=len(man),A每轮TRAIN秒=a_times,A每轮总秒=[r['epoch_seconds'] for r in man],A回放中位秒=replay,A_VAL加保存等残差中位秒=resid,A回放均值秒=statistics.mean(r['replay']['seconds'] for r in man),A_VAL加保存等残差均值秒=statistics.mean(r['epoch_seconds']-r['train_seconds']-r['replay']['seconds'] for r in man),首次准备秒=dt(progress[ds][0]['updated_at'],next(r for r in progress[ds] if r.get('model')=='A' and r['stage']=='TRAIN')['updated_at']),B训练吞吐锚点=b_rates,B_A训练耗时倍率=ratios,B_A_forward耗时倍率=forward_ratios,锚点批位置比例=knots,E5B按A逐区间加权训练代理秒=proxy if ds=='THEIA_E5' else None,E3B完整TRAIN秒=sum(x['seconds'] for x in pieces) if pieces else None)
  data[ds]=info
  for item in pieces or []:all_rows.append(dict(dataset=ds,model='B',epoch=1,**item))
  for r in man:
   all_rows.extend(dict(dataset=ds,model='A',epoch=r['epoch'],**x) for x in intervals(progress[ds],'A',r['epoch'],n))
 assumptions['实测与锚点']=data
 # 系数是工程情景，不是置信区间或保证的上下界。
 specs={'较乐观':dict(train5_factor=.75,val_factor=.6,reset_s=.5,replay_mult=2.,save_s=.2,calibration_extra_s=60.,init_factor=1.,io_penalty=0.,e3_gain='upper'),'条件基准':dict(train5_factor=1.,val_factor=1.,reset_s=3.,replay_mult=5.,save_s=1.,calibration_extra_s=600.,init_factor=3.,io_penalty=.10,e3_gain='extended'),'较保守':dict(train5_factor=1.75,val_factor=2.,reset_s=20.,replay_mult=20.,save_s=5.,calibration_extra_s=3600.,init_factor=10.,io_penalty=.30,e3_gain='no_gain')}
 output=[];components=[]
 for scenario,spec in specs.items():
  model_cost={}
  for ds in ('THEIA_E3','THEIA_E5'):
   d=data[ds];asset=assets['数据集'][ds];n=asset['inventory']['train']['batches'];man=asset['manifest']['epochs'];knots=d['锚点批位置比例'];a_train=statistics.mean(d['A每轮TRAIN秒']);a_replay=d['A回放均值秒'];a_val=max(0,d['A_VAL加保存等残差均值秒']-spec['save_s']);init=d['首次准备秒']*spec['init_factor']
   if ds=='THEIA_E3':
    bins=intervals(progress[ds],'B',1,n)
    if spec['e3_gain']=='no_gain':gains=[1.,1.,1.]
    else:
     gains=[per(ds,'B',s)['speedup_median'] for s in STAGES]
     if spec['e3_gain']=='extended':
      for i,s in enumerate(STAGES):
       rr=next((r for r in extended if r['dataset']==ds and r['case']=='B_'+s),None)
       if rr:gains[i]=min(rr['speedup_median'],rr['speedup_aggregate'])
    b_train=sum(x['seconds']/interp(x['fraction'],knots,gains) for x in bins)
   else:b_train=statistics.median(d['E5B按A逐区间加权训练代理秒'])*spec['train5_factor']
   # 没有B VAL实测；forward倍率仅作代理，并保留较宽情景。
   b_val=a_val*statistics.median(d['B_A_forward耗时倍率'])*spec['val_factor'];b_replay=a_replay*spec['replay_mult']
   # freeze A一次、B主与Type补充最多两次；选中相同则可省一份。
   a_freeze=a_replay+a_val+spec['calibration_extra_s'];b_freeze=2*(b_replay+b_val+spec['calibration_extra_s'])
   model_cost[ds]=dict(A_train=a_train,A_val=a_val,A_replay=a_replay,A_save=spec['save_s'],B_train=b_train,B_reset=spec['reset_s'],B_val=b_val,B_replay=b_replay,B_save=spec['save_s'],init=init,A_freeze=a_freeze,B_freeze=b_freeze)
  assumptions['场景'][scenario]=dict(预留系数=spec,每数据集每轮及冻结秒=model_cost,说明='均保持6 Epoch预算，B从头6轮；BType选择若与主相同可省一次冻结；不含TEST，不是完工保证')
  for scheme in ('S1','S2','S3'):
   jobs=[];train=val=replays=resets=saves=initialization=freeze=0.;lanes={}
   for ds,c in model_cost.items():
    ae=(0 if ds=='THEIA_E3' else 3) if scheme=='S1' else (0 if ds=='THEIA_E3' else 6) if scheme=='S2' else 6
    a_seconds=ae*(c['A_train']+c['A_val']+c['A_replay']+c['A_save'])+(c['init'] if ae else 0)+c['A_freeze']
    b_seconds=6*(c['B_train']+c['B_reset']+c['B_val']+c['B_replay']+c['B_save'])+c['init']+c['B_freeze']
    jobs.extend([a_seconds,b_seconds]);lanes[ds]=(a_seconds+b_seconds)/3600
    resets+=6*c['B_reset'];train+=ae*c['A_train']+6*c['B_train'];val+=ae*c['A_val']+6*c['B_val'];replays+=ae*c['A_replay']+6*c['B_replay'];saves+=(ae+6)*c['A_save'];initialization+=c['init']*(1+(ae>0));freeze+=c['A_freeze']+c['B_freeze']
   total=sum(jobs)/3600;ideal=min(max(sum(x for x,b in zip(jobs,bits) if b),sum(x for x,b in zip(jobs,bits) if not b)) for bits in itertools.product((False,True),repeat=len(jobs)))/3600
   record=dict(方案=scheme,情景=scenario,恢复条件='E5-A真实CUDA连续性通过后才成立' if scheme=='S1' else '不依赖Epoch3续训，但B成本仍未实测',TRAIN_GPU小时=train/3600,B历史重置预留_GPU小时=resets/3600,正常VAL_GPU小时=val/3600,历史与目录回放_GPU小时=replays/3600,保存及Hash预留_GPU小时=saves/3600,初始化恢复预留_GPU小时=initialization/3600,选择与正常校准冻结_GPU小时=freeze/3600,单GPU占卡总小时=total,双卡并发占卡总预留GPU小时=total*(1+spec['io_penalty']),双GPU固定映射理论小时=max(lanes.values()),双GPU含IO预留小时=max(lanes.values())*(1+spec['io_penalty']),双GPU灵活分配理想下界小时=ideal,E3链小时=lanes['THEIA_E3'],E5链小时=lanes['THEIA_E5'],完整TEST额外小时='未知U_TEST，不在以上数字内',资源排队='资源可用后的条件历时；未来启动前重查排队Q，不预测完成日期')
   output.append(record)
  for ds,c in model_cost.items():components.append(dict(情景=scenario,数据集=ds,B六轮TRAIN小时=6*c['B_train']/3600,B六轮VAL小时=6*c['B_val']/3600,B六轮Replay小时=6*c['B_replay']/3600,B两份选择冻结小时=c['B_freeze']/3600,B六轮加正常冻结占卡小时=(6*(c['B_train']+c['B_reset']+c['B_val']+c['B_replay']+c['B_save'])+c['B_freeze']+c['init'])/3600))
 assumptions['分项B成本']=components
 assumptions['风险说明']=['E5-B未正式执行；B/A训练倍率和forward代理不能证明全Epoch，可显著低估极密候选桶或VAL目录增长','E3旧B完整TRAIN期间部分区间与P5-21 CPU验证重叠，旧实测不是完全无扰动基准；保留全部耗时并给情景','较保守情景不是严格上界；若首次完整Epoch/VAL超出模型必须重新估算','checkpoint保存与VAL没有独立计时，不伪装为分别实测；保存预留只做残差分拆不重复计费','快照index_restore秒数不等于正式epoch新增开销；正式索引维护已计入B训练/回放代理','A模型没有实质加速，继续采用正式实测成本，不把B加速比套给A']
 write(root/'p522_training_cost_assumptions.json',assumptions)
 with (root/'p522_training_cost_scenarios.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
 with (root/'p522_runtime_intervals.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
 print(json.dumps(output,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
