#!/usr/bin/env python3
"""只读重建 P5-20 正式运行时间线，不导入 CUDA 或修改原运行。"""
import argparse
import bisect
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


def analyze(root, output, validation_start=None):
    output.mkdir(parents=True, exist_ok=True)
    observed = datetime.now(timezone.utc)
    intervals, diagnosis = [], dict(observed_at=observed.isoformat(), runs={}, facts=[], inferences=[], unverified=[])
    for dataset in ('THEIA_E3', 'THEIA_E5'):
        base = root/dataset/'seed_0'
        progress = (base/'progress.jsonl').read_text()
        (output/f'{dataset}_progress_snapshot.jsonl').write_text(progress)
        rows=[];partial_lines=[]
        for number,line in enumerate(progress.splitlines()):
            if not line.strip():continue
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:
                if number!=len(progress.splitlines())-1:raise
                partial_lines.append(number+1)
        identity = json.loads((base/'source_identity.json').read_text())
        headers = [h for h in identity['files'] if h['split']=='train']
        expected, windows, events = [0], [], 0
        boundary_batches = []
        for wi,h in enumerate(headers):
            boundary_batches.append(len(windows))
            for left in range(0,h['events'],512):
                events += min(512,h['events']-left)
                expected.append(events); windows.append(wi)
        invalid, stages, groups = [], [], defaultdict(list)
        for row in rows:
            if row.get('stage')=='TRAIN' and row.get('batch') is not None:
                batch = row['batch']
                if batch >= len(expected) or row.get('events')!=expected[batch]:
                    invalid.append(dict(model=row.get('model'),epoch=row.get('epoch'),batch=batch,actual=row.get('events'),expected=expected[batch] if batch<len(expected) else None))
        for a,b in zip(rows,rows[1:]):
            if (a.get('stage'),b.get('stage')) != ('TRAIN','TRAIN') or (a.get('model'),a.get('epoch'))!=(b.get('model'),b.get('epoch')):
                stages.append(dict(from_stage=a.get('stage'),to_stage=b.get('stage'),from_model=a.get('model'),to_model=b.get('model'),seconds=(datetime.fromisoformat(b['updated_at'])-datetime.fromisoformat(a['updated_at'])).total_seconds()))
                continue
            seconds=(datetime.fromisoformat(b['updated_at'])-datetime.fromisoformat(a['updated_at'])).total_seconds()
            db=b.get('batch',0)-a.get('batch',0);de=b.get('events',0)-a.get('events',0)
            if seconds<=0 or db<=0:continue
            begin,end=a['batch'],b['batch']
            crossed=sum(begin < boundary < end for boundary in boundary_batches[1:])
            item=dict(dataset=dataset,model=b['model'],epoch=b['epoch'],start_time=a['updated_at'],end_time=b['updated_at'],start_batch=begin,end_batch=end,batches=db,events=de,seconds=seconds,events_s=de/seconds,batches_s=db/seconds,mean_batch_seconds=seconds/db,start_window=windows[begin],end_window=windows[end-1],crossed_windows=crossed,age_seconds=(observed-datetime.fromisoformat(b['updated_at'])).total_seconds(),epoch_fraction=end/len(windows),same_train_stage=True,checkpoint_or_val_crossing=False,overlaps_p521_validation=bool(validation_start and datetime.fromisoformat(b['updated_at'])>=datetime.fromisoformat(validation_start)))
            intervals.append(item);groups[b['model']].append(item)
        manifests={}
        for model in ('A','B'):
            f=base/model/'training_manifest.json'
            if f.exists():
                manifest=json.loads(f.read_text());manifests[model]=[dict(epoch=r['epoch'],events=r['train_events'],batches=r['train_batches'],train_seconds=r['train_seconds'],train_events_s=r['train_events']/r['train_seconds'],epoch_seconds=r['epoch_seconds'],replay_seconds=r['replay']['seconds']) for r in manifest['epochs']]
        summaries={}
        for model,items in groups.items():
            bins={}
            for decade in range(10):
                selected=[r for r in items if decade/10<r['epoch_fraction']<=(decade+1)/10]
                if selected:bins[str(decade)]=dict(intervals=len(selected),events_s_median=statistics.median(r['events_s'] for r in selected),events_s_min=min(r['events_s'] for r in selected),events_s_max=max(r['events_s'] for r in selected))
            recent=items[-10:]
            summaries[model]=dict(interval_count=len(items),events_s_median=statistics.median(r['events_s'] for r in items),recent_10_events_s=[r['events_s'] for r in recent],recent_10_median=statistics.median(r['events_s'] for r in recent),stage_fraction_deciles=bins,window_crossing_intervals=sum(r['crossed_windows']>0 for r in items))
        latest=json.loads((base/'status.json').read_text())
        diagnosis['runs'][dataset]=dict(latest=latest,latest_age_seconds=(observed-datetime.fromisoformat(latest['updated_at'])).total_seconds(),partial_tail_lines=partial_lines,expected_train_events=events,expected_train_batches=len(windows),invalid_progress_counts=invalid,stage_transitions=stages,completed_epochs=manifests,throughput=summaries)
    fields=list(intervals[0]) if intervals else []
    with (output/'p521_runtime_timeline.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(intervals)
    diagnosis['facts']=[
        '正式训练与P5-20基准配置均为Batch=512、Seed=0及相同模型超参数；正式训练从首事件开始，基准只回放前32批后训练4批、采样后续12批，因此实际事件范围和历史状态不同。',
        '正式train_seconds包围数据迭代、zero_grad、forward（含历史查询/更新及B候选）、finite检查、backward、Adam、loss标量同步和每100批日志；不包含VAL/replay/checkpoint。',
        'P5-20基准每阶段额外synchronize，组件计时含数据加载/H2D/forward/backward/Adam，轮间初始化/回放/剖析不计入吞吐；Profiler单独执行。',
        '时间线仅使用相邻且同模型同Epoch的TRAIN记录，显式排除VAL/replay/checkpoint阶段跨越；记录源窗口边界和进度末点年龄。',
    ]
    diagnosis['inferences']=['前缀小基准不能代表正式中后期；需在相同前缀回放状态、同参数/Adam/RNG和同事件范围进行匹配对照，不能用两种口径相除判定实现退化。']
    diagnosis['unverified']=['单靠进度日志不能区分CPU热点、GPU kernel耗时或同步等待；尚需隔离CPU长历史剖析与未来独占GPU验收。','窗口/子图复杂度与累计候选状态会共同变化，时间线的相关性不能直接证明单一原因。']
    (output/'p521_runtime_diagnosis.json').write_text(json.dumps(diagnosis,ensure_ascii=False,indent=2))
    print(json.dumps({d:dict(model=v['latest'].get('model'),epoch=v['latest'].get('epoch'),batch=v['latest'].get('batch'),age_seconds=v['latest_age_seconds'],invalid_counts=len(v['invalid_progress_counts']),throughput={m:s['recent_10_median'] for m,s in v['throughput'].items()},epochs=v['completed_epochs']) for d,v in diagnosis['runs'].items()},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation-start',help='标记本轮验证开始之后的在线区间，不能当无扰动基线')
    args=p.parse_args();analyze(args.run_root,args.output,args.validation_start)
