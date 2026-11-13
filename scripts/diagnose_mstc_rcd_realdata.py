#!/usr/bin/env python3
"""E3/E5 有限正常 TRAIN 的候选分布诊断，始终为 CPU，不打开 TEST。"""
import argparse
import csv
import json
import hashlib
import subprocess
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from mstc.rcd_realdata import DATASETS,NormalWindowSource,configuration
from mstc.rcd_diagnostics import candidate_distribution


def run(args):
    if args.query_events<1 or args.warmup_events<0 or args.max_windows<1:
        raise ValueError('查询事件数/窗口数必须为正，预热数非负')
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    source=NormalWindowSource(args.dataset,args.source_root)
    cfg=configuration(args.dataset,args.output,args.seed)
    started=perf_counter()
    data=source.adapt(source.prefix('train',args.warmup_events+args.query_events,args.max_windows),cfg)
    n=min(args.query_events,data.num_events-args.warmup_events)
    if n<=0:raise ValueError('窗口不足预热/查询预算')
    summaries={}
    for name,warm,data_part in [('cold_fragment',0,data[args.warmup_events:args.warmup_events+n]),('causal_warmup',args.warmup_events,data)]:
        print('开始诊断',args.dataset,name,'查询事件',n,flush=True)
        summary,rows=candidate_distribution(data_part,warm,n,args.seed)
        summaries[name]=summary
        with (args.output/f'{name}_events.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    result=dict(dataset=args.dataset,
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                   ('src/mstc/rcd_sampler.py','src/mstc/rcd_realdata.py','src/mstc/rcd_diagnostics.py','scripts/diagnose_mstc_rcd_realdata.py')},
                source=str(source.cache),source_reads=source.reads,provenance=source.provenance,
                seed=args.seed,sampler_version=cfg.rcd.sampler_version,query_same_event_ids=True,
                semantic_visibility='离线 TRAIN-only 固定语义；TRAIN 内词向量并非已证实逐事件因果，仅登记已见节点属性',
                distribution=summaries,seconds=perf_counter()-started,test_read=False,gpu_executed=False)
    (args.output/'candidate_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:dict(coverage=v['negative_coverage'],events=v['events'],seconds=v['sampler_seconds']) for k,v in summaries.items()},ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--source-root',type=Path)
    p.add_argument('--query-events',type=int,default=8192);p.add_argument('--warmup-events',type=int,default=4096)
    p.add_argument('--max-windows',type=int,default=2);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
