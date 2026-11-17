#!/usr/bin/env python3
"""Recompute all saved E3 Top-5 node scores and metrics; read-only source."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    from mstc.paired_evaluation import TopNodes,node_metrics
    from mstc.paired_data import sha256
    old=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_TEST_B_seed0_v1')
    original=json.loads((old/'result_sha256.json').read_text())
    tick=perf_counter();checked={}
    for rel,digest in original.items():
        actual=sha256(old/rel);assert actual==digest,rel;checked[rel]=actual
    agg=TopNodes();events=0
    with (old/'evaluation/B/event_predictions.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['score_mode']=='type' and float(r['score_calibrated'])==float(r['score_type_calibrated'])
            agg.add(int(r['srcnode']),int(r['dstnode']),float(r['score_calibrated']));events+=1
    assert events==4977126
    scores=agg.scores();del agg
    threshold=json.loads((old/'evaluation/B/node_threshold.json').read_text())['threshold']
    rows=[]
    with (old/'evaluation/B/node_predictions.csv').open() as f:
        for r in csv.DictReader(f):
            n=int(r['node_id']);score=float(r['score']);prediction=int(r['y_hat'])
            assert score==scores[n] and prediction==int(score>threshold)
            rows.append(dict(node_id=n,score=score,y_hat=prediction,y_true=int(r['y_true'])))
    assert {r['node_id'] for r in rows}==set(scores)
    metrics=node_metrics(rows);original_metrics=json.loads((old/'evaluation/B/metrics.json').read_text())
    assert all(original_metrics[k]==v for k,v in metrics.items())
    report=dict(status='PASS',events=events,nodes=len(rows),threshold=threshold,metrics=metrics,
        source_sha256=checked,seconds=perf_counter()-tick,
        scope='all saved E3 events -> exact Top5 -> saved node predictions -> metrics; no new full E3 model inference')
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(dict(status='PASS',events=events,nodes=len(rows),seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
