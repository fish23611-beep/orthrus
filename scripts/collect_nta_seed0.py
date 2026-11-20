#!/usr/bin/env python3
"""Export the frozen Seed 0 comparison from completed run artifacts."""
import argparse
import csv
import json
from pathlib import Path

MODES = {'M0': 'B/S0', 'M0_S1': 'B/S1', 'M1': 'NTA/S0', 'M2': 'NTA/S1'}
METRICS = ('ap', 'auprc', 'auroc', 'precision', 'recall', 'mcc', 'fpr', 'tp', 'fp', 'tn', 'fn')
KS = ('100', '500', '1000', '5000')


def read(path):
    return json.loads(path.read_text())



def gpu_activity(path):
    if not path.exists():
        return None
    previous = None
    busy = 0.
    count = 0
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            utilization = sample.get('gpu', {}).get('compute_util_pct')
            if utilization is None:
                continue
            timestamp = sample['unix']
            if previous is not None:
                busy += (timestamp - previous[0]) * (utilization + previous[1]) / 200
            previous = timestamp, utilization
            count += 1
    return dict(整卡忙碌秒估计=busy, 样本数=count)

def collect(root):
    train = read(root/'train/M1/training_manifest.json')
    contract = read(root/'train/experiment_contract.json')
    if (contract['seed'] != 0 or not train['complete']
            or [row['epoch'] for row in train['epochs']] != list(range(1, 7))):
        raise ValueError('需要正式 Seed 0 六轮结果')
    summary = read(root/'test/evaluation_summary.json')
    test_status = read(root/'test/status.json')
    train_status = read(root/'train/status.json')
    if test_status['stage'] != 'COMPLETE' or train_status['stage'] != 'COMPLETE':
        raise ValueError('训练与评估须全部完成')
    chosen = train['selection']['primary']
    rows = []
    for key, label in MODES.items():
        score = summary['scores'][key]
        row = dict(数据集=contract['dataset'], 模型评分=label, Seed=0,
                   选中Epoch=contract['model_b']['checkpoint']['epoch'] if key.startswith('M0') else chosen['epoch'],
                   **{m: score[m] for m in METRICS}, TEST节点=score['nodes'], 攻击节点=score['positives'],
                   攻击节点比例=score['positives']/score['nodes'], 异常预测节点数=score['tp']+score['fp'])
        for kind in ('recall_at_k', 'precision_at_k'):
            row.update({f"{kind.removesuffix('_at_k')}@{k}":score[kind][k] for k in KS})
        model_timing = summary['runtime'].get('M0' if key == 'M0_S1' else 'M1' if key in ('M1', 'M2') else '')
        row['模型评分墙钟秒'] = None if model_timing is None else model_timing['seconds']
        row['模型评分CPU秒'] = None if model_timing is None else model_timing['process_cpu_seconds']
        row['共享前向组'] = 'M1' if key in ('M1', 'M2') else key
        rows.append(row)
    target = root / 'seed0_comparison.csv'
    temp = target.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    sta, aligned = summary['scores']['M1'], summary['scores']['M2']
    result = dict(数据集=contract['dataset'], 阶段=summary['test_status'], NTA选优=chosen,
                  TRAIN墙钟秒=train_status['elapsed_seconds'], TRAIN进程CPU秒=train_status['process_cpu_seconds'],
                  TEST墙钟秒=test_status['elapsed_seconds'], TEST进程CPU秒=test_status['process_cpu_seconds'],
                  VAL评分秒=[e['val_seconds'] for e in train['epochs']], GPU运行=summary['runtime'],
                  GPU整卡利用率估计={phase:gpu_activity(root/f'{phase}.launcher/gpu-host.jsonl')
                               for phase in ('train', 'test')},
                  NTA_S1减S0=dict(AP=aligned['ap']-sta['ap'],
                                   Recall_at_K={k:aligned['recall_at_k'][k]-sta['recall_at_k'][k] for k in KS},
                                   Precision_at_K={k:aligned['precision_at_k'][k]-sta['precision_at_k'][k] for k in KS}))
    (root/'seed0_runtime_and_delta.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(collect(args.run))


if __name__ == '__main__':
    main()
