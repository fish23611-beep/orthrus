#!/usr/bin/env python3
"""汇总已落盘的 E5 专项结果；标准库、只读原始证据，不启动基准。"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('不得覆盖已有汇总: ' + str(a.output))
    rows = []
    identity = None
    candidate_sha = None
    reports = {}
    for stage in ('Early', 'Middle', 'Late'):
        path = a.artifacts / ('e5b_' + stage.lower() + '_20261115') / 'report.json'
        raw = path.read_bytes()
        d = json.loads(raw)
        assert d['correctness']['status'] == 'PASS'
        assert len(d['performance']) == 2 and len(d['components_instrumented']) == 2
        assert not d['cuda_initialized'] and not d['test_or_labels_read']
        if identity is None:
            identity = d['source_identity']
            candidate_sha = d['candidate_sha256']
        assert identity == d['source_identity'], '源数据身份变化'
        assert candidate_sha == d['candidate_sha256'], '不能合并不同后端版本的结果'
        frozen = [sum(t['frozen']['prepare_seconds']) for t in d['performance']]
        native = [sum(t['native']['prepare_seconds']) for t in d['performance']]
        row = dict(stage=stage, next_batch=d['snapshot']['next_batch'],
                   catalogue=d['snapshot']['stats'], window_boundary=d['boundary_crossed'],
                   events=sum(v['events'] for v in d['components_instrumented']),
                   frozen_median_prepare_seconds=statistics.median(frozen),
                   native_median_prepare_seconds=statistics.median(native),
                   speedup_by_round=[t['prepare_speedup'] for t in d['performance']],
                   correctness=d['correctness'], components=d['components_instrumented'],
                   index_lookup=d['index_lookup_microprobe'], peak_rss_kib=d['peak_rss_kib'])
        rows.append(row)
        reports[stage] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    path = a.artifacts / 'e5b_hot451_20261115' / 'report.json'
    raw = path.read_bytes()
    hot = json.loads(raw)
    assert hot['candidate_sha256'] == candidate_sha and hot['source_identity'] == identity
    assert len(hot['results']['450']['performance']) == 2
    assert not hot['cuda_initialized'] and not hot['test_or_labels_read']
    reports['hot451'] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    prefix_path = a.artifacts / 'e5b_prefix_20261115' / 'report.json'
    raw = prefix_path.read_bytes()
    prefix = json.loads(raw)
    assert prefix['source_identity'] == identity and 'end' in prefix['results']
    reports['prefix'] = dict(path=str(prefix_path), sha256=hashlib.sha256(raw).hexdigest())
    final_state_path = a.artifacts / 'e5b_existing_evidence_20261115/formal_protection_final.json'
    final_state = json.loads(final_state_path.read_text()) if final_state_path.exists() else None
    result = dict(final_formal_state=final_state, description='E5 CPU候选准备专项结果；不是CUDA端到端或完整Epoch加速',
                  frozen_commit=hot['frozen_commit'], candidate_sha256=candidate_sha,
                  source_manifest_sha256=identity['manifest_sha256'],
                  stages=rows, hot451=hot['results']['450'], prefix=prefix['results'],
                  evidence=reports,
                  pending='真实CUDA loss/梯度/参数/Adam/RNG/图历史及checkpoint恢复连续性严格验收未授权、未执行',
                  migration_qualified=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(row['stage'], row['events'], row['frozen_median_prepare_seconds'],
              row['native_median_prepare_seconds'], row['speedup_by_round'])
    print('第451批', hot['results']['450']['performance'])
    print('汇总已写入', a.output)


if __name__ == '__main__':
    main()
