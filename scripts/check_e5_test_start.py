"""Exactly one bounded startup check (at most 3 snapshots, 35 seconds total).

This script never waits for TEST completion and never schedules a monitor.
"""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_v1')
GPU_UUID='GPU-78802eaf-12bf-2a2a-7c9d-22839c0b1162'


def read(p):return json.loads(Path(p).read_text())

def save(p,value):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(temp,p)


def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def assess(snapshot):
    state=snapshot.get('state',{})
    return (snapshot.get('wrapper_alive') and snapshot.get('python_alive') and snapshot.get('detached_session')
            and snapshot.get('python_on_gpu1') and state.get('checkpoint_loaded') is True
            and state.get('checkpoint_sha256')=='c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8'
            and state.get('status')=='RUNNING'
            and state.get('stage') in ('RESET_FULL_TRAIN_VAL_REPLAY','TEST_CAUSAL_SCORING'))


def main():
    require_new=OUT/'startup_check.json'
    if require_new.exists():raise ValueError('startup check already performed; no repeated monitoring')
    launcher=OUT/'launcher';wrapper=int((launcher/'pid').read_text());snapshots=[];success=False
    for delay in (5,10,20):
        time.sleep(delay)
        python=int((launcher/'python_pid').read_text()) if (launcher/'python_pid').exists() else None
        state=read(OUT/'status.json')
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True).strip()
        on_gpu=python is not None and any(row.split(',')[0].strip()==GPU_UUID and row.split(',')[1].strip()==str(python)
            for row in processes.splitlines() if len(row.split(','))>=2)
        w_alive=alive(wrapper);p_alive=python is not None and alive(python)
        snap=dict(time=datetime.now(timezone.utc).isoformat(),wrapper_pid=wrapper,python_pid=python,
            wrapper_alive=w_alive,python_alive=p_alive,detached_session=w_alive and os.getsid(wrapper)==wrapper,
            python_on_gpu1=on_gpu,gpu_processes=processes,state=state)
        snapshots.append(snap)
        if assess(snap):success=True;break
        if state.get('status') in ('BLOCKED','COMPLETED') or (launcher/'exit_code').exists():break
    check=dict(status='PASS' if success else 'FAIL',snapshots=snapshots,attempts=len(snapshots),maximum_attempts=3,
        maximum_wait_seconds=35,monitoring_ends_here=True)
    save(require_new,check)
    snap=snapshots[-1];state=snap['state'];receipt=read(OUT/'launch_receipt.json')
    receipt.update(status='RUNNING' if success else 'BLOCKED',startup_check='PASS' if success else 'FAIL',
        python_pid=snap['python_pid'],stage=state.get('stage'),initial_progress=state,startup_check_time=snap['time'],
        log=str(launcher/'evaluation.log'),status_path=str(OUT/'status.json'),
        final_exit_code_path=str(launcher/'exit_code'),final_audit_path=str(launcher/'final_audit.json'))
    save(OUT/'launch_receipt.json',receipt)
    acceptance=read(OUT/'acceptance/acceptance.json');training=read(OUT/'acceptance/training_audit.json')
    data=read(OUT/'acceptance/data_audit.json');labels=read(OUT/'acceptance/label_audit.json');frozen=read(OUT/'frozen_evaluation.json')
    tests=read(OUT/'acceptance/code_tests.json')
    started=datetime.fromisoformat((launcher/'started_at').read_text().strip()).astimezone(ZoneInfo('Asia/Shanghai')).isoformat()
    report=f'''E5-B Seed 0 正式 TEST 启动与验收报告

最终交付状态：{receipt['status']}。本报告只记录启动事实，不包含尚未生成的 TEST 指标。
服务器：u4090；正式后台启动时间（Asia/Shanghai）：{started}
评估工作树：{ROOT}
评估 Git commit：{acceptance['git']}
冻结训练发布 commit：{training['release_git']}
评估入口：scripts/evaluate_e5_b.py；后台监督入口：scripts/launch_e5_test.py
评分、层次尾概率校准、Top-5 聚合、指标及因果 replay 均复用冻结 E5 版本的通用 mstc.paired_evaluation 模块；其实现与 E3 正式 TEST 同源。冻结模型及训练发布树未修改。

Checkpoint：{training['checkpoint']['path']}
SHA256：{training['checkpoint']['sha256']}
配置 SHA：{training['checkpoint']['config_hash']}
训练身份验收：六轮完成；真实训练退出码 0；最终审计 COMPLETED；Epoch 6 最优；VAL Joint Loss={training['val_joint_loss']}。

启动前门禁：{acceptance['status']}；代码测试：{tests.get('summary','见 code_tests.log')}。
TRAIN：graph_8/9/10；VAL：graph_11；TEST：graph_14/15。
数据范围：{json.dumps(data['inventory'],ensure_ascii=False)}
全部 515 个窗口保存 SHA256、时间边界、事件数、全局偏移和微批数；数据来自冻结 u4090_e5 缓存；语义模型 corpus_scope=train_only。各窗口内及跨窗口时间顺序通过。
DARPA Ground Truth：{labels['positive_nodes']} 个节点；UUID 正反映射双射且与节点/攻击场景缓存完全一致；{labels['mapping_nodes']} 个 UUID 映射已核验。
TEST 内攻击节点：{labels['ground_truth_in_test']}；TEST 范围外攻击节点：{labels['ground_truth_outside_test']}。
正式统计使用 TEST 事件端点节点并集；其余节点按冻结合同视为负类。端点派生事件标签仅作辅助。
Model B 使用 Type-only loss_type，层次尾概率校准；正常 VAL 使用 LOO；源与目标端点 Top-5 mean；VAL 节点分数 q=.999，严格大于阈值才判异常。
已冻结节点阈值：{frozen['node_threshold']}；校准器 SHA256：{frozen['profiles']['B']['calibrator_sha256']}。
独立标签审计结果不输入模型选择、校准或阈值计算；TEST worker 在冻结校准/阈值后打开 TEST，在完整事件预测后才加载标签计算指标。
实际 GPU 1 checkpoint 加载及完整 512 事件微批前向 Smoke Test 通过，模型参数不变。保留原数值精度、微批边界、历史提交顺序及全部评估样本。
正式 worker 重新 Reset 并完整 replay TRAIN+VAL，再逐批因果评分。最终覆盖率、聚合一致性及结果 SHA 由后台程序完成后审计。
科学范围沿用冻结合同的 EXPLORATORY_CONDITIONAL；单 Seed 结果不扩展为多 Seed 结论。

wrapper PID：{wrapper}
Python PID：{snap['python_pid']}
物理 GPU：1；UUID：{GPU_UUID}；进程内设备：cuda:0。
启动检查：{check['status']}；实际检查 {len(snapshots)} 次，总等待不超过 35 秒；wrapper 独立 session：{snap['detached_session']}；Python 在物理 GPU 1：{snap['python_on_gpu1']}。
运行状态：{state.get('status')}；阶段：{state.get('stage')}。
初始进度快照：{json.dumps(state,ensure_ascii=False)}
日志：{launcher/'evaluation.log'}
监督日志：{launcher/'wrapper.log'}
status.json：{OUT/'status.json'}
进度 JSONL：{OUT/'progress.jsonl'}
实际启动命令：{launcher/'command.sh'}；nohup 命令：{launcher/'nohup_command.json'}。
环境：{launcher/'environment.json'}；配置：{OUT/'experiment_contract.json'}；身份：{OUT/'startup_identity.json'}。
真实 worker 退出码预期路径：{launcher/'worker_exit_code'}
最终退出码预期路径：{launcher/'exit_code'}
最终审计预期路径：{launcher/'final_audit.json'}
正式节点指标预期路径：{OUT/'evaluation/B/metrics.json'}
事件预测：{OUT/'evaluation/B/event_predictions.csv'}；节点预测：{OUT/'evaluation/B/node_predictions.csv'}。
覆盖率：{OUT/'coverage.json'}；结果文件 SHA：{OUT/'result_sha256.json'}。
仅当 worker 退出码 0 且最终审计 PASS，wrapper 才写入 COMPLETED。当前未宣称 TEST 完成。

可复制的只读检查（每条都是单次快照，不进行持续监控）：
R='{OUT}'
cat "$R/status.json"
tail -n 40 "$R/launcher/evaluation.log"
ps -p {wrapper},{snap['python_pid']} -o pid,ppid,sid,etime,stat,comm
nvidia-smi -i 1
cat "$R/launcher/exit_code" "$R/launcher/final_audit.json"

TEST 完成后查看节点指标：
/home/yby/mstc/envs/mstc-pids/bin/python -m json.tool "$R/evaluation/B/metrics.json"

验收凭证：{OUT/'acceptance/acceptance.json'}；原始测试日志：{OUT/'acceptance/code_tests.log'}。
首次缺少 Ground Truth 路径的失败证据已归档至同级 E5_TEST_B_seed0_v1.preflight_failed_20261117_0950；未删除历史文件。
本次启动检查到此结束，不等待 TEST 完成、不自动启动 Seed 1/2。
'''
    (OUT/'启动与验收报告.txt').write_text(report,encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    print('REPORT',OUT/'启动与验收报告.txt')
    return 0 if success else 1


if __name__=='__main__':raise SystemExit(main())
