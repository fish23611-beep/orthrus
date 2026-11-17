"""Fail closed on missing qualification/authorization; preserve original data."""
import importlib.util
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('test2h_launch',ROOT/'scripts/launch_e5_test_optimized.py')
launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)


def test_no_implicit_full_test(tmp_path):
    result=subprocess.run(['python3',str(ROOT/'scripts/launch_e5_test_optimized.py'),
                           '--output',str(tmp_path/'out')],capture_output=True,text=True)
    assert result.returncode!=0 and 'manual user authorization required' in result.stderr
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('mode',['--worker','--wrapper'])
def test_internal_entry_requires_manual_authorization_receipt(tmp_path,mode):
    out=tmp_path/'out';out.mkdir()
    result=subprocess.run(['python3',str(ROOT/'scripts/launch_e5_test_optimized.py'),mode,
                           '--output',str(out)],capture_output=True,text=True)
    assert result.returncode!=0 and 'launch_authorization.json' in result.stderr
    assert not (out/'status.json').exists() and not (out/'launcher').exists()


def test_protected_original_output():
    for p in (launch.BASE,launch.BASE/'child',launch.BASE.parent):
        with pytest.raises(ValueError):launch.pathsafe(p)


def test_unqualified_optimization_never_creates_formal_output(tmp_path):
    q=tmp_path/'q.json';q.write_text(json.dumps(dict(status='TARGET_NOT_MET',gate2_min_events_per_second=1000)))
    def git(*args,**kw):return launch.GOLDEN_GIT if args==('rev-parse','HEAD') else ''
    with patch.object(launch,'git',side_effect=git),pytest.raises(ValueError,match='qualification'):
        launch.prepare(tmp_path/'new',q)
    assert not (tmp_path/'new').exists()


def test_runtime_policy_preserves_numerics_and_freezes_only_integer_workers(tmp_path):
    baseline={'MSTC_EXACT_ACCUM_BACKEND':'cuda','MSTC_EXACT_PROJECT_BACKEND':'graph',
              'CUBLAS_WORKSPACE_CONFIG':':4096:8','MSTC_RCD_SAMPLER_THREADS':'8'}
    with patch.object(launch,'read',return_value=baseline):env=launch.environment(tmp_path)
    assert env['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert env['MSTC_EXACT_PROJECT_BACKEND']=='graph'
    assert env['MSTC_EXACT_ACCUM_BACKEND']=='cuda'
    assert env['MSTC_RCD_SAMPLER_THREADS']=='16'
    assert env['MSTC_HISTORY_DENSE_MAX_BYTES']==str(48*1024**3)


def test_busy_gpu_does_not_kill_any_process(tmp_path):
    with patch.object(launch.subprocess,'check_output',return_value='12345\n'):
        with pytest.raises(ValueError,match='occupied'):launch.resources(tmp_path)


def test_failed_resource_gate_persists_failure(tmp_path):
    out=tmp_path/'new';out.mkdir()
    with patch.object(launch,'git',side_effect=lambda *args,**kw:'HEAD' if args==('rev-parse','HEAD') else ''),\
         patch.object(launch,'read',return_value={'git':'HEAD','code_sha256':{}}),\
         patch.object(launch,'resources',side_effect=ValueError('GPU busy')):
        assert launch.wrapper(out)==125
    assert json.loads((out/'status.json').read_text())['status']=='BLOCKED'
    assert json.loads((out/'launcher/final_audit.json').read_text())['status']=='FAIL'
    assert (out/'launcher/exit_code').read_text().strip()=='125'


def test_modified_sealed_evidence_never_starts_worker(tmp_path):
    out=tmp_path/'new';out.mkdir();(out/'acceptance').mkdir()
    (out/'input.json').write_text('changed')
    (out/'acceptance/acceptance.json').write_text(json.dumps(dict(git='HEAD',code_sha256={},sealed_artifacts={'input.json':'wrong'})))
    with patch.object(launch,'git',side_effect=lambda *args,**kw:'HEAD' if args==('rev-parse','HEAD') else ''),\
         patch.object(launch.subprocess,'Popen',side_effect=AssertionError('must not start')):
        assert launch.wrapper(out)==125
    assert 'frozen preflight changed' in (out/'launcher/final_audit.json').read_text()


def test_successful_wrapper_persists_audit_and_complete_runtime(tmp_path):
    out=tmp_path/'new';out.mkdir();(out/'acceptance').mkdir()
    (out/'acceptance/acceptance.json').write_text(json.dumps(dict(git='HEAD',code_sha256={},sealed_artifacts={})))
    class Worker:
        pid=99999
        def wait(self):
            launch.save(out/'status.json',dict(stage='EVALUATION_DONE_PENDING_WRAPPER_AUDIT'))
            launch.save(out/'coverage.json',dict(status='PASS',scored_test_events=14605144,event_coverage=1.,node_coverage=1.))
            launch.save(out/'data_inventory.json',dict(test=dict(windows=175)))
            for rel in ('evaluation/B/event_predictions.csv','evaluation/B/node_predictions.csv','evaluation/B/metrics.json',
                        'evaluation/B/event_endpoint_proxy_predictions.csv','evaluation/B/event_endpoint_proxy_metrics.json',
                        'replay_receipts.jsonl','startup_identity.json'):
                p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic lifecycle fixture only\n')
            return 0
    with patch.object(launch,'git',side_effect=lambda *args,**kw:'HEAD' if args==('rev-parse','HEAD') else ''),\
         patch.object(launch,'resources',return_value={}),patch.object(launch,'environment',return_value={}),\
         patch.object(launch.subprocess,'Popen',return_value=Worker()):
        assert launch.wrapper(out)==0
    assert launch.read(out/'status.json')['status']=='COMPLETED'
    assert launch.read(out/'launcher/final_audit.json')['status']=='PASS'
    runtime=launch.read(out/'launcher/runtime.json')
    assert runtime['formal_7200_status']=='PASS' and runtime['conservative_runtime_seconds']>=runtime['worker_to_final_audit_seconds']
    assert (out/'launcher/exit_code').read_text().strip()=='0'
