"""E5-specific negative gates, frozen references and detached lifecycle contracts."""
import copy
import csv
import importlib.util
import json
import math
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from scripts import evaluate_e5_b as e5
from scripts import launch_e5_test as launch
from mstc.paired_evaluation import TopNodes, event_score, node_metrics
from mstc.rcd_scoring import DualViewCalibrator
from mstc.paired_experiment import write_json
from test_p5_18_rcd_realdata import cache,cpu_only
from test_p5_19_paired import paired_cache,references
from mstc.paired_data import PairedWindowSource


def label_fixture(tmp_path):
    release=tmp_path/'release';gt=release/e5.GT_REL;gt.parent.mkdir(parents=True)
    with gt.open('w',newline='') as f:csv.writer(f).writerows([['uuid-A','description','999'],['uuid-B','description','998']])
    metadata=tmp_path/'metadata';metadata.mkdir()
    values={'uuid_to_node_id.pkl':{'uuid-A':10,'uuid-B':20,'uuid-C':30},
            'node_id_to_uuid.pkl':{10:'uuid-A',20:'uuid-B',30:'uuid-C'},
            'ground_truth_nodes.pkl':[10,20],'attack_to_nodes.pkl':{'scenario':[10,20]}}
    for n,v in values.items():(metadata/n).write_bytes(pickle.dumps(v))
    return release,metadata,values


def test_ground_truth_uses_uuid_not_csv_integer_and_reports_outside_test(tmp_path):
    release,metadata,_=label_fixture(tmp_path)
    with patch.object(e5,'RELEASE',release):r=e5.audit_labels(metadata,{10,30})
    assert r['status']=='PASS' and r['labels']==[10,20]
    assert r['ground_truth_in_test']==1 and r['ground_truth_outside_test']==[20]
    assert r['uuid_bijection'] and len(r['sources'])==5


@pytest.mark.parametrize('kind',['inverse','cached','attack','unmapped_observed','missing_uuid'])
def test_label_mapping_failures_are_blocking(tmp_path,kind):
    release,metadata,v=label_fixture(tmp_path);observed={10,30}
    if kind=='inverse':v['node_id_to_uuid.pkl'][20]='uuid-A'
    if kind=='cached':v['ground_truth_nodes.pkl']=[10,30]
    if kind=='attack':v['attack_to_nodes.pkl']={'scenario':[10]}
    if kind=='unmapped_observed':observed.add(1000)
    if kind=='missing_uuid':v['uuid_to_node_id.pkl'].pop('uuid-B');v['node_id_to_uuid.pkl'].pop(20)
    for n,val in v.items():(metadata/n).write_bytes(pickle.dumps(val))
    with patch.object(e5,'RELEASE',release),pytest.raises(ValueError):e5.audit_labels(metadata,observed)


def frozen_fixture(tmp_path):
    class Source:
        def identity(self):return {'dataset':'THEIA_E5'}
    cfg=e5.config_for('THEIA_E5',tmp_path/'B','B',6);source=Source();ref={'epoch':6,'sha256':'fixed'}
    c=tmp_path/'calibrator.pkl';c.write_bytes(b'fixed normal VAL artifact')
    t=tmp_path/'frozen/B/B/node_threshold.json'
    write_json(t,dict(threshold=2.,quantile=.999,reference='normal_VAL event LOO',score_mode='type'))
    p=dict(checkpoint=ref,config=e5.sanitized_config(cfg),names=['B'],test_read=False,
        calibrator=str(c),calibrator_sha256=e5.sha256(c),threshold_sha256={'B':e5.sha256(t)},thresholds={'B':2.})
    d=dict(stage='FROZEN_EVALUATION',test_read=False,source_identity=source.identity(),profiles={'B':p},primary_b_checkpoint=ref,event_threshold=3.)
    write_json(tmp_path/'frozen_evaluation.json',d)
    return cfg,source,ref,d


def test_frozen_profile_passes_without_opening_test_or_labels(tmp_path):
    cfg,s,r,d=frozen_fixture(tmp_path)
    with patch.object(pickle,'load',side_effect=AssertionError('no label/calibrator loading in gate')):
        assert e5.check_frozen(tmp_path,cfg,s,r)[0]==d


@pytest.mark.parametrize('kind',['checkpoint','source','config','threshold','calibrator','test_read','nan'])
def test_frozen_profile_mutation_rejected(tmp_path,kind):
    cfg,s,r,d=frozen_fixture(tmp_path)
    if kind=='checkpoint':d['profiles']['B']['checkpoint']={'epoch':5}
    elif kind=='source':d['source_identity']={'dataset':'THEIA_E3'}
    elif kind=='config':d['profiles']['B']['config']['rcd']['beta']=.5
    elif kind=='threshold':d['profiles']['B']['thresholds']['B']=999.
    elif kind=='calibrator':Path(d['profiles']['B']['calibrator']).write_bytes(b'changed')
    elif kind=='test_read':d['test_read']=True
    else:d['event_threshold']=float('inf')
    # Write non-finite mutation directly to test the explicit finite gate.
    (tmp_path/'frozen_evaluation.json').write_text(json.dumps(d))
    with pytest.raises(ValueError):e5.check_frozen(tmp_path,cfg,s,r)


def test_type_only_score_ignores_relation_and_matches_exact_tail_calibrator():
    refs=references();cal=DualViewCalibrator(min_triplet_samples=2,min_type_pair_samples=3,epsilon=1e-12,method='hierarchical_relation').fit(refs)
    expected=cal.type_calibrator.transform_val_with_loo(cal.view(refs,'loss_type'))
    rows=list(cal.iter_combined(refs,validation=True))
    for a,b in zip(rows,expected):assert event_score(a,'type')==pytest.approx(b['score_calibrated'],abs=1e-15)
    changed=[dict(r,score_relation=1e9,loss_rcd=-1e9,relation_valid=False) for r in refs]
    a=list(cal.iter_combined(refs));b=list(cal.iter_combined(changed))
    assert [event_score(r,'type') for r in a]==[event_score(r,'type') for r in b]


def test_top5_mean_self_loop_multiplicity_and_strict_threshold():
    agg=TopNodes()
    for x in [1.,8.,2.,7.,3.,6.,4.]:agg.add(10,20,x)
    assert agg.scores()=={10:np.mean([8.,7.,6.,4.,3.]),20:np.mean([8.,7.,6.,4.,3.])}
    loop=TopNodes();loop.add(1,1,10.);loop.add(1,2,1.)
    assert loop.scores()[1]==7. and loop.scores()[2]==1.
    rows=[dict(node_id=1,score=2.,y_hat=int(2.>2.),y_true=1),dict(node_id=2,score=3.,y_hat=int(3.>2.),y_true=0)]
    metrics=node_metrics(rows);assert metrics['fn']==1 and metrics['fp']==1 and metrics['tp']==metrics['tn']==0


def test_fresh_test_source_does_not_reuse_normal_dense_storage(paired_cache,tmp_path):
    root=paired_cache('THEIA_E5');source=PairedWindowSource('THEIA_E5',root)
    source._dense_history_parsed=({'sentinel':'normal-only'}, {'config_sha256':'normal'})
    fresh=PairedWindowSource('THEIA_E5',root)
    assert not hasattr(fresh,'_dense_history_parsed') and not fresh.test_opened


def test_runtime_environment_preserves_training_numerics_and_isolates_cache(tmp_path):
    training={'MSTC_HISTORY_DENSE':'1','MSTC_EXACT_ACCUM_BACKEND':'cuda','CUDA_VISIBLE_DEVICES':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    with patch.object(launch,'read',return_value=training),patch.dict('os.environ',{'MSTC_UNAUDITED':'evil'}):env=launch.env_for(tmp_path)
    assert 'MSTC_UNAUDITED' not in env
    assert all(env[k]==v for k,v in training.items())
    assert env['MSTC_CANDIDATE_CACHE_DIR']==str(tmp_path/'runtime_candidate_cache')


def test_nohup_launcher_requires_prelaunch_acceptance_before_creation(tmp_path):
    out=tmp_path/'never-created'
    with patch.object(launch,'OUT',out),patch.object(launch,'seal_acceptance',side_effect=ValueError('blocked')),patch.object(launch.subprocess,'Popen',side_effect=AssertionError('must not launch')):
        with pytest.raises(ValueError,match='blocked'):launch.start()
    assert not out.exists()


def test_wrapper_failure_persists_nonzero_exit_and_blocked_status(tmp_path):
    out=tmp_path/'out';out.mkdir();(out/'launcher').mkdir()
    write_json(out/'status.json',{'status':'RUNNING','stage':'INITIALIZING'})
    write_json(out/'acceptance/acceptance.json',{'code_sha256':{}})
    with patch.object(launch,'OUT',out),patch.object(launch,'resources',side_effect=ValueError('GPU busy')):
        launch.wrapper()
    assert (out/'launcher/exit_code').read_text().strip()!='0'
    assert launch.read(out/'launcher/final_audit.json')['status']=='FAIL'
    assert launch.read(out/'status.json')['status']=='BLOCKED'
    assert (out/'launcher/finished_at').exists()


def test_wrapper_success_requires_coverage_outputs_and_ends_completed(tmp_path):
    out=tmp_path/'out';out.mkdir();(out/'launcher').mkdir()
    write_json(out/'status.json',{'status':'RUNNING','stage':'INITIALIZING'})
    write_json(out/'acceptance/acceptance.json',{'code_sha256':{},'sealed_artifacts':{}})
    class Worker:
        pid=99999
        def wait(self):
            write_json(out/'status.json',{'status':'RUNNING','stage':'EVALUATION_DONE_PENDING_WRAPPER_AUDIT'})
            write_json(out/'coverage.json',{'status':'PASS','event_coverage':1.,'node_coverage':1.})
            for rel in ['evaluation/B/event_predictions.csv','evaluation/B/node_predictions.csv',
                        'evaluation/B/event_endpoint_proxy_predictions.csv','replay_receipts.jsonl']:
                p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic verified fixture\n')
            for rel in ['evaluation/B/metrics.json','evaluation/B/event_endpoint_proxy_metrics.json',
                        'frozen_evaluation.json','startup_identity.json']:
                write_json(out/rel,{'fixture':True})
            return 0
    with patch.object(launch,'OUT',out),patch.object(launch,'resources',return_value={}),patch.object(launch.subprocess,'check_output',return_value='fixturegit\n'),patch.object(launch.subprocess,'Popen',return_value=Worker()):
        assert launch.wrapper()==0
    assert (out/'launcher/exit_code').read_text().strip()=='0'
    assert launch.read(out/'launcher/final_audit.json')['status']=='PASS'
    assert launch.read(out/'status.json')['status']=='COMPLETED'
    assert (out/'result_sha256.json').is_file()


def test_startup_receipt_needs_real_checkpoint_gpu_and_replay_stage():
    from scripts.check_e5_test_start import assess
    sample=dict(wrapper_alive=True,python_alive=True,detached_session=True,python_on_gpu1=True,
        state=dict(checkpoint_loaded=True,checkpoint_sha256=e5.EXPECTED_SHA,status='RUNNING',stage='RESET_FULL_TRAIN_VAL_REPLAY'))
    assert assess(sample)
    for name in ('wrapper_alive','python_alive','detached_session','python_on_gpu1'):
        changed=copy.deepcopy(sample);changed[name]=False;assert not assess(changed)
    for name,value in [('checkpoint_loaded',False),('checkpoint_sha256','wrong'),('stage','INITIALIZING'),('status','BLOCKED')]:
        changed=copy.deepcopy(sample);changed['state'][name]=value;assert not assess(changed)
