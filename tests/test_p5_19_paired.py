"""P5-19 contract, leakage traps, real normal CPU runs, exports and launcher receipts."""
import csv
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import sleep
from unittest.mock import patch

import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from test_p5_18_rcd_realdata import cache, cpu_only
from mstc.paired_data import PairedWindowSource, MappedHistory
from mstc.paired_experiment import (build, config_for, paired_contract, parameter_digests,
    require_training, select_references, val_objective, train_model)
from mstc.paired_evaluation import (TopNodes, node_metrics, HistoryCategories, evaluate_profile)
from mstc.rcd_scoring import DualViewCalibrator
from mstc.aggregation import NodeScoreAggregator
from scripts.run_p5_19_paired import parser, run


@pytest.fixture
def paired_cache(cache):
    def make(dataset='THEIA_E3'):
        root=cache(dataset)
        path=next(root.glob('graph_construction/**/dataset_manifest.json'))
        manifest=json.loads(path.read_text())
        manifest['test_files']=['graph_10','graph_12','graph_13'] if dataset=='THEIA_E3' else ['graph_14','graph_15']
        path.write_text(json.dumps(manifest))
        return root
    return make


def args_for(tmp_path,root,dataset='THEIA_E3',name='run'):
    return parser().parse_args(['--dataset',dataset,'--physical-gpu-id','0','--output-root',str(tmp_path/name),
                               '--source-root',str(root),'--device','cpu','--dry-run','--max-events','96'])


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_ab_initial_tensors_order_budget_and_real_stages(paired_cache,tmp_path,dataset):
    root=paired_cache(dataset);source=PairedWindowSource(dataset,root)
    nodes=source.nodes();device=torch.device('cpu')
    configs=[config_for(dataset,tmp_path/x,x,2) for x in ('A','B')]
    models=[build(source,c,device,nodes) for c in configs]
    aa={k:v for k,v in models[0].state_dict().items() if k.startswith(('encoder.','edge_decoder.'))}
    bb={k:v for k,v in models[1].state_dict().items() if k.startswith(('encoder.','edge_decoder.'))}
    assert aa.keys()==bb.keys() and all(torch.equal(v,bb[k]) for k,v in aa.items())
    from mstc.experiment_utils import sanitized_config
    assert sanitized_config(configs[0])['detection']['gnn_training']==sanitized_config(configs[1])['detection']['gnn_training']
    assert all(c.rcd.beta==.1 and c.rcd.temperature==.2 and c.rcd.k_train==c.rcd.k_eval==4 for c in configs)
    orders=[torch.cat([b.global_event_index for b in source.batches('train',c)]) for c in configs]
    assert torch.equal(*orders)
    # Both models consume all actual source-window batches in the same order, with TEST load traps.
    output=tmp_path/'training';output.mkdir()
    contract=paired_contract(source,output,2,0,device,nodes)
    receipts=[];original=torch.load
    def guard(path,*a,**kw):
        assert '/test/' not in str(path) and 'ground_truth' not in str(path)
        return original(path,*a,**kw)
    with patch('torch.load',side_effect=guard),patch('torch.cuda.init',side_effect=AssertionError('CUDA')):
        for name,cfg in zip(('A','B'),configs):
            receipts.append(train_model(source,output,name,cfg,device,nodes,contract,lambda **kw:None))
    for receipt in receipts:
        assert receipt['complete'] and len(receipt['epochs'])==2
        assert all(r['train_events']==r['val_events']==96 and r['train_batches']==2 for r in receipt['epochs'])
        assert all('val_type_ce' in r and 'val_joint_loss' in r for r in receipt['epochs'])
    assert receipts[0]['train_order_sha256']==receipts[1]['train_order_sha256']
    assert not source.test_opened


@pytest.mark.parametrize('name',['C','D'])
def test_refuse_independent_training(name):
    with pytest.raises(ValueError,match='independent training'):require_training(name)
    with pytest.raises(SystemExit):parser().parse_args(['--dataset','THEIA_E3','--physical-gpu-id','0','--output-root','/tmp/unused','--mode',name])


def test_global_valid_mean_matches_legacy_objective():
    chunks=[[dict(loss_type=2.,loss_rcd=4.,relation_valid=True),dict(loss_type=6.,loss_rcd=None,relation_valid=False)],
            [dict(loss_type=4.,loss_rcd=8.,relation_valid=True)]]
    metrics=val_objective(chunks)
    assert metrics['val_type_ce']==4. and metrics['val_joint_loss']==pytest.approx(4.6)
    assert metrics['val_rcd_valid']==2
    # All-missing RCD contributes no artificial loss, as P5-17 specifies.
    assert val_objective([[dict(loss_type=2.,loss_rcd=None,relation_valid=False)]])['val_joint_loss']==2.


def test_selector_preserves_primary_and_sensitivity_and_earliest_tie():
    rows=[dict(epoch=3,val_type_ce=1.,val_joint_loss=2.,checkpoint={'epoch':3}),
          dict(epoch=1,val_type_ce=1.,val_joint_loss=4.,checkpoint={'epoch':1}),
          dict(epoch=2,val_type_ce=3.,val_joint_loss=2.,checkpoint={'epoch':2})]
    assert select_references(rows,'A')['primary']=={'epoch':1}
    b=select_references(rows,'B')
    assert b['primary']==b['val_joint_loss']=={'epoch':2}
    assert b['val_type_ce']=={'epoch':1}
    altered=[dict(r,test_mcc=-100*r['epoch']) for r in rows]
    assert select_references(altered,'B')==b
    rows[0]['val_joint_loss']=float('nan')
    with pytest.raises(ValueError):select_references(rows,'B')


def test_history_random_unsorted_duplicate_lookup_preserves_order(paired_cache,tmp_path):
    source=PairedWindowSource('THEIA_E3',paired_cache());cfg=config_for('THEIA_E3',tmp_path,'B',1)
    data=list(source.batches('train',cfg));full=MappedHistory(source,cfg)
    ids=torch.tensor([53,1,53,14,2,70])
    expected=torch.cat([b.src for b in data])[ids]
    assert torch.equal(full.get_event_values('src',ids),expected)
    assert torch.equal(full.get_event_values('t',ids),torch.cat([b.t for b in data])[ids])
    with pytest.raises(ValueError):full.get_event_values('src',torch.tensor([999]))


def test_window_inventory_counts_empty_without_resplitting(paired_cache):
    root=paired_cache();source=PairedWindowSource('THEIA_E3',root)
    raw=torch.load(source.paths['train'][0],weights_only=False)
    torch.save(raw[:0],source.paths['train'][0])
    source=PairedWindowSource('THEIA_E3',root)
    assert source.inventory()['train']==dict(events=48,windows=2,nonempty_windows=1,batches=1,bytes=sum(p.stat().st_size for p in source.paths['train']))
    assert source.provenance['train_files']==['graph_2','graph_3','graph_4','graph_5']


def references():
    return [dict(event_index=i,srcnode=i%4,dstnode=(i+1)%4,src_type=0,dst_type=1,edge_type_index=i%2,
        loss_type=float(i%5),score_relation=float(i%3) if i%4 else None,relation_valid=i%4!=0,
        candidate_count=4 if i%4 else 0) for i in range(24)]


@pytest.mark.parametrize('validation',[False,True])
def test_streaming_calibrator_equals_original_all_modes(validation):
    refs=references();c=DualViewCalibrator(min_triplet_samples=2,min_type_pair_samples=2).fit(refs)
    old=c.transform(refs,validation=validation);combined=list(c.iter_combined(refs,validation=validation))
    for i,r in enumerate(combined):
        for mode,key in [('type','score_type_calibrated'),('relation','score_relation_imputed'),('fusion','score_fusion')]:
            assert r[key]==pytest.approx(old[mode][i]['score_calibrated'],abs=1e-14)
        assert r['fusion_fallback']==old['fusion'][i]['fusion_fallback']
        if r['fusion_fallback']:
            assert r['score_fusion']==r['score_type_calibrated']


@pytest.mark.parametrize('change',['order','short','relation','extra'])
def test_streaming_loo_refuses_wrong_identity(change):
    refs=references();c=DualViewCalibrator().fit(refs);query=deepcopy(refs)
    if change=='order':query=query[::-1]
    elif change=='short':query=query[:-1]
    elif change=='extra':query=query+[query[0]]
    else:query[1]['score_relation']+=1
    with pytest.raises(ValueError,match='LOO'):list(c.iter_combined(query,validation=True))


def test_streaming_topk_equals_canonical_including_self_loops():
    records=[dict(srcnode=1,dstnode=1,score_calibrated=8.),
             *[dict(srcnode=1,dstnode=2,score_calibrated=float(i)) for i in range(8)]]
    agg=TopNodes()
    for r in records:agg.add(r['srcnode'],r['dstnode'],r['score_calibrated'])
    assert agg.scores()==NodeScoreAggregator().aggregate_events(records,method='topk_mean',topk=5,include_dst=True)


def test_all_required_metrics_counts_and_alert_budget_tie_break():
    rows=[dict(node_id=3,score=4.,y_true=1,y_hat=1),dict(node_id=1,score=2.,y_true=0,y_hat=1),
          dict(node_id=2,score=2.,y_true=1,y_hat=1),dict(node_id=4,score=1.,y_true=0,y_hat=0)]
    metrics=node_metrics(rows)
    assert (metrics['tp'],metrics['fp'],metrics['tn'],metrics['fn'])==(2,1,1,0)
    assert metrics['positives']==metrics['negatives']==2
    assert metrics['balanced_accuracy']==.75 and metrics['ap']==metrics['auprc']
    assert set(metrics['recall_at_k'])=={'100','500','1000','5000'}
    assert metrics['mcc']==pytest.approx(2/(12**.5))
    assert node_metrics([])['auroc'] is None


def test_cold_start_tracks_individual_endpoints_and_first_repeat():
    c=HistoryCategories();a=c.observe(1,3,2);b=c.observe(1,3,2);d=c.observe(1,3,9)
    assert a['cold_start_src'] and a['cold_start_dst'] and a['first_relation']
    assert not b['cold_start'] and not b['first_relation']
    assert not d['cold_start_src'] and d['cold_start_dst'] and d['first_relation']


def test_full_paired_freeze_and_frozen_synthetic_test_exports(paired_cache,tmp_path):
    root=paired_cache();args=args_for(tmp_path,root)
    original=PairedWindowSource.open_test
    with patch.object(PairedWindowSource,'open_test',side_effect=AssertionError('TEST before freeze')):
        result=run(args)
    assert result['status']=='PASS' and result['stage']=='FROZEN_WAITING_EVALUATION'
    output=args.output_root/'THEIA_E3/seed_0'
    frozen=json.loads((output/'frozen_evaluation.json').read_text())
    assert frozen['profiles']['BCD']['names']==['B','C','D','B_type_selected']
    assert frozen['primary_bcd_checkpoint']==frozen['profiles']['BCD']['checkpoint']
    manifest=json.loads((output/'B/training_manifest.json').read_text())
    assert manifest['selection']['val_type_ce']==manifest['selection']['val_joint_loss']
    assert len(list((output/'B').glob('epoch_*/checkpoint.pt')))==1
    source=PairedWindowSource('THEIA_E3',root,max_events=96)
    with pytest.raises(ValueError,match='frozen'):source.open_test({})
    # Explicit synthetic TEST fixture; never uses real attack labels/cache.
    test=source.cache/'test';(test/'DO_NOT_READ').unlink()
    raw=torch.load(source.paths['val'][0],weights_only=False);raw.t+=100000
    raw.src[0]=100001;raw.dst[0]=100002  # both endpoints genuinely new, guaranteed relation abstention
    torch.save(raw,test/'window_0.simple')
    with (source.manifest_path.parent/'ground_truth_nodes.pkl').open('wb') as handle:pickle.dump({10,999999},handle)
    original(source,frozen)
    cfg=config_for('THEIA_E3',output/'B','B',1)
    evaluation=tmp_path/'evaluation';evaluation.mkdir()
    profile=frozen['profiles']['BCD']
    stats=evaluate_profile(source,cfg,torch.device('cpu'),source.nodes(),profile,output/'frozen/BCD',evaluation)
    universes=[];identities=[];threshold_modes=[]
    for name in ('B','C','D','B_type_selected'):
        target=evaluation/name
        for filename in ('metrics.json','node_predictions.csv','event_predictions.csv','node_threshold.json','config_resolved.json','checkpoint_manifest.json'):
            assert (target/filename).is_file()
        rows=list(csv.DictReader((target/'node_predictions.csv').open()))
        universes.append({r['node_id'] for r in rows})
        assert all(int(r['y_true'])==int(int(r['node_id'])==10) for r in rows)
        identities.append(json.loads((target/'checkpoint_manifest.json').read_text())['sha256'])
        threshold_modes.append(json.loads((target/'node_threshold.json').read_text())['score_mode'])
        metrics=json.loads((target/'metrics.json').read_text())
        assert metrics['nodes']==len(rows) and metrics['ground_truth_outside_test_universe']==1
    assert all(s==universes[0] for s in universes) and len(set(identities))==1
    assert threshold_modes==['type','relation','fusion','type']
    assert stats['B']==stats['B_type_selected']
    diag=json.loads((evaluation/'diagnostics_B_C_D_B_type_selected.json').read_text())
    assert diag['relation_only_imputed_events']==diag['fusion_fallback_events']>0
    assert (evaluation/'fusion_complementarity.json').is_file()
    (output/'frozen/BCD/C/node_threshold.json').write_text('{}')
    with pytest.raises(ValueError,match='threshold changed'):
        evaluate_profile(source,cfg,torch.device('cpu'),source.nodes(),profile,output/'frozen/BCD',tmp_path/'bad')


@pytest.mark.parametrize('case',['gpu_unauthorized','wrong_mapping','test_dry','cpu_full','seed1'])
def test_entry_rejects_unsafe_modes_before_creating_output(tmp_path,case):
    argv=['--dataset','THEIA_E3','--physical-gpu-id','1','--output-root',str(tmp_path/'reject')]
    env=dict(os.environ);env.pop('GPU_EXECUTION_AUTHORIZATION',None)
    if case=='wrong_mapping':env.update(GPU_EXECUTION_AUTHORIZATION='1',CUDA_VISIBLE_DEVICES='0')
    if case=='test_dry':argv+=['--device','cpu','--dry-run','--include-test']
    if case=='cpu_full':argv+=['--device','cpu']
    if case=='seed1':argv+=['--seed','1']
    with patch.dict(os.environ,env,clear=True),pytest.raises((ValueError,PermissionError,SystemExit)):
        run(parser().parse_args(argv))
    assert not (tmp_path/'reject').exists()


def test_output_conflict_and_resume_into_new_run(paired_cache,tmp_path):
    root=paired_cache();args=args_for(tmp_path,root)
    run(args)
    with pytest.raises(FileExistsError):run(args)
    before={str(p):p.stat().st_mtime_ns for p in args.output_root.rglob('checkpoint.pt')}
    args2=args_for(tmp_path,root,name='resume');args2.resume_run=args.output_root/'THEIA_E3/seed_0'
    run(args2)
    after={str(p):p.stat().st_mtime_ns for p in args.output_root.rglob('checkpoint.pt')}
    assert before==after
    assert not list(args2.output_root.rglob('checkpoint.pt'))  # completed epochs only referenced, no copied weights
    a=json.loads((args2.output_root/'THEIA_E3/seed_0/B/training_manifest.json').read_text())
    b=json.loads((args.output_root/'THEIA_E3/seed_0/B/training_manifest.json').read_text())
    assert a==b


@pytest.mark.parametrize('dataset,gpu',[('THEIA_E3','0'),('THEIA_E5','1')])
@pytest.mark.parametrize('code',[0,1,7])
def test_background_pid_mapping_and_real_exitcode_cpu_only(tmp_path,dataset,gpu,code):
    interpreter=tmp_path/'fake_python'
    interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES"\nreturn_code='+str(code)+'\n( false )\nexit "$return_code"\n')
    interpreter.chmod(0o755)
    launcher=ROOT/'scripts/launch_p5_19_paired_training.sh'
    subprocess.run(['bash','-n',str(launcher)],check=True)
    out=tmp_path/'out'
    subprocess.run(['bash',str(launcher),'--dataset',dataset,'--physical-gpu-id',gpu,'--output-root',str(out),'--dry-run'],
                   env=dict(os.environ,P519_PYTHON=str(interpreter)),check=True,capture_output=True)
    target=out/dataset/'launcher'
    for _ in range(100):
        if (target/'exit_code').exists():break
        sleep(.02)
    assert (target/'exit_code').read_text().strip()==str(code)
    assert (target/'pid').read_text().strip().isdigit() and (target/'python_pid').is_file()
    assert (target/'started_at').is_file() and (target/'finished_at').is_file()
    assert (target/'training.log').read_text().splitlines()[0]==''  # CUDA hidden, not second-mapped
    command=(target/'command.sh').read_text()
    assert '--device cpu' in command and '--physical-gpu-id '+gpu in command
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(['bash',str(launcher),'--dataset',dataset,'--physical-gpu-id',gpu,'--output-root',str(out),'--dry-run'],check=True,capture_output=True)


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_actual_normal_cpu_dry_run_no_cuda_or_test(dataset,tmp_path):
    from mstc.rcd_realdata import default_root
    if not default_root(dataset).exists():pytest.skip('real cache unavailable')
    args=parser().parse_args(['--dataset',dataset,'--physical-gpu-id','0','--output-root',str(tmp_path/'real'),
                              '--device','cpu','--dry-run','--max-events','256'])
    original=torch.load
    def guard(path,*a,**kw):
        assert '/test/' not in str(path) and 'ground_truth' not in str(path)
        return original(path,*a,**kw)
    with patch('torch.load',side_effect=guard),patch('torch.cuda.init',side_effect=AssertionError('CUDA')):
        result=run(args)
    assert result['status']=='PASS' and not result['gpu_executed'] and not result['test_read']
    contract=json.loads((args.output_root/dataset/'seed_0/experiment_contract.json').read_text())
    assert contract['initial_shared_parameters_match'] and contract['seed']==0


@pytest.mark.parametrize('physical',[0,1])
def test_physical_gpu_maps_once_without_initializing_cuda(tmp_path,physical):
    from scripts.run_p5_19_paired import execution_device
    args=parser().parse_args(['--dataset','THEIA_E3','--physical-gpu-id',str(physical),'--output-root',str(tmp_path)])
    with patch.dict(os.environ,dict(GPU_EXECUTION_AUTHORIZATION='1',CUDA_VISIBLE_DEVICES=str(physical))),patch('torch.cuda.init',side_effect=AssertionError('no CUDA')):
        assert str(execution_device(args))=='cuda:0'


def test_gpu_launcher_busy_refusal_never_invokes_interpreter(tmp_path):
    fake=tmp_path/'bin';fake.mkdir()
    smi=fake/'nvidia-smi';smi.write_text('#!/usr/bin/env bash\nprintf "123456\\n"\n');smi.chmod(0o755)
    launcher=ROOT/'scripts/launch_p5_19_paired_training.sh'
    result=subprocess.run(['bash',str(launcher),'--dataset','THEIA_E3','--physical-gpu-id','0','--output-root',str(tmp_path/'busy')],
        env=dict(os.environ,GPU_EXECUTION_AUTHORIZATION='1',PATH=str(fake)+':'+os.environ['PATH'],P519_PYTHON='/bin/true'),capture_output=True,text=True)
    assert result.returncode!=0 and 'GPU busy' in result.stderr
    assert not (tmp_path/'busy').exists()


@pytest.mark.parametrize('physical',[0,1])
def test_gpu_launcher_exports_environment_to_detached_child_without_cuda(tmp_path,physical):
    fake=tmp_path/'bin';fake.mkdir()
    smi=fake/'nvidia-smi'
    smi.write_text('#!/usr/bin/env bash\ncase "$*" in\n*query-compute-apps*) ;;\n*memory.free*) printf "24564\\n" ;;\n*) printf "fake GPU metadata\\n" ;;\nesac\n')
    smi.chmod(0o755)
    interpreter=tmp_path/'fake_python'
    interpreter.write_text('#!/usr/bin/env bash\nprintf "VISIBLE=%s AUTH=%s OMP=%s CUBLAS=%s\\n" "$CUDA_VISIBLE_DEVICES" "$GPU_EXECUTION_AUTHORIZATION" "$OMP_NUM_THREADS" "$CUBLAS_WORKSPACE_CONFIG"\n')
    interpreter.chmod(0o755)
    out=tmp_path/'out'
    subprocess.run(['bash',str(ROOT/'scripts/launch_p5_19_paired_training.sh'),'--dataset','THEIA_E3',
                    '--physical-gpu-id',str(physical),'--output-root',str(out)],
        env=dict(os.environ,GPU_EXECUTION_AUTHORIZATION='1',PATH=str(fake)+':'+os.environ['PATH'],
                 P519_PYTHON=str(interpreter)),check=True,capture_output=True)
    target=out/'THEIA_E3/launcher'
    for _ in range(100):
        if (target/'exit_code').exists():break
        sleep(.02)
    assert (target/'exit_code').read_text().strip()=='0'
    assert (target/'finished_at').exists()
    assert (target/'training.log').read_text().strip()==f'VISIBLE={physical} AUTH=1 OMP=1 CUBLAS=:4096:8'


@pytest.mark.parametrize('key,value',[('beta',.2),('temperature',.3),('k_train',2),('k_eval',1)])
def test_frozen_hyperparameter_drift_rejected(tmp_path,key,value):
    from mstc.paired_experiment import validate_config
    cfg=config_for('THEIA_E3',tmp_path,'B',6);setattr(cfg.rcd,key,value)
    with pytest.raises(ValueError,match='hyperparameters'):validate_config(cfg,'B')


def test_completed_epoch_resume_reproduces_next_epoch_exactly(paired_cache,tmp_path):
    root=paired_cache();source=PairedWindowSource('THEIA_E3',root);nodes=source.nodes();device=torch.device('cpu')
    full=tmp_path/'full';full.mkdir()
    cfg=config_for('THEIA_E3',full/'B','B',2)
    contract=paired_contract(source,full,2,0,device,nodes)
    baseline=train_model(source,full,'B',cfg,device,nodes,contract,lambda **kw:None)
    interrupted=tmp_path/'interrupted';interrupted.mkdir()
    def interrupt(**values):
        if values.get('stage')=='SELECT_CHECKPOINT' and values['epoch']==1:
            raise RuntimeError('simulated interruption after complete epoch')
    with pytest.raises(RuntimeError,match='simulated'):
        train_model(source,interrupted,'B',cfg,device,nodes,contract,interrupt)
    resumed=tmp_path/'resumed';resumed.mkdir()
    receipt=train_model(source,resumed,'B',cfg,device,nodes,contract,lambda **kw:None,interrupted)
    a=torch.load(baseline['epochs'][-1]['checkpoint']['path'],weights_only=False)
    b=torch.load(receipt['epochs'][-1]['checkpoint']['path'],weights_only=False)
    assert all(torch.equal(v,b['model_state_dict'][k]) for k,v in a['model_state_dict'].items())
    for key,state in a['optimizer_state_dict']['state'].items():
        assert all(torch.equal(v,b['optimizer_state_dict']['state'][key][name]) for name,v in state.items())
    assert receipt['complete'] and receipt['epochs'][0]['checkpoint']['path'].startswith(str(interrupted))
    # A succeeded but B never started: no B receipt is safe to restart in the new run.
    unstarted=tmp_path/'unstarted';unstarted.mkdir()
    missing=tmp_path/'prior_without_B';missing.mkdir()
    restarted=train_model(source,unstarted,'B',cfg,device,nodes,contract,lambda **kw:None,missing)
    c=torch.load(restarted['epochs'][-1]['checkpoint']['path'],weights_only=False)
    assert all(torch.equal(v,c['model_state_dict'][k]) for k,v in a['model_state_dict'].items())


def test_formal_prepare_emits_six_epoch_configs_without_train_or_test(paired_cache,tmp_path):
    args=parser().parse_args(['--dataset','THEIA_E3','--physical-gpu-id','0','--output-root',str(tmp_path/'prepare'),
        '--source-root',str(paired_cache()),'--device','cpu','--mode','prepare'])
    with patch('scripts.run_p5_19_paired.train_model',side_effect=AssertionError('no training')):
        result=run(args)
    assert result['stage']=='PREPARED_NOT_EXECUTED' and not result['test_read'] and not result['gpu_executed']
    out=args.output_root/'THEIA_E3/seed_0'
    contract=json.loads((out/'experiment_contract.json').read_text())
    assert contract['epochs']==6
    for name in ('A','B','C','D'):
        c=json.loads((out/name/'config_resolved.json').read_text())
        assert c['detection']['gnn_training']['num_epochs']==6


def test_normal_cross_split_time_inversion_rejected(paired_cache):
    root=paired_cache();source=PairedWindowSource('THEIA_E3',root)
    raw=torch.load(source.paths['val'][0],weights_only=False);raw.t[:]=0
    torch.save(raw,source.paths['val'][0])
    with pytest.raises(ValueError,match='boundary'):PairedWindowSource('THEIA_E3',root)


def test_frozen_profile_changes_rejected_before_test_discovery(paired_cache,tmp_path):
    from mstc.paired_evaluation import verify_frozen
    root=paired_cache();args=args_for(tmp_path,root)
    run(args)
    out=args.output_root/'THEIA_E3/seed_0';frozen=json.loads((out/'frozen_evaluation.json').read_text())
    contract=json.loads((out/'experiment_contract.json').read_text());source=PairedWindowSource('THEIA_E3',root,max_events=96)
    verify_frozen(frozen,out/'frozen',source.identity(),contract)
    for variant in ('threshold','checkpoint','config','names'):
        changed=deepcopy(frozen)
        if variant=='threshold':changed['profiles']['BCD']['thresholds']['C']+=1
        elif variant=='checkpoint':changed['primary_bcd_checkpoint']['sha256']='bad'
        elif variant=='config':changed['profiles']['BCD']['config']['rcd']['beta']=.3
        else:changed['profiles']['BCD']['names']=['B','D','B_type_selected']
        with pytest.raises(ValueError):verify_frozen(changed,out/'frozen',source.identity(),contract)
    assert not source.test_opened


@pytest.mark.parametrize('resume_stage', ['TRAIN', 'VAL'])
def test_m1_safe_boundary_resume_matches_uninterrupted(paired_cache, tmp_path, resume_stage):
    from mstc.nta_experiment import configurations

    source = PairedWindowSource('THEIA_E3', paired_cache())
    _, cfg = configurations('THEIA_E3', tmp_path, 1)
    cfg.detection.gnn_training.encoder.batch_size = 32
    device = torch.device('cpu')
    nodes = source.nodes()
    contract = {'initial_shared_parameters': parameter_digests(build(source, cfg, device, nodes), True)}

    def run_at(label, status=lambda **_: None, stop=lambda: False, resume=None):
        destination = tmp_path / label
        destination.mkdir()
        return train_model(source, destination, 'M1', cfg, device, nodes, contract, status,
                           resume=resume, stop_requested=stop)

    baseline = run_at('baseline')
    checks = iter((False, True))
    stop = (lambda: next(checks)) if resume_stage == 'TRAIN' else (lambda: False)
    expected = 'TRAIN_SAFE_STOP' if resume_stage == 'TRAIN' else 'VAL'

    def interrupt(**values):
        if values.get('stage') == expected:
            raise InterruptedError(expected)

    with pytest.raises(InterruptedError, match=expected):
        run_at('interrupted', interrupt, stop)
    prior = tmp_path / 'interrupted'
    boundary = json.loads((prior/'M1/recovery.json').read_text())
    assert boundary['resume_stage'] == resume_stage
    restored = run_at('restored', resume=prior)
    a, b = (torch.load(r['epochs'][0]['checkpoint']['path'], weights_only=False)
            for r in (baseline, restored))
    assert all(torch.equal(v, b['model_state_dict'][k]) for k, v in a['model_state_dict'].items())
    for key, state in a['optimizer_state_dict']['state'].items():
        assert all(torch.equal(v, b['optimizer_state_dict']['state'][key][name]) for name, v in state.items())
    assert torch.equal(a['torch_cpu_rng_state'], b['torch_cpu_rng_state'])
    for key in ('val_type_ce', 'val_joint_loss', 'train_mean_objective', 'train_mean_node_tail'):
        assert baseline['epochs'][0][key] == restored['epochs'][0][key]


@pytest.mark.parametrize('dataset', ['THEIA_E3', 'THEIA_E5'])
def test_columnar_history_matches_legacy_cross_window_rows(paired_cache, tmp_path, dataset):
    from mstc.nta_experiment import configurations

    source = PairedWindowSource(dataset, paired_cache(dataset))
    _, cfg = configurations(dataset, tmp_path, 1)
    columnar = MappedHistory(source, cfg)
    legacy = MappedHistory(source, cfg)
    legacy._columnar = False
    edge = source.active[1]['global_offset']
    ids = torch.tensor([edge, 0, edge + 1, 0, edge - 1], dtype=torch.long)
    for field in ('src', 'dst', 't', 'msg', 'edge_type', 'x_src', 'x_dst'):
        assert torch.equal(columnar.get_event_values(field, ids), legacy.get_event_values(field, ids))
    assert len(columnar._mapped_windows) == 2

    columnar.mapped_window_limit = 1
    for ids in (torch.tensor([source.active[2]['global_offset']]), torch.tensor([edge])):
        assert torch.equal(columnar.get_event_values('x_src', ids), legacy.get_event_values('x_src', ids))
    assert len(columnar._mapped_windows) == 1
    with pytest.raises(ValueError, match='unavailable'):
        columnar.get_event_values('src', torch.tensor([-1]))
