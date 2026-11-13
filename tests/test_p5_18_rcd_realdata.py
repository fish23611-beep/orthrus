"""P5-18：有界真实格式接入、候选观察/预热等价及独立 smoke 安全范围。"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch_geometric.data import TemporalData

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from mstc.rcd_realdata import NormalWindowSource,SelectedHistoryData,IndexedHistoryStore,configuration,event_batch
from mstc.rcd_sampler import RelationCandidateSampler
from mstc.history_store import HistoryStore
from mstc.rcd_diagnostics import candidate_distribution,relation_abstention
from scripts.smoke_mstc_rcd_cpu import synthetic_data
from scripts.smoke_mstc_rcd_gpu import parser,run,warm_history
from mstc.time_gap import TimeGapStatistics
from factory import build_model


@pytest.fixture(autouse=True)
def cpu_only():
    previous=torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.use_deterministic_algorithms(previous)


@pytest.fixture
def cache(tmp_path):
    def make(dataset):
        root=tmp_path/dataset
        directory=root/f'edge_featurization/{dataset}/embed_edges/frozen/edge_embeds'
        data=synthetic_data(96)
        def raw(part,shift=0):
            ts=torch.nn.functional.one_hot(part.src_type,3).float()
            td=torch.nn.functional.one_hot(part.dst_type,3).float()
            xs=torch.zeros(part.num_events,128);xd=torch.zeros_like(xs)
            xs[:,:3],xd[:,:3]=part.x_src,part.x_dst
            return TemporalData(src=part.src,dst=part.dst,t=part.t+shift,
                                msg=torch.cat((ts,xs,part.edge_type,td,xd),-1))
        for split,shift in [('train',0),('val',10000)]:
            (directory/split).mkdir(parents=True)
            for i,(left,right) in enumerate([(0,48),(48,96)]):
                torch.save(raw(data[left:right],shift),directory/split/f'window_{i}.simple')
        # 触碰 TEST 即失败；发现路径和读取均不应涉及此目录。
        (directory/'test').mkdir();(directory/'test/DO_NOT_READ').write_text('禁止 TEST')
        meta=root/f'graph_construction/{dataset}/build_graphs/frozen/metadata'
        meta.mkdir(parents=True)
        train,val=([f'graph_{i}' for i in (2,3,4,5)],['graph_9']) if dataset=='THEIA_E3' else (['graph_8','graph_9','graph_10'],['graph_11'])
        (meta/'dataset_manifest.json').write_text(json.dumps(dict(dataset=dataset,train_files=train,val_files=val,corpus_scope='train_only',word2vec_dim=128)))
        stats=root/f'{dataset}/runs/orthrus/seed_0/metadata'
        stats.mkdir(parents=True)
        TimeGapStatistics().fit([data]).save(stats/'time_statistics.json')
        return root
    return make


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_mmap_adapter_fields_order_ids_and_no_test(cache,tmp_path,dataset):
    root=cache(dataset)
    calls=[];original=torch.load
    def read(path,*args,**kwargs):
        assert '/test/' not in str(path)
        assert kwargs.get('mmap') is True
        calls.append(str(path))
        return original(path,*args,**kwargs)
    with patch('torch.load',side_effect=read):
        source=NormalWindowSource(dataset,root)
        raw=source.prefix('train',55,2)
        val_raw=source.prefix('val',8,1)
    cfg=configuration(dataset,tmp_path/'out')
    adapted=source.adapt(raw,cfg)
    assert adapted.num_events==55 and adapted.x_src.shape==(55,131)
    assert adapted.src_type.eq((adapted.src>=10).long()).all()
    assert torch.equal(adapted.global_event_index,torch.arange(55))
    assert val_raw.global_event_index[0]==96  # 生产 TRAIN 所有源窗口偏移，非已选 55。
    assert bool((adapted.t[1:]>=adapted.t[:-1]).all())
    assert set(adapted.edge_type_index.tolist())=={3,8}
    assert all('test' not in row['split'] for row in source.headers)
    assert len(calls)==7  # 四个头部、两个 TRAIN 正文、一个 VAL 正文。
    with pytest.raises(ValueError,match='TEST'):source.prefix('test',1)


def test_out_of_order_prefix_rejected(cache):
    root=cache('THEIA_E3');source=NormalWindowSource('THEIA_E3',root)
    p=source.paths['train'][1];raw=torch.load(p,weights_only=False)
    raw.t[:]=0;torch.save(raw,p)
    with pytest.raises(ValueError,match='时间顺序'):source.prefix('train',60,2)


def test_semantic_unknown_source_is_not_silent(cache):
    root=cache('THEIA_E3')
    p=next(root.glob('graph_construction/**/dataset_manifest.json'))
    d=json.loads(p.read_text());d['corpus_scope']='unknown';p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='train_only'):NormalWindowSource('THEIA_E3',root)


def test_missing_source_reports_concrete_path(tmp_path):
    with pytest.raises(FileNotFoundError,match='edge_featurization/THEIA_E5'):
        NormalWindowSource('THEIA_E5',tmp_path/'missing')


def test_sparse_history_exactly_matches_dense_global_node_semantics():
    nodes=torch.tensor([7,99,10001])
    sparse=IndexedHistoryStore(nodes,4)
    dense=HistoryStore(10002,4)
    src=torch.tensor([7,99,7]);dst=torch.tensor([99,10001,10001]);ids=torch.tensor([1,2,3])
    for store in (dense,sparse):
        store.insert(src,dst,ids,torch.tensor([1,2,3]),torch.zeros(3,dtype=torch.int8))
    a,b=dense.query(nodes,torch.tensor([4,4,4])),sparse.query(nodes,torch.tensor([4,4,4]))
    assert a.keys()==b.keys()
    for k in a:assert torch.equal(a[k],b[k]),k
    state=deepcopy(sparse.state_dict());sparse.reset_state();sparse.load_state_dict(state)
    for k,v in sparse.query(nodes,torch.tensor([4,4,4])).items():assert torch.equal(v,b[k])
    assert sparse.inner.num_nodes==3


def test_observe_warmup_preserves_all_candidates_and_global_rng():
    data=synthetic_data(72);a=RelationCandidateSampler(3);b=RelationCandidateSampler(3)
    rng=torch.get_rng_state().clone()
    for i in range(0,24,4):
        a.sample_batch(event_batch(data,i,i+4),4)
        b.observe_batch(event_batch(data,i,i+4))
    assert torch.equal(rng,torch.get_rng_state())
    observed=[]
    c1=a.sample_batch(event_batch(data,24,48),4)
    c2=b.sample_batch(event_batch(data,24,48),4,observer=observed.append)
    assert torch.equal(c1.edge_index,c2.edge_index) and torch.equal(c1.mask,c2.mask)
    assert len(observed)==24 and all(r['type_matches']==r['candidate_count']==r['role_matches'] for r in observed)
    assert a.last_key==b.last_key
    for n in a.nodes:assert a.nodes[n]['count']==b.nodes[n]['count']


def test_observe_only_rejects_future_reordered_replay():
    data=synthetic_data();sampler=RelationCandidateSampler()
    sampler.observe_batch(event_batch(data,8,12))
    with pytest.raises(ValueError,match='reset_state'):sampler.observe_batch(event_batch(data,0,4))


def test_warm_and_cold_diagnostics_same_queries_without_future():
    data=synthetic_data(72)
    warm,wr=candidate_distribution(data,24,24)
    cold,cr=candidate_distribution(data[24:],0,24)
    assert [r['event_id'] for r in wr]==[r['event_id'] for r in cr]
    assert warm['negative_coverage']>=cold['negative_coverage']
    assert warm['type_match_rate']==warm['role_match_rate']==1.
    assert warm['duplicate_count']==warm['positive_collisions']==0
    changed=deepcopy(data);changed.src[48:]=23
    repeat,rr=candidate_distribution(changed,24,24)
    assert [r['candidates'] for r in wr]==[r['candidates'] for r in rr]
    assert warm['categories']['new_node']['events']==0
    assert sum(warm['candidate_count_distribution'].values())==24


def test_dense_and_sparse_model_outputs_and_fast_replay_equal(cache,tmp_path):
    dataset='THEIA_E3';root=cache(dataset);source=NormalWindowSource(dataset,root)
    cfg=configuration(dataset,tmp_path/'config')
    cfg.detection.gnn_training.encoder.graph_attention.dropout=0.
    cfg.detection.gnn_training.decoder.predict_edge_type.custom.dropout=0.
    data=source.adapt(source.prefix('train',48),cfg)
    # 稀疏全局节点编号不进入压缩后的采样 RNG。
    data.src+=1000;data.dst+=1000
    full=SelectedHistoryData(data);nodes=torch.unique(torch.cat((data.src,data.dst)))
    stats=TimeGapStatistics.load(source.statistics_path)
    torch.manual_seed(12);dense=build_model(data,torch.device('cpu'),cfg,1024,stats)
    torch.manual_seed(12);sparse=build_model(data,torch.device('cpu'),cfg,1024,stats,history_node_ids=nodes)
    for i in range(0,24,4):dense(event_batch(data,i,i+4),full,inference=True)
    warm_history(sparse,data,24,4)
    a=dense(event_batch(data,24,32),full,inference=True)
    b=sparse(event_batch(data,24,32),full,inference=True)
    for k in ('score_raw','score_relation','relation_valid','candidate_ids'):
        torch.testing.assert_close(a[k],b[k],rtol=0,atol=0,equal_nan=True)


def test_history_sparse_event_id_lookup_and_invalid_request():
    data=synthetic_data();first=data[:4];second=data[8:12]
    full=SelectedHistoryData(first,second)
    assert torch.equal(full.get_event_values('src',torch.tensor([1,9])),data.src[torch.tensor([1,9])])
    with pytest.raises(ValueError):full.get_event_values('src',torch.tensor([7]))
    with pytest.raises(ValueError):full.get_event_values('src',torch.tensor([100]))


def test_abstention_keeps_all_nodes_and_is_not_zero_imputation():
    refs=[dict(srcnode=1,dstnode=2,relation_calibration_valid=True,score_relation_calibrated=1.)]
    query=[dict(srcnode=3,dstnode=4,relation_calibration_valid=False,score_relation_calibrated=None),*refs]
    result=relation_abstention(refs,query)
    rows={r['node_id']:r for r in result['query_nodes']}
    assert set(rows)=={1,2,3,4}
    assert rows[3]['score'] is None and rows[3]['prediction'] is None
    assert result['query_node_coverage']==.5
    assert query[0]['score_relation_calibrated'] is None


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
@pytest.mark.parametrize('with_val',[False,True])
def test_gpu_entry_cpu_mode_full_normal_only(cache,tmp_path,dataset,with_val):
    root=cache(dataset)
    argv=['--dataset',dataset,'--source-root',str(root),'--device','cpu',
          '--max-windows','2','--max-batches','2','--batch-size','8','--warmup-events','24',
          '--output',str(tmp_path/f'{dataset}_smoke')]
    if with_val:argv.append('--score-val')
    args=parser().parse_args(argv)
    with patch('torch.cuda.init',side_effect=AssertionError('CPU 不得初始化 CUDA')):
        result=run(args)
    assert result['status']=='PASS' and not result['gpu_executed'] and not result['test_read']
    assert result['train_events_updated']<=16 and result['trained_batches']<=2
    assert result['checkpoint_restore']=='PASS'
    assert result['checkpoint_epoch']==0 and result['is_smoke'] and not result['full_epoch_executed']
    assert result['warmup_timing']['events']==24
    if with_val:
        assert result['scoring']['node_count']>0
        assert (args.output/'scores/relation_abstention_diagnostic.json').is_file()
    else:
        assert 'scoring' not in result and result['loaded_val_events']==0
        assert all(row['split']=='train' for row in result['source']['reads'])
    with pytest.raises(FileExistsError):run(args)


def test_smoke_defaults_bounded_and_not_full_pipeline():
    args=parser().parse_args(['--dataset','THEIA_E3','--output','/tmp/not-executed'])
    assert args.max_windows==2 and args.max_batches==8 and args.seed==0
    assert args.device=='cuda' and not args.score_val
    source=(ROOT/'scripts/smoke_mstc_rcd_gpu.py').read_text()
    assert 'orthrus.main(' not in source and 'load_all_datasets(' not in source
    assert "source.prefix('test'" not in source


def test_ab_dataset_features_and_budget_are_identical(cache,tmp_path):
    source=NormalWindowSource('THEIA_E3',cache('THEIA_E3'))
    b=configuration('THEIA_E3',tmp_path/'B')
    from scripts.smoke_mstc_rcd_cpu import configuration as paired
    a=paired(tmp_path/'A','control',small=False)
    assert a.detection.gnn_training.encoder.context==b.detection.gnn_training.encoder.context
    a.detection.gnn_training.encoder.graph_attention.dropout=b.detection.gnn_training.encoder.graph_attention.dropout
    a.detection.gnn_training.encoder.batch_size=b.detection.gnn_training.encoder.batch_size
    assert a.detection.gnn_training.num_epochs==b.detection.gnn_training.num_epochs
    raw=source.prefix('train',32)
    da,db=source.adapt(deepcopy(raw),a),source.adapt(deepcopy(raw),b)
    for field in ('src','dst','t','edge_type','x_src','x_dst','global_event_index'):
        assert torch.equal(getattr(da,field),getattr(db,field))


def test_launcher_background_failure_saves_actual_returncode_without_cuda(tmp_path):
    script=ROOT/'scripts/launch_mstc_rcd_gpu_smoke.sh'
    subprocess.run(['bash','-n',str(script)],check=True)
    # 用 /bin/false 替换解释器，仅验证包装器，绝不进入 CUDA/Python smoke。
    output=tmp_path/'background'
    env=dict(os.environ,P518_PYTHON='/bin/false')
    subprocess.run(['bash',str(script),'THEIA_E3','0',str(output)],check=True,env=env,capture_output=True)
    for _ in range(100):
        if (output/'exit_code').exists():break
        sleep(.01)
    assert (output/'exit_code').read_text().strip()=='1'
    assert (output/'pid').is_file() and (output/'smoke.log').is_file()


@pytest.mark.parametrize('dataset',['THEIA_E3','THEIA_E5'])
def test_existing_local_theia_normal_cache_cpu_contract(dataset,tmp_path):
    """明确标记的真实数据集成检查；本机必须实际使用现有正常缓存，绝无合成回退。"""
    from mstc.rcd_realdata import default_root
    root=default_root(dataset)
    if not root.exists():pytest.skip('当前主机没有真实 THEIA 缓存：'+str(root))
    source=NormalWindowSource(dataset,root)
    cfg=configuration(dataset,tmp_path/dataset)
    train=source.adapt(source.prefix('train',256,1),cfg)
    val=source.adapt(source.prefix('val',128,1),cfg)
    assert train.num_events==256 and val.num_events>0
    assert train.t[-1]<val.t[0]
    assert train.x_src.shape[1]==131
    sampler=RelationCandidateSampler(0)
    c=sampler.sample_batch(event_batch(train,0,256),4)
    assert c.mask.any()
    assert source.provenance['corpus_scope']=='train_only'
    assert all('/test/' not in r['path'] for r in source.reads)
    assert all('selected_tensor_sha256' in r for r in source.reads)


def test_negative_node_and_non_onehot_types_are_rejected(cache,tmp_path):
    source=NormalWindowSource('THEIA_E3',cache('THEIA_E3'))
    p=source.paths['train'][0];raw=torch.load(p,weights_only=False);raw.src[0]=-1;torch.save(raw,p)
    with pytest.raises(ValueError,match='不得为负数'):source.prefix('train',4)
    raw.src[0]=10;raw.msg[0,:3]=0;torch.save(raw,p)
    data=source.prefix('train',4)
    with pytest.raises(ValueError,match='one-hot'):source.adapt(data,configuration('THEIA_E3',tmp_path/'out'))


def test_selected_fixed_semantic_attributes_cannot_silently_drift():
    data=synthetic_data();data.x_src[6]+=1  # 相同文件节点再次出现的 src 属性漂移。
    with pytest.raises(ValueError,match='非固定节点属性'):SelectedHistoryData(data)
