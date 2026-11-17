"""Exact arithmetic, CSV serialization and independent full-coverage audit regressions."""
import csv
import io
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
from mstc.rcd_scoring import DualViewCalibrator
from mstc.inference_calibration import FrozenInferenceCalibrator
from mstc.evaluation_audit import PositionalDictWriter,audit_events
from mstc.paired_evaluation import TopNodes


def records(n):
    return [dict(event_index=i,srcnode=i%7,dstnode=i%9,loss_type=(i%13)/7,score_relation=(i%11)/5,src_type=i%3,dst_type=i%2,edge_type_index=i%4,candidate_count=(i%4)+1,relation_valid=i%5!=0) for i in range(n)]

@pytest.mark.parametrize('method',['hierarchical_relation','global_empirical','relation_triplet'])
def test_compact_all_fields_exact_and_original_loo_preserved(method):
    ref=records(1100);cal=DualViewCalibrator(min_triplet_samples=3,min_type_pair_samples=4,method=method).fit(ref)
    before=list(cal.iter_combined(ref,validation=True));view=FrozenInferenceCalibrator(cal)
    query=records(1301);query[0]['loss_type']=1e30;query[1]['score_relation']=None
    old=list(cal.iter_combined(query));new=list(view.iter_combined(iter(query)))
    assert old==new
    for a,b in zip(old,new):
        for k in a:
            if isinstance(a[k],float):assert a[k].hex()==b[k].hex(),k
    assert list(cal.iter_combined(ref,validation=True))==before
    assert view.type_calibrator._fit_events==() and cal.type_calibrator._fit_events
    with pytest.raises(ValueError,match='TEST-only'):list(view.iter_combined(ref,validation=True))


def test_csv_bytes_identical():
    rows=[dict(a=None,b=True,c=1e-30,d='x,"y\\n'),dict(a=-0.,b=False,c=1.1234567890123457,d='汉字')]
    handles=[io.StringIO(newline=''),io.StringIO(newline='')]
    for cls,f in zip((csv.DictWriter,PositionalDictWriter),handles):
        w=cls(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert handles[0].getvalue()==handles[1].getvalue()


def test_independent_audit_self_loop_ties_and_coverage(tmp_path):
    rows=[(10,1,1,3.),(11,1,2,5.),(12,2,3,5.),(13,1,2,4.)]
    with (tmp_path/'event_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['event_index','srcnode','dstnode','score_calibrated','score_type_calibrated','score_mode'])
        w.writerows([list(row)+[row[-1],'type'] for row in rows])
    ys,pr,sc,obs,ag=audit_events(tmp_path,count=4,start=10,labels={2},threshold=4.,top_nodes=TopNodes)
    expected=TopNodes()
    for _,s,d,v in rows:expected.add(s,d,v)
    assert ag.scores()==expected.scores() and obs=={1,2,3}
    assert ys.tolist()==[0,1,1,1] and pr.tolist()==[0,1,1,0]
    assert sc.tolist()==[3.,5.,5.,4.]
    (tmp_path/'event_endpoint_proxy_predictions.csv').unlink()
    with pytest.raises(ValueError,match='incomplete'):audit_events(tmp_path,count=5,start=10,labels={2},threshold=4.,top_nodes=TopNodes)


def test_metric_arrays_exact_to_iterables():
    from mstc.metrics import compute_classification_metrics
    ys=[1,0,1,0,1,0];pr=[0,1,1,0,1,0];scores=[0.,1.,1.,-0.,1e-30,1e30]
    old=compute_classification_metrics(iter(ys),iter(pr),iter(scores))
    new=compute_classification_metrics(np.array(ys,dtype=np.int8),np.array(pr,dtype=np.int8),np.array(scores,dtype=np.float64))
    assert old==new


def test_release_only_static_history():
    from types import SimpleNamespace
    from mstc.evaluation_runtime import release_static_history
    source=SimpleNamespace(raw_cache={'a':object()},_dense_history_parsed=({},dict(bytes=500)),active=[1,2],test_opened=True)
    assert release_static_history(source)==500
    assert source.raw_cache=={} and source.active==[1,2] and source.test_opened
    assert not hasattr(source,'_dense_history_parsed')


def test_profile_wrap_preserves_exceptions_and_method_binding(tmp_path):
    from mstc.evaluation_runtime import RuntimeProbe
    class C:
        def query(self,x):return x+3
    probe=RuntimeProbe(tmp_path/'probe');probe.wrap(C,'query','query')
    assert C().query(2)==5
    with pytest.raises(RuntimeError):
        with probe.phase('failure'):raise RuntimeError('expected')
    probe.close()
    rows=[json.loads(x) for x in (tmp_path/'probe/phases.jsonl').read_text().splitlines()]
    assert rows[-1]['exclusive_seconds']['failure']>=0


def test_entire_evaluator_outputs_byte_identical(tmp_path,monkeypatch):
    """Original e998634 evaluator vs v2: all B/C/D CSV/JSON and diagnostics."""
    import pickle,subprocess,types
    from types import SimpleNamespace
    from mstc import paired_evaluation as new
    from mstc.paired_data import sha256
    old=types.ModuleType('mstc._e998634_evaluation')
    code=subprocess.check_output(['git','show','e998634:src/mstc/paired_evaluation.py'],text=True,cwd=Path(__file__).resolve().parents[1])
    exec(compile(code,'e998634/paired_evaluation.py','exec'),old.__dict__)
    ref=records(1100)
    for row in ref:
        row.update(score_raw=row['loss_type'],loss_rcd=row['score_relation'],cold_start_src=False,cold_start_dst=False,first_relation=False)
    query=records(1301)
    for row in query:
        row.update(score_raw=row['loss_type'],loss_rcd=row['score_relation'],cold_start_src=row['event_index']==0,cold_start_dst=False,first_relation=row['event_index']%3==0)
    cal=DualViewCalibrator(min_triplet_samples=3,min_type_pair_samples=4).fit(ref)
    frozen=tmp_path/'frozen';frozen.mkdir();cal_path=frozen/'cal.pkl'
    with cal_path.open('wb') as f:pickle.dump(cal,f)
    metadata=tmp_path/'metadata';metadata.mkdir()
    with (metadata/'ground_truth_nodes.pkl').open('wb') as f:pickle.dump({1,3},f)
    source=SimpleNamespace(manifest_path=metadata/'dataset_manifest.json')
    profile=dict(checkpoint=dict(sha256='test',path='fixture-only'),calibrator=str(cal_path),calibrator_sha256=sha256(cal_path),names=['B','C','D'],thresholds={'B':1.,'C':1.,'D':1.},threshold_sha256={},config=dict(rcd={}))
    for name in profile['names']:
        (frozen/name).mkdir();p=frozen/name/'node_threshold.json';p.write_text(json.dumps(dict(threshold=1.)));profile['threshold_sha256'][name]=sha256(p)
    for module in (old,new):
        monkeypatch.setattr(module,'check_ref',lambda ref:None)
        monkeypatch.setattr(module,'build',lambda *args:object())
        monkeypatch.setattr(module,'replay',lambda *args:dict(events=1100,seconds=0.))
        monkeypatch.setattr(module,'HistoryCategories',lambda:SimpleNamespace(replay=lambda *args:None))
        monkeypatch.setattr(module,'MappedHistory',lambda *args:None)
        monkeypatch.setattr(module,'score_batches',lambda *args:(query[i:i+512] for i in range(0,len(query),512)))
    monkeypatch.setattr('data_utils.load_training_checkpoint',lambda *args,**kwargs:None)
    dirs=[tmp_path/'old',tmp_path/'new']
    for module,dest in zip((old,new),dirs):
        dest.mkdir();module.evaluate_profile(source,SimpleNamespace(rcd=SimpleNamespace(enabled=True)),None,[],profile,frozen,dest)
    files=sorted(p.relative_to(dirs[0]) for p in dirs[0].rglob('*') if p.is_file())
    assert files==sorted(p.relative_to(dirs[1]) for p in dirs[1].rglob('*') if p.is_file())
    for path in files:assert (dirs[0]/path).read_bytes()==(dirs[1]/path).read_bytes(),path


@pytest.mark.parametrize('values',[[8,2,8,0,100],[2**40,2,8],[0,-1,8],[]])
def test_node_universe_bitmap_and_sparse_fallback_exact(values):
    from mstc.paired_data import PairedWindowSource
    from types import SimpleNamespace
    import torch
    src=torch.tensor(values,dtype=torch.int64);dst=src.flip(0)
    source=object.__new__(PairedWindowSource);source.active=[dict(path='fixture',selected_events=len(src))]
    source._raw=lambda path:SimpleNamespace(src=src,dst=dst)
    assert torch.equal(source.nodes(),torch.unique(torch.cat((src,dst)),sorted=True))


def test_installed_probe_counts_causal_batches_and_clears_active(tmp_path):
    from types import SimpleNamespace
    from mstc import evaluation_runtime as runtime
    probe=runtime.RuntimeProbe(tmp_path/'installed')
    source=SimpleNamespace(rows=lambda *args:None,_open=lambda *args:None,active=[dict(split='test',index=0,global_offset=20),dict(split='test',index=1,global_offset=22)])
    class HistoryCategories:
        def replay(self,*args):return None
    def noop(*args,**kwargs):return None
    sampler=SimpleNamespace(prepare_batch=noop,commit_prepared=noop)
    encoder=SimpleNamespace(neighbor_loader=SimpleNamespace(history_store=SimpleNamespace(query=noop)),commit_history=noop,_prepare_scale=noop,encode_readonly=noop)
    pe=SimpleNamespace(build=lambda *args:SimpleNamespace(candidate_sampler=sampler,encoder=encoder),MappedHistory=noop,replay=noop,HistoryCategories=HistoryCategories,score_batches=lambda *args:iter([[dict(event_index=20)],[dict(event_index=21)],[dict(event_index=22)]]))
    legacy=SimpleNamespace(verify_inputs=noop,check_frozen=noop,training_identity=noop)
    runtime.install(probe,pe,legacy)
    pe.build(source);pe.HistoryCategories().replay(source);assert len(list(pe.score_batches(None,source)))==3
    probe.close();assert runtime._ACTIVE is None
    rows=[json.loads(line) for line in (tmp_path/'installed/phases.jsonl').read_text().splitlines()]
    assert [(r['window'],r['events']) for r in rows if r['kind']=='window']==[(0,2),(1,1)]
