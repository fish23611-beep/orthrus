"""独立B评估：复用冻结RCD校准/评分实现；不训练、不选择TEST阈值。"""
import argparse,csv,json,os,pickle,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from mstc.paired_data import PairedWindowSource,sha256
from mstc.paired_experiment import config_for,write_json,now,select_references
from mstc.experiment_utils import sanitized_config
from mstc import paired_evaluation as pe
from mstc.metrics import compute_classification_metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--audit-dir',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    state=dict(status='RUNNING',pid=os.getpid(),started_at=now(),stage='审计正常数据',test_read=False)
    def status(**d):
        state.update(d,updated_at=now());write_json(out/'status.json',state);print(json.dumps(d,ensure_ascii=False),flush=True)
    status()
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
        torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_device(device)
        run=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/seed_0')
        audit=json.loads((a.audit_dir/'e3_training_audit.json').read_text());assert audit['status']=='PASS' and audit['formal_complete']
        labels_audit=json.loads((a.audit_dir/'e3_label_audit.json').read_text());assert labels_audit['status']=='PASS'
        contract=json.loads((run/'experiment_contract.json').read_text())
        for rel,h in contract['code_sha256'].items():assert sha256(ROOT/rel)==h,rel
        manifest=json.loads((run/'B/training_manifest.json').read_text());assert manifest['complete'] and len(manifest['epochs'])==6
        assert select_references(manifest['epochs'],'B')==manifest['selection']
        ref=manifest['selection']['primary'];assert ref['sha256']=='3577fefcf78fd03ac4e4bd82df3b531f6553e33b4bfe9392b55cea8a507bb92e'
        source=PairedWindowSource('THEIA_E3');assert source.identity()==contract['source_identity']
        cfg=config_for('THEIA_E3',out/'B','B',6);assert sanitized_config(cfg)==contract['resolved']['B']
        write_json(out/'experiment_contract.json',contract)
        write_json(out/'startup_identity.json',dict(git=os.popen('git -C '+str(ROOT)+' rev-parse HEAD').read().strip(),checkpoint=ref,code_sha256=contract['code_sha256'],worker_sha256=sha256(__file__),environment={k:v for k,v in os.environ.items() if k.startswith(('MSTC_','CUDA_','CUBLAS_','OMP_','MKL_','OPENBLAS_'))},node_protocol='B Type-only; normal VAL LOO hierarchical calibration; src+dst top5 mean; q=.999, strict >',event_protocol='辅助端点派生标签；单事件阈值为normal VAL LOO calibrated event q=.999，不参与节点判定'))
        original_score=pe.score_batches
        def progress(*args,**kwargs):
            count=0
            for i,chunk in enumerate(original_score(*args,**kwargs),1):
                count+=len(chunk)
                if i==1 or i%100==0:status(stage='正常VAL评分' if args[3]=='val' else 'TEST评分',split=args[3],batches=i,events=count)
                yield chunk
        pe.score_batches=progress
        nodes=source.nodes();status(stage='重建TRAIN历史并冻结正常VAL校准')
        profile=pe.freeze_profile(source,cfg,device,nodes,ref,out/'frozen/B',['B'])
        with open(profile['calibrator'],'rb') as f:cal=pickle.load(f)
        val_scores=[];val_nodes=pe.TopNodes()
        with (out/'validation_events.csv').open('x',newline='') as f:
            writer=None
            for row in cal.iter_combined(cal.reference,validation=True):
                value=row['score_type_calibrated'];val_scores.append(value);val_nodes.add(row['srcnode'],row['dstnode'],value)
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
        event_threshold=float(np.quantile(val_scores,.999))
        with (out/'validation_nodes.csv').open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['node_id','score']);w.writerows(sorted(val_nodes.scores().items()))
        frozen=dict(stage='FROZEN_EVALUATION',frozen_at=now(),source_identity=source.identity(),profiles={'B':profile},primary_b_checkpoint=ref,contract_sha256=sha256(run/'experiment_contract.json'),test_read=False,event_threshold=event_threshold,event_threshold_source='normal_VAL event LOO q=.999')
        write_json(out/'frozen_evaluation.json',frozen)
        assert sha256(profile['calibrator'])==profile['calibrator_sha256']
        assert sha256(out/'frozen/B/B/node_threshold.json')==profile['threshold_sha256']['B']
        del cal,val_scores,val_nodes
        source.open_test(frozen);status(stage='TEST数据身份',test_read=True)
        inventory=source.inventory();write_json(out/'data_inventory.json',inventory)
        write_json(out/'test_source_sha256.json',{h['path']:sha256(h['path']) for h in source.headers if h['split']=='test'})
        nodes=source.nodes();(out/'evaluation').mkdir()
        status(stage='重建完整TRAIN+VAL历史')
        pe.evaluate_profile(source,cfg,device,nodes,profile,out/'frozen/B',out/'evaluation')
        status(stage='覆盖率与辅助事件指标审计')
        assert sha256(labels_audit['ground_truth_path'])==labels_audit['ground_truth_sha256']
        labels=set(labels_audit['labels']);ys=[];pred=[];scores=[];observed=set();count=0;last=None;node_ids=set()
        with (out/'evaluation/B/event_predictions.csv').open() as f,(out/'evaluation/B/event_endpoint_proxy_predictions.csv').open('x',newline='') as g:
            w=csv.writer(g);w.writerow(['event_index','y_true_endpoint_proxy','y_hat_event_aux','score_calibrated'])
            for row in csv.DictReader(f):
                idx=int(row['event_index']);s=int(row['srcnode']);d=int(row['dstnode']);v=float(row['score_calibrated'])
                assert last is None or idx==last+1;last=idx
                assert np.isfinite(v);y=int(s in labels or d in labels);pr=int(v>event_threshold)
                ys.append(y);pred.append(pr);scores.append(v);w.writerow([idx,y,pr,v]);count+=1;node_ids.update((s,d))
        assert count==inventory['test']['events']
        m=pe.finite_json(compute_classification_metrics(ys,pred,scores));m.update(events=count,positives=sum(ys),negatives=count-sum(ys),threshold=event_threshold,label_policy=labels_audit['event_label_policy'],official_event_ground_truth=False)
        write_json(out/'evaluation/B/event_endpoint_proxy_metrics.json',m)
        rr=list(csv.DictReader((out/'evaluation/B/node_predictions.csv').open()));assert {int(r['node_id']) for r in rr}==node_ids
        nm=json.loads((out/'evaluation/B/metrics.json').read_text());nm['confusion_matrix']=[[nm['tn'],nm['fp']],[nm['fn'],nm['tp']]]
        nm['confusion_matrix_order']='rows=true[0,1],columns=predicted[0,1]';write_json(out/'evaluation/B/metrics.json',nm)
        write_json(out/'coverage.json',dict(status='PASS',expected_test_events=inventory['test']['events'],scored_test_events=count,event_coverage=1.,node_coverage=1.,test_nodes=len(node_ids),ground_truth_total=len(labels),ground_truth_in_test=len(node_ids&labels),ground_truth_outside_test=sorted(labels-node_ids),invalid_scores=0,dropped_events=0,label_audit=labels_audit,node_protocol=frozen['profiles']['B']['thresholds'],event_label_caveat=labels_audit['event_label_policy'],test_status='EXPLORATORY_CONDITIONAL'))
        hashes={str(q.relative_to(out)):sha256(q) for q in out.rglob('*') if q.is_file() and q.name not in ('status.json','result_sha256.json')}
        write_json(out/'result_sha256.json',hashes)
        status(status='COMPLETED',stage='正式检测评估完成',finished_at=now(),node_metrics=nm,event_endpoint_proxy_metrics=m)
    except BaseException as e:
        status(status='BLOCKED',error=repr(e),finished_at=now());raise

if __name__=='__main__':main()
