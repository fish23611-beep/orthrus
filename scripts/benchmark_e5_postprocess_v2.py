#!/usr/bin/env python3
"""CPU-only saved-result audit. Never scores model events or starts formal TEST."""
import argparse,csv,hashlib,json,math,os,pickle,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
GOLD=Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_optimized_v1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--full',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from mstc.paired_evaluation import TopNodes,node_metrics,finite_json
    from mstc.evaluation_audit import audit_events
    from mstc.inference_calibration import load_inference_calibrator
    from mstc.paired_data import sha256
    from mstc.metrics import compute_classification_metrics
    from mstc.evaluation_runtime import RuntimeProbe
    probe=RuntimeProbe(a.output/'profile');probe.start_monitor();started=time.perf_counter()
    frozen=json.loads((GOLD/'frozen_evaluation.json').read_text());labels=set(json.loads((GOLD/'acceptance/label_audit.json').read_text())['labels']);event_threshold=frozen['event_threshold']
    timings={};limit=200000
    try:
        # Paired same-prefix comparison, same serialization, same independent Top-5.
        for name,fast in [('baseline',False),('positional',True)]:
            target=a.output/name;target.mkdir();input_path=target/'event_predictions.csv'
            t=time.perf_counter()
            if name=='baseline':
                with (GOLD/'evaluation/B/event_predictions.csv').open(newline='') as src,input_path.open('x',newline='') as dst:
                    reader=csv.reader(src);writer=csv.writer(dst);writer.writerow(next(reader))
                    for _,row in zip(range(limit),reader):writer.writerow(row)
            else:input_path.symlink_to(a.output/'baseline/event_predictions.csv')
            prep=time.perf_counter()-t;t=time.perf_counter()
            if fast:
                ys,pred,scores,observed,ag=audit_events(target,count=limit,start=16351122,labels=labels,threshold=event_threshold,top_nodes=TopNodes)
            else:
                ys=[];pred=[];scores=[];observed=set();ag=TopNodes();count=0
                with input_path.open() as f,(target/'event_endpoint_proxy_predictions.csv').open('x',newline='') as g:
                    w=csv.writer(g);w.writerow(['event_index','y_true_endpoint_proxy','y_hat_event_aux','score_calibrated'])
                    for r in csv.DictReader(f):
                        idx=int(r['event_index']);s=int(r['srcnode']);d=int(r['dstnode']);v=float(r['score_calibrated'])
                        assert idx==16351122+count and math.isfinite(v)
                        assert v==float(r['score_type_calibrated']) and r['score_mode']=='type'
                        y=int(s in labels or d in labels);pr=int(v>event_threshold)
                        ys.append(y);pred.append(pr);scores.append(v);w.writerow([idx,y,pr,v]);ag.add(s,d,v);count+=1;observed.update((s,d))
            timings[name]=dict(events=limit,seconds=time.perf_counter()-t,preparation_seconds=prep,endpoint_sha256=sha256(target/'event_endpoint_proxy_predictions.csv'),top5_sha256=hashlib.sha256(json.dumps(sorted(ag.scores().items())).encode()).hexdigest())
            del ys,pred,scores,observed,ag
        assert timings['baseline']['endpoint_sha256']==timings['positional']['endpoint_sha256']
        assert timings['baseline']['top5_sha256']==timings['positional']['top5_sha256']
        (a.output/'paired_report.json').write_text(json.dumps(timings,indent=2));print(json.dumps(timings),flush=True)
        from mstc.inference_calibration import FrozenInferenceCalibrator
        t=time.perf_counter()
        with open(frozen['profiles']['B']['calibrator'],'rb') as handle:original_cal=pickle.load(handle)
        cal_load=time.perf_counter()-t;compact_cal=FrozenInferenceCalibrator(original_cal)
        raw_fields=('event_index','time','srcnode','dstnode','src_type','dst_type','edge_type_index','score_raw','loss_type','score_relation','loss_rcd','relation_valid','candidate_count','loss_joint','cold_start','cold_start_src','cold_start_dst','first_relation','short_history')
        calibration_trials=[]
        for repeat in range(2):
            for name,calibrator in [('baseline',original_cal),('compact_vectorized',compact_cal)]:
                digest=hashlib.sha256();seconds=0.;n=0
                with (a.output/'baseline/event_predictions.csv').open(newline='',buffering=4*1024**2) as handle:
                    reader=csv.DictReader(handle)
                    while True:
                        raw=list(__import__('itertools').islice(reader,512))
                        if not raw:break
                        records=[]
                        for row in raw:
                            record={}
                            for k in raw_fields:
                                value=row[k]
                                if k in ('relation_valid','cold_start','cold_start_src','cold_start_dst','first_relation','short_history'):record[k]=value=='True'
                                elif k in ('event_index','time','srcnode','dstnode','src_type','dst_type','edge_type_index','candidate_count'):record[k]=int(value)
                                else:record[k]=float(value) if value else None
                            records.append(record)
                        tick=time.perf_counter();transformed=list(calibrator.iter_combined(records));seconds+=time.perf_counter()-tick
                        digest.update(json.dumps(transformed,sort_keys=True).encode());n+=len(transformed)
                calibration_trials.append(dict(name=name,repeat=repeat,seconds=seconds,events=n,sha256=digest.hexdigest()))
        assert len({row['sha256'] for row in calibration_trials})==1
        timings['calibration_ablation']=dict(original_pickle_load_seconds=cal_load,trials=calibration_trials)
        (a.output/'paired_report.json').write_text(json.dumps(timings,indent=2))
        del original_cal,compact_cal,calibrator,transformed,records
        import gc;gc.collect()
        if not a.full:return
        from mstc.paired_data import PairedWindowSource
        import subprocess,types
        node_source=PairedWindowSource('THEIA_E5');node_source.open_test(frozen)
        module=types.ModuleType('mstc._old_data_ablation')
        code=subprocess.check_output(['git','show','e998634:src/mstc/paired_data.py'],cwd=ROOT,text=True)
        exec(compile(code,'e998634/paired_data.py','exec'),module.__dict__)
        t=time.perf_counter();old_nodes=module.PairedWindowSource.nodes(node_source);old_seconds=time.perf_counter()-t
        t=time.perf_counter();new_nodes=node_source.nodes();new_seconds=time.perf_counter()-t
        assert __import__('torch').equal(old_nodes,new_nodes)
        timings['node_universe_ablation']=dict(old_seconds=old_seconds,new_seconds=new_seconds,nodes=len(new_nodes),node_ids_sha256=hashlib.sha256(new_nodes.numpy().tobytes()).hexdigest(),exact=True,cache_order='old first, bitmap second; both read same mmap source')
        del node_source,old_nodes,new_nodes
        (a.output/'paired_report.json').write_text(json.dumps(timings,indent=2))
        target=a.output/'full_saved_audit';target.mkdir();(target/'event_predictions.csv').symlink_to(GOLD/'evaluation/B/event_predictions.csv')
        with probe.phase('full_independent_csv_audit',stage='saved_result_audit'):
            ys,pred,scores,observed,ag=audit_events(target,count=14605144,start=16351122,labels=labels,threshold=event_threshold,top_nodes=TopNodes)
        with probe.phase('full_node_scores_ranks_metrics',stage='saved_result_audit'):
            ns=ag.scores();rows=list(csv.DictReader((GOLD/'evaluation/B/node_predictions.csv').open()))
            assert {int(r['node_id']) for r in rows}==observed
            rr=[]
            for row in rows:
                nid=int(row['node_id']);assert float(row['score'])==ns[nid]
                assert int(row['y_hat'])==int(ns[nid]>frozen['profiles']['B']['thresholds']['B'])
                rr.append(dict(node_id=nid,score=ns[nid],y_hat=int(row['y_hat']),y_true=int(row['y_true'])))
            metrics=node_metrics(rr);original=json.loads((GOLD/'evaluation/B/metrics.json').read_text());assert all(original[k]==v for k,v in metrics.items())
            assert [r['node_id'] for r in sorted(rr,key=lambda r:(-r['score'],r['node_id']))]==[int(r['node_id']) for r in sorted(rows,key=lambda r:(-float(r['score']),int(r['node_id'])))]
        with probe.phase('full_endpoint_metrics',stage='saved_result_audit'):
            em=finite_json(compute_classification_metrics(ys,pred,scores));old=json.loads((GOLD/'evaluation/B/event_endpoint_proxy_metrics.json').read_text());assert all(old[k]==v for k,v in em.items())
        with probe.phase('endpoint_sha256',stage='saved_result_audit'):
            endpoint_sha=sha256(target/'event_endpoint_proxy_predictions.csv');assert endpoint_sha==sha256(GOLD/'evaluation/B/event_endpoint_proxy_predictions.csv')
        del ys,pred,scores,ag,rr,rows,ns
        # TEST calibration equivalence for every saved event, preserving all exported fields.
        with probe.phase('compact_calibrator_load',stage='calibration_equivalence'):cal=load_inference_calibrator(frozen['profiles']['B']['calibrator'])
        calibrated_fields=('score_type_calibrated','score_relation_calibrated','relation_calibration_valid','calibration_level','relation_calibration_level','score_relation_imputed','score_fusion')
        n=0;calibration_agg=TopNodes()
        from mstc.paired_evaluation import Diagnostics,write_json
        diagnostics=Diagnostics()
        with probe.phase('all_event_calibration_equivalence',stage='calibration_equivalence'),(GOLD/'evaluation/B/event_predictions.csv').open(newline='',buffering=4*1024**2) as handle:
            reader=csv.DictReader(handle)
            while True:
                raw=list(__import__('itertools').islice(reader,512))
                if not raw:break
                records=[]
                for row in raw:
                    r={k:int(row[k]) for k in ('event_index','srcnode','dstnode','src_type','dst_type','edge_type_index','candidate_count')}
                    r.update(loss_type=float(row['loss_type']),score_relation=float(row['score_relation']) if row['score_relation'] else None,relation_valid=row['relation_valid']=='True',cold_start_src=row['cold_start_src']=='True',cold_start_dst=row['cold_start_dst']=='True',first_relation=row['first_relation']=='True');records.append(r)
                for record,expected in zip(cal.iter_combined(records),raw):
                    for k in calibrated_fields:
                        assert ('' if record[k] is None else str(record[k]))==expected[k],(n,k,record[k],expected[k])
                    diagnostics.add(record);calibration_agg.add(record['srcnode'],record['dstnode'],record['score_type_calibrated'])
                    n+=1
                if n%512000==0:print(json.dumps(dict(stage='calibration_exact',events=n)),flush=True)
        with probe.phase('full_node_csv_and_diagnostics_equivalence',stage='saved_result_audit'):
            ns=calibration_agg.scores();supported=diagnostics.relation_nodes.scores();threshold=frozen['profiles']['B']['thresholds']['B']
            rr=[dict(node_id=n,score=s,y_hat=int(s>threshold),y_true=int(n in labels),relation_valid_only_score=supported.get(n),relation_evidence=n in diagnostics.valid_nodes,imputation_participated=n in diagnostics.missing_nodes,cold_start=n in diagnostics.cold_nodes) for n,s in sorted(ns.items())]
            with (target/'node_predictions.csv').open('x',newline='',encoding='utf-8',buffering=4*1024**2) as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rr[0]));writer.writeheader();writer.writerows(rr)
            node_csv_sha=sha256(target/'node_predictions.csv');assert node_csv_sha==sha256(GOLD/'evaluation/B/node_predictions.csv')
            diag=dict(diagnostics.summary({'B':rr}),rcd_applicable=True)
            assert diag==json.loads((GOLD/'evaluation/diagnostics_B.json').read_text())
            write_json(target/'diagnostics_B.json',diag)
            assert sha256(target/'diagnostics_B.json')==sha256(GOLD/'evaluation/diagnostics_B.json')
        report=dict(status='PASS',mode='saved-result CPU audit only; no model scoring',all_event_calibration_exact=n,node_csv_sha256_exact=node_csv_sha,diagnostics_json_exact=True,all_node_scores_ranks_metrics_exact=True,endpoint_csv_sha256_exact=endpoint_sha,paired=timings,timings=dict(probe.totals),seconds=time.perf_counter()-started)
        (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:probe.close()

if __name__=='__main__':main()
