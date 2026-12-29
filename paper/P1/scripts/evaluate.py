"""Rebuild frozen alert queues and score them against the TC6 evaluation universe."""
import csv, json, sys, os, statistics as st
from collections import Counter
from pathlib import Path
root = Path(__file__).resolve().parents[3]
r = root/'experiments/paper2_recon'
data = root/'paper/P1/results'
os.environ.setdefault('CAUSALITE_DATA',str(data))
sys.path.insert(0,str(r/'causalite_p1_final/code'))
import p1_common as pc
sys.path.insert(0,str(r/'thesis_trans_22'))
from ch3_union_adp_v22 import compute_online_queue_adp_exact

rows = pc.read_csv(r/'thesis_trans_23/ch3_ablation.csv')
review = data/'causalite_p1_final/review/out'
results = {}
queues, scores = [], []
for method, label in [('C','Base-C'),('11_k8','CausaLite')]:
    runs = [x for x in rows if x['method']==method]
    assert len({(x['dataset'],x['seed']) for x in runs})==len(runs)==30
    for row in runs:
        ds, sd = row['dataset'], int(row['seed'])
        truth = json.loads((data/f'truth/truth_{ds}.json').read_text())
        gt = truth['positive']
        eligible = set(truth["eligible_candidates"])
        if method=='C':
            alerts, conf = pc.load_base_c_cell(ds,sd,eligible)
            src = dict.fromkeys(alerts,'C')
        else:
            alerts, conf, src = pc.load_11k8_cell(ds,sd,eligible)
        uuids=sorted(eligible)
        nscen=json.loads((data/f'causalite_p1_final/cache/truth_{ds}.json').read_text())['n_scenarios']
        qtruth=dict(n_scenarios=nscen,uuid_to_pos={u:i for i,u in enumerate(uuids)},
                    gt_mask=[u in gt for u in uuids],
                    pos_to_attacks={i:[j for j in range(nscen) if gt.get(u,0)&(1<<j)]
                                    for i,u in enumerate(uuids)})
        q0=compute_online_queue_adp_exact([(u,conf[u],0) for u in alerts],qtruth)
        assert abs(q0-float(row['adp_online_queue_q0']))<1e-6
        mask = tp = 0
        for rank,u in enumerate(sorted(alerts,key=lambda u:(-conf[u],u)),1):
            tp += int(u in gt)
            mask |= gt.get(u,0)
            queues.append(dict(model=label,dataset=ds,seed=sd,rank=rank,uuid=u,
                               score=conf[u],emit_ns=alerts[u],source=src[u],positive=int(u in gt)))
        fp,fn = len(alerts)-tp,len(gt)-tp
        tn = truth['N']-tp-fp-fn
        metrics = dict(TP=tp,FP=fp,FN=fn,TN=tn,n_scenarios_detected=mask.bit_count())
        assert all(v==int(row[k]) for k,v in metrics.items()), (ds,sd,metrics,row)
        scores.append(dict(model=label,dataset=ds,seed=sd,ADP_Q0=q0,**metrics,
                           F1=2*tp/(2*tp+fp+fn),MCC=pc.scalar_mcc(tp,fp,truth['N'],len(gt))))
    block = scores[-30:]
    total = {k:sum(x[k] for x in block) for k in metrics}
    a,b,c,d = [total[k] for k in ('TP','FP','FN','TN')]
    results[label] = dict(**total,alerts=a+b,P=a/(a+b),R=a/(a+c),F1=2*a/(2*a+b+c),
        MCC=pc.scalar_mcc(a,b,a+b+c+d,a+c),macro_F1=st.mean(x['F1'] for x in block),
        macro_MCC=st.mean(x['MCC'] for x in block),
        ADP_Q0=st.mean(x['ADP_Q0'] for x in block),
        ADP_Combo=st.mean(float(x['adp_fixed_bg_pidsmaker']) for x in runs))
    top=[x for x in queues if x['model']==label and x['rank']<=50]
    results[label]['Top50']=[len(top),sum(x['positive'] for x in top)]
for mode in ['expected','stored']:
    results[mode]=[(x['coverage'],x['K'],int(x['checked'])/5) for x in pc.read_csv(review/'inverse.csv')
        if x['method']=='11_k8' and x['track']=='queue_offline' and x['mode']==mode and x['goal'] in ('48','54')]
for p in (root/'experiments/p1/phase2b_tc6_stage9b_all8').glob('*/*cells.csv'):
    ext=[x for x in pc.read_csv(p) if x["method"].removesuffix("_UNIFIED") in "THREATRACE NODLINK MAGIC FLASH KAIROS ORTHRUS VELOX".split()]
    results[p.name]=[Counter(x['source'] for x in ext),Counter(x['method'] for x in ext)]
eff=[x for x in pc.read_csv(pc.TABLES_DIR/'p1_efficiency.csv') if x['method']=='11_k8']
results['efficiency']={k:op(float(x[k.split(':')[0]]) for x in eff) for k,op in
    [('params_total:min',min),('params_total:max',max),('test_raw_events',sum),('total_e2e_sec',sum),('peak_vram_alloc_mb',max)]}
pc.write_csv(data/'queues.csv',queues)
pc.write_csv(data/'per_seed.csv',scores)
print(json.dumps(results,indent=2))
