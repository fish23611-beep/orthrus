from evaluate import *
import csv
sys.path.insert(0,str(M/'phase2b_tc6_stage9d/20261221_stage9d_v3'))
import run_9d as r
r._atomic_write_json=lambda *a,**kw:None
d='CADETS_E3'
t=e.load_dataset_truth(d)
missing={a['uuid'] for a in csv.DictReader(open(P/'cadets_e3_missing_gt_trace.csv'))}
assert len(t['gt_uuids']-missing)==68
data=r.load_dataset_unlabeled(d)
perm=np.searchsorted(data['te_active'],t['nids'])
assert np.array_equal(data['te_active'][perm],t['nids'])
rows=[]
for s in range(5):
 sc=r.compute_cell_unlabeled_base(d,s,data)['rank_vecs']['R_activity05'][perm]
 sc[~np.isfinite(sc)]=sc[np.isfinite(sc)].min()-1
 predictions=read(G/'cache/preds'/f'{d}_S{s}.json')['predictions']
 for m in ('M+G4_pair+G3_L','B+G4_pair+G3_L','B+G3_L'):
  pred={k.split(':',1)[1] for k in predictions[m]}
  z=restricted(t,sc,pred,set())
  ref=next(a for a in csv.DictReader(open(A/'all8_5seed_cells.csv')) if (a['method'],a['dataset'],int(a['seed']))==(m,d,s))
  for k in ('TP','FP','MCC','adp_pidsmaker','adp_tie_safe'):
   assert abs(z[k]-float(ref[k]))<2e-6,(m,s,k,z[k],ref[k])
  rows.append(dict(method=m,dataset=d,seed=s,**restricted(t,sc,pred,missing)))
 print('frozen',s,rows[-3]['MCC'])
save(D/'frozen_common68.json',rows)
