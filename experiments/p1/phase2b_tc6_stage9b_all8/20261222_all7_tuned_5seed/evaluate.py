from protocol import *
import numpy as np
import stage9b_eval_and_adp as e
original=e.rank_report
def capture(*a,**kw):
 global detail
 detail=original(*a,**kw)
 return detail
e.rank_report=capture
def restricted(t,sc,pred,missing):
 # Drop the excluded positives from the universe; keep all benign nodes.
 keep=np.array([u not in missing for u in t['uuids']])
 pos=np.cumsum(keep)-1
 y=t['gt_mask'][keep]
 attacks={int(pos[i]):a for i,a in t['pos_to_attacks'].items() if keep[i]}
 z=e.compute_pidsmaker_adp_exact(sc[keep],y,attacks,t['n_scenarios'])
 tp=len(pred & (t['gt_uuids']-missing))
 fp=len((pred&t['eval_uuids'])-t['gt_uuids'])
 return dict(TP=tp,FP=fp,GT=int(y.sum()),N=len(y),MCC=e.scalar_mcc(tp,fp,len(y),int(y.sum())),**z)
def post_export(x):
 c=D/'cells'/x['cell_id']
 assert x['source']!='reused_b1_identical'
 m,d,s=x['method'],x['dataset'],x['seed']
 f=c/'node_preds.npz'
 if m in ('FLASH','THREATRACE'):
  with np.load(f) as a:b=dict(a)
  threshold=float(np.max(b['val_anomaly_score']))
  assert math.isfinite(threshold)
  b['pred_pm6_original']=b['pred_binary']
  b['threshold_pm6_original']=b['threshold_native']
  b.update(pred_binary=(b['anomaly_score']>threshold).astype('int8'),threshold_native=np.array([threshold]),threshold_method=np.array(['max_benign_val_node_score']))
  tmp=f.with_suffix('.tmp.npz')
  np.savez_compressed(tmp,**b)
  tmp.replace(f)
  del b
def evaluate(x,c):
 m,d,s=x['method'],x['dataset'],x['seed']
 f=c/'node_preds.npz'
 z=e.evaluate_export_npz(dataset=d,baseline=m,seed=s,export_npz=f,protocol_note=x['source']+' strict manifest; '+x['threshold_policy'])
 for k in (20,50,100):
  z['tp'+str(k)]=float(detail['tp'+str(k)])
  z['tie'+str(k)]=int(detail['tie'+str(k)])
 t=e.load_dataset_truth(d)
 if d=='CADETS_E3':
  with np.load(f) as a:
   u=a['node_uuid'];v=a['anomaly_score'];p=a['pred_binary'].astype(bool)
  z['missing_gt']=sorted(t['gt_uuids']-set(u.tolist()))
  if m=='ORTHRUS':
   import csv
   missing={r['uuid'] for r in csv.DictReader(open(P/'cadets_e3_missing_gt_trace.csv'))}
   z['common68']=restricted(t,e.align_uuid_scores_to_universe(u,v,t)[0],set(u[p]),missing)
 save(D/'cells'/x['cell_id']/'unified_eval.json',z)
 if x['source']=='reused_b1_identical':
  import csv
  old=next(r for r in csv.DictReader(open(A/'all8_5seed_cells.csv')) if (r['method'],r['dataset'],int(r['seed']))==(m,d,s))
  for k in ('TP','FP','MCC','adp_pidsmaker','adp_tie_safe','ap_full'):
   assert abs(float(old[k])-z[k])<1.1e-6,(k,old[k],z[k])
 print('evaluated',x['cell_id'],z['MCC'],flush=True)
if __name__=='__main__':
 if '--reuse' in sys.argv:
  for x in read(D/'dispatch.json'):
   if x['source']=='reused_b1_identical':
    a=read(D/'cells'/x['cell_id']/'STATUS.json')
    evaluate(x,Path(a['path']))
 else:
  c=Path(sys.argv[sys.argv.index('--export-npz')+1]).parent
  x=next(x for x in read(D/'dispatch.json') if x['cell_id']==c.name)
  post_export(x)
  evaluate(x,c)
