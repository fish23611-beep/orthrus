import os,json,hashlib,sys,math,zipfile
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
A=D.parent/'20261221_5baselines_s1_s4'
P=D.parent/'20261222_precheck_tuned_audit'
M=D.parents[1]
G=M/'phase2b_tc6_stage9g/20261221_stage9g_freeze'
E=M/'phase2b_tc6_stage9/20261221_stage9_v1'
sys.path.insert(0,str(E/'scripts'))
methods='MAGIC THREATRACE FLASH ORTHRUS VELOX NODLINK KAIROS'.split()
datasets='CLEARSCOPE_E3 CADETS_E3 THEIA_E3 THEIA_E5 CLEARSCOPE_E5 CADETS_E5'.split()
def read(f):return json.loads(f.read_text())
def save(f,x):
 tmp=f.with_name(f.name+f'.{os.getpid()}.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
 os.replace(tmp,f)
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(h.read()).hexdigest()
plan=read(P/'tuned_rerun_plan.json')['cells']
manifest=read(Path(plan[0]['manifest']))
configs=read(P/'resolved_configs.json')
def flat(c,p=''):
 out={}
 for k,v in c.items():
  if k.startswith('_'):continue
  if isinstance(v,dict):out.update(flat(v,p+k+'.'))
  else:out[p+k]=v
 return out
def verify(x,c):
 import numpy as np,yaml
 m,d,s=x['method'],x['dataset'],x['seed']
 mf=manifest['datasets'][d]
 cfg=flat(yaml.safe_load((c/'run_config.yml').read_text()))
 target=configs[m+'_'+d]['aligned_s0'].copy()
 target.update(x['overrides'])
 target.update({'dataset.'+k:v for k,v in x['splits'].items()})
 target.pop('post_export_threshold',None)
 if d=='CLEARSCOPE_E5':
  assert any('lockwatch' in q for q in cfg['dataset.ground_truth_relative_path'])
  target.pop('dataset.ground_truth_relative_path',None)
 diff={k:(cfg.get(k),v) for k,v in target.items() if cfg.get(k)!=v}
 critical=set(x['overrides'])|{'dataset.'+k for k in x['splits']}|{'training.lr','training.node_hid_dim','training.node_out_dim','dataset.name'}
 if x['source']=='reused_b1_identical':critical=set(target)
 assert not critical.intersection(diff),diff
 z=read(c/'phase_telemetry.json')
 t=z['training']
 n=len(t.get('train_epoch_times_s',[]))
 if m=='THREATRACE':
  assert t['num_submodels']>0
  n=1
 else:assert n==x['num_epochs']==12,(m,n)
 losses={int(k):v for k,v in t.get('val_loss_history',{}).items() if v is not None and math.isfinite(v)}
 ep=min(losses,key=lambda i:(losses[i],i)) if losses else n-1
 ev=read(c/'unified_eval.json')
 assert ep==ev['selected_epoch']==t['selected_epoch']==z['export']['selected_epoch'],(ep,t)
 assert ev['eval_universe']==mf['eval_universe']==sum(ev[k] for k in ('TP','FP','TN','FN'))
 assert ev['n_gt_active']==mf['n_gt_active']==ev['TP']+ev['FN']
 if x['action']!='reuse':assert all(math.isfinite(ev[k]) for k in ('MCC','ap_full','adp_pidsmaker','adp_tie_safe'))
 f=c/'node_preds.npz'
 with zipfile.ZipFile(f) as h:assert h.testzip() is None
 with np.load(f,allow_pickle=False) as a:
  assert (a['method'].item().upper(),a['dataset'].item(),a['seed'].item(),a['selected_epoch'].item())==(m,d,s,ep)
  assert len(a['node_uuid'])==len(a['pred_binary'])==len(a['anomaly_score'])==ev['exported_test_nodes']>0
  assert np.isfinite(a['anomaly_score']).all()
  if m in ('FLASH','THREATRACE'):assert np.array_equal(a['pred_binary'],a['anomaly_score']>a['val_anomaly_score'].max())
 files=['run_config.yml','phase_telemetry.json','node_preds.npz','unified_eval.json','resources.json','applied_splits.json','config_and_threshold.json']
 return dict(status='DONE',cell_id=x['cell_id'],source=x['source'],path=str(c),selection_mode='min_val_loss' if losses else 'last_epoch',selected_epoch=ep,total_epochs=n,configured_epochs=x['num_epochs'],num_submodels=t.get('num_submodels'),config_diff=diff,hashes={k:sha(c/k) for k in files})
def valid(x):
 f=D/'cells'/x['cell_id']/'STATUS.json'
 if not f.exists():return False
 a=read(f)
 return a['status']=='DONE' and a['source']==x['source'] and all((Path(a['path'])/k).is_file() and sha(Path(a['path'])/k)==v for k,v in a['hashes'].items())
def prepare():
 import traceback
 sums={line.split()[1]:line.split()[0] for line in (A/'SHA256SUMS.txt').read_text().splitlines()}
 assert len(plan)==len({x['cell_id'] for x in plan})==210
 for x in plan:
  d=x['dataset'];x['baseline']=x['method'];x['gpu']=int(d!='CADETS_E5')
  assert x['use_tuned']==(d!='CADETS_E5')
  assert all(v==manifest['datasets'][d]['splits'][k] for k,v in x['splits'].items())
  if x['action']!='rerun':
   c=Path(x['existing_score']).parent if x['existing_score'] else A/'cells'/x['cell_id']
   x['source']='reused_b1_identical'
   try:
    assert read(c/'STATUS.json')['status']=='DONE'
    a=verify(x,c)
    if x['action']=='await_b1':
     for k,v in a['hashes'].items():
      key=str((c/k).relative_to(A))
      if key in sums:assert v==sums[key]
     assert str((c/'node_preds.npz').relative_to(A)) in sums
    p=D/'cells'/x['cell_id'];p.mkdir(exist_ok=True)
    save(p/'STATUS.json',a)
    print('reuse',x['cell_id'],a['selected_epoch'],a['total_epochs'])
    continue
   except Exception:
    traceback.print_exc()
    x['reuse_error']=traceback.format_exc()[-700:]
  x['source']='rerun_tuned' if x['use_tuned'] else 'rerun_default_fallback'
 plan.sort(key=lambda x:(methods.index(x['method']),datasets.index(x['dataset']),x['seed']))
 print(Counter((x['gpu'],x['source']) for x in plan))
 save(D/'dispatch.json',plan)
if __name__=='__main__':prepare()
