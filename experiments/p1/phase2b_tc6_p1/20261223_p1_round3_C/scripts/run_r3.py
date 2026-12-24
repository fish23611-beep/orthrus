import sys,os,json,shutil,csv,subprocess,time
from pathlib import Path
O=Path.cwd()
line=sys.argv[1]
rows=list(csv.DictReader(open(next(O.parent.glob('*round2c*/r2c_cells.csv')))))
C={(x['dataset'],int(x['seed'])):x for x in rows if x['config']=='C'}
dslist=list(dict.fromkeys(d for d,s in C))
vs=['Edge Gamma','Node Gamma','M1b','Tier-2','Direct-D1','Prop-D1','H-floor','Both Gamma','Both D1']
jobs=[(v,d,s) for d in dslist for s in range(5) for v in ['C']+vs] if line=='cpu' else [(v,d,s) for group in [['A6'],['A1','A2','A3','A4','A5']] for s in range(5) for d in dslist for v in group]
def disk(*a):
 f=[shutil.disk_usage(x).free/2**30 for x in ['/','.']]
 if f[0]<3 or f[1]<15:
  Path('state/'+line+'.pause').write_text(str((sys.argv,f)))
  raise SystemExit('DISK PAUSE '+str(f))
if len(sys.argv)==2:
 for i,(v,d,s) in enumerate(jobs):
  tag=f'{v}_{d}_{s}'
  if Path('state/'+tag+'.json').exists():continue
  disk()
  print(time.ctime(),i+1,len(jobs),tag,flush=True)
  subprocess.run([sys.executable,'-u',__file__,line,v,d,str(s)],check=True)
 print('DONE',line)
else:
 v,d,s=sys.argv[2:];s=int(s);tag=f'{v}_{d}_{s}'
 disk()
 import back as b
 import gc
 start=jobs.index((v,d,s))
 first_ds=d
 first_seed=s
 first_variant=v
 ctx=None
 for j in range(start,len(jobs)):
  v,d,s=jobs[j]
  if line=='cpu' and d!=first_ds:break
  if line=='gpu' and (s!=first_seed or (first_variant!='A6' and d!=first_ds)):break
  tag=f'{v}_{d}_{s}'
  if Path('state/'+tag+'.json').exists():continue
  if j!=start:print(time.ctime(),j+1,len(jobs),tag,flush=True)
  sys.argv[2:]=[v,d,str(s)]
  disk()
  b.variant=v;b.score_dir=None
  if line=='gpu':
   os.environ["CUDA_VISIBLE_DEVICES"]="0"
   import front as f
   f.variant=v;f.check_disk_or_pause=disk
   b.score_dir=Path('weights')/tag
   f.train_and_export_cell(d,s,out_dir_override=b.score_dir)
   print('FORWARD DONE',tag)
  if ctx is None:ctx=b.load_dataset_context(d)
  m=b._run_one_cell(ctx,s,{},force=True)
  if v=='C':
   for k in ['alerts_sha256','TP','FP','t2_TP','t2_FP']:
    assert str(m[k])==C[d,s][k],(k,m[k],C[d,s][k])
   for k in ['thr','tau','tw','MCC','oracle_mcc']:
    assert abs(float(m[k])-float(C[d,s][k]))<1e-6,(k,m[k],C[d,s][k])
   print('C MATCH',m['alerts_sha256'])
  p=Path('state/'+tag+'.json')
  p.with_suffix('.tmp').write_text(json.dumps(m,default=lambda a:a.item()))
  p.with_suffix('.tmp').replace(p)
  if b.score_dir:
   for x in b.score_dir.glob('*_S2_mean.npy'):x.unlink()
  print('SAVED',tag,m['TP'],m['FP'],m['MCC'])
  if line=='gpu':
   ctx=None
   f.torch.cuda.empty_cache()
  gc.collect()
