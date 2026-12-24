import os,sys,time,json,shutil,subprocess,inspect,ctypes,csv,resource
from pathlib import Path
from time import perf_counter as clock
O=Path.cwd()
ds=sys.argv[1]
if shutil.disk_usage('/').free<3*2**30 or shutil.disk_usage('.').free<15*2**30:
 Path('state/eff.pause').write_text(ds);sys.exit(15)
import back as b
os.environ['CUDA_VISIBLE_DEVICES']='0'
sys.path.append(str(O/'scripts/bench_deps'))
import duckdb,numpy as np,torch,front as f
from paper2.schema import compute_stages_cross_os
b.variant='timed C'
f.variant='C'
b.score_dir=None
c=b.cp1
root=c.CACHE_ROOT/ds
model_dir=c.MODELS_ROOT/ds/'s0'
info=c.read_json(model_dir/'train_summary.json')
proto=c.read_json(c.RESOLVED_SPLITS_JSON)['datasets'][ds]['main']
base=c.ORTHRUS_NEXT_ROOT / proto['parquet_dir']
files=[str(base/'event_table'/n) for n in c.read_json(base/'manifest.json')['tables']['event_table']['files']]
cond=' OR '.join(f"(timestamp_rec>{d['start_ns']} AND timestamp_rec<{d['end_ns']})" for d in proto['day_boundaries_et']['test'])
con=duckdb.connect(config={'threads':4,'memory_limit':'16GB','temp_directory':str(O/'tmp'/'spill')})
con.execute('create temp table rel_map(operation varchar, rel tinyint)')
con.executemany('insert into rel_map values (?,?)',[(x,i) for i,x in enumerate(c.REL10_ORDER)]+[('EVENT_FORK',9)])
def read_events():
 ev=con.execute(f"""WITH raw AS (SELECT src_index_id::INTEGER AS src,dst_index_id::INTEGER AS dst,rel,timestamp_rec::BIGINT AS t
 FROM read_parquet(?) JOIN rel_map USING(operation) WHERE ({cond}) AND src_index_id!=dst_index_id)
 SELECT src,dst,rel,min(t) AS t_first,max(t) AS t_last,count(*)::INTEGER AS count FROM raw
 GROUP BY t // {c.WINDOW_NS_15M},src,dst,rel ORDER BY t_first,t_last,src,dst,rel""",[files]).fetchnumpy()
 ev={k:np.ascontiguousarray(v) for k,v in ev.items()}
 ev['src_type']=nt[ev['src']];ev['dst_type']=nt[ev['dst']]
 ev['rel_group'],ev['stage']=compute_stages_cross_os(ev['rel'],ev['src_type'],ev['dst_type'])
 return ev
def background(tag):
 with open('logs/background_'+ds+'.log','a') as log:
  print(time.ctime(),tag,file=log,flush=True)
  for cmd in [['nvidia-smi','-i','0'],['nvidia-smi','pmon','-i','0','-c','1']]:
   subprocess.run(cmd,stdout=log,stderr=log)
background('before')
init=inspect.getsource(b.load_dataset_context)
init=init[:init.index('    with np.load(cdir / "events_test')]+'    test_ev = {k:v[:0] for k,v in val_full.items()}\n'+init[init.index('    val_uniq, _, val_deg_dense'):]
init=init.replace('test_uniq, _, test_deg_dense = be.compute_unique_neighbor_degrees(test_ev["src"], test_ev["dst"], num_nodes)','test_uniq,test_deg_dense=np.empty(0,np.int32),None')
exec(init,vars(b))
ctx=b.load_dataset_context(ds)
nt=ctx['bundle']['node_types']
ntpl=ctx['bundle']['node_tpl_id']
w=np.load(root/'tpl_w2v.npy')
with np.load(root/'node_meta.npz') as z:types=z['tpl_types']
features=np.concatenate([np.eye(3,dtype=np.float32)[types],w],1)
gpu=torch.device('cuda:0')
model=f.RelationMLPFrontend(static_dim=67,num_relations=10,use_history=True,use_interval_feats=False,state_proj_dim=32,hidden1=128,hidden2=64,dropout=.15,hist_drop=.35).to(gpu)
ck=torch.load(model_dir/'best_checkpoint.pt',map_location='cpu',weights_only=False)
model.load_state_dict(ck['model_state_dict']);model.eval()
tpl=torch.from_numpy(features).to(gpu)
lw=torch.tensor(ck['w_pos'],device=gpu).log()
lib=c.get_win_pair_lib_isolated()
ptr=lib.alloc_states(len(nt))
for split in ['train','val']:
 tmp=f._scan_split_into_ram(lib,ptr,root,split,ntpl,w)
 del tmp
# Same pair/history kernel, one closed window per inference call.
src=inspect.getsource(f._scan_split_into_ram)
src=src.replace('_scan_split_into_ram','scan_window').replace('with np.load(cdir / f"events_{sp}.npz") as z:', 'if True:\n        z=cdir')
src=src.replace('    gc.collect()','')
exec(src,vars(f))
class Measurement:
 def __init__(self):
  self.lat=[];self.pairs=0;self.forward=0
 def begin(self):
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  self.start=clock()
  self.ev=read_events()
  self.read=clock()-self.start
  return self.ev
 def window(self,a,z):
  pp=f.scan_window(lib,ptr,{k:v[a:z] for k,v in self.ev.items()},'test',ntpl,w)
  self.pairs+=int(pp['n_pairs'])
  torch.cuda.synchronize()
  t=clock()
  y=f._infer_s2_from_pairs(model,tpl,lw,gpu,pp,eval_batch_size=32768)
  torch.cuda.synchronize()
  self.forward+=clock()-t
  return y
 def end(self,out):
  Path('outputs/alerts_'+ds+'.json').write_text(json.dumps(out['book'].get('C',{})))
  torch.cuda.synchronize()
  self.wall=clock()-self.start
  self.rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
m=Measurement()
b.measure=m
stream=inspect.getsource(b.run_stream_r2c)
i=stream.index('    x_all =');j=stream.index('    tw_cur',i)
stream=stream[:i]+'''    if collect_null_only:
        qp_all=cal_pot.transform(tf.familiarity_edge_score(sc_s,src_s,dst_s,edge_gamma))
    else:
        qp_all=np.empty(n_e,dtype=np.float32)
'''+stream[j:]
stream=stream.replace('            qp_w =','''            if not collect_null_only:
                raw=measure.window(s0,e0)
                qp_all[s0:e0]=cal_pot.transform(tf.familiarity_edge_score(raw,w_src,w_dst,edge_gamma))
            qp_w =''')
stream=stream.replace('            t_w0 =','            if wi and not collect_null_only:measure.lat.append(1000*(perf_counter()-t_w0))\n            t_w0 =').replace('        vc_streamer.close()', '        if not collect_null_only:measure.lat.append(1000*(perf_counter()-t_w0))\n        vc_streamer.close()')
exec(stream,vars(b))
cell=inspect.getsource(b._run_one_cell)
cell=cell.replace('    t_test_end =','    measure.val=val_wall_s\n    test_ev=measure.begin()\n    t_test_end =').replace('    test_wall_s =','    measure.end(test_out)\n    test_wall_s =')
cell=cell.replace('np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)','np.empty(0,np.float32)')
cell=cell.replace('    measure.end(test_out)','    measure.end(test_out)\n    test_uniq=np.unique(np.concatenate([test_ev["src"],test_ev["dst"]]))')
exec(cell,vars(b))
result=b._run_one_cell(ctx,0,{},force=True)
lib.free_states(ptr)
background('after')
anchor=json.loads(Path('state/C_'+ds+'_0.json').read_text())
for k in ('TP','FP','alerts','tiers','alerts_sha256'):
 assert result[k]==anchor[k],(ds,k)
with np.load(root/"events_test.npz") as cached:
 for k,x in m.ev.items():assert np.array_equal(x,cached[k]),k
n=int(m.ev['count'].sum())
def size(p):return sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and not x.name.startswith(('viewc','vb_')))
rec=dict(dataset=ds,seed=0,events=n,intervals=len(m.ev['count']),pairs=m.pairs,windows=len(m.lat),wall_s=m.wall,events_s=n/m.wall,read_agg_s=m.read,gpu_sync_s=m.forward,p50_ms=np.percentile(m.lat,50),p95_ms=np.percentile(m.lat,95),peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,rss_MiB=m.rss,training_s=info['train_wall_sec'],val_fit_s=m.val,params=sum(p.numel() for p in model.parameters()),network_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),checkpoint_bytes=(model_dir/'best_checkpoint.pt').stat().st_size,w2v_bytes=w.nbytes,history_bytes=len(nt)*400,cache_bytes_excl_w2v=size(root)-(root/'tpl_w2v.npy').stat().st_size,TP=result['TP'],FP=result['FP'],sha=result['alerts_sha256'])
Path('outputs/eff_'+ds+'.json').write_text(json.dumps(rec))
print(rec)
