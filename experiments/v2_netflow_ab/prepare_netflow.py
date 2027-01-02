"""Fetch and verify PIDSMaker V2 CLEARSCOPE partitions."""
import os, sys
from pathlib import Path
import sys, subprocess, os, json, hashlib, zipfile, argparse, shutil
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(description='Build isolated official PIDSMaker ClearScope V2 data from a verified V1 or V2 tree.')
    ap.add_argument('--source',type=Path,help='Directory containing clearscope_e3 and clearscope_e5')
    ap.add_argument('--out',type=Path,default=Path('experiments/v2_netflow_ab/datasets_v2'))
    ap.add_argument('--online',action='store_true',help='Use curl to obtain any missing or mismatching unchanged partitions from official V2')
    ap.add_argument('--check-only',action='store_true',help='Verify an already prepared V2 tree at --out')
    args=ap.parse_args()
    root=args.out.expanduser().resolve()
    if zipfile.is_zipfile(sys.argv[0]):
        archive=zipfile.ZipFile(sys.argv[0]);read=archive.read
    else:
        def read(s):return (Path(__file__).resolve().parent/s).read_bytes()
    config=json.loads(read("files.json"))
    candidates=[args.source] if args.source else [Path(os.environ.get(k,'/missing')) for k in ('TC_DATASETS','PIDSMAKER_DATASETS_DIR')]+[Path('experiments/stage9g/pidsmaker/datasets'),Path('~/.cache/pidsmaker/datasets')]
    sources=[p.expanduser().resolve() for p in candidates if p and p.expanduser().is_dir()]
    if not args.check_only and root in sources:raise SystemExit("Use an output directory separate from your original data.")
    if not args.check_only:root.mkdir(parents=True,exist_ok=True)
    for ds in ('clearscope_e3','clearscope_e5'):
        sub=next((p/ds for p in sources if (p/ds/'manifest.json').is_file()),None)
        net='netflow_node_table/part-00000.parquet'
        if sub:
            field=digest(sub/net) if (sub/net).is_file() else None
            tag='V1' if field==config['v1'][ds] else ('V2' if field==config['sha'][ds+'/'+net] else 'custom/missing')
            print(ds,'source',sub,'netflow',tag,flush=True)
        if not sub and not (args.check_only or args.online):raise SystemExit('Specify --source /path/to/datasets or --online')
        count=0
        for rel,sha in sorted(config['sha'].items(),key=lambda kv:kv[0].endswith('manifest.json')):
            if not rel.startswith(ds+'/'):continue
            name=rel.split('/',1)[1]
            p=root/rel
            if p.resolve()!=p:raise SystemExit('Output must be isolated, found symlink: '+str(p))
            if p.exists():
                if digest(p)!=sha:raise SystemExit('Unexpected file, choose another --out: '+str(p))
            elif args.check_only:raise SystemExit('Missing '+str(p))
            else:
                p.parent.mkdir(parents=True,exist_ok=True)
                tmp=p.with_name(p.name+'.stage.'+str(os.getpid()))
                try:
                    src=sub/name if sub else None
                    if src and src.is_file() and digest(src)==sha:
                        try:subprocess.run(['cp','--reflink=auto','--',str(src),str(tmp)],check=True)
                        except (FileNotFoundError,subprocess.CalledProcessError):shutil.copyfile(src,tmp)
                    elif args.online:
                        subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','-o',str(tmp),'https://huggingface.co/datasets/pidsmaker/datasets/resolve/v2/'+rel],check=True)
                    else:raise SystemExit('Partition missing or different: '+rel+'. Re-run with --online to obtain the official partition.')
                    if digest(tmp)!=sha:raise SystemExit('SHA256 mismatch: '+rel)
                    os.link(tmp,p)
                finally:
                    if tmp.exists():tmp.unlink()
            count+=1
        print(ds,count,'files OK',flush=True)
    print('V2 ready:',root)
    print('In a fresh CausaLite checkout, set TC_DATASETS to this path. Existing dataset links and cached models are not updated.')
if __name__=='__main__':main()
