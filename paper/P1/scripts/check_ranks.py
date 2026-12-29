"""Check released parquet membership and original tie order against frozen branches."""
from pathlib import Path
import sys, csv, json, hashlib
import duckdb
p=Path(__file__).resolve().parents[1]
db=duckdb.connect(config={'threads':2})
ranks=db.read_parquet(sys.argv[1])
rows=db.sql("select dataset,seed,entity_key,rank from ranks where method='11_k8' and track='queue_offline' order by dataset,seed,rank").fetchall()
expected={(r['dataset'],int(r['seed']),r['uuid']):r for r in csv.DictReader((p/'results/queues.csv').open()) if r['model']=='CausaLite'}
assert len(rows)==len(expected)
for ds,seed in sorted({r[:2] for r in rows}):
    tr=json.loads((p/f'results/truth/truth_{ds}.json').read_text())
    ordered=[key for d,s,key,i in rows if (d,s)==(ds,seed)]
    uuids=[e.split(':')[1] for e in ordered]
    assert hashlib.sha256('\n'.join(sorted(uuids)).encode()).hexdigest()==tr['alert_hashes'][str(seed)]
    assert sorted(ordered,key=lambda e:(-float(expected[ds,seed,e.split(':')[1]]['score']),e))==ordered
print('Verified canonical alert order and membership',len(rows))
print(db.sql('select count(*),count(distinct method) from ranks').fetchone())
