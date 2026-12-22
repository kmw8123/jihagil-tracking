"""Optional Android attitude channel. No waypoint, RF or subject labels read from the table."""
import json, sys, csv, zipfile, io
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from indoor24.ingest import CACHE, refs, split
from tracking.source import sha
from pathlib import Path
HERE=Path(__file__).resolve().parent
STORE=CACHE/'attitude-v1'
def init():
    global src
    src=zipfile.ZipFile(CACHE/'indoor-tabular.zip')
def parse(item):
    member,key,t0=item
    # Android rotation vector x,y,z (optional accuracy ignored).
    with src.open(member) as f:
        reader=csv.reader(io.TextIOWrapper(f,encoding="utf8"))
        header=next(reader)
        c=header.index("ahrs_x")
        assert header[c:c+3]==["ahrs_x","ahrs_y","ahrs_z"]
        a=np.asarray([[(float(row[0])-t0)/1000,float(row[c]),float(row[c+1]),float(row[c+2])]
                          for row in reader if row[c] and row[c+1] and row[c+2]],float).reshape(-1,4)
    norm=(a[:,1:]**2).sum(1)
    a=a[np.isfinite(a).all(1)&(norm<1.003)]
    a=a[np.argsort(a[:,0],kind='stable')]
    return key,a
def main(part):
    if part not in ('train','validation','test'):raise ValueError(part)
    if part=='test' and not (HERE/'lock.json').exists():raise ValueError("Freeze first")
    dest=STORE/(part+'.npz')
    if dest.exists():raise ValueError("Already extracted")
    STORE.mkdir(parents=True,exist_ok=True)
    # Only the start clock is used to convert the original timestamps into seconds.
    meta=json.loads((CACHE/'index.json').read_text())
    rows=sorted([r for r in meta if r['part']==part and r['acc'] and r['gyro'] and r['same_labels']],key=lambda r:r['key'])
    assert len(rows)==dict(train=6850,validation=1164,test=2458)[part]
    clocks={}
    keys={r['key'] for r in rows}
    with zipfile.ZipFile(CACHE/'waypoints.zip') as z:
        with z.open('train_waypoints.csv') as f:
            for row in csv.DictReader(io.TextIOWrapper(f)):
                if row['path'] in keys:clocks.setdefault(row['path'],int(row['timestamp']))
    jobs=[("train/train/%s_%s_%s.csv"%(r['site'],r['floor'],r['key']),r['key'],clocks[r['key']]) for r in rows]
    # Preserve raw timestamps for causal calculations.
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        with (STORE/(part+'.partial')).open('wb') as f:
            z=zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)
            seen=0
            for i,(k,a) in enumerate(pool.map(parse,jobs,chunksize=8),1):
                if len(a):seen+=1
                out=io.BytesIO()
                np.save(out,a,allow_pickle=False)
                z.writestr(k+'.npy',out.getvalue())
                if i%1000==0:print(part,i,seen,flush=True)
            z.close()
    (STORE/(part+'.partial')).replace(dest)
    print(part,len(rows),seen,sha(dest),flush=True)
if __name__=='__main__':main(sys.argv[1])
