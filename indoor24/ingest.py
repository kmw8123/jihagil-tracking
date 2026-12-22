"""Fetch public derivative tables and build one local row group per recorded trajectory."""
from pathlib import Path
import os,csv,hashlib,io,json,zipfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tracking.source import LOCAL,ROOT,dump,sha
HERE=Path(__file__).resolve().parent
CACHE=LOCAL/'indoor'
PUBLIC={
 'waypoints.zip':('robikscube/indoor-location-train-waypoints','d74e7459b539a8acfe3b3cd01c954f9e7769eb55b7b3581d39df0cc31468fecb'),
 'indoor-tabular.zip':('aatiffraz/indoor-location-navigation-tabular-data','ec6b66db99cf6018cf1c5a1f9196c7bb55b3f082fee4932d2a389b769cdfe4b4')}
def get():
    import requests
    CACHE.mkdir(exist_ok=True,parents=True)
    for filename,(key,hashval) in PUBLIC.items():
        target=CACHE/filename
        if not target.exists():
            temp=target.with_suffix('.partial')
            with requests.get('https://www.kaggle.com/api/v1/datasets/download/'+key,stream=True,timeout=150) as r:
                r.raise_for_status()
                with temp.open('wb') as f:
                    for b in r.iter_content(1024*1024):f.write(b)
            if sha(temp)!=hashval:raise ValueError("Archive mismatch")
            temp.replace(target)
        if sha(target)!=hashval:raise ValueError('Unexpected dataset version')

def refs():
    records={}
    with zipfile.ZipFile(CACHE/'waypoints.zip') as src:
        # Never read unrelated model submissions in the same public archive.
        for row in csv.DictReader(io.TextIOWrapper(src.open('train_waypoints.csv'))):
            key=row['path']
            rec=records.setdefault(key,dict(site=row['site'],floor=row['floorNo'],level=int(row['floor']),labels=[]))
            if (rec['site'],rec['floor'])!=(row['site'],row['floorNo']):raise ValueError('Label conflict')
            rec['labels'].append([int(row['timestamp']),float(row['x']),float(row['y'])])
    return records

def digest(s):return hashlib.sha256(('jihagil-24-v1|'+s).encode()).hexdigest()
def split(records):
    sites=sorted({r['site'] for r in records.values()},key=digest)
    if len(sites)!=24:raise ValueError("Unexpected site count")
    return {s:'train' if i<16 else ('validation' if i<20 else 'test') for i,s in enumerate(sites)}

def init():
    global src
    src=zipfile.ZipFile(CACHE/'indoor-tabular.zip')
def values(m,cols,t0):
    u=m[cols].to_numpy(dtype='float64')
    u=u[np.isfinite(u).all(1)]
    u[:,0]=(u[:,0]-t0)/1000
    if len(u)>1 and np.any(np.diff(u[:,0])<0):u=u[np.argsort(u[:,0],kind='stable')]
    return u

def process(work):
    import pandas as pd
    key,rec,part=work
    target=CACHE/'records'/part/(key+'.npz')
    label=np.array(rec['labels'])
    name=rec['member']
    # Read measured accelerometer and gyroscope, ignore other phone channels.
    buf=src.read(name)
    m=pd.read_csv(io.BytesIO(buf),usecols=['Unnamed: 0','acce_x','acce_y','acce_z','gyro_x','gyro_y','gyro_z','way_x','way_y'])
    m.rename(columns={'Unnamed: 0':'t'},inplace=True)
    t0=label[0,0]
    label[:,0]=(label[:,0]-t0)/1000
    acc=values(m,['t','acce_x','acce_y','acce_z'],t0)
    gyro=values(m,['t','gyro_x','gyro_y','gyro_z'],t0)
    marks=values(m,['t','way_x','way_y'],t0)
    match=len(label)==len(marks) and np.allclose(label,marks,rtol=0,atol=.001)
    if len(label)<2 or np.any(np.diff(label[:,0])<=0):raise ValueError('Time order')
    # The time column remains float64, avoiding epoch rounding.
    np.savez(target,ACCE=acc,GYRO=gyro,labels=label)
    return dict(key=key,site=rec['site'],floor=rec['floor'],level=rec['level'],part=part,
           acc=len(acc),gyro=len(gyro),marks=len(label),same_labels=bool(match),
           duration=float(label[-1,0]),sha=hashlib.sha256(buf).hexdigest())

def main():
    get()
    refs0=refs();by_site=split(refs0)
    with zipfile.ZipFile(CACHE/'indoor-tabular.zip') as a:
        for name in a.namelist():
            if not name.startswith('train/train/') or not name.endswith('.csv'):continue
            site,floor,key=Path(name).stem.split('_')
            if not key.isalnum():raise ValueError('Key format')
            r=refs0[key]
            if site!=r['site'] or floor!=r['floor'] or 'member' in r:raise ValueError('Manifest mismatch')
            r['member']=name
    assert len(refs0)==10877 and all('member' in r for r in refs0.values())
    for part in set(by_site.values()):(CACHE/'records'/part).mkdir(parents=True,exist_ok=True)
    rows=[]
    work=[(k,r,by_site[r['site']]) for k,r in sorted(refs0.items())]
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,r in enumerate(pool.map(process,work,chunksize=20)):
            rows.append(r)
            if i%1000==0:print(i+1,flush=True)
    dump(CACHE/'index.json',rows)
    if len(set(r['sha'] for r in rows))!=len(rows):raise ValueError('Duplicate record detected')
    report={}
    for part in ['train','validation','test']:
        group=[r for r in rows if r['part']==part]
        sites={r['site'] for r in group}
        report[part]=dict(buildings=len(sites),files=len(group),levels=len({(r['site'],r['floor']) for r in group}),
            basement_files=sum(r['level']<0 for r in group),hours=sum(r['duration'] for r in group)/3600,
            matching_waypoints=sum(r['same_labels'] for r in group),
            nonempty_both=sum(r['acc']>0 and r['gyro']>0 for r in group),
            samples={k:sum(r[k] for r in group) for k in ['acc','gyro','marks']},
            site_hashes=sorted(digest(s) for s in sites))
        print(part,len(sites),len(group),report[part]['matching_waypoints'],report[part]['nonempty_both'])
    dump(HERE/'splits.json',dict(sources=PUBLIC,partitions=report,unique_files=len(rows)))
if __name__=='__main__':main()
