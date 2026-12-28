"""Research-only GeoFatigue sensor subset. Never fetch the held-out split."""
import argparse,hashlib,json,os,time,urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from .. import manifest as m

LIMIT=4*1024**2
BASE='https://borealisdata.ca/api/access/datafile/'
KEY='d74e783f4af6ed4331bca813da19d2aaa0f97061f11ee1c98272ce86d5764eb0'
ROOT=Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'geofatigue-3.1'
CACHE=ROOT/'motion-4m'
COLUMNS=['gFx','gFy','gFz','ax','ay','az','wx','wy','wz']

def inventory():
    meta=json.loads(m.OUTPUT.read_text('utf8'))
    m.check(m.digest(m.partition())==KEY==meta['split_sha256'],'Split changed')
    CACHE.mkdir(exist_ok=True,parents=True)
    p=CACHE/'entries.json'
    if not p.exists():
        rows,fp=m.inventory(json.loads(m.download(m.LIST))['data'],m.schema(m.download(m.DDI)))
        m.check(fp==meta['file_metadata_sha256'],'Official data changed')
        m.check(m.digest(sorted((r.file_id,r.columns) for r in rows))==meta['sensor_column_names_sha256'],'Schema changed')
        p.write_text(json.dumps([vars(x) for x in rows]),'utf8')
    rows=[m.Entry(**r) for r in json.loads(p.read_text('utf8'))]
    m.check(m.digest(sorted((r.file_id,r.columns) for r in rows))==meta['sensor_column_names_sha256'],'Cache changed')
    return sorted(rows,key=lambda x:x.file_id)

def allow(r,split):
    m.check(split in ('train','validation') and m.split_for(r.person)==split,'Protected or mismatched group')
    m.check(type(r.file_id) is int and r.file_id>0,'File id')

def read_prefix(r,split):
    allow(r,split)
    size=min(LIMIT,r.original_bytes)
    local=ROOT/(str(r.file_id)+'.csv')
    if r.person=='p1' and local.exists():
        m.check(local.stat().st_size==r.original_bytes,'Length changed')
        with local.open('rb') as f:return f.read(size)
    req=urllib.request.Request(BASE+str(r.file_id)+'?format=original',
                                  headers={'Range':f'bytes=0-{size-1}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=55) as response:
        if response.status==206:
            m.check(response.headers['Content-Range']==f'bytes 0-{size-1}/{r.original_bytes}','Unexpected byte range')
        else:
            m.check(response.status==200 and int(response.headers['Content-Length'])==r.original_bytes,'Unexpected file')
        b=response.read(size)
    m.check(len(b)==size,'Incomplete prefix')
    return b

def parse(b,columns):
    b=b[:b.rindex(b'\n')+1]
    names=b.splitlines()[0].decode('utf-8-sig').strip().split(',')
    m.check(set(names)==set(columns) and len(names)==len(columns),'Changed field names')
    keep=['time',*COLUMNS]+(['P(Pa)'] if 'P(Pa)' in names else [])
    frame=pd.read_csv(BytesIO(b),encoding='utf-8-sig',usecols=keep)
    times=pd.to_datetime(frame['time'],utc=True,format='ISO8601')
    elapsed=(times-times.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    m.check(np.isfinite(elapsed).all() and np.all(np.diff(elapsed)>=0),'Out of order')
    motion=frame[COLUMNS].to_numpy(dtype='float64').reshape(-1,3,3)
    lengths=np.linalg.norm(motion,axis=2)
    pressure=frame['P(Pa)'].to_numpy(dtype='float64') if 'P(Pa)' in keep else np.full(len(elapsed),np.nan)
    return elapsed,lengths,pressure

def retrieve(r,split):
    allow(r,split)
    dest=CACHE/(str(r.file_id)+'.npz')
    if dest.exists():
        with np.load(dest,allow_pickle=False) as data:
            m.check(data['split'].item()==split and data['group'].item()==KEY,'Cached split mismatch')
        return 'cached'
    for i in range(3):
        try:
            b=read_prefix(r,split)
            break
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(2**(i+1))
    t,x,p=parse(b,r.columns)
    tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,t=t,x=x,p=p,digest=hashlib.sha256(b).hexdigest(),split=split,group=KEY)
    tmp.replace(dest)
    return 'stored'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['train','validation'])
    split=ap.parse_args().split
    if split=='validation':
        from .fit import verify_lock
        verify_lock()
    rows=[r for r in inventory() if m.split_for(r.person)==split]
    failed=[]
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks={executor.submit(retrieve,r,split):r for r in rows}
        for i,f in enumerate(as_completed(tasks),1):
            try:f.result()
            except Exception as ex:
                failed.append((tasks[f].file_id,type(ex).__name__))
                print('Input issue',type(ex).__name__,flush=True)
            if i%10==0 or i==len(rows):print(split,i,'/',len(rows),'failures',len(failed),flush=True)
    if failed:
        (CACHE/(split+'-failed.json')).write_text(json.dumps(failed),'utf8')
        raise RuntimeError('Incomplete. Inspect the private issue ledger before training.')

if __name__=='__main__':main()
