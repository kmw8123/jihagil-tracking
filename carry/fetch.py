"""WUDataset Vicon subset. No archive extraction, user paths or raw signals in Git."""
from pathlib import Path
from collections import Counter
import os, json, hashlib, zipfile, sys

HERE = Path(__file__).resolve().parent
_CACHE = Path.home()/'.cache'/'jihagil'/'carry'
LOCAL = HERE.parents[1]/'station-guide/research/tracking-95-cache/carry'
CACHE = Path(os.environ.get('JIHAGIL_CARRY_CACHE', LOCAL if LOCAL.exists() else _CACHE))
ARCHIVE = CACHE/'WUDataset.zip'
URL = 'https://drive.usercontent.google.com/download?id=19ZmFYXffd9uNU4un0gZBnqNpNPXr3nFt&export=download&confirm=t'
DIGEST = '0a02d5f0c2f57a14374b79734bdedcb5deb8265fbba80fae8f7af76ada45ab95'
SIZE = 1050109451
SPLITS = {'train':range(1,9), 'val':range(9,11), 'test':range(11,13)}
SENSORS = ['phone_'+axis+'_'+sensor for sensor in ('accel','gyro') for axis in 'xyz']
COLS = ['timestamp', *SENSORS, 'x_head1', 'y_head1', 'z_head1']

def digest(path):
    with path.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def fetch():
    if not ARCHIVE.exists():
        import requests
        ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
        tmp=ARCHIVE.with_suffix('.partial')
        with requests.get(URL,stream=True,timeout=(25,180)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024):
                    if f.tell()+len(chunk)>SIZE:raise ValueError('Unexpected response size')
                    f.write(chunk)
        if digest(tmp)!=DIGEST:raise ValueError('Unexpected dataset version. Stop before evaluating.')
        tmp.replace(ARCHIVE)
    if ARCHIVE.stat().st_size!=SIZE or digest(ARCHIVE)!=DIGEST:raise ValueError('Changed archive')

def select(z,split):
    return [(i,n) for i,n in enumerate(x for x in z.namelist() if x.endswith('.csv'))
            if n.startswith('vicon/subject') and int(n.split('/')[1][7:]) in SPLITS[split]]

def prepare(split):
    import numpy as np
    import pandas as pd
    out=CACHE/'local'
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        rows=select(z,split)
        for i,n in rows:
            with z.open(n) as src:
                raw=pd.read_csv(src,usecols=COLS,engine='c')[COLS].to_numpy(float)
            raw[:,0]=(raw[:,0]-raw[0,0])/1000
            np.save(out/f'{i}.npy',raw,allow_pickle=False)
        print(split,len(rows),'sessions',flush=True)

def partition_audit():
    groups=[set(g) for g in SPLITS.values()]
    assert set.union(*groups)==set(range(1,13))
    assert not any(s&t for j,s in enumerate(groups) for t in groups[j+1:])
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[set(n for i,n in select(z,k)) for k in SPLITS]
        assert sum(map(len,names))==len(set.union(*names))==214
        assert all(x[:6]=='vicon/' for x in set.union(*names))
        pair=[set((z.getinfo(n).CRC,z.getinfo(n).file_size) for n in rows) for rows in names]
        assert not any(s&t for j,s in enumerate(pair) for t in pair[j+1:])
        return {k:{'sessions':len(rows),'people':len(SPLITS[k])} for k,rows in zip(SPLITS,names)}

if __name__=='__main__':
    fetch()
    print(partition_audit())
    for k in ['train','val']:prepare(k)
