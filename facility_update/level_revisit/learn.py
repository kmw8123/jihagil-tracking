"""Cold-building RF evidence. No learned key or coordinate survives a fold."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from unseen_site import source as src

HERE=Path(__file__).parent


def snapshots(payload,times):
    obs=[]
    for line in payload.splitlines():
        if not line.startswith(b'WIFI;'):continue
        v=line.rstrip(b';\r').split(b';')
        try:tm,key,db=float(v[1]),v[4].lower(),float(v[-1])
        except (IndexError,ValueError):continue
        if np.isfinite(tm) and key and -110<=db< -5:obs.append((tm,key,db))
    obs.sort(key=lambda a:a[0])
    i=j=0
    for t in times:
        while i<len(obs) and obs[i][0]<t-2.5:i+=1
        while j<len(obs) and obs[j][0]<=t:j+=1
        bucket={}
        for _,key,db in obs[i:j]:bucket[key]=max(db,bucket.get(key,-np.inf))
        yield bucket


def read(year,h):
    src.check(year in ('2022','2025'),'Split')
    files=[f for site,f in src.files(src.TRAIN) if site==year]
    for f in files:
        track=src.RAW/year/'signalstudy'/f.name
        h.update(track.read_bytes())
        with np.load(track,allow_pickle=False) as d:
            times,y=d['times'],d['points']
            ref=src.label(f)
            np.testing.assert_allclose(times,ref[:,0],atol=.001,rtol=0)
            np.testing.assert_array_equal(y[:,2],ref[:,3])
            scans=snapshots(d['rf'].tobytes(),times)
            yield [(int(row[2]),tuple(np.floor(row[:2]/5)),wifi)
                   for row,wifi in zip(y,scans,strict=True)]


def registry(records):
    support=defaultdict(lambda:defaultdict(dict))
    for idx,walk in enumerate(records):
        for fl,loc,scan in walk:
            for key,db in scan.items():
                by_id=support[key][fl]
                if idx not in by_id or by_id[idx][0]<db:by_id[idx]=(db,loc)
    cells=defaultdict(dict)
    for key,by_floor in support.items():
        best=max(by_floor,key=lambda f:max(by_floor[f].values())[0])
        values=sorted(by_floor[best].values(),reverse=True)
        if len(values)<3:continue
        score=sum(x for x,_ in values[:3])/3
        loc=values[0][1]
        entry=(score,key)
        if loc not in cells[best] or cells[best][loc]<entry:cells[best][loc]=entry
    return {fl:{k for _,k in sorted(loc.values(),reverse=True)[:4]} for fl,loc in cells.items()}


def samples(walks):
    rows=[]
    total=0
    for side in range(2):
        fixed=registry(walks[side::2])
        for walk in walks[1-side::2]:
            for fl,_,scan in walk:
                for target,keys in fixed.items():
                    total+=1
                    s=[scan[k] for k in keys if k in scan]
                    if s:rows.append((max(s),int(target==fl)))
    return np.asarray(rows),total


def fit(rows):
    x,y=rows.T
    weights=np.bincount(y.astype(int))
    src.check(len(weights)==2 and weights.min()>0,'Missing class')
    model=IsotonicRegression(increasing=True,out_of_bounds='clip')
    return model.fit(x,y,sample_weight=1./weights[y.astype(int)])


def report(other,rows,total):
    x,y=rows.T
    p=fit(other).predict(x)
    return dict(pairs=total,observed=len(rows),positive=int(y.sum()),
                strong=int(sum(p>=.8)),strong_wrong=int(sum((p>=.8)&(y==0))),
                weak=int(sum(p<=.2)),weak_wrong=int(sum((p<=.2)&(y==1))))


def train():
    h=sha256()
    a,m=samples(list(read('2022',h)))
    b,n=samples(list(read('2025',h)))
    model=fit(np.vstack((a,b)))
    fingerprint=sha256(np.c_[model.X_thresholds_,model.y_thresholds_].round(10).tobytes()).hexdigest()
    return model,dict(rf=h.hexdigest(),model=fingerprint,records=161,
        to_2022=report(b,a,m),to_2025=report(a,b,n))


if __name__=='__main__':print(train()[1])
