"""Indoor static measurements only. Local cache stays outside the repository."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import re
from urllib.request import urlopen
import numpy as np
from scipy.optimize import least_squares
from map_filter.evaluate import require,stamp,save

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'indoor-data2736'
ORIGINAL='https://dataverse.csuc.cat/api/access/datafile/{}?format=original'
SCENES={'corridor':(23,375944,[375934,375953,375939,375925]),
        'workshop':(15,375943,[375938,375952,375935])}
EXPECTED={
    375925:'462766f2aca834c41efe36691555e723899dae20efdb4b873dfcb9f5570e4f7e',
    375934:'4dcb26dde96e0e6dadd2fbeddcd4b9ce18a3a3fa7faa90b7e37ebc22b1fa5d90',
    375935:'5739ae1e6ee7a21b4e288c37ea5503a7959a86b25f10bd2239aab7c1b68478ac',
    375938:'0fd8a419b7b0356f72da35fce1dc5e90c2d2c1b3c0c39445ab75ed0224f02095',
    375939:'ffc2b98ee1be13e56037d4541d7c2a2bc008c8b668ece35abca014efbe57c02b',
    375943:'f98e0b326d6170b6a95ef4836a19f08c2320a3b8dc4e2ea0a70b0e76493d4134',
    375944:'630782f6a118db50ed89ab194da62ffa5f44b227d75dda94d20ac60846dfa4d9',
    375952:'527b2e5367fdd92a0d53b92881defb88801c74a5310522829fa04f0377f6bd43',
    375953:'4b5252aba0461b1bb2dfd65adba6493ef9b72c1323fffa5a24cfb3e5079b6e19'}
METHODS=('centre','delay','adjusted','power','time','joint')


def rows(key,fetch):
    path=CACHE/(str(key)+'.original')
    if not path.is_file() and fetch:
        with urlopen(ORIGINAL.format(key),timeout=30) as r:
            raw=r.read(128*1024)
        require(sha256(raw).hexdigest()==EXPECTED[key],'File mismatch')
        CACHE.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            f.write(raw)
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==EXPECTED[key],'Cache mismatch')
    return list(csv.DictReader(StringIO(raw.decode('utf-8-sig'))))


def coord(row):
    return float(row['x']),float(row['y'])


def read_site(which,fetch=False):
    size,table,scans=SCENES[which]
    source=rows(table,fetch)
    beacons=np.array([coord(r) for r in source])
    require(len(beacons)==len(scans) and np.linalg.matrix_rank(beacons-beacons.mean(0))==2,
            'Geometry')
    groups=[]
    for i,key in enumerate(scans):
        g=defaultdict(list)
        for r in rows(key,fetch):
            require(int(re.sub('[^0-9]','',source[i]['name_gNB']))==int(r['gNB'])==i+1,'Order')
            g[coord(r)].append(r)
        require(len(g)==size and all(len(t)==len({u['sample_id'] for u in t})==10 for t in g.values()),
                'Incomplete static panel')
        groups.append(g)
    places=sorted(groups[0])
    require(all(sorted(g)==places for g in groups),'Location correspondence')
    same=0
    values=[]
    for p in places:
        clocks=[{r['timestamp'] for r in g[p] if r['timestamp']} for g in groups]
        same+=int(bool(set.intersection(*clocks)))
        values.append([[np.mean([float(r[k]) for r in g[p]]) for g in groups]
                       for k in ['rsrp_dBm','toa']])
    values=np.array(values)
    require(np.isfinite(values).all(),'Missing numbers')
    return np.array(places),beacons,values[:,0],differences(values[:,1])*4.88,same


def differences(values):
    i,j=np.triu_indices(values.shape[-1],1)
    return values[...,i]-values[...,j]


def distance(p,b):
    return differences(np.linalg.norm(p[...,None,:]-b,axis=-1))


def locate(b,delta):
    best=np.full(2,np.nan)
    cost=np.inf
    for x0 in np.vstack([b.mean(0),b]):
        fit=least_squares(lambda p:distance(p,b)-delta,x0,loss='soft_l1',f_scale=2.,max_nfev=120)
        if fit.success and np.isfinite(fit.x).all() and fit.cost<cost:
            best,cost=fit.x,fit.cost
    return best


def folds(pos,block):
    n=len(pos)
    if not block:return np.arange(n)
    axis=pos[:,np.ptp(pos,axis=0).argmax()]
    return np.searchsorted(np.unique(axis),axis)*3//len(np.unique(axis))


def neighbour(x,y,test):
    d=np.linalg.norm(test[:,None,:]-x,axis=-1)
    # Equal votes for positions tied at the third distance.
    keep=d<=np.partition(d,2,axis=1)[:,2,None]+1.e-10
    return keep@y/keep.sum(axis=1,keepdims=True)


def standard(x,train):
    mu=x[train].mean(0)
    sd=x[train].std(0)
    return (x-mu)/np.where(sd>1.e-6,sd,np.inf)/np.sqrt(x.shape[1])


def estimate(pos,b,rsrp,delta,assign):
    out={k:np.full_like(pos,np.nan,dtype=float) for k in METHODS}
    for i in np.unique(assign):
        test=assign==i
        train=~test
        require(sum(train)>=3 and sum(test)>0,'Training coverage')
        out['centre'][test]=pos[train].mean(0)
        offset=np.median(delta[train]-distance(pos[train],b),axis=0)
        for j in np.flatnonzero(test):
            out['delay'][j]=locate(b,delta[j])
            out['adjusted'][j]=locate(b,delta[j]-offset)
        r=standard(rsrp,train)
        t=standard(delta,train)
        for name,x in [('power',r),('time',t),('joint',np.column_stack([r,t]))]:
            out[name][test]=neighbour(x[train],pos[train],x[test])
    return out


def score(pos,out):
    rows={}
    control=np.linalg.norm(out['power']-pos,axis=1)<=5
    for method,pred in out.items():
        e=np.linalg.norm(pred-pos,axis=1)
        good=e<=5
        known=np.isfinite(e)
        rows[method]=dict(points=len(e),hit3=int(sum(e<=3)),hit5=int(good.sum()),miss=int(sum(~known)),
           medianCm=int(round(float(np.median(e[known]))*100)) if known.any() else None,
           gain=int(sum(good&~control)),loss=int(sum(~good&control)))
    return rows


def run(fetch):
    keys=['RADIO.md','reference.py']
    lock={k:stamp(HERE/k) for k in keys}
    save(HERE/'radio-lock.json',lock)
    result={}
    for which in SCENES:
        p,b,r,t,s=read_site(which,fetch)
        stats=dict(points=len(p),sources=len(b),records=len(b)*len(p)*10,sharedTimestampPoints=s)
        for key,block in [('holdPoint',False),('holdZone',True)]:
            labels=folds(p,block)
            require(len(np.unique(labels))==(3 if block else len(p)),'Groups')
            stats[key]=score(p,estimate(p,b,r,t,labels))
        result[which]=stats
        print(which,{k:(v['hit3'],v['hit5']) for k,v in stats['holdPoint'].items()},flush=True)
    require({k:stamp(HERE/k) for k in keys}==lock,'Changes during analysis')
    save(HERE/'radio.json',dict(source=stamp(HERE/'radio-lock.json'),static=True,phone=False,
         continuous=False,vertical=False,fieldVerified=False,results=result))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--fetch',action='store_true')
    run(args.parse_args().fetch)
