"""Link AI Hub scan format to IPIN scans, no shared transmitter IDs or map coordinates."""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp
from tracking.motion import at
from tracking.train import xy
from slot_signal.extract import file
from radio_budget.run import mask
from signal_match.extract import target
from signal_match.train import train_fixes
from heading_drift.train import geo
from corridor_bank.crossfit import split_indices
from passage_match.selection import load
from .model import Signals,fit_atlas,candidates


@dataclass
class Events:
    t: np.ndarray
    source: np.ndarray
    row: np.ndarray
    power: np.ndarray
    mag: np.ndarray

    def signal(self, keys):
        if len(keys)<2:
            raise ValueError('Insufficient training AP support')
        idx = keys.searchsorted(self.source).clip(0,len(keys)-1)
        keep = keys[idx]==self.source
        rssi = sp.csr_matrix((self.power[keep], (self.row[keep],idx[keep])),
                             shape=(len(self.t),len(keys)),dtype='f4')
        return Signals(rssi, sp.csr_matrix(rssi.shape,dtype='f4'), self.mag)


def scans(p,field):
    # Group by actual receipt time. No backward-filling or concatenating neighboring scans.
    valid = (p['kind']==0)&(p['db']>-104)&(p['age']<=5.)
    t, index = np.unique(p['time'][valid],return_inverse=True)
    source = p['source'][valid].astype('i8')
    width = source.max(initial=0)+1
    key, group = np.unique(index.ravel()*width+source,return_inverse=True)
    power = np.zeros(len(key),'f4')
    np.maximum.at(power,group.ravel(),p['db'][valid]+104.)
    b,ok = at(field,t,.25)
    mag = np.linalg.norm(b[:,1:4],axis=1)
    mag = np.where(ok&(mag>3.)&(mag<300.),mag,0.)
    return Events(t,key%width,key//width,power,mag)


def observe(job,mode,start):
    if mode not in ('full','sparse','none'):
        raise ValueError(mode)
    aux = load(target(job))
    packet = load(file(job))
    if mode!='full':
        _,packet = mask(aux,packet,start,mode)
    return scans(packet,aux['MAGN'])


def associate(t,labels):
    # Only used on training walks, unsmoothed point locations, at most 2s offset.
    j = np.searchsorted(labels[:,0],t).clip(1,len(labels)-1)
    j -= (abs(labels[j-1,0]-t)<abs(labels[j,0]-t)).astype(int)
    valid=(abs(labels[j,0]-t)<=2.) & (t>=labels[0,0]) & (t<=labels[-1,0])
    return valid,j


def gather(year):
    markers=list(train_fixes(year))
    origin=geo(year)[0]['origin']
    rows=[]
    for i,y in enumerate(markers):
        ev=observe((year,'train',i),'full',y[0,0])
        use,j=associate(ev.t,y)
        points=np.c_[y[:,3],xy(y,origin)]
        rows.append((ev,use,points[j[use]]))
    return rows,markers


def combine(rows,idx,keys):
    chan=[rows[j][0].signal(keys).take(rows[j][1]) for j in idx]
    a=sp.vstack([q.rssi for q in chan],format='csr')
    mag=np.concatenate([q.magnitude for q in chan])
    point=np.vstack([rows[j][2] for j in idx])
    ok=np.diff(a.indptr)>=2
    return Signals(a[ok],sp.csr_matrix(a[ok].shape,dtype='f4'),mag[ok]),point[ok]


def atlas_for(rows,idx):
    support=Counter()
    for j in idx:
        ev,use,_=rows[j]
        support.update(np.unique(ev.source[use[ev.row]]).tolist())
    keys=np.array(sorted(k for k,v in support.items() if v>=2),dtype='i8')
    s,point=combine(rows,idx,keys)
    pts,labels=np.unique(point,axis=0,return_inverse=True)
    return keys,fit_atlas(s,labels.ravel(),pts),len(point)


def attributes(atlas,s):
    for j in range(0,s.rssi.shape[0],128):
        sub=slice(j,j+128)
        cos,loc,x=candidates(atlas,s.take(sub))
        yield sub,cos,loc,x


def training_pairs(rows,markers):
    # Rebuild the transmitter registry AND atlas in every held-route training fold.
    for _,ref,q in split_indices(markers):
        keys,a,_=atlas_for(rows,ref)
        s,y=combine(rows,q,keys)
        for sub,cos,loc,x in attributes(a,s):
            dist=np.linalg.norm(loc[:,:,1:]-y[sub,None,1:],axis=2)
            label=np.exp(-.5*(dist/3.)**2)*(loc[:,:,0]==y[sub,None,0])
            keep=cos>0
            yield x[keep],label[keep]


def current_ticks(t,obs):
    # If several callbacks share a tick, consume only the most recent, exactly once.
    t=np.asarray(t)
    obs=np.asarray(obs)
    if len(t)==0 or np.any(np.diff(obs)<0) or np.any(np.diff(t)<=0):
        raise ValueError('Timestamp order')
    i=t.searchsorted(obs)
    j=np.flatnonzero((i<len(t))&(obs>t[0]-.5))
    if not len(j):
        return j,j
    j=j[np.r_[i[j[:-1]]!=i[j[1:]], True]]
    return i[j],j
