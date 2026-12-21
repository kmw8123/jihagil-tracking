"""Optional received-signal fingerprint arm. Never collects or exports infrastructure IDs."""
import numpy as np
from collections import defaultdict
from scipy.sparse import csr_matrix, vstack
from .source import archive,split_members,SITE,read_local
from .train import xy

def scans(buf,query):
    # For each query, update only with signal callbacks observed so far.
    out=[]
    rr=[[],[]]
    for l in buf.splitlines():
        if l[:5] not in (b"BLE4;",b"WIFI;"):continue
        v=l.split(b";")
        w=int(l[0]==87)
        try:
            stamp=float(v[1]); key=v[3+w]; db=float(v[4+2*w])
            if np.isfinite(stamp) and key and -110<db<-10:rr[w].append((stamp,key,db))
        except (ValueError,IndexError):continue
    for w,events in enumerate(rr):
        width=[3.5,7][w]
        events.sort(key=lambda x:x[0])
        rows=[];left=right=0;acc=defaultdict(complex)
        for t in query:
            while right<len(events) and events[right][0]<=t:
                _,key,db=events[right];acc[key]+=complex(db,1);right+=1
            while left<right and events[left][0]<t-width:
                _,key,db=events[left];acc[key]-=complex(db,1)
                if acc[key].imag==0:del acc[key]
                left+=1
            rows.append({k:max(0,v.real/v.imag+100)**1.7 for k,v in acc.items()})
        out.append(rows)
    return out

def vectorize(rows,dic):
    pos=[0];idx=[];d=[]
    for r in rows:
        values=[(dic[k],v) for k,v in r.items() if k in dic and v>0]
        magnitude=np.sqrt(sum(v*v for k,v in values))
        idx.extend(k for k,v in values)
        d.extend(v/magnitude for k,v in values)
        pos.append(len(idx))
    return csr_matrix((np.array(d,'f'),idx,pos),shape=(len(rows),len(dic)),dtype='f')

def train(z,geo):
    train_rows=[[],[]];pts=[]
    for name,(_,raw) in zip(split_members(z.namelist())['train'],read_local('train'),strict=True):
        y=raw['POSI']
        s=scans(z.read(name),y[:,0])
        for k in (0,1):train_rows[k].extend(s[k])
        pts.append(np.c_[xy(y,geo['origin']),y[:,3]])
    vocab=[];db=[]
    for rows in train_rows:
        dic={v:i for i,v in enumerate(sorted({key for r in rows for key in r}))}
        vocab.append(dic)
        db.append(vectorize(rows,dic))
    return vocab,db,np.vstack(pts)

def localize(buf,query,trained):
    vocab,db,points=trained
    features=scans(buf,query)
    total=0
    for k,weight in enumerate([.6,.4]):
        x=vectorize(features[k],vocab[k])
        total=total+weight*(x@db[k].T).toarray()
    # Densest cluster among the 12 most similar training exemplars.
    ix=np.argpartition(-total,11,axis=1)[:,:12]
    val=np.take_along_axis(total,ix,axis=1)
    prob=np.exp(23*(val-val.max(1)[:,None]))
    loc=points[ix]
    delta=(loc[:,:,None,:]-loc[:,None,:,:])*[1.,1.,7.]
    votes=(np.square(delta).sum(3)<=36)*prob[:,None,:]
    support=votes.sum(2)
    row=np.arange(len(query))
    c=support.argmax(1)
    w=votes[row,c]
    w/=w.sum(1)[:,None]
    centroid=np.einsum('nm,nmk->nk',w,loc)
    centroid[:,2]=loc[row,c,2]
    confidence=val.max(1)*support[row,c]/prob.sum(1)
    return np.c_[centroid,confidence]

def prepare_validation():
    with archive() as z:
        geo=dict(np.load(SITE/'map.npz'))
        trained=train(z,geo)
        parts=split_members(z.namelist())
        (SITE/'rf').mkdir(exist_ok=True)
        for i,n in enumerate(parts['validation']):
            fname=f'validation-{i:03}.npz'
            t=np.load(SITE/'features'/fname)['t']
            np.savez(SITE/'rf'/fname,pred=localize(z.read(n),t,trained))

if __name__=="__main__":prepare_validation()
