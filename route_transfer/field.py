"""Site-specific, direction-independent signals on a regular floor grid.

No query path history, coordinates or site ids go into the scoring network.
Offline map construction may use the survey endpoints. Runtime lookups use
only observed fields and relative displacement on the current level.
"""
import numpy as np
from scipy.spatial import cKDTree
from sequence_match import samples
from signal_sequence import history as h
from signal_sequence.early import before

STEP=1.5
LENGTH=12
KEEP=8


def profile(w,v,f,keys,radio,survey=False):
    if len(v)!=len(w['t']) or f.shape!=v.shape or not len(v) or not np.isfinite(v).all():
        raise ValueError('Bad displacement or level clock')
    if not np.allclose(np.diff(w['t']),.5,rtol=0.,atol=1.e-6):
        raise ValueError('Expected half-second samples')
    q=samples.sequence(w,v,f,keys,'full' if radio else 'none',survey=survey)
    i=q['tick']
    return {k:q[k] for k in ('mag','ok','wifi','ble')}|dict(
        floor=f[i],tick=i,start=(before(f)[i]+1)//2,u=v.cumsum()[i],arc=abs(v).cumsum()[i])


def support(w,keys):
    a=samples.anchors(w)
    data=profile(w,w['v'],a['floor'],keys,True,True)
    t=data['tick']
    select=a['ok'][t]&(a['error'][t]<=2.)
    return {k:data[k][select] for k in ('mag','ok','wifi','ble','floor')}|dict(z=a['z'][t][select])


def average(x,rows,n,valid):
    count=np.bincount(rows,weights=valid,minlength=n)
    mx=np.zeros((n,x.shape[1]))
    np.add.at(mx,rows,x*valid[:,None])
    return mx/count[:,None].clip(1),count


class Floor:
    def __init__(self,data):
        cells,pair=np.unique(np.rint(np.column_stack((data['z'].real,data['z'].imag))/STEP).astype(int),
                             axis=0,return_inverse=True)
        pair=pair.reshape(-1)
        self.n=n=len(cells)
        if not n:
            raise ValueError('Empty floor')
        self.z=STEP*(cells[:,0]+1j*cells[:,1])
        self.count=np.bincount(pair)
        self.mag,cnt=average(data['mag'],pair,n,data['ok'])
        self.ok=cnt>0
        self.radio={}
        for key in ('wifi','ble'):
            x=data[key]
            q,_=average(x,pair,n,x.any(1))
            self.radio[key]=h.unit(q)
        # A missing grid cell may borrow the nearest measured signal within
        # one diagonal. Store the offset stencil, never interpolate a wall.
        tree=cKDTree(cells)
        jump=np.mgrid[-1:2,-1:2].reshape(2,-1).T
        points=np.unique((cells[:,None,:]+jump).reshape(-1,2),axis=0)
        distance,idx=tree.query(points)
        self.order=1<<20
        if (abs(points)>self.order//4).any():
            raise ValueError('Non-local coordinate frame')
        self.keys=points[:,0]*self.order+points[:,1]
        self.ref=idx.astype('i4')
        self.weight=np.exp(-.5*(distance/1.25)**2).astype('f4')
        self.cells=cells
        self.index=tree

    def lookup(self,shift):
        # For small integer displacements, reuse a translation across all cells.
        q=self.cells[:,0]*self.order+self.cells[:,1]+int(shift[0])*self.order+int(shift[1])
        i=self.keys.searchsorted(q).clip(0,len(self.keys)-1)
        return self.ref[i],self.weight[i]*(self.keys[i]==q)


def build(rows):
    if not rows:
        raise ValueError('No site survey')
    keys=h.channels(rows)
    all_rows=h.join([support(w,keys) for w in rows])
    return keys,{level:Floor(h.pick(all_rows,all_rows['floor']==level))
                 for level in np.unique(all_rows['floor'])}


def likelihood(q,floor):
    # A score is evidence relative to a typical location on this floor.
    x=q['mag'].astype(float)
    y=floor.mag
    r=np.maximum(0.,(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T)
    m=1./(1.+r/80.)
    mag=(m-.42)*floor.ok[None,:]*q['ok'][:,None]
    a=mag*1.9
    radio=np.zeros_like(a)
    active=np.zeros(len(a),bool)
    for key,bias,scale in [('wifi',.45,5.),('ble',.30,2.5)]:
        v=q[key]
        mask=v.any(1)
        if mask.any():
            radio[mask]+=(v[mask].astype(float)@floor.radio[key].T-bias)*scale
        active|=mask
    # Quantize similarities before aggregation so batch length does not alter ties.
    return np.round(a,5).astype('f4'),np.round(radio,5).astype('f4'),active


def shifts(q,ix,floor):
    now=ix[:,None]
    old=now-np.arange(LENGTH+1)
    good=old>=q['start'][ix,None]
    old=old.clip(0)
    backwards=q['u'][old]-q['u'][now]
    cells=np.rint(np.stack((backwards.real,backwards.imag),axis=2)/STEP).astype(int)
    valid=good&(q['arc'][now]-q['arc'][old]<=20.)
    return old,cells,valid


def stack(q,ix,floor,cache):
    old,cells,use=shifts(q,ix,floor)
    first=int(old.min())
    sl=slice(first,int(ix[-1])+1)
    mag,rss,fresh=likelihood(h.pick(q,sl),floor)
    n=len(ix)
    mat=lambda:np.zeros((n,floor.n),dtype='f4')
    sm,sr,seen,short,prior=[mat() for _ in range(5)]
    age=np.zeros(n,int)
    strength=np.zeros(n,int)
    length=np.zeros(n)
    packets=np.zeros(n,int)
    for off in range(LENGTH+1):
        eligible=use[:,off]
        t=np.flatnonzero(eligible)
        if not len(t):
            continue
        refs=[]
        for u,v in cells[t,off]:
            key=(int(u),int(v))
            if key not in cache:
                cache[key]=floor.lookup(key)
            refs.append(cache[key])
        idx,w=(np.stack(val) for val in zip(*refs))
        j=old[t,off]
        m=mag[(j-first)[:,None],idx]*w
        r=rss[(j-first)[:,None],idx]*w
        ok=q['ok'][j]|fresh[j-first]
        decay=.93**off
        seen[t]+=w*ok[:,None]
        sm[t]+=decay*m
        sr[t]+=decay*r
        if off<=3:
            short[t]+=m+r
        else:
            prior[t]+=m+r
        age[t]+=1
        strength[t]+=ok
        length[t]=q['arc'][ix[t]]-q['arc'][j]
        packets[t]+=fresh[j-first]
    # Include absence of surveyed support only where a comparison was possible.
    penalty=.20*(strength[:,None]-seen)
    score=sm+sr-penalty
    matrices=[score,sm,sr,seen,short,prior,mag[ix-first],rss[ix-first]]
    return matrices,[age,strength,length,packets,fresh[ix-first]]


def shortlist(bank,mats,aux):
    score=mats[0]
    n=len(score)
    k=min(KEEP,bank.n)
    i=np.arange(n)
    work=score.copy()
    selected=np.zeros((n,k),int)
    count=np.zeros(n,int)
    for j in range(k):
        best=work.argmax(1)
        good=work[i,best]>-1.e6
        selected[:,j]=best
        count+=good
        work[abs(bank.z[None,:]-bank.z[best,None])<3.]=-1.e9
    ok=(np.arange(k)<count[:,None])&(aux[1][:,None]>0)
    z=bank.z[selected]
    pick=lambda a:a[i[:,None],selected]
    chosen=pick(score)
    mean=score.mean(1,keepdims=True)
    sd=score.std(1,keepdims=True).clip(.1)
    fields=[pick(a) for a in mats]
    fields.extend([np.broadcast_to(x[:,None],chosen.shape) for x in aux])
    fields.extend([bank.count[selected],bank.ok[selected],chosen-chosen[:,:1],(chosen-mean)/sd,
                   chosen-mean,np.broadcast_to(sd,chosen.shape)])
    for dist in (3.,6.,12.):
        delta=abs(z[:,:,None]-bank.z[None,None,:])
        close=delta<=dist
        gap=score[:,None,:]-chosen[:,:,None]
        fields.extend([np.max(np.where(close,score[:,None,:],-100.),axis=2)-chosen,
                       np.max(np.where(~close,score[:,None,:],-100.),axis=2)-chosen,
                       (close&(gap>=-1.)).sum(2),close.sum(2)])
    data=np.round(np.stack(fields,axis=2),4).astype('f4')
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite input')
    return z,ok,data


def batches(q,banks,ticks=None):
    requested=np.arange(len(q['tick'])) if ticks is None else np.asarray(ticks)
    for level,floor in banks.items():
        ix=requested[q['floor'][requested]==level]
        cache={}
        for start in range(0,len(ix),48):
            ids=ix[start:start+48]
            rows,aux=stack(q,ids,floor,cache)
            yield ids,*shortlist(floor,rows,aux)
