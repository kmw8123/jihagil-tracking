"""On-device clock and reference alignment. Never expose labels to the feature functions."""
from pathlib import Path
import sys
from zipfile import ZipFile
from hashlib import sha256
from threadpoolctl import threadpool_limits
import numpy as np
from lift_distance import segments as past
from lift_inertial import model,signals,review,run
from lift_inertial.signals import prep,require

HERE=Path(__file__).resolve().parent
def checksum():
    return sha256((review.stamp(HERE/'PLAN.md')+review.stamp(HERE/'samples.py')+
                   past.stamp()+prep.OFFICIAL).encode()).hexdigest()

def pressure_height(pressure,clock):
    out=np.full(len(clock),np.nan)
    if len(pressure)==0:
        return out
    origin=np.median(pressure[pressure[:,0]<=pressure[0,0]+1,1])
    lo=np.searchsorted(pressure[:,0],clock-1,side='right')
    hi=np.searchsorted(pressure[:,0],clock,side='right')
    for i in np.flatnonzero(hi-lo>=3):
        cut=pressure[lo[i]:hi[i]]
        if clock[i]-cut[-1,0]<=.5:
            out[i]=-8434.5*np.log(np.median(cut[:,1])/origin)
    return out

def milestones(t,h,dy):
    def consecutive(ok):
        yes=ok[:-2]&ok[1:-1]&ok[2:]&((t[2:]-t[:-2])<=1.25)&(t[1:-1]>t[:-2])&(t[2:]>t[1:-1])
        k=np.flatnonzero(yes)
        return float(t[k[0]]) if len(k) else np.inf
    if not np.isfinite(dy):
        return np.inf,np.inf
    start=consecutive(h*np.sign(dy)>=.9)
    finish=consecutive((abs(h-dy)<=.9)&(t>=start+1.))
    return start,finish

def make(part,d,truth):
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
    raw,_=signals.cache(part)
    baseline=None
    if part=='validation':
        x,y,_,_=past.masks('train')
        baseline,info=model.fit(x,y)
        require(info['weights']==d['models'][0],'Frozen model')
    total=len(raw)
    old=np.full((total,3),np.nan)
    output=[]
    with ZipFile(prep.ARCHIVE) as z:
        paths=signals.selected(z,signals.order(part))
        for i,path in enumerate(paths):
            a=prep.read_sensor(z,path,4)
            ticks=np.floor((a[:,0]-a[0,0])*4).astype(int)
            received=a[np.searchsorted(ticks,np.arange(1,int(ticks[-1])+1)),0]-a[0,0]
            require(len(received)==len(raw[i]),'Observation clock mismatch')
            t=received[1::2]
            h=np.full(len(t),np.nan)
            if np.isfinite(d['y'][i]):
                p=prep.read_sensor(z,path.rsplit('/',1)[0]+'/Barometer.txt',2)
                kind,dy=past.reference(a,p,truth[i])
                require(kind=='eligible' and abs(dy-d['y'][i])<1.e-7,'Changed reference')
                h=pressure_height(p,t+a[0,0])
                if baseline is not None and np.isfinite(d['x'][i]).all():
                    hp=model.pairs(raw[i])
                    pick=past.first(hp,model.predict(baseline,[hp])[0],received,a[-1,0]-a[0,0])
                    require(pick and pick[0]==d['sign'][i],'Missing old event')
                    np.testing.assert_array_equal(past.channels(raw[i],pick),d['x'][i])
                    end=received[pick[2]-1]
                    old[i]=[end,pick[0],pressure_height(p,np.array([end+a[0,0]]))[0]]
            output.append(np.c_[t,h])
            if i%300==299:print(part,'aligned',i+1,flush=True)
    return np.vstack(output),np.cumsum([0]+[len(v) for v in output]),old

def read(part):
    require(part in ('train','validation'),'Wrong split')
    d,truth,people=past.load(part)
    cache=prep.CACHE.resolve()
    require(cache!=HERE.parent and HERE.parent not in cache.parents,'Private cache only')
    token=checksum()
    path=cache/f'lift-phase-{part}-{token[:16]}.npz'
    if not path.exists():
        with threadpool_limits(limits=1):
            packet,ix,old=make(part,d,truth)
        dig=sha256(packet.tobytes()+ix.tobytes()+old.tobytes()).hexdigest()
        with path.open('xb') as f:
            np.savez_compressed(f,packet=packet,ix=ix,old=old,token=np.array(token),digest=np.array(dig))
    with np.load(path,allow_pickle=False) as f:
        packet,ix,old=f['packet'],f['ix'],f['old']
        require(str(f['token'])==token and sha256(packet.tobytes()+ix.tobytes()+old.tobytes()).hexdigest()
                ==str(f['digest']),'Cache mismatch')
    timelines=np.split(packet,ix[1:-1])
    require(len(timelines)==len(truth)==len(old),'Shape mismatch')
    return timelines,old,d['y'],truth,people,d['fold']

if __name__=='__main__':
    data=read(sys.argv[1])
    print('Aligned',len(data[0]))
