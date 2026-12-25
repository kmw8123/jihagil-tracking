"""Build local event clocks from the original validation devices only."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from threadpoolctl import threadpool_limits
from carry_pressure import export
from lift_inertial import signals, review, run
from lift_inertial.signals import prior, prep, require

HERE=Path(__file__).parent.resolve()
PORTABLE=review.read(export.REPORT)
HISTORY=review.read(run.REPORT)


def pressure_model():
    x,y,_,_=prior.rows('train',prior.assignment())
    model,info=prior.fit('augmented',x,y)
    require(info==PORTABLE['forest'] and export.package(model)[1]==PORTABLE['package'],
            'Changed pressure forest')
    return model


def timeline(a,g,p,model):
    sensors=[s for s in (a,g,p) if len(s)]
    start=min(s[0,0] for s in sensors)
    end=max(s[-1,0] for s in sensors)
    require(0<=start<=end and len(a)>0,'Invalid clock')
    first=int(np.ceil(start*2))
    last=int(np.ceil(end*2))
    clock=np.arange(first,last+1)*.5
    tick=np.floor((a[:,0]-a[0,0])*signals.HZ).astype(int)
    known=np.searchsorted(tick,np.arange(1,int(tick[-1])+1))
    received=a[known,0]-start
    # All times share one origin. The clock never participates as a feature.
    source=np.zeros((len(clock),3))
    source[:,0]=clock-start
    if len(p)>=8:
        left=np.searchsorted(p[:,0],clock-12,side='right')
        right=np.searchsorted(p[:,0],clock,side='right')
        rows=[]
        x=[]
        for j in np.flatnonzero(right-left>=8):
            now=clock[j]
            pressure=p[left[j]:right[j]]
            pressure=pressure[pressure[:,1]>0]
            if len(pressure)<8 or now-pressure[-1,0]>1 or pressure[-1,0]-pressure[0,0]<=1:
                continue
            source[j,1]=1
            # Median-bin height change cannot exceed the entire raw span.
            limits=pressure[:,1]
            if 8434.5*np.log(np.max(limits)/np.min(limits))<1.49:
                continue
            def cut(s):
                lo,hi=np.searchsorted(s[:,0],[now-12,now],side='right')
                return s[lo:hi]
            acc=cut(a)
            if not len(acc) or now-acc[-1,0]>1:
                continue
            features=prep.features(acc,cut(g),pressure)
            if abs(features[25])>=1.5 and np.sign(features[25])*features[35]>=.7:
                rows.append(j)
                x.append(features)
        if rows:
            data=np.asarray(x)
            y=prior.predict(model,data)
            candidate=np.zeros(len(clock))
            direction=np.where(y==3,1,np.where(y==4,-1,0))
            candidate[rows]=direction*(np.sign(data[:,25])==direction)
            source[1:,2]=candidate[1:]*(candidate[1:]==candidate[:-1])
    require(np.isfinite(received).all() and np.all(np.diff(received)>=0) and
            (not len(received) or received[-1]<=source[-1,0]),'Bin clock')
    return source,received


def token():
    return ''.join([review.stamp(HERE/'clock.py'),prep.OFFICIAL,prior.INPUTS['validation'],
                    PORTABLE['package']['sha256'],review.stamp(signals.HERE/'signals.py'),
                    review.stamp(Path(prep.__file__)),review.stamp(Path(prior.__file__))])


def fingerprint(obj):
    h=sha256(token().encode('ascii'))
    for k in ('pressure','acc_time','p_ix','a_ix'):
        h.update(np.asarray(obj[k],'<f8').tobytes())
    return h.hexdigest()


def clocks():
    run.verify(HISTORY)
    root=prep.CACHE.resolve()
    path=root/'aicos-lift-clock-v1.npz'
    require(root!=HERE.parent and HERE.parent not in root.parents,'Private cache required')
    if not path.exists():
        model=pressure_model()
        keys=signals.order('validation')
        require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
        press=[]
        acc=[]
        with ZipFile(prep.ARCHIVE) as z:
            for i,name in enumerate(signals.selected(z,keys)):
                parent=name.rsplit('/',1)[0]
                a=prep.read_sensor(z,name,4)
                p=prep.read_sensor(z,parent+'/Barometer.txt',2)
                g=prep.read_sensor(z,parent+'/Gyroscope.txt',4)
                q,t=timeline(a,g,p,model)
                press.append(q)
                acc.append(t)
                if (i+1)%150==0:
                    print('Clock replay',i+1,flush=True)
        arrays=dict(pressure=np.vstack(press),acc_time=np.concatenate(acc),
                    p_ix=np.cumsum([0]+list(map(len,press))),
                    a_ix=np.cumsum([0]+list(map(len,acc))))
        with path.open('xb') as f:
            np.savez_compressed(f,**arrays,digest=fingerprint(arrays))
    with np.load(path,allow_pickle=False) as f:
        data=dict(f)
    require(set(data)=={'pressure','acc_time','p_ix','a_ix','digest'} and
            str(data['digest'])==fingerprint(data),'Private clock mismatch')
    def parts(k,b):
        v=data[b]
        require(len(v)==944 and v[0]==0 and v[-1]==len(data[k]) and np.all(np.diff(v)>=0),'Boundaries')
        return np.split(data[k],v[1:-1])
    return parts('pressure','p_ix'),parts('acc_time','a_ix'),str(data['digest'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        p,a,digest=clocks()
        print(len(p),sum(map(len,p)),sum(map(len,a)),digest)
