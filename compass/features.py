"""Causal attitude fusion and memory-efficient weak supervision."""
from .prepare import STORE,HERE
from indoor24.ingest import CACHE
from indoor24.train import speed
import json,sys
from scipy.signal import lfilter
import numpy as np

def observe(a,o):
    t=o['t'];turn=o['turn']
    orientation=np.cumsum(turn)
    hist=orientation[:,None]+turn[:,None]*(np.arange(1,26)/25-1)
    grid=t[:,None]+np.arange(-24,1)*.02
    if not len(a):a=np.array([[-10.,0.,0.,0.]])
    index=np.searchsorted(a[:,0],grid,side='right')-1
    ok=(index>=0)&(grid-a[index,0]<=.16)
    x,y,z=a[index,1:].transpose(2,0,1)
    w=np.sqrt(np.maximum(0.,1-x*x-y*y-z*z))
    top=2*(x*y-w*z)+1j*(1-2*(x*x+z*z))
    # A timestamped compass observation and gyro rotation together estimate
    # the global bearing of our relative gyro frame. The filter sees only past samples.
    relative=top*np.exp(-1j*hist)*ok
    phase=relative.mean(1)
    tilt=(ok*2*(y*z+w*x)).mean(1)
    roll=(ok*2*(x*z-w*y)).mean(1)
    filt=lfilter([.25],[1.,-.75],phase)
    confidence=abs(filt)/np.maximum(.01,lfilter([.25],[1.,-.75],np.ones(len(t))))
    mean=np.exp(1j*(orientation-.5*turn+np.angle(filt)))
    diff=phase*np.exp(-1j*np.angle(filt))
    x=np.column_stack([o["X"][:,:86],tilt,roll,confidence,abs(phase),diff.real,diff.imag,
                         np.clip(turn,-1,1),ok.mean(1)])
    return x.astype('f'),mean,confidence

def rows(part):
    with np.load(STORE/(part+'.npz')) as attitude:
        order=sorted([r for r in json.loads((CACHE/'usable.json').read_text()) if r['part']==part],key=lambda r:r['key'])
        assert len(order)==len(attitude.files)
        for row in order:
            k=row['key']
            if part=='test':
                from indoor24.prepare import transform
                with np.load(CACHE/'records'/part/(k+'.npz')) as r:o=transform(dict(r))
            else:
                with np.load(CACHE/'features'/part/(k+'.npz')) as f:o=dict(f)
            yield row,o,attitude[k]

def collect(part):
    if part not in ('train','validation'):raise ValueError(part)
    xx=[];aa=[];nn=[];dd=[]
    for i,(row,o,raw) in enumerate(rows(part)):
        if not len(o['t']):continue
        x,az,confidence=observe(raw,o)
        events=o['y'];ix=np.searchsorted(o['t'],events[:,0],side='right')
        for diff,l,h in zip(np.diff(events,axis=0),ix,ix[1:]):
            dt=diff[0];z=complex(*diff[1:])
            if dt<1.5 or dt>90 or h-l<1.7*dt or abs(z)>3.8*dt or o['valid'][l:h].mean()<.85:continue
            xx.append(x[l:h]);aa.append(az[l:h]);nn.append(h-l);dd.append(z)
        if i%1500==0:print(i,part,flush=True)
    data=dict(x=np.vstack(xx),ang=np.concatenate(aa),n=np.array(nn),d=np.array(dd))
    np.savez(STORE/(part+'_pack.npz'),**data)
    print(part,len(nn),len(data['x']),flush=True)

if __name__=='__main__':collect(sys.argv[1])
