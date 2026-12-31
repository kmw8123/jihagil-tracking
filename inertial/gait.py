"""Frozen 2/4 second rhythm features, peak detector, stride and speed correction."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.signal import butter, sosfilt, lfilter

def avg(x,a):return lfilter([a],[1.,a-1.],x)
def peak_channels(acc,start,n):
    # Zero-order hold. A local maximum is observed on the first falling sample, not at the peak.
    if n<1:raise ValueError('grid size')
    if n==1 or not len(acc):return np.zeros((n,3))
    t=start+np.arange(1,25*(n-1)+1)*.02
    src=acc[:,0]
    k=src.searchsorted(t,'right')-1
    valid=(k>=0)&(t-src[k]<=.14)&(src[k]>=start)
    mag=np.where(valid,np.linalg.norm(acc[k,1:],axis=1)-9.80665,0.)
    sos=butter(2,(.75,3.7),btype='bandpass',fs=50,output='sos')
    f=sosfilt(sos,np.clip(mag,-14.,14.))
    rms=np.sqrt(avg(f*f,.025))
    cand=np.flatnonzero((f[1:-1]>=np.maximum(.48,.83*rms[1:-1]))&(f[1:-1]>f[:-2])&
                         (f[1:-1]>=f[2:])&valid[:-2]&valid[1:-1]&valid[2:])+2
    last=-100
    peaks=np.zeros(len(f))
    for j in cand:
        if j-last>=15:peaks[j]=1.;last=j
    # Missing ticks do not generate peak evidence. After a gap the pace is shrunk to the prior.
    block=lambda z: np.r_[0.,z.reshape(-1,25).sum(1)]
    count=block(peaks)
    intensity=np.sqrt(block(f*f)/25)
    coverage=block(valid.astype(float))/25.
    return np.column_stack([count,intensity,coverage])

def bands(acc,start,n):
    t=start+np.arange(1,25*(n-1)+1)*.02
    i=acc[:,0].searchsorted(t,'right')-1
    ok=(i>=0)&(acc[i,0]>=start)&(t-acc[i,0]<=.14)
    signal=np.where(ok,np.linalg.norm(acc[i,1:],axis=1)-9.80665,0.)
    if len(signal):signal=sosfilt(butter(2,[.6,4.5],btype='bandpass',fs=50,output='sos'),signal)
    def frames(v,w):
        return np.lib.stride_tricks.sliding_window_view(np.pad(v,(w,0)),w)[::25]
    amp=[];rh=[];control=[np.ones(n)]
    for width in [100,200]:
        h=frames(signal,width);cov=frames(ok,width).mean(axis=1)
        control.append(cov)
        rms=np.sqrt((h*h).mean(axis=1))
        peak=np.max(abs(h),axis=1)
        amp.extend([rms,np.log1p(rms),np.abs(h).mean(axis=1),peak,np.log1p(peak),rms**2])
        # Normalize per observation window to remove global amplitude.
        z=h/np.maximum(rms[:,None],1.e-10)
        corr=np.fft.irfft(np.abs(np.fft.rfft(z,n=width*2))**2,n=width*2)[:,15:66]/width
        k=np.argmax(corr,axis=1)
        val=corr.max(axis=1)
        hz=50./(15+k)
        spectrum=abs(np.fft.rfft(z*np.hanning(width),n=256))[:,4:21]**2
        power=spectrum/np.maximum(spectrum.sum(axis=1,keepdims=True),1.e-10)
        dom=(np.argmax(power,axis=1)+4)*50./256
        rh.extend([val,hz*val,np.square(hz)*val,power.max(axis=1),dom*power.max(axis=1),
                   (power**2).sum(axis=1)])
        rh.extend(corr[:,::4].T);rh.extend(power.T)
    common=np.column_stack(control)
    amp=np.column_stack(amp);rh=np.column_stack(rh)
    return {'time':common,'strength':np.c_[common,amp],'rhythm':np.c_[common,rh],
            'both':np.c_[common,amp,rh]}

def inputs(acc,start,n):
    data=np.asarray(acc,dtype=float)
    if data.size==0:data=np.empty((0,4))
    if data.ndim!=2 or data.shape[1]!=4 or not np.isfinite(data).all() or np.any(np.diff(data[:,0])<0):
        raise ValueError('expected finite ordered t,x,y,z acceleration in SI units')
    if len(data)==0:data=np.array([[start-1.,0.,0.,0.]])
    peaks=peak_channels(data,start,n)
    b=bands(data,start,n)
    # From stage11 rhythm schema. 3 clock columns and two sets of
    # (6 autocorrelation/frequency summaries, 13 lags, 17 spectral bins).
    x=b['rhythm']
    assert x.shape==(n,75)
    x[:,[4,5,7,40,41,43]]/=3.
    return x,peaks

def weak(x,peaks):
    count,intensity,available=peaks.T
    # Half-second causal frames. No annotations of individual steps are available.
    target=lfilter(np.ones(8)*.25,[1.],count)
    use=(x[:,2]>.97)&(target>=.75)&(target<=3.25)&(x[:,39]>.22)
    return use,target

def describe(x,peaks,p,coef):
    count,intensity,available=peaks.T
    v=2*abs(np.diff(p,prepend=p[0]))
    amplitude=avg(np.clip(intensity,0.,5.),.4)
    vmean=avg(np.clip(v,0.,3.5),.4)
    period=np.clip(x@np.asarray(coef),.72,3.25)
    live=(v>.12)&(available>=.68)&(amplitude>=.14)&(x[:,1]>.45)
    support=np.clip(.45*x[:,3]+.55*x[:,39],0.,1.)
    # Concentrated periodicity and agreement with event rate increase trust.
    events=np.clip(2*avg(count,.32),0.,3.25)
    agreement=np.exp(-abs(events-period))
    cadence=np.where(live,.68*period+.32*events,0.)
    conf=live*x[:,1]*np.clip((.22+support)*(.6+.4*agreement),0.,1.)
    r=cadence-1.75
    u=np.clip(amplitude-1.,-1.,2.)
    expected=np.clip(vmean/np.maximum(cadence,.72),.30,1.20)
    step_matrix=np.column_stack([np.ones(len(v)),r,u,r*r,u*r,
                   expected-.68,np.clip(vmean-1.2,-1.2,1.3),
                   np.tanh(intensity-amplitude),support-.45,agreement-.5])
    return dict(base=v,design=step_matrix,cadence=cadence,confidence=conf)

def combine(descriptor,beta,ratio):
    x=descriptor
    hz=x['cadence']
    stride=np.where(hz>0.,np.clip(x['design']@np.asarray(beta),.25,1.3),0.)
    net=x['base']
    speed=net+ratio*x['confidence']*(hz*stride-net)
    return dict(speed=np.maximum(speed,0.),cadence=hz,stride=stride,confidence=x['confidence'])


@lru_cache(None)
def frozen():
    return json.loads(Path(__file__).with_name("rhythm.json").read_text(encoding="utf8"))

def predict(acc,start,p):
    """Inputs are [elapsed time, ax, ay, az], origin time and cumulative complex metres at 2 Hz."""
    p=np.asarray(p,dtype=complex)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or not np.isfinite(start):
        raise ValueError('nonempty finite 2 Hz inertial series and scalar origin required')
    m=frozen()
    return combine(describe(*inputs(acc,start,len(p)),p,m['rhythm']),m['step'],m['mix'])
