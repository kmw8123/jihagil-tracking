"""Optional online walking-axis estimate. No pose, location or compass inputs."""
import numpy as np
from .heading import estimate, _stream, _motion, _unit


def corrections(acc,gyro,t,start):
    """Estimate relative offset from phone pointing axis using recent step rhythm.

    The quadrature component of horizontal acceleration at the vertical gait
    frequency approximates the fore-aft swing. Straight phone orientation and
    coherent vibration are needed. Ignore ambiguous lateral or backward cases.
    """
    t,ticks,j,r,up=_motion(acc,gyro,t,start)
    h=estimate(acc,gyro,t,start)
    at,ar,av=_stream(acc)
    gt,gr,_=_stream(gyro)
    ix=np.searchsorted(gt,at,side='right')-1
    # Pair each accelerometer sample only with a gyro already delivered
    # when that sample arrived. A later gyro must not rewrite the pairing.
    ix=np.minimum(ix,np.searchsorted(gr,ar,side="right")-1)
    keep=ix>=0
    ix=ix[keep]
    at=at[keep]
    ar=np.maximum(ar[keep],gr[ix])
    vec=np.einsum('nij,nj->ni',r[ix],av[keep])
    side=_unit(np.cross(-r[j[0],:,2],up[0]))
    cols=vec@np.column_stack([side,np.cross(up[0],side),up[0]])
    frequencies=np.arange(1.4,2.61,.1)
    offset=np.zeros(len(t))
    quality=np.zeros(len(t),bool)
    first=np.searchsorted(t,start)
    bias=0.
    for i in range(first,len(t)):
        if t[i]-start<3.:
            continue
        b=ar.searchsorted(t[i],side='right')
        l=ar.searchsorted(t[i]-3.,side='right')
        mean=np.mean(h[max(first+1,i-5):i+1])
        # Let unrefreshed offsets decay smoothly at corners and stops.
        bias*=np.exp(-(t[i]-t[i-1])/5.)
        if b-l>=95 and abs(mean)>.98 and at[b-1]-at[l]>2.5:
            u=at[l:b]-at[b-1]
            w=np.hanning(len(u))
            x=cols[l:b]-np.average(cols[l:b],axis=0,weights=w)
            spectrum=np.exp(-2j*np.pi*frequencies[:,None]*u[None,:])@(x*w[:,None])/w.sum()
            z=spectrum[np.argmax(abs(spectrum[:,2]))]
            relative=z*np.conj(z[-1])/max(abs(z[-1]),1.e-8)
            axis=relative[0].imag+1j*relative[1].imag
            delta=np.angle(axis/mean)
            if abs(z[2])>.25 and abs(axis)>.20 and abs(delta)<np.pi/4:
                bias+=.25*(delta-bias)
                quality[i]=True
        offset[i]=bias
    return h,offset,quality


def walk(acc,gyro,t,start):
    h,offset,_=corrections(acc,gyro,t,start)
    return h*np.exp(.5j*offset)
