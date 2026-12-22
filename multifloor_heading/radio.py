"""Optional pre-surveyed radio anchors. No radio identifiers are read in this module."""
from pathlib import Path
import numpy as np
from tracking.source import LOCAL
from tracking.train import xy

def anchors(year,name,geo,t):
    root=LOCAL/year
    with np.load(root/'train/train-000.npz') as z:
        origin=z['POSI'][0]
    file=root/'signalstudy'/('pred-'+name.split('-')[-1]+'.npz')
    with np.load(file) as f:
        radio=f['online'].copy()
        seconds=f['t']
    # Align metric origins using a training reference. Keep the actual scan timestamp.
    radio[:,:2]*=[np.cos(np.deg2rad(geo['origin'][0]))/np.cos(np.deg2rad(origin[1])),1]
    radio[:,:2]+=xy(origin[None],geo['origin'])[0]
    ix=np.searchsorted(seconds,t,side='right')-1
    valid=(ix>=0)&(t-seconds[ix]<=.501)
    return np.where(valid[:,None],radio[ix],np.array([np.nan,np.nan,np.nan,0]))

def correct(data,reference,radio,pressure):
    # Transport prior independent radio fixes to this time using IMU displacements.
    # Repeated scans are correlated. Each is discounted by elapsed time.
    n=len(radio)
    speed=.5*(.65*data['old']+.35*data['new'])
    path=np.cumsum(speed*data['gyro'])
    rf=radio[:,0]+1j*radio[:,1]
    c=radio[:,3]
    direct=radio[:,:3].copy()
    direct[c<1e-6]=np.nan
    f=direct.copy()
    if pressure:f[:,2]=data['floor']
    base=reference[:,0]+1j*reference[:,1]
    out=reference.copy()
    blended=reference.copy()
    for i in range(n):
        ix=np.arange(max(0,i-30),i+1)
        good=(c[ix]>=.015)&np.isfinite(rf[ix])
        ix=ix[good]
        if not len(ix):continue
        origin=rf[ix]
        gap=i-ix
        offset=(path[i]-path[ix])*np.exp(1j*np.angle(data['az'][i]))
        estimated=origin+offset
        weights=(c[ix]**.6)*np.exp(-gap/10.)
        if pressure:weights*=np.where(radio[ix,2]==data['floor'][i],1.,.12)
        # Select a dense local cluster before averaging across possible corridors.
        agreement=(abs(estimated[:,None]-estimated)<6.)&(radio[ix,2,None]==radio[ix,2])
        rank=agreement@weights
        select=np.argmax(rank+.03*weights)
        w=weights*agreement[select]
        w/=w.sum()
        candidate=w@estimated
        floor=data['floor'][i] if pressure else radio[ix[select],2]
        if not np.isfinite(base[i]):continue
        out[i]=[candidate.real,candidate.imag,floor]
        # A nearby map estimate helps sub-corridor resolution; downweight a distant one.
        q=candidate+(base[i]-candidate)*(.45/(1+(abs(base[i]-candidate)/7)**2))
        blended[i]=[q.real,q.imag,floor]
    for a in (f,out,blended):a[~data['valid']]=np.nan
    return dict(radio_current=direct,pressure_priority=f,transport=out,blend=blended)
