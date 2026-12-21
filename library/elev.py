"""Estimate nonuniform level elevations from training pressures and sparse training floor IDs."""
import numpy as np
from scipy.optimize import least_squares
from tracking.motion import median_pressure
from tracking.source import SITE,read_local

def estimate():
    geo=dict(np.load(SITE/'map.npz'))
    lev=geo['levels']
    A=[];B=[]
    for _,r in read_local('train'):
        y=r['POSI']
        if np.ptp(y[:,3])==0:continue
        pressure=median_pressure(r['PRES'],y[:,0])
        design=np.eye(len(lev))[np.searchsorted(lev,y[:,3])]
        # Remove the unknown session pressure offset. Estimate floor offsets jointly.
        for i in range(len(y)):
            for j in range(i+1,len(y)):
                if y[i,3]==y[j,3] or not np.isfinite(pressure[[i,j]]).all():continue
                A.append((design[j]-design[i])[1:])
                B.append(-8434.5*np.log(pressure[j]/pressure[i]))
    A=np.array(A);b=np.array(B)
    if not len(A) or np.linalg.matrix_rank(A)<len(lev)-1:raise ValueError('Need connected train elevations')
    out=least_squares(lambda v:A@v-b,geo['height']*(lev[1:]-lev[0]),loss='soft_l1',f_scale=.35)
    h=np.r_[0.,out.x]
    if (np.diff(h)<=0).any():raise ValueError('Height order')
    np.savez(SITE/'elev.npz',levels=lev,heights=h)
    print('Pressure calibration',len(b),'pairs',h.round(2))
if __name__=='__main__':estimate()
