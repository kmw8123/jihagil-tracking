"""Spatial non-maximum suppression from the existing joint position distribution."""
import numpy as np
from scipy.sparse import csr_matrix
from station_radius import network
from motion_radius import learn
from . import K


class Atlas:
    def __init__(self,net):
        self.net=net
        centres=net['centres']
        self.floor=centres[:,0]
        self.z=centres[:,1]+1j*centres[:,2]
        d=network.distances(centres,centres)
        kernel=.65*(d<=5.)+.35*np.exp(-.5*(d/2.8)**2)
        kernel[kernel<.0001]=0.
        self.support=csr_matrix(kernel)
        self.exclude=d<6.
        self.power=csr_matrix(kernel**3)
        self.position=csr_matrix(kernel**3*self.z[None,:])

    def decode(self,p,levels):
        if p.shape!=(len(levels),len(self.z)) or not np.isfinite(p).all() or (p<0.).any():
            raise ValueError('Bad posterior')
        score=(self.support@p.T).T
        denom=(self.power@p.T).T
        numerator=(self.position@p.T).T
        score[self.floor[None,:]!=levels[:,None]]=0.
        out=np.zeros((len(levels),K),complex)
        w=np.zeros(out.shape)
        for j in range(K):
            k=score.argmax(1)
            rows=np.arange(len(k))
            valid=(score[rows,k]>0.)&(denom[rows,k]>1.e-12)
            ii=rows[valid]
            ix=k[valid]
            out[ii,j]=numerator[ii,ix]/denom[ii,ix]
            w[ii,j]=score[ii,ix]
            score[self.exclude[k]]=0.
        return out,w

    def infer(self,w,v,f,keys,mode):
        x=learn.features(w,v,f,keys,mode)
        p=network.forward(x,self.net)[-1]
        return self.decode(p,f)
