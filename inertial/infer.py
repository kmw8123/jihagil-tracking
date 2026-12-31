"""Portable, stateful CNN-GRU inference. One stream per walk; no TF dependency."""
import numpy as np
from scipy.special import expit
from .data import WIDTH, check
from .config import normalize, CHANNELS

def weights(p):
    with np.load(p,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}

def conv(x,kernel,bias):
    # Keras Conv1D is cross-correlation. Use only closed half-second windows.
    n = kernel.shape[0]
    windows = np.lib.stride_tricks.sliding_window_view(x,n,axis=1)[:,::2,:,:]
    out = windows.swapaxes(-1,-2).reshape(len(x),windows.shape[1],-1)
    return np.maximum(0,out@kernel.reshape(-1,len(bias))+bias)

def temporal(x,k,b,d,history):
    before = (k.shape[0]-1)*d
    buf = np.concatenate((history,x))
    y = sum(buf[j*d:j*d+len(x)]@kernel for j,kernel in enumerate(k))
    return np.maximum(y+b,0),buf[-before:].copy()

class Stream:
    def __init__(self, params):
        for key in ('mean','std',*[f'w{i}' for i in range(13)]):
            check(np.isfinite(params[key]).all(), 'Invalid network parameter')
        self.p = params
        self.left = np.zeros((2,77),'f')
        self.right = np.zeros((4,32),'f')
        self.h = np.zeros(32,'f')

    def step(self,x,normalized=False):
        check(x.ndim==2 and x.shape[1]==CHANNELS and len(x)>0 and np.isfinite(x).all(),
              'Expected current half-second features')
        if not normalized:
            x = normalize(x,self.p['mean'],self.p['std'])
        a,b,c,d,e,f,g,k,w,r,bias,v,y = (self.p[f'w{i}'] for i in range(13))
        u = x[:,:WIDTH].reshape(-1,25,6)
        features = conv(conv(u,a,b),c,d).mean(1)
        z = np.concatenate((features,x[:,WIDTH:]),axis=1)
        z,self.left = temporal(z,e,f,1,self.left)
        z,self.right = temporal(z,g,k,2,self.right)
        states = np.empty((len(x),32),'f')
        for i,q in enumerate(z@w+bias[0]):
            gates = self.h@r+bias[1]
            update,reset = np.split(expit(q[:64]+gates[:64]),2)
            candidate = np.tanh(q[64:]+reset*gates[64:])
            self.h = states[i] = update*self.h+(1.-update)*candidate
        out = states@v+y
        return np.column_stack((3.*expit(out[:,0]),.55*np.tanh(out[:,1])))

def audit(params,reference):
    with np.load(reference,allow_pickle=False) as ref:
        x,y = ref['x'],ref['y']
    vec = Stream(params).step(x,True)
    net = Stream(params)
    online = np.vstack([net.step(row[None],True) for row in x])
    for a in (vec,online):
        np.testing.assert_allclose(a,y,rtol=0,atol=3e-6)
    return float(max(np.max(abs(o-y)) for o in (online,vec)))
