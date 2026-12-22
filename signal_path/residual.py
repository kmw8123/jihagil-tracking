"""Estimate a bounded horizontal offset by sharing one regressor over eight local directions."""
import numpy as np
from .prepare import HERE,ROOT,YEARS,load,checksum,verify
from .texture import RING
from .train import example_cache,model


def label(err):
    # Only used for real training fixes. Distances on the inner ring encode both axes.
    r=1.75
    along=(err[:,:1]**2+r*r-err[:,1:9]**2)/(2*r)
    target=(along@RING)*.25
    np.testing.assert_allclose(abs(target),err[:,0],atol=1.e-6,rtol=0.)
    return target


def design(x):
    if x.ndim!=3 or x.shape[1]!=25 or not np.isfinite(x).all():raise ValueError('Unexpected evidence')
    n=len(x)
    rings=x[:,1:].reshape(n,3,8,-1)
    # Keep the underlying signals at three radii, their differences from the center
    # and the opposite direction. Do not include the angle sign as an identity.
    idx=[1,2,4,5,6,7,8]+list(range(9,24))+list(range(40,55))
    block=rings[:,:,:,idx]
    full=block[:,1]
    a=block[:,:,:,7:]
    difference=a-np.roll(a,4,axis=2)
    parts=[full,a[:,1]-x[:,0:1,idx[7:]],difference[:,0],difference[:,1],difference[:,2]]
    return np.concatenate(parts,axis=2).astype('f4')


def forward(x,net):
    h=np.tanh(x@net['kernel']+net['bias'])
    u=(h@net['weight'])@RING*.25
    return u,h


def gradient(x,y,net):
    z,h=forward(x,net)
    residual=z-y
    scale=3.**2
    loss=np.mean(np.log1p(abs(residual)**2/scale))
    dz=2.*residual/(scale+abs(residual)**2)/len(x)
    du=(.25*(dz[:,None]*RING.conj()).real).astype(x.dtype)
    inner=du[:,:,None]*net['weight']*(1.-h*h)
    return loss,dict(weight=(du[:,:,None]*h).sum((0,1)),bias=inner.sum((0,1)),
             kernel=x.reshape(-1,x.shape[2]).T@inner.reshape(-1,inner.shape[2]))


def scaled(x,net):
    return np.clip((x-net['mean'])/net['std'],-4.,4.)


def predict(x,net):
    z=forward(scaled(design(x),net),net)[0]
    return z*np.minimum(1.,5./abs(z).clip(1.e-8))


def fit(x,y,epochs=24):
    rng=np.random.default_rng(27305)
    net=dict(mean=x.mean((0,1)),std=x.std((0,1)).clip(.002),
             kernel=(rng.standard_normal((x.shape[2],24))*.06).astype('f4'),
             bias=np.zeros(24,'f4'),weight=(rng.standard_normal(24)*.1).astype('f4'))
    x=scaled(x,net)
    m={k:np.zeros_like(net[k]) for k in ('kernel','bias','weight')}
    v={k:t.copy() for k,t in m.items()}
    curve=[]
    step=0
    for _ in range(epochs):
        order=rng.permutation(len(x))
        values=[]
        for i in range(0,len(x),96):
            j=order[i:i+96]
            loss,g=gradient(x[j],y[j],net)
            step+=1
            values.append(loss)
            for name,t in g.items():
                t+=.0003*net[name]
                m[name]=.9*m[name]+.1*t
                v[name]=.999*v[name]+.001*t*t
                net[name]-=.0025*(m[name]/(1.-.9**step))/(np.sqrt(v[name]/(1.-.999**step))+1.e-7)
        curve.append(round(float(np.mean(values)),6))
    return net,curve


def lock():
    return {n:checksum(ROOT/n) for n in ('signal_path/residual.py','signal_path/REGRESS.md',
          'signal_path/validation.json','signal_path/examples.json','signal_path/train_lock.json')}


if __name__=='__main__':
    verify(HERE/'residual_lock.json',lock())
    rows=[load(example_cache(yr)) for yr in YEARS]
    x,e,a=(np.concatenate([r[k] for r in rows]) for k in ('x','err','aug'))
    z=design(x)
    target=label(e)
    info={}
    for k,use in [('offset',a==0),('jitter',a>=0)]:
        net,curve=fit(z[use],target[use])
        digest=model(net,HERE/f'{k}.npz')
        error=abs(predict(x[use],net)-target[use])
        info[k]=dict(rows=len(error),width=z.shape[2],sha256=digest,
             training_only=int((error<=5.).sum()),loss=curve)
        print(k,info[k]['training_only'],curve[0],curve[-1],flush=True)
    verify(HERE/'residual.json',info)
