"""Small stride-2 temporal convolutions. Batched rows do not share statistics."""
import numpy as np
from . import check

SPECS={'now':((28,32),(32,24),(24,3)),
       'time':((56,16),(32,16),(32,16),(32,24),(24,3))}
EPOCHS=20
SEED=714390


def init(kind,rng):
    return [(rng.normal(0.,(1./a)**.5,(a,b)).astype('f4'),np.zeros(b,'f4')) for a,b in SPECS[kind]]


def forward(x,params):
    layers=[]
    for j,(w,b) in enumerate(params):
        a=x.reshape(-1,len(w))
        u=a@w+b
        x=np.tanh(u) if j<len(params)-1 else u
        layers.append((a,x))
    return x,layers


def gradient(params,layers,target,weight):
    error=layers[-1][1]-target
    d=error*weight
    grads=[]
    for j in range(len(params)-1,-1,-1):
        x,y=layers[j]
        if j<len(params)-1:
            d=d*(1.-y*y)
        grads.append((x.T@d,d.sum(0)))
        if j>0:
            d=(d@params[j][0].T).reshape(layers[j-1][1].shape)
    return grads[::-1]


def update(params,m,v,grads,t,rate):
    alpha=rate*(1.-.999**t)**.5/(1.-.9**t)
    for row,pairs in enumerate(grads):
        for k,g in enumerate(pairs):
            a,b,p=m[row][k],v[row][k],params[row][k]
            a*=.9
            a+=.1*g
            b*=.999
            b+=.001*(g*g)
            p-=alpha*a/(np.sqrt(b)+1.e-8)


def train(kind,x,y,weight,take):
    rng=np.random.default_rng(SEED)
    params=init(kind,rng)
    def zeros():
        return [(a*0.,b*0.) for a,b in params]
    m,v=zeros(),zeros()
    t=0
    # Equalize training examples per marker; emphasize relative rather than absolute utility.
    wt=(weight/weight[take].mean())[:,None]*np.array([[1.,.18,.18]],'f4')/768.
    if kind=='now':
        x=x[:,:1]
    for epoch in range(EPOCHS):
        order=rng.permutation(take)
        for a in range(0,len(order),768):
            i=order[a:a+768]
            _,layers=forward(x[i],params)
            g=gradient(params,layers,y[i],wt[i])
            t+=1
            update(params,m,v,g,t,.003 if epoch<14 else .0009)
    check(all(np.isfinite(a).all() for layer in params for a in layer),'Diverged')
    return params


def predict(kind,params,x):
    check(kind in SPECS and x.ndim==3 and x.shape[1:]==(16,28) and np.isfinite(x).all(),'Frame shape')
    if not len(x):
        return np.empty((0,3))
    if kind=='now':
        x=x[:,:1]
    return np.vstack([forward(x[j:j+1536],params)[0] for j in range(0,len(x),1536)])


def pack(params):
    return [[a.tolist(),b.tolist()] for a,b in params]


def unpack(kind,values):
    check(kind in SPECS and len(values)==len(SPECS[kind]),'Network')
    params=[]
    for (a,b),(i,j) in zip(values,SPECS[kind],strict=True):
        w,c=np.array(a,'f4'),np.array(b,'f4')
        check(w.shape==(i,j) and c.shape==(j,) and np.isfinite(w).all() and np.isfinite(c).all(),'Weights')
        params.append((w,c))
    return params
