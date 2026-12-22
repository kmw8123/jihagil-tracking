"""Shared nonlinear scorer. Learn the density of a true training mark from competing centers."""
import numpy as np


def normalize(x,mask,net):
    return np.where(mask[...,None],np.clip((x-net['mean'])/net['std'],-5.,5.),0.).astype('f4')


def softmax(logits,mask):
    val=np.where(mask,logits,-np.inf)
    high=np.max(val,axis=1,keepdims=True)
    raw=np.exp(val-np.where(np.isfinite(high),high,0.))
    return raw/raw.sum(1,keepdims=True).clip(1.e-20)


def evaluate(x,net):
    hidden=np.tanh(x@net['kernel']+net['bias'])
    return hidden@net['weight'],hidden


def infer(x,mask,net):
    score,_=evaluate(normalize(x,mask,net),net)
    return softmax(score,mask)


def cost_and_gradient(x,mask,kernel,net):
    logit,state=evaluate(x,net)
    w=softmax(logit,mask)
    # -log of the mass of the target under an isotropic mixture. Far-away
    # examples carry little gradient when none of the proposed centers is useful.
    prob=(w*kernel).sum(1,keepdims=True)+.001
    loss=-np.mean(np.log(prob))
    diff=(w-w*(kernel+.001)/prob)/len(x)
    inner=diff[:,:,None]*net['weight']*(1.-state*state)
    grads=dict(weight=(diff[:,:,None]*state).sum((0,1)),bias=inner.sum((0,1)),
               kernel=x.reshape(-1,x.shape[-1]).T@inner.reshape(-1,inner.shape[-1]))
    return loss,grads


def train(x,mask,error,epochs=32):
    if x.shape[:2]!=mask.shape or mask.shape!=error.shape or not mask.any(1).all():
        raise ValueError('Missing training position candidates')
    rng=np.random.default_rng(79311)
    obs=x[mask].astype(float)
    net=dict(mean=obs.mean(0).astype('f4'),std=obs.std(0).clip(.001).astype('f4'),
             kernel=(rng.standard_normal((x.shape[2],24))*.12).astype('f4'),
             bias=np.zeros(24,'f4'),weight=(rng.standard_normal(24)*.06).astype('f4'))
    x=normalize(x,mask,net)
    target=(.65*np.exp(-.5*(error/3.)**2)+.35*(error<=5.)).astype('f4')
    first={k:np.zeros_like(net[k]) for k in ('kernel','bias','weight')}
    second={k:np.zeros_like(v) for k,v in first.items()}
    n=0
    curve=[]
    for epoch in range(epochs):
        index=rng.permutation(len(x))
        costs=[]
        for i in range(0,len(index),96):
            take=index[i:i+96]
            loss,grad=cost_and_gradient(x[take],mask[take],target[take],net)
            costs.append(float(loss))
            n+=1
            for k in grad:
                g=grad[k]+.0002*net[k]
                first[k]=.9*first[k]+.1*g
                second[k]=.999*second[k]+.001*g*g
                net[k]-=.003*(first[k]/(1.-.9**n))/(np.sqrt(second[k]/(1.-.999**n))+1.e-7)
        curve.append(round(float(np.mean(costs)),5))
    return net,curve
