"""Supervise the integral of an IMU velocity field with height differences between markers."""
import os
for k in ('TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='2' if k.startswith('TF_NUM_INTRA') else '1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np
import json
from .model import DILATIONS,PAST,MAX_STEP,features,HERE,forward
from floorflow.train import data,YEARS
from tracking.source import dump

SEED=41762
WIDTH=24
EPOCHS=32
LENGTH=160
SIZE=64

def examples():
    sessions=list(data('train'))
    assert len(sessions)==289
    xs=np.vstack([features(o)[o['valid']] for _,y,o in sessions])
    mean=xs.mean(axis=0)
    std=np.maximum(xs.std(axis=0),1e-5)
    X=[];M=[];Y=[];A=[];K=[]
    summary={yr:dict(records=0,intervals=0,change=0,pressure_guided=0,excluded=0) for yr in YEARS}
    for year,y,o in sessions:
        stats=summary[year]
        stats['records']+=1
        z=np.clip((features(o)-mean)/std,-5.,5.)
        z[~o['valid']]=0
        # Velocity profiles are weak *training targets*. No pressure in model input.
        t=o['t']
        h=-8434.5*np.log(o['p']/1000)
        pos=t.searchsorted(y[:,0],side='right')
        for a,b,d in zip(pos[:-1],pos[1:],np.diff(y[:,3])):
            m=b-a
            if m<3 or m>LENGTH or o['valid'][a:b].mean()<.8:
                stats['excluded']+=1
                continue
            seq=np.zeros((PAST+LENGTH,len(mean)),np.float32)
            prev=max(0,a-PAST)
            seq[PAST+prev-a:PAST+m]=z[prev:b]
            mask=np.zeros(LENGTH,np.float32)
            mask[:m]=o['valid'][a:b]
            truth=np.array([max(-d,0.),max(d,0.)],np.float32)
            profile=np.zeros((LENGTH,2),np.float32)
            confidence=0.
            if d:
                k=np.arange(a+1,b+1)
                step=(h[np.minimum(k+2,len(h)-1)]-h[np.maximum(k-6,0)])*np.sign(d)
                if np.isfinite(step).all() and np.nanmax(step)>.75:
                    mass=np.maximum(step-.18,0.)*mask[:m]
                    if mass.sum()>0:
                        profile[:m]=truth*.9*(mass/mass.sum())[:,None]+truth*.1/m
                        confidence=1.
                        stats['pressure_guided']+=1
            stats['intervals']+=1
            stats['change']+=int(d!=0)
            X.append(seq);M.append(mask);Y.append(truth);A.append(profile);K.append(confidence)
    return (np.array(X),np.array(M),np.array(Y),np.array(A),np.float32(K)),mean,std,summary

def train():
    if (HERE/'weights.npz').exists():raise FileExistsError('Train in a separate working copy')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng=np.random.default_rng(SEED)
    arrays,mean,std,summary=examples()
    X,M,Y,A,K=arrays
    print('segments',len(X),summary,flush=True)
    params={}
    def variable(key,value):params[key]=tf.Variable(np.float32(value))
    width=X.shape[2]
    for i in range(len(DILATIONS)):
        variable('k'+str(i),rng.normal(0,np.sqrt(2/(3*width)),(3,width,WIDTH)))
        variable('b'+str(i),np.zeros(WIDTH))
        width=WIDTH
    variable('out',rng.normal(0,.12,(WIDTH,3)))
    variable('bias',[0.,-3.,-3.])
    optimizer=tf.keras.optimizers.Adam(learning_rate=.002,clipnorm=2.)
    def call(x):
        for i,skip in enumerate(DILATIONS):
            a=tf.pad(x,[[0,0],[2*skip,0],[0,0]])
            kernel=params['k'+str(i)]
            x=sum(tf.matmul(a[:,j*skip:j*skip+LENGTH+PAST,:],kernel[j]) for j in range(3))
            x=tf.nn.relu(x+params['b'+str(i)])
        return MAX_STEP*tf.nn.softmax(x@params['out']+params['bias'],axis=-1)[:,:,1:]
    @tf.function(reduce_retracing=True)
    def step(x,m,y,a,conf):
        with tf.GradientTape() as tape:
            z=call(x)[:,PAST:,:]*m[:,:,None]
            delta=tf.reduce_sum(z,axis=1)-y
            cost=tf.reduce_sum(tf.sqrt(.0121+delta**2)-.11,axis=1)
            profile=tf.reduce_sum(tf.abs(z-a),axis=[1,2])*conf
            weight=tf.where(tf.reduce_sum(y,axis=1)>0.,2.5,1.)
            objective=tf.reduce_mean((cost+.22*profile)*weight)
            objective+=.00004*sum(tf.reduce_sum(q**2) for q in params.values())
        var=list(params.values())
        optimizer.apply_gradients(zip(tape.gradient(objective,var),var))
        return objective
    losses=[]
    for epoch in range(EPOCHS):
        order=rng.permutation(len(X))
        loss=[]
        if epoch==22:optimizer.learning_rate.assign(.00065)
        for a in range(0,len(X),SIZE):
            pick=order[a:a+SIZE]
            loss.append(float(step(*(v[pick] for v in arrays))))
        losses.append(round(float(np.mean(loss)),6))
        if epoch%4==3:print('epoch',epoch+1,losses[-1],flush=True)
    out={key:w.numpy() for key,w in params.items()}
    test=np.float32(X[:4])
    actual=call(test).numpy()
    delta=float(max(np.max(abs(forward(x,out)-pred)) for x,pred in zip(test,actual)))
    assert delta<1e-5
    np.savez_compressed(HERE/'weights.npz',**out,mean=mean,scale=std)
    dump(HERE/'train.json',dict(records=289,seed=SEED,tf_version=tf.__version__,loss=losses,
          segments=len(X),valid_frames=int(M.sum()),source=summary,export_max_error=delta))
if __name__=='__main__':train()
