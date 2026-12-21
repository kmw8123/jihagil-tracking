"""Train only on development people. Select by validation MAE in metres/second."""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTEROP_THREADS='1',
    TF_NUM_INTRAOP_THREADS='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    CUDA_VISIBLE_DEVICES='-1',TF_ENABLE_ONEDNN_OPTS='0')
import json,platform
import numpy as np
import tensorflow as tf
import fetch,dataset,motion
from fetch import HERE
SEED=9143
EPOCHS=20
BATCH=128

def fit(kind,S,Y,T,Z):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng=np.random.default_rng(SEED)
    layers=tf.keras.layers
    D=lambda n:layers.Dense(n,activation='relu')
    if kind=='mlp':
        X,V=motion.features(S),motion.features(T)
        blocks=[D(64),D(24)]
    elif kind=='cnn':
        X,V=S,T
        C=lambda n,w:layers.Conv1D(n,w,strides=2,activation='relu',padding='valid')
        blocks=[C(16,7),C(24,5),C(24,3),layers.Flatten(),D(24)]
    avg=np.mean(X,axis=tuple(range(X.ndim-1)),dtype='float64').astype('float32')
    std=np.std(X,axis=tuple(range(X.ndim-1)),dtype='float64').astype('float32').clip(min=1e-4)
    X=np.clip((X-avg)/std,-6,6)
    V=np.clip((V-avg)/std,-6,6)
    net=tf.keras.Sequential([layers.Input(shape=X.shape[1:]),*blocks,layers.Dense(1)])
    net.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                loss=tf.keras.losses.Huber(delta=.15))
    best=np.inf
    log=[]
    for epoch in range(1,EPOCHS+1):
        if epoch==13:net.optimizer.learning_rate.assign(.0003)
        indices=rng.permutation(len(X))
        net.reset_metrics()
        for k in range(0,len(Y),BATCH):
            j=indices[k:k+BATCH]
            loss=float(net.train_on_batch(X[j],Y[j,None]))
        p=np.concatenate([net(V[k:k+256],training=False).numpy() for k in range(0,len(Z),256)])
        p=p.ravel().clip(0.,4.)
        mae=float(np.abs(p-Z).mean())
        print(kind,epoch,'train_huber',round(loss,6),'val_mae_m',round(mae,6),flush=True)
        log.append(dict(epoch=epoch,train_huber=loss,val_mae_m=mae))
        if mae<best:
            best=mae
            pred=p
            chosen=epoch
            weights=net.get_weights()
    arr=lambda a:np.round(a.astype(np.float64),8).tolist()
    m=dict(type=kind,mean=arr(avg),std=arr(std),weights=[
        [arr(w),arr(b)] for w,b in zip(weights[::2],weights[1::2])])
    out=motion.predict(T,dict(members=[m]))
    gap=np.max(np.abs(pred-out))
    if gap>1e-4:raise ValueError('NumPy runtime mismatch')
    meta=dict(epoch=chosen,parameters=net.count_params(),max_runtime_delta_m=gap,history=log)
    return m,out,meta

def train():
    if (HERE/'lock.json').exists():raise SystemExit('Frozen experiment. Use a separate working copy for retraining.')
    fetch.fetch()
    meta=dict(archive_sha256=fetch.DIGEST,partition=fetch.partition_audit(),
              seed=SEED,batch=BATCH,epochs=EPOCHS,versions=dict(
              python=platform.python_version(),numpy=np.__version__,tensorflow=tf.__version__))
    dataset.checks('train')
    dataset.leakage_check(['train','val'])
    S,Y,A=dataset.load('train')
    T,Z,B=dataset.load('val')
    baseline=float(np.mean(Y))
    meta.update(training_windows=len(Y),train_mean_m=baseline,val_scores={
        'fixed_train_mean':dataset.metrics(Z,np.full_like(Z,baseline)),
        'still':dataset.metrics(Z,np.zeros_like(Z))},candidates={})
    print('windows',len(Y),len(Z),'train mean',baseline,flush=True)
    trained={}
    for kind in ['mlp','cnn']:
        m,out,details=fit(kind,S,Y,T,Z)
        meta['candidates'][kind]=details
        trained[kind]=[m]
    trained['ensemble']=trained['mlp']+trained['cnn']
    for kind,members in trained.items():
        result=dataset.metrics(Z,motion.predict(T,dict(members=members)))
        meta['val_scores'][kind]=result
        print(kind,dataset.rounded(result))
    name=min(trained,key=lambda k:meta['val_scores'][k]['mae_m'])
    weights=dict(model='carry-distance-v1',input_channels=motion.CH,selected=name,
                 units='m per preceding 1 s',members=trained[name])
    (HERE/'weights.json').write_text(json.dumps(weights,separators=(',',':'),allow_nan=False),encoding='utf8')
    meta['selected']=name
    meta['weights_sha256']=fetch.digest(HERE/'weights.json')
    (HERE/'validation.json').write_text(json.dumps(dataset.rounded(meta),indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('selected',name)
if __name__=='__main__':train()
